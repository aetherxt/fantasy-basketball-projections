"""A16b experimental scoring adapters for exported draws and ensemble rescoring.

This module wires the A16a canonical scoring-line/whole-draw contract onto
the experimental artifact import/rescore surfaces owned by A16b:

* validate and independently rescore exported forest/composer/real-head
  complete-line draws under non-minute and minute-weighted configurations,
  pairing every count row with its own aligned floating-point minutes value;
* reject stale/legacy export versions and impossible/incomplete lines;
* rescore ensemble complete-box outputs without ever averaging/rounding
  minutes or inventing raw minutes for score-only outputs.

It does not redefine scoring rules or fold fitting/export; scoring delegates
to :mod:`fantasy_projections.scoring_line` and the released ``model.score``.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from . import model as model_module
from . import scoring_line as sl

DEFAULT_RESCORE_LABEL_ORDER = ("primary", "alternate", "minute_weighted")


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _verify_manifest_files(directory, manifest):
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("export manifest missing files hash map")
    verified = {}
    for name, expected in files.items():
        rel = Path(str(name))
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"export manifest file path escapes directory: {name}")
        target = Path(directory) / rel
        if not target.exists():
            raise FileNotFoundError(target)
        actual = _sha256_file(target)
        if isinstance(expected, dict):
            want_sha = expected.get("sha256")
            want_bytes = expected.get("bytes")
            if want_bytes is not None and int(target.stat().st_size) != int(want_bytes):
                raise ValueError(f"export file size mismatch: {name}")
        else:
            want_sha = expected
        if actual != want_sha:
            raise ValueError(f"export file hash mismatch: {name}")
        verified[name] = actual
    return verified


def _default_rescore_configs():
    from . import ml_replay as mr
    return (
        ("primary", dict(mr.PRIMARY_WEIGHTS)),
        ("alternate", dict(mr.ALTERNATE_WEIGHTS)),
        ("minute_weighted", dict(mr.MINUTE_WEIGHTS)),
    )


def _normalize_rescore_configs(rescore_configs=None):
    if rescore_configs is None:
        return list(_default_rescore_configs())
    if isinstance(rescore_configs, dict):
        return [(str(label), dict(weights))
                for label, weights in rescore_configs.items()]
    configs = []
    for item in rescore_configs:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            configs.append((str(item[0]), dict(item[1])))
        elif isinstance(item, dict):
            configs.append((str(item.get("label") or
                              model_module.scoring_version(item)),
                            dict(item)))
        else:
            raise ValueError("rescore configs must be mappings or (label, weights)")
    return configs


def validate_and_rescore_draws(box_fields, weights, *, minutes=None,
                               stored_scores=None, context="exported draws",
                               tolerance=1e-9):
    """Validate complete whole-box draws and rescore under ``weights``.

    Each count-array row is paired with the aligned floating-point minutes
    value at the same draw index.  This helper is used by export/import
    adapters and ensemble rescoring; it never rounds/averages minutes.
    """
    resolved = sl.resolve_box_arrays(box_fields, context=context)
    fields = resolved["fields"]
    n = resolved["drawCount"]
    minute_arr = None
    if minutes is not None:
        minute_arr = sl.validate_minutes_array(
            minutes, label=f"{context} minutes", length=n, allow_zero=True)
    if sl.requires_minutes(weights) and minute_arr is None:
        raise sl.ScoringLineError(
            "missing aligned minutes for minute-weighted scoring configuration",
            code="missing_minutes")
    scores = np.asarray(
        sl.score_box_arrays(fields, weights, minutes=minute_arr, context=context),
        dtype=np.float64)
    report = {
        "drawCount": int(n),
        "requiresMinutes": bool(sl.requires_minutes(weights)),
        "hasAlignedMinutes": minute_arr is not None,
        "scores": scores,
        "maxAbsDiffFromStored": None,
    }
    if stored_scores is not None:
        stored = np.asarray(stored_scores, dtype=np.float64)
        if stored.ndim != 1 or len(stored) != n:
            raise ValueError(f"{context} stored score length mismatch")
        if not np.all(np.isfinite(stored)):
            raise ValueError(f"{context} stored scores contain non-finite values")
        max_diff = float(np.max(np.abs(scores - stored))) if n else 0.0
        if max_diff > float(tolerance):
            raise ValueError(
                f"{context} stored scores disagree with canonical rescore: "
                f"maxAbsDiff={max_diff}")
        report["maxAbsDiffFromStored"] = max_diff
    return report


def _rescore_report_for_configs(box_fields, minutes, configs, *,
                                active_weights=None, active_scores=None,
                                context="export"):
    resolved = sl.resolve_box_arrays(box_fields, context=f"{context} boxes")
    fields = resolved["fields"]
    n = resolved["drawCount"]
    minute_arr = sl.validate_minutes_array(
        minutes, label=f"{context} minutes", length=n, allow_zero=True)
    report = {}
    for label, weights in configs:
        result = validate_and_rescore_draws(
            fields, weights, minutes=minute_arr,
            stored_scores=(active_scores if active_weights is not None
                           and dict(weights) == dict(active_weights) else None),
            context=f"{context} [{label}]")
        report[label] = {
            "scoringVersion": model_module.scoring_version(weights),
            "requiresMinutes": bool(sl.requires_minutes(weights)),
            "maxAbsDiffFromStoredScores": result["maxAbsDiffFromStored"],
            "drawCount": int(n),
        }
    return report


def verify_components_predictions_export(directory, *, rescore_configs=None,
                                         verify_candidate_fit=True):
    """Validate an exported composer fixture/real-head predictions directory.

    Rejects legacy predictor-export contract versions, verifies hashes, and
    validates/rescores every exported case/draw under the active league
    configuration and all requested rescore configurations (default primary,
    alternate and minute-weighted) using each draw's own aligned minutes.
    """
    from . import ml_components as mc
    directory = Path(directory)
    manifest_path = directory / "predictions_manifest.json"
    manifest = _load_json(manifest_path)
    version = manifest.get("predictionsContractVersion")
    legacy_versions = ("part2-task7-fixture-predictions-1",
                       "part2-task7-fixture-1")
    if version in legacy_versions:
        raise ValueError(
            f"legacy component predictions export version {version!r} rejected; "
            f"re-export under {mc.PREDICTIONS_EXPORT_VERSION!r} with aligned minutes")
    if version != mc.PREDICTIONS_EXPORT_VERSION:
        raise ValueError(f"unsupported component predictions export version: {version!r}")
    if manifest.get("composerVersion") != mc.COMPOSER_VERSION:
        raise ValueError(
            f"composerVersion mismatch: {manifest.get('composerVersion')!r}")
    verified_files = _verify_manifest_files(directory, manifest)
    candidate_fit = manifest.get("candidateFitArtifact") or {}
    if verify_candidate_fit and candidate_fit:
        fit_dir = directory / str(candidate_fit.get("directory") or "candidate_fit")
        if fit_dir.exists():
            from . import ml_replay as mr
            loaded_fit = mr.load_artifact(fit_dir, read_only=True)
            if candidate_fit.get("manifestSha256") is not None and \
                    loaded_fit["manifest"].get("manifestSha256") != \
                    candidate_fit.get("manifestSha256"):
                raise ValueError("candidate fit artifact manifest hash mismatch")
    with np.load(directory / "predictions.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    configs = _normalize_rescore_configs(rescore_configs)
    league_reports = {}
    for league_key, league in (manifest.get("leagues") or {}).items():
        prefix = str(league.get("arrayPrefix"))
        case_count = int(league.get("caseCount"))
        draw_count = int(league.get("drawCount"))
        weights = dict(league.get("scoringWeights") or {})
        if not prefix or not weights:
            raise ValueError(f"{league_key}: missing prefix or scoringWeights")
        if league.get("scoringVersion") != model_module.scoring_version(weights):
            raise ValueError(f"{league_key}: scoringVersion does not match weights")
        if "requiresMinutes" in league and bool(league["requiresMinutes"]) != \
                bool(sl.requires_minutes(weights)):
            raise ValueError(f"{league_key}: requiresMinutes metadata mismatch")
        score_key = f"{prefix}__scoreDraws"
        minutes_key = f"{prefix}__minutesDraws"
        if score_key not in arrays or minutes_key not in arrays:
            raise ValueError(f"{league_key}: missing exported score/minutes arrays")
        scores = np.asarray(arrays[score_key], dtype=np.float64)
        minutes = np.asarray(arrays[minutes_key], dtype=np.float64)
        if scores.shape != (case_count, draw_count) or \
                minutes.shape != (case_count, draw_count):
            raise ValueError(f"{league_key}: score/minutes matrix shape mismatch")
        box_fields = {}
        for field in model_module.COUNTS:
            key = f"{prefix}__box_{field}"
            if key not in arrays:
                raise ValueError(f"{league_key}: missing box array {key}")
            values = np.asarray(arrays[key])
            if values.shape != (case_count, draw_count):
                raise ValueError(f"{league_key}: box array shape mismatch for {field}")
            box_fields[field] = values.reshape(-1)
        minute_flat = minutes.reshape(-1)
        score_flat = scores.reshape(-1)
        sl.validate_minutes_array(
            minute_flat, label=f"{league_key} minutesDraws",
            length=case_count * draw_count, allow_zero=True)
        sl.resolve_box_arrays(box_fields, context=f"{league_key} box draws")
        rescore_reports = _rescore_report_for_configs(
            box_fields, minute_flat, configs,
            active_weights=weights, active_scores=score_flat,
            context=f"components export {league_key}")
        league_reports[league_key] = {
            "caseCount": case_count,
            "drawCount": draw_count,
            "scoringVersion": league.get("scoringVersion"),
            "requiresMinutes": bool(sl.requires_minutes(weights)),
            "activeScoreMaxAbsDiff": 0.0,
            "rescoreConfigs": rescore_reports,
        }
    return {
        "verified": True,
        "manifestVersion": version,
        "manifestPath": str(manifest_path),
        "manifestFileSha256": _sha256_file(manifest_path),
        "files": verified_files,
        "leagueCount": len(league_reports),
        "leagues": league_reports,
        "legacyVersionsRejected": list(legacy_versions),
    }


def load_components_predictions_export(directory, *, rescore_configs=None):
    """Validate and load a component predictions export for downstream use."""
    report = verify_components_predictions_export(
        directory, rescore_configs=rescore_configs)
    directory = Path(directory)
    manifest = _load_json(directory / "predictions_manifest.json")
    with np.load(directory / "predictions.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    return {"manifest": manifest, "arrays": arrays, "verification": report}


def verify_forest_development_export(output_dir, *, rescore_configs=None):
    """Validate/rescore an exported forest development-lines directory.

    Delegates to the forest-owned verifier (which rejects legacy export
    versions and validates/rescores every line/draw under all three canonical
    configurations).  The returned report also includes any attached rescore
    config checks for caller convenience.
    """
    from . import ml_forest as ff
    from . import ml_replay as mr
    output_dir = Path(output_dir)
    manifest = _load_json(output_dir / "manifest.json")
    if manifest.get("exportVersion") != ff.FOREST_EXPORT_VERSION:
        raise ValueError(
            f"legacy/unsupported forest export version: "
            f"{manifest.get('exportVersion')!r}; re-export under "
            f"{ff.FOREST_EXPORT_VERSION!r}")
    report = ff.verify_development_export(output_dir)
    report["rescoreConfigs"] = {
        "primary": mr.PRIMARY_SCORING_VERSION,
        "alternate": mr.ALTERNATE_SCORING_VERSION,
        "minute": mr.MINUTE_SCORING_VERSION,
    }
    return report


def verify_real_heads_predictions_export(directory, *, rescore_configs=None,
                                         read_only=True):
    """Validate/rescore a real-head composer predictions export."""
    from . import ml_components_real as mcr
    from . import ml_replay as mr
    directory = Path(directory)
    manifest_path = directory / "predictions_manifest.json"
    manifest = _load_json(manifest_path)
    version = manifest.get("predictionsContractVersion")
    legacy_versions = ("part2-task7-real-head-predictions-1",
                       "part2-task7-real-head-1")
    if version in legacy_versions:
        raise ValueError(
            f"legacy real-head predictions export version {version!r} rejected; "
            f"re-export under {mcr.REAL_EXPORT_VERSION!r} with float64 aligned minutes")
    if version != mcr.REAL_EXPORT_VERSION:
        raise ValueError(f"unsupported real-head predictions export version: {version!r}")
    if manifest.get("moduleVersion") != mcr.REAL_HEADS_MODULE_VERSION:
        raise ValueError(
            f"real-head moduleVersion mismatch: {manifest.get('moduleVersion')!r}")
    verified_files = _verify_manifest_files(directory, manifest)
    candidate_fit = manifest.get("candidateFitArtifact") or {}
    if candidate_fit:
        fit_dir = directory / str(candidate_fit.get("directory") or "candidate_fit")
        if fit_dir.exists():
            loaded_fit = mr.load_artifact(fit_dir, read_only=True)
            if candidate_fit.get("manifestSha256") is not None and \
                    loaded_fit["manifest"].get("manifestSha256") != \
                    candidate_fit.get("manifestSha256"):
                raise ValueError("candidate fit artifact manifest hash mismatch")
    with np.load(directory / "predictions.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    required = ("scoreDraws", "minutesDraws", "drawLineIndex", "lineTable",
                "rowOverrideApplied", "rowPlayedVerified", "rowStatus")
    missing = [key for key in required if key not in arrays]
    if missing:
        raise ValueError(f"real-head predictions archive missing arrays: {missing}")
    case_count = int(manifest.get("caseCount"))
    draw_count = int(manifest.get("drawCount"))
    line_table = np.asarray(arrays["lineTable"])
    draw_indices = np.asarray(arrays["drawLineIndex"])
    scores = np.asarray(arrays["scoreDraws"], dtype=np.float64)
    minutes = np.asarray(arrays["minutesDraws"], dtype=np.float64)
    override_rows = np.asarray(arrays["rowOverrideApplied"], dtype=np.int64)
    if draw_indices.shape != (case_count, draw_count) or \
            scores.shape != (case_count, draw_count) or \
            minutes.shape != (case_count, draw_count):
        raise ValueError("real-head predictions draw matrix shape mismatch")
    if line_table.ndim != 2 or int(line_table.shape[1]) != len(model_module.COUNTS):
        raise ValueError("real-head lineTable shape mismatch")
    if len(line_table) != int(manifest.get("lineCount")):
        raise ValueError("real-head lineTable lineCount mismatch")
    if len(override_rows) != case_count:
        raise ValueError("real-head override row length mismatch")
    line_fields = {
        field: np.asarray(line_table[:, column], dtype=np.int64)
        for column, field in enumerate(model_module.COUNTS)
    }
    sl.resolve_box_arrays(line_fields, context="real-head export lineTable")
    if np.any(draw_indices < 0) or (
            draw_indices.size and int(draw_indices.max()) >= len(line_table)):
        raise ValueError("real-head drawLineIndex out of range")
    flat_indices = np.asarray(draw_indices, dtype=np.int64).reshape(-1)
    draw_fields = {
        field: line_fields[field][flat_indices]
        for field in model_module.COUNTS
    }
    flat_minutes = minutes.reshape(-1)
    sl.validate_minutes_array(
        flat_minutes, label="real-head minutesDraws",
        length=case_count * draw_count, allow_zero=True)
    sl.resolve_box_arrays(draw_fields, context="real-head exported draw boxes")
    weights = dict(manifest.get("scoringWeights") or {})
    if not weights:
        weights = dict(mr.PRIMARY_WEIGHTS)
    if manifest.get("scoringVersion") != model_module.scoring_version(weights):
        raise ValueError("real-head manifest scoringVersion/weights mismatch")
    for row in np.flatnonzero(override_rows):
        if np.any(minutes[row] != 0.0) or \
                np.any(scores[row] != 0.0) or \
                np.any(line_table[draw_indices[row]] != 0):
            raise ValueError("real-head official override row must be coherent zero")
    active_check = validate_and_rescore_draws(
        draw_fields, weights, minutes=flat_minutes,
        stored_scores=scores.reshape(-1),
        context="real-head exported draws")
    configs = _normalize_rescore_configs(rescore_configs)
    rescore_reports = _rescore_report_for_configs(
        draw_fields, flat_minutes, configs, active_weights=weights,
        active_scores=scores.reshape(-1), context="real-head export")
    primary_weights = dict(mr.PRIMARY_WEIGHTS)
    stored_primary = np.asarray(
        manifest.get("lineScoresPrimary") or [], dtype=np.float64)
    expected_primary = sl.score_box_arrays(
        line_fields, primary_weights, context="real-head lineTable primary")
    primary_diff = (float(np.max(np.abs(expected_primary - stored_primary)))
                    if len(expected_primary) else 0.0)
    if len(expected_primary) != len(stored_primary) or primary_diff > 1e-9:
        raise ValueError("real-head lineScoresPrimary disagree with canonical rescore")
    cases_rows = 0
    cases_path = directory / "cases.jsonl.gz"
    if cases_path.exists():
        with gzip.open(cases_path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    cases_rows += 1
        if cases_rows != case_count:
            raise ValueError("real-head cases metadata row count mismatch")
    return {
        "verified": True,
        "manifestVersion": version,
        "manifestFileSha256": _sha256_file(manifest_path),
        "files": verified_files,
        "caseCount": case_count,
        "drawCount": draw_count,
        "lineCount": int(len(line_table)),
        "scoringVersion": manifest.get("scoringVersion"),
        "requiresMinutes": bool(sl.requires_minutes(weights)),
        "drawRescoreMaxAbsDiff": active_check["maxAbsDiffFromStored"],
        "lineScoresPrimaryMaxAbsDiff": primary_diff,
        "rescoreConfigs": rescore_reports,
        "legacyVersionsRejected": list(legacy_versions),
    }


def load_real_heads_predictions_export(directory, *, rescore_configs=None):
    """Validate and load a real-head composer export for downstream rescoring."""
    report = verify_real_heads_predictions_export(
        directory, rescore_configs=rescore_configs)
    directory = Path(directory)
    manifest = _load_json(directory / "predictions_manifest.json")
    with np.load(directory / "predictions.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    return {"manifest": manifest, "arrays": arrays, "verification": report}


def rescore_ensemble_case_output(output, scoring_weights, *,
                                 verify_stored_if_same_version=True):
    """Rescore one ensemble rescoreable-box output from complete lines/minutes.

    Every sampled draw's integer box row is paired with the exact fractional
    minutes sampled from the same component draw (and any calibration-index
    ordering already applied by the caller).  Score-only outputs never invent
    minutes or complete lines and are therefore rejected here; reuse them only
    under their own scoring version.
    """
    if not isinstance(output, dict):
        raise ValueError("ensemble output must be a dict")
    if output.get("boxScoreDraws") is None:
        raise ValueError(
            "score-only ensemble output has no complete boxScoreDraws and "
            "cannot be rescored or given invented minutes")
    boxes = output.get("boxScoreDraws")
    resolved = sl.resolve_box_arrays(
        boxes, context="ensemble output boxScoreDraws")
    fields = resolved["fields"]
    n = resolved["drawCount"]
    minutes_raw = output.get("minutesDraws")
    minute_arr = None
    if minutes_raw is not None:
        minute_arr = sl.validate_minutes_array(
            minutes_raw, label="ensemble output minutesDraws", length=n,
            allow_zero=True)
    if sl.requires_minutes(scoring_weights) and minute_arr is None:
        raise sl.ScoringLineError(
            "missing aligned minutesDraws for minute-weighted ensemble rescoring",
            code="missing_minutes")
    target_version = model_module.scoring_version(scoring_weights)
    source_version = output.get("scoringVersion")
    scores = np.asarray(
        sl.score_box_arrays(
            fields, scoring_weights, minutes=minute_arr,
            context="ensemble output rescore"), dtype=np.float64)
    if verify_stored_if_same_version and output.get("scoreDraws") is not None \
            and str(source_version) == target_version:
        given = np.asarray(output["scoreDraws"], dtype=np.float64)
        if given.shape != (n,) or not np.all(np.isfinite(given)):
            raise ValueError("ensemble scoreDraws misaligned/non-finite")
        if n and float(np.max(np.abs(given - scores))) > 1e-9:
            raise ValueError(
                "ensemble scoreDraws disagree with canonical box/minutes rescore")
    result = copy.deepcopy(output)
    result["scoreDraws"] = scores
    result["scoringVersion"] = target_version
    result["scoringWeights"] = dict(scoring_weights)
    result["rescoringAvailable"] = True
    result["rescoredFromCompleteLines"] = True
    result["sourceScoringVersion"] = source_version
    result["rescoreSource"] = "complete_lines_with_aligned_minutes"
    result["scoringRequiresMinutes"] = bool(sl.requires_minutes(scoring_weights))
    result["drawCount"] = int(n)
    if minute_arr is not None:
        result["minutesDraws"] = [float(value) for value in minute_arr]
    return result


def verify_ensemble_case_output(output, scoring_weights=None):
    """Validate an ensemble output (score-only or rescoreable) canonically."""
    if not isinstance(output, dict):
        raise ValueError("ensemble output must be a dict")
    if output.get("boxScoreDraws") is not None:
        weights = dict(scoring_weights or output.get("scoringWeights")
                       or _default_rescore_configs()[0][1])
        rescored = rescore_ensemble_case_output(
            output, weights, verify_stored_if_same_version=True)
        return {
            "valid": True,
            "rescoringAvailable": True,
            "scoringVersion": rescored["scoringVersion"],
            "drawCount": rescored["drawCount"],
            "scoreDraws": rescored["scoreDraws"],
        }
    if output.get("minutesDraws") is not None:
        raise ValueError("score-only ensemble output must not invent minutesDraws")
    if output.get("scoreDraws") is None:
        raise ValueError("ensemble output has neither complete lines nor scoreDraws")
    scores = np.asarray(output.get("scoreDraws"), dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.all(np.isfinite(scores)):
        raise ValueError("ensemble scoreDraws must be a nonempty finite 1D array")
    if scoring_weights is not None:
        target = model_module.scoring_version(dict(scoring_weights))
        if str(output.get("scoringVersion")) != target:
            raise ValueError(
                "score-only ensemble output cannot be rescored under different "
                "scoring weights")
    return {
        "valid": True,
        "rescoringAvailable": False,
        "scoringVersion": output.get("scoringVersion"),
        "drawCount": int(len(scores)),
        "scoreDraws": scores,
    }


__all__ = [
    "validate_and_rescore_draws",
    "verify_components_predictions_export",
    "load_components_predictions_export",
    "verify_forest_development_export",
    "verify_real_heads_predictions_export",
    "load_real_heads_predictions_export",
    "rescore_ensemble_case_output",
    "verify_ensemble_case_output",
]
