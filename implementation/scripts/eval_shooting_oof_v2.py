#!/usr/bin/env python3
"""Retrospective, non-authoritative earlier-fold shooting OOF diagnostics (v2).

This script fits fold-specific boosted shooting attempt/conversion heads on
``data/eval/20261227/v2-diagnostic-full`` using the legacy shooting APIs rather
than the corrected A09b fold runner.  The corrected runner fails closed on this
dataset because every case lacks ``inputProvenance``.  This script therefore
labels every output ``retrospective_diagnostic_only`` and never claims
activation or authoritative point-in-time evidence.

Training for each rolling fold is strictly earlier than every validation origin:

* static fit cutoff = min(earliest validation origin - 1 microsecond,
  fold trainEnd end-of-day minus 1 microsecond);
* training cases additionally require origin < static cutoff and, conservatively,
  ``targetDate <= static cutoff latestIncludedDate - 1 day`` so same-day labels
  are never treated as known at a noon (UTC) cutoff;
* validation cases are exactly the eligible played, positive-minute, valid-box
  observations whose targetDate is inside the frozen fold window.

Attempt and conversion hyper-parameters are frozen defaults.  Gamma/Beta
dispersion for fold f is calibrated only from earlier folds' OOF predictions
whose labels are conservatively known before fold f's static cutoff.  Fold 1
records explicit Poisson/Binomial defaults.  Prediction never consumes target
minutes/attempts/makes; those values are stored only for grading.

If the sibling minutes-oof exposure artifact is present, each eligible
validation case receives 320 coherent shooting draws from
``ml_shooting.simulate_shooting_draws`` using the exact shared minutes draws.
No minutes sampler exists in this script and no exposure is fabricated.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
sys.dont_write_bytecode = True

import argparse
import gc
import gzip
import hashlib
import json
import math
import shlex
import sqlite3
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fantasy_projections import ml_features as mf
from fantasy_projections import ml_replay as mr
from fantasy_projections import ml_shooting as ms
from fantasy_projections import replay_origin as replay
from fantasy_projections import scoring_line as sl

DEFAULT_DATASET = PROJECT_ROOT / "data/eval/20261227/v2-diagnostic-full"
DEFAULT_DB = PROJECT_ROOT / "data/player-projections.sqlite3"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data/eval/20261227/shooting-oof"
DEFAULT_REPORT = (
    PROJECT_ROOT / "implementation/evaluation-run-20261227/shooting-oof-report.md"
)
DEFAULT_EXPOSURE_ROOT = PROJECT_ROOT / "data/eval/20261227/minutes-oof"
DEFAULT_EXECUTION_TIMESTAMP = "2026-12-27T11:00:00+00:00"
EVIDENCE_KIND = "retrospective_diagnostic_only_non_authoritative_not_activation"
DRAWS_VERSION = "shooting-oof-retrospective-draws-1"
FIT_RUN_VERSION = "shooting-oof-retrospective-fit-1"
DISPERSION_CALIBRATION_VERSION = (
    "shooting-oof-retrospective-earlier-fold-dispersion-1"
)
DIAGNOSTIC_VERSION = "shooting-oof-retrospective-diagnostic-block-1"
DIAGNOSTIC_BLOCK_LABEL = (
    "reserved_diagnostic_already_inspected_development_diagnostic"
)
DIAGNOSTIC_WINDOW = ("2026-12-01", "2026-12-15")
DIAGNOSTIC_EXPECTED_CUTOFF = "2026-11-24T11:59:59.999999+00:00"
DIAGNOSTIC_TRAINING_TARGET_MAX = "2026-11-23"
SHOOTING_FIELDS = ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        ms._json_safe(payload), indent=2, sort_keys=True, allow_nan=False
    )
    path.write_text(text + "\n", encoding="utf-8")


def annotate_saved_artifact(artifact_dir: Path, extra: dict) -> dict:
    """Add additive diagnostic metadata to a saved legacy artifact and re-hash.

    The shared artifact loader accepts the payload version and ignores additive
    fields.  Only our own artifact directory is modified; shared modules are
    never patched.
    """
    artifact_dir = Path(artifact_dir)
    payload_path = artifact_dir / "payload.json"
    manifest_path = artifact_dir / "artifact_manifest.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    payload.update(extra)
    payload = ms._json_safe(payload)
    payload_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["payload.json"] = sha256_file(payload_path)
    unsigned = {
        key: value for key, value in manifest.items() if key != "manifestSha256"
    }
    manifest["manifestSha256"] = mr.canonical_sha256(unsigned)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def write_gzip_jsonl(path: Path, records) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            for record in records:
                line = json.dumps(
                    ms._json_safe(record),
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                handle.write(line.encode("utf-8") + b"\n")


def case_day(case) -> str:
    return str(case.get("targetDate", ""))[:10]


def case_origin(case) -> str:
    return replay.canonical_origin(case.get("origin"))


def case_origin_dt(case):
    return replay.parse_timestamp(case_origin(case))


def decode_string_array(values):
    return [str(value) for value in np.asarray(values).tolist()]


def string_array(values):
    return np.asarray([str(value) for value in values], dtype=str)


def inspect_dataset_files(dataset_dir: Path) -> dict:
    files = {}
    for name in (
        "manifest.json",
        "cases.jsonl.gz",
        "features.npz",
        "outcomes.jsonl.gz",
    ):
        path = dataset_dir / name
        if not path.exists():
            raise FileNotFoundError(f"dataset file missing: {path}")
        files[name] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return files


def inspect_db_read_only(path: Path) -> dict:
    info = {
        "path": str(path),
        "exists": path.exists(),
        "access": "sqlite URI mode=ro plus PRAGMA query_only=ON; no writes",
    }
    if not path.exists():
        return info
    info["sha256Before"] = sha256_file(path)
    counts = {}
    try:
        conn = sqlite3.connect("file:" + str(path.resolve()) + "?mode=ro", uri=True)
        try:
            conn.execute("PRAGMA query_only=ON")
            for table in (
                "appearances",
                "appearance_revisions",
                "team_games",
                "schedule_revisions",
                "team_game_revisions",
                "snapshots",
                "closing_evidence",
                "role_events",
                "opportunity_features",
                "player_advanced_features",
                "team_advanced_features",
                "team_game_availability",
                "scorecard_records",
                "lock_in_decisions",
            ):
                try:
                    counts[table] = int(
                        conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                    )
                except sqlite3.Error as error:
                    counts[table] = None
                    info.setdefault("countErrors", {})[table] = str(error)
            info["sqliteVersion"] = sqlite3.sqlite_version
        finally:
            conn.close()
        info["counts"] = counts
        info["readOnlyQueryOk"] = True
    except Exception as error:  # pragma: no cover - diagnostic only
        info["error"] = f"{type(error).__name__}: {error}"
        info["readOnlyQueryOk"] = False
    info["sha256After"] = sha256_file(path)
    info["unchanged"] = info["sha256Before"] == info["sha256After"]
    return info


def load_dataset(dataset_dir: Path) -> dict:
    loaded = mf.read_feature_dataset(dataset_dir)
    features = np.asarray(loaded["features"])
    cases = loaded["cases"]
    outcomes = loaded["outcomes"]
    manifest = loaded["manifest"]
    columns = list(loaded["featureColumns"])
    if columns != list(mf.FEATURE_COLUMNS):
        raise ValueError("dataset feature columns disagree with current contract")
    if len(cases) != features.shape[0]:
        raise ValueError("cases/feature row count mismatch")
    for case in cases:
        case.pop("features", None)
        case.pop("missingness", None)
    del loaded
    gc.collect()
    mf.assert_no_leaked_feature_references(manifest, None, context="feature dataset")
    return {
        "cases": cases,
        "outcomes": outcomes,
        "features": features,
        "featureColumns": columns,
        "manifest": manifest,
    }


def fold_layout(fold: int, cases: list, manifest: dict) -> dict:
    spec = ms._rolling_fold_spec(fold)
    validation_indices = [
        index
        for index, case in enumerate(cases)
        if spec["validationStart"] <= case_day(case) <= spec["validationEnd"]
    ]
    if not validation_indices:
        raise ValueError(f"fold {fold}: no validation cases in fold window")
    origins = [case_origin(cases[index]) for index in validation_indices]
    earliest_origin = min(origins, key=replay.parse_timestamp)
    natural_cutoff = replay.parse_timestamp(earliest_origin) - timedelta(
        microseconds=1
    )
    train_end = date.fromisoformat(spec["trainEnd"])
    fold_limit = (
        datetime.combine(
            train_end + timedelta(days=1),
            datetime.min.time(),
            tzinfo=timezone.utc,
        )
        - timedelta(microseconds=1)
    )
    static_dt = min(natural_cutoff, fold_limit)
    static_cutoff = static_dt.isoformat()
    cutoff_res = replay.resolve_cutoff(
        static_cutoff, label=f"fold {fold} staticFitCutoff"
    )
    cutoff_date = date.fromisoformat(cutoff_res["latestIncludedDate"])
    target_max = (cutoff_date - timedelta(days=1)).isoformat()
    train_start = str(mf.SPLIT_TRAINING[0])[:10]
    raw_window = [
        index
        for index, case in enumerate(cases)
        if train_start <= case_day(case) <= spec["trainEnd"]
    ]
    split_training_window = [
        index for index in raw_window if cases[index].get("split") == "training"
    ]
    non_training_window = [
        index for index in raw_window if cases[index].get("split") != "training"
    ]
    capped_out = [
        index for index in raw_window if case_day(cases[index]) > target_max
    ]
    origin_excluded = [
        index
        for index in raw_window
        if case_day(cases[index]) <= target_max
        and case_origin_dt(cases[index]) >= static_dt
    ]
    training_indices = [
        index
        for index in raw_window
        if case_day(cases[index]) <= target_max
        and case_origin_dt(cases[index]) < static_dt
    ]
    rolling = {
        int(block["fold"]): block
        for block in (manifest.get("rollingFolds") or [])
        if isinstance(block, dict) and block.get("fold") is not None
    }
    return {
        "fold": int(fold),
        "spec": spec,
        "validationIndices": validation_indices,
        "trainingIndices": training_indices,
        "rawTrainingWindowIndices": raw_window,
        "splitTrainingWindowIndices": split_training_window,
        "nonTrainingWindowIndices": non_training_window,
        "targetCapExcludedIndices": capped_out,
        "originExcludedIndices": origin_excluded,
        "earliestValidationOrigin": earliest_origin,
        "staticFitCutoff": static_cutoff,
        "cutoffRes": cutoff_res,
        "cutoffDt": static_dt,
        "trainingTargetDateMax": target_max,
        "rollingFoldManifestBlock": rolling.get(int(fold)),
    }


def diagnostic_layout(cases: list, manifest: dict) -> dict:
    """Layout for the separate already-inspected reserved_diagnostic block."""
    validation_start, validation_end = DIAGNOSTIC_WINDOW
    date_window_indices = [
        index
        for index, case in enumerate(cases)
        if validation_start <= case_day(case) <= validation_end
    ]
    validation_indices = [
        index
        for index in date_window_indices
        if cases[index].get("split") == "reserved_diagnostic"
    ]
    other_split_indices = [
        index
        for index in date_window_indices
        if cases[index].get("split") != "reserved_diagnostic"
    ]
    if not validation_indices:
        raise ValueError(
            "diagnostic block: no reserved_diagnostic cases in target window"
        )
    origins = [case_origin(cases[index]) for index in validation_indices]
    earliest_origin = min(origins, key=replay.parse_timestamp)
    expected_dt = replay.parse_timestamp(DIAGNOSTIC_EXPECTED_CUTOFF)
    natural_cutoff = replay.parse_timestamp(earliest_origin) - timedelta(
        microseconds=1
    )
    if natural_cutoff != expected_dt:
        raise ValueError(
            "diagnostic block: computed earliest-origin cutoff "
            f"{natural_cutoff.isoformat()} disagrees with required "
            f"{DIAGNOSTIC_EXPECTED_CUTOFF}"
        )
    static_cutoff = DIAGNOSTIC_EXPECTED_CUTOFF
    cutoff_res = replay.resolve_cutoff(
        static_cutoff, label="diagnostic staticFitCutoff"
    )
    cutoff_date = date.fromisoformat(cutoff_res["latestIncludedDate"])
    target_max = (cutoff_date - timedelta(days=1)).isoformat()
    if target_max != DIAGNOSTIC_TRAINING_TARGET_MAX:
        raise ValueError(
            "diagnostic block: conservative training target cap "
            f"{target_max} disagrees with required "
            f"{DIAGNOSTIC_TRAINING_TARGET_MAX}"
        )
    all_indices = list(range(len(cases)))
    same_day_cutoff_indices = [
        index
        for index in all_indices
        if case_day(cases[index]) == cutoff_res["latestIncludedDate"]
    ]
    origin_excluded_indices = [
        index
        for index in all_indices
        if case_day(cases[index]) <= target_max
        and case_origin_dt(cases[index]) >= expected_dt
    ]
    training_indices = [
        index
        for index in all_indices
        if case_day(cases[index]) <= target_max
        and case_origin_dt(cases[index]) < expected_dt
    ]
    later_indices = [
        index
        for index in all_indices
        if case_day(cases[index]) > cutoff_res["latestIncludedDate"]
    ]
    return {
        "fold": "diagnostic",
        "blockType": DIAGNOSTIC_BLOCK_LABEL,
        "label": (
            "already-inspected development diagnostic; not a clean holdout; "
            "kept out of folds 1-6"
        ),
        "validationIndices": validation_indices,
        "allDateWindowIndices": date_window_indices,
        "otherSplitWindowIndices": other_split_indices,
        "trainingIndices": training_indices,
        "rawTrainingWindowIndices": training_indices,
        "sameDayCutoffExcludedIndices": same_day_cutoff_indices,
        "originExcludedIndices": origin_excluded_indices,
        "laterThanCutoffIndices": later_indices,
        "earliestValidationOrigin": earliest_origin,
        "staticFitCutoff": static_cutoff,
        "cutoffRes": cutoff_res,
        "cutoffDt": expected_dt,
        "trainingTargetDateMax": target_max,
        "spec": {
            "block": "reserved_diagnostic",
            "validationStart": validation_start,
            "validationEnd": validation_end,
        },
        "datasetManifestSplit": (manifest.get("splits") or {}).get(
            "reserved_diagnostic"
        ),
    }


def build_obs(indices, cases, outcomes, features, columns):
    obs = ms.build_shooting_observations(
        [cases[index] for index in indices],
        outcomes,
        feature_columns=columns,
        feature_matrix=features,
        feature_row_indices=indices,
    )
    obs = ms._apply_obs_weights(obs, ms._per_outcome_weights(obs["outcome_ids"]))
    return obs


def eligible_metadata(obs, window_indices, cases, outcomes):
    global_indices = [
        int(window_indices[int(position)]) for position in obs["case_indices"]
    ]
    origins = [case_origin(cases[index]) for index in global_indices]
    case_weights = [
        float(cases[index].get("caseWeight", 1.0)) for index in global_indices
    ]
    lead_offsets = [
        int(cases[index].get("originLeadOffsetDays", -1) or -1)
        for index in global_indices
    ]
    discipline_verified = []
    result_states = []
    for outcome_id in obs["outcome_ids"]:
        outcome = outcomes.get(str(outcome_id)) or {}
        discipline_verified.append(bool(outcome.get("disciplineVerified")))
        result_states.append(str(outcome.get("resultState")))
    return {
        "globalIndices": global_indices,
        "origins": origins,
        "caseWeights": case_weights,
        "leadOffsets": lead_offsets,
        "disciplineVerified": discipline_verified,
        "resultStates": result_states,
    }


def discipline_counts(obs, outcomes):
    outcome_ids = {str(item) for item in obs["outcome_ids"]}
    outcome_counts = Counter()
    observation_counts = Counter()
    observation_weight_counts = Counter()
    for outcome_id in outcome_ids:
        outcome = outcomes.get(outcome_id) or {}
        key = str(bool(outcome.get("disciplineVerified")))
        outcome_counts[key] += 1
    for outcome_id, weight in zip(obs["outcome_ids"], obs["weights"]):
        outcome = outcomes.get(str(outcome_id)) or {}
        key = str(bool(outcome.get("disciplineVerified")))
        observation_counts[key] += 1
        observation_weight_counts[key] += float(weight)
    return {
        "eligibleOutcomeCountByDisciplineVerified": dict(outcome_counts),
        "eligibleObservationCountByDisciplineVerified": dict(
            observation_counts
        ),
        "weightedObservationCountByDisciplineVerified": {
            key: round(float(value), 8)
            for key, value in observation_weight_counts.items()
        },
    }


def case_eligibility(case, outcome, weight):
    """Mirror build_shooting_observations eligibility and record the reason."""
    if outcome is None:
        return False, "missing_outcome"
    if ms._is_status_override_case(case):
        return False, "status_override_excluded"
    if not outcome.get("playedVerified"):
        return False, "outcome_not_played_verified"
    raw_minutes = outcome.get("minutes")
    if isinstance(raw_minutes, bool) or raw_minutes is None:
        return False, "invalid_minutes"
    try:
        minutes = sl.validate_minutes_value(
            raw_minutes, label="outcome minutes", allow_zero=True
        )
    except (TypeError, ValueError, sl.ScoringLineError):
        return False, "invalid_minutes"
    if minutes <= 0:
        return False, "zero_exposure"
    if weight is None or weight <= 0:
        return False, "zero_case_weight"
    try:
        ms.validate_source_box_score(outcome.get("boxScore"))
    except ValueError:
        return False, "invalid_box_score"
    return True, "eligible_played_positive_minutes_valid_box"


def make_fit_manifest(layout, training_obs, execution_timestamp):
    outcome_ids = sorted({str(item) for item in training_obs["outcome_ids"]})
    dates = sorted({str(item)[:10] for item in training_obs["dates"] if item})
    cutoff = layout["staticFitCutoff"]
    return mr.make_consumer_fit_manifest(
        model_version=ms.FOLD_MODEL_VERSION,
        training_cutoff=cutoff,
        training_outcome_ids=outcome_ids,
        training_outcome_date_range={"from": dates[0], "to": dates[-1]},
        feature_version=mf.FEATURE_VERSION,
        preprocessing_version=ms.FOLD_PREPROCESSING_VERSION,
        calibration_version=ms.FOLD_CALIBRATION_VERSION,
        calibration_information_cutoff=cutoff,
        artifact_cutoffs={
            role: cutoff for role in replay.FIT_ARTIFACT_ROLES
        },
        execution_timestamp=execution_timestamp,
    )


def calibrate_dispersion(
    layout,
    prior_folds,
    output_root,
    current_validation_outcome_ids,
):
    cutoff_res = layout["cutoffRes"]
    cutoff_boundary_dt = replay.parse_timestamp(cutoff_res["boundary"])
    target_max = layout["trainingTargetDateMax"]
    contributions = []
    skipped = Counter()
    parts = []
    for prior_fold in prior_folds:
        fold_dir = Path(output_root) / f"fold_{prior_fold}"
        prediction_path = fold_dir / "predictions.npz"
        metadata_path = fold_dir / "fold_metadata.json"
        if not prediction_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"fold {layout['fold']}: earlier fold {prior_fold} predictions "
                f"required for dispersion calibration are missing: {prediction_path}"
            )
        prior_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        prior_cutoff_boundary = prior_meta["staticFitCutoffBoundary"]
        with np.load(prediction_path, allow_pickle=False) as archive:
            target_dates = decode_string_array(archive["targetDates"])
            origins = decode_string_array(archive["origins"])
            outcome_ids = decode_string_array(archive["outcomeIds"])
            case_ids = decode_string_array(archive["caseIds"])
            minutes = np.asarray(archive["minutes"], dtype=float)
            attempts = np.asarray(archive["attempts"], dtype=float)
            makes = np.asarray(archive["makes"], dtype=float)
            weights = np.asarray(archive["observationWeights"], dtype=float)
            roles = np.asarray(archive["roles"], dtype=object)
            rates = np.asarray(archive["rates"], dtype=float)
            probabilities = np.asarray(archive["probabilities"], dtype=float)
            eligible_for_grading = np.asarray(
                archive["eligibleForGrading"], dtype=bool
            )
        mask = np.asarray(
            [
                eligible_for_grading[position]
                and target <= target_max
                and replay.parse_timestamp(origin) < cutoff_boundary_dt
                for position, (target, origin) in enumerate(
                    zip(target_dates, origins)
                )
            ],
            dtype=bool,
        )
        for position in np.flatnonzero(mask):
            if replay.parse_timestamp(origins[int(position)]) <= replay.parse_timestamp(
                prior_cutoff_boundary
            ):
                mask[int(position)] = False
                skipped["prior_oof_origin_not_after_prior_fit_cutoff"] += 1
            elif outcome_ids[int(position)] in current_validation_outcome_ids:
                mask[int(position)] = False
                skipped["outcome_overlaps_current_validation"] += 1
        selected = np.flatnonzero(mask)
        contribution = {
            "fold": int(prior_fold),
            "validationCaseCount": int(len(target_dates)),
            "eligibleGradingCaseCount": int(eligible_for_grading.sum()),
            "eligibleObservations": int(len(selected)),
            "distinctOutcomes": int(len({outcome_ids[int(i)] for i in selected})),
            "targetDateMin": (
                min((target_dates[int(i)] for i in selected), default=None)
            ),
            "targetDateMax": (
                max((target_dates[int(i)] for i in selected), default=None)
            ),
            "weightSum": (
                round(float(weights[selected].sum()), 8)
                if len(selected)
                else 0.0
            ),
            "caseIdsSha256": mr.canonical_sha256(
                sorted({case_ids[int(i)] for i in selected})
            )
            if len(selected)
            else None,
            "outcomeIdsSha256": (
                mr.canonical_sha256(
                    sorted({outcome_ids[int(i)] for i in selected})
                )
                if len(selected)
                else None
            ),
            "earlierModelFitCutoff": prior_meta.get("staticFitCutoff"),
            "earlierModelArtifactManifestSha256": (
                (prior_meta.get("artifact") or {}).get("manifestSha256")
            ),
        }
        contributions.append(contribution)
        if not len(selected):
            continue
        parts.append(
            {
                "attempts": attempts[selected],
                "makes": makes[selected],
                "minutes": minutes[selected],
                "weights": weights[selected],
                "roles": roles[selected],
                "outcome_ids": [outcome_ids[int(i)] for i in selected],
                "dates": [target_dates[int(i)] for i in selected],
                "rates": rates[selected],
                "probabilities": probabilities[selected],
            }
        )
    source_folds = [int(fold) for fold in prior_folds]
    if not parts:
        gamma_shapes = {shot: math.inf for shot in ms.SHOT_TYPES}
        beta_concentrations = {shot: math.inf for shot in ms.SHOT_TYPES}
        gamma_by_role = {shot: {} for shot in ms.SHOT_TYPES}
        beta_by_role = {shot: {} for shot in ms.SHOT_TYPES}
        reason = (
            "fold_1_has_no_earlier_oof_predictions"
            if not prior_folds
            else "no_earlier_oof_label_known_before_static_cutoff"
        )
        calibration = {
            "version": DISPERSION_CALIBRATION_VERSION,
            "basis": "earlier_fold_oof_predictions_retrospective_diagnostic",
            "earlierFoldOnly": True,
            "currentOrLaterFoldUsed": False,
            "fitCutoff": layout["staticFitCutoff"],
            "fitCutoffBoundary": cutoff_res["boundary"],
            "labelAvailabilityRule": (
                "conservative targetDate <= fitCutoff latestIncludedDate - 1 day; "
                "no revision known_from evidence exists in this dataset"
            ),
            "sourceFolds": source_folds,
            "foldContributions": contributions,
            "validationObservations": 0,
            "validationOutcomes": 0,
            "targetDateMin": None,
            "targetDateMax": None,
            "defaultsApplied": True,
            "reason": reason,
            "gammaShapes": ms._encode_map(gamma_shapes),
            "gammaShapeByRole": ms._encode_role_map(gamma_by_role),
            "betaConcentrations": ms._encode_map(beta_concentrations),
            "betaConcentrationByRole": ms._encode_role_map(beta_by_role),
            "globalPooledShape": "inf",
            "globalPooledConcentration": "inf",
            "gammaDiagnostics": None,
            "betaDiagnostics": None,
            "roleShrinkage": {
                "minGroupEss": ms.MIN_GROUP_ESS,
                "minGroupLogScoreGain": ms.MIN_GROUP_LOGSCORE_GAIN,
                "underdispersionRule": (
                    "Poisson/Binomial preferred when weighted Pearson dispersion "
                    "<= 1.0 or tie"
                ),
            },
            "skippedObservationCounts": dict(skipped),
            "usesOutcomeTargetsForDispersionOnly": True,
            "weightingRule": (
                "per earlier fold, per-outcome eligible origins sum to 1"
            ),
        }
        return {
            "calibration": calibration,
            "gammaShapes": gamma_shapes,
            "betaConcentrations": beta_concentrations,
            "gammaByRole": gamma_by_role,
            "betaByRole": beta_by_role,
            "calibrationOutcomeIds": set(),
            "compact": {
                "basis": calibration["basis"],
                "earlierFoldOnly": True,
                "currentOrLaterFoldUsed": False,
                "sourceFolds": source_folds,
                "foldContributions": contributions,
                "validationObservations": 0,
                "validationOutcomes": 0,
                "defaultsApplied": True,
                "reason": reason,
                "gammaShapes": calibration["gammaShapes"],
                "betaConcentrations": calibration["betaConcentrations"],
                "gammaShapeByRole": calibration["gammaShapeByRole"],
                "betaConcentrationByRole": calibration["betaConcentrationByRole"],
            },
        }
    combined = {
        "attempts": np.vstack([part["attempts"] for part in parts]),
        "makes": np.vstack([part["makes"] for part in parts]),
        "minutes": np.concatenate([part["minutes"] for part in parts]),
        "weights": np.concatenate([part["weights"] for part in parts]),
        "roles": np.concatenate(
            [np.asarray(part["roles"], dtype=object) for part in parts]
        ),
        "outcome_ids": [
            outcome_id for part in parts for outcome_id in part["outcome_ids"]
        ],
        "dates": [day for part in parts for day in part["dates"]],
        "rates": np.vstack([part["rates"] for part in parts]),
        "probabilities": np.vstack([part["probabilities"] for part in parts]),
    }
    gamma_tuning = ms.tune_gamma_dispersion(
        combined["attempts"],
        combined["rates"],
        combined["minutes"],
        combined["weights"],
        combined["roles"],
        outcome_ids=combined["outcome_ids"],
    )
    beta_tuning = ms.tune_beta_concentration(
        combined["makes"],
        combined["attempts"],
        combined["probabilities"],
        combined["weights"],
        combined["roles"],
        outcome_ids=combined["outcome_ids"],
    )
    gamma_shapes = {
        shot: gamma_tuning["gammaShapes"][shot] for shot in ms.SHOT_TYPES
    }
    beta_concentrations = {
        shot: beta_tuning["betaConcentrations"][shot] for shot in ms.SHOT_TYPES
    }
    gamma_by_role = {
        shot: gamma_tuning["gammaShapeByRole"].get(shot, {})
        for shot in ms.SHOT_TYPES
    }
    beta_by_role = {
        shot: beta_tuning["betaConcentrationByRole"].get(shot, {})
        for shot in ms.SHOT_TYPES
    }
    calibration = {
        "version": DISPERSION_CALIBRATION_VERSION,
        "basis": "earlier_fold_oof_predictions_retrospective_diagnostic",
        "earlierFoldOnly": True,
        "currentOrLaterFoldUsed": False,
        "fitCutoff": layout["staticFitCutoff"],
        "fitCutoffBoundary": cutoff_res["boundary"],
        "labelAvailabilityRule": (
            "conservative targetDate <= fitCutoff latestIncludedDate - 1 day; "
            "no revision known_from evidence exists in this dataset"
        ),
        "sourceFolds": source_folds,
        "foldContributions": contributions,
        "validationObservations": int(len(combined["attempts"])),
        "validationOutcomes": int(len(set(combined["outcome_ids"]))),
        "targetDateMin": min(combined["dates"]),
        "targetDateMax": max(combined["dates"]),
        "defaultsApplied": False,
        "reason": "earlier_fold_oof_heldout_log_score",
        "gammaShapes": ms._encode_map(gamma_shapes),
        "gammaShapeByRole": ms._encode_role_map(gamma_by_role),
        "betaConcentrations": ms._encode_map(beta_concentrations),
        "betaConcentrationByRole": ms._encode_role_map(beta_by_role),
        "globalPooledShape": ms._encode_dispersion_value(
            gamma_tuning["globalPooledShape"]
        ),
        "globalPooledConcentration": ms._encode_dispersion_value(
            beta_tuning["globalPooledConcentration"]
        ),
        "gammaDiagnostics": ms._json_safe(gamma_tuning),
        "betaDiagnostics": ms._json_safe(beta_tuning),
        "roleShrinkage": {
            "minGroupEss": ms.MIN_GROUP_ESS,
            "minGroupLogScoreGain": ms.MIN_GROUP_LOGSCORE_GAIN,
            "underdispersionRule": (
                "Poisson/Binomial preferred when weighted Pearson dispersion "
                "<= 1.0 or tie"
            ),
        },
        "skippedObservationCounts": dict(skipped),
        "usesOutcomeTargetsForDispersionOnly": True,
        "weightingRule": (
            "per earlier fold, per-outcome eligible origins sum to 1"
        ),
        "note": (
            "Gamma/Beta parameters are selected using only earlier rolling-fold "
            "OOF predictions and labels conservatively dated before this fold's "
            "static cutoff. Current/later fold outcomes are never inspected. "
            "This is retrospective diagnostic calibration, not authoritative "
            "point-in-time revision evidence."
        ),
    }
    return {
        "calibration": calibration,
        "gammaShapes": gamma_shapes,
        "betaConcentrations": beta_concentrations,
        "gammaByRole": gamma_by_role,
        "betaByRole": beta_by_role,
        "calibrationOutcomeIds": set(combined["outcome_ids"]),
        "compact": {
            "basis": calibration["basis"],
            "earlierFoldOnly": True,
            "currentOrLaterFoldUsed": False,
            "sourceFolds": source_folds,
            "foldContributions": contributions,
            "validationObservations": calibration["validationObservations"],
            "validationOutcomes": calibration["validationOutcomes"],
            "targetDateMin": calibration["targetDateMin"],
            "targetDateMax": calibration["targetDateMax"],
            "defaultsApplied": False,
            "reason": calibration["reason"],
            "gammaShapes": calibration["gammaShapes"],
            "betaConcentrations": calibration["betaConcentrations"],
            "gammaShapeByRole": calibration["gammaShapeByRole"],
            "betaConcentrationByRole": calibration["betaConcentrationByRole"],
        },
    }


def run_fit_stage(args, dataset_info, db_info, existing_fit_run=None):
    started_at = time.perf_counter()
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    cases = dataset_info["cases"]
    outcomes = dataset_info["outcomes"]
    features = dataset_info["features"]
    columns = dataset_info["featureColumns"]
    manifest_dataset = dataset_info["manifest"]
    spawn = time.perf_counter()
    rolling = {
        int(block["fold"]): block
        for block in (manifest_dataset.get("rollingFolds") or [])
        if isinstance(block, dict) and block.get("fold") is not None
    }
    existing_folds = {
        int(entry["fold"]): entry
        for entry in ((existing_fit_run or {}).get("folds") or [])
        if isinstance(entry, dict) and entry.get("fold") is not None
    }
    fold_entries = []
    prior_summary = []
    for fold in args.folds:
        if existing_fit_run is not None and int(fold) in existing_folds:
            print(
                json.dumps(
                    {
                        "phase": "fold_preserved_existing",
                        "fold": int(fold),
                        "reason": "existing_fit_metadata_kept_unchanged",
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            continue
        fold_started = time.perf_counter()
        layout = fold_layout(fold, cases, manifest_dataset)
        raw_validation_outcome_id_set = {
            str(cases[index].get("outcomeId"))
            for index in layout["validationIndices"]
        }
        training_obs = build_obs(
            layout["trainingIndices"], cases, outcomes, features, columns
        )
        validation_obs = build_obs(
            layout["validationIndices"], cases, outcomes, features, columns
        )
        if training_obs["X"].shape[0] == 0:
            raise ValueError(f"fold {fold}: no eligible training observations")
        if validation_obs["X"].shape[0] == 0:
            raise ValueError(f"fold {fold}: no eligible validation observations")
        training_meta = eligible_metadata(
            training_obs,
            layout["trainingIndices"],
            cases,
            outcomes,
        )
        validation_meta = eligible_metadata(
            validation_obs,
            layout["validationIndices"],
            cases,
            outcomes,
        )
        fit_manifest = make_fit_manifest(
            layout, training_obs, args.execution_timestamp
        )
        candidate = ms.ShootingHeads(
            feature_columns=columns,
            attempt_hgb_params=ms.DEFAULT_HGB_PARAMS,
            conversion_hgb_params=ms.DEFAULT_HGB_PARAMS,
            training_cutoff=layout["staticFitCutoff"],
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            fold=fold,
            fold_window=dict(layout["spec"]),
            fold_artifact=True,
            evidence_kind=EVIDENCE_KIND,
            synthetic_only=False,
            not_real_evidence=True,
        )
        fit_started = time.perf_counter()
        candidate._fit_observations(
            training_obs,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            training_cutoff=layout["staticFitCutoff"],
            fit_manifest=fit_manifest,
            execution_timestamp=args.execution_timestamp,
        )
        fit_seconds = time.perf_counter() - fit_started
        calibration_started = time.perf_counter()
        calibration_result = calibrate_dispersion(
            layout,
            [previous for previous in range(1, fold)],
            out_root,
            raw_validation_outcome_id_set,
        )
        calibration_seconds = time.perf_counter() - calibration_started
        candidate.gamma_shapes = dict(calibration_result["gammaShapes"])
        candidate.beta_concentrations = dict(
            calibration_result["betaConcentrations"]
        )
        candidate.gamma_by_role = {
            shot: dict(values)
            for shot, values in calibration_result["gammaByRole"].items()
        }
        candidate.beta_by_role = {
            shot: dict(values)
            for shot, values in calibration_result["betaByRole"].items()
        }
        candidate.oof_calibration = calibration_result["calibration"]
        candidate.dispersion_tuning = {
            "version": DISPERSION_CALIBRATION_VERSION,
            "basis": calibration_result["calibration"]["basis"],
            "earlierFoldOnly": True,
            "currentOrLaterFoldUsed": False,
            "sourceFolds": calibration_result["calibration"]["sourceFolds"],
            "defaultsApplied": calibration_result["calibration"][
                "defaultsApplied"
            ],
            "gammaShapes": calibration_result["calibration"]["gammaShapes"],
            "betaConcentrations": calibration_result["calibration"][
                "betaConcentrations"
            ],
        }
        candidate.tuning_metadata = {
            "version": ms.FOLD_TUNING_VERSION,
            "source": "predeclared_frozen_default",
            "attemptHgbParams": ms._json_safe(candidate.attempt_hgb_params),
            "conversionHgbParams": ms._json_safe(
                candidate.conversion_hgb_params
            ),
            "selectionUsesOutcomes": False,
            "selectionUsesLaterFolds": False,
            "gridEvaluated": False,
            "note": (
                "Frozen default HGB settings are used for every fold; no "
                "fold-specific outcome-based hyperparameter search was run. "
                "Only Gamma/Beta dispersion is calibrated, using earlier-fold "
                "OOF predictions only."
            ),
        }
        candidate.training_metadata = {
            "fold": int(fold),
            "staticFitCutoff": layout["staticFitCutoff"],
            "legacyTrainEnd": layout["spec"]["trainEnd"],
            "earliestValidationOrigin": layout["earliestValidationOrigin"],
            "trainingTargetDateMax": layout["trainingTargetDateMax"],
            "trainingCaseCount": len(layout["trainingIndices"]),
            "trainingObservationCount": int(training_obs["X"].shape[0]),
            "trainingOutcomeCount": int(
                len(set(str(item) for item in training_obs["outcome_ids"]))
            ),
            "retrospectiveDiagnosticOnly": True,
            "evidenceKind": EVIDENCE_KIND,
            "notRealEvidence": True,
        }
        candidate.source_versions.update(
            {
                "datasetVersion": manifest_dataset.get("datasetVersion"),
                "splitManifestVersion": manifest_dataset.get(
                    "splitManifestVersion"
                ),
                "trainingSplit": "training",
                "legacyTrainEnd": layout["spec"]["trainEnd"],
                "earliestValidationOrigin": layout["earliestValidationOrigin"],
                "staticFitCutoff": layout["staticFitCutoff"],
                "trainingTargetDateMax": layout["trainingTargetDateMax"],
                "trainingOutcomeCount": int(
                    len({str(item) for item in training_obs["outcome_ids"]})
                ),
                "trainingCaseCount": len(layout["trainingIndices"]),
                "evidenceKind": EVIDENCE_KIND,
                "retrospectiveDiagnosticOnly": True,
                "syntheticOnly": False,
                "notRealEvidence": True,
                "minutesPolicy": (
                    "consume sibling minutes-oof shared exposure artifacts; "
                    "no independent minutes sampler"
                ),
            }
        )
        raw_validation_indices = layout["validationIndices"]
        raw_validation_case_ids = [
            str(cases[index].get("caseId")) for index in raw_validation_indices
        ]
        raw_validation_outcome_ids = [
            str(cases[index].get("outcomeId"))
            for index in raw_validation_indices
        ]
        raw_validation_target_dates = [
            case_day(cases[index]) for index in raw_validation_indices
        ]
        raw_validation_origins = [
            case_origin(cases[index]) for index in raw_validation_indices
        ]
        raw_validation_roles = [
            ms._default_role(cases[index]) for index in raw_validation_indices
        ]
        raw_validation_seeds = np.asarray(
            [
                int(cases[index].get("seed", 0) or 0)
                for index in raw_validation_indices
            ],
            dtype=np.uint64,
        )
        raw_validation_case_weights = np.asarray(
            [
                float(cases[index].get("caseWeight", 1.0))
                for index in raw_validation_indices
            ],
            dtype=float,
        )
        raw_validation_lead_offsets = np.asarray(
            [
                int(cases[index].get("originLeadOffsetDays", -1) or -1)
                for index in raw_validation_indices
            ],
            dtype=np.int16,
        )
        raw_eligibility_pairs = []
        for index in raw_validation_indices:
            case = cases[index]
            outcome = outcomes.get(str(case.get("outcomeId")))
            weight = ms._finite_float(case.get("caseWeight", 1.0), None)
            raw_eligibility_pairs.append(
                case_eligibility(case, outcome, weight)
            )
        raw_eligible_mask = np.asarray(
            [pair[0] for pair in raw_eligibility_pairs], dtype=bool
        )
        raw_eligibility_reasons = [pair[1] for pair in raw_eligibility_pairs]
        eligible_positions = np.asarray(
            validation_obs["case_indices"], dtype=int
        )
        if not np.array_equal(
            np.flatnonzero(raw_eligible_mask), eligible_positions
        ):
            raise ValueError(
                f"fold {fold}: eligibility reconstruction disagrees with "
                "build_shooting_observations"
            )
        raw_discipline = []
        raw_result_states = []
        raw_splits = []
        raw_game_ids = []
        raw_player_ids = []
        for index in raw_validation_indices:
            case = cases[index]
            outcome = outcomes.get(str(case.get("outcomeId"))) or {}
            raw_discipline.append(bool(outcome.get("disciplineVerified")))
            raw_result_states.append(str(outcome.get("resultState")))
            raw_splits.append(str(case.get("split", "")))
            raw_game_ids.append(str(case.get("gameId", "")))
            raw_player_ids.append(str(case.get("playerId", "")))
        feature_indices = ms._feature_indices(columns)
        X_all = np.ascontiguousarray(
            features[raw_validation_indices][:, feature_indices],
            dtype=np.float32,
        )
        if not np.array_equal(
            X_all[raw_eligible_mask],
            validation_obs["X"],
            equal_nan=True,
        ):
            raise ValueError(
                f"fold {fold}: full-window feature matrix disagrees with "
                "eligible observations"
            )
        prediction_started = time.perf_counter()
        prediction_all = candidate.predict_rates(
            X_all, roles=raw_validation_roles
        )
        rates_all = np.asarray(prediction_all["rates"], dtype=float)
        probabilities_all = np.asarray(
            prediction_all["probabilities"], dtype=float
        )
        prediction_seconds = time.perf_counter() - prediction_started
        if rates_all.shape != (
            len(raw_validation_indices),
            len(ms.SHOT_TYPES),
        ):
            raise ValueError(f"fold {fold}: full-window rates shape mismatch")
        if probabilities_all.shape != rates_all.shape:
            raise ValueError(
                f"fold {fold}: full-window probability shape mismatch"
            )
        rates = rates_all[raw_eligible_mask]
        probabilities = probabilities_all[raw_eligible_mask]
        if rates.shape != (
            validation_obs["X"].shape[0],
            len(ms.SHOT_TYPES),
        ):
            raise ValueError(
                f"fold {fold}: eligible rates shape mismatch"
            )
        metrics_started = time.perf_counter()
        count_dispersion_free = ms.count_head_metrics(
            validation_obs,
            rates,
            gamma_shapes={shot: math.inf for shot in ms.SHOT_TYPES},
            gamma_by_role={},
        )
        count_calibrated = ms.count_head_metrics(
            validation_obs,
            rates,
            gamma_shapes=candidate.gamma_shapes,
            gamma_by_role=candidate.gamma_by_role,
        )
        conversion_dispersion_free = ms.conversion_head_metrics(
            validation_obs,
            probabilities,
            beta_concentrations={shot: math.inf for shot in ms.SHOT_TYPES},
            beta_by_role={},
        )
        conversion_calibrated = ms.conversion_head_metrics(
            validation_obs,
            probabilities,
            beta_concentrations=candidate.beta_concentrations,
            beta_by_role=candidate.beta_by_role,
        )
        metrics_seconds = time.perf_counter() - metrics_started
        fold_dir = out_root / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        artifact_started = time.perf_counter()
        artifact_manifest = ms.save_shooting_artifact(candidate, fold_dir)
        artifact_seconds = time.perf_counter() - artifact_started
        artifact_record = {
            "dir": f"fold_{fold}",
            "manifestSha256": artifact_manifest["manifestSha256"],
            "files": {
                "artifact_manifest.json": sha256_file(
                    fold_dir / "artifact_manifest.json"
                ),
                "payload.json": sha256_file(fold_dir / "payload.json"),
                "models.pkl": sha256_file(fold_dir / "models.pkl"),
            },
            "payloadSha256": artifact_manifest["files"].get("payload.json"),
            "modelsSha256": artifact_manifest["files"].get("models.pkl"),
            "fitManifestSha256": mr.canonical_sha256(candidate.fit_manifest),
        }
        roundtrip_ok = False
        roundtrip_max_abs_diff = None
        roundtrip_error_text = None
        origin_load_ok = False
        origin_load_case = None
        origin_load_error_text = None
        try:
            loaded = ms.load_fold_shooting_artifact(fold_dir)
            loaded_prediction = loaded.predict_rates(
                validation_obs["X"], roles=validation_obs["roles"]
            )
            rate_diff = float(
                np.max(
                    np.abs(
                        np.asarray(loaded_prediction["rates"], dtype=float)
                        - rates
                    )
                )
            )
            prob_diff = float(
                np.max(
                    np.abs(
                        np.asarray(loaded_prediction["probabilities"], dtype=float)
                        - probabilities
                    )
                )
            )
            roundtrip_max_abs_diff = max(rate_diff, prob_diff)
            roundtrip_ok = roundtrip_max_abs_diff <= 1e-12
        except Exception as error:  # pragma: no cover - diagnostic only
            roundtrip_error_text = f"{type(error).__name__}: {error}"
        sample_positions = sorted(
            {
                0,
                min(1, rates.shape[0] - 1),
                rates.shape[0] - 1,
            }
        )
        try:
            sample_position = sample_positions[0]
            sample_global = layout["validationIndices"][
                int(validation_obs["case_indices"][sample_position])
            ]
            sample_case = cases[sample_global]
            ms.load_fold_shooting_artifact(
                fold_dir,
                origin=sample_case["origin"],
                target_date=sample_case["targetDate"],
                fold=fold,
                evaluated_outcome_ids=[sample_case["outcomeId"]],
            )
            origin_load_ok = True
            origin_load_case = sample_case["caseId"]
        except Exception as error:  # pragma: no cover - diagnostic only
            origin_load_error_text = f"{type(error).__name__}: {error}"
        predictions_started = time.perf_counter()
        predictions_path = fold_dir / "predictions.npz"
        observation_weights_all = np.zeros(
            len(raw_validation_indices), dtype=float
        )
        observation_weights_all[eligible_positions] = np.asarray(
            validation_obs["weights"], dtype=float
        )
        minutes_all = np.full(len(raw_validation_indices), np.nan, dtype=float)
        minutes_all[eligible_positions] = np.asarray(
            validation_obs["minutes"], dtype=float
        )
        attempts_all = np.full(
            (len(raw_validation_indices), len(ms.SHOT_TYPES)),
            -1,
            dtype=np.int64,
        )
        attempts_all[eligible_positions] = np.asarray(
            validation_obs["attempts"], dtype=np.int64
        )
        makes_all = np.full(
            (len(raw_validation_indices), len(ms.SHOT_TYPES)),
            -1,
            dtype=np.int64,
        )
        makes_all[eligible_positions] = np.asarray(
            validation_obs["makes"], dtype=np.int64
        )
        np.savez_compressed(
            predictions_path,
            caseIds=string_array(raw_validation_case_ids),
            outcomeIds=string_array(raw_validation_outcome_ids),
            targetDates=string_array(raw_validation_target_dates),
            origins=string_array(raw_validation_origins),
            gameIds=string_array(raw_game_ids),
            playerIds=string_array(raw_player_ids),
            splits=string_array(raw_splits),
            roles=string_array(raw_validation_roles),
            seeds=raw_validation_seeds,
            caseWeights=raw_validation_case_weights,
            observationWeights=observation_weights_all,
            leadOffsetDays=raw_validation_lead_offsets,
            featureRows=np.asarray(raw_validation_indices, dtype=np.int32),
            rates=rates_all,
            probabilities=probabilities_all,
            minutes=minutes_all,
            attempts=attempts_all,
            makes=makes_all,
            disciplineVerified=np.asarray(
                raw_discipline, dtype=np.uint8
            ),
            resultStates=string_array(raw_result_states),
            eligibleForGrading=raw_eligible_mask.astype(np.uint8),
            eligibilityReasons=string_array(raw_eligibility_reasons),
            fold=np.full(len(raw_validation_indices), fold, dtype=np.int16),
        )
        compact_records = []
        for position in range(len(raw_validation_indices)):
            role_name = str(raw_validation_roles[position])
            gamma_for_role = {
                shot: candidate.gamma_by_role.get(shot, {}).get(
                    role_name, candidate.gamma_shapes[shot]
                )
                for shot in ms.SHOT_TYPES
            }
            beta_for_role = {
                shot: candidate.beta_by_role.get(shot, {}).get(
                    role_name, candidate.beta_concentrations[shot]
                )
                for shot in ms.SHOT_TYPES
            }
            compact_records.append(
                {
                    "caseId": raw_validation_case_ids[position],
                    "outcomeId": raw_validation_outcome_ids[position],
                    "targetDate": raw_validation_target_dates[position],
                    "origin": raw_validation_origins[position],
                    "fold": int(fold),
                    "seed": int(raw_validation_seeds[position]),
                    "role": role_name,
                    "caseWeight": float(
                        raw_validation_case_weights[position]
                    ),
                    "observationWeight": float(
                        observation_weights_all[position]
                    ),
                    "ratesPerMinute": {
                        shot: float(rates_all[position, index])
                        for index, shot in enumerate(ms.SHOT_TYPES)
                    },
                    "conversionProbabilities": {
                        shot: float(probabilities_all[position, index])
                        for index, shot in enumerate(ms.SHOT_TYPES)
                    },
                    "gammaShapes": ms._encode_map(gamma_for_role),
                    "betaConcentrations": ms._encode_map(beta_for_role),
                    "trainingCutoff": layout["staticFitCutoff"],
                    "artifactManifestSha256": artifact_record["manifestSha256"],
                    "disciplineVerified": bool(raw_discipline[position]),
                    "eligibleForGrading": bool(raw_eligible_mask[position]),
                    "eligibilityReason": raw_eligibility_reasons[position],
                    "resultState": raw_result_states[position],
                    "retrospectiveDiagnosticOnly": True,
                    "authoritative": False,
                }
            )
        compact_path = fold_dir / "predictions_compact.jsonl.gz"
        write_gzip_jsonl(compact_path, compact_records)
        predictions_seconds = time.perf_counter() - predictions_started
        training_outcome_ids = {
            str(item) for item in training_obs["outcome_ids"]
        }
        validation_outcome_ids = {
            str(item) for item in validation_obs["outcome_ids"]
        }
        training_case_ids = {str(item) for item in training_obs["case_ids"]}
        validation_case_ids = {str(item) for item in validation_obs["case_ids"]}
        raw_validation_case_id_set = set(raw_validation_case_ids)
        training_origin_max = (
            max(
                (replay.parse_timestamp(origin) for origin in training_meta["origins"]),
                default=None,
            )
        )
        training_origin_max_text = (
            training_origin_max.isoformat() if training_origin_max else None
        )
        validation_origin_min = (
            min(
                (replay.parse_timestamp(origin) for origin in validation_meta["origins"]),
                default=None,
            )
        )
        validation_origin_min_text = (
            validation_origin_min.isoformat() if validation_origin_min else None
        )
        calibration_outcome_ids = calibration_result["calibrationOutcomeIds"]
        checks = {
            "staticCutoffStrictlyBeforeEarliestValidationOrigin": (
                replay.parse_timestamp(layout["staticFitCutoff"])
                < replay.parse_timestamp(layout["earliestValidationOrigin"])
            ),
            "staticCutoffAtOrBeforeFoldTrainEnd": (
                str(layout["cutoffRes"]["latestIncludedDate"])
                <= str(layout["spec"]["trainEnd"])[:10]
            ),
            "trainingTargetDatesAtOrBeforeConservativeCap": (
                max(training_obs["dates"]) <= layout["trainingTargetDateMax"]
            ),
            "trainingOriginsStrictlyBeforeStaticCutoff": (
                training_origin_max is not None
                and training_origin_max < layout["cutoffDt"]
            ),
            "validationTargetDatesInsideFoldWindow": all(
                layout["spec"]["validationStart"]
                <= day
                <= layout["spec"]["validationEnd"]
                for day in raw_validation_target_dates
            ),
            "trainingValidationOutcomeIdsDisjoint": not (
                training_outcome_ids & raw_validation_outcome_id_set
            ),
            "trainingValidationCaseIdsDisjoint": not (
                training_case_ids & raw_validation_case_id_set
            ),
            "calibrationEarlierFoldsOnly": all(
                int(source_fold) < int(fold)
                for source_fold in calibration_result["calibration"][
                    "sourceFolds"
                ]
            ),
            "calibrationOutcomesDisjointFromCurrentValidation": not (
                calibration_outcome_ids & raw_validation_outcome_id_set
            ),
            "calibrationOutcomesFromEarlierFoldsOnly": True,
            "caseIdsUniqueWithinFold": len(raw_validation_case_id_set)
            == len(raw_validation_case_ids),
            "outcomeOriginPairsUniqueWithinFold": len(
                {
                    (str(outcome), str(origin))
                    for outcome, origin in zip(
                        raw_validation_outcome_ids,
                        raw_validation_origins,
                    )
                }
            )
            == len(raw_validation_case_ids),
            "eligibleSubsetAlignment": True,
            "predictionCaseCountMatchesRawWindow": len(
                raw_validation_indices
            )
            == len(layout["validationIndices"]),
            "eligibleRatesShapeMatchesValidationObs": rates.shape
            == (validation_obs["X"].shape[0], len(ms.SHOT_TYPES)),
            "ratesShapeMatchesFullValidationWindow": rates_all.shape
            == (len(raw_validation_indices), len(ms.SHOT_TYPES)),
            "probabilitiesShapeMatchesFullValidationWindow": probabilities_all.shape
            == rates_all.shape,
            "ratesFinite": bool(np.isfinite(rates_all).all()),
            "probabilitiesFinite": bool(
                np.isfinite(probabilities_all).all()
            ),
            "artifactRoundTripExact": roundtrip_ok,
            "artifactOriginValidationPassed": origin_load_ok,
        }
        if calibration_result["calibration"]["sourceFolds"]:
            checks["calibrationTargetDatesAtOrBeforeCurrentCap"] = (
                calibration_result["calibration"]["targetDateMax"]
                <= layout["trainingTargetDateMax"]
            )
            checks["calibrationTargetDatesBeforeCurrentValidationStart"] = (
                calibration_result["calibration"]["targetDateMax"]
                < layout["spec"]["validationStart"]
            )
        else:
            checks["calibrationTargetDatesAtOrBeforeCurrentCap"] = True
            checks["calibrationTargetDatesBeforeCurrentValidationStart"] = True
        fold_metadata = {
            "fold": int(fold),
            "foldWindow": dict(layout["spec"]),
            "foldSpec": dict(layout["spec"]),
            "legacyTrainEnd": layout["spec"]["trainEnd"],
            "validationStart": layout["spec"]["validationStart"],
            "validationEnd": layout["spec"]["validationEnd"],
            "earliestValidationOrigin": layout["earliestValidationOrigin"],
            "staticFitCutoff": layout["staticFitCutoff"],
            "staticFitCutoffBoundary": layout["cutoffRes"]["boundary"],
            "staticFitCutoffSemantics": layout["cutoffRes"]["semantics"],
            "staticFitCutoffDateOnly": layout["cutoffRes"]["dateOnly"],
            "staticFitCutoffLatestIncludedDate": layout["cutoffRes"][
                "latestIncludedDate"
            ],
            "trainingTargetDateMax": layout["trainingTargetDateMax"],
            "cutoffRule": (
                "min(earliest validation ORIGIN - 1 microsecond, fold trainEnd "
                "end-of-day - 1 microsecond); training labels conservatively "
                "capped at static cutoff latestIncludedDate - 1 day"
            ),
            "evidenceKind": EVIDENCE_KIND,
            "retrospectiveDiagnosticOnly": True,
            "authoritative": False,
            "activationAllowed": False,
            "training": {
                "rawDateWindowCaseCount": len(layout["rawTrainingWindowIndices"]),
                "splitTrainingWindowCaseCount": len(
                    layout["splitTrainingWindowIndices"]
                ),
                "nonTrainingSplitWindowCaseCount": len(
                    layout["nonTrainingWindowIndices"]
                ),
                "conservativeTargetCapExcludedCaseCount": len(
                    layout["targetCapExcludedIndices"]
                ),
                "originNotBeforeStaticCutoffExcludedCaseCount": len(
                    layout["originExcludedIndices"]
                ),
                "fitInputCaseCount": len(layout["trainingIndices"]),
                "fitInputSplitCounts": dict(
                    Counter(
                        str(cases[index].get("split"))
                        for index in layout["trainingIndices"]
                    )
                ),
                "rawWindowSplitCounts": dict(
                    Counter(
                        str(cases[index].get("split"))
                        for index in layout["rawTrainingWindowIndices"]
                    )
                ),
                "diagnostics": training_obs["diagnostics"],
                "outcomeCount": int(len(training_outcome_ids)),
                "observationCount": int(training_obs["X"].shape[0]),
                "targetDateMin": min(training_obs["dates"]),
                "targetDateMax": max(training_obs["dates"]),
                "originMax": training_origin_max_text,
                "discipline": discipline_counts(training_obs, outcomes),
                "caseIdsSha256": mr.canonical_sha256(
                    sorted(training_case_ids)
                ),
                "outcomeIdsSha256": mr.canonical_sha256(
                    sorted(training_outcome_ids)
                ),
                "weightedObservations": float(training_obs["weights"].sum()),
            },
            "validation": {
                "rawDateWindowCaseCount": len(layout["validationIndices"]),
                "rawDateWindowOutcomeCount": int(
                    len({str(cases[index].get("outcomeId")) for index in layout["validationIndices"]})
                ),
                "datasetManifestValidationCaseCount": (
                    (rolling.get(int(fold)) or {}).get("validationCaseCount")
                ),
                "datasetManifestValidationOutcomeCount": (
                    (rolling.get(int(fold)) or {}).get("validationOutcomeCount")
                ),
                "diagnostics": validation_obs["diagnostics"],
                "eligibleObservationCount": int(
                    validation_obs["X"].shape[0]
                ),
                "eligibleOutcomeCount": int(len(validation_outcome_ids)),
                "predictionCaseCount": int(len(raw_validation_indices)),
                "eligibleGradingCaseCount": int(raw_eligible_mask.sum()),
                "eligibilityReasonCounts": dict(
                    Counter(raw_eligibility_reasons)
                ),
                "targetDateMin": min(validation_obs["dates"]),
                "targetDateMax": max(validation_obs["dates"]),
                "rawTargetDateMin": min(raw_validation_target_dates),
                "rawTargetDateMax": max(raw_validation_target_dates),
                "originMin": validation_origin_min_text,
                "rawOriginMin": layout["earliestValidationOrigin"],
                "originMax": max(
                    validation_meta["origins"], key=replay.parse_timestamp
                ),
                "rawOriginMax": max(
                    raw_validation_origins, key=replay.parse_timestamp
                ),
                "discipline": discipline_counts(validation_obs, outcomes),
                "caseIdsSha256": mr.canonical_sha256(
                    sorted(validation_case_ids)
                ),
                "outcomeIdsSha256": mr.canonical_sha256(
                    sorted(validation_outcome_ids)
                ),
                "rawCaseIdsSha256": mr.canonical_sha256(
                    sorted(raw_validation_case_id_set)
                ),
                "rawOutcomeIdsSha256": mr.canonical_sha256(
                    sorted(raw_validation_outcome_id_set)
                ),
                "weightedObservations": float(validation_obs["weights"].sum()),
            },
            "fit": {
                "attemptHeadFallbacks": {
                    shot: bool(candidate.attempt_heads[shot].get("fallback"))
                    for shot in ms.SHOT_TYPES
                },
                "conversionHeadFallbacks": {
                    shot: bool(
                        candidate.conversion_heads[shot].get("fallback")
                    )
                    for shot in ms.SHOT_TYPES
                },
                "headReasons": {
                    shot: {
                        "attempt": candidate.attempt_heads[shot].get(
                            "reason"
                        ),
                        "conversion": candidate.conversion_heads[shot].get(
                            "reason"
                        ),
                    }
                    for shot in ms.SHOT_TYPES
                },
                "attemptHgbParams": candidate.attempt_hgb_params,
                "conversionHgbParams": candidate.conversion_hgb_params,
                "fitManifestSha256": mr.canonical_sha256(
                    candidate.fit_manifest
                ),
            },
            "calibration": calibration_result["calibration"],
            "calibrationCompact": calibration_result["compact"],
            "metrics": {
                "countDispersionFree": ms._json_safe(count_dispersion_free),
                "countCalibrated": ms._json_safe(count_calibrated),
                "conversionDispersionFree": ms._json_safe(
                    conversion_dispersion_free
                ),
                "conversionCalibrated": ms._json_safe(conversion_calibrated),
            },
            "artifact": artifact_record,
            "artifactLoad": {
                "roundTripExact": roundtrip_ok,
                "roundTripMaxAbsDiff": roundtrip_max_abs_diff,
                "roundTripError": roundtrip_error_text,
                "originValidationPassed": origin_load_ok,
                "originValidationCaseId": origin_load_case,
                "originValidationError": origin_load_error_text,
            },
            "predictions": {
                "npz": f"fold_{fold}/predictions.npz",
                "npzSha256": sha256_file(predictions_path),
                "compact": f"fold_{fold}/predictions_compact.jsonl.gz",
                "compactSha256": sha256_file(compact_path),
                "caseCount": int(len(raw_validation_indices)),
                "eligibleGradingCaseCount": int(raw_eligible_mask.sum()),
                "outcomeCount": int(len(validation_outcome_ids)),
                "rawOutcomeCount": int(len(raw_validation_outcome_id_set)),
                "ratesSha256": mr.canonical_sha256(rates_all.tolist()),
                "probabilitiesSha256": mr.canonical_sha256(
                    probabilities_all.tolist()
                ),
            },
            "checks": checks,
            "timingsSeconds": {
                "foldTotal": round(time.perf_counter() - fold_started, 3),
                "fit": round(fit_seconds, 3),
                "calibration": round(calibration_seconds, 3),
                "prediction": round(prediction_seconds, 3),
                "metrics": round(metrics_seconds, 3),
                "artifactSave": round(artifact_seconds, 3),
                "predictionsSave": round(predictions_seconds, 3),
            },
        }
        write_json(fold_dir / "fold_metadata.json", fold_metadata)
        fold_entries.append(fold_metadata)
        prior_summary.append(
            {
                "fold": int(fold),
                "staticFitCutoff": layout["staticFitCutoff"],
                "validationCaseCount": len(validation_obs["case_ids"]),
                "artifactManifestSha256": artifact_record["manifestSha256"],
            }
        )
        print(
            json.dumps(
                {
                    "phase": "fold_fitted",
                    "fold": int(fold),
                    "staticFitCutoff": layout["staticFitCutoff"],
                    "trainingOutcomes": len(training_outcome_ids),
                    "trainingObservations": int(training_obs["X"].shape[0]),
                    "validationObservations": int(rates.shape[0]),
                    "defaultsApplied": calibration_result["calibration"][
                        "defaultsApplied"
                    ],
                    "seconds": round(time.perf_counter() - fold_started, 2),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        del candidate
        if "loaded" in locals():
            del loaded
        gc.collect()
    if existing_fit_run is not None:
        combined_folds = dict(existing_folds)
        for entry in fold_entries:
            combined_folds[int(entry["fold"])] = entry
        fold_entries = [
            combined_folds[key] for key in sorted(combined_folds)
        ]
    command_history = list(
        (existing_fit_run or {}).get("commandHistory") or []
    )
    if (
        existing_fit_run is not None
        and existing_fit_run.get("command")
        and existing_fit_run["command"] not in command_history
    ):
        command_history.append(existing_fit_run["command"])
    if args.command not in command_history:
        command_history.append(args.command)
    run_fit = {
        "runVersion": FIT_RUN_VERSION,
        "stage": "fit_extend" if existing_fit_run is not None else "fit",
        "command": args.command,
        "commandHistory": command_history,
        "argv": list(sys.argv),
        "executable": sys.executable,
        "environment": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "PYTHONDONTWRITEBYTECODE",
            )
        },
        "executionTimestamp": args.execution_timestamp,
        "evidenceKind": EVIDENCE_KIND,
        "retrospectiveDiagnosticOnly": True,
        "authoritative": False,
        "activationAllowed": False,
        "syntheticOnly": False,
        "notRealEvidence": True,
        "datasetDir": str(args.dataset),
        "datasetFiles": dataset_info["files"],
        "datasetManifestKeyFacts": {
            "datasetVersion": manifest_dataset.get("datasetVersion"),
            "featureVersion": manifest_dataset.get("featureVersion"),
            "featureContractVersion": manifest_dataset.get(
                "featureContractVersion"
            ),
            "splitManifestVersion": manifest_dataset.get(
                "splitManifestVersion"
            ),
            "scoringVersion": manifest_dataset.get("scoringVersion"),
            "caseUniverseVersion": manifest_dataset.get(
                "caseUniverseVersion"
            ),
            "retiredLeakedColumns": manifest_dataset.get(
                "retiredLeakedColumns"
            ),
        },
        "db": db_info,
        "featureVersion": mf.FEATURE_VERSION,
        "featureColumnsSha256": mr.canonical_sha256(
            list(dataset_info["featureColumns"])
        ),
        "scoringVersion": manifest_dataset.get("scoringVersion"),
        "scoringWeights": dict(mr.PRIMARY_WEIGHTS),
        "protocol": {
            "staticFitCutoff": (
                "earliest validation origin - 1 microsecond, capped by fold "
                "trainEnd end-of-day - 1 microsecond"
            ),
            "trainingLabelCap": (
                "training targetDate <= static cutoff latestIncludedDate - 1 day "
                "(conservative retrospective proxy; no authoritative revision "
                "known_from evidence exists in v2-diagnostic-full)"
            ),
            "trainingOriginRule": "training case origin strictly before static fit cutoff",
            "trainingMembership": (
                "all earlier cases (any split) with origin strictly before the "
                "static cutoff and targetDate <= conservative cap; per-fold "
                "fitInputSplitCounts record training/development composition "
                "(folds 1-4 have only training-split cases before their cutoffs)"
            ),
            "eligibility": (
                "training and grading require outcome playedVerified, positive "
                "minutes and valid box; status override excluded; zero-attempt "
                "rows retained"
            ),
            "predictionCoverage": (
                "all raw validation-window cases (all origins) receive "
                "rates/probabilities and, when shared exposure exists, 320 "
                "draws; eligibleForGrading + eligibilityReason flags mark the "
                "verified played positive-minute valid-box subset used for "
                "metrics and dispersion calibration"
            ),
            "weighting": (
                "per-outcome eligible origins sum to 1 via ms._per_outcome_weights"
            ),
            "model": (
                "legacy boosted shooting attempt/conversion heads with frozen "
                "DEFAULT_HGB_PARAMS; no outcome-based hyperparameter search"
            ),
            "dispersion": (
                "fold f uses only folds < f OOF predictions whose labels are "
                "conservatively dated <= static cutoff latestIncludedDate - 1 "
                "day; fold 1 uses explicit Poisson/Binomial defaults"
            ),
            "predictionInputs": "pregame feature matrix only; target minutes/attempts/makes never enter prediction",
            "targetsForGradingOnly": "realized minutes/attempts/makes used only by count/conversion metrics",
            "source": "legacy lower-level APIs because corrected A09b runner fails closed on missing inputProvenance",
        },
        "folds": fold_entries,
        "fitFolds": [int(entry["fold"]) for entry in fold_entries],
        "blockedFolds": [],
        "sourceContract": {
            "correctedFoldRunnerAttempted": False,
            "reason": (
                "v2-diagnostic-full cases have no inputProvenance; "
                "mr._classify_case_input returns category "
                "missing_input_provenance; the dataset manifest also declares "
                "legacy splitManifestVersion part2-task1-split-manifest-2 "
                "rather than corrected pit-ml-split-manifest-3. The corrected "
                "A09b runner requires authoritative per-case provenance and "
                "corrected split/fit manifests, so it fails closed"
            ),
            "legacyApisUsed": [
                "ml_shooting.build_shooting_observations",
                "ml_shooting._per_outcome_weights",
                "ml_shooting._apply_obs_weights",
                "ml_shooting.tune_gamma_dispersion",
                "ml_shooting.tune_beta_concentration",
                "ml_shooting.ShootingHeads._fit_observations",
                "ml_shooting.save_shooting_artifact",
                "ml_shooting.load_fold_shooting_artifact",
                "ml_shooting.simulate_shooting_draws",
            ],
        },
        "timingsSeconds": {
            "stageTotal": round(time.perf_counter() - started_at, 3),
            "datasetAlreadyLoadedSeconds": round(spawn - started_at, 3),
        },
    }
    write_json(out_root / "run_fit.json", run_fit)
    return run_fit


def run_diagnostic_stage(args, dataset_info, db_info):
    """Fit/export the separate already-inspected reserved_diagnostic block."""
    started_at = time.perf_counter()
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    diag_dir = out_root / "diagnostic"
    diag_dir.mkdir(parents=True, exist_ok=True)
    cases = dataset_info["cases"]
    outcomes = dataset_info["outcomes"]
    features = dataset_info["features"]
    columns = dataset_info["featureColumns"]
    manifest_dataset = dataset_info["manifest"]
    layout = diagnostic_layout(cases, manifest_dataset)
    training_obs = build_obs(
        layout["trainingIndices"], cases, outcomes, features, columns
    )
    validation_obs = build_obs(
        layout["validationIndices"], cases, outcomes, features, columns
    )
    if training_obs["X"].shape[0] == 0:
        raise ValueError("diagnostic block: no eligible training observations")
    if validation_obs["X"].shape[0] == 0:
        raise ValueError("diagnostic block: no eligible validation observations")
    training_meta = eligible_metadata(
        training_obs, layout["trainingIndices"], cases, outcomes
    )
    validation_meta = eligible_metadata(
        validation_obs, layout["validationIndices"], cases, outcomes
    )
    raw_validation_outcome_id_set = {
        str(cases[index].get("outcomeId"))
        for index in layout["validationIndices"]
    }
    fit_manifest = make_fit_manifest(
        layout, training_obs, args.execution_timestamp
    )
    candidate = ms.ShootingHeads(
        feature_columns=columns,
        attempt_hgb_params=ms.DEFAULT_HGB_PARAMS,
        conversion_hgb_params=ms.DEFAULT_HGB_PARAMS,
        training_cutoff=layout["staticFitCutoff"],
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        fold=None,
        fold_artifact=False,
        evidence_kind=EVIDENCE_KIND,
        synthetic_only=False,
        not_real_evidence=True,
    )
    fit_started = time.perf_counter()
    candidate._fit_observations(
        training_obs,
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        training_cutoff=layout["staticFitCutoff"],
        fit_manifest=fit_manifest,
        execution_timestamp=args.execution_timestamp,
    )
    fit_seconds = time.perf_counter() - fit_started
    calibration_started = time.perf_counter()
    calibration_result = calibrate_dispersion(
        layout,
        [1, 2, 3, 4],
        out_root,
        raw_validation_outcome_id_set,
    )
    calibration_seconds = time.perf_counter() - calibration_started
    candidate.gamma_shapes = dict(calibration_result["gammaShapes"])
    candidate.beta_concentrations = dict(
        calibration_result["betaConcentrations"]
    )
    candidate.gamma_by_role = {
        shot: dict(values)
        for shot, values in calibration_result["gammaByRole"].items()
    }
    candidate.beta_by_role = {
        shot: dict(values)
        for shot, values in calibration_result["betaByRole"].items()
    }
    candidate.oof_calibration = calibration_result["calibration"]
    candidate.dispersion_tuning = {
        "version": DISPERSION_CALIBRATION_VERSION,
        "basis": calibration_result["calibration"]["basis"],
        "earlierFoldOnly": True,
        "currentOrLaterFoldUsed": False,
        "sourceFolds": calibration_result["calibration"]["sourceFolds"],
        "defaultsApplied": calibration_result["calibration"][
            "defaultsApplied"
        ],
        "gammaShapes": calibration_result["calibration"]["gammaShapes"],
        "betaConcentrations": calibration_result["calibration"][
            "betaConcentrations"
        ],
        "diagnosticBlock": True,
    }
    candidate.tuning_metadata = {
        "version": ms.FOLD_TUNING_VERSION,
        "source": "predeclared_frozen_default",
        "attemptHgbParams": ms._json_safe(candidate.attempt_hgb_params),
        "conversionHgbParams": ms._json_safe(
            candidate.conversion_hgb_params
        ),
        "selectionUsesOutcomes": False,
        "selectionUsesLaterFolds": False,
        "gridEvaluated": False,
        "note": (
            "Diagnostic block uses frozen default HGB settings; only "
            "Gamma/Beta dispersion is calibrated from earlier fold OOF "
            "predictions whose labels are conservatively dated at or before "
            "the diagnostic cutoff minus one day."
        ),
    }
    candidate.training_metadata = {
        "blockType": DIAGNOSTIC_BLOCK_LABEL,
        "label": layout["label"],
        "staticFitCutoff": layout["staticFitCutoff"],
        "trainingTargetDateMax": layout["trainingTargetDateMax"],
        "trainingCaseCount": len(layout["trainingIndices"]),
        "trainingObservationCount": int(training_obs["X"].shape[0]),
        "trainingOutcomeCount": int(
            len({str(item) for item in training_obs["outcome_ids"]})
        ),
        "alreadyInspectedDevelopmentDiagnostic": True,
        "notPartOfFolds1To6": True,
        "notUntouchedHoldout": True,
        "retrospectiveDiagnosticOnly": True,
        "evidenceKind": EVIDENCE_KIND,
        "notRealEvidence": True,
    }
    candidate.source_versions.update(
        {
            "datasetVersion": manifest_dataset.get("datasetVersion"),
            "splitManifestVersion": manifest_dataset.get(
                "splitManifestVersion"
            ),
            "blockType": DIAGNOSTIC_BLOCK_LABEL,
            "validationStart": DIAGNOSTIC_WINDOW[0],
            "validationEnd": DIAGNOSTIC_WINDOW[1],
            "staticFitCutoff": layout["staticFitCutoff"],
            "trainingTargetDateMax": layout["trainingTargetDateMax"],
            "trainingOutcomeCount": int(
                len({str(item) for item in training_obs["outcome_ids"]})
            ),
            "trainingCaseCount": len(layout["trainingIndices"]),
            "alreadyInspectedDevelopmentDiagnostic": True,
            "notPartOfFolds1To6": True,
            "notUntouchedHoldout": True,
            "evidenceKind": EVIDENCE_KIND,
            "retrospectiveDiagnosticOnly": True,
            "syntheticOnly": False,
            "notRealEvidence": True,
            "minutesPolicy": (
                "consume sibling minutes-oof diagnostic shared exposure "
                "artifacts; no independent minutes sampler"
            ),
        }
    )
    # Full-window diagnostic predictions.
    raw_validation_indices = layout["validationIndices"]
    raw_validation_case_ids = [
        str(cases[index].get("caseId")) for index in raw_validation_indices
    ]
    raw_validation_outcome_ids = [
        str(cases[index].get("outcomeId"))
        for index in raw_validation_indices
    ]
    raw_validation_target_dates = [
        case_day(cases[index]) for index in raw_validation_indices
    ]
    raw_validation_origins = [
        case_origin(cases[index]) for index in raw_validation_indices
    ]
    raw_validation_roles = [
        ms._default_role(cases[index]) for index in raw_validation_indices
    ]
    raw_validation_seeds = np.asarray(
        [
            int(cases[index].get("seed", 0) or 0)
            for index in raw_validation_indices
        ],
        dtype=np.uint64,
    )
    raw_validation_case_weights = np.asarray(
        [
            float(cases[index].get("caseWeight", 1.0))
            for index in raw_validation_indices
        ],
        dtype=float,
    )
    raw_validation_lead_offsets = np.asarray(
        [
            int(cases[index].get("originLeadOffsetDays", -1) or -1)
            for index in raw_validation_indices
        ],
        dtype=np.int16,
    )
    raw_eligibility_pairs = []
    for index in raw_validation_indices:
        case = cases[index]
        outcome = outcomes.get(str(case.get("outcomeId")))
        weight = ms._finite_float(case.get("caseWeight", 1.0), None)
        raw_eligibility_pairs.append(case_eligibility(case, outcome, weight))
    raw_eligible_mask = np.asarray(
        [pair[0] for pair in raw_eligibility_pairs], dtype=bool
    )
    raw_eligibility_reasons = [pair[1] for pair in raw_eligibility_pairs]
    eligible_positions = np.asarray(validation_obs["case_indices"], dtype=int)
    if not np.array_equal(
        np.flatnonzero(raw_eligible_mask), eligible_positions
    ):
        raise ValueError(
            "diagnostic block: eligibility reconstruction disagrees with "
            "build_shooting_observations"
        )
    raw_discipline = []
    raw_result_states = []
    raw_splits = []
    raw_game_ids = []
    raw_player_ids = []
    for index in raw_validation_indices:
        case = cases[index]
        outcome = outcomes.get(str(case.get("outcomeId"))) or {}
        raw_discipline.append(bool(outcome.get("disciplineVerified")))
        raw_result_states.append(str(outcome.get("resultState")))
        raw_splits.append(str(case.get("split", "")))
        raw_game_ids.append(str(case.get("gameId", "")))
        raw_player_ids.append(str(case.get("playerId", "")))
    feature_indices = ms._feature_indices(columns)
    X_all = np.ascontiguousarray(
        features[raw_validation_indices][:, feature_indices], dtype=np.float32
    )
    if not np.array_equal(
        X_all[raw_eligible_mask], validation_obs["X"], equal_nan=True
    ):
        raise ValueError(
            "diagnostic block: full-window feature matrix disagrees with "
            "eligible observations"
        )
    prediction_started = time.perf_counter()
    prediction_all = candidate.predict_rates(
        X_all, roles=raw_validation_roles
    )
    rates_all = np.asarray(prediction_all["rates"], dtype=float)
    probabilities_all = np.asarray(
        prediction_all["probabilities"], dtype=float
    )
    prediction_seconds = time.perf_counter() - prediction_started
    if rates_all.shape != (
        len(raw_validation_indices),
        len(ms.SHOT_TYPES),
    ):
        raise ValueError("diagnostic block: full-window rates shape mismatch")
    if probabilities_all.shape != rates_all.shape:
        raise ValueError(
            "diagnostic block: full-window probability shape mismatch"
        )
    rates = rates_all[raw_eligible_mask]
    probabilities = probabilities_all[raw_eligible_mask]
    metrics_started = time.perf_counter()
    count_dispersion_free = ms.count_head_metrics(
        validation_obs,
        rates,
        gamma_shapes={shot: math.inf for shot in ms.SHOT_TYPES},
        gamma_by_role={},
    )
    count_calibrated = ms.count_head_metrics(
        validation_obs,
        rates,
        gamma_shapes=candidate.gamma_shapes,
        gamma_by_role=candidate.gamma_by_role,
    )
    conversion_dispersion_free = ms.conversion_head_metrics(
        validation_obs,
        probabilities,
        beta_concentrations={shot: math.inf for shot in ms.SHOT_TYPES},
        beta_by_role={},
    )
    conversion_calibrated = ms.conversion_head_metrics(
        validation_obs,
        probabilities,
        beta_concentrations=candidate.beta_concentrations,
        beta_by_role=candidate.beta_by_role,
    )
    metrics_seconds = time.perf_counter() - metrics_started
    artifact_started = time.perf_counter()
    artifact_manifest = ms.save_shooting_artifact(candidate, diag_dir)
    annotated_manifest = annotate_saved_artifact(
        diag_dir,
        {
            "evidenceKind": EVIDENCE_KIND,
            "syntheticOnly": False,
            "notRealEvidence": True,
            "retrospectiveDiagnosticOnly": True,
            "blockType": DIAGNOSTIC_BLOCK_LABEL,
            "diagnosticBlock": {
                "block": "reserved_diagnostic",
                "validationStart": DIAGNOSTIC_WINDOW[0],
                "validationEnd": DIAGNOSTIC_WINDOW[1],
                "staticFitCutoff": layout["staticFitCutoff"],
                "trainingTargetDateMax": layout["trainingTargetDateMax"],
                "label": layout["label"],
                "alreadyInspectedDevelopmentDiagnostic": True,
                "notPartOfFolds1To6": True,
                "notUntouchedHoldout": True,
            },
            "oofCalibration": calibration_result["calibration"],
            "tuningMetadata": candidate.tuning_metadata,
            "trainingMetadata": candidate.training_metadata,
            "dispersionBasis": (
                "earlier_oof_predictions_retrospective_diagnostic"
            ),
        },
    )
    artifact_seconds = time.perf_counter() - artifact_started
    artifact_record = {
        "dir": "diagnostic",
        "artifactKind": "legacy_part2_task5_shooting_artifact",
        "payloadVersion": "part2-task5-shooting-artifact-2",
        "nonFoldDiagnosticArtifact": True,
        "manifestSha256": annotated_manifest["manifestSha256"],
        "files": {
            "artifact_manifest.json": sha256_file(
                diag_dir / "artifact_manifest.json"
            ),
            "payload.json": sha256_file(diag_dir / "payload.json"),
            "models.pkl": sha256_file(diag_dir / "models.pkl"),
        },
        "payloadSha256": annotated_manifest["files"].get("payload.json"),
        "modelsSha256": annotated_manifest["files"].get("models.pkl"),
        "fitManifestSha256": mr.canonical_sha256(candidate.fit_manifest),
    }
    roundtrip_ok = False
    roundtrip_max_abs_diff = None
    roundtrip_error_text = None
    origin_load_ok = False
    origin_load_case = None
    origin_load_error_text = None
    try:
        loaded = ms.load_shooting_artifact(diag_dir)
        loaded_prediction = loaded.predict_rates(
            validation_obs["X"], roles=validation_obs["roles"]
        )
        rate_diff = float(
            np.max(
                np.abs(
                    np.asarray(loaded_prediction["rates"], dtype=float) - rates
                )
            )
        )
        prob_diff = float(
            np.max(
                np.abs(
                    np.asarray(
                        loaded_prediction["probabilities"], dtype=float
                    )
                    - probabilities
                )
            )
        )
        roundtrip_max_abs_diff = max(rate_diff, prob_diff)
        roundtrip_ok = roundtrip_max_abs_diff <= 1e-12
    except Exception as error:  # pragma: no cover - diagnostic only
        roundtrip_error_text = f"{type(error).__name__}: {error}"
    try:
        sample_position = int(validation_obs["case_indices"][0])
        sample_index = raw_validation_indices[sample_position]
        sample_case = cases[sample_index]
        ms.load_shooting_artifact(
            diag_dir,
            origin=sample_case["origin"],
            target_date=sample_case["targetDate"],
            evaluated_outcome_ids=[sample_case["outcomeId"]],
        )
        origin_load_ok = True
        origin_load_case = sample_case["caseId"]
    except Exception as error:  # pragma: no cover - diagnostic only
        origin_load_error_text = f"{type(error).__name__}: {error}"
    predictions_started = time.perf_counter()
    predictions_path = diag_dir / "predictions.npz"
    observation_weights_all = np.zeros(
        len(raw_validation_indices), dtype=float
    )
    observation_weights_all[eligible_positions] = np.asarray(
        validation_obs["weights"], dtype=float
    )
    minutes_all = np.full(len(raw_validation_indices), np.nan, dtype=float)
    minutes_all[eligible_positions] = np.asarray(
        validation_obs["minutes"], dtype=float
    )
    attempts_all = np.full(
        (len(raw_validation_indices), len(ms.SHOT_TYPES)),
        -1,
        dtype=np.int64,
    )
    attempts_all[eligible_positions] = np.asarray(
        validation_obs["attempts"], dtype=np.int64
    )
    makes_all = np.full(
        (len(raw_validation_indices), len(ms.SHOT_TYPES)),
        -1,
        dtype=np.int64,
    )
    makes_all[eligible_positions] = np.asarray(
        validation_obs["makes"], dtype=np.int64
    )
    np.savez_compressed(
        predictions_path,
        caseIds=string_array(raw_validation_case_ids),
        outcomeIds=string_array(raw_validation_outcome_ids),
        targetDates=string_array(raw_validation_target_dates),
        origins=string_array(raw_validation_origins),
        gameIds=string_array(raw_game_ids),
        playerIds=string_array(raw_player_ids),
        splits=string_array(raw_splits),
        roles=string_array(raw_validation_roles),
        seeds=raw_validation_seeds,
        caseWeights=raw_validation_case_weights,
        observationWeights=observation_weights_all,
        leadOffsetDays=raw_validation_lead_offsets,
        featureRows=np.asarray(raw_validation_indices, dtype=np.int32),
        rates=rates_all,
        probabilities=probabilities_all,
        minutes=minutes_all,
        attempts=attempts_all,
        makes=makes_all,
        disciplineVerified=np.asarray(raw_discipline, dtype=np.uint8),
        resultStates=string_array(raw_result_states),
        eligibleForGrading=raw_eligible_mask.astype(np.uint8),
        eligibilityReasons=string_array(raw_eligibility_reasons),
        fold=np.zeros(len(raw_validation_indices), dtype=np.int16),
        block=string_array(
            ["reserved_diagnostic"] * len(raw_validation_indices)
        ),
    )
    compact_records = []
    for position in range(len(raw_validation_indices)):
        role_name = str(raw_validation_roles[position])
        gamma_for_role = {
            shot: candidate.gamma_by_role.get(shot, {}).get(
                role_name, candidate.gamma_shapes[shot]
            )
            for shot in ms.SHOT_TYPES
        }
        beta_for_role = {
            shot: candidate.beta_by_role.get(shot, {}).get(
                role_name, candidate.beta_concentrations[shot]
            )
            for shot in ms.SHOT_TYPES
        }
        compact_records.append(
            {
                "caseId": raw_validation_case_ids[position],
                "outcomeId": raw_validation_outcome_ids[position],
                "targetDate": raw_validation_target_dates[position],
                "origin": raw_validation_origins[position],
                "fold": 0,
                "block": "reserved_diagnostic",
                "seed": int(raw_validation_seeds[position]),
                "role": role_name,
                "caseWeight": float(raw_validation_case_weights[position]),
                "observationWeight": float(
                    observation_weights_all[position]
                ),
                "ratesPerMinute": {
                    shot: float(rates_all[position, index])
                    for index, shot in enumerate(ms.SHOT_TYPES)
                },
                "conversionProbabilities": {
                    shot: float(probabilities_all[position, index])
                    for index, shot in enumerate(ms.SHOT_TYPES)
                },
                "gammaShapes": ms._encode_map(gamma_for_role),
                "betaConcentrations": ms._encode_map(beta_for_role),
                "trainingCutoff": layout["staticFitCutoff"],
                "artifactManifestSha256": artifact_record["manifestSha256"],
                "disciplineVerified": bool(raw_discipline[position]),
                "eligibleForGrading": bool(raw_eligible_mask[position]),
                "eligibilityReason": raw_eligibility_reasons[position],
                "resultState": raw_result_states[position],
                "alreadyInspectedDevelopmentDiagnostic": True,
                "notPartOfFolds1To6": True,
                "retrospectiveDiagnosticOnly": True,
                "authoritative": False,
            }
        )
    compact_path = diag_dir / "predictions_compact.jsonl.gz"
    write_gzip_jsonl(compact_path, compact_records)
    predictions_seconds = time.perf_counter() - predictions_started
    training_outcome_ids = {
        str(item) for item in training_obs["outcome_ids"]
    }
    validation_outcome_ids = {
        str(item) for item in validation_obs["outcome_ids"]
    }
    training_case_ids = {str(item) for item in training_obs["case_ids"]}
    validation_case_ids = {str(item) for item in validation_obs["case_ids"]}
    raw_validation_case_id_set = set(raw_validation_case_ids)
    training_origin_max = max(
        (
            replay.parse_timestamp(origin)
            for origin in training_meta["origins"]
        ),
        default=None,
    )
    training_origin_max_text = (
        training_origin_max.isoformat() if training_origin_max else None
    )
    validation_origin_min = min(
        (
            replay.parse_timestamp(origin)
            for origin in validation_meta["origins"]
        ),
        default=None,
    )
    validation_origin_min_text = (
        validation_origin_min.isoformat() if validation_origin_min else None
    )
    calibration_outcome_ids = calibration_result["calibrationOutcomeIds"]
    checks = {
        "staticCutoffEqualsRequired": (
            layout["staticFitCutoff"] == DIAGNOSTIC_EXPECTED_CUTOFF
        ),
        "staticCutoffStrictlyBeforeEarliestValidationOrigin": (
            replay.parse_timestamp(layout["staticFitCutoff"])
            < replay.parse_timestamp(layout["earliestValidationOrigin"])
        ),
        "trainingTargetDatesAtOrBeforeConservativeCap": (
            max(training_obs["dates"]) <= layout["trainingTargetDateMax"]
        ),
        "trainingOriginsStrictlyBeforeStaticCutoff": (
            training_origin_max is not None
            and training_origin_max < layout["cutoffDt"]
        ),
        "validationTargetDatesInsideDiagnosticWindow": all(
            DIAGNOSTIC_WINDOW[0] <= day <= DIAGNOSTIC_WINDOW[1]
            for day in raw_validation_target_dates
        ),
        "validationCasesAreReservedDiagnosticSplit": all(
            cases[index].get("split") == "reserved_diagnostic"
            for index in raw_validation_indices
        ),
        "trainingValidationOutcomeIdsDisjoint": not (
            training_outcome_ids & raw_validation_outcome_id_set
        ),
        "trainingValidationCaseIdsDisjoint": not (
            training_case_ids & raw_validation_case_id_set
        ),
        "calibrationSourceFoldsEarlierOnly": all(
            int(source_fold) in (1, 2, 3, 4)
            for source_fold in calibration_result["calibration"][
                "sourceFolds"
            ]
        ),
        "calibrationOutcomesDisjointFromCurrentValidation": not (
            calibration_outcome_ids & raw_validation_outcome_id_set
        ),
        "calibrationTargetDatesAtOrBeforeCurrentCap": (
            calibration_result["calibration"]["targetDateMax"] is None
            or calibration_result["calibration"]["targetDateMax"]
            <= layout["trainingTargetDateMax"]
        ),
        "caseIdsUniqueWithinBlock": len(raw_validation_case_id_set)
        == len(raw_validation_case_ids),
        "outcomeOriginPairsUniqueWithinBlock": len(
            {
                (outcome, origin)
                for outcome, origin in zip(
                    raw_validation_outcome_ids,
                    raw_validation_origins,
                )
            }
        )
        == len(raw_validation_case_ids),
        "eligibleSubsetAlignment": True,
        "predictionCaseCountMatchesDiagnosticWindow": len(
            raw_validation_indices
        )
        == len(layout["validationIndices"]),
        "ratesShapeMatchesFullDiagnosticWindow": rates_all.shape
        == (len(raw_validation_indices), len(ms.SHOT_TYPES)),
        "probabilitiesShapeMatchesFullDiagnosticWindow": probabilities_all.shape
        == rates_all.shape,
        "ratesFinite": bool(np.isfinite(rates_all).all()),
        "probabilitiesFinite": bool(np.isfinite(probabilities_all).all()),
        "artifactRoundTripExact": roundtrip_ok,
        "artifactOriginValidationPassed": origin_load_ok,
        "keptOutOfFolds1To6": True,
    }
    diagnostic_entry = {
        "runVersion": DIAGNOSTIC_VERSION,
        "stage": "diagnostic",
        "command": args.command,
        "argv": list(sys.argv),
        "executable": sys.executable,
        "environment": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "PYTHONDONTWRITEBYTECODE",
            )
        },
        "blockType": DIAGNOSTIC_BLOCK_LABEL,
        "label": layout["label"],
        "notPartOfFolds1To6": True,
        "notUntouchedHoldout": True,
        "alreadyInspectedDevelopmentDiagnostic": True,
        "validationStart": DIAGNOSTIC_WINDOW[0],
        "validationEnd": DIAGNOSTIC_WINDOW[1],
        "staticFitCutoff": layout["staticFitCutoff"],
        "staticFitCutoffBoundary": layout["cutoffRes"]["boundary"],
        "staticFitCutoffSemantics": layout["cutoffRes"]["semantics"],
        "staticFitCutoffLatestIncludedDate": layout["cutoffRes"][
            "latestIncludedDate"
        ],
        "trainingTargetDateMax": layout["trainingTargetDateMax"],
        "earliestValidationOrigin": layout["earliestValidationOrigin"],
        "cutoffRule": (
            "required static cutoff 2026-11-24T11:59:59.999999+00:00 = "
            "earliest validation origin 2026-11-24T12:00:00+00:00 - 1 "
            "microsecond; training labels conservatively capped at targetDate "
            "<= 2026-11-23"
        ),
        "evidenceKind": EVIDENCE_KIND,
        "retrospectiveDiagnosticOnly": True,
        "authoritative": False,
        "activationAllowed": False,
        "syntheticOnly": False,
        "notRealEvidence": True,
        "executionTimestamp": args.execution_timestamp,
        "training": {
            "splitCounts": dict(
                Counter(
                    str(cases[index].get("split"))
                    for index in layout["trainingIndices"]
                )
            ),
            "candidateCasesTargetDateAtOrBeforeTrainingCap": len(
                layout["trainingIndices"]
            ),
            "sameDayCutoffDateExcludedCaseCount": len(
                layout["sameDayCutoffExcludedIndices"]
            ),
            "originNotBeforeStaticCutoffExcludedCaseCount": len(
                layout["originExcludedIndices"]
            ),
            "laterThanCutoffCaseCount": len(
                layout["laterThanCutoffIndices"]
            ),
            "fitInputCaseCount": len(layout["trainingIndices"]),
            "diagnostics": training_obs["diagnostics"],
            "outcomeCount": int(len(training_outcome_ids)),
            "observationCount": int(training_obs["X"].shape[0]),
            "targetDateMin": min(training_obs["dates"]),
            "targetDateMax": max(training_obs["dates"]),
            "originMax": training_origin_max_text,
            "discipline": discipline_counts(training_obs, outcomes),
            "caseIdsSha256": mr.canonical_sha256(sorted(training_case_ids)),
            "outcomeIdsSha256": mr.canonical_sha256(
                sorted(training_outcome_ids)
            ),
            "weightedObservations": float(training_obs["weights"].sum()),
        },
        "validation": {
            "rawDateWindowCaseCount": len(layout["allDateWindowIndices"]),
            "reservedDiagnosticSplitCaseCount": len(
                layout["validationIndices"]
            ),
            "otherSplitWindowCaseCount": len(
                layout["otherSplitWindowIndices"]
            ),
            "manifestSplit": layout.get("datasetManifestSplit"),
            "diagnostics": validation_obs["diagnostics"],
            "eligibleObservationCount": int(
                validation_obs["X"].shape[0]
            ),
            "eligibleOutcomeCount": int(len(validation_outcome_ids)),
            "predictionCaseCount": int(len(raw_validation_indices)),
            "eligibleGradingCaseCount": int(raw_eligible_mask.sum()),
            "eligibilityReasonCounts": dict(
                Counter(raw_eligibility_reasons)
            ),
            "targetDateMin": min(validation_obs["dates"]),
            "targetDateMax": max(validation_obs["dates"]),
            "rawTargetDateMin": min(raw_validation_target_dates),
            "rawTargetDateMax": max(raw_validation_target_dates),
            "originMin": validation_origin_min_text,
            "rawOriginMin": layout["earliestValidationOrigin"],
            "rawOriginMax": max(
                raw_validation_origins, key=replay.parse_timestamp
            ),
            "discipline": discipline_counts(validation_obs, outcomes),
            "caseIdsSha256": mr.canonical_sha256(
                sorted(validation_case_ids)
            ),
            "outcomeIdsSha256": mr.canonical_sha256(
                sorted(validation_outcome_ids)
            ),
            "rawCaseIdsSha256": mr.canonical_sha256(
                sorted(raw_validation_case_id_set)
            ),
            "rawOutcomeIdsSha256": mr.canonical_sha256(
                sorted(raw_validation_outcome_id_set)
            ),
            "weightedObservations": float(validation_obs["weights"].sum()),
        },
        "fit": {
            "attemptHeadFallbacks": {
                shot: bool(candidate.attempt_heads[shot].get("fallback"))
                for shot in ms.SHOT_TYPES
            },
            "conversionHeadFallbacks": {
                shot: bool(
                    candidate.conversion_heads[shot].get("fallback")
                )
                for shot in ms.SHOT_TYPES
            },
            "headReasons": {
                shot: {
                    "attempt": candidate.attempt_heads[shot].get("reason"),
                    "conversion": candidate.conversion_heads[shot].get(
                        "reason"
                    ),
                }
                for shot in ms.SHOT_TYPES
            },
            "attemptHgbParams": candidate.attempt_hgb_params,
            "conversionHgbParams": candidate.conversion_hgb_params,
            "fitManifestSha256": mr.canonical_sha256(
                candidate.fit_manifest
            ),
        },
        "calibration": calibration_result["calibration"],
        "calibrationCompact": calibration_result["compact"],
        "metrics": {
            "countDispersionFree": ms._json_safe(count_dispersion_free),
            "countCalibrated": ms._json_safe(count_calibrated),
            "conversionDispersionFree": ms._json_safe(
                conversion_dispersion_free
            ),
            "conversionCalibrated": ms._json_safe(conversion_calibrated),
        },
        "artifact": artifact_record,
        "artifactLoad": {
            "roundTripExact": roundtrip_ok,
            "roundTripMaxAbsDiff": roundtrip_max_abs_diff,
            "roundTripError": roundtrip_error_text,
            "originValidationPassed": origin_load_ok,
            "originValidationCaseId": origin_load_case,
            "originValidationError": origin_load_error_text,
        },
        "predictions": {
            "npz": "diagnostic/predictions.npz",
            "npzSha256": sha256_file(predictions_path),
            "compact": "diagnostic/predictions_compact.jsonl.gz",
            "compactSha256": sha256_file(compact_path),
            "caseCount": int(len(raw_validation_indices)),
            "eligibleGradingCaseCount": int(raw_eligible_mask.sum()),
            "outcomeCount": int(len(validation_outcome_ids)),
            "rawOutcomeCount": int(len(raw_validation_outcome_id_set)),
            "ratesSha256": mr.canonical_sha256(rates_all.tolist()),
            "probabilitiesSha256": mr.canonical_sha256(
                probabilities_all.tolist()
            ),
        },
        "checks": checks,
        "timingsSeconds": {
            "diagnosticFitTotal": round(time.perf_counter() - started_at, 3),
            "fit": round(fit_seconds, 3),
            "calibration": round(calibration_seconds, 3),
            "prediction": round(prediction_seconds, 3),
            "metrics": round(metrics_seconds, 3),
            "artifactSave": round(artifact_seconds, 3),
            "predictionsSave": round(predictions_seconds, 3),
        },
        "draws": None,
    }
    draws_entry = run_diagnostic_draw_for_entry(args, diagnostic_entry)
    diagnostic_entry["draws"] = draws_entry
    if draws_entry.get("command") is not None:
        diagnostic_entry["drawCommand"] = draws_entry.pop("command")
    write_json(out_root / "run_diagnostic.json", diagnostic_entry)
    print(
        json.dumps(
            {
                "phase": "diagnostic_fitted",
                "staticFitCutoff": layout["staticFitCutoff"],
                "trainingOutcomes": len(training_outcome_ids),
                "trainingObservations": int(training_obs["X"].shape[0]),
                "validationCases": len(raw_validation_indices),
                "eligibleGradingCases": int(raw_eligible_mask.sum()),
                "drawStatus": draws_entry.get("status"),
                "seconds": round(time.perf_counter() - started_at, 2),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return diagnostic_entry


def load_exposure_for_fold(exposure_root: Path, fold: int):
    candidates = [
        exposure_root / f"fold_{fold}" / "minutes_predictions.npz",
        exposure_root / f"fold_{fold}.npz",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def load_exposure_arrays(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: np.asarray(archive[key]) for key in archive.files}
    required = ["caseId", "outcomeId", "targetDate", "origin", "seed", "gameMinutes"]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(
            f"exposure artifact {path} missing required keys {missing}; "
            f"available={sorted(data)}"
        )
    if "drawCount" in data:
        draw_count = int(np.asarray(data["drawCount"]).reshape(-1)[0])
    else:
        draw_count = int(data["gameMinutes"].shape[1])
    return data, draw_count


def role_dispersion_for_case(candidate, role, shot):
    gamma = candidate.gamma_by_role.get(shot, {}).get(
        str(role), candidate.gamma_shapes[shot]
    )
    beta = candidate.beta_by_role.get(shot, {}).get(
        str(role), candidate.beta_concentrations[shot]
    )
    return ms._decode_dispersion_value(gamma), ms._decode_dispersion_value(beta)


def run_draw_stage(
    args, fit_run, target_folds=None, existing_draw_run=None
):
    started_at = time.perf_counter()
    out_root = Path(args.output_root)
    exposure_root = Path(args.exposure_root)
    draw_entries = dict((existing_draw_run or {}).get("draws") or {})
    blocker_reasons = Counter()
    total_cases = 0
    total_matched = 0
    total_missing = 0
    target_fold_set = (
        {int(fold) for fold in target_folds}
        if target_folds is not None
        else None
    )
    fold_entries_to_draw = [
        entry
        for entry in fit_run["folds"]
        if target_fold_set is None or int(entry["fold"]) in target_fold_set
    ]
    for fold_entry in fold_entries_to_draw:
        fold = int(fold_entry["fold"])
        fold_dir = out_root / f"fold_{fold}"
        prediction_path = fold_dir / "predictions.npz"
        artifact_dir = fold_dir
        if not prediction_path.exists():
            raise FileNotFoundError(
                f"fold {fold}: predictions.npz missing; run fit stage first"
            )
        fold_started = time.perf_counter()
        exposure_path = load_exposure_for_fold(exposure_root, fold)
        if exposure_path is None:
            blocker_reasons["no_shared_minutes_exposure_artifact"] += 1
            draw_entries[str(fold)] = {
                "fold": fold,
                "status": "blocked",
                "blockers": ["no_shared_minutes_exposure_artifact"],
                "validationCaseCount": int(
                    fold_entry["predictions"]["caseCount"]
                ),
                "eligibleGradingCaseCount": int(
                    fold_entry["predictions"].get(
                        "eligibleGradingCaseCount", 0
                    )
                ),
                "drawCount": 0,
                "requiredExposurePaths": [
                    str(exposure_root / f"fold_{fold}" / "minutes_predictions.npz"),
                    str(exposure_root / f"fold_{fold}.npz"),
                ],
                "note": (
                    "No shared minutes exposure artifact was present. Shooting "
                    "rates/probabilities are still exact in predictions.npz; no "
                    "draws and no fabricated minutes were emitted."
                ),
            }
            print(
                json.dumps(
                    {
                        "phase": "draws_blocked",
                        "fold": fold,
                        "reason": "no_shared_minutes_exposure_artifact",
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            continue
        exposure, draw_count = load_exposure_arrays(exposure_path)
        if draw_count != 320:
            raise ValueError(
                f"fold {fold}: exposure drawCount {draw_count} != requested 320"
            )
        game_minutes_all = np.asarray(exposure["gameMinutes"], dtype=float)
        if game_minutes_all.ndim != 2 or game_minutes_all.shape[1] != 320:
            raise ValueError(
                f"fold {fold}: exposure gameMinutes shape {game_minutes_all.shape} "
                "does not align with 320 draws"
            )
        if not np.isfinite(game_minutes_all).all() or np.any(game_minutes_all < 0):
            raise ValueError(
                f"fold {fold}: exposure gameMinutes contain non-finite or "
                "negative values"
            )
        exposure_identity_checks = {
            "gameMinutesFiniteNonnegative": True,
        }
        if "regulationMinutes" in exposure and "overtimeMinutes" in exposure:
            regulation = np.asarray(exposure["regulationMinutes"], dtype=float)
            overtime = np.asarray(exposure["overtimeMinutes"], dtype=float)
            if regulation.shape != game_minutes_all.shape or overtime.shape != game_minutes_all.shape:
                raise ValueError(
                    f"fold {fold}: regulation/overtime exposure shapes disagree "
                    "with gameMinutes"
                )
            max_abs_diff = float(
                np.max(np.abs(game_minutes_all - (regulation + overtime)))
            )
            exposure_identity_checks["gameEqualsRegulationPlusOvertime"] = (
                max_abs_diff <= 1e-9
            )
            exposure_identity_checks[
                "gameEqualsRegulationPlusOvertimeMaxAbsDiff"
            ] = max_abs_diff
            if max_abs_diff > 1e-9:
                raise ValueError(
                    f"fold {fold}: exposure gameMinutes != regulation+overtime "
                    f"(max abs diff {max_abs_diff}); refusing inconsistent exposure"
                )
            if "overtimeFlag" in exposure:
                overtime_flag = np.asarray(
                    exposure["overtimeFlag"], dtype=np.uint8
                )
                expected_flag = (overtime > 0).astype(np.uint8)
                flag_ok = bool(np.array_equal(overtime_flag, expected_flag))
                exposure_identity_checks["overtimeFlagMatchesOvertime"] = (
                    flag_ok
                )
                if not flag_ok:
                    raise ValueError(
                        f"fold {fold}: exposure overtimeFlag disagrees with "
                        "overtimeMinutes > 0"
                    )
        exposure_identity_checks["sourceDtypes"] = {
            key: str(np.asarray(exposure[key]).dtype)
            for key in (
                "gameMinutes",
                "regulationMinutes",
                "overtimeMinutes",
                "seed",
            )
            if key in exposure
        }
        exposure_case_ids = decode_string_array(exposure["caseId"])
        exposure_outcome_ids = decode_string_array(exposure["outcomeId"])
        exposure_target_dates = decode_string_array(exposure["targetDate"])
        exposure_origins = decode_string_array(exposure["origin"])
        exposure_seeds = np.asarray(exposure["seed"], dtype=np.uint64)
        exposure_index = {}
        for position, case_id in enumerate(exposure_case_ids):
            if case_id in exposure_index:
                raise ValueError(
                    f"fold {fold}: duplicate caseId in exposure artifact: {case_id}"
                )
            exposure_index[case_id] = position
        with np.load(prediction_path, allow_pickle=False) as archive:
            prediction_case_ids = decode_string_array(archive["caseIds"])
            prediction_outcome_ids = decode_string_array(archive["outcomeIds"])
            prediction_target_dates = decode_string_array(archive["targetDates"])
            prediction_origins = decode_string_array(archive["origins"])
            prediction_seeds = np.asarray(archive["seeds"], dtype=np.uint64)
            prediction_roles = decode_string_array(archive["roles"])
            prediction_weights = np.asarray(
                archive["observationWeights"], dtype=float
            )
            rates = np.asarray(archive["rates"], dtype=float)
            probabilities = np.asarray(archive["probabilities"], dtype=float)
            feature_rows = np.asarray(archive["featureRows"], dtype=np.int64)
            prediction_eligible = np.asarray(
                archive["eligibleForGrading"], dtype=bool
            )
            prediction_eligibility_reasons = decode_string_array(
                archive["eligibilityReasons"]
            )
            prediction_case_weights = np.asarray(
                archive["caseWeights"], dtype=float
            )
        candidate = ms.load_fold_shooting_artifact(artifact_dir)
        matched_positions = []
        missing_case_ids = []
        identity_errors = []
        for position, case_id in enumerate(prediction_case_ids):
            exposure_position = exposure_index.get(case_id)
            if exposure_position is None:
                missing_case_ids.append(case_id)
                continue
            if (
                exposure_outcome_ids[exposure_position]
                != prediction_outcome_ids[position]
            ):
                identity_errors.append(
                    {"caseId": case_id, "field": "outcomeId"}
                )
            if (
                exposure_target_dates[exposure_position]
                != prediction_target_dates[position]
            ):
                identity_errors.append(
                    {"caseId": case_id, "field": "targetDate"}
                )
            if exposure_origins[exposure_position] != prediction_origins[position]:
                identity_errors.append({"caseId": case_id, "field": "origin"})
            if int(exposure_seeds[exposure_position]) != int(
                prediction_seeds[position]
            ):
                identity_errors.append({"caseId": case_id, "field": "seed"})
            if "fold" in exposure and int(
                np.asarray(exposure["fold"]).reshape(-1)[exposure_position]
            ) != int(fold):
                identity_errors.append({"caseId": case_id, "field": "fold"})
            matched_positions.append((position, exposure_position))
        if identity_errors:
            raise ValueError(
                f"fold {fold}: exposure identity mismatches: {identity_errors[:5]}"
            )
        if not matched_positions:
            blocker_reasons["no_prediction_cases_matched_exposure"] += 1
            draw_entries[str(fold)] = {
                "fold": fold,
                "status": "blocked",
                "blockers": ["no_prediction_cases_matched_exposure"],
                "validationCaseCount": int(len(prediction_case_ids)),
                "eligibleGradingCaseCount": int(prediction_eligible.sum()),
                "exposureCaseCount": int(len(exposure_case_ids)),
                "drawCount": 0,
            }
            continue
        case_count = len(matched_positions)
        expected_case_count = len(prediction_case_ids)
        draws_payload = {
            "pts": np.zeros((case_count, 320), dtype=np.int32),
            "fgm": np.zeros((case_count, 320), dtype=np.int32),
            "fga": np.zeros((case_count, 320), dtype=np.int32),
            "fg3m": np.zeros((case_count, 320), dtype=np.int32),
            "fg3a": np.zeros((case_count, 320), dtype=np.int32),
            "ftm": np.zeros((case_count, 320), dtype=np.int32),
            "fta": np.zeros((case_count, 320), dtype=np.int32),
        }
        game_minutes = np.zeros((case_count, 320), dtype=float)
        gamma_shapes = np.zeros((case_count, len(ms.SHOT_TYPES)), dtype=float)
        beta_concentrations = np.zeros(
            (case_count, len(ms.SHOT_TYPES)), dtype=float
        )
        fallback_flag = (
            np.zeros((case_count, 320), dtype=np.uint8)
            if "fallbackFlag" in exposure
            else None
        )
        case_ids = []
        outcome_ids = []
        target_dates = []
        origins = []
        seeds = []
        roles = []
        weights = []
        global_feature_rows = []
        eligible_for_grading = []
        eligibility_reasons = []
        case_weights = []
        for draw_position, (position, exposure_position) in enumerate(
            matched_positions
        ):
            minutes_row = game_minutes_all[exposure_position]
            if not np.isfinite(minutes_row).all() or np.any(minutes_row < 0):
                raise ValueError(
                    f"fold {fold}: non-finite or negative exposure minutes for "
                    f"{prediction_case_ids[position]}"
                )
            role = prediction_roles[position]
            gamma_map = {}
            beta_map = {}
            for shot_index, shot in enumerate(ms.SHOT_TYPES):
                gamma_value, beta_value = role_dispersion_for_case(
                    candidate, role, shot
                )
                gamma_map[shot] = gamma_value
                beta_map[shot] = beta_value
                gamma_shapes[draw_position, shot_index] = gamma_value
                beta_concentrations[draw_position, shot_index] = beta_value
            exposure_object = {
                "drawCount": 320,
                "gameMinutes": minutes_row.astype(float).copy(),
            }
            simulation = ms.simulate_shooting_draws(
                rates[position],
                probabilities[position],
                exposure_object,
                seed=int(prediction_seeds[position]),
                gamma_shapes=gamma_map,
                beta_concentrations=beta_map,
                validate_exposure=False,
            )
            fields = simulation["fields"]
            for field in SHOOTING_FIELDS:
                draws_payload[field][draw_position] = np.asarray(
                    fields[field], dtype=np.int32
                )
            game_minutes[draw_position] = minutes_row
            if fallback_flag is not None:
                fallback_flag[draw_position] = np.asarray(
                    exposure["fallbackFlag"][exposure_position], dtype=np.uint8
                )
            case_ids.append(prediction_case_ids[position])
            outcome_ids.append(prediction_outcome_ids[position])
            target_dates.append(prediction_target_dates[position])
            origins.append(prediction_origins[position])
            seeds.append(int(prediction_seeds[position]))
            roles.append(role)
            weights.append(float(prediction_weights[position]))
            global_feature_rows.append(int(feature_rows[position]))
            eligible_for_grading.append(bool(prediction_eligible[position]))
            eligibility_reasons.append(
                prediction_eligibility_reasons[position]
            )
            case_weights.append(float(prediction_case_weights[position]))
        # Exact coherent shooting identities.
        fg2m = (
            draws_payload["fgm"].astype(np.int32)
            - draws_payload["fg3m"].astype(np.int32)
        )
        fg2a = (
            draws_payload["fga"].astype(np.int32)
            - draws_payload["fg3a"].astype(np.int32)
        )
        identities = {
            "fg2mDerivedNonnegative": bool(np.all(fg2m >= 0)),
            "fg2aDerivedNonnegative": bool(np.all(fg2a >= 0)),
            "makesNeverExceedAttempts": bool(
                np.all(draws_payload["fg3m"] <= draws_payload["fg3a"])
                and np.all(draws_payload["ftm"] <= draws_payload["fta"])
                and np.all(fg2m <= fg2a)
            ),
            "pointsIdentity": bool(
                np.array_equal(
                    draws_payload["pts"],
                    2 * fg2m
                    + 3 * draws_payload["fg3m"]
                    + draws_payload["ftm"],
                )
            ),
            "fgmIdentity": bool(
                np.array_equal(
                    draws_payload["fgm"],
                    fg2m + draws_payload["fg3m"],
                )
            ),
            "fgaIdentity": bool(
                np.array_equal(
                    draws_payload["fga"],
                    fg2a + draws_payload["fg3a"],
                )
            ),
            "allIntegerNonnegative": all(
                np.issubdtype(array.dtype, np.integer)
                and bool(np.all(array >= 0))
                for array in draws_payload.values()
            ),
            "minutesFiniteNonnegative": bool(
                np.isfinite(game_minutes).all() and np.all(game_minutes >= 0)
            ),
            "caseIdsUnique": len(set(case_ids)) == len(case_ids),
        }
        if not all(identities.values()):
            raise ValueError(
                f"fold {fold}: shooting draw identity checks failed: "
                f"{ {key: value for key, value in identities.items() if not value} }"
            )
        draws_path = fold_dir / "draws.npz"
        np.savez_compressed(
            draws_path,
            caseIds=string_array(case_ids),
            outcomeIds=string_array(outcome_ids),
            targetDates=string_array(target_dates),
            origins=string_array(origins),
            seeds=np.asarray(seeds, dtype=np.uint64),
            roles=string_array(roles),
            caseWeights=np.asarray(case_weights, dtype=float),
            observationWeights=np.asarray(weights, dtype=float),
            featureRows=np.asarray(global_feature_rows, dtype=np.int32),
            eligibleForGrading=np.asarray(
                eligible_for_grading, dtype=np.uint8
            ),
            eligibilityReasons=string_array(eligibility_reasons),
            fold=np.full(case_count, fold, dtype=np.int16),
            drawCount=np.asarray(320, dtype=np.int32),
            gameMinutes=game_minutes,
            gammaShapes=gamma_shapes,
            betaConcentrations=beta_concentrations,
            **(
                {"exposureFallbackFlag": fallback_flag}
                if fallback_flag is not None
                else {}
            ),
            **draws_payload,
        )
        draws_manifest = {
            "version": DRAWS_VERSION,
            "fold": int(fold),
            "status": (
                "complete"
                if len(missing_case_ids) == 0
                else "partial_missing_exposure"
            ),
            "drawCount": 320,
            "validationCaseCount": int(expected_case_count),
            "eligibleGradingCaseCount": int(
                sum(eligible_for_grading)
            ),
            "matchedExposureCaseCount": int(case_count),
            "missingExposureCaseCount": int(len(missing_case_ids)),
            "missingExposureCaseIdsSha256": (
                mr.canonical_sha256(sorted(missing_case_ids))
                if missing_case_ids
                else None
            ),
            "shootingFields": list(SHOOTING_FIELDS),
            "identities": identities,
            "identityChecks": [
                "pts = 2*fg2m + 3*fg3m + ftm",
                "fgm = fg2m + fg3m",
                "fga = fg2a + fg3a",
                "makes <= attempts for each shot",
                "gameMinutes copied from shared exposure artifact",
            ],
            "seedRule": (
                "per-case seed from case/dataset; deterministic shooting streams "
                "sha256(version|seed|shotType|stage) implemented by "
                "ml_shooting.simulate_shooting_draws"
            ),
            "dispersion": {
                "basis": candidate.oof_calibration.get("basis"),
                "sourceFolds": candidate.oof_calibration.get("sourceFolds"),
                "defaultsApplied": candidate.oof_calibration.get(
                    "defaultsApplied"
                ),
                "gammaShapes": ms._encode_map(candidate.gamma_shapes),
                "betaConcentrations": ms._encode_map(
                    candidate.beta_concentrations
                ),
                "gammaShapeByRole": ms._encode_role_map(
                    candidate.gamma_by_role
                ),
                "betaConcentrationByRole": ms._encode_role_map(
                    candidate.beta_by_role
                ),
            },
            "exposure": {
                "path": str(exposure_path),
                "sha256": sha256_file(exposure_path),
                "caseCount": int(len(exposure_case_ids)),
                "drawCount": int(draw_count),
                "identityChecks": exposure_identity_checks,
                "notes": (
                    "Shared exposure minutes copied exactly; this script never "
                    "samples minutes. Exposure is a sibling retrospective "
                    "diagnostic minutes OOF artifact, not authoritative evidence."
                ),
            },
            "artifact": {
                "dir": f"fold_{fold}",
                "manifestSha256": fold_entry["artifact"]["manifestSha256"],
                "fitManifestSha256": fold_entry["artifact"][
                    "fitManifestSha256"
                ],
            },
            "predictionsNpzSha256": sha256_file(prediction_path),
            "drawsNpz": f"fold_{fold}/draws.npz",
            "drawsNpzSha256": sha256_file(draws_path),
            "evidenceKind": EVIDENCE_KIND,
            "retrospectiveDiagnosticOnly": True,
            "authoritative": False,
            "activationAllowed": False,
            "timingsSeconds": {
                "foldDraws": round(time.perf_counter() - fold_started, 3)
            },
        }
        write_json(fold_dir / "draws_manifest.json", draws_manifest)
        draw_entries[str(fold)] = draws_manifest
        total_cases += case_count
        total_matched += case_count
        total_missing += len(missing_case_ids)
        if missing_case_ids:
            blocker_reasons["partial_missing_exposure"] += 1
        print(
            json.dumps(
                {
                    "phase": "draws_written",
                    "fold": int(fold),
                    "caseCount": case_count,
                    "missingExposureCaseCount": len(missing_case_ids),
                    "seconds": round(time.perf_counter() - fold_started, 2),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        del candidate
        gc.collect()
    recomputed_blockers = Counter()
    recomputed_matched = 0
    recomputed_missing = 0
    for entry in draw_entries.values():
        recomputed_matched += int(entry.get("matchedExposureCaseCount", 0))
        recomputed_missing += int(entry.get("missingExposureCaseCount", 0))
        if entry.get("status") == "blocked":
            for blocker in entry.get("blockers") or ["unknown_blocker"]:
                recomputed_blockers[str(blocker)] += 1
        elif entry.get("status") != "complete":
            recomputed_blockers["partial_missing_exposure"] += 1
    command_history = list(
        (existing_draw_run or {}).get("commandHistory") or []
    )
    if (
        existing_draw_run is not None
        and existing_draw_run.get("command")
        and existing_draw_run["command"] not in command_history
    ):
        command_history.append(existing_draw_run["command"])
    if args.command not in command_history:
        command_history.append(args.command)
    run_draw = {
        "runVersion": DRAWS_VERSION,
        "stage": "draw_extend" if existing_draw_run is not None else "draw",
        "command": args.command,
        "commandHistory": command_history,
        "argv": list(sys.argv),
        "executable": sys.executable,
        "environment": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "PYTHONDONTWRITEBYTECODE",
            )
        },
        "exposureRoot": str(exposure_root),
        "draws": {key: value for key, value in draw_entries.items()},
        "drawCaseCount": int(recomputed_matched),
        "missingExposureCaseCount": int(recomputed_missing),
        "blockerCounts": dict(recomputed_blockers),
        "drawnFoldsThisRun": [
            int(entry["fold"]) for entry in fold_entries_to_draw
        ],
        "evidenceKind": EVIDENCE_KIND,
        "retrospectiveDiagnosticOnly": True,
        "authoritative": False,
        "activationAllowed": False,
        "timingsSeconds": {"stageTotal": round(time.perf_counter() - started_at, 3)},
    }
    write_json(out_root / "run_draw.json", run_draw)
    return run_draw


def run_diagnostic_draw_for_entry(args, entry):
    """Simulate 320 shooting draws for the separate diagnostic block."""
    started_at = time.perf_counter()
    out_root = Path(args.output_root)
    diag_dir = out_root / "diagnostic"
    prediction_path = diag_dir / "predictions.npz"
    artifact_dir = diag_dir
    exposure_root = Path(args.exposure_root)
    exposure_candidates = [
        exposure_root / "diagnostic" / "minutes_predictions.npz",
        exposure_root / "reserved_diagnostic" / "minutes_predictions.npz",
        exposure_root / "diagnostic_predictions.npz",
    ]
    exposure_path = next(
        (path for path in exposure_candidates if path.exists()), None
    )
    if exposure_path is None:
        return {
            "version": DRAWS_VERSION,
            "stage": "diagnostic-draw",
            "command": args.command,
            "status": "blocked",
            "blockers": ["no_diagnostic_minutes_exposure_artifact"],
            "requiredExposurePaths": [
                str(path) for path in exposure_candidates
            ],
            "validationCaseCount": int(
                entry.get("predictions", {}).get("caseCount", 0)
            ),
            "eligibleGradingCaseCount": int(
                entry.get("predictions", {}).get(
                    "eligibleGradingCaseCount", 0
                )
            ),
            "drawCount": 0,
            "blockType": entry.get("blockType", DIAGNOSTIC_BLOCK_LABEL),
            "notPartOfFolds1To6": True,
            "alreadyInspectedDevelopmentDiagnostic": True,
            "evidenceKind": EVIDENCE_KIND,
            "retrospectiveDiagnosticOnly": True,
            "authoritative": False,
            "activationAllowed": False,
            "note": (
                "No diagnostic shared minutes exposure artifact was present. "
                "No draws and no fabricated minutes were emitted; diagnostic "
                "rates/probabilities remain exact in diagnostic/predictions.npz."
            ),
            "timingsSeconds": {
                "diagnosticDraws": round(time.perf_counter() - started_at, 3)
            },
        }
    if not prediction_path.exists():
        raise FileNotFoundError(
            f"diagnostic predictions missing: {prediction_path}"
        )
    fold_started = time.perf_counter()
    exposure, draw_count = load_exposure_arrays(exposure_path)
    if draw_count != 320:
        raise ValueError(
            f"diagnostic exposure drawCount {draw_count} != requested 320"
        )
    game_minutes_all = np.asarray(exposure["gameMinutes"], dtype=float)
    if game_minutes_all.ndim != 2 or game_minutes_all.shape[1] != 320:
        raise ValueError(
            f"diagnostic exposure gameMinutes shape {game_minutes_all.shape} "
            "does not align with 320 draws"
        )
    if not np.isfinite(game_minutes_all).all() or np.any(game_minutes_all < 0):
        raise ValueError(
            "diagnostic exposure gameMinutes contain non-finite or negative values"
        )
    exposure_identity_checks = {"gameMinutesFiniteNonnegative": True}
    if "regulationMinutes" in exposure and "overtimeMinutes" in exposure:
        regulation = np.asarray(exposure["regulationMinutes"], dtype=float)
        overtime = np.asarray(exposure["overtimeMinutes"], dtype=float)
        if (
            regulation.shape != game_minutes_all.shape
            or overtime.shape != game_minutes_all.shape
        ):
            raise ValueError(
                "diagnostic regulation/overtime exposure shapes disagree with "
                "gameMinutes"
            )
        max_abs_diff = float(
            np.max(np.abs(game_minutes_all - (regulation + overtime)))
        )
        exposure_identity_checks["gameEqualsRegulationPlusOvertime"] = (
            max_abs_diff <= 1e-9
        )
        exposure_identity_checks[
            "gameEqualsRegulationPlusOvertimeMaxAbsDiff"
        ] = max_abs_diff
        if max_abs_diff > 1e-9:
            raise ValueError(
                "diagnostic exposure gameMinutes != regulation+overtime "
                f"(max abs diff {max_abs_diff}); refusing inconsistent exposure"
            )
        if "overtimeFlag" in exposure:
            overtime_flag = np.asarray(
                exposure["overtimeFlag"], dtype=np.uint8
            )
            expected_flag = (overtime > 0).astype(np.uint8)
            flag_ok = bool(np.array_equal(overtime_flag, expected_flag))
            exposure_identity_checks["overtimeFlagMatchesOvertime"] = flag_ok
            if not flag_ok:
                raise ValueError(
                    "diagnostic exposure overtimeFlag disagrees with "
                    "overtimeMinutes > 0"
                )
    if "fold" in exposure:
        fold_values = np.asarray(exposure["fold"]).reshape(-1)
        fold_ok = bool(np.all(fold_values == 0))
        exposure_identity_checks["foldValuesAllZero"] = fold_ok
        if not fold_ok:
            raise ValueError(
                "diagnostic exposure fold array must be all zero, got "
                f"{sorted(set(fold_values.tolist()))[:8]}"
            )
    exposure_identity_checks["sourceDtypes"] = {
        key: str(np.asarray(exposure[key]).dtype)
        for key in (
            "gameMinutes",
            "regulationMinutes",
            "overtimeMinutes",
            "seed",
        )
        if key in exposure
    }
    exposure_case_ids = decode_string_array(exposure["caseId"])
    exposure_outcome_ids = decode_string_array(exposure["outcomeId"])
    exposure_target_dates = decode_string_array(exposure["targetDate"])
    exposure_origins = decode_string_array(exposure["origin"])
    exposure_seeds = np.asarray(exposure["seed"], dtype=np.uint64)
    exposure_index = {}
    for position, case_id in enumerate(exposure_case_ids):
        if case_id in exposure_index:
            raise ValueError(
                f"diagnostic: duplicate caseId in exposure artifact: {case_id}"
            )
        exposure_index[case_id] = position
    with np.load(prediction_path, allow_pickle=False) as archive:
        prediction_case_ids = decode_string_array(archive["caseIds"])
        prediction_outcome_ids = decode_string_array(archive["outcomeIds"])
        prediction_target_dates = decode_string_array(archive["targetDates"])
        prediction_origins = decode_string_array(archive["origins"])
        prediction_seeds = np.asarray(archive["seeds"], dtype=np.uint64)
        prediction_roles = decode_string_array(archive["roles"])
        prediction_weights = np.asarray(
            archive["observationWeights"], dtype=float
        )
        rates = np.asarray(archive["rates"], dtype=float)
        probabilities = np.asarray(archive["probabilities"], dtype=float)
        feature_rows = np.asarray(archive["featureRows"], dtype=np.int64)
        prediction_eligible = np.asarray(
            archive["eligibleForGrading"], dtype=bool
        )
        prediction_eligibility_reasons = decode_string_array(
            archive["eligibilityReasons"]
        )
        prediction_case_weights = np.asarray(
            archive["caseWeights"], dtype=float
        )
    candidate = ms.load_shooting_artifact(artifact_dir)
    matched_positions = []
    missing_case_ids = []
    identity_errors = []
    for position, case_id in enumerate(prediction_case_ids):
        exposure_position = exposure_index.get(case_id)
        if exposure_position is None:
            missing_case_ids.append(case_id)
            continue
        if (
            exposure_outcome_ids[exposure_position]
            != prediction_outcome_ids[position]
        ):
            identity_errors.append({"caseId": case_id, "field": "outcomeId"})
        if (
            exposure_target_dates[exposure_position]
            != prediction_target_dates[position]
        ):
            identity_errors.append({"caseId": case_id, "field": "targetDate"})
        if exposure_origins[exposure_position] != prediction_origins[position]:
            identity_errors.append({"caseId": case_id, "field": "origin"})
        if int(exposure_seeds[exposure_position]) != int(
            prediction_seeds[position]
        ):
            identity_errors.append({"caseId": case_id, "field": "seed"})
        matched_positions.append((position, exposure_position))
    if identity_errors:
        raise ValueError(
            f"diagnostic: exposure identity mismatches: {identity_errors[:5]}"
        )
    if not matched_positions:
        return {
            "version": DRAWS_VERSION,
            "stage": "diagnostic-draw",
            "command": args.command,
            "status": "blocked",
            "blockers": ["no_diagnostic_prediction_cases_matched_exposure"],
            "validationCaseCount": int(len(prediction_case_ids)),
            "eligibleGradingCaseCount": int(prediction_eligible.sum()),
            "exposureCaseCount": int(len(exposure_case_ids)),
            "drawCount": 0,
            "blockType": entry.get("blockType", DIAGNOSTIC_BLOCK_LABEL),
            "notPartOfFolds1To6": True,
            "alreadyInspectedDevelopmentDiagnostic": True,
            "evidenceKind": EVIDENCE_KIND,
            "retrospectiveDiagnosticOnly": True,
            "authoritative": False,
            "activationAllowed": False,
            "timingsSeconds": {
                "diagnosticDraws": round(time.perf_counter() - started_at, 3)
            },
        }
    case_count = len(matched_positions)
    draws_payload = {
        field: np.zeros((case_count, 320), dtype=np.int32)
        for field in SHOOTING_FIELDS
    }
    game_minutes = np.zeros((case_count, 320), dtype=float)
    gamma_shapes = np.zeros((case_count, len(ms.SHOT_TYPES)), dtype=float)
    beta_concentrations = np.zeros(
        (case_count, len(ms.SHOT_TYPES)), dtype=float
    )
    fallback_flag = (
        np.zeros((case_count, 320), dtype=np.uint8)
        if "fallbackFlag" in exposure
        else None
    )
    case_ids = []
    outcome_ids = []
    target_dates = []
    origins = []
    seeds = []
    roles = []
    weights = []
    global_feature_rows = []
    eligible_for_grading = []
    eligibility_reasons = []
    case_weights = []
    for draw_position, (position, exposure_position) in enumerate(
        matched_positions
    ):
        minutes_row = game_minutes_all[exposure_position]
        if not np.isfinite(minutes_row).all() or np.any(minutes_row < 0):
            raise ValueError(
                f"diagnostic: non-finite or negative exposure minutes for "
                f"{prediction_case_ids[position]}"
            )
        role = prediction_roles[position]
        gamma_map = {}
        beta_map = {}
        for shot_index, shot in enumerate(ms.SHOT_TYPES):
            gamma_value, beta_value = role_dispersion_for_case(
                candidate, role, shot
            )
            gamma_map[shot] = gamma_value
            beta_map[shot] = beta_value
            gamma_shapes[draw_position, shot_index] = gamma_value
            beta_concentrations[draw_position, shot_index] = beta_value
        simulation = ms.simulate_shooting_draws(
            rates[position],
            probabilities[position],
            {
                "drawCount": 320,
                "gameMinutes": minutes_row.astype(float).copy(),
            },
            seed=int(prediction_seeds[position]),
            gamma_shapes=gamma_map,
            beta_concentrations=beta_map,
            validate_exposure=False,
        )
        fields = simulation["fields"]
        for field in SHOOTING_FIELDS:
            draws_payload[field][draw_position] = np.asarray(
                fields[field], dtype=np.int32
            )
        game_minutes[draw_position] = minutes_row
        if fallback_flag is not None:
            fallback_flag[draw_position] = np.asarray(
                exposure["fallbackFlag"][exposure_position], dtype=np.uint8
            )
        case_ids.append(prediction_case_ids[position])
        outcome_ids.append(prediction_outcome_ids[position])
        target_dates.append(prediction_target_dates[position])
        origins.append(prediction_origins[position])
        seeds.append(int(prediction_seeds[position]))
        roles.append(role)
        weights.append(float(prediction_weights[position]))
        global_feature_rows.append(int(feature_rows[position]))
        eligible_for_grading.append(bool(prediction_eligible[position]))
        eligibility_reasons.append(
            prediction_eligibility_reasons[position]
        )
        case_weights.append(float(prediction_case_weights[position]))
    fg2m = (
        draws_payload["fgm"].astype(np.int32)
        - draws_payload["fg3m"].astype(np.int32)
    )
    fg2a = (
        draws_payload["fga"].astype(np.int32)
        - draws_payload["fg3a"].astype(np.int32)
    )
    identities = {
        "fg2mDerivedNonnegative": bool(np.all(fg2m >= 0)),
        "fg2aDerivedNonnegative": bool(np.all(fg2a >= 0)),
        "makesNeverExceedAttempts": bool(
            np.all(draws_payload["fg3m"] <= draws_payload["fg3a"])
            and np.all(draws_payload["ftm"] <= draws_payload["fta"])
            and np.all(fg2m <= fg2a)
        ),
        "pointsIdentity": bool(
            np.array_equal(
                draws_payload["pts"],
                2 * fg2m + 3 * draws_payload["fg3m"] + draws_payload["ftm"],
            )
        ),
        "fgmIdentity": bool(
            np.array_equal(
                draws_payload["fgm"], fg2m + draws_payload["fg3m"]
            )
        ),
        "fgaIdentity": bool(
            np.array_equal(
                draws_payload["fga"], fg2a + draws_payload["fg3a"]
            )
        ),
        "allIntegerNonnegative": all(
            np.issubdtype(array.dtype, np.integer)
            and bool(np.all(array >= 0))
            for array in draws_payload.values()
        ),
        "minutesFiniteNonnegative": bool(
            np.isfinite(game_minutes).all() and np.all(game_minutes >= 0)
        ),
        "caseIdsUnique": len(set(case_ids)) == len(case_ids),
    }
    if not all(identities.values()):
        raise ValueError(
            "diagnostic: shooting draw identity checks failed: "
            f"{ {key: value for key, value in identities.items() if not value} }"
        )
    draws_path = diag_dir / "draws.npz"
    np.savez_compressed(
        draws_path,
        caseIds=string_array(case_ids),
        outcomeIds=string_array(outcome_ids),
        targetDates=string_array(target_dates),
        origins=string_array(origins),
        seeds=np.asarray(seeds, dtype=np.uint64),
        roles=string_array(roles),
        caseWeights=np.asarray(case_weights, dtype=float),
        observationWeights=np.asarray(weights, dtype=float),
        featureRows=np.asarray(global_feature_rows, dtype=np.int32),
        eligibleForGrading=np.asarray(
            eligible_for_grading, dtype=np.uint8
        ),
        eligibilityReasons=string_array(eligibility_reasons),
        fold=np.zeros(case_count, dtype=np.int16),
        block=np.full(case_count, "reserved_diagnostic"),
        drawCount=np.asarray(320, dtype=np.int32),
        gameMinutes=game_minutes,
        gammaShapes=gamma_shapes,
        betaConcentrations=beta_concentrations,
        **(
            {"exposureFallbackFlag": fallback_flag}
            if fallback_flag is not None
            else {}
        ),
        **draws_payload,
    )
    draws_manifest = {
        "version": DRAWS_VERSION,
        "stage": "diagnostic-draw",
        "command": args.command,
        "fold": "diagnostic",
        "blockType": entry.get("blockType", DIAGNOSTIC_BLOCK_LABEL),
        "label": entry.get("label"),
        "notPartOfFolds1To6": True,
        "notUntouchedHoldout": True,
        "alreadyInspectedDevelopmentDiagnostic": True,
        "status": (
            "complete"
            if len(missing_case_ids) == 0
            else "partial_missing_exposure"
        ),
        "drawCount": 320,
        "validationCaseCount": int(len(prediction_case_ids)),
        "eligibleGradingCaseCount": int(sum(eligible_for_grading)),
        "matchedExposureCaseCount": int(case_count),
        "missingExposureCaseCount": int(len(missing_case_ids)),
        "missingExposureCaseIdsSha256": (
            mr.canonical_sha256(sorted(missing_case_ids))
            if missing_case_ids
            else None
        ),
        "shootingFields": list(SHOOTING_FIELDS),
        "identities": identities,
        "identityChecks": [
            "pts = 2*fg2m + 3*fg3m + ftm",
            "fgm = fg2m + fg3m",
            "fga = fg2a + fg3a",
            "makes <= attempts for each shot",
            "gameMinutes copied from shared diagnostic exposure artifact",
        ],
        "seedRule": (
            "per-case seed from case/dataset; deterministic shooting streams "
            "sha256(version|seed|shotType|stage) implemented by "
            "ml_shooting.simulate_shooting_draws"
        ),
        "dispersion": {
            "basis": candidate.oof_calibration.get("basis"),
            "sourceFolds": candidate.oof_calibration.get("sourceFolds"),
            "defaultsApplied": candidate.oof_calibration.get("defaultsApplied"),
            "gammaShapes": ms._encode_map(candidate.gamma_shapes),
            "betaConcentrations": ms._encode_map(
                candidate.beta_concentrations
            ),
            "gammaShapeByRole": ms._encode_role_map(candidate.gamma_by_role),
            "betaConcentrationByRole": ms._encode_role_map(
                candidate.beta_by_role
            ),
        },
        "exposure": {
            "path": str(exposure_path),
            "sha256": sha256_file(exposure_path),
            "caseCount": int(len(exposure_case_ids)),
            "drawCount": int(draw_count),
            "identityChecks": exposure_identity_checks,
            "notes": (
                "Shared diagnostic exposure minutes copied exactly; this "
                "script never samples minutes. Exposure is a sibling "
                "retrospective diagnostic minutes OOF artifact, not "
                "authoritative evidence."
            ),
        },
        "artifact": {
            "dir": "diagnostic",
            "manifestSha256": entry.get("artifact", {}).get("manifestSha256"),
            "fitManifestSha256": entry.get("artifact", {}).get(
                "fitManifestSha256"
            ),
            "artifactKind": entry.get("artifact", {}).get("artifactKind"),
        },
        "predictionsNpzSha256": sha256_file(prediction_path),
        "drawsNpz": "diagnostic/draws.npz",
        "drawsNpzSha256": sha256_file(draws_path),
        "evidenceKind": EVIDENCE_KIND,
        "retrospectiveDiagnosticOnly": True,
        "authoritative": False,
        "activationAllowed": False,
        "timingsSeconds": {
            "diagnosticDraws": round(time.perf_counter() - fold_started, 3)
        },
    }
    write_json(diag_dir / "draws_manifest.json", draws_manifest)
    return draws_manifest


def build_final_manifest(args, fit_run, draw_run, diagnostic_run=None):
    out_root = Path(args.output_root)
    folds = fit_run["folds"]
    artifacts = {}
    fold_summaries = []
    checks_by_fold = {}
    for entry in folds:
        fold = int(entry["fold"])
        artifacts[f"fold_{fold}"] = {
            "fold": fold,
            "dir": f"fold_{fold}",
            "manifestSha256": entry["artifact"]["manifestSha256"],
            "artifactManifestSelfSha256": entry["artifact"]["manifestSha256"],
            "files": entry["artifact"]["files"],
            "payloadSha256": entry["artifact"]["payloadSha256"],
            "modelsSha256": entry["artifact"]["modelsSha256"],
            "fitManifestSha256": entry["artifact"]["fitManifestSha256"],
            "predictionsNpzSha256": entry["predictions"]["npzSha256"],
            "predictionsCompactSha256": entry["predictions"]["compactSha256"],
        }
        folds_summary = {
            "fold": fold,
            "status": "fitted",
            "foldWindow": entry["foldWindow"],
            "legacyTrainEnd": entry["legacyTrainEnd"],
            "earliestValidationOrigin": entry["earliestValidationOrigin"],
            "staticFitCutoff": entry["staticFitCutoff"],
            "staticFitCutoffBoundary": entry["staticFitCutoffBoundary"],
            "trainingTargetDateMax": entry["trainingTargetDateMax"],
            "trainingCaseCount": entry["training"]["fitInputCaseCount"],
            "trainingSplitCounts": entry["training"].get(
                "fitInputSplitCounts"
            ),
            "trainingObservationCount": entry["training"]["observationCount"],
            "trainingOutcomeCount": entry["training"]["outcomeCount"],
            "validationRawCaseCount": entry["validation"][
                "rawDateWindowCaseCount"
            ],
            "validationRawOutcomeCount": entry["validation"][
                "rawDateWindowOutcomeCount"
            ],
            "eligibleValidationObservationCount": entry["validation"][
                "eligibleObservationCount"
            ],
            "eligibleValidationOutcomeCount": entry["validation"][
                "eligibleOutcomeCount"
            ],
            "predictionCaseCount": entry["validation"].get(
                "predictionCaseCount", entry["predictions"]["caseCount"]
            ),
            "eligibleGradingCaseCount": entry["validation"].get(
                "eligibleGradingCaseCount",
                entry["predictions"].get("eligibleGradingCaseCount", 0),
            ),
            "calibration": entry["calibrationCompact"],
            "artifactDir": f"fold_{fold}",
            "artifactManifestSha256": entry["artifact"]["manifestSha256"],
            "fitManifestSha256": entry["artifact"]["fitManifestSha256"],
            "predictions": entry["predictions"],
            "metrics": {
                "countDispersionFreePooled": entry["metrics"][
                    "countDispersionFree"
                ]["pooled"],
                "countCalibratedPooled": entry["metrics"]["countCalibrated"][
                    "pooled"
                ],
                "conversionDispersionFreePooled": entry["metrics"][
                    "conversionDispersionFree"
                ]["pooled"],
                "conversionCalibratedPooled": entry["metrics"][
                    "conversionCalibrated"
                ]["pooled"],
            },
            "headFallbacks": {
                "attempt": entry["fit"]["attemptHeadFallbacks"],
                "conversion": entry["fit"]["conversionHeadFallbacks"],
            },
            "timingsSeconds": entry["timingsSeconds"],
            "checks": entry["checks"],
        }
        if draw_run is not None:
            draws_entry = (draw_run.get("draws") or {}).get(str(fold))
            folds_summary["draws"] = draws_entry
        fold_summaries.append(folds_summary)
        checks_by_fold[str(fold)] = entry["checks"]
    all_checks = {}
    for entry in folds:
        for key, value in entry["checks"].items():
            all_checks[key] = bool(all_checks.get(key, True) and value)
    draw_blockers = {}
    if draw_run is None:
        draw_blockers["draws_not_attempted"] = list(fit_run["fitFolds"])
    else:
        for fold_key, entry in (draw_run.get("draws") or {}).items():
            if entry.get("status") != "complete":
                draw_blockers.setdefault(
                    "shooting_draws_incomplete", []
                ).append(int(fold_key))
    diagnostic_section = None
    diagnostic_blockers = {}
    diagnostic_checks = None
    if diagnostic_run is not None:
        diagnostic_checks = diagnostic_run.get("checks") or {}
        diagnostic_draws = diagnostic_run.get("draws") or {}
        diagnostic_section = {
            "blockType": diagnostic_run.get("blockType"),
            "label": diagnostic_run.get("label"),
            "notPartOfFolds1To6": True,
            "notUntouchedHoldout": True,
            "alreadyInspectedDevelopmentDiagnostic": True,
            "validationStart": diagnostic_run.get("validationStart"),
            "validationEnd": diagnostic_run.get("validationEnd"),
            "staticFitCutoff": diagnostic_run.get("staticFitCutoff"),
            "staticFitCutoffBoundary": diagnostic_run.get(
                "staticFitCutoffBoundary"
            ),
            "trainingTargetDateMax": diagnostic_run.get(
                "trainingTargetDateMax"
            ),
            "earliestValidationOrigin": diagnostic_run.get(
                "earliestValidationOrigin"
            ),
            "training": diagnostic_run.get("training"),
            "validation": diagnostic_run.get("validation"),
            "calibration": diagnostic_run.get("calibrationCompact"),
            "metrics": {
                "countDispersionFreePooled": (
                    diagnostic_run.get("metrics") or {}
                ).get("countDispersionFree", {}).get("pooled"),
                "countCalibratedPooled": (
                    diagnostic_run.get("metrics") or {}
                ).get("countCalibrated", {}).get("pooled"),
                "conversionDispersionFreePooled": (
                    diagnostic_run.get("metrics") or {}
                ).get("conversionDispersionFree", {}).get("pooled"),
                "conversionCalibratedPooled": (
                    diagnostic_run.get("metrics") or {}
                ).get("conversionCalibrated", {}).get("pooled"),
            },
            "artifact": diagnostic_run.get("artifact"),
            "artifactLoad": diagnostic_run.get("artifactLoad"),
            "predictions": diagnostic_run.get("predictions"),
            "draws": diagnostic_draws,
            "checks": diagnostic_checks,
            "timingsSeconds": diagnostic_run.get("timingsSeconds"),
            "commands": {
                "fit": diagnostic_run.get("command"),
                "draw": diagnostic_run.get("drawCommand"),
            },
            "evidenceKind": diagnostic_run.get("evidenceKind"),
            "retrospectiveDiagnosticOnly": True,
            "authoritative": False,
            "activationAllowed": False,
        }
        if diagnostic_draws.get("status") != "complete":
            diagnostic_blockers["diagnostic_draws_incomplete"] = True
    final_manifest = {
        "oofManifestVersion": ms.FOLD_MANIFEST_VERSION,
        "schemaVersion": ms.FOLD_MANIFEST_VERSION,
        "oofVersion": ms.FOLD_OOF_VERSION,
        "reportType": "shooting_oof_retrospective_diagnostic_only",
        "candidateId": ms.CANDIDATE_ID,
        "candidateVersion": ms.CANDIDATE_VERSION,
        "shootingVersion": ms.SHOOTING_VERSION,
        "featureVersion": fit_run["featureVersion"],
        "featureColumnsSha256": fit_run["featureColumnsSha256"],
        "scoringVersion": fit_run["scoringVersion"],
        "scoringWeights": fit_run["scoringWeights"],
        "evidenceKind": EVIDENCE_KIND,
        "retrospectiveDiagnosticOnly": True,
        "authoritative": False,
        "activationAllowed": False,
        "syntheticOnly": False,
        "notRealEvidence": True,
        "splitManifestVersion": fit_run["datasetManifestKeyFacts"].get(
            "splitManifestVersion"
        ),
        "executionTimestamp": fit_run["executionTimestamp"],
        "datasetDir": fit_run["datasetDir"],
        "datasetFiles": fit_run["datasetFiles"],
        "datasetManifestKeyFacts": fit_run["datasetManifestKeyFacts"],
        "db": fit_run["db"],
        "protocol": fit_run["protocol"],
        "runner": {
            "assignment": "shooting-oof-v2-retrospective-diagnostic",
            "implementation": "implementation/scripts/eval_shooting_oof_v2.py",
            "fitRunVersion": FIT_RUN_VERSION,
            "drawsVersion": DRAWS_VERSION,
            "correctedFoldRunnerUsable": False,
            "correctedFoldRunnerReason": fit_run["sourceContract"]["reason"],
            "authorizations": {
                "activationAllowed": False,
                "authoritativeClaim": False,
                "syntheticFixturesNeverRealEvidence": True,
                "labelsFinalRetrospectiveNotKnownAtCutoff": True,
            },
        },
        "folds": fold_summaries,
        "fitFolds": fit_run["fitFolds"],
        "blockedFolds": fit_run["blockedFolds"],
        "artifacts": artifacts,
        "diagnostic": diagnostic_section,
        "draws": {
            "status": (
                "not_attempted"
                if draw_run is None
                else (
                    "complete"
                    if draw_run.get("blockerCounts") == {}
                    and draw_run.get("missingExposureCaseCount", 0) == 0
                    else "partial_or_blocked"
                )
            ),
            "drawCountPerCase": 320 if draw_run is not None else 0,
            "totalDrawCaseCount": (
                int(draw_run.get("drawCaseCount", 0)) if draw_run else 0
            ),
            "missingExposureCaseCount": (
                int(draw_run.get("missingExposureCaseCount", 0))
                if draw_run
                else 0
            ),
            "exposureRoot": (
                draw_run.get("exposureRoot") if draw_run else None
            ),
            "sourceContract": (
                "shared minutes-oof exposure artifacts; 320 exact draws per "
                "matched eligible validation case; no independent minutes sampler"
            ),
            "perFold": (
                draw_run.get("draws") if draw_run else None
            ),
        },
        "blockerSummary": {
            "fit": {},
            "draws": draw_blockers,
            "diagnostic": diagnostic_blockers,
            "authoritativeEvaluation": [
                "cases_lack_input_provenance",
                "final_outcome_revisions_not_verified_known_before_fold_cutoff",
                "no_authoritative_historical_schedule_or_roster_revisions",
                "no_released_whole_line_comparator_export",
            ],
        },
        "checks": {
            "allFoldChecksPassed": bool(all(value for value in all_checks.values())),
            "byCheck": all_checks,
            "byFold": checks_by_fold,
            "diagnosticChecksPassed": (
                bool(all(diagnostic_checks.values()))
                if diagnostic_checks
                else None
            ),
            "diagnosticByCheck": diagnostic_checks,
            "drawIdentitiesPassed": (
                all(
                    bool((entry.get("identities") or {}).get("pointsIdentity"))
                    and all((entry.get("identities") or {}).values())
                    for entry in (
                        (draw_run.get("draws") or {}).values()
                        if draw_run
                        else []
                    )
                    if entry.get("status") in ("complete", "partial_missing_exposure")
                )
                if draw_run
                else None
            ),
        },
        "timingsSeconds": {
            "fitStage": fit_run["timingsSeconds"]["stageTotal"],
            "drawStage": (
                draw_run["timingsSeconds"]["stageTotal"] if draw_run else None
            ),
            "diagnosticFit": (
                diagnostic_run.get("timingsSeconds", {}).get(
                    "diagnosticFitTotal"
                )
                if diagnostic_run
                else None
            ),
            "diagnosticDraws": (
                (diagnostic_run.get("draws") or {})
                .get("timingsSeconds", {})
                .get("diagnosticDraws")
                if diagnostic_run
                else None
            ),
        },
        "commands": {
            "fit": fit_run.get("command"),
            "fitHistory": fit_run.get("commandHistory"),
            "draw": draw_run.get("command") if draw_run else None,
            "drawHistory": (
                draw_run.get("commandHistory") if draw_run else None
            ),
            "diagnosticFit": (
                diagnostic_run.get("command") if diagnostic_run else None
            ),
            "diagnosticDraw": (
                diagnostic_run.get("drawCommand")
                if diagnostic_run
                else None
            ),
        },
        "reproductionCommands": {
            "fit": fit_run.get("command"),
            "draw": (
                draw_run.get("command")
                if draw_run
                else (
                    "PYTHONDONTWRITEBYTECODE=1 <pinned python> "
                    "implementation/scripts/eval_shooting_oof_v2.py --stage draw "
                    "--folds 1 2 3 4 --exposure-root "
                    "data/eval/20261227/minutes-oof"
                )
            ),
            "diagnosticFit": (
                diagnostic_run.get("command") if diagnostic_run else None
            ),
            "diagnosticDraw": (
                diagnostic_run.get("drawCommand")
                if diagnostic_run
                else None
            ),
        },
        "limitations": [
            "Retrospective diagnostic only; no activation and no authoritative claim.",
            "v2-diagnostic-full has no inputProvenance; the corrected A09b fold runner fails closed.",
            "Outcome revisions known_from availability is not present; training/calibration use conservative targetDate caps on final outcomes.",
            "13,456 of 35,084 played outcomes have disciplineVerified=false; legacy shooting APIs include them and the flag is preserved per case.",
            "HGB hyperparameters are frozen defaults; no outcome-based tuning was performed.",
            "Role strata in this dataset are limited; role-shrunk dispersion falls back to pooled values where groups are absent or sparse.",
            "Prediction head metrics condition on realized minutes/attempts for grading only; they are not whole-line forecast scores.",
            "If draws are present they consume a sibling retrospective minutes OOF exposure artifact, which is itself non-authoritative diagnostic evidence.",
            "The separate reserved_diagnostic block covers 2026-12-01..2026-12-15 and is an already-inspected development diagnostic, not a clean holdout; it is kept out of folds 1-6.",
            "The diagnostic block artifact is a legacy non-fold shooting artifact (part2-task5-shooting-artifact-2) with additive diagnostic payload/sidecar labels because the shared fold-artifact contract only permits rolling folds 1-6; the shared non-fold loader defaults its evidence_kind attribute to unspecified_not_claimed_real, so consumers must read blockType/sourceVersions/payload/run_diagnostic.json for the retrospective-diagnostic label.",
            "No released whole-line comparator or confirmation/holdout evidence is present.",
        ],
    }
    body = json.loads(
        json.dumps(ms._json_safe(final_manifest), sort_keys=True, allow_nan=False)
    )
    final_manifest["deterministicManifestSha256"] = mr.canonical_sha256(body)
    write_json(out_root / "oof_manifest.json", final_manifest)
    return final_manifest


def write_report(args, fit_run, draw_run, final_manifest, diagnostic_run=None):
    report_path = Path(args.report)
    out_root = Path(args.output_root)
    manifest_path = out_root / "oof_manifest.json"
    manifest_file_sha = sha256_file(manifest_path)
    lines = []
    lines.append("# Shooting head earlier-fold OOF diagnostic (v2 dataset)")
    lines.append("")
    lines.append(
        "**Status:** retrospective diagnostic only. This run is **not** "
        "authoritative point-in-time evidence, does **not** permit activation, "
        "and is **not** a released-model comparison."
    )
    lines.append("")
    lines.append(
        f"- **Dataset:** `{fit_run['datasetDir']}` "
        f"(`{fit_run['datasetManifestKeyFacts'].get('featureVersion')}`, "
        f"`{fit_run['datasetManifestKeyFacts'].get('datasetVersion')}`, "
        f"`{fit_run['datasetManifestKeyFacts'].get('splitManifestVersion')}`)"
    )
    lines.append(
        f"- **Scoring/evidence label:** primary weights, scoringVersion "
        f"`{fit_run['scoringVersion']}`, evidenceKind `{EVIDENCE_KIND}`"
    )
    lines.append(
        f"- **Output root:** `{out_root}`; **manifest raw SHA-256:** "
        f"`{manifest_file_sha}`"
    )
    lines.append(
        f"- **Execution timestamp (all artifacts):** `{fit_run['executionTimestamp']}`"
    )
    lines.append("")
    lines.append("## Why the legacy path was used")
    lines.append("")
    lines.append(
        "`v2-diagnostic-full` cases have no `inputProvenance` field. "
        "`ml_replay._classify_case_input` classifies them as "
        "`missing_input_provenance`. Its manifest also declares the legacy "
        "`part2-task1-split-manifest-2` rather than the corrected "
        "`pit-ml-split-manifest-3`. The corrected A09b fold runner "
        "(`shooting-fold-oof` / `fit_shooting_folds`) requires authoritative "
        "per-case provenance, the corrected split manifest and authoritative "
        "as-of-cutoff training labels, so it fails closed on this dataset. "
        "Per the assignment fallback, this script uses the legacy lower-level "
        "shooting primitives and labels everything "
        "retrospective diagnostic only."
    )
    lines.append("")
    lines.append("## Exact commands")
    lines.append("")
    fit_commands = [
        command
        for command in (
            fit_run.get("commandHistory") or [fit_run.get("command")]
        )
        if command
    ]
    lines.append("Fit stage commands (in order):")
    for index, command in enumerate(fit_commands, 1):
        lines.append("")
        lines.append(f"{index}.")
        lines.append("")
        lines.append("```bash")
        lines.append(command)
        lines.append("```")
    lines.append("")
    draw_commands = []
    if draw_run:
        draw_commands = [
            command
            for command in (
                draw_run.get("commandHistory") or [draw_run.get("command")]
            )
            if command
        ]
    lines.append("Draw stage commands (in order):")
    if not draw_commands:
        lines.append("")
        lines.append("(draw stage not run)")
    for index, command in enumerate(draw_commands, 1):
        lines.append("")
        lines.append(f"{index}.")
        lines.append("")
        lines.append("```bash")
        lines.append(command)
        lines.append("```")
    lines.append("")
    if diagnostic_run is not None:
        lines.append("Separate reserved_diagnostic block fit stage:")
        lines.append("")
        lines.append("```bash")
        lines.append(diagnostic_run.get("command") or "(diagnostic fit not recorded)")
        lines.append("```")
        lines.append("")
        lines.append("Separate reserved_diagnostic block draw stage:")
        lines.append("")
        lines.append("```bash")
        lines.append(
            diagnostic_run.get("drawCommand")
            or "(diagnostic draw not recorded)"
        )
        lines.append("```")
        lines.append("")
    lines.append(
        "The pinned interpreter was "
        f"`{fit_run.get('executable')}`; environment: "
        f"`{json.dumps(fit_run.get('environment'), sort_keys=True)}`."
    )
    lines.append("")
    lines.append("## Protocol")
    lines.append("")
    for key, value in fit_run["protocol"].items():
        lines.append(f"- **{key}:** {value}")
    lines.append("")
    lines.append(
        "- Static cutoffs are strictly before each fold's earliest validation "
        "*origin*, not merely its trainEnd. Fold 1's earliest validation origin "
        "is `2025-12-25T12:00:00+00:00`, so its cutoff is "
        "`2025-12-25T11:59:59.999999+00:00`."
    )
    lines.append(
        "- Training rows are additionally capped one day earlier than the "
        "cutoff date to avoid treating same-day final labels as known at a "
        "noon UTC cutoff; excluded counts are recorded below."
    )
    lines.append(
        "- Target minutes/attempts/makes are never passed to prediction; they "
        "are used only for conditional head grading and earlier-fold "
        "dispersion selection."
    )
    lines.append("")
    lines.append("## Per-fold results")
    lines.append("")
    lines.append(
        "| Fold | static cutoff | trainEnd | earliest val origin | train cases "
        "| train obs | train outcomes | raw val cases | eligible val obs | "
        "eligible val outcomes | fit s | calib s | draw cases |"
    )
    lines.append(
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for entry in fit_run["folds"]:
        draws = (draw_run or {}).get("draws", {}).get(str(entry["fold"])) or {}
        lines.append(
            "| {fold} | {cutoff} | {train_end} | {origin} | {train_cases} | "
            "{train_obs} | {train_outcomes} | {val_cases} | {val_obs} | "
            "{val_outcomes} | {fit_s} | {calib_s} | {draw_cases} |".format(
                fold=entry["fold"],
                cutoff=entry["staticFitCutoff"],
                train_end=entry["legacyTrainEnd"],
                origin=entry["earliestValidationOrigin"],
                train_cases=entry["training"]["fitInputCaseCount"],
                train_obs=entry["training"]["observationCount"],
                train_outcomes=entry["training"]["outcomeCount"],
                val_cases=entry["validation"]["rawDateWindowCaseCount"],
                val_obs=entry["validation"]["eligibleObservationCount"],
                val_outcomes=entry["validation"]["eligibleOutcomeCount"],
                fit_s=entry["timingsSeconds"]["fit"],
                calib_s=entry["timingsSeconds"]["calibration"],
                draw_cases=draws.get("matchedExposureCaseCount", 0),
            )
        )
    lines.append("")
    lines.append("### Exclusions and eligibility detail")
    lines.append("")
    for entry in fit_run["folds"]:
        training = entry["training"]
        validation = entry["validation"]
        lines.append(f"**Fold {entry['fold']}**")
        lines.append("")
        lines.append(
            "- training: raw date-window cases "
            f"{training['rawDateWindowCaseCount']}, non-training-split window cases "
            f"{training['nonTrainingSplitWindowCaseCount']}, conservative target "
            f"cap excluded {training['conservativeTargetCapExcludedCaseCount']}, "
            f"origin-not-before-cutoff excluded "
            f"{training['originNotBeforeStaticCutoffExcludedCaseCount']}, fit "
            f"input cases {training['fitInputCaseCount']}, eligible "
            f"observations {training['observationCount']}, outcomes "
            f"{training['outcomeCount']}."
        )
        lines.append(
            "- training outcome exclusions: "
            f"`{json.dumps(training['diagnostics'], sort_keys=True)}`"
        )
        if training.get("fitInputSplitCounts") is not None:
            lines.append(
                "- training input split counts: "
                f"`{json.dumps(training.get('fitInputSplitCounts'), sort_keys=True)}`"
            )
        lines.append(
            "- validation: raw cases "
            f"{validation['rawDateWindowCaseCount']}, raw outcomes "
            f"{validation['rawDateWindowOutcomeCount']}, eligible observations "
            f"{validation['eligibleObservationCount']}, eligible outcomes "
            f"{validation['eligibleOutcomeCount']}; manifest-declared validation "
            f"cases/outcomes "
            f"{validation['datasetManifestValidationCaseCount']}/"
            f"{validation['datasetManifestValidationOutcomeCount']}."
        )
        lines.append(
            "- validation exclusions: "
            f"`{json.dumps(validation['diagnostics'], sort_keys=True)}`"
        )
        lines.append(
            "- discipline flags among eligible: training "
            f"`{json.dumps(training['discipline'], sort_keys=True)}`, validation "
            f"`{json.dumps(validation['discipline'], sort_keys=True)}`."
        )
        lines.append("")
    lines.append("## Dispersion calibration")
    lines.append("")
    for entry in fit_run["folds"]:
        calibration = entry["calibration"]
        lines.append(
            f"- **Fold {entry['fold']}:** source folds "
            f"`{calibration['sourceFolds']}`, observations "
            f"{calibration['validationObservations']}, outcomes "
            f"{calibration['validationOutcomes']}, defaultsApplied="
            f"`{calibration['defaultsApplied']}`, reason "
            f"`{calibration['reason']}`; gammaShapes="
            f"`{json.dumps(calibration['gammaShapes'], sort_keys=True)}`; "
            f"betaConcentrations="
            f"`{json.dumps(calibration['betaConcentrations'], sort_keys=True)}`."
        )
    lines.append("")
    lines.append(
        "Fold 1 has no earlier OOF predictions and records explicit "
        "Poisson/Binomial defaults. Later folds use only earlier folds whose "
        "labels are conservatively dated at or before the current cutoff minus "
        "one day. Final outcome revisions are retrospective and not verified "
        "known by the cutoff; that limitation is documented rather than hidden."
    )
    lines.append("")
    lines.append("## Conditional head metrics (grading only)")
    lines.append("")
    lines.append(
        "These are weighted held-out head diagnostics conditioned on realized "
        "outcome minutes/attempts. They are not whole-line forecast scores and "
        "do not consume target minutes/attempts at prediction time."
    )
    lines.append("")
    lines.append(
        "| Fold | count Poisson logscore | count Gamma-Poisson logscore | "
        "conversion Binomial logscore | conversion Beta-Binomial logscore |"
    )
    lines.append("|---:|---:|---:|---:|---:|")
    for entry in fit_run["folds"]:
        count_free = entry["metrics"]["countDispersionFree"]["pooled"][
            "poissonLogScore"
        ]
        count_cal = entry["metrics"]["countCalibrated"]["pooled"][
            "gammaPoissonLogScore"
        ]
        conv_free = entry["metrics"]["conversionDispersionFree"]["pooled"][
            "binomialLogScore"
        ]
        conv_cal = entry["metrics"]["conversionCalibrated"]["pooled"][
            "betaBinomialLogScore"
        ]
        lines.append(
            f"| {entry['fold']} | {count_free} | {count_cal} | "
            f"{conv_free} | {conv_cal} |"
        )
    lines.append("")
    lines.append("## Draws")
    lines.append("")
    if draw_run is None:
        lines.append(
            "Draws were not attempted. Shooting rates/probabilities are exact "
            "in each `predictions.npz`; no minutes exposure was available at "
            "the time of this report."
        )
    else:
        lines.append(
            f"Draw stage consumed `{draw_run.get('exposureRoot')}`. Total matched "
            f"cases {draw_run.get('drawCaseCount')}, missing exposure cases "
            f"{draw_run.get('missingExposureCaseCount')}, blocker counts "
            f"`{json.dumps(draw_run.get('blockerCounts'), sort_keys=True)}`."
        )
        lines.append("")
        lines.append(
            "| Fold | status | validation cases | eligible grading | matched "
            "| missing | draws | draw file SHA-256 |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---|")
        for fold_key, entry in sorted(
            (draw_run.get("draws") or {}).items(), key=lambda item: int(item[0])
        ):
            lines.append(
                f"| {fold_key} | {entry.get('status')} | "
                f"{entry.get('validationCaseCount', '')} | "
                f"{entry.get('eligibleGradingCaseCount', '')} | "
                f"{entry.get('matchedExposureCaseCount', 0)} | "
                f"{entry.get('missingExposureCaseCount', 0)} | "
                f"{entry.get('drawCount', 0)} | "
                f"{entry.get('drawsNpzSha256', '')} |"
            )
        lines.append("")
        lines.append(
            "Each draw is a coherent shooting box line with the exact identities "
            "`pts = 2*fg2m + 3*fg3m + ftm`, `fgm = fg2m + fg3m`, and "
            "`fga = fg2a + fg3a`; `gameMinutes` is copied exactly from the "
            "shared exposure artifact. Draws cover all raw validation-window "
            "cases (all origins) for which shared exposure exists; the "
            "`eligibleForGrading` flag marks verified played positive-minute "
            "valid-box observations used by the metrics and dispersion "
            "calibration. Non-shooting fields are intentionally "
            "absent/zero-placeholder territory for the composer."
        )
    lines.append("")
    if diagnostic_run is not None:
        diag = diagnostic_run
        training = diag.get("training") or {}
        validation = diag.get("validation") or {}
        calibration = diag.get("calibration") or {}
        metrics = diag.get("metrics") or {}
        artifact = diag.get("artifact") or {}
        predictions = diag.get("predictions") or {}
        draws = diag.get("draws") or {}
        diag_checks = diag.get("checks") or {}
        lines.append(
            "## Separate reserved_diagnostic block "
            "(already-inspected development diagnostic)"
        )
        lines.append("")
        lines.append(
            "**This block is separate from folds 1-6.** It covers "
            "`2026-12-01` through `2026-12-15`, was already inspected in "
            "Part I, and is **not** an untouched holdout, confirmation or "
            "activation/comparator evidence. It is exported so downstream "
            "work can consume an aligned diagnostic package without "
            "contaminating folds 1-6."
        )
        lines.append("")
        lines.append(
            "Because the shared fold-artifact contract only permits rolling "
            "folds 1-6, this block uses a legacy non-fold shooting artifact "
            "(`part2-task5-shooting-artifact-2`) with additive payload and "
            "sidecar diagnostic labels. The shared non-fold loader defaults "
            "its `evidence_kind` attribute to `unspecified_not_claimed_real`; "
            "consumers must read `blockType`, `sourceVersions`, the payload "
            "and `run_diagnostic.json` for the retrospective-diagnostic label."
        )
        lines.append("")
        lines.append(f"- **Block label:** `{diag.get('blockType')}`")
        lines.append(
            f"- **Static fit cutoff:** `{diag.get('staticFitCutoff')}` "
            f"(earliest validation origin "
            f"`{diag.get('earliestValidationOrigin')}` minus 1 microsecond)"
        )
        lines.append(
            "- **Conservative training cap:** targetDate <= "
            f"`{diag.get('trainingTargetDateMax')}`"
        )
        lines.append(
            f"- **Training:** fit input cases "
            f"{training.get('fitInputCaseCount')}, eligible observations "
            f"{training.get('observationCount')}, outcomes "
            f"{training.get('outcomeCount')}; split counts "
            f"`{json.dumps(training.get('splitCounts'), sort_keys=True)}`; "
            f"same-day-cutoff excluded cases "
            f"{training.get('sameDayCutoffDateExcludedCaseCount')}, "
            f"origin-not-before-cutoff excluded cases "
            f"{training.get('originNotBeforeStaticCutoffExcludedCaseCount')}, "
            f"later-than-cutoff cases {training.get('laterThanCutoffCaseCount')}."
        )
        lines.append(
            "- **Training exclusions:** "
            f"`{json.dumps(training.get('diagnostics'), sort_keys=True)}`"
        )
        lines.append(
            f"- **Validation:** raw date-window cases "
            f"{validation.get('rawDateWindowCaseCount')}, "
            f"reserved_diagnostic split cases "
            f"{validation.get('reservedDiagnosticSplitCaseCount')}, "
            f"other-split window cases "
            f"{validation.get('otherSplitWindowCaseCount')}, eligible "
            f"observations {validation.get('eligibleObservationCount')}, "
            f"eligible outcomes {validation.get('eligibleOutcomeCount')}, "
            f"prediction cases {validation.get('predictionCaseCount')}, "
            f"eligible-for-grading {validation.get('eligibleGradingCaseCount')}."
        )
        lines.append(
            "- **Validation exclusions:** "
            f"`{json.dumps(validation.get('diagnostics'), sort_keys=True)}`"
        )
        lines.append(
            f"- **Dispersion:** source folds `{calibration.get('sourceFolds')}`, "
            f"observations {calibration.get('validationObservations')}, "
            f"outcomes {calibration.get('validationOutcomes')}, "
            f"defaultsApplied=`{calibration.get('defaultsApplied')}`; "
            f"gammaShapes=`{json.dumps(calibration.get('gammaShapes'), sort_keys=True)}`; "
            f"betaConcentrations=`{json.dumps(calibration.get('betaConcentrations'), sort_keys=True)}`."
        )
        lines.append(
            "- **Conditional metrics (grading only):** count Poisson "
            f"`{(metrics.get('countDispersionFreePooled') or {}).get('poissonLogScore')}`, "
            "count Gamma-Poisson "
            f"`{(metrics.get('countCalibratedPooled') or {}).get('gammaPoissonLogScore')}`, "
            "conversion Binomial "
            f"`{(metrics.get('conversionDispersionFreePooled') or {}).get('binomialLogScore')}`, "
            "conversion Beta-Binomial "
            f"`{(metrics.get('conversionCalibratedPooled') or {}).get('betaBinomialLogScore')}`."
        )
        lines.append(
            f"- **Artifact:** `{artifact.get('dir')}` "
            f"(`{artifact.get('artifactKind')}`), manifest SHA-256 "
            f"`{artifact.get('manifestSha256')}`, payload SHA-256 "
            f"`{artifact.get('payloadSha256')}`, models SHA-256 "
            f"`{artifact.get('modelsSha256')}`."
        )
        lines.append(
            f"- **Predictions:** `{predictions.get('npz')}` SHA-256 "
            f"`{predictions.get('npzSha256')}`; compact "
            f"`{predictions.get('compact')}` SHA-256 "
            f"`{predictions.get('compactSha256')}`."
        )
        lines.append(
            f"- **Draws:** status `{draws.get('status')}`, drawCount "
            f"`{draws.get('drawCount')}`, validation cases "
            f"{draws.get('validationCaseCount')}, eligible-for-grading "
            f"{draws.get('eligibleGradingCaseCount')}, matched "
            f"{draws.get('matchedExposureCaseCount')}, missing "
            f"{draws.get('missingExposureCaseCount')}, exposure "
            f"`{(draws.get('exposure') or {}).get('path')}` SHA-256 "
            f"`{(draws.get('exposure') or {}).get('sha256')}`, draws NPZ "
            f"SHA-256 `{draws.get('drawsNpzSha256')}`."
        )
        if draws.get("status") != "complete":
            lines.append(
                f"- **Draw blockers:** "
                f"`{json.dumps(draws.get('blockers'), sort_keys=True)}` "
                f"(required paths: "
                f"`{json.dumps(draws.get('requiredExposurePaths'), sort_keys=True)}`). "
                "No minutes were fabricated."
            )
        lines.append(
            "- **Diagnostic checks passed:** "
            f"`{bool(all(diag_checks.values())) if diag_checks else None}`; "
            f"by check: `{json.dumps(diag_checks, sort_keys=True)}`."
        )
    lines.append("")
    lines.append("## Validation checks")
    lines.append("")
    by_check = final_manifest["checks"]["byCheck"]
    for key in sorted(by_check):
        lines.append(f"- `{key}`: **{by_check[key]}**")
    lines.append("")
    lines.append(
        "Uniqueness checks cover within-fold case IDs, outcome/origin pairs, and "
        "disjoint training/validation outcome/case IDs. Shape, finiteness, and "
        "cutoff constraints are checked per fold in the manifest."
    )
    lines.append("")
    lines.append("## Artifact hashes")
    lines.append("")
    lines.append("| Fold | artifact manifest SHA-256 | payload SHA-256 | models SHA-256 | predictions NPZ SHA-256 |")
    lines.append("|---:|---|---|---|---|")
    for entry in fit_run["folds"]:
        artifact = entry["artifact"]
        lines.append(
            f"| {entry['fold']} | `{artifact['manifestSha256']}` | "
            f"`{artifact['payloadSha256']}` | `{artifact['modelsSha256']}` | "
            f"`{entry['predictions']['npzSha256']}` |"
        )
    lines.append("")
    lines.append(
        f"The output root has a raw-file `SHA256SUMS` covering every file except "
        "itself. The final manifest is "
        f"`{manifest_path}` (raw SHA-256 `{manifest_file_sha}`)."
    )
    lines.append("")
    lines.append("## Limitations and non-claims")
    lines.append("")
    for limitation in final_manifest["limitations"]:
        lines.append(f"- {limitation}")
    lines.append("")
    lines.append("## Source-manifest facts")
    lines.append("")
    lines.append(
        "- dataset files: `"
        + json.dumps(fit_run["datasetFiles"], sort_keys=True)
        + "`"
    )
    lines.append(
        "- database: `" + json.dumps(fit_run["db"], sort_keys=True) + "`"
    )
    lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def write_sha256sums(out_root: Path) -> Path:
    lines = []
    for path in sorted(out_root.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        lines.append(f"{sha256_file(path)}  {path.relative_to(out_root).as_posix()}\n")
    sums_path = out_root / "SHA256SUMS"
    sums_path.write_text("".join(lines), encoding="utf-8")
    return sums_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Retrospective non-authoritative earlier-fold shooting OOF on "
            "v2-diagnostic-full using legacy shooting APIs"
        )
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--exposure-root", type=Path, default=DEFAULT_EXPOSURE_ROOT
    )
    parser.add_argument(
        "--folds", type=int, nargs="+", default=[1, 2, 3, 4]
    )
    parser.add_argument(
        "--stage",
        choices=(
            "all",
            "fit",
            "draw",
            "extend",
            "report",
            "diagnostic",
            "diagnostic-draw",
        ),
        default="all",
    )
    parser.add_argument(
        "--execution-timestamp", default=DEFAULT_EXECUTION_TIMESTAMP
    )
    parser.add_argument(
        "--command",
        default=None,
        help="Exact reproduction command string recorded in metadata/report",
    )
    args = parser.parse_args(argv)
    if args.folds != sorted(set(args.folds)):
        raise SystemExit("--folds must be strictly increasing and unique")
    if args.stage != "extend" and args.folds != list(
        range(1, max(args.folds) + 1)
    ):
        raise SystemExit(
            "--folds must be a contiguous prefix 1..N so earlier-fold "
            "dispersion calibration is well-defined (use --stage extend for "
            "existing-package extension)"
        )
    if args.command is None:
        args.command = (
            "PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 "
            "OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 "
            "NUMEXPR_NUM_THREADS=4 "
            + " ".join(
                shlex.quote(item)
                for item in [sys.executable, *sys.argv]
            )
        )
    return args


def main(argv=None):
    args = parse_args(argv)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    fit_run = None
    draw_run = None
    diagnostic_run = None
    if args.stage in ("all", "fit"):
        dataset_files = inspect_dataset_files(Path(args.dataset))
        db_info = inspect_db_read_only(Path(args.db))
        dataset_loaded = load_dataset(Path(args.dataset))
        dataset_loaded["files"] = dataset_files
        print(
            json.dumps(
                {
                    "phase": "dataset_loaded",
                    "cases": len(dataset_loaded["cases"]),
                    "outcomes": len(dataset_loaded["outcomes"]),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        fit_run = run_fit_stage(args, dataset_loaded, db_info)
        del dataset_loaded
        gc.collect()
    elif args.stage == "extend":
        fit_path = out_root / "run_fit.json"
        draw_path = out_root / "run_draw.json"
        if not fit_path.exists() or not draw_path.exists():
            raise FileNotFoundError(
                "extension requires existing run_fit.json and run_draw.json"
            )
        existing_fit_run = json.loads(
            fit_path.read_text(encoding="utf-8")
        )
        existing_draw_run = json.loads(
            draw_path.read_text(encoding="utf-8")
        )
        dataset_files = inspect_dataset_files(Path(args.dataset))
        db_info = inspect_db_read_only(Path(args.db))
        dataset_loaded = load_dataset(Path(args.dataset))
        dataset_loaded["files"] = dataset_files
        print(
            json.dumps(
                {
                    "phase": "dataset_loaded",
                    "cases": len(dataset_loaded["cases"]),
                    "outcomes": len(dataset_loaded["outcomes"]),
                    "extensionFolds": args.folds,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        fit_run = run_fit_stage(
            args,
            dataset_loaded,
            db_info,
            existing_fit_run=existing_fit_run,
        )
        del dataset_loaded
        gc.collect()
        draw_run = run_draw_stage(
            args,
            fit_run,
            target_folds=args.folds,
            existing_draw_run=existing_draw_run,
        )
    elif args.stage == "diagnostic":
        dataset_files = inspect_dataset_files(Path(args.dataset))
        db_info = inspect_db_read_only(Path(args.db))
        dataset_loaded = load_dataset(Path(args.dataset))
        dataset_loaded["files"] = dataset_files
        print(
            json.dumps(
                {
                    "phase": "dataset_loaded",
                    "cases": len(dataset_loaded["cases"]),
                    "outcomes": len(dataset_loaded["outcomes"]),
                    "diagnosticOnly": True,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        diagnostic_run = run_diagnostic_stage(
            args, dataset_loaded, db_info
        )
        del dataset_loaded
        gc.collect()
    if fit_run is None:
        fit_path = out_root / "run_fit.json"
        if not fit_path.exists():
            raise FileNotFoundError(
                f"fit stage metadata missing: {fit_path}; run --stage fit first"
            )
        fit_run = json.loads(fit_path.read_text(encoding="utf-8"))
    diag_path = out_root / "run_diagnostic.json"
    if args.stage == "diagnostic":
        if not diag_path.exists():
            raise FileNotFoundError(
                f"diagnostic stage metadata missing: {diag_path}"
            )
        diagnostic_run = json.loads(diag_path.read_text(encoding="utf-8"))
    elif args.stage == "diagnostic-draw":
        if not diag_path.exists():
            raise FileNotFoundError(
                f"diagnostic stage metadata missing: {diag_path}; run "
                "--stage diagnostic first"
            )
        diagnostic_run = json.loads(diag_path.read_text(encoding="utf-8"))
        draws_entry = run_diagnostic_draw_for_entry(args, diagnostic_run)
        diagnostic_run["draws"] = draws_entry
        if draws_entry.get("command") is not None:
            diagnostic_run["drawCommand"] = draws_entry.pop("command")
        write_json(diag_path, diagnostic_run)
    elif diag_path.exists():
        diagnostic_run = json.loads(diag_path.read_text(encoding="utf-8"))
    draw_path = out_root / "run_draw.json"
    if args.stage in ("all", "draw"):
        draw_run = run_draw_stage(args, fit_run)
    elif draw_run is None and draw_path.exists():
        draw_run = json.loads(draw_path.read_text(encoding="utf-8"))
    final_manifest = build_final_manifest(
        args, fit_run, draw_run, diagnostic_run
    )
    report_path = write_report(
        args, fit_run, draw_run, final_manifest, diagnostic_run
    )
    sums_path = write_sha256sums(out_root)
    print(
        json.dumps(
            {
                "phase": "complete",
                "outputRoot": str(out_root),
                "manifest": str(out_root / "oof_manifest.json"),
                "manifestSha256": sha256_file(out_root / "oof_manifest.json"),
                "sha256sums": str(sums_path),
                "report": str(report_path),
                "reportSha256": sha256_file(report_path),
                "folds": fit_run["fitFolds"],
                "drawCaseCount": (
                    draw_run.get("drawCaseCount") if draw_run else 0
                ),
                "diagnosticPresent": diagnostic_run is not None,
                "diagnosticDrawStatus": (
                    (diagnostic_run.get("draws") or {}).get("status")
                    if diagnostic_run
                    else None
                ),
                "diagnosticDrawCaseCount": (
                    (diagnostic_run.get("draws") or {}).get(
                        "matchedExposureCaseCount"
                    )
                    if diagnostic_run
                    else 0
                ),
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
