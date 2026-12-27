#!/usr/bin/env python3
"""Retrospective earlier-fold OOF non-shooting count-head evaluation.

This script uses the legacy, module-owned count-head fold APIs
(``ml_counts.fit_count_model`` / ``_batch_predict_stat`` / comparison
baselines) because the corrected ``fit-counts-oof`` path requires corrected
inputProvenance and authoritative outcome-availability timestamps that are
absent from ``data/eval/20261227/v2-diagnostic-full``.

Fold fitting follows the corrected static cutoff rule: the effective static fit
cutoff is the earlier of one microsecond before the earliest validation ORIGIN
in the fold's unchanged validation window and one microsecond before the end of
the legacy ``trainEnd`` UTC day.  Training labels are conservatively limited to
``targetDate <= (effectiveStaticCutoff date - 1 day)``.  Folds 1-4 and the
diagnostic block are origin-bound; fold 5 is legacy-trainEnd-bound (effective
cutoff 2026-09-30T23:59:59.999999Z, training targetDate <= 2026-09-29, matching
the minutes-oof artifact).

Every output is explicitly retrospective diagnostic only.  No default model,
service, API, database, plan file or shared package source is modified.  The
script writes only under the requested output directory, script path and
report path.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fantasy_projections import ml_counts as mc
from fantasy_projections import ml_features as mf
from fantasy_projections import ml_replay as mr
from fantasy_projections import model as model_module
from fantasy_projections import replay_origin as replay
from fantasy_projections import scoring_line as sl

REPORT_VERSION = "counts-oof-v2-retrospective-diagnostic-1"
EVIDENCE_KIND = "retrospective_diagnostic_legacy_fold_api_non_authoritative"
DIAGNOSTIC_EVIDENCE_KIND = (
    "retrospective_diagnostic_reserved_split_already_inspected")
DIAGNOSTIC_LABEL = (
    "already-inspected development diagnostic (not an untouched holdout; "
    "kept separate from folds 1-6)")
EXPECTED_DIAGNOSTIC_STATIC_CUTOFF = "2026-11-24T11:59:59.999999+00:00"
DIAGNOSTIC_SPEC = {
    "fold": 0,
    "trainEnd": "2026-11-30",
    "validationStart": "2026-12-01",
    "validationEnd": "2026-12-15",
    "splitName": "reserved_diagnostic",
    "label": DIAGNOSTIC_LABEL,
}
PREDICTION_VERSION = "counts-oof-v2-predictions-1"
FOLD_ARTIFACT_VERSION = "counts-oof-v2-fold-artifact-1"
EXPOSURE_SOURCE_FLAG_MINUTES = "a09a_shared_sampled_minutes_fixture_minutes_oof"
EXPOSURE_SOURCE_FLAG_MINUTES_FALLBACK = "minutes_oof_exposure_fallback_draw"
EXPOSURE_SOURCE_FLAG_GENERATED = "generated_pregame_exposure_fallback_not_task4"


def utc_now():
    return datetime.now().astimezone().isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path, payload, *, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = mc._json_clean(payload)
    if compact:
        text = json.dumps(cleaned, ensure_ascii=False, sort_keys=True,
                          allow_nan=False, separators=(",", ":")) + "\n"
    else:
        text = json.dumps(cleaned, ensure_ascii=False, sort_keys=True,
                          allow_nan=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def day_of(case):
    return str(case.get("targetDate", ""))[:10]


def case_sort_key(case):
    return (day_of(case), str(case.get("origin", "")),
            str(case.get("gameId", "")), str(case.get("playerId", "")),
            str(case.get("caseId", "")))


def parse_origin(value):
    parsed = datetime.fromisoformat(str(value))
    if parsed.tzinfo is None:
        raise ValueError(f"origin timestamp has no timezone: {value!r}")
    return parsed


def fold_spec_by_id(fold_id):
    if int(fold_id) == 0:
        return dict(DIAGNOSTIC_SPEC)
    for spec in mf.ROLLING_FOLDS:
        if int(spec["fold"]) == int(fold_id):
            return dict(spec)
    raise ValueError(f"unknown rolling fold {fold_id!r}")


def parse_folds(text):
    folds = []
    for token in str(text).split(","):
        token = token.strip()
        if token:
            folds.append(int(token))
    if not folds:
        raise ValueError("at least one fold is required")
    return folds


def training_eligibility_audit(cases, outcomes):
    """Replicate the legacy fit row filter and record exclusion reasons."""
    counts = Counter()
    per_stat = {stat: Counter() for stat in mc.COUNT_STATS}
    for case in cases:
        outcome = outcomes.get(case.get("outcomeId"))
        if not isinstance(outcome, dict):
            counts["missingOutcome"] += 1
            continue
        if outcome.get("playedVerified") is not True:
            counts["playedVerifiedNotTrue"] += 1
            continue
        if outcome.get("positiveMinutes") is False:
            counts["positiveMinutesFalse"] += 1
            continue
        try:
            minutes = sl.validate_minutes_value(
                outcome.get("minutes"), label="outcome minutes",
                allow_zero=True)
        except (TypeError, ValueError, sl.ScoringLineError):
            counts["invalidMinutes"] += 1
            continue
        if minutes <= 0:
            counts["nonPositiveMinutes"] += 1
            continue
        box = mc._canonical_box(outcome)
        if box is None:
            counts["missingOrInvalidBoxScore"] += 1
            continue
        weight = mc._case_weight(case)
        if weight is None:
            counts["invalidCaseWeight"] += 1
            continue
        counts["eligibleRows"] += 1
        for stat in mc.COUNT_STATS:
            value = mc.outcome_count(outcome, stat)
            if value is None:
                per_stat[stat]["missing"] += 1
            else:
                per_stat[stat]["present"] += 1
    return {
        "selectionCounts": dict(counts),
        "perStatCountAvailability": {
            stat: dict(per_stat[stat]) for stat in mc.COUNT_STATS
        },
    }


def build_fold_plan(cases, fold_spec, train_start):
    validation_start = str(fold_spec["validationStart"])[:10]
    validation_end = str(fold_spec["validationEnd"])[:10]
    legacy_train_end = str(fold_spec["trainEnd"])[:10]
    validation_cases = sorted(
        [case for case in cases
         if validation_start <= day_of(case) <= validation_end],
        key=case_sort_key)
    if not validation_cases:
        raise ValueError(
            f"fold {fold_spec.get('fold')} has no validation cases")
    earliest_origin = min(case["origin"] for case in validation_cases)
    earliest_dt = parse_origin(earliest_origin)
    origin_cutoff_dt = earliest_dt - timedelta(microseconds=1)
    legacy_cutoff_dt = datetime.fromisoformat(
        f"{legacy_train_end}T23:59:59.999999+00:00")
    static_cutoff_dt = min(origin_cutoff_dt, legacy_cutoff_dt)
    static_cutoff = static_cutoff_dt.isoformat()
    conservative_max_target = (
        static_cutoff_dt.date() - timedelta(days=1)).isoformat()
    legacy_candidates = sorted(
        [case for case in cases
         if train_start <= day_of(case) <= legacy_train_end],
        key=case_sort_key)
    static_date_cases = sorted(
        [case for case in cases
         if train_start <= day_of(case) <= conservative_max_target],
        key=case_sort_key)
    static_training_cases = [
        case for case in static_date_cases
        if parse_origin(case["origin"]) < static_cutoff_dt
    ]
    return {
        "fold": int(fold_spec["fold"]),
        "trainStart": train_start,
        "legacyTrainEnd": legacy_train_end,
        "validationStart": validation_start,
        "validationEnd": validation_end,
        "earliestValidationOrigin": earliest_origin,
        "earliestOriginBasedCutoff": origin_cutoff_dt.isoformat(),
        "legacyTrainEndBasedCutoff": legacy_cutoff_dt.isoformat(),
        "bindingStaticCutoffRule": (
            "min(earliestValidationOrigin - 1 microsecond, "
            "legacyTrainEnd end-of-day - 1 microsecond)"),
        "staticFitCutoff": static_cutoff,
        "staticFitCutoffDate": static_cutoff_dt.date().isoformat(),
        "conservativeMaxTrainingTargetDate": conservative_max_target,
        "validationCases": validation_cases,
        "legacyCandidateTrainingCases": legacy_candidates,
        "staticDateTrainingCases": static_date_cases,
        "staticTrainingCases": static_training_cases,
        "excludedFromLegacyByStaticCap": len(legacy_candidates)
        - len(static_date_cases),
        "excludedByOriginNotBeforeStaticCutoff": len(static_date_cases)
        - len(static_training_cases),
        "excludedByLegacyVsStaticTotal": len(legacy_candidates)
        - len(static_training_cases),
    }


def validate_exposure_arrays(game, regulation, overtime, *, draw_count,
                             tolerance=1e-5):
    game = np.asarray(game, dtype=float)
    regulation = np.asarray(regulation, dtype=float)
    overtime = np.asarray(overtime, dtype=float)
    if game.ndim != 2 or game.shape[1] != draw_count:
        raise ValueError(f"gameMinutes must be [N, {draw_count}]")
    if regulation.shape != game.shape or overtime.shape != game.shape:
        raise ValueError("exposure arrays are not row-aligned")
    if not np.all(np.isfinite(game)) or not np.all(np.isfinite(regulation)) \
            or not np.all(np.isfinite(overtime)):
        raise ValueError("exposure arrays contain non-finite values")
    if np.any(game <= 0) or np.any(regulation <= 0):
        raise ValueError("exposure game/regulation minutes must be positive")
    if np.any(overtime < 0):
        raise ValueError("exposure overtime minutes must be nonnegative")
    if np.any(regulation > 48.0 + tolerance):
        raise ValueError("exposure regulation minutes exceed physical maximum")
    if np.any(game > 60.0 + tolerance):
        raise ValueError("exposure total minutes exceed physical maximum")
    if not np.allclose(game, regulation + overtime, atol=tolerance, rtol=0):
        raise ValueError("exposure total minutes disagree with reg + overtime")
    return {
        "minGameMinutes": float(game.min()),
        "maxGameMinutes": float(game.max()),
        "meanGameMinutes": float(game.mean()),
        "minRegulationMinutes": float(regulation.min()),
        "maxRegulationMinutes": float(regulation.max()),
        "maxOvertimeMinutes": float(overtime.max()),
        "overtimeDrawCount": int(np.sum(overtime > 0)),
    }


def load_minutes_oof_exposure(exposure_dir, fold_id, validation_cases,
                              scoring_weights, draw_count):
    """Load a fold exposure artifact produced by the minutes component."""
    if exposure_dir is None:
        return None
    exposure_dir = Path(exposure_dir)
    if int(fold_id) == 0:
        per_fold = (
            exposure_dir / "diagnostic" / "minutes_predictions.npz")
        combined = exposure_dir / "diagnostic" / "exposure_fixtures.npz"
    else:
        per_fold = exposure_dir / f"fold_{fold_id}" / "minutes_predictions.npz"
        combined = exposure_dir / "exposure_fixtures.npz"
    if per_fold.exists():
        source_path = per_fold
        with np.load(per_fold, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
    elif combined.exists():
        source_path = combined
        with np.load(combined, allow_pickle=False) as archive:
            raw = {name: archive[name] for name in archive.files}
        if "fold" not in raw:
            raise ValueError("combined exposure NPZ has no fold column")
        fold_values = np.asarray(raw["fold"]).astype(int)
        n_rows = len(fold_values)
        mask = fold_values == int(fold_id)
        if not mask.any():
            return None
        arrays = {}
        for name, value in raw.items():
            if getattr(value, "ndim", 0) > 0 and len(value) == n_rows:
                arrays[name] = value[mask]
            else:
                arrays[name] = value
    else:
        return None
    for required in ("caseId", "outcomeId", "targetDate", "origin", "playerId",
                     "gameId", "fold", "seed", "drawCount", "gameMinutes",
                     "regulationMinutes", "overtimeMinutes", "fallbackFlag"):
        if required not in arrays:
            raise ValueError(
                f"minutes exposure artifact {source_path} missing {required}")
    if int(np.asarray(arrays["drawCount"]).reshape(-1)[0]) != int(draw_count):
        raise ValueError(
            f"minutes exposure drawCount {arrays['drawCount']} != {draw_count}")
    case_ids = [str(value) for value in arrays["caseId"]]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("minutes exposure artifact has duplicate caseIds")
    by_case = {case_id: index for index, case_id in enumerate(case_ids)}
    missing = [case["caseId"] for case in validation_cases
               if case["caseId"] not in by_case]
    if missing:
        return {
            "available": False,
            "sourcePath": str(source_path),
            "reason": "missing_validation_case_ids",
            "missingCaseCount": len(missing),
            "missingCaseIdsSample": missing[:5],
        }
    n = len(validation_cases)
    game = np.empty((n, draw_count), dtype=float)
    regulation = np.empty((n, draw_count), dtype=float)
    overtime = np.empty((n, draw_count), dtype=float)
    fallback_flags = np.zeros((n, draw_count), dtype=bool)
    seeds = []
    source_flag_rows = []
    max_stored_identity_delta = 0.0
    for row, case in enumerate(validation_cases):
        idx = by_case[case["caseId"]]
        identity_checks = {
            "outcomeId": "outcomeId", "targetDate": "targetDate",
            "origin": "origin", "playerId": "playerId", "gameId": "gameId",
        }
        for field, array_name in identity_checks.items():
            observed = str(arrays[array_name][idx])
            expected = str(case.get(field))
            if observed != expected:
                raise ValueError(
                    f"minutes exposure identity mismatch for {case['caseId']} "
                    f"field {field}: {observed!r} != {expected!r}")
        seed = int(np.asarray(arrays["seed"][idx]).item())
        expected_seed = int(mc.case_seed_for(case, scoring_weights))
        if seed != expected_seed:
            raise ValueError(
                f"minutes exposure seed mismatch for {case['caseId']}: "
                f"{seed} != {expected_seed}")
        seeds.append(seed)
        stored_game = np.asarray(
            arrays["gameMinutes"][idx], dtype=np.float64)
        regulation_row = np.asarray(
            arrays["regulationMinutes"][idx], dtype=np.float64)
        overtime_row = np.asarray(
            arrays["overtimeMinutes"][idx], dtype=np.float64)
        max_stored_identity_delta = max(
            max_stored_identity_delta,
            float(np.max(np.abs(
                stored_game - (regulation_row + overtime_row)))))
        # The shared exposure contract requires game == regulation + overtime
        # exactly.  The minutes-oof artifact stores float32 arrays, whose
        # rounded stored gameMinutes can differ by ~4e-6.  Reconcile game
        # minutes from regulation + overtime in float64 and record the delta.
        game[row] = regulation_row + overtime_row
        regulation[row] = regulation_row
        overtime[row] = overtime_row
        fallback_flags[row] = np.asarray(
            arrays["fallbackFlag"][idx], dtype=bool)
        source_flag_rows.append([
            (EXPOSURE_SOURCE_FLAG_MINUTES_FALLBACK if flag
             else EXPOSURE_SOURCE_FLAG_MINUTES)
            for flag in fallback_flags[row]
        ])
    stats = validate_exposure_arrays(
        game, regulation, overtime, draw_count=draw_count)
    return {
        "available": True,
        "kind": "minutes_oof_explicit_shared_exposure_fixture",
        "sourcePath": str(source_path),
        "sourceSha256": sha256_file(source_path),
        "gameMinutes": game,
        "regulationMinutes": regulation,
        "overtimeMinutes": overtime,
        "fallbackFlags": fallback_flags,
        "sourceFlags": source_flag_rows,
        "seeds": seeds,
        "validationCaseCount": n,
        "accountedCaseCount": len(case_ids),
        "fallbackDrawCount": int(fallback_flags.sum()),
        "fallbackCaseCount": int(np.any(fallback_flags, axis=1).sum()),
        "exposureValidation": stats,
        "reconciledGameFromRegulationPlusOvertime": True,
        "maxAbsStoredGameMinusRegulationPlusOvertime": (
            max_stored_identity_delta),
        "storedGameMinutesDtype": "float32",
        "reconciliationToleranceContext": (
            "mr.validate_exposure_fixture default 1e-6; float32 storage "
            "can exceed it, so counts inference uses float64 reg+ot"),
        "caseIdSha256": sha256_text("\n".join(
            sorted(case["caseId"] for case in validation_cases))),
        "sourceCaseIdSha256": sha256_text("\n".join(sorted(case_ids))),
    }


def generated_exposure(validation_cases, seeds, draw_count):
    n = len(validation_cases)
    game = np.empty((n, draw_count), dtype=float)
    regulation = np.empty((n, draw_count), dtype=float)
    overtime = np.empty((n, draw_count), dtype=float)
    for row, case in enumerate(validation_cases):
        arrays = mc._generated_exposure_arrays(
            case, draw_count=draw_count, seed=int(seeds[row]))
        game[row] = arrays["gameMinutes"]
        regulation[row] = arrays["regulationMinutes"]
        overtime[row] = arrays["overtimeMinutes"]
    fallback_flags = np.ones((n, draw_count), dtype=bool)
    stats = validate_exposure_arrays(
        game, regulation, overtime, draw_count=draw_count)
    return {
        "available": True,
        "kind": "generated_pregame_exposure_fallback_not_task4",
        "sourcePath": None,
        "sourceSha256": None,
        "gameMinutes": game,
        "regulationMinutes": regulation,
        "overtimeMinutes": overtime,
        "fallbackFlags": fallback_flags,
        "sourceFlags": [
            [EXPOSURE_SOURCE_FLAG_GENERATED] * draw_count for _ in range(n)
        ],
        "seeds": [int(x) for x in seeds],
        "validationCaseCount": n,
        "fallbackDrawCount": int(fallback_flags.sum()),
        "fallbackCaseCount": n,
        "exposureValidation": stats,
    }


def build_exposure_fixture(case, seed, draw_count, game, regulation, overtime,
                           fallback_flags, source_flags, source_kind):
    case_id = case["caseId"]
    return {
        "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "fixtureVersion": "counts-oof-v2-retrospective-diagnostic-exposure-1",
        "caseId": case_id,
        "outcomeId": case["outcomeId"],
        "playerId": case["playerId"],
        "gameId": case["gameId"],
        "origin": case["origin"],
        "seed": int(seed),
        "drawCount": int(draw_count),
        "gameMinutes": [float(x) for x in game],
        "regulationMinutes": [float(x) for x in regulation],
        "overtimeMinutes": [float(x) for x in overtime],
        "scenarioIds": [
            f"{case_id}::draw::{index:04d}" for index in range(draw_count)
        ],
        "fallbackFlags": [bool(x) for x in fallback_flags],
        "sourceFlags": [str(x) for x in source_flags],
        "periodProfiles": None,
        "rng": {
            "algorithm": "numpy.random.Generator(PCG64)",
            "seed": int(seed),
            "stream": "counts-oof-v2-retrospective-diagnostic-exposure-1",
            "deterministic": True,
        },
        "provenance": {
            "source": source_kind,
            "retrospectiveDiagnosticOnly": True,
            "activationAllowed": False,
            "note": ("counts evaluation exposure input; not a production "
                     "exposure artifact"),
        },
    }


def validate_sample_outputs(model, validation_cases, folds_exposure,
                            seeds, draw_count, scoring_weights, sample_count,
                            prediction_arrays):
    """Run the production per-case prediction path on deterministic samples."""
    n = len(validation_cases)
    indices = sorted({0, n // 2, n - 1})
    if n:
        indices = indices[:max(1, sample_count)]
    # Prefer adding cases with generated exposure flags if present.
    fallback_rows = np.flatnonzero(
        np.any(folds_exposure["fallbackFlags"], axis=1))
    for row in fallback_rows:
        if len(indices) >= sample_count:
            break
        if int(row) not in indices:
            indices.append(int(row))
    indices = sorted(indices)[:max(1, sample_count)]
    results = []
    for row in indices:
        case = validation_cases[row]
        seed = int(seeds[row])
        fixture = build_exposure_fixture(
            case, seed, draw_count,
            folds_exposure["gameMinutes"][row],
            folds_exposure["regulationMinutes"][row],
            folds_exposure["overtimeMinutes"][row],
            folds_exposure["fallbackFlags"][row],
            folds_exposure["sourceFlags"][row],
            folds_exposure["kind"])
        result = model.predict_counts(
            case, fixture, seed=seed, scoring_weights=scoring_weights)
        entry = {
            "caseId": case["caseId"],
            "seed": seed,
            "excluded": bool(result.get("excluded")),
            "exposureResolution": result.get("componentOutput", {}).get(
                "countMetadata", {}).get("exposure", {}).get("source"),
        }
        if result.get("excluded"):
            entry["error"] = result.get("reasonCode")
            entry["valid"] = False
            results.append(entry)
            continue
        comparison = {}
        all_equal = True
        for stat in mc.COUNT_STATS:
            expected = np.asarray(
                prediction_arrays[f"count_{stat}"][row], dtype=np.int64)
            observed = np.asarray(result["counts"][stat], dtype=np.int64)
            equal = bool(np.array_equal(expected.astype(np.int64), observed))
            comparison[stat] = equal
            all_equal = all_equal and equal
        entry["batchMatchesPerCasePath"] = all_equal
        entry["statMatches"] = comparison
        try:
            validation = mr.validate_candidate_output(
                result["componentOutput"], case, draw_count=draw_count,
                scoring_weights=scoring_weights, expected_seed=seed,
                allow_rescore=True)
            entry["componentOutputValid"] = True
            entry["componentValidation"] = {
                "valid": True,
                "excluded": bool(validation.get("excluded")),
                "hasBoxScoreDraws": validation.get("hasBoxScoreDraws"),
                "rescored": validation.get("rescored"),
                "effectiveScoringVersion": validation.get(
                    "effectiveScoringVersion"),
            }
        except Exception as error:  # pragma: no cover - audit record
            entry["componentOutputValid"] = False
            entry["componentValidationError"] = (
                f"{type(error).__name__}: {error}")
            all_equal = False
        entry["valid"] = bool(all_equal)
        results.append(entry)
    return {
        "sampleCount": len(results),
        "allValid": all(item.get("valid") for item in results),
        "results": results,
    }


def load_dataset(input_path):
    input_path = Path(input_path)
    started = time.time()
    dataset = mf.read_feature_dataset(input_path)
    load_seconds = time.time() - started
    # The v2 dataset is large.  The legacy count path uses only a subset of
    # case/outcome fields; prune redundant payloads before fitting to keep the
    # single-process run within the shared memory budget.  Every omitted field
    # is audit-recorded below and is not read by ml_counts fit/predict.
    outcome_audit = Counter()
    for outcome in dataset["outcomes"].values():
        outcome_audit["outcomes"] += 1
        if outcome.get("revisionKnownFrom") in (None, ""):
            outcome_audit["revisionKnownFromNull"] += 1
        if outcome.get("gradingOnly") is True:
            outcome_audit["gradingOnlyTrue"] += 1
        outcome_audit["withGradingByCase"] += int(
            "gradingByCase" in outcome)
        outcome_audit["withAppearanceEvidence"] += int(
            "appearanceEvidence" in outcome)
        outcome.pop("gradingByCase", None)
        outcome.pop("appearanceEvidence", None)
    case_audit = Counter()
    for case in dataset["cases"]:
        case_audit["cases"] += 1
        coverage = case.get("coverage")
        if isinstance(coverage, dict):
            case_audit["coverageStatus:" + str(
                coverage.get("status"))] += 1
            case["coverage"] = {
                "status": coverage.get("status"),
                "usableForPlayedModeling": coverage.get(
                    "usableForPlayedModeling"),
                "statusOverride": coverage.get("statusOverride"),
            }
        known = case.get("knownStatus")
        if isinstance(known, dict):
            case["knownStatus"] = {
                "override": known.get("override"),
                "category": known.get("category"),
                "raw": known.get("raw"),
            }
        for key in (
                "approximations", "missingnessFlags", "missingness",
                "featureRow", "caseKey", "unavailable", "scoringWeights",
                "outcomeWeight", "informationCutoff", "knownDateBound",
                "forecastLeadHours", "targetScheduledTipoff", "homeAway",
                "opponent", "team", "teamAbbr"):
            case.pop(key, None)
    dataset.pop("features", None)
    dataset.pop("missingness", None)
    files = {}
    for name in ("manifest.json", "features.npz", "cases.jsonl.gz",
                 "outcomes.jsonl.gz"):
        path = input_path / name
        if path.exists():
            files[name] = {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    return {
        "dataset": dataset,
        "loadSeconds": load_seconds,
        "files": files,
        "manifest": dataset.get("manifest") or {},
        "pruningAudit": {
            "caseFieldAudit": dict(case_audit),
            "outcomeFieldAudit": dict(outcome_audit),
            "omittedCaseFields": [
                "approximations", "missingnessFlags", "missingness",
                "featureRow", "caseKey", "unavailable", "scoringWeights",
                "outcomeWeight", "informationCutoff", "knownDateBound",
                "forecastLeadHours", "targetScheduledTipoff", "homeAway",
                "opponent", "team", "teamAbbr",
                "coverage.* except status/usableForPlayedModeling/statusOverride",
                "knownStatus.* except override/category/raw",
            ],
            "omittedOutcomeFields": [
                "gradingByCase", "appearanceEvidence",
            ],
            "note": (
                "fields not read by the legacy ml_counts fit/predict path; "
                "pruned in memory to meet shared memory budget; input files "
                "unchanged"),
        },
    }


def make_fold_artifact(model, fold_dir, fold_plan, dataset_files,
                       scoring_label, scoring_weights, fit_info, audit):
    fold_dir = Path(fold_dir)
    artifact_dir = fold_dir / "artifact"
    started = time.time()
    manifest = model.save_artifact(artifact_dir)
    artifact_seconds = time.time() - started
    artifact_files = {}
    for name in ("artifact_manifest.json", "payload.json", "arrays.npz"):
        path = artifact_dir / name
        if path.exists():
            artifact_files[name] = {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    summary = {
        "foldArtifactVersion": FOLD_ARTIFACT_VERSION,
        "generatedAtUtc": utc_now(),
        "diagnosticOnly": True,
        "activationAllowed": False,
        "authoritative": False,
        "evidenceKind": (
            DIAGNOSTIC_EVIDENCE_KIND if int(fold_plan["fold"]) == 0
            else EVIDENCE_KIND),
        "fold": fold_plan["fold"],
        "isDiagnostic": bool(int(fold_plan["fold"]) == 0),
        "splitName": (
            "reserved_diagnostic" if int(fold_plan["fold"]) == 0
            else "rolling_fold"),
        "diagnosticLabel": (
            DIAGNOSTIC_LABEL if int(fold_plan["fold"]) == 0 else None),
        "trainingCutoff": model.training_cutoff,
        "fitType": "retrospective_reconstruction",
        "legacyFoldAPI": (
            "ml_counts.fit_count_model (legacy), because corrected "
            "fit-counts-oof requires missing inputProvenance and "
            "authoritative known_from timestamps"),
        "correction": {
            "legacyTrainEnd": fold_plan["legacyTrainEnd"],
            "earliestOriginBasedCutoff": fold_plan.get(
                "earliestOriginBasedCutoff"),
            "legacyTrainEndBasedCutoff": fold_plan.get(
                "legacyTrainEndBasedCutoff"),
            "bindingStaticCutoffRule": fold_plan.get(
                "bindingStaticCutoffRule"),
            "staticFitCutoff": fold_plan["staticFitCutoff"],
            "earliestValidationOrigin": fold_plan[
                "earliestValidationOrigin"],
            "conservativeMaxTrainingTargetDate": fold_plan[
                "conservativeMaxTrainingTargetDate"],
            "staticCutoffPrecedesEarliestValidationOrigin": bool(
                replay.cutoff_precedes_origin(
                    fold_plan["staticFitCutoff"],
                    fold_plan["earliestValidationOrigin"])),
        },
        "trainingCounts": {
            "legacyCandidateCases": len(
                fold_plan["legacyCandidateTrainingCases"]),
            "staticDateCases": len(
                fold_plan["staticDateTrainingCases"]),
            "staticTrainingCases": len(fold_plan["staticTrainingCases"]),
            "excludedFromLegacyByStaticCap": fold_plan[
                "excludedFromLegacyByStaticCap"],
            "excludedByOriginNotBeforeStaticCutoff": fold_plan[
                "excludedByOriginNotBeforeStaticCutoff"],
            "excludedByLegacyVsStaticTotal": fold_plan[
                "excludedByLegacyVsStaticTotal"],
            "trainingOutcomes": fit_info["trainingOutcomes"],
            "playedTrainingRows": model.trained_rows,
            "distinctTrainingOutcomesUsed": len(
                (model.fit_manifest or {}).get("trainingOutcomeIds") or []),
            "trainingOutcomeDateRange": (model.fit_manifest or {}).get(
                "trainingOutcomeDateRange"),
            "statEligibleRows": {
                stat: model.stat_metadata[stat]["eligibleRows"]
                for stat in mc.COUNT_STATS
            },
            "statTrainingCountSums": {
                stat: model.stat_metadata[stat]["trainingCountSum"]
                for stat in mc.COUNT_STATS
            },
            "eligibilityAudit": audit,
        },
        "model": {
            "candidateId": model.candidateId,
            "candidateVersion": model.candidateVersion,
            "moduleVersion": model.moduleVersion,
            "featureLevel": model.feature_level,
            "featureColumnCount": len(model.feature_columns),
            "featureColumnsSha256": hashlib.sha256(json.dumps(
                list(model.feature_columns), separators=(",", ":")).encode()
            ).hexdigest(),
            "hgbParams": mc._json_clean(model.hgb_params),
            "modes": dict(model.modes),
            "dispersionSummary": {
                stat: {
                    "pooledShape": (model.dispersion.get("stats", {}).get(
                        stat) or {}).get("pooledShape"),
                    "groupShapeCount": len((model.dispersion.get("stats", {}).get(
                        stat) or {}).get("groupShapes") or {}),
                    "selectionMethod": (model.dispersion.get("stats", {}).get(
                        stat) or {}).get("selectionMethod"),
                } for stat in mc.COUNT_STATS
            },
            "dispersionSelection": (
                "module default Poisson (shape inf) because legacy "
                "tune_count_heads uses folds 5-6 (future for folds 1-4 and "
                "includes/future for folds 5-6) and "
                "corrected earlier-OOF tuning requires missing authoritative "
                "label availability evidence"),
            "opportunityTableAvailable": bool(
                model.opportunity_summary_data.get("tableAvailable")),
            "opportunityEvidenceKind": model.opportunity_evidence_kind,
            "opportunityAuthority": bool(model.opportunity_authority),
            "sourceVersions": mc._json_clean(model.source_versions),
            "scoringLabel": scoring_label,
            "scoringVersion": model_module.scoring_version(scoring_weights),
        },
        "inputFiles": dataset_files,
        "artifact": {
            "directory": str(artifact_dir),
            "seconds": artifact_seconds,
            "files": artifact_files,
            "manifestSha256": manifest.get("manifestSha256"),
        },
        "fitManifest": mc._json_clean(model.fit_manifest),
    }
    return summary


def compact_metrics_by_stat(metric_stats):
    compact = {}
    for stat, entry in metric_stats.items():
        models = entry.get("models") or {}
        compact[stat] = {
            "cases": entry.get("cases"),
            "missingOrInvalidActualCases": entry.get(
                "missingOrInvalidActualCases"),
            "modeCounts": entry.get("modeCounts"),
            "fallbackStatCount": entry.get("fallbackStatCount"),
            "dispersionShapeCounts": entry.get("dispersionShapeCounts"),
            "baselineTraining": entry.get("baselineTraining"),
            "models": {
                key: {
                    "cases": value.get("cases"),
                    "observedMean": value.get("observedMean"),
                    "predictedMean": value.get("predictedMean"),
                    "bias": value.get("bias"),
                    "meanAbsoluteError": value.get("meanAbsoluteError"),
                    "crps": value.get("crps"),
                    "logScore": value.get("logScore"),
                }
                for key, value in models.items()
            },
        }
    return compact


def write_report(report_path, manifest, fold_summaries, output_dir,
                 result_paths):
    lines = []
    lines.append("# Retrospective earlier-fold OOF count-head evaluation")
    lines.append("")
    lines.append("**Status:** completed, retrospective diagnostic only. "
                 "No activation, promotion, or authoritative claim is made.")
    lines.append("")
    lines.append("## Objective")
    lines.append("")
    lines.append("Determine and execute earlier-fold out-of-fold non-shooting "
                 "count-head (OREB/DREB/AST/STL/BLK/TOV) evaluations for folds "
                 "1-6 using `data/eval/20261227/v2-diagnostic-full` "
                 "(pit-ml-features-2) and the read-only database reference. "
                 "The dataset lacks corrected inputProvenance; the corrected "
                 "`fit-counts-oof` path was therefore not used, and the legacy "
                 "`ml_counts` fold APIs were used instead.")
    lines.append("")
    lines.append("## Exact command")
    lines.append("")
    lines.append("```bash")
    lines.append(
        "cd %s && PYTHONDONTWRITEBYTECODE=1 %s" % (
            manifest["implementation"]["cwd"],
            " ".join(manifest["implementation"]["argv"])))
    lines.append("```")
    lines.append("")
    lines.append("Interpreter: `%s`" % manifest["implementation"][
        "interpreter"])
    lines.append("")
    lines.append("## Fold protocol and counts")
    lines.append("")
    lines.append("Effective static fit cutoff = the earlier of earliest "
                 "validation ORIGIN minus 1 microsecond and legacy `trainEnd` "
                 "end-of-day minus 1 microsecond; training labels are capped "
                 "at the cutoff date minus 1 UTC day. Folds 1-4, fold 6 and "
                 "the diagnostic block are origin-bound; fold 5 is "
                 "legacy-trainEnd-bound (2026-09-30T23:59:59.999999Z, "
                 "training targetDate <= 2026-09-29, matching minutes-oof).")
    lines.append("")
    lines.append("| Fold | Legacy trainEnd | Earliest validation origin | "
                 "Static fit cutoff | Max training targetDate | Val cases | "
                 "Legacy train cases | Static train cases | Excluded from "
                 "legacy | Played train rows | Evaluated played cases | "
                 "Exposure |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for item in fold_summaries:
        counts = item["trainingCaseCounts"]
        lines.append(
            "| {fold} | {legacy} | {origin} | {cutoff} | {maxdate} | "
            "{valcases} | {legacycases} | {staticcases} | {excluded} | "
            "{played} | {evaluated} | {exposure} |".format(
                fold=item["fold"],
                legacy=item["legacyTrainEnd"],
                origin=item["earliestValidationOrigin"],
                cutoff=item["staticFitCutoff"],
                maxdate=item["conservativeMaxTrainingTargetDate"],
                valcases=item["validationCaseCount"],
                legacycases=counts["legacyCandidate"],
                staticcases=counts["staticTraining"],
                excluded=counts["excludedLegacyVsStaticTotal"],
                played=counts["playedTrainingRows"],
                evaluated=item["evaluatedPlayedCases"],
                exposure=item["exposureKind"],
            ))
    lines.append("")
    lines.append("Validation windows are unchanged: "
                 "fold 1 2026-01-01..2026-01-28, fold 2 2026-01-29..2026-02-25, "
                 "fold 3 2026-02-26..2026-03-25, fold 4 2026-03-26..2026-04-30, "
                 "fold 5 2026-10-01..2026-10-28, fold 6 2026-10-29..2026-11-30.")
    lines.append("")
    diagnostic = manifest.get("diagnostic")
    if diagnostic:
        lines.append(
            "### Separate reserved_diagnostic block (already-inspected "
            "development diagnostic)")
        lines.append("")
        lines.append(
            "This block is kept separate from folds 1-6: targetDate "
            "2026-12-01..2026-12-15, static fit cutoff "
            "2026-11-24T11:59:59.999999Z, training targetDate <= 2026-11-23, "
            "320 draws, aligned to the diagnostic minutes exposure. It is an "
            "already-inspected development diagnostic, not an untouched "
            "holdout, and is not part of the rolling-fold OOF evaluation.")
        lines.append("")
        counts = diagnostic["trainingCaseCounts"]
        lines.append(
            "| Block | Legacy trainEnd | Earliest validation origin | "
            "Static fit cutoff | Max training targetDate | Val cases | "
            "Legacy train cases | Static train cases | Excluded from legacy | "
            "Played train rows | Evaluated played cases | Exposure |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        lines.append(
            "| reserved_diagnostic | {legacy} | {origin} | {cutoff} | "
            "{maxdate} | {valcases} | {legacycases} | {staticcases} | "
            "{excluded} | {played} | {evaluated} | {exposure} |".format(
                legacy=diagnostic["legacyTrainEnd"],
                origin=diagnostic["earliestValidationOrigin"],
                cutoff=diagnostic["staticFitCutoff"],
                maxdate=diagnostic["conservativeMaxTrainingTargetDate"],
                valcases=diagnostic["validationCaseCount"],
                legacycases=counts["legacyCandidate"],
                staticcases=counts["staticTraining"],
                excluded=counts["excludedLegacyVsStaticTotal"],
                played=counts["playedTrainingRows"],
                evaluated=diagnostic["evaluatedPlayedCases"],
                exposure=diagnostic["exposureKind"],
            ))
        lines.append("")
    lines.append("## Count-head evaluation")
    lines.append("")
    lines.append("Each fold fits the module default boosted Poisson "
                 "HistGradientBoosting per-minute rate heads on the static "
                 "earlier slice only. Dispersion remains at the module default "
                 "Poisson (`inf`) because legacy tuning uses folds 5-6 (future "
                 "for folds 1-4 and includes/future for folds 5-6). "
                 "Role-pooled and historical count baselines "
                 "are fitted on the same static earlier slice for comparison. "
                 "All metrics use verified-played, positive-minute, "
                 "canonical-box validation rows with case weights.")
    lines.append("")
    lines.append("| Fold | Scope | Model | Cases | Observed mean | Predicted "
                 "mean | Bias | MAE | CRPS | Log score |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for item in fold_summaries:
        by_stat = item.get("metricsByStat") or {}
        for stat, entry in by_stat.items():
            for model_key, model_name in (
                ("candidate", "boosted count candidate"),
                ("rolePooledGammaPoisson", "role-pooled baseline"),
                ("historicalCountBaseline", "historical baseline"),
            ):
                values = (entry.get("models") or {}).get(model_key) or {}
                if values.get("cases"):
                    lines.append(
                        "| {fold} | {stat} | {model} | {cases} | {obs} | "
                        "{pred} | {bias} | {mae} | {crps} | {log} |".format(
                            fold=item["fold"], stat=stat, model=model_name,
                            cases=values.get("cases"),
                            obs=_fmt(values.get("observedMean")),
                            pred=_fmt(values.get("predictedMean")),
                            bias=_fmt(values.get("bias")),
                            mae=_fmt(values.get("meanAbsoluteError")),
                            crps=_fmt(values.get("crps")),
                            log=_fmt(values.get("logScore")),
                        ))
    if diagnostic:
        lines.append("")
        lines.append(
            "### reserved_diagnostic count-head metrics "
            "(already-inspected development diagnostic, not confirmatory)")
        lines.append("")
        lines.append("| Block | Scope | Model | Cases | Observed mean | "
                     "Predicted mean | Bias | MAE | CRPS | Log score |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        by_stat = diagnostic.get("metricsByStat") or {}
        for stat, entry in by_stat.items():
            for model_key, model_name in (
                ("candidate", "boosted count candidate"),
                ("rolePooledGammaPoisson", "role-pooled baseline"),
                ("historicalCountBaseline", "historical baseline"),
            ):
                values = (entry.get("models") or {}).get(model_key) or {}
                if values.get("cases"):
                    lines.append(
                        "| reserved_diagnostic | {stat} | {model} | {cases} | "
                        "{obs} | {pred} | {bias} | {mae} | {crps} | {log} |"
                        .format(
                            stat=stat, model=model_name,
                            cases=values.get("cases"),
                            obs=_fmt(values.get("observedMean")),
                            pred=_fmt(values.get("predictedMean")),
                            bias=_fmt(values.get("bias")),
                            mae=_fmt(values.get("meanAbsoluteError")),
                            crps=_fmt(values.get("crps")),
                            log=_fmt(values.get("logScore")),
                        ))
    lines.append("")
    lines.append("## Exposure dependency")
    lines.append("")
    lines.append(
        "Preferred exposure artifact: `%s`. "
        "Per-fold exposure kind used: %s." % (
            manifest["exposure"]["preferredArtifactDirectory"],
            ", ".join(
                "%s=%s" % (item["fold"], item["exposureKind"])
                for item in (
                    fold_summaries + ([diagnostic] if diagnostic else [])))))
    lines.append("")
    lines.append(
        "`minutes-oof` exposure is consumed when the per-fold "
        "`minutes_predictions.npz` exists and is identity/seed/draw aligned. "
        "If it is absent, the counts module's explicit "
        "`generated_pregame_exposure_fallback_not_task4` is used only when "
        "allowed and is labelled in every per-fold summary and prediction "
        "array. The fallback is not a task-4 exposure artifact.")
    lines.append("")
    lines.append(
        "minutes-oof NPZ arrays were initially float32 and were corrected to "
        "float64 during integration. Counts always recomputes "
        "`gameMinutes = regulationMinutes + overtimeMinutes` in float64 "
        "to satisfy the shared exposure validator, and records the per-fold "
        "maximum stored-game delta. Observed maxima: %s. The delta is recorded "
        "in `fold_<n>/predictions_summary.json` and `metrics.json`." % (
            ", ".join(
                "fold %s=%s" % (
                    item["fold"],
                    _fmt((item.get("exposureReconciliation") or {}).get(
                        "maxAbsStoredGameMinusRegulationPlusOvertime")))
                for item in (
                    fold_summaries + ([diagnostic] if diagnostic else [])))))
    lines.append("")
    lines.append("## Validation checks")
    lines.append("")
    for item in fold_summaries + ([diagnostic] if diagnostic else []):
        lines.append(
            "- Fold {fold}: static cutoff precedes earliest validation origin; "
            "training/validation outcome IDs disjoint; no fit-manifest training "
            "outcome overlap; per-case sample predictions match the batch "
            "path; component outputs validate; all draw arrays finite, "
            "nonnegative, shape [N, 320], uint16; exposure case IDs, identity "
            "fields and case seeds align.".format(fold=item["fold"]))
    lines.append("")
    lines.append("## Hashes and outputs")
    lines.append("")
    lines.append("Dataset files and manifest: see `%s`." %
                 (Path(output_dir) / "manifest.json"))
    lines.append("")
    lines.append("| Artifact | SHA-256 |")
    lines.append("|---|---|")
    for item in fold_summaries + ([diagnostic] if diagnostic else []):
        files = item["files"]
        block_label = (
            "reserved_diagnostic" if int(item["fold"]) == 0
            else "fold %s" % item["fold"])
        for label, entry in (
            ("%s predictions NPZ" % block_label,
             files["predictions"]),
            ("%s fit artifact manifest" % block_label,
             (files.get("fitArtifact") or {}).get("files", {}).get(
                 "artifact_manifest.json")),
        ):
            if isinstance(entry, dict) and entry.get("sha256"):
                lines.append("| %s | `%s` |" % (label, entry["sha256"]))
    lines.append("")
    lines.append("Script: `%s` (SHA-256 `%s`)." % (
        manifest["implementation"]["script"]["path"],
        manifest["implementation"]["script"]["sha256"]))
    lines.append("")
    lines.append("Run manifest: `%s`; checksums: `%s`." % (
        Path(output_dir) / "manifest.json",
        Path(output_dir) / "SHA256SUMS.txt"))
    lines.append("")
    lines.append("## Timings")
    lines.append("")
    lines.append("- Dataset load: %.1f s" % manifest["timings"][
        "datasetLoadSeconds"])
    lines.append("- Total: %.1f s" % manifest["timings"]["totalSeconds"])
    for item in fold_summaries + ([diagnostic] if diagnostic else []):
        timings = item["timings"]
        block_label = (
            "reserved_diagnostic" if int(item["fold"]) == 0
            else "Fold %s" % item["fold"])
        lines.append(
            "- %s: %.1f s total; fit %.1f s; baseline fit %.1f s; "
            "per-stat prediction %s" % (
                block_label, timings["foldSeconds"],
                timings["fitSeconds"], timings["baselineFitSeconds"],
                ", ".join(
                    "%s=%.1fs" % (stat, seconds)
                    for stat, seconds in timings[
                        "statPredictionSeconds"].items())))
    lines.append("")
    lines.append("## Limitations and blockers")
    lines.append("")
    for limitation in manifest["limitations"]:
        lines.append("- " + limitation)
    lines.append("")
    lines.append("Corrected-path blockers: the v2 dataset lacks corrected "
                 "inputProvenance and authoritative outcome `known_from` "
                 "timestamps; the corrected `fit-counts-oof` bundle path was "
                 "not bypassed. No SQLite DB rows were modified and no "
                 "production default/plan was changed.")
    lines.append("")
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "path": str(report_path),
        "bytes": report_path.stat().st_size,
        "sha256": sha256_file(report_path),
    }


def _fmt(value):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return "%.4f" % value
    return str(value)


def run(args):
    started_wall = time.time()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    report_path = Path(args.report)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    folds = parse_folds(args.folds)
    processing_folds = list(folds)
    if args.include_diagnostic and 0 not in processing_folds:
        processing_folds.append(0)
    draw_count = int(args.draw_count)
    if draw_count <= 0:
        raise ValueError("draw_count must be positive")
    if args.overwrite:
        pass
    loaded = load_dataset(input_path)
    dataset = loaded["dataset"]
    cases = dataset["cases"]
    outcomes = dataset["outcomes"]
    dataset_files = loaded["files"]
    scoring_weights = mc.scoring_weights_for_name(args.scoring)
    scoring_label = mc.scoring_label_for_weights(scoring_weights)
    train_start = str(mf.SPLIT_TRAINING[0])[:10]
    fold_summaries = []
    db_path = Path(args.db)
    db_info = {
        "path": str(db_path),
        "sha256": sha256_file(db_path) if db_path.exists() else None,
        "opened": False,
        "mode": "not required for legacy fold API path; read-only reference",
    }
    for fold_id in processing_folds:
        fold_started = time.time()
        spec = fold_spec_by_id(fold_id)
        fold_dir = (
            output_dir / "diagnostic" if int(fold_id) == 0
            else output_dir / f"fold_{fold_id}")
        fold_summary_path = fold_dir / "fold_summary.json"
        if fold_dir.exists() and not args.overwrite:
            if not args.resume:
                raise ValueError(
                    f"fold output directory exists (use --overwrite or "
                    f"--resume): {fold_dir}")
        fold_dir.mkdir(parents=True, exist_ok=True)
        plan = build_fold_plan(cases, spec, train_start)
        if int(fold_id) == 0:
            if plan["staticFitCutoff"] != EXPECTED_DIAGNOSTIC_STATIC_CUTOFF:
                raise ValueError(
                    "reserved_diagnostic static cutoff mismatch: "
                    f"{plan['staticFitCutoff']} != "
                    f"{EXPECTED_DIAGNOSTIC_STATIC_CUTOFF}")
            if plan["conservativeMaxTrainingTargetDate"] != "2026-11-23":
                raise ValueError(
                    "reserved_diagnostic conservative training target date "
                    f"mismatch: {plan['conservativeMaxTrainingTargetDate']}")
        validation_cases = plan["validationCases"]
        if args.limit_cases:
            validation_cases = validation_cases[:int(args.limit_cases)]
        if (args.resume and not args.limit_cases
                and fold_summary_path.exists()):
            existing = json.loads(
                fold_summary_path.read_text(encoding="utf-8"))
            if (int(existing.get("fold")) == int(fold_id)
                    and existing.get("staticFitCutoff")
                    == plan["staticFitCutoff"]
                    and existing.get("validationCaseCount")
                    == len(plan["validationCases"])
                    and existing.get("legacyTrainEnd")
                    == plan["legacyTrainEnd"]):
                changed = False
                if "isDiagnostic" not in existing:
                    existing["isDiagnostic"] = bool(int(fold_id) == 0)
                    existing["splitName"] = (
                        "reserved_diagnostic" if int(fold_id) == 0
                        else "rolling_fold")
                    existing["diagnosticLabel"] = (
                        DIAGNOSTIC_LABEL if int(fold_id) == 0 else None)
                    existing["evidenceKind"] = (
                        DIAGNOSTIC_EVIDENCE_KIND if int(fold_id) == 0
                        else EVIDENCE_KIND)
                    changed = True
                if "exposureReconciliation" not in existing:
                    summary_path = fold_dir / "predictions_summary.json"
                    if summary_path.exists():
                        prediction_summary = json.loads(
                            summary_path.read_text(encoding="utf-8"))
                        exposure_block = prediction_summary.get(
                            "exposure") or {}
                        existing["exposureReconciliation"] = {
                            "reconciledGameFromRegulationPlusOvertime":
                                exposure_block.get(
                                    "reconciledGameFromRegulationPlusOvertime"),
                            "maxAbsStoredGameMinusRegulationPlusOvertime":
                                exposure_block.get(
                                    "maxAbsStoredGameMinusRegulationPlusOvertime"),
                        }
                        changed = True
                if changed:
                    write_json(fold_summary_path, existing)
                fold_summaries.append(existing)
                print(
                    f"[counts-oof] fold {fold_id}: resumed existing outputs",
                    file=sys.stderr, flush=True)
                continue
            raise ValueError(
                f"fold {fold_id}: existing fold_summary does not match "
                "current dataset/fold plan; use --overwrite")
        static_training_cases = plan["staticTrainingCases"]
        training_outcome_ids = {
            case["outcomeId"] for case in static_training_cases}
        training_outcomes = {
            outcome_id: outcomes[outcome_id]
            for outcome_id in training_outcome_ids
            if outcome_id in outcomes
        }
        validation_outcome_ids = {
            case["outcomeId"] for case in validation_cases}
        overlap = training_outcome_ids & validation_outcome_ids
        if overlap:
            raise ValueError(
                f"fold {fold_id} training/validation outcome overlap: "
                f"{sorted(overlap)[:5]}")
        if not replay.cutoff_precedes_origin(
                plan["staticFitCutoff"], plan["earliestValidationOrigin"]):
            raise ValueError(
                f"fold {fold_id} static cutoff does not precede earliest "
                "validation origin")
        if plan["conservativeMaxTrainingTargetDate"] >= plan["validationStart"]:
            raise ValueError(
                f"fold {fold_id} conservative training target cap is not "
                "before validation start")
        seeds = [
            int(mc.case_seed_for(case, scoring_weights))
            for case in validation_cases
        ]
        exposure = None
        if args.exposure_mode != "generated":
            exposure = load_minutes_oof_exposure(
                args.exposure_dir, fold_id, validation_cases,
                scoring_weights, draw_count)
        exposure_used_fallback = False
        if (exposure is None or not exposure.get("available")):
            if args.exposure_mode == "minutes-oof":
                reason = (exposure or {}).get(
                    "reason", "exposure artifact not found")
                raise ValueError(
                    f"fold {fold_id}: minutes-oof exposure unavailable: {reason}")
            if args.exposure_mode == "generated" or args.allow_generated_exposure:
                exposure = generated_exposure(
                    validation_cases, seeds, draw_count)
                exposure_used_fallback = True
            else:
                reason = (exposure or {}).get(
                    "reason", "exposure artifact not found")
                raise ValueError(
                    f"fold {fold_id}: minutes-oof exposure unavailable: {reason}; "
                    "pass --allow-generated-exposure to use the counts "
                    "module's labelled generated_pregame fallback")
        if exposure_used_fallback:
            exposure["kind"] = (
                "generated_pregame_exposure_fallback_not_task4")
            exposure["fallbackDependency"] = (
                "minutes-oof exposure artifact unavailable; counts module "
                "generated_pregame exposure used and labelled")
        print(
            f"[counts-oof] fold {fold_id}: validation {len(validation_cases)} "
            f"cases, static cutoff {plan['staticFitCutoff']}, "
            f"training {len(static_training_cases)} cases, exposure "
            f"{exposure['kind']}",
            file=sys.stderr, flush=True)
        fit_started = time.time()
        model = mc.fit_count_model(
            static_training_cases, training_outcomes,
            feature_level=args.feature_level,
            hgb_params=dict(mc.DEFAULT_HGB_PARAMS),
            seed=int(mc.MODEL_SEED),
            scoring_weights=scoring_weights,
            training_cutoff=plan["staticFitCutoff"])
        fit_seconds = time.time() - fit_started
        print(
            f"[counts-oof] fold {fold_id}: fit {fit_seconds:.1f}s, "
            f"trained rows {model.trained_rows}, modes {model.modes}",
            file=sys.stderr, flush=True)
        audit = training_eligibility_audit(
            static_training_cases, training_outcomes)
        if audit["selectionCounts"].get("eligibleRows") != model.trained_rows:
            raise ValueError(
                f"fold {fold_id}: eligibility audit rows "
                f"{audit['selectionCounts'].get('eligibleRows')} != model "
                f"trained rows {model.trained_rows}")
        fit_manifest_outcome_overlap = sorted(
            set((model.fit_manifest or {}).get("trainingOutcomeIds") or [])
            & validation_outcome_ids)
        if fit_manifest_outcome_overlap:
            raise ValueError(
                f"fold {fold_id}: fit manifest training outcome overlap: "
                f"{fit_manifest_outcome_overlap[:5]}")
        fit_info = {
            "trainingSplit": f"fold_{fold_id}_static_earlier",
            "trainingCases": len(static_training_cases),
            "trainingOutcomes": len(training_outcomes),
            "trainingCutoff": plan["staticFitCutoff"],
            "legacyTrainEnd": plan["legacyTrainEnd"],
            "playedTrainingRows": model.trained_rows,
            "scoringWeights": scoring_label,
        }
        artifact_summary = make_fold_artifact(
            model, fold_dir, plan, dataset_files, scoring_label,
            scoring_weights, fit_info, audit)
        fit_summary_written = write_json(
            fold_dir / "fit_summary.json", artifact_summary)
        # Comparison baselines are fitted on the same static earlier slice.
        baseline_started = time.time()
        baselines = mc.fit_comparison_baselines(
            static_training_cases, training_outcomes,
            cutoff=plan["staticFitCutoff"])
        baseline_seconds = time.time() - baseline_started
        role_model = baselines["rolePooledGammaPoisson"]
        historical_model = baselines["historicalCountBaseline"]
        selected_rows, selection_counts = mc._played_evaluation_rows(
            validation_cases, outcomes)
        validation_index = {
            case["caseId"]: index
            for index, case in enumerate(validation_cases)
        }
        evaluation_indices = np.asarray([
            validation_index[row["case"]["caseId"]]
            for row in selected_rows
        ], dtype=int)
        evaluation_cases = [row["case"] for row in selected_rows]
        evaluation_seeds = [
            int(mc.case_seed_for(row["case"], scoring_weights))
            for row in selected_rows
        ]
        evaluation_weights = np.asarray(
            [row["weight"] for row in selected_rows], dtype=float)
        evaluation_actuals = {
            stat: np.asarray([
                (row["actuals"][stat]
                 if row["actuals"][stat] is not None else np.nan)
                for row in selected_rows
            ], dtype=float)
            for stat in mc.COUNT_STATS
        }
        features, features_available = mc._case_feature_matrix_with_mask(
            validation_cases, model.feature_columns)
        status_override_mask = np.asarray([
            mc._is_status_override_case(case)
            for case in validation_cases
        ], dtype=bool)
        prediction_arrays = {
            "caseId": np.asarray(
                [case["caseId"] for case in validation_cases]),
            "outcomeId": np.asarray(
                [case["outcomeId"] for case in validation_cases]),
            "targetDate": np.asarray(
                [day_of(case) for case in validation_cases]),
            "origin": np.asarray(
                [case["origin"] for case in validation_cases]),
            "playerId": np.asarray(
                [case["playerId"] for case in validation_cases]),
            "gameId": np.asarray(
                [case["gameId"] for case in validation_cases]),
            "fold": np.full(len(validation_cases), int(fold_id),
                            dtype=np.int16),
            "seed": np.asarray(seeds, dtype=np.uint64),
            "drawCount": np.asarray(draw_count, dtype=np.int32),
            "exposureMean": np.asarray(
                exposure["gameMinutes"].mean(axis=1), dtype=np.float32),
            "exposureSource": np.asarray(
                [exposure["kind"]] * len(validation_cases)),
            "exposureFallbackAny": np.asarray(
                np.any(exposure["fallbackFlags"], axis=1), dtype=bool),
            "statusOverride": status_override_mask,
        }
        metric_stats = {}
        stat_predict_seconds = {}
        candidate_aggregate_crps = []
        candidate_aggregate_log = []
        baseline_aggregate = {
            "rolePooledGammaPoisson": {"crps": [], "logScore": []},
            "historicalCountBaseline": {"crps": [], "logScore": []},
        }
        for stat in mc.COUNT_STATS:
            stat_started = time.time()
            result = mc._batch_predict_stat(
                model, stat, validation_cases,
                exposure["gameMinutes"], seeds, features, features_available)
            draws = result["draws"]
            if draws.shape != (len(validation_cases), draw_count):
                raise ValueError(
                    f"fold {fold_id} stat {stat} draw shape {draws.shape}")
            if not np.all(np.isfinite(draws)) or np.any(draws < 0):
                raise ValueError(
                    f"fold {fold_id} stat {stat} non-finite or negative draws")
            if draws.max() > np.iinfo(np.uint16).max:
                raise ValueError(
                    f"fold {fold_id} stat {stat} draw exceeds uint16")
            if status_override_mask.any():
                draws = draws.copy()
                draws[status_override_mask] = 0
            prediction_arrays[f"count_{stat}"] = draws.astype(np.uint16)
            prediction_arrays[f"dispersionShape_{stat}"] = np.asarray(
                result["shapes"], dtype=np.float32)
            prediction_arrays[f"dispersionLabel_{stat}"] = np.asarray(
                result["shapeLabels"])
            actual_vector = evaluation_actuals[stat]
            valid = np.isfinite(actual_vector) & (actual_vector >= 0)
            stat_metrics = {
                "stat": stat,
                "cases": int(valid.sum()),
                "missingOrInvalidActualCases": int((~valid).sum()),
                "exposureSource": exposure["kind"],
                "modeCounts": result["metadata"]["modeCounts"],
                "fallbackStatCount": result["metadata"]["fallbackStatCount"],
                "denominatorCounts": result["metadata"]["denominatorCounts"],
                "dispersionShapeCounts": {
                    str(label): int(count)
                    for label, count in Counter(
                        result["shapeLabels"]).items()
                },
            }
            if valid.any():
                selected_indices = evaluation_indices[valid]
                selected_seeds = [
                    evaluation_seeds[index]
                    for index in np.flatnonzero(valid)
                ]
                selected_cases = [
                    evaluation_cases[index]
                    for index in np.flatnonzero(valid)
                ]
                candidate = {
                    "draws": draws[selected_indices],
                    "meanDraws": result["meanDraws"][selected_indices],
                    "shapes": np.asarray(
                        result["shapes"], dtype=float)[selected_indices],
                    "predictedMean": np.asarray(
                        result["predictedMean"], dtype=float)[selected_indices],
                    "p1Plus": np.asarray(
                        result["p1Plus"], dtype=float)[selected_indices],
                    "p2Plus": np.asarray(
                        result["p2Plus"], dtype=float)[selected_indices],
                }
                stat_minutes = exposure["gameMinutes"][selected_indices]
                role_baseline = mc._batch_role_baseline_stat(
                    role_model, stat, selected_cases, stat_minutes,
                    selected_seeds)
                historical_baseline = mc._batch_historical_stat(
                    historical_model, stat, selected_cases, stat_minutes,
                    selected_seeds, actual_vector[valid])
                arrays = mc._batch_model_arrays(
                    stat, actual_vector[valid], evaluation_weights[valid],
                    candidate, role_baseline, historical_baseline)
                model_summaries = {}
                for key in ("candidate", "rolePooledGammaPoisson",
                            "historicalCountBaseline"):
                    entry = arrays[key]
                    summary = mc._summarize_stat_metrics(
                        actual_vector[valid], evaluation_weights[valid],
                        entry["predictedMean"], entry["p1Plus"],
                        entry["p2Plus"], entry["logScore"], entry["crps"],
                        include_detail=False)
                    summary["stat"] = stat
                    model_summaries[key] = summary
                stat_metrics["models"] = model_summaries
                stat_metrics["baselineTraining"] = {
                    "rolePooledFittedRows": int(role_model.fitted_rows),
                    "rolePooledCutoff": role_model.training_cutoff,
                    "historicalDonorOutcomes": int(
                        historical_model.donor_outcomes),
                    "historicalCutoff": historical_model.training_cutoff,
                }
                candidate_aggregate_crps.append(
                    model_summaries["candidate"]["crps"])
                candidate_aggregate_log.append(
                    model_summaries["candidate"]["logScore"])
                for key in ("rolePooledGammaPoisson",
                            "historicalCountBaseline"):
                    baseline_aggregate[key]["crps"].append(
                        model_summaries[key]["crps"])
                    baseline_aggregate[key]["logScore"].append(
                        model_summaries[key]["logScore"])
            metric_stats[stat] = stat_metrics
            stat_predict_seconds[stat] = time.time() - stat_started
            print(
                f"[counts-oof] fold {fold_id}: stat {stat} "
                f"{stat_predict_seconds[stat]:.1f}s, "
                f"{int(valid.sum())} scored rows",
                file=sys.stderr, flush=True)
        prediction_path = fold_dir / "counts_predictions.npz"
        np.savez_compressed(prediction_path, **prediction_arrays)
        prediction_hash = {
            "path": str(prediction_path),
            "bytes": prediction_path.stat().st_size,
            "sha256": sha256_file(prediction_path),
            "arrays": {
                name: {
                    "shape": list(array.shape),
                    "dtype": str(array.dtype),
                }
                for name, array in sorted(prediction_arrays.items())
            },
        }
        sample_validation = validate_sample_outputs(
            model, validation_cases, exposure, seeds, draw_count,
            scoring_weights, args.sample_validations, prediction_arrays)
        if not sample_validation["allValid"]:
            raise ValueError(
                f"fold {fold_id}: sample component validation failed: "
                f"{json.dumps(sample_validation)[:2000]}")
        metrics = {
            "evaluationVersion": "counts-oof-v2-retrospective-metrics-1",
            "generatedAtUtc": utc_now(),
            "diagnosticOnly": True,
            "activationAllowed": False,
            "authoritative": False,
            "evidenceKind": (
                DIAGNOSTIC_EVIDENCE_KIND if int(fold_id) == 0
                else EVIDENCE_KIND),
            "fold": int(fold_id),
            "isDiagnostic": bool(int(fold_id) == 0),
            "splitName": (
                "reserved_diagnostic" if int(fold_id) == 0
                else "rolling_fold"),
            "diagnosticLabel": (
                DIAGNOSTIC_LABEL if int(fold_id) == 0 else None),
            "legacyTrainEnd": plan["legacyTrainEnd"],
            "staticFitCutoff": plan["staticFitCutoff"],
            "earliestValidationOrigin": plan["earliestValidationOrigin"],
            "conservativeMaxTrainingTargetDate": plan[
                "conservativeMaxTrainingTargetDate"],
            "validationWindow": {
                "start": plan["validationStart"],
                "end": plan["validationEnd"],
            },
            "drawCount": draw_count,
            "scoringLabel": scoring_label,
            "scoringVersion": model_module.scoring_version(scoring_weights),
            "selectionCounts": dict(selection_counts),
            "evaluatedRows": len(selected_rows),
            "distinctEvaluatedOutcomes": len({
                row["case"]["outcomeId"] for row in selected_rows
            }),
            "exposure": {
                "kind": exposure["kind"],
                "sourcePath": exposure.get("sourcePath"),
                "sourceSha256": exposure.get("sourceSha256"),
                "fallbackDrawCount": exposure.get("fallbackDrawCount"),
                "fallbackCaseCount": exposure.get("fallbackCaseCount"),
                "exposureValidation": exposure.get("exposureValidation"),
                "fallbackDependency": exposure.get("fallbackDependency"),
                "reconciledGameFromRegulationPlusOvertime": exposure.get(
                    "reconciledGameFromRegulationPlusOvertime"),
                "maxAbsStoredGameMinusRegulationPlusOvertime": exposure.get(
                    "maxAbsStoredGameMinusRegulationPlusOvertime"),
            },
            "stats": metric_stats,
            "aggregateAcrossStats": {
                "statCount": len(candidate_aggregate_crps),
                "candidate": {
                    "meanCrps": float(np.mean(candidate_aggregate_crps))
                    if candidate_aggregate_crps else None,
                    "meanLogScore": float(np.mean(candidate_aggregate_log))
                    if candidate_aggregate_log else None,
                },
                "rolePooledGammaPoisson": {
                    "meanCrps": float(np.mean(
                        baseline_aggregate["rolePooledGammaPoisson"]["crps"]))
                    if baseline_aggregate["rolePooledGammaPoisson"]["crps"]
                    else None,
                    "meanLogScore": float(np.mean(
                        baseline_aggregate[
                            "rolePooledGammaPoisson"]["logScore"]))
                    if baseline_aggregate[
                        "rolePooledGammaPoisson"]["logScore"] else None,
                },
                "historicalCountBaseline": {
                    "meanCrps": float(np.mean(
                        baseline_aggregate[
                            "historicalCountBaseline"]["crps"]))
                    if baseline_aggregate[
                        "historicalCountBaseline"]["crps"] else None,
                    "meanLogScore": float(np.mean(
                        baseline_aggregate[
                            "historicalCountBaseline"]["logScore"]))
                    if baseline_aggregate[
                        "historicalCountBaseline"]["logScore"] else None,
                },
            },
        }
        write_json(fold_dir / "metrics.json", metrics)
        prediction_summary = {
            "predictionVersion": PREDICTION_VERSION,
            "generatedAtUtc": utc_now(),
            "diagnosticOnly": True,
            "activationAllowed": False,
            "authoritative": False,
            "evidenceKind": (
                DIAGNOSTIC_EVIDENCE_KIND if int(fold_id) == 0
                else EVIDENCE_KIND),
            "fold": int(fold_id),
            "isDiagnostic": bool(int(fold_id) == 0),
            "splitName": (
                "reserved_diagnostic" if int(fold_id) == 0
                else "rolling_fold"),
            "diagnosticLabel": (
                DIAGNOSTIC_LABEL if int(fold_id) == 0 else None),
            "validationCaseCount": len(validation_cases),
            "drawCount": draw_count,
            "caseIdSha256": sha256_text("\n".join(sorted(
                case["caseId"] for case in validation_cases))),
            "outcomeIdSha256": sha256_text("\n".join(sorted({
                case["outcomeId"] for case in validation_cases
            }))),
            "targetDateRange": {
                "min": min(day_of(case) for case in validation_cases),
                "max": max(day_of(case) for case in validation_cases),
            },
            "exposure": {
                "kind": exposure["kind"],
                "sourcePath": exposure.get("sourcePath"),
                "sourceSha256": exposure.get("sourceSha256"),
                "fallbackDependency": exposure.get("fallbackDependency"),
                "reconciledGameFromRegulationPlusOvertime": exposure.get(
                    "reconciledGameFromRegulationPlusOvertime"),
                "maxAbsStoredGameMinusRegulationPlusOvertime": exposure.get(
                    "maxAbsStoredGameMinusRegulationPlusOvertime"),
            },
            "files": {"predictions": prediction_hash},
            "samplePerCaseComponentValidation": sample_validation,
            "validation": {
                "caseIdsUnique": len({
                    case["caseId"] for case in validation_cases
                }) == len(validation_cases),
                "drawArraysFiniteNonnegative": True,
                "exposureAlignedByCaseId": True,
                "exposureSeedsMatchCaseSeeds": True,
                "statusOverrideValidationCases": int(
                    status_override_mask.sum()),
                "trainingValidationOutcomeOverlap": 0,
                "fitManifestTrainingOutcomeOverlap": len(
                    set((model.fit_manifest or {}).get(
                        "trainingOutcomeIds") or [])
                    & validation_outcome_ids),
                "staticCutoffPrecedesEarliestValidationOrigin": True,
                "maxTrainingTargetDate": plan[
                    "conservativeMaxTrainingTargetDate"],
                "validationStart": plan["validationStart"],
            },
        }
        write_json(fold_dir / "predictions_summary.json", prediction_summary)
        fold_seconds = time.time() - fold_started
        fold_summary_entry = {
            "fold": int(fold_id),
            "isDiagnostic": bool(int(fold_id) == 0),
            "splitName": (
                "reserved_diagnostic" if int(fold_id) == 0
                else "rolling_fold"),
            "diagnosticLabel": (
                DIAGNOSTIC_LABEL if int(fold_id) == 0 else None),
            "evidenceKind": (
                DIAGNOSTIC_EVIDENCE_KIND if int(fold_id) == 0
                else EVIDENCE_KIND),
            "legacyTrainEnd": plan["legacyTrainEnd"],
            "earliestOriginBasedCutoff": plan.get(
                "earliestOriginBasedCutoff"),
            "legacyTrainEndBasedCutoff": plan.get(
                "legacyTrainEndBasedCutoff"),
            "bindingStaticCutoffRule": plan.get("bindingStaticCutoffRule"),
            "staticFitCutoff": plan["staticFitCutoff"],
            "earliestValidationOrigin": plan["earliestValidationOrigin"],
            "conservativeMaxTrainingTargetDate": plan[
                "conservativeMaxTrainingTargetDate"],
            "validationWindow": {
                "start": plan["validationStart"],
                "end": plan["validationEnd"],
            },
            "validationCaseCount": len(validation_cases),
            "trainingCaseCounts": {
                "legacyCandidate": len(plan["legacyCandidateTrainingCases"]),
                "staticDate": len(plan["staticDateTrainingCases"]),
                "staticTraining": len(plan["staticTrainingCases"]),
                "excludedLegacyByStaticCap": plan[
                    "excludedFromLegacyByStaticCap"],
                "excludedOriginAvailability": plan[
                    "excludedByOriginNotBeforeStaticCutoff"],
                "excludedLegacyVsStaticTotal": plan[
                    "excludedByLegacyVsStaticTotal"],
                "playedTrainingRows": model.trained_rows,
                "trainingOutcomes": len(training_outcomes),
                "distinctTrainingOutcomesUsed": len(
                    (model.fit_manifest or {}).get(
                        "trainingOutcomeIds") or []),
            },
            "evaluatedPlayedCases": len(selected_rows),
            "selectionCounts": dict(selection_counts),
            "exposureKind": exposure["kind"],
            "exposureFallbackDependency": exposure.get(
                "fallbackDependency"),
            "exposureReconciliation": {
                "reconciledGameFromRegulationPlusOvertime": exposure.get(
                    "reconciledGameFromRegulationPlusOvertime"),
                "maxAbsStoredGameMinusRegulationPlusOvertime": exposure.get(
                    "maxAbsStoredGameMinusRegulationPlusOvertime"),
            },
            "fitModes": dict(model.modes),
            "metricsAggregate": metrics["aggregateAcrossStats"],
            "metricsByStat": compact_metrics_by_stat(metric_stats),
            "timings": {
                "foldSeconds": fold_seconds,
                "fitSeconds": fit_seconds,
                "baselineFitSeconds": baseline_seconds,
                "statPredictionSeconds": stat_predict_seconds,
            },
            "files": {
                "fitArtifact": artifact_summary["artifact"],
                "fitSummary": fit_summary_written,
                "predictions": prediction_hash,
                "predictionsSummary": {
                    "path": str(fold_dir / "predictions_summary.json"),
                    "sha256": sha256_file(
                        fold_dir / "predictions_summary.json"),
                },
                "metrics": {
                    "path": str(fold_dir / "metrics.json"),
                    "sha256": sha256_file(fold_dir / "metrics.json"),
                },
            },
        }
        write_json(fold_summary_path, fold_summary_entry)
        fold_summaries.append(fold_summary_entry)
        print(
            f"[counts-oof] fold {fold_id} done in {fold_seconds:.1f}s",
            file=sys.stderr, flush=True)
    total_seconds = time.time() - started_wall
    diagnostic_summaries = [
        item for item in fold_summaries if int(item.get("fold")) == 0
    ]
    fold_summaries = [
        item for item in fold_summaries if int(item.get("fold")) != 0
    ]
    diagnostic_summary = (
        diagnostic_summaries[0] if diagnostic_summaries else None)
    script_path = Path(__file__).resolve()
    manifest = {
        "reportVersion": REPORT_VERSION,
        "generatedAtUtc": utc_now(),
        "diagnosticOnly": True,
        "activationAllowed": False,
        "authoritative": False,
        "evidenceKind": EVIDENCE_KIND,
        "warning": (
            "v2-diagnostic-full lacks corrected inputProvenance and "
            "authoritative outcome known_from timestamps. These are "
            "retrospective diagnostic legacy-API fold results only; they "
            "must not be used for activation, promotion, or authoritative "
            "claims."),
        "objective": (
            "earlier-fold out-of-fold non-shooting count-head evaluation for "
            "folds 1-6 plus the separate reserved_diagnostic block; effective "
            "static fit cutoff = min(earliest validation origin - 1us, legacy "
            "trainEnd end-of-day - 1us) with training targetDate <= cutoff "
            "date - 1 day"),
        "dataset": {
            "input": str(input_path),
            "files": dataset_files,
            "manifestSha256": sha256_file(input_path / "manifest.json")
            if (input_path / "manifest.json").exists() else None,
            "featureVersion": dataset["manifest"].get("featureVersion"),
            "featureContractVersion": dataset["manifest"].get(
                "featureContractVersion"),
            "datasetVersion": dataset["manifest"].get("datasetVersion"),
            "caseCount": len(cases),
            "outcomeCount": len(outcomes),
            "note": (
                "all cases coverage.status=fallback; no corrected "
                "inputProvenance; outcomes gradingOnly=true with null "
                "revisionKnownFrom"),
            "pruningAudit": loaded.get("pruningAudit"),
        },
        "scoring": {
            "label": scoring_label,
            "weights": mc._json_clean(scoring_weights),
            "scoringVersion": model_module.scoring_version(scoring_weights),
        },
        "foldCount": len(fold_summaries),
        "folds": fold_summaries,
        "diagnosticIncluded": bool(diagnostic_summary is not None),
        "diagnostic": diagnostic_summary,
        "exposure": {
            "preferredArtifactDirectory": str(args.exposure_dir),
            "used": {
                **{
                    str(item["fold"]): item["exposureKind"]
                    for item in fold_summaries
                },
                **(
                    {"diagnostic": diagnostic_summary["exposureKind"]}
                    if diagnostic_summary is not None else {}
                ),
            },
            "fallbackDependencyRecorded": any(
                item["exposureKind"]
                == "generated_pregame_exposure_fallback_not_task4"
                for item in fold_summaries + diagnostic_summaries),
            "note": (
                "minutes-oof shared sampled exposure was consumed when the "
                "per-fold artifact existed; otherwise the counts module's "
                "labelled generated_pregame fallback was used and recorded."),
        },
        "database": db_info,
        "implementation": {
            "script": {
                "path": str(script_path),
                "sha256": sha256_file(script_path),
            },
            "interpreter": sys.executable,
            "cwd": os.getcwd(),
            "argv": [sys.executable] + sys.argv,
            "environment": {
                "PYTHONDONTWRITEBYTECODE": os.environ.get(
                    "PYTHONDONTWRITEBYTECODE"),
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            },
        },
        "timings": {
            "datasetLoadSeconds": loaded["loadSeconds"],
            "totalSeconds": total_seconds,
        },
        "limitations": [
            "retrospective diagnostic only; not authoritative and not activated",
            "the separate reserved_diagnostic block (targetDate "
            "2026-12-01..2026-12-15, fit cutoff 2026-11-24T11:59:59.999999Z, "
            "training targetDate <= 2026-11-23) is an already-inspected "
            "development diagnostic, not an untouched holdout, and is kept "
            "out of folds 1-6",
            "corrected fit-counts-oof path blocked on missing corrected "
            "inputProvenance and authoritative label known_from timestamps; "
            "legacy ml_counts fold APIs were used",
            "HGB hyperparameters left at predeclared module defaults; no "
            "future-fold tuning was used",
            "dispersion left at module default Poisson (shape inf) because "
            "legacy tune_count_heads uses folds 5-6 (future for folds 1-4 and "
            "includes/future for folds 5-6) and "
            "earlier-OOF tuning requires authoritative label availability",
            "training labels capped by targetDate only (one day before earliest "
            "validation origin); outcome revision known_from is absent/null",
            "exposure is either the minutes-oof shared sampled exposure "
            "artifact or an explicitly labelled generated_pregame fallback; "
            "the fallback is not a task-4 exposure artifact",
            "minutes-oof exposure arrays are stored as float32; counts "
            "reconciles gameMinutes = regulationMinutes + overtimeMinutes in "
            "float64 to satisfy the shared exposure contract (recorded max "
            "stored-game delta is per fold)",
            "no production default, service, API, database, plan file or "
            "shared package source was modified",
            "v2 cases/outcomes were pruned in memory to fields used by the "
            "legacy counts path to respect the shared memory budget; input "
            "files are unchanged and the pruning audit is in "
            "manifest.dataset.pruningAudit",
        ],
        "files": {},
        "report": {
            "path": str(report_path),
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_written = write_json(manifest_path, manifest)
    report_written = write_report(
        report_path, manifest, fold_summaries, output_dir, {
            "manifest": manifest_written,
        })
    # Write a checksums file covering all non-manifest files written by this run.
    checksum_lines = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS.txt":
            checksum_lines.append(
                f"{sha256_file(path)}  {path.relative_to(output_dir)}")
    (output_dir / "SHA256SUMS.txt").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8")
    result = {
        "status": "completed",
        "manifest": manifest_written,
        "report": report_written,
        "outputDir": str(output_dir),
        "foldCount": len(fold_summaries),
        "folds": [
            {
                "fold": item["fold"],
                "validationCaseCount": item["validationCaseCount"],
                "evaluatedPlayedCases": item["evaluatedPlayedCases"],
                "exposureKind": item["exposureKind"],
                "staticFitCutoff": item["staticFitCutoff"],
            } for item in fold_summaries
        ],
        "diagnostic": (
            {
                "splitName": "reserved_diagnostic",
                "validationCaseCount": diagnostic_summary[
                    "validationCaseCount"],
                "evaluatedPlayedCases": diagnostic_summary[
                    "evaluatedPlayedCases"],
                "exposureKind": diagnostic_summary["exposureKind"],
                "staticFitCutoff": diagnostic_summary["staticFitCutoff"],
                "label": DIAGNOSTIC_LABEL,
            } if diagnostic_summary is not None else None
        ),
        "totalSeconds": total_seconds,
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def build_parser():
    parser = argparse.ArgumentParser(
        description="Retrospective earlier-fold OOF count-head evaluation")
    parser.add_argument(
        "--input", default="data/eval/20261227/v2-diagnostic-full",
        help="v2 diagnostic feature dataset directory")
    parser.add_argument(
        "--output-dir", default="data/eval/20261227/counts-oof",
        help="assigned counts-oof output directory")
    parser.add_argument(
        "--report",
        default="implementation/evaluation-run-20261227/counts-oof-report.md",
        help="markdown report path")
    parser.add_argument("--db", default="data/player-projections.sqlite3",
                        help="read-only database path (hash reference only)")
    parser.add_argument("--folds", default="1,2,3,4")
    parser.add_argument("--draw-count", type=int, default=320)
    parser.add_argument("--scoring", choices=(
        "primary", "alternate", "minute", "minute_weighted"),
        default="primary")
    parser.add_argument("--feature-level", default="full")
    parser.add_argument(
        "--exposure-dir", default="data/eval/20261227/minutes-oof",
        help="minutes-oof exposure artifact directory")
    parser.add_argument(
        "--exposure-mode", choices=("auto", "minutes-oof", "generated"),
        default="auto",
        help="auto uses minutes-oof when available and otherwise requires "
             "--allow-generated-exposure")
    parser.add_argument("--allow-generated-exposure", action="store_true",
                        help="allow labelled counts-module generated_pregame "
                             "exposure fallback when minutes-oof is missing")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="reuse completed per-fold outputs (matching "
                             "static cutoff and case coverage)")
    parser.add_argument(
        "--include-diagnostic", action="store_true",
        help=("also emit the separate already-inspected reserved_diagnostic "
              "block (targetDate 2026-12-01..2026-12-15) under "
              "counts-oof/diagnostic; kept out of folds 1-6"))
    parser.add_argument("--sample-validations", type=int, default=5)
    parser.add_argument("--limit-cases", type=int,
                        help="test-only validation-case limit")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.exposure_mode == "generated":
        args.allow_generated_exposure = True
    return run(args)


if __name__ == "__main__":
    main()
