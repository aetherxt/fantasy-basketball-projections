#!/usr/bin/env python3
"""Diagnostic earlier-fold OOF direct score-quantile predictions on v2 data.

This script is retrospective/diagnostic only.  It fits the predeclared
Part II task 2 direct HGB quantile configuration on the
``pit-ml-features-2`` diagnostic dataset and emits earlier-fold
out-of-fold (OOF) score draws for folds 1-6.

Critical point-in-time rule (lead correction, A01b/A07):
The fit cutoff for a fold is a static instant strictly before the earliest
validation-case ORIGIN in that fold, not the legacy date-only ``trainEnd``.
Labels/training cases are conservatively limited to targetDate <=
(fit-cutoff UTC date - 1 day), and the legacy fold ``trainEnd`` is never used
as the fit cutoff.  Validation target-date windows are left unchanged.

Nothing here is an issued historical forecast, activation evidence, or
release-gate evidence.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fantasy_projections import ml_direct as md
from fantasy_projections import ml_features as mf
from fantasy_projections import ml_replay as mr
from fantasy_projections import model as model_module
from fantasy_projections import replay_origin as replay

DATASET_DIR = PROJECT_ROOT / "data" / "eval" / "20261227" / "v2-diagnostic-full"
OUT_DIR = PROJECT_ROOT / "data" / "eval" / "20261227" / "direct-oof"
TUNING_PATH = (
    PROJECT_ROOT
    / "implementation"
    / "artifacts"
    / "part2"
    / "task2-direct"
    / "summaries"
    / "tuning.json"
)
REPORT_PATH = (
    PROJECT_ROOT / "implementation" / "evaluation-run-20261227" / "direct-oof-report.md"
)
FOLD_NUMBERS = (1, 2, 3, 4, 5, 6)
DRAW_COUNT = 320
DIAGNOSTIC_BLOCK_SPEC = {
    "fold": 7,
    "blockId": "diagnostic",
    "diagnosticBlock": True,
    "split": "reserved_diagnostic",
    "label": "already_inspected_development_diagnostic",
    "untouched": False,
    # Nominal date-only boundary = day before validation start.  The static
    # fit cutoff (earliest validation origin - 1 microsecond) governs the fit.
    "trainEnd": "2026-11-30",
    "validationStart": "2026-12-01",
    "validationEnd": "2026-12-15",
    "evaluationRole": (
        "additional_development_weeks_already_inspected_not_untouched"
    ),
    "protocolRole": "additional_development_weeks_at_least_8",
    "usedForFolds1to6WeightFitting": False,
    "usedInFolds1to6Oof": False,
}

CASE_KEEP_KEYS = (
    "caseId",
    "outcomeId",
    "targetDate",
    "league",
    "scoringVersion",
    "scoringWeights",
    "featureVersion",
    "featureColumnsSha256",
    "featureVectorLength",
    "coverage",
    "caseWeight",
    "origin",
    "playerId",
    "gameId",
    "seed",
    "statusOverride",
)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array, dtype=np.float32) -> str:
    values = np.ascontiguousarray(np.asarray(array, dtype=dtype))
    return hashlib.sha256(values.tobytes()).hexdigest()


def utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def compact_training_summary(summary):
    """Return a JSON-friendly summary without the full eligible outcome list."""
    if not isinstance(summary, dict):
        return summary
    compact = copy.deepcopy(summary)
    outcome_ids = compact.pop("eligibleOutcomeIds", None)
    if outcome_ids is not None:
        compact["eligibleOutcomeIdsInfo"] = {
            "count": len(outcome_ids),
            "sha256": mr.canonical_sha256(list(outcome_ids)),
        }
    return compact


def load_dataset(expected_scoring_version: str):
    manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
    arrays = np.load(DATASET_DIR / "features.npz", allow_pickle=False)
    features = arrays["features"]
    missingness = arrays["missingness"]
    feature_columns = [str(value) for value in arrays["featureColumns"]]
    if feature_columns != list(mf.FEATURE_COLUMNS):
        raise ValueError("dataset featureColumns do not match ml_features.FEATURE_COLUMNS")
    if features.shape[0] != missingness.shape[0]:
        raise ValueError("features/missingness row count mismatch")
    if features.shape[1] != len(mf.FEATURE_COLUMNS):
        raise ValueError("feature column count mismatch")
    expected_feature_sha = mr.canonical_sha256(list(mf.FEATURE_COLUMNS))
    if manifest.get("featureColumnsSha256") != expected_feature_sha:
        raise ValueError("dataset manifest featureColumnsSha256 mismatch")

    rows = int(features.shape[0])
    spot_indices = sorted(
        set([0, 1, rows // 4, rows // 2, (3 * rows) // 4, rows - 1]
            + [int(value) for value in np.linspace(0, rows - 1, 11, dtype=int)])
    )
    spot_set = set(spot_indices)
    spot_results = {}
    missing_count_mismatches = 0
    feature_schema_mismatches = 0
    feature_version_mismatches = 0
    scoring_version_mismatches = 0
    missing_origin_count = 0
    seed_missing_count = 0
    seed_min = None
    seed_max = None
    cases = []
    with gzip.open(DATASET_DIR / "cases.jsonl.gz", "rt", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            full = json.loads(line)
            if index >= rows:
                raise ValueError("cases.jsonl.gz has more rows than features.npz")
            if int(full.get("missingFeatureCount", -1)) != int(missingness[index].sum()):
                missing_count_mismatches += 1
            if index in spot_set:
                spot_results[index] = bool(
                    np.array_equal(
                        np.asarray(full.get("missingness", []), dtype=np.uint8),
                        missingness[index],
                    )
                )
            if full.get("featureColumnsSha256") != expected_feature_sha:
                feature_schema_mismatches += 1
            if full.get("featureVersion") != mf.FEATURE_VERSION:
                feature_version_mismatches += 1
            if str(full.get("scoringVersion")) != expected_scoring_version:
                scoring_version_mismatches += 1
            if full.get("origin") in (None, ""):
                missing_origin_count += 1
            seed = full.get("seed")
            if seed is None:
                seed_missing_count += 1
            else:
                seed_int = int(seed)
                seed_min = seed_int if seed_min is None else min(seed_min, seed_int)
                seed_max = seed_int if seed_max is None else max(seed_max, seed_int)
            cases.append({key: full[key] for key in CASE_KEEP_KEYS if key in full})
    if len(cases) != rows:
        raise ValueError(
            f"cases.jsonl.gz row count {len(cases)} does not match features {rows}"
        )

    outcomes = {}
    with gzip.open(DATASET_DIR / "outcomes.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            outcome = json.loads(line)
            outcomes[outcome["outcomeId"]] = outcome

    alignment = {
        "caseRecordCount": len(cases),
        "featureRowCount": int(features.shape[0]),
        "outcomeRecordCount": len(outcomes),
        "missingFeatureCountMismatches": int(missing_count_mismatches),
        "fullMissingnessSpotChecks": {
            "sampleCount": len(spot_results),
            "indices": spot_indices,
            "allEqual": bool(spot_results and all(spot_results.values())),
            "results": {str(key): value for key, value in spot_results.items()},
        },
        "featureColumnsMatchCurrentSchema": True,
        "featureColumnsSha256": expected_feature_sha,
        "featureSchemaMismatchCaseCount": int(feature_schema_mismatches),
        "featureVersionMismatchCaseCount": int(feature_version_mismatches),
        "scoringVersionMismatchCaseCount": int(scoring_version_mismatches),
        "missingOriginCaseCount": int(missing_origin_count),
        "seedMissingCount": int(seed_missing_count),
        "seedMin": seed_min,
        "seedMax": seed_max,
    }
    del missingness
    return cases, outcomes, features, manifest, alignment


def pinball_metrics(raw_quantiles, actual, weights, quantile_grid):
    raw = np.asarray(raw_quantiles, dtype=np.float64)
    target = np.asarray(actual, dtype=np.float64)
    case_weights = np.asarray(weights, dtype=np.float64)
    quantiles = np.asarray(quantile_grid, dtype=np.float64)
    difference = target[:, None] - raw
    loss = np.maximum(
        quantiles[None, :] * difference,
        (quantiles[None, :] - 1.0) * difference,
    )
    weighted = float(
        (loss * case_weights[:, None]).sum()
        / (float(case_weights.sum()) * len(quantiles))
    )
    unweighted = float(loss.mean())
    tuning_indices = []
    for value in md.TUNING_QUANTILES:
        index = int(np.argmin(np.abs(quantiles - float(value))))
        if abs(float(quantiles[index]) - float(value)) > 1e-12:
            raise ValueError(f"tuning quantile {value} not in quantile grid")
        tuning_indices.append(index)
    tuning_loss = loss[:, tuning_indices]
    weighted_tuning = float(
        (tuning_loss * case_weights[:, None]).sum()
        / (float(case_weights.sum()) * len(tuning_indices))
    )
    return {
        "weightedMeanPinball23": weighted,
        "unweightedMeanPinball23": unweighted,
        "weightedMeanPinballTuning5": weighted_tuning,
        "tuningQuantiles": [float(quantiles[index]) for index in tuning_indices],
    }


def crps_metrics(draws, actual, weights):
    draw_array = np.asarray(draws, dtype=np.float64)
    target = np.asarray(actual, dtype=np.float64)
    case_weights = np.asarray(weights, dtype=np.float64)
    draw_count = int(draw_array.shape[1])
    ordered = np.sort(draw_array, axis=1)
    first_term = np.mean(np.abs(ordered - target[:, None]), axis=1)
    coefficients = 2.0 * np.arange(draw_count, dtype=np.float64) - draw_count + 1.0
    second_term = (ordered * coefficients[None, :]).sum(axis=1) / float(draw_count**2)
    crps = first_term - second_term
    return {
        "weightedMean": float((crps * case_weights).sum() / float(case_weights.sum())),
        "unweightedMean": float(crps.mean()),
    }


def draw_pit_mean(draws, actual, weights):
    draw_array = np.asarray(draws, dtype=np.float64)
    target = np.asarray(actual, dtype=np.float64)
    case_weights = np.asarray(weights, dtype=np.float64)
    pit = (draw_array <= target[:, None]).mean(axis=1)
    return float((pit * case_weights).sum() / float(case_weights.sum()))


def draws_for_rows(raw_quantiles, draw_count, calibration_block=None):
    raw = np.asarray(raw_quantiles, dtype=np.float64)
    output = np.empty((raw.shape[0], int(draw_count)), dtype=np.float32)
    for row_index in range(raw.shape[0]):
        draws, _ = md.quantile_draws(
            raw[row_index],
            int(draw_count),
            quantile_grid=md.QUANTILE_GRID,
            calibration_block=calibration_block,
        )
        output[row_index] = np.asarray(draws, dtype=np.float32)
    return output


def write_single_block_predictions(
    payload, fold_number, predictions_path, *, extra_notes=None
):
    """Write an aligned predictions.npz for one evaluation block."""
    case_ids = [str(value) for value in payload["caseIds"]]
    outcome_ids = [str(value) for value in payload["outcomeIds"]]
    target_dates = [str(value) for value in payload["targetDates"]]
    case_count = len(case_ids)
    folds_array = np.full(case_count, int(fold_number), dtype=np.int32)
    seed_values = [int(value) for value in payload["seeds"]]
    seed_min_value = min(seed_values) if seed_values else 0
    seed_max_value = max(seed_values) if seed_values else 0
    if seed_min_value >= 0 and seed_max_value < 2**63:
        seeds_array = np.asarray(seed_values, dtype=np.int64)
    elif seed_min_value >= 0 and seed_max_value < 2**64:
        seeds_array = np.asarray(seed_values, dtype=np.uint64)
    else:
        seeds_array = np.asarray([str(value) for value in seed_values], dtype=str)
    actual_array = np.asarray(payload["actual"], dtype=np.float32)
    weights_array = np.asarray(payload["weights"], dtype=np.float32)
    raw_quantiles_array = np.asarray(payload["raw"], dtype=np.float32)
    score_draws_array = np.asarray(payload["draws"], dtype=np.float32)
    raw_score_draws_array = np.asarray(payload["rawDraws"], dtype=np.float32)
    calibration_applied_array = np.asarray(
        payload["calibrationApplied"], dtype=np.uint8
    )
    case_ids_array = np.asarray(case_ids, dtype=str)
    outcome_ids_array = np.asarray(outcome_ids, dtype=str)
    target_dates_array = np.asarray(target_dates, dtype=str)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    save_started = time.perf_counter()
    np.savez_compressed(
        predictions_path,
        caseIds=case_ids_array,
        outcomeIds=outcome_ids_array,
        targetDates=target_dates_array,
        folds=folds_array,
        seeds=seeds_array,
        actualScores=actual_array,
        caseWeights=weights_array,
        rawQuantiles=raw_quantiles_array,
        scoreDraws=score_draws_array,
        rawScoreDraws=raw_score_draws_array,
        calibrationApplied=calibration_applied_array,
    )
    notes = [
        "scoreDraws are earlier-block PIT calibrated when the calibration "
        "block was fitted; otherwise uncalibrated.",
        "rawScoreDraws are uncalibrated direct-model score draws.",
        "rawQuantiles are the 23 direct-model quantile predictions on "
        "ml_direct.QUANTILE_GRID, stored as float32 for compactness.",
        "Each case seed is recorded; quantile_draws uses the deterministic "
        "midpoint probability grid and the seed does not perturb the grid.",
    ]
    if extra_notes:
        notes.extend(extra_notes)
    return {
        "file": predictions_path.name,
        "sha256": sha256_file(predictions_path),
        "bytes": predictions_path.stat().st_size,
        "saveSeconds": round(time.perf_counter() - save_started, 6),
        "caseCount": int(case_count),
        "seedMin": int(seed_min_value),
        "seedMax": int(seed_max_value),
        "seedDtype": str(seeds_array.dtype),
        "ordering": "dataset case order of the eligible validation cases",
        "arrays": {
            "caseIds": {
                "shape": list(case_ids_array.shape),
                "dtype": str(case_ids_array.dtype),
            },
            "outcomeIds": {
                "shape": list(outcome_ids_array.shape),
                "dtype": str(outcome_ids_array.dtype),
            },
            "targetDates": {
                "shape": list(target_dates_array.shape),
                "dtype": str(target_dates_array.dtype),
            },
            "folds": {
                "shape": list(folds_array.shape),
                "dtype": str(folds_array.dtype),
            },
            "seeds": {
                "shape": list(seeds_array.shape),
                "dtype": str(seeds_array.dtype),
            },
            "actualScores": {
                "shape": list(actual_array.shape),
                "dtype": str(actual_array.dtype),
            },
            "caseWeights": {
                "shape": list(weights_array.shape),
                "dtype": str(weights_array.dtype),
            },
            "rawQuantiles": {
                "shape": list(raw_quantiles_array.shape),
                "dtype": str(raw_quantiles_array.dtype),
            },
            "scoreDraws": {
                "shape": list(score_draws_array.shape),
                "dtype": str(score_draws_array.dtype),
            },
            "rawScoreDraws": {
                "shape": list(raw_score_draws_array.shape),
                "dtype": str(raw_score_draws_array.dtype),
            },
            "calibrationApplied": {
                "shape": list(calibration_applied_array.shape),
                "dtype": str(calibration_applied_array.dtype),
            },
        },
        "notes": notes,
    }


def predeclared_model_config():
    tuning = json.loads(TUNING_PATH.read_text(encoding="utf-8"))
    selected = tuning["selectedConfig"]
    fixed = tuning["tuningProtocol"]["fixedSettings"]
    if int(selected["maxLeafNodes"]) != 15 or int(selected["minSamplesLeaf"]) != 80:
        raise ValueError("unexpected predeclared selectedConfig in tuning.json")
    values = {
        "loss": fixed["loss"],
        "learning_rate": fixed["learning_rate"],
        "max_iter": fixed["max_iter"],
        "max_leaf_nodes": selected["maxLeafNodes"],
        "min_samples_leaf": selected["minSamplesLeaf"],
        "l2_regularization": fixed["l2_regularization"],
        "early_stopping": fixed["early_stopping"],
        "random_state": fixed["random_state"],
    }
    config = md.normalize_model_config(values)
    expected = {
        "loss": "quantile",
        "learning_rate": 0.05,
        "max_iter": 200,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 80,
        "l2_regularization": 1.0,
        "early_stopping": False,
        "random_state": 20261220,
    }
    if config != md.normalize_model_config(expected):
        raise ValueError(f"predeclared config mismatch: {config}")
    return tuning, selected, fixed, config


def calibration_info_from_block(
    block,
    *,
    source_folds,
    through_date,
    evaluation_start,
    calibration_path,
    out_dir,
):
    if block.get("authoritativeFitEligible") is True:
        raise ValueError("diagnostic calibration cannot be authoritative")
    if block.get("diagnosticOnly") is not True:
        raise ValueError("calibration block must be diagnosticOnly")
    target_range = block.get("targetDateRange") or [None, None]
    if target_range[1] is not None and target_range[1] > through_date:
        raise ValueError(
            "calibration source targetDate exceeds conservative label cutoff"
        )
    return {
        "mode": block.get("mode"),
        "applied": True,
        "sourceFolds": list(source_folds),
        "throughDate": through_date,
        "evaluationStartDate": evaluation_start,
        "blockArtifactSha256": block.get("calibrationArtifactSha256"),
        "knotsSha256": block.get("knotsSha256"),
        "calibrationVersion": block.get("calibrationVersion"),
        "calibrationInformationCutoff": block.get("calibrationInformationCutoff"),
        "sampleCaseCount": block.get("sampleCaseCount"),
        "distinctOutcomeCount": block.get("distinctOutcomeCount"),
        "targetDateRange": block.get("targetDateRange"),
        "ignoredAfterThroughDate": block.get("ignoredAfterThroughDate"),
        "ignoredTargetDateAfterInformationCutoff": block.get(
            "ignoredTargetDateAfterInformationCutoff"
        ),
        "excludedAfterThroughDateRecords": (
            block.get("fitMetadata") or {}
        ).get("excludedAfterThroughDateRecords"),
        "excludedEvaluationDateRecords": (
            block.get("fitMetadata") or {}
        ).get("excludedEvaluationDateRecords"),
        "diagnosticOnly": block.get("diagnosticOnly"),
        "authoritativeFitEligible": block.get("authoritativeFitEligible"),
        "legacyDiagnosticRecords": block.get("legacyDiagnosticRecords"),
        "calibrationFile": str(calibration_path.relative_to(out_dir)),
        "calibrationFileSha256": sha256_file(calibration_path),
        "fallbackReason": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reuse-artifacts",
        action="store_true",
        help=(
            "Reuse already-saved per-fold model artifacts and calibration "
            "blocks to rebuild predictions.npz/manifest/report without refitting."
        ),
    )
    parser.add_argument(
        "--include-diagnostic-block",
        action="store_true",
        help=(
            "Fit/evaluate the separate already-inspected development "
            "diagnostic block (targetDate 2026-12-01..2026-12-15) using the "
            "static pre-origin fit cutoff. Kept separate from folds 1-6 OOF."
        ),
    )
    args = parser.parse_args()
    run_started = time.perf_counter()
    started_at = utc_now()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    weights = dict(mr.PRIMARY_WEIGHTS)
    scoring_version = model_module.scoring_version(weights)
    tuning, selected, fixed, model_config = predeclared_model_config()
    dataset_file_hashes = {
        "manifest.json": sha256_file(DATASET_DIR / "manifest.json"),
        "cases.jsonl.gz": sha256_file(DATASET_DIR / "cases.jsonl.gz"),
        "outcomes.jsonl.gz": sha256_file(DATASET_DIR / "outcomes.jsonl.gz"),
        "features.npz": sha256_file(DATASET_DIR / "features.npz"),
    }
    tuning_sha = sha256_file(TUNING_PATH)

    original_run_fold_seconds = {}
    original_run_diagnostic_block_seconds = None
    run_log_path = OUT_DIR / "run.log"
    if args.reuse_artifacts and run_log_path.exists():
        log_text = run_log_path.read_text(encoding="utf-8")
        for match in re.finditer(
            r"fold (\d+) ok:.*?fold_seconds=([0-9.]+)", log_text
        ):
            original_run_fold_seconds[int(match.group(1))] = float(match.group(2))
    diagnostic_run_log_path = OUT_DIR / "diagnostic-run.log"
    if args.reuse_artifacts and diagnostic_run_log_path.exists():
        diagnostic_log_text = diagnostic_run_log_path.read_text(encoding="utf-8")
        match = re.search(
            r"diagnostic block ok:.*?block_seconds=([0-9.]+)",
            diagnostic_log_text,
        )
        if match:
            original_run_diagnostic_block_seconds = float(match.group(1))

    print("[direct-oof] loading diagnostic dataset ...", flush=True)
    load_started = time.perf_counter()
    cases, outcomes, features, dataset_manifest, alignment = load_dataset(scoring_version)
    print(
        f"[direct-oof] loaded cases={len(cases)} outcomes={len(outcomes)} "
        f"features={features.shape} in {time.perf_counter() - load_started:.2f}s",
        flush=True,
    )
    if alignment["missingFeatureCountMismatches"] or not alignment[
        "fullMissingnessSpotChecks"
    ]["allEqual"]:
        raise ValueError(f"case/feature alignment check failed: {alignment}")
    if alignment["featureSchemaMismatchCaseCount"] or alignment[
        "featureVersionMismatchCaseCount"
    ] or alignment["scoringVersionMismatchCaseCount"] or alignment["missingOriginCaseCount"]:
        raise ValueError(f"case schema/version check failed: {alignment}")

    x_all = md._select_feature_matrix(cases, features)
    del features
    if x_all.shape[1] != len(md.FEATURE_INDICES):
        raise ValueError(f"unexpected selected feature count: {x_all.shape[1]}")

    dataset_manifest_sha = dataset_file_hashes["manifest.json"]
    source_versions = {
        "diagnosticOnly": True,
        "authoritative": False,
        "activationEvidence": False,
        "releaseGateEvidence": False,
        "datasetPath": str(DATASET_DIR.relative_to(PROJECT_ROOT)),
        "datasetVersion": dataset_manifest.get("datasetVersion"),
        "datasetManifestSha256": dataset_manifest_sha,
        "trainingWindowRule": (
            "static_fit_cutoff_strictly_before_earliest_validation_origin"
        ),
        "predeclaredConfigSource": str(TUNING_PATH.relative_to(PROJECT_ROOT)),
        "retunedForThisRun": False,
    }
    tuning_selection = {
        "source": str(TUNING_PATH.relative_to(PROJECT_ROOT)),
        "sourceSha256": tuning_sha,
        "candidateId": tuning.get("candidateId"),
        "candidateVersion": tuning.get("candidateVersion"),
        "tuningVersion": tuning.get("tuningVersion"),
        "selectionRule": selected.get("selectionRule"),
        "selectedConfig": copy.deepcopy(selected),
        "fixedSettings": copy.deepcopy(fixed),
        "predeclared": True,
        "retunedForThisRun": False,
        "tuningFeatureVersion": tuning.get("featureVersion"),
        "tuningFeatureColumnsSha256": tuning.get("featureColumnsSha256"),
        "currentFeatureVersion": mf.FEATURE_VERSION,
        "currentFeatureColumnsSha256": mr.canonical_sha256(list(mf.FEATURE_COLUMNS)),
        "note": (
            "Hyperparameters taken from the predeclared selectedConfig/"
            "fixedSettings. The tuning artifact was produced on "
            "pit-ml-features-1; this diagnostic run uses the current "
            "pit-ml-features-2 dataset and does not retune."
        ),
    }

    fold_results = []
    fold_failures = []
    fold_payloads = {}
    oof_store = {}
    successful_folds = []
    diagnostic_result = None
    diagnostic_payload = None
    diagnostic_failures = []

    block_specs = [md._fold_spec(number) for number in FOLD_NUMBERS]
    if args.include_diagnostic_block:
        block_specs.append(dict(DIAGNOSTIC_BLOCK_SPEC))

    print("[direct-oof] starting block loop", flush=True)
    for spec in block_specs:
        fold_number = int(spec["fold"])
        block_id = str(spec.get("blockId", fold_number))
        is_diagnostic_block = bool(spec.get("diagnosticBlock"))
        fold_started = time.perf_counter()
        stage = "init"
        fold_result = {
            "fold": int(fold_number),
            "blockId": block_id,
            "diagnosticBlock": bool(is_diagnostic_block),
        }
        try:
            legacy_train_end = str(spec["trainEnd"])[:10]
            validation_start = str(spec["validationStart"])[:10]
            validation_end = str(spec["validationEnd"])[:10]
            # All validation cases in the unchanged target-date window.
            validation_window_indices = md._fold_eval_indices(cases, spec)
            if not validation_window_indices:
                raise ValueError(f"no validation cases in fold {fold_number} window")
            origins = [
                replay.parse_timestamp(cases[index]["origin"])
                for index in validation_window_indices
            ]
            earliest_origin = min(origins)
            latest_origin = max(origins)
            static_cutoff_dt = earliest_origin - timedelta(microseconds=1)
            static_cutoff = replay.canonical_timestamp(
                static_cutoff_dt, label="staticFitCutoff"
            )
            if not replay.parse_timestamp(static_cutoff) < earliest_origin:
                raise ValueError("static fit cutoff is not strictly before earliest origin")
            conservative_train_end = (
                static_cutoff_dt.date() - timedelta(days=1)
            ).isoformat()
            if is_diagnostic_block:
                expected_origin = replay.parse_timestamp(
                    "2026-11-24T12:00:00+00:00"
                )
                expected_cutoff = replay.canonical_timestamp(
                    "2026-11-24T11:59:59.999999+00:00"
                )
                if (
                    earliest_origin != expected_origin
                    or static_cutoff != expected_cutoff
                    or conservative_train_end != "2026-11-23"
                ):
                    raise ValueError(
                        "diagnostic block earliest origin/static cutoff does not "
                        "match the required static-cutoff rule"
                    )
            effective_train_end = min(legacy_train_end, conservative_train_end)
            if not effective_train_end < validation_start:
                raise ValueError("effective training end does not precede validation start")

            # Rows that the legacy date-only trainEnd would have admitted but the
            # static-cutoff rule excludes.  (Fold 5 has a static cutoff later than
            # its legacy trainEnd because of a data gap; the legacy bound is kept.)
            excluded_indices = []
            training_start = mf.SPLIT_TRAINING[0]
            for index, case in enumerate(cases):
                day = str(case.get("targetDate", ""))[:10]
                if training_start <= day <= legacy_train_end and day > effective_train_end:
                    excluded_indices.append(index)
            excluded_cases = [cases[index] for index in excluded_indices]
            excluded_outcomes = {}
            for case in excluded_cases:
                outcome_id = case.get("outcomeId")
                if outcome_id in outcomes:
                    excluded_outcomes[outcome_id] = outcomes[outcome_id]
            _, _, _, excluded_summary = md._collect_training_arrays(
                excluded_cases,
                excluded_outcomes,
                scoring_weights=weights,
                feature_version=mf.FEATURE_VERSION,
                case_weights=None,
                feature_matrix=x_all[excluded_indices],
            )
            excluded_summary = compact_training_summary(excluded_summary)
            excluded_summary["inputCaseCount"] = len(excluded_cases)
            excluded_summary["inputOutcomeCount"] = len(excluded_outcomes)

            if is_diagnostic_block:
                artifact_dir = (
                    OUT_DIR / "diagnostic" / f"fold{fold_number}"
                )
            else:
                artifact_dir = OUT_DIR / "folds" / f"fold{fold_number}"
            reuse_this_fold = bool(
                args.reuse_artifacts
                and (artifact_dir / "artifact_manifest.json").exists()
                and (artifact_dir / "payload.json").exists()
                and (artifact_dir / "arrays.npz").exists()
            )
            adjusted_spec = dict(spec)
            adjusted_spec["trainEnd"] = effective_train_end
            if reuse_this_fold:
                stage = "load_artifact"
                payload = json.loads(
                    (artifact_dir / "payload.json").read_text(encoding="utf-8")
                )
                arrays_file = np.load(
                    artifact_dir / "arrays.npz", allow_pickle=False
                )
                candidate = md.DirectQuantileCandidate(
                    model_config=payload["modelConfig"]
                )
                candidate.arrays = {
                    name: np.asarray(arrays_file[name]) for name in arrays_file.files
                }
                arrays_file.close()
                candidate.scoring_weights = copy.deepcopy(payload["scoringWeights"])
                candidate.scoring_version = payload["scoringVersion"]
                candidate.training_cutoff = payload["trainingCutoff"]
                candidate.training_summary = copy.deepcopy(payload["training"])
                candidate.model_config = copy.deepcopy(payload["modelConfig"])
                candidate.fit_manifest = copy.deepcopy(payload.get("fitManifest"))
                candidate._fit_training_outcome_ids = list(
                    payload["training"].get("eligibleOutcomeIds") or []
                )
                if payload["modelConfig"] != model_config:
                    raise ValueError(
                        "saved artifact modelConfig differs from predeclared config"
                    )
                if candidate.training_cutoff != replay.resolve_cutoff(
                    static_cutoff, label="staticFitCutoff"
                )["value"]:
                    raise ValueError(
                        "saved artifact training cutoff disagrees with static cutoff"
                    )
                training_summary = compact_training_summary(payload["training"])
                fitted_outcome_ids = set(
                    payload["training"].get("eligibleOutcomeIds") or []
                )
                fit_seconds = None
                save_seconds = None
            else:
                stage = "prepare_training"
                prepared = md._prepare_fold_training(
                    cases,
                    outcomes,
                    adjusted_spec,
                    x_all,
                    weights,
                    training_start=training_start,
                )
                training_days = [
                    str(cases[index].get("targetDate", ""))[:10]
                    for index in prepared["inputCaseIndices"]
                ]
                if training_days and max(training_days) > effective_train_end:
                    raise ValueError(
                        "training input case targetDate exceeds effective cutoff"
                    )
                if int(prepared["training"]["eligibleCaseCount"]) == 0:
                    raise ValueError(
                        "zero eligible training rows after cutoff correction"
                    )

                stage = "fit"
                fit_started = time.perf_counter()
                candidate = md.DirectQuantileCandidate(model_config=model_config)
                matrix_slice = x_all[prepared["inputCaseIndices"]]
                candidate.fit(
                    [cases[index] for index in prepared["inputCaseIndices"]],
                    prepared["trainingOutcomes"],
                    scoring_weights=weights,
                    training_cutoff=static_cutoff,
                    feature_matrix=matrix_slice,
                    tuning_selection=tuning_selection,
                    source_versions=source_versions,
                )
                fit_seconds = time.perf_counter() - fit_started
                if candidate.arrays is None:
                    raise ValueError("candidate produced no fitted arrays")
                if candidate.training_cutoff != replay.resolve_cutoff(
                    static_cutoff, label="staticFitCutoff"
                )["value"]:
                    raise ValueError(
                        "candidate training cutoff disagrees with static cutoff"
                    )
                training_summary = compact_training_summary(
                    candidate.training_summary
                )
                if int(training_summary["eligibleCaseCount"]) != int(
                    prepared["training"]["eligibleCaseCount"]
                ):
                    raise ValueError(
                        "prepared/candidate eligible training count mismatch"
                    )
                fitted_outcome_ids = set(candidate._fit_training_outcome_ids or [])
                # Free the large prepared matrices before validation/prediction.
                del prepared
                del matrix_slice

                stage = "save_artifact"
                save_started = time.perf_counter()
                candidate.save(artifact_dir)
                save_seconds = time.perf_counter() - save_started
            training_dates = training_summary.get("eligibleDateRange") or [None, None]
            if training_dates[1] is not None and training_dates[1] > effective_train_end:
                raise ValueError("candidate eligible training date exceeds effective cutoff")
            training_case_ids = {
                str(case["caseId"])
                for case in cases
                if training_start
                <= str(case.get("targetDate", ""))[:10]
                <= effective_train_end
            }
            training_outcome_ids = set(fitted_outcome_ids)
            if not reuse_this_fold:
                artifact_files = {}
                for name in ("payload.json", "arrays.npz", "artifact_manifest.json"):
                    path = artifact_dir / name
                    if path.exists():
                        artifact_files[name] = sha256_file(path)
                if "artifact_manifest.json" not in artifact_files:
                    raise ValueError("artifact manifest was not written")
            else:
                artifact_files = {}
                for name in ("payload.json", "arrays.npz", "artifact_manifest.json"):
                    path = artifact_dir / name
                    if path.exists():
                        artifact_files[name] = sha256_file(path)

            stage = "validate"
            validation = md._validation_dataset(
                cases,
                outcomes,
                validation_window_indices,
                x_all,
                weights,
                scoring_version,
            )
            validation_counts = validation["counts"]
            if int(validation_counts["eligibleCases"]) == 0:
                raise ValueError("zero eligible validation rows")
            validation_case_ids = [str(case["caseId"]) for case in validation["cases"]]
            validation_outcome_ids = [
                str(case["outcomeId"]) for case in validation["cases"]
            ]
            validation_dates = [
                str(case.get("targetDate", ""))[:10] for case in validation["cases"]
            ]
            if len(set(validation_case_ids)) != len(validation_case_ids):
                raise ValueError("duplicate caseId inside fold validation")
            if any(
                day < validation_start or day > validation_end
                for day in validation_dates
            ):
                raise ValueError("validation case outside declared validation window")
            if any(
                replay.parse_timestamp(case["origin"]) <= replay.parse_timestamp(static_cutoff)
                for case in validation["cases"]
            ):
                raise ValueError("validation origin is not after static fit cutoff")

            stage = "predict_raw"
            predict_started = time.perf_counter()
            raw_quantiles = md._flat_predict_batch(candidate.arrays, validation["x"])
            if raw_quantiles.shape != (
                len(validation["cases"]),
                len(md.QUANTILE_GRID),
            ):
                raise ValueError("raw quantile shape mismatch")
            if not np.all(np.isfinite(raw_quantiles)):
                raise ValueError("non-finite raw quantile prediction")
            predict_seconds = time.perf_counter() - predict_started

            stage = "raw_draws"
            draw_started = time.perf_counter()
            raw_draws = draws_for_rows(raw_quantiles, DRAW_COUNT, calibration_block=None)
            if raw_draws.shape != (len(validation["cases"]), DRAW_COUNT):
                raise ValueError("raw draw shape mismatch")
            if not np.all(np.isfinite(raw_draws)):
                raise ValueError("non-finite raw score draw")

            stage = "calibration"
            calibration_started = time.perf_counter()
            calibration_block = None
            expected_sources = tuple(range(1, fold_number))
            if is_diagnostic_block:
                calibration_dir = OUT_DIR / "diagnostic"
                calibration_path = calibration_dir / "calibration.json"
            else:
                calibration_dir = OUT_DIR / "calibration"
                calibration_path = calibration_dir / f"fold{fold_number}.json"
            fallback_reason = None
            fallback_extra = {}
            if fold_number == 1:
                fallback_reason = "fold_1_uncalibrated_fallback"
            else:
                missing_sources = [
                    source for source in expected_sources if source not in oof_store
                ]
                if missing_sources:
                    fallback_reason = "missing_earlier_fold_oof"
                    fallback_extra = {"missingSourceFolds": missing_sources}
                elif reuse_this_fold and calibration_path.exists():
                    calibration_block = md._validate_calibration_block(
                        json.loads(calibration_path.read_text(encoding="utf-8"))
                    )
                else:
                    records = []
                    for source_fold in expected_sources:
                        store = oof_store[source_fold]
                        for row_index in range(len(store["caseIds"])):
                            records.append(
                                {
                                    "fold": int(source_fold),
                                    "caseId": store["caseIds"][row_index],
                                    "outcomeId": store["outcomeIds"][row_index],
                                    "targetDate": store["targetDates"][row_index],
                                    "rawQuantiles": [
                                        float(value)
                                        for value in store["raw"][row_index]
                                    ],
                                    "actual": float(store["actual"][row_index]),
                                    "weight": float(store["weights"][row_index]),
                                }
                            )
                    block = md.fit_earlier_block_calibration(
                        records,
                        through_date=conservative_train_end,
                        evaluation_start_date=validation_start,
                        source_folds=expected_sources,
                        fit_metadata={
                            "diagnosticOnly": True,
                            "evidenceKind": "diagnostic_retrospective_v2",
                            "run": "direct-oof-20261227",
                            "fold": int(fold_number),
                            "staticFitCutoff": static_cutoff,
                            "conservativeLabelTargetDateEnd": conservative_train_end,
                        },
                    )
                    block = md._validate_calibration_block(block)
                    calibration_block = block
                    calibration_dir.mkdir(parents=True, exist_ok=True)
                    calibration_path.write_text(
                        json.dumps(block, indent=2, sort_keys=True, allow_nan=False)
                        + "\n",
                        encoding="utf-8",
                    )
            if calibration_block is not None:
                calibration_info = calibration_info_from_block(
                    calibration_block,
                    source_folds=expected_sources,
                    through_date=conservative_train_end,
                    evaluation_start=validation_start,
                    calibration_path=calibration_path,
                    out_dir=OUT_DIR,
                )
            else:
                calibration_info = {
                    "mode": "none",
                    "applied": False,
                    "sourceFolds": [],
                    "throughDate": None,
                    "evaluationStartDate": validation_start,
                    "fallbackReason": fallback_reason,
                    "diagnosticOnly": True,
                    "authoritativeFitEligible": False,
                    **fallback_extra,
                }

            if calibration_block is not None:
                stage = "calibrated_draws"
                score_draws = draws_for_rows(
                    raw_quantiles, DRAW_COUNT, calibration_block=calibration_block
                )
                calibration_applied = np.ones(len(validation["cases"]), dtype=np.uint8)
            else:
                score_draws = raw_draws.copy()
                calibration_applied = np.zeros(len(validation["cases"]), dtype=np.uint8)
            calibration_seconds = time.perf_counter() - calibration_started
            if score_draws.shape != (len(validation["cases"]), DRAW_COUNT):
                raise ValueError("score draw shape mismatch")
            if not np.all(np.isfinite(score_draws)):
                raise ValueError("non-finite score draw")
            if not np.all(np.isfinite(calibration_applied)):
                raise ValueError("non-finite calibration applied flag")

            stage = "metrics"
            actual = np.asarray(validation["actual"], dtype=np.float64)
            validation_weights = np.asarray(validation["weights"], dtype=np.float64)
            metrics = {
                "rawQuantilePinball": pinball_metrics(
                    raw_quantiles, actual, validation_weights, md.QUANTILE_GRID
                ),
                "scoreDrawCrps": crps_metrics(
                    score_draws, actual, validation_weights
                ),
                "rawScoreDrawCrps": crps_metrics(
                    raw_draws, actual, validation_weights
                ),
                "scoreDrawPitMean": draw_pit_mean(
                    score_draws, actual, validation_weights
                ),
                "rawScoreDrawPitMean": draw_pit_mean(
                    raw_draws, actual, validation_weights
                ),
            }

            stage = "record"
            if len(set(validation_case_ids) & training_case_ids):
                raise ValueError("validation caseId appears in training input window")
            if set(validation_outcome_ids) & training_outcome_ids:
                raise ValueError("validation outcomeId appears in training outcomes")

            if not np.all(np.diff(score_draws.astype(np.float64), axis=1) >= 0.0):
                raise ValueError("score draws are not monotone across the draw grid")
            if not np.all(np.diff(raw_draws.astype(np.float64), axis=1) >= 0.0):
                raise ValueError("raw score draws are not monotone across the draw grid")

            fold_result.update(
                {
                    "fold": int(fold_number),
                    "legacyTrainEnd": legacy_train_end,
                    "validationStart": validation_start,
                    "validationEnd": validation_end,
                    "earliestValidationOrigin": earliest_origin.isoformat(),
                    "latestValidationOrigin": latest_origin.isoformat(),
                    "staticFitCutoff": static_cutoff,
                    "conservativeLabelTargetDateEnd": conservative_train_end,
                    "effectiveTrainingTargetDateEnd": effective_train_end,
                    "trainingWindowRule": (
                        "training targetDate <= min(legacy trainEnd, "
                        "static-fit-cutoff UTC date - 1 day); static cutoff is "
                        "strictly before earliest validation origin"
                    ),
                    "training": training_summary,
                    "excludedLeadOffsetTraining": excluded_summary,
                    "validation": validation_counts,
                    "metrics": metrics,
                    "calibration": calibration_info,
                    "predictionCount": int(len(validation["cases"])),
                    "validationCaseIdsSha256": mr.canonical_sha256(
                        list(validation_case_ids)
                    ),
                    "rawQuantilesSha256": sha256_array(raw_quantiles),
                    "scoreDrawsSha256": sha256_array(score_draws),
                    "artifact": {
                        "directory": str(artifact_dir.relative_to(OUT_DIR)),
                        "files": artifact_files,
                    },
                    "timings": {
                        "fitSeconds": (
                            round(fit_seconds, 6)
                            if fit_seconds is not None
                            else None
                        ),
                        "saveArtifactSeconds": (
                            round(save_seconds, 6)
                            if save_seconds is not None
                            else None
                        ),
                        "predictSeconds": round(predict_seconds, 6),
                        "calibrationAndCalibratedDrawsSeconds": round(
                            calibration_seconds, 6
                        ),
                        "totalFoldSeconds": round(
                            time.perf_counter() - fold_started, 6
                        ),
                        "originalRunFoldSeconds": original_run_fold_seconds.get(
                            int(fold_number)
                        ),
                        "reusedSavedArtifact": bool(reuse_this_fold),
                    },
                    "succeeded": True,
                }
            )
            if is_diagnostic_block:
                fold_result.update(
                    {
                        "split": spec.get("split"),
                        "label": spec.get("label"),
                        "untouched": False,
                        "evaluationRole": spec.get("evaluationRole"),
                        "protocolRole": spec.get("protocolRole"),
                        "usedForFolds1to6WeightFitting": False,
                        "usedInFolds1to6Oof": False,
                        "internalFoldNumber": int(fold_number),
                        "legacyTrainEndBasis": (
                            "nominal date-only boundary (day before validation "
                            "start); not an official rolling fold trainEnd"
                        ),
                    }
                )
                fold_result["timings"]["originalRunFoldSeconds"] = (
                    original_run_diagnostic_block_seconds
                )
                diagnostic_payload = {
                    "caseIds": validation_case_ids,
                    "outcomeIds": validation_outcome_ids,
                    "targetDates": validation_dates,
                    "seeds": [int(case["seed"]) for case in validation["cases"]],
                    "actual": actual,
                    "weights": validation_weights,
                    "raw": raw_quantiles,
                    "rawDraws": raw_draws,
                    "draws": score_draws,
                    "calibrationApplied": calibration_applied,
                }
                diagnostic_result = fold_result
                print(
                    f"[direct-oof] diagnostic block ok: "
                    f"train_eligible={training_summary['eligibleCaseCount']} "
                    f"val_eligible={validation_counts['eligibleCases']} "
                    f"pinball23="
                    f"{metrics['rawQuantilePinball']['weightedMeanPinball23']:.4f} "
                    f"crps={metrics['scoreDrawCrps']['weightedMean']:.4f} "
                    f"calibration={calibration_info['mode']} "
                    f"block_seconds={time.perf_counter() - fold_started:.1f}",
                    flush=True,
                )
            else:
                fold_payloads[fold_number] = {
                    "caseIds": validation_case_ids,
                    "outcomeIds": validation_outcome_ids,
                    "targetDates": validation_dates,
                    "seeds": [int(case["seed"]) for case in validation["cases"]],
                    "actual": actual,
                    "weights": validation_weights,
                    "raw": raw_quantiles,
                    "rawDraws": raw_draws,
                    "draws": score_draws,
                    "calibrationApplied": calibration_applied,
                }
                oof_store[fold_number] = {
                    "caseIds": validation_case_ids,
                    "outcomeIds": validation_outcome_ids,
                    "targetDates": validation_dates,
                    "raw": raw_quantiles.copy(),
                    "actual": actual.copy(),
                    "weights": validation_weights.copy(),
                }
                successful_folds.append(int(fold_number))
                fold_results.append(fold_result)
                print(
                    f"[direct-oof] fold {fold_number} ok: train_eligible="
                    f"{training_summary['eligibleCaseCount']} "
                    f"val_eligible={validation_counts['eligibleCases']} "
                    f"pinball23="
                    f"{metrics['rawQuantilePinball']['weightedMeanPinball23']:.4f} "
                    f"crps={metrics['scoreDrawCrps']['weightedMean']:.4f} "
                    f"calibration={calibration_info['mode']} "
                    f"fold_seconds={time.perf_counter() - fold_started:.1f}",
                    flush=True,
                )
        except Exception as error:  # noqa: BLE001 - per-fold partial-result handling
            failure = {
                "fold": int(fold_number),
                "stage": stage,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
                "seconds": round(time.perf_counter() - fold_started, 6),
            }
            if is_diagnostic_block:
                failure["blockId"] = "diagnostic"
                diagnostic_failures.append(failure)
                print(
                    f"[direct-oof] diagnostic block FAILED at {stage}: "
                    f"{type(error).__name__}: {error}",
                    flush=True,
                )
            else:
                fold_failures.append(failure)
                print(
                    f"[direct-oof] fold {fold_number} FAILED at {stage}: "
                    f"{type(error).__name__}: {error}",
                    flush=True,
                )
            print(failure["traceback"], flush=True)

    # Assemble aligned predictions from successful folds.
    predictions_written = False
    predictions_info = None
    if fold_payloads:
        ordered_folds = sorted(fold_payloads)
        case_ids = [value for fold in ordered_folds for value in fold_payloads[fold]["caseIds"]]
        outcome_ids = [
            value for fold in ordered_folds for value in fold_payloads[fold]["outcomeIds"]
        ]
        target_dates = [
            value for fold in ordered_folds for value in fold_payloads[fold]["targetDates"]
        ]
        folds_array = np.concatenate(
            [
                np.full(len(fold_payloads[fold]["caseIds"]), fold, dtype=np.int32)
                for fold in ordered_folds
            ]
        )
        seed_values = [
            value for fold in ordered_folds for value in fold_payloads[fold]["seeds"]
        ]
        seed_min_value = min(seed_values) if seed_values else 0
        seed_max_value = max(seed_values) if seed_values else 0
        if seed_min_value >= 0 and seed_max_value < 2**63:
            seeds_array = np.asarray(seed_values, dtype=np.int64)
        elif seed_min_value >= 0 and seed_max_value < 2**64:
            seeds_array = np.asarray(seed_values, dtype=np.uint64)
        else:
            seeds_array = np.asarray([str(value) for value in seed_values], dtype=str)
        actual_array = np.concatenate(
            [fold_payloads[fold]["actual"] for fold in ordered_folds]
        ).astype(np.float32)
        weights_array = np.concatenate(
            [fold_payloads[fold]["weights"] for fold in ordered_folds]
        ).astype(np.float32)
        raw_quantiles_array = np.concatenate(
            [fold_payloads[fold]["raw"] for fold in ordered_folds]
        ).astype(np.float32)
        score_draws_array = np.concatenate(
            [fold_payloads[fold]["draws"] for fold in ordered_folds]
        ).astype(np.float32)
        raw_score_draws_array = np.concatenate(
            [fold_payloads[fold]["rawDraws"] for fold in ordered_folds]
        ).astype(np.float32)
        calibration_applied_array = np.concatenate(
            [fold_payloads[fold]["calibrationApplied"] for fold in ordered_folds]
        )
        case_ids_array = np.asarray(case_ids, dtype=str)
        outcome_ids_array = np.asarray(outcome_ids, dtype=str)
        target_dates_array = np.asarray(target_dates, dtype=str)
        predictions_path = OUT_DIR / "predictions.npz"
        save_predictions_started = time.perf_counter()
        np.savez_compressed(
            predictions_path,
            caseIds=case_ids_array,
            outcomeIds=outcome_ids_array,
            targetDates=target_dates_array,
            folds=folds_array,
            seeds=seeds_array,
            actualScores=actual_array,
            caseWeights=weights_array,
            rawQuantiles=raw_quantiles_array,
            scoreDraws=score_draws_array,
            rawScoreDraws=raw_score_draws_array,
            calibrationApplied=calibration_applied_array,
        )
        predictions_written = True
        predictions_info = {
            "file": predictions_path.name,
            "sha256": sha256_file(predictions_path),
            "bytes": predictions_path.stat().st_size,
            "saveSeconds": round(time.perf_counter() - save_predictions_started, 6),
            "caseCount": int(len(case_ids)),
            "seedMin": int(seed_min_value),
            "seedMax": int(seed_max_value),
            "seedDtype": str(seeds_array.dtype),
            "ordering": (
                "concatenated in ascending fold order; within a fold in the "
                "dataset case order of the eligible validation cases"
            ),
            "arrays": {
                "caseIds": {
                    "shape": list(case_ids_array.shape),
                    "dtype": str(case_ids_array.dtype),
                },
                "outcomeIds": {
                    "shape": list(outcome_ids_array.shape),
                    "dtype": str(outcome_ids_array.dtype),
                },
                "targetDates": {
                    "shape": list(target_dates_array.shape),
                    "dtype": str(target_dates_array.dtype),
                },
                "folds": {
                    "shape": list(folds_array.shape),
                    "dtype": str(folds_array.dtype),
                },
                "seeds": {
                    "shape": list(seeds_array.shape),
                    "dtype": str(seeds_array.dtype),
                },
                "actualScores": {
                    "shape": list(actual_array.shape),
                    "dtype": str(actual_array.dtype),
                },
                "caseWeights": {
                    "shape": list(weights_array.shape),
                    "dtype": str(weights_array.dtype),
                },
                "rawQuantiles": {
                    "shape": list(raw_quantiles_array.shape),
                    "dtype": str(raw_quantiles_array.dtype),
                },
                "scoreDraws": {
                    "shape": list(score_draws_array.shape),
                    "dtype": str(score_draws_array.dtype),
                },
                "rawScoreDraws": {
                    "shape": list(raw_score_draws_array.shape),
                    "dtype": str(raw_score_draws_array.dtype),
                },
                "calibrationApplied": {
                    "shape": list(calibration_applied_array.shape),
                    "dtype": str(calibration_applied_array.dtype),
                },
            },
            "notes": [
                "scoreDraws are fold-specific earlier-block PIT calibrated for "
                "fold 1 uncalibrated fallback and calibrated for later folds "
                "where the calibration block was fitted.",
                "rawScoreDraws are uncalibrated direct-model score draws.",
                "rawQuantiles are the 23 direct-model quantile predictions on "
                "ml_direct.QUANTILE_GRID, stored as float32 for compactness.",
                "Each case seed is recorded; quantile_draws uses the "
                "deterministic midpoint probability grid and the seed does not "
                "perturb the numerical grid.",
            ],
        }
        # Distinct case check.
        distinct_case_count = len(set(case_ids))
        duplicate_case_ids = len(case_ids) - distinct_case_count
    else:
        distinct_case_count = 0
        duplicate_case_ids = 0

    # Separate already-inspected development diagnostic block.  It is written
    # to its own subdirectory and is never appended to folds 1-6 predictions.
    diagnostic_predictions_info = None
    diagnostic_checks = {}
    diagnostic_manifest_info = None
    if diagnostic_payload is not None and diagnostic_result is not None:
        diagnostic_dir = OUT_DIR / "diagnostic"
        diagnostic_dir.mkdir(parents=True, exist_ok=True)
        diagnostic_predictions_path = diagnostic_dir / "predictions.npz"
        diagnostic_predictions_info = write_single_block_predictions(
            diagnostic_payload,
            int(diagnostic_result["fold"]),
            diagnostic_predictions_path,
            extra_notes=[
                "Separate already-inspected development diagnostic block "
                "(targetDate 2026-12-01..2026-12-15; dataset split "
                "reserved_diagnostic). It is not an untouched holdout.",
                "Not mixed into folds 1-6 OOF and not used for folds 1-6 "
                "weight fitting.",
            ],
        )
        diag_case_ids = [str(value) for value in diagnostic_payload["caseIds"]]
        diag_outcome_ids = [str(value) for value in diagnostic_payload["outcomeIds"]]
        diag_target_dates = [
            str(value) for value in diagnostic_payload["targetDates"]
        ]
        diag_draws = np.asarray(diagnostic_payload["draws"], dtype=np.float64)
        diag_raw_draws = np.asarray(
            diagnostic_payload["rawDraws"], dtype=np.float64
        )
        diag_raw_quantiles = np.asarray(
            diagnostic_payload["raw"], dtype=np.float64
        )
        main_case_id_set = set(case_ids) if predictions_written else set()
        calibration = diagnostic_result.get("calibration") or {}
        calibration_range = calibration.get("targetDateRange") or [None, None]
        diagnostic_checks = {
            "cutoffPrecedesValidation": bool(
                replay.parse_timestamp(diagnostic_result["staticFitCutoff"])
                < replay.parse_timestamp(
                    diagnostic_result["earliestValidationOrigin"]
                )
                and diagnostic_result["effectiveTrainingTargetDateEnd"]
                < diagnostic_result["validationStart"]
            ),
            "trainingLabelsBeforeStaticCutoff": bool(
                str(
                    (
                        diagnostic_result["training"].get("eligibleDateRange")
                        or ["", ""]
                    )[1]
                    or ""
                )
                <= diagnostic_result["effectiveTrainingTargetDateEnd"]
            ),
            "validationWindowUnchanged": bool(
                all(
                    diagnostic_result["validationStart"]
                    <= day
                    <= diagnostic_result["validationEnd"]
                    for day in diag_target_dates
                )
            ),
            "noDuplicateCaseIds": bool(
                len(set(diag_case_ids)) == len(diag_case_ids)
            ),
            "caseIdsDisjointFromFolds1to6": bool(
                not (set(diag_case_ids) & main_case_id_set)
            ),
            "drawsFinite": bool(
                np.all(np.isfinite(diag_draws))
                and np.all(np.isfinite(diag_raw_draws))
                and np.all(np.isfinite(diag_raw_quantiles))
            ),
            "drawsShapeCorrect": bool(
                diag_draws.shape == (len(diag_case_ids), DRAW_COUNT)
                and diag_raw_draws.shape == (len(diag_case_ids), DRAW_COUNT)
                and diag_raw_quantiles.shape
                == (len(diag_case_ids), len(md.QUANTILE_GRID))
            ),
            "alignedArrays": bool(
                len(diag_case_ids)
                == len(diag_outcome_ids)
                == len(diag_target_dates)
                == len(diagnostic_payload["seeds"])
                == len(diagnostic_payload["actual"])
                == len(diagnostic_payload["weights"])
            ),
            "calibrationSourceLabelsBeforeValidationOrigin": bool(
                not calibration.get("applied")
                or calibration_range[1] is None
                or calibration_range[1] < diagnostic_result["validationStart"]
            ),
            "notMixedIntoFolds1to6Oof": bool(
                diagnostic_result.get("usedInFolds1to6Oof") is False
                and diagnostic_result.get("usedForFolds1to6WeightFitting") is False
            ),
        }
        block_manifest = {
            "blockId": "diagnostic",
            "label": diagnostic_result.get("label"),
            "untouched": False,
            "split": diagnostic_result.get("split"),
            "evaluationRole": diagnostic_result.get("evaluationRole"),
            "diagnosticOnly": True,
            "authoritative": False,
            "issuedHistoricalForecast": False,
            "activationOrReleaseGateEvidence": False,
            "usedForFolds1to6WeightFitting": False,
            "usedInFolds1to6Oof": False,
            "result": diagnostic_result,
            "predictions": diagnostic_predictions_info,
            "validationChecks": diagnostic_checks,
            "disclaimer": (
                "Already-inspected development diagnostic block; not an "
                "untouched holdout. Kept separate from folds 1-6 OOF."
            ),
        }
        block_manifest_path = diagnostic_dir / "block_manifest.json"
        block_manifest_path.write_text(
            json.dumps(
                block_manifest, indent=2, sort_keys=True, allow_nan=False
            )
            + "\n",
            encoding="utf-8",
        )
        diagnostic_manifest_info = {
            "file": str(block_manifest_path.relative_to(OUT_DIR)),
            "sha256": sha256_file(block_manifest_path),
        }

    # Overall validation checks, recomputed from the final aligned arrays where
    # possible.
    checks = {
        "foldCutoffsPrecedeValidation": True,
        "trainingLabelsBeforeStaticCutoff": True,
        "trainingAndValidationCaseDisjoint": True,
        "trainingAndValidationOutcomeDisjoint": True,
        "noDuplicateCaseIdsAcrossFolds": duplicate_case_ids == 0,
        "scoreDrawsPresent": bool(predictions_written),
        "scoreDrawsFinite": True,
        "scoreDrawsShapeCorrect": True,
        "rawScoreDrawsFinite": True,
        "rawQuantilesFinite": True,
        "seedsAligned": True,
        "validationWindowsUnchanged": True,
        "calibrationSourceLabelsBeforeValidationOrigin": True,
    }
    for result in fold_results:
        if not (
            replay.parse_timestamp(result["staticFitCutoff"])
            < replay.parse_timestamp(result["earliestValidationOrigin"])
        ):
            checks["foldCutoffsPrecedeValidation"] = False
        if result["effectiveTrainingTargetDateEnd"] >= result["validationStart"]:
            checks["foldCutoffsPrecedeValidation"] = False
        if not (
            str(result["training"].get("eligibleDateRange", ["", ""])[1] or "")
            <= result["effectiveTrainingTargetDateEnd"]
        ):
            checks["trainingLabelsBeforeStaticCutoff"] = False
        calibration = result["calibration"]
        if calibration.get("applied"):
            target_range = calibration.get("targetDateRange") or [None, None]
            if target_range[1] is not None and target_range[1] >= result["validationStart"]:
                checks["calibrationSourceLabelsBeforeValidationOrigin"] = False
    if predictions_written:
        checks["scoreDrawsFinite"] = bool(
            np.all(np.isfinite(score_draws_array))
            and np.all(np.isfinite(raw_score_draws_array))
            and np.all(np.isfinite(raw_quantiles_array))
        )
        checks["scoreDrawsShapeCorrect"] = bool(
            score_draws_array.shape == (len(case_ids), DRAW_COUNT)
            and raw_score_draws_array.shape == (len(case_ids), DRAW_COUNT)
            and raw_quantiles_array.shape == (len(case_ids), len(md.QUANTILE_GRID))
        )
        checks["seedsAligned"] = bool(
            len(seeds_array) == len(case_ids)
            and len(folds_array) == len(case_ids)
            and len(outcome_ids_array) == len(case_ids)
            and len(target_dates_array) == len(case_ids)
        )
        checks["rawScoreDrawsFinite"] = bool(np.all(np.isfinite(raw_score_draws_array)))
        checks["rawQuantilesFinite"] = bool(np.all(np.isfinite(raw_quantiles_array)))
        for result in fold_results:
            fold = int(result["fold"])
            fold_mask = folds_array == fold
            if not np.all(
                (target_dates_array[fold_mask] >= result["validationStart"])
                & (target_dates_array[fold_mask] <= result["validationEnd"])
            ):
                checks["validationWindowsUnchanged"] = False

    dataset_file_hashes = {
        name: sha256_file(DATASET_DIR / name)
        for name in ("manifest.json", "cases.jsonl.gz", "outcomes.jsonl.gz", "features.npz")
    }
    code_files = {
        "script": Path(__file__).resolve(),
        "ml_direct.py": PROJECT_ROOT / "fantasy_projections" / "ml_direct.py",
        "ml_features.py": PROJECT_ROOT / "fantasy_projections" / "ml_features.py",
        "ml_replay.py": PROJECT_ROOT / "fantasy_projections" / "ml_replay.py",
        "model.py": PROJECT_ROOT / "fantasy_projections" / "model.py",
        "replay_origin.py": PROJECT_ROOT / "fantasy_projections" / "replay_origin.py",
        "ml_prediction_contract.py": PROJECT_ROOT
        / "fantasy_projections"
        / "ml_prediction_contract.py",
        "scoring_line.py": PROJECT_ROOT / "fantasy_projections" / "scoring_line.py",
    }
    code_hashes = {
        label: {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "sha256": sha256_file(path),
        }
        for label, path in code_files.items()
    }
    code_hashes["tuning.json"] = {
        "path": str(TUNING_PATH.relative_to(PROJECT_ROOT)),
        "sha256": tuning_sha,
    }
    try:
        import sklearn
        import platform

        versions = {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scikitLearn": sklearn.__version__,
            "platform": platform.platform(),
            "candidateId": md.CANDIDATE_ID,
            "candidateVersion": md.CANDIDATE_VERSION,
            "schemaVersion": md.SCHEMA_VERSION,
            "tuningVersion": md.TUNING_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "featureLevel": md.FEATURE_LEVEL,
            "featureColumnCount": len(md.FEATURE_COLUMNS),
            "featureColumnsSha256": mr.canonical_sha256(list(md.FEATURE_COLUMNS)),
            "datasetVersion": dataset_manifest.get("datasetVersion"),
            "scoringVersion": scoring_version,
        }
    except Exception:  # noqa: BLE001 - version reporting should not fail outputs
        versions = {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "candidateId": md.CANDIDATE_ID,
            "candidateVersion": md.CANDIDATE_VERSION,
            "tuningVersion": md.TUNING_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "scoringVersion": scoring_version,
        }

    total_seconds = time.perf_counter() - run_started
    original_run_fold_sum = (
        float(sum(original_run_fold_seconds.values()))
        if original_run_fold_seconds
        else None
    )
    manifest = {
        "manifestVersion": "direct-oof-diagnostic-v1",
        "generatedAt": utc_now(),
        "startedAt": started_at,
        "runMode": (
            "assemble_from_saved_artifacts"
            if args.reuse_artifacts
            else "full_fit_and_export"
        ),
        "reuseArtifacts": bool(args.reuse_artifacts),
        "originalRunFoldSeconds": {
            str(key): value for key, value in sorted(original_run_fold_seconds.items())
        },
        "originalRunDiagnosticBlockSeconds": (
            original_run_diagnostic_block_seconds
        ),
        "runLog": (
            {"file": "run.log", "sha256": sha256_file(run_log_path)}
            if run_log_path.exists()
            else None
        ),
        "diagnosticRunLog": (
            {
                "file": "diagnostic-run.log",
                "sha256": sha256_file(diagnostic_run_log_path),
            }
            if diagnostic_run_log_path.exists()
            else None
        ),
        "diagnosticOnly": True,
        "authoritative": False,
        "issuedHistoricalForecast": False,
        "activationOrReleaseGateEvidence": False,
        "goal": (
            "genuine earlier-fold OOF direct score-quantile predictions on the "
            "pit-ml-features-2 retrospective diagnostic dataset"
        ),
        "execution": {
            "cwd": os.getcwd(),
            "argv": sys.argv,
            "interpreter": sys.executable,
            "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
        },
        "dataset": {
            "path": str(DATASET_DIR.relative_to(PROJECT_ROOT)),
            "datasetVersion": dataset_manifest.get("datasetVersion"),
            "featureVersion": dataset_manifest.get("featureVersion"),
            "featureContractVersion": dataset_manifest.get("featureContractVersion"),
            "featureLevel": md.FEATURE_LEVEL,
            "featureColumnCount": len(md.FEATURE_COLUMNS),
            "featureColumnsSha256": mr.canonical_sha256(list(md.FEATURE_COLUMNS)),
            "scoringVersion": scoring_version,
            "caseCount": len(cases),
            "outcomeCount": len(outcomes),
            "diagnosticRetrospective": True,
            "hasCorrectedPerCaseInputProvenance": False,
            "alignment": alignment,
            "fileHashes": dataset_file_hashes,
        },
        "code": code_hashes,
        "config": {
            "candidateId": md.CANDIDATE_ID,
            "candidateVersion": md.CANDIDATE_VERSION,
            "tuningVersion": md.TUNING_VERSION,
            "modelConfig": model_config,
            "predeclared": tuning_selection,
            "quantileGrid": [float(value) for value in md.QUANTILE_GRID],
            "quantileCount": len(md.QUANTILE_GRID),
            "drawCount": DRAW_COUNT,
            "scoringWeights": weights,
            "scoringVersion": scoring_version,
            "eligibilityRule": (
                "ml_direct._prepare_fold_training / _collect_training_arrays "
                "and _validation_dataset: verified played outcomes, "
                "authoritative grading evidence, primary scoring weights, "
                "nonnegative caseWeight, usable-for-played-modeling features"
            ),
            "trainingCutoffRule": (
                "static fit cutoff = earliest validation-case origin - 1 "
                "microsecond; training targetDate <= min(legacy fold trainEnd, "
                "fit-cutoff UTC date - 1 day)"
            ),
        },
        "folds": fold_results,
        "foldsFailed": fold_failures,
        "foldsCompleted": successful_folds,
        "diagnosticBlock": {
            "included": bool(diagnostic_result is not None),
            "label": (diagnostic_result or {}).get("label"),
            "untouched": False if diagnostic_result is not None else None,
            "result": diagnostic_result,
            "predictions": diagnostic_predictions_info,
            "blockManifest": diagnostic_manifest_info,
            "validationChecks": diagnostic_checks,
            "failures": diagnostic_failures,
            "usedForFolds1to6WeightFitting": False,
            "usedInFolds1to6Oof": False,
        },
        "predictions": predictions_info,
        "totals": {
            "foldsCompleted": successful_folds,
            "foldCountCompleted": len(successful_folds),
            "foldCountFailed": len(fold_failures),
            "predictionCaseCount": int(len(case_ids)) if predictions_written else 0,
            "distinctCaseCount": int(distinct_case_count),
            "duplicateCaseIdCount": int(duplicate_case_ids),
            "distinctOutcomeCount": (
                int(len(set(outcome_ids))) if predictions_written else 0
            ),
            "weightSum": (
                float(weights_array.astype(np.float64).sum())
                if predictions_written
                else 0.0
            ),
            "totalSeconds": round(total_seconds, 6),
            "totalSecondsMeaning": (
                "final run wall time (reseal/assembly only when "
                "reuseArtifacts=true)"
            ),
            "originalRunFoldSecondsSum": (
                round(original_run_fold_sum, 6)
                if original_run_fold_sum is not None
                else None
            ),
        },
        "validationChecks": checks,
        "versions": versions,
        "limitations": [
            "Retrospective diagnostic reconstruction only; outputs are not "
            "issued historical forecasts and are not activation, deployment, "
            "or release-gate evidence.",
            "The dataset has no corrected per-case inputProvenance; training "
            "label availability is approximated by a conservative targetDate "
            "rule rather than exact per-label availability timestamps.",
            "Eligibility follows current ml_direct/ml_features rules, which "
            "exclude played outcomes with unverified required discipline "
            "fields (provisional_summary_only). Counts therefore differ from "
            "the older tuning.json summaries.",
            "The predeclared hyperparameters come from tuning.json produced on "
            "featureVersion pit-ml-features-1; they were not retuned for this "
            "pit-ml-features-2 diagnostic run.",
            "Earlier-block PIT calibration blocks are legacy/diagnostic "
            "(diagnosticOnly=true, authoritativeFitEligible=false) because the "
            "OOF records lack strict label-revision and producing-fit evidence.",
            "Score draws are deterministic quantile-grid inverse-CDF draws on "
            "a fixed midpoint probability grid; each case seed is recorded but "
            "does not perturb the numerical grid.",
            "Raw quantiles are saved as float32 for compactness; calibration "
            "and draw generation used the in-memory float64 engine outputs.",
            "The additional diagnostic block (targetDate 2026-12-01..2026-12-15; "
            "dataset split reserved_diagnostic) is an already-inspected "
            "development diagnostic, not an untouched holdout. It is excluded "
            "from folds 1-6 OOF/weight fitting and saved under its own "
            "subdirectory.",
            "Diagnostic-block earlier-block PIT calibration uses folds 1-6 OOF "
            "only, filtered to source labels with targetDate <= 2026-11-23; it "
            "is likewise legacy/diagnostic and non-authoritative.",
        ],
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    manifest_sha = sha256_file(manifest_path)
    print(
        f"[direct-oof] wrote {manifest_path} sha256={manifest_sha} "
        f"total_seconds={total_seconds:.1f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Concise report
    # ------------------------------------------------------------------
    def fmt(value, digits=4):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    command = (
        "cd /home/aether/Documents/fantasy/fantasy-projections && "
        "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python -u "
        "implementation/scripts/eval_direct_oof_v2.py"
    )
    final_flags = []
    if args.reuse_artifacts:
        final_flags.append("--reuse-artifacts")
    if args.include_diagnostic_block:
        final_flags.append("--include-diagnostic-block")
    command_reseal = command + (
        (" " + " ".join(final_flags)) if final_flags else ""
    )
    lines = []
    lines.append(
        "# Diagnostic earlier-fold OOF direct score-quantile predictions (v2 dataset)"
    )
    lines.append("")
    lines.append(
        "**Status: DIAGNOSTIC / NON-AUTHORITATIVE.** This run is a "
        "retrospective reconstruction on the `pit-ml-features-2` diagnostic "
        "dataset. It is not an issued historical forecast, not activation "
        "evidence, and not release-gate evidence. The dataset has no corrected "
        "per-case `inputProvenance`."
    )
    lines.append("")
    lines.append("## Commands")
    lines.append("")
    lines.append("```bash")
    lines.append(command)
    if final_flags:
        lines.append("")
        lines.append(
            "# final assembly with requested reuse/diagnostic-block flags"
        )
        lines.append(command_reseal)
    lines.append("```")
    lines.append("")
    lines.append(
        "The original full run fitted all six folds and saved each fold "
        "artifact and calibration block. Final `predictions.npz`/`manifest.json` "
        "were then assembled with `--reuse-artifacts` after correcting the seed "
        "dtype (case seeds exceed signed int64; stored as uint64). Fold 1-6 "
        "fits were not repeated. In the final run the separate `diagnostic` "
        "block (targetDate 2026-12-01..2026-12-15) was fitted/evaluated from "
        "folds 1-6 artifacts only and saved separately. It is an "
        "already-inspected development diagnostic, not an untouched holdout, "
        "and is never mixed into folds 1-6 OOF."
    )
    lines.append("")
    if original_run_fold_sum is not None:
        lines.append(
            f"Final run started `{started_at}`; final run wall time "
            f"**{total_seconds:.1f}s** (folds 1-6 artifacts reused; "
            f"diagnostic block fitted or reused). Original "
            f"full-fit fold times total **{original_run_fold_sum:.1f}s** "
            f"(from `run.log`). Output directory: "
            f"`data/eval/20261227/direct-oof/`."
        )
    else:
        lines.append(
            f"Run started `{started_at}`; total wall time "
            f"**{total_seconds:.1f}s**. Output directory: "
            f"`data/eval/20261227/direct-oof/`."
        )
    lines.append("")
    lines.append("## Data and configuration")
    lines.append("")
    lines.append(
        f"- Dataset: `data/eval/20261227/v2-diagnostic-full` "
        f"({len(cases):,} cases, {len(outcomes):,} outcomes, "
        f"featureVersion `{dataset_manifest.get('featureVersion')}`, "
        f"{len(md.FEATURE_COLUMNS)} selected feature columns, "
        f"scoringVersion `{scoring_version}`)."
    )
    lines.append(
        f"- Predeclared direct config (from `tuning.json`, no retune): "
        f"`max_leaf_nodes={model_config['max_leaf_nodes']}`, "
        f"`min_samples_leaf={model_config['min_samples_leaf']}`, "
        f"`max_iter={model_config['max_iter']}`, "
        f"`learning_rate={model_config['learning_rate']}`, "
        f"`l2_regularization={model_config['l2_regularization']}`, "
        f"`early_stopping={model_config['early_stopping']}`, "
        f"`random_state={model_config['random_state']}`."
    )
    lines.append(
        "- Tuning artifact caveat: `tuning.json` was produced on "
        "`pit-ml-features-1`; only its predeclared hyperparameters were used."
    )
    lines.append(
        "- Eligibility matches current module rules for verified/authoritative "
        "played outcomes under primary scoring weights. Played outcomes with "
        "unverified required discipline fields are excluded as "
        "`provisional_unverified_discipline`; this is why training/validation "
        "counts are lower than the stale tuning summaries."
    )
    lines.append("")
    lines.append("## Fold cutoffs and counts")
    lines.append("")
    lines.append(
        "Lead correction applied: each fold's fit cutoff is a static timestamp "
        "strictly before that fold's earliest validation-case origin. Training "
        "cases are conservatively limited to "
        "`targetDate <= min(legacy trainEnd, cutoff UTC date - 1 day)`. "
        "Validation target-date windows are unchanged."
    )
    lines.append("")
    lines.append(
        "| Fold | Legacy trainEnd | Static fit cutoff | Earliest val origin | "
        "Conservative target end | Effective train end | Train eligible | "
        "Excluded lead-offset input | Excluded lead-offset eligible | "
        "Val input | Val eligible |"
    )
    lines.append(
        "|---:|---|---|---|---|---|---:|---:|---:|---:|---:|"
    )
    for result in fold_results:
        exc = result["excludedLeadOffsetTraining"]
        val = result["validation"]
        lines.append(
            f"| {result['fold']} | {result['legacyTrainEnd']} | "
            f"`{result['staticFitCutoff']}` | "
            f"`{result['earliestValidationOrigin']}` | "
            f"{result['conservativeLabelTargetDateEnd']} | "
            f"{result['effectiveTrainingTargetDateEnd']} | "
            f"{result['training']['eligibleCaseCount']:,} | "
            f"{exc.get('inputCaseCount', 0):,} | "
            f"{exc.get('eligibleCaseCount', 0):,} | "
            f"{val['inputCases']:,} | {val['eligibleCases']:,} |"
        )
    if fold_failures:
        lines.append("")
        lines.append("### Failed folds")
        lines.append("")
        for failure in fold_failures:
            lines.append(
                f"- Fold {failure['fold']} at stage `{failure['stage']}`: "
                f"{failure['error']}"
            )
    lines.append("")
    lines.append(
        "`Excluded lead-offset eligible` is the number of otherwise eligible "
        "training case rows whose targetDate was admitted by the legacy "
        "date-only `trainEnd` but excluded by the conservative static-cutoff "
        "rule. Input-row counts and exclusion breakdowns are in "
        "`manifest.json` under each fold's `excludedLeadOffsetTraining`."
    )
    lines.append("")
    lines.append("## Metrics")
    lines.append("")
    lines.append(
        "Pinball is computed from raw direct-model quantiles on the 23-point "
        "`ml_direct.QUANTILE_GRID` (weighted by caseWeight). CRPS is computed "
        "from the 320 score draws. `scoreDraws` are calibrated for folds with "
        "an applied earlier-block PIT block and uncalibrated for fold 1."
    )
    lines.append("")
    lines.append(
        "| Fold | Val eligible | Pinball weighted (23q) | Pinball weighted "
        "(tuning 5q) | CRPS weighted (score draws) | CRPS weighted (raw draws) | "
        "PIT mean (score draws) | Calibration |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---|")
    for result in fold_results:
        metrics = result["metrics"]
        cal = result["calibration"]
        lines.append(
            f"| {result['fold']} | {result['validation']['eligibleCases']:,} | "
            f"{fmt(metrics['rawQuantilePinball']['weightedMeanPinball23'])} | "
            f"{fmt(metrics['rawQuantilePinball']['weightedMeanPinballTuning5'])} | "
            f"{fmt(metrics['scoreDrawCrps']['weightedMean'])} | "
            f"{fmt(metrics['rawScoreDrawCrps']['weightedMean'])} | "
            f"{fmt(metrics['scoreDrawPitMean'])} | "
            f"{'earlier_block_pit' if cal.get('applied') else 'none (' + str(cal.get('fallbackReason')) + ')'} |"
        )
    if diagnostic_result is not None:
        d = diagnostic_result
        exc = d["excludedLeadOffsetTraining"]
        val = d["validation"]
        met = d["metrics"]
        cal = d["calibration"]
        lines.append("")
        lines.append("## Diagnostic block (already-inspected development)")
        lines.append("")
        lines.append(
            "**Label: already-inspected development diagnostic; NOT an "
            "untouched holdout.** Target-date window `2026-12-01..2026-12-15` "
            "(dataset split `reserved_diagnostic`), static fit cutoff strictly "
            "before the earliest validation origin "
            "`2026-11-24T12:00:00+00:00`. This block is kept in its own "
            "subdirectory and is not mixed into folds 1-6 OOF or used for "
            "folds 1-6 weight fitting. It supplies the additional development "
            "weeks required by the at-least-8-development-week protocol while "
            "remaining an already-inspected development diagnostic."
        )
        lines.append("")
        lines.append(
            "| Block | Internal fold | Legacy trainEnd | Static fit cutoff | "
            "Earliest val origin | Conservative target end | Effective train "
            "end | Train eligible | Excluded lead-offset input | Excluded "
            "lead-offset eligible | Val input | Val eligible |"
        )
        lines.append("|---|---:|---|---|---|---|---|---:|---:|---:|---:|---:|")
        lines.append(
            f"| diagnostic | {d['fold']} | {d['legacyTrainEnd']} | "
            f"`{d['staticFitCutoff']}` | "
            f"`{d['earliestValidationOrigin']}` | "
            f"{d['conservativeLabelTargetDateEnd']} | "
            f"{d['effectiveTrainingTargetDateEnd']} | "
            f"{d['training']['eligibleCaseCount']:,} | "
            f"{exc.get('inputCaseCount', 0):,} | "
            f"{exc.get('eligibleCaseCount', 0):,} | "
            f"{val['inputCases']:,} | {val['eligibleCases']:,} |"
        )
        lines.append("")
        lines.append(
            "| Block | Val eligible | Pinball weighted (23q) | Pinball "
            "weighted (tuning 5q) | CRPS weighted (score draws) | CRPS "
            "weighted (raw draws) | PIT mean (score draws) | Calibration |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        cal_text = (
            "earlier_block_pit"
            if cal.get("applied")
            else "none (" + str(cal.get("fallbackReason")) + ")"
        )
        lines.append(
            f"| diagnostic | {val['eligibleCases']:,} | "
            f"{fmt(met['rawQuantilePinball']['weightedMeanPinball23'])} | "
            f"{fmt(met['rawQuantilePinball']['weightedMeanPinballTuning5'])} | "
            f"{fmt(met['scoreDrawCrps']['weightedMean'])} | "
            f"{fmt(met['rawScoreDrawCrps']['weightedMean'])} | "
            f"{fmt(met['scoreDrawPitMean'])} | {cal_text} |"
        )
        lines.append("")
        if cal.get("applied"):
            lines.append(
                f"Diagnostic-block calibration source folds: "
                f"{cal.get('sourceFolds')}; through date "
                f"`{cal.get('throughDate')}`; included "
                f"{cal.get('sampleCaseCount'):,} cases / "
                f"{cal.get('distinctOutcomeCount'):,} outcomes; source target "
                f"range {cal.get('targetDateRange')}."
            )
            lines.append("")
        lines.append(
            f"Predictions: `diagnostic/predictions.npz` (sha256 "
            f"`{diagnostic_predictions_info['sha256']}`); artifact: "
            f"`{d['artifact']['directory']}/`; block manifest: "
            f"`{diagnostic_manifest_info['file']}` (sha256 "
            f"`{diagnostic_manifest_info['sha256']}`)."
        )
        lines.append("")
        lines.append("Diagnostic-block checks:")
        lines.append("")
        for key, value in diagnostic_checks.items():
            lines.append(f"- `{key}`: **{bool(value)}**")
    if diagnostic_failures:
        lines.append("")
        lines.append("### Diagnostic block failures")
        lines.append("")
        for failure in diagnostic_failures:
            lines.append(f"- stage `{failure['stage']}`: {failure['error']}")
    lines.append("")
    lines.append("## Calibration")
    lines.append("")
    lines.append(
        "Earlier-only PIT calibration was fitted from earlier-fold validation "
        "OOF records only, with source labels additionally restricted to "
        "`targetDate <= conservative cutoff date`. Calibration blocks are "
        "legacy-diagnostic: `diagnosticOnly=true`, "
        "`authoritativeFitEligible=false`, `evaluationOutcomesUsed=false`."
    )
    lines.append("")
    lines.append(
        "| Fold | Source folds | Through date | Included cases | Included "
        "outcomes | Source target range | Block sha256 |"
    )
    lines.append("|---:|---|---|---:|---:|---|---|")
    for result in fold_results:
        cal = result["calibration"]
        if cal.get("applied"):
            lines.append(
                f"| {result['fold']} | {cal.get('sourceFolds')} | "
                f"{cal.get('throughDate')} | {cal.get('sampleCaseCount'):,} | "
                f"{cal.get('distinctOutcomeCount'):,} | "
                f"{cal.get('targetDateRange')} | "
                f"`{cal.get('blockArtifactSha256')}` |"
            )
        else:
            lines.append(
                f"| {result['fold']} | — | — | — | — | — | none "
                f"({cal.get('fallbackReason')}) |"
            )
    lines.append("")
    lines.append("## Validation checks")
    lines.append("")
    for key, value in checks.items():
        lines.append(f"- `{key}`: **{bool(value)}**")
    lines.append("")
    lines.append(
        f"- Across completed folds: {int(len(case_ids)) if predictions_written else 0:,} "
        f"prediction rows, {distinct_case_count:,} distinct case IDs, "
        f"{duplicate_case_ids} duplicate case IDs; all scoreDraws shapes "
        f"`(N, {DRAW_COUNT})`, rawQuantiles `(N, {len(md.QUANTILE_GRID)})`, all "
        "finite."
    )
    lines.append("")
    lines.append("## Hashes")
    lines.append("")
    lines.append(
        f"- Script `implementation/scripts/eval_direct_oof_v2.py`: "
        f"`{code_hashes['script']['sha256']}`"
    )
    lines.append(
        f"- `ml_direct.py`: `{code_hashes['ml_direct.py']['sha256']}`"
    )
    lines.append(
        f"- `ml_features.py`: `{code_hashes['ml_features.py']['sha256']}`"
    )
    lines.append(
        f"- `tuning.json`: `{code_hashes['tuning.json']['sha256']}`"
    )
    lines.append(
        f"- Dataset `manifest.json`: "
        f"`{dataset_file_hashes['manifest.json']}`"
    )
    lines.append(
        f"- Dataset `features.npz`: `{dataset_file_hashes['features.npz']}`"
    )
    lines.append(
        f"- Dataset `cases.jsonl.gz`: `{dataset_file_hashes['cases.jsonl.gz']}`"
    )
    lines.append(
        f"- Dataset `outcomes.jsonl.gz`: "
        f"`{dataset_file_hashes['outcomes.jsonl.gz']}`"
    )
    if predictions_info:
        lines.append(
            f"- `predictions.npz`: `{predictions_info['sha256']}` "
            f"({predictions_info['bytes']:,} bytes)"
        )
    for result in fold_results:
        artifact_files = result["artifact"]["files"]
        lines.append(
            f"- Fold {result['fold']} artifact "
            f"`{result['artifact']['directory']}/artifact_manifest.json`: "
            f"`{artifact_files.get('artifact_manifest.json')}`"
        )
    if diagnostic_result is not None:
        lines.append(
            f"- Diagnostic block predictions `diagnostic/predictions.npz`: "
            f"`{diagnostic_predictions_info['sha256']}` "
            f"({diagnostic_predictions_info['bytes']:,} bytes)"
        )
        lines.append(
            f"- Diagnostic block artifact "
            f"`{diagnostic_result['artifact']['directory']}/artifact_manifest.json`: "
            f"`{diagnostic_result['artifact']['files'].get('artifact_manifest.json')}`"
        )
        lines.append(
            f"- Diagnostic block manifest `diagnostic/block_manifest.json`: "
            f"`{diagnostic_manifest_info['sha256']}`"
        )
        if diagnostic_result["calibration"].get("applied"):
            lines.append(
                f"- Diagnostic block calibration "
                f"`{diagnostic_result['calibration'].get('calibrationFile')}`: "
                f"`{diagnostic_result['calibration'].get('calibrationFileSha256')}`"
            )
    lines.append(
        f"- `manifest.json`: `{manifest_sha}`"
    )
    lines.append("")
    lines.append("## Timings")
    lines.append("")
    lines.append(
        "| Fold | Fit s | Save artifact s | Predict s | Calibration + calibrated "
        "draws s | Original run fold total s | Assembly fold total s |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for result in fold_results:
        timing = result["timings"]
        lines.append(
            f"| {result['fold']} | {fmt(timing['fitSeconds'], 2)} | "
            f"{fmt(timing['saveArtifactSeconds'], 2)} | "
            f"{fmt(timing['predictSeconds'], 2)} | "
            f"{fmt(timing['calibrationAndCalibratedDrawsSeconds'], 2)} | "
            f"{fmt(timing.get('originalRunFoldSeconds'), 2)} | "
            f"{fmt(timing['totalFoldSeconds'], 2)} |"
        )
    if diagnostic_result is not None:
        dtiming = diagnostic_result["timings"]
        lines.append(
            f"| diagnostic | {fmt(dtiming['fitSeconds'], 2)} | "
            f"{fmt(dtiming['saveArtifactSeconds'], 2)} | "
            f"{fmt(dtiming['predictSeconds'], 2)} | "
            f"{fmt(dtiming['calibrationAndCalibratedDrawsSeconds'], 2)} | "
            f"{fmt(dtiming.get('originalRunFoldSeconds'), 2)} | "
            f"{fmt(dtiming['totalFoldSeconds'], 2)} |"
        )
    lines.append("")
    if original_run_fold_sum is not None:
        lines.append(
            f"Final reseal/assembly wall time: **{total_seconds:.1f}s**. "
            f"Original full-fit fold-time sum: "
            f"**{original_run_fold_sum:.1f}s**."
        )
    else:
        lines.append(f"Total wall time: **{total_seconds:.1f}s**.")
    lines.append("")
    lines.append(
        "In reseal mode, `fitSeconds` and `saveArtifactSeconds` are not "
        "recorded for folds 1-6; original fold fit+export times are parsed "
        "from `run.log` and shown in the original-run column. Folds 1-6 "
        "assembly times cover validation/prediction/draw/metrics from saved "
        "artifacts only. The diagnostic row records its fit time when its "
        "artifact was not already present; its original-run column is the "
        "original diagnostic block total parsed from `diagnostic-run.log` "
        "when available."
    )
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    for limitation in manifest["limitations"]:
        lines.append(f"- {limitation}")
    lines.append("")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[direct-oof] wrote report {REPORT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
