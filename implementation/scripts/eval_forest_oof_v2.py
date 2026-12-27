#!/usr/bin/env python
"""Earlier-fold out-of-fold forest box-score predictions (DIAGNOSTIC ONLY).

Fits the legacy ``ForestDonorCandidate`` once per rolling fold on the current
feature diagnostic dataset ``data/eval/20261227/v2-diagnostic-full`` and
exports deterministic 320-draw complete box-line predictions for each fold's
targetDate validation window.

This dataset has no corrected per-case ``inputProvenance`` and is built from
current final database rows; it is retrospective diagnostic material only.
Nothing produced here authorizes activation or counts as release evidence.

Point-in-time fold rule used here (A01b/A08 style):

* validation cases are exactly the fold's targetDate validation window;
* the static fit cutoff is one microsecond before the earliest ORIGIN among
  those validation cases;
* training cases and labels are limited to targetDate <= the UTC date before
  the cutoff (conservative label availability), and every training origin must
  be strictly before the cutoff;
* the legacy fold ``trainEnd`` is recorded for comparison but is NOT the fit
  cutoff.

The frozen hyperparameters are declared below and were not tuned. Folds 5/6
are never used to select settings for any fold.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse
import gzip
import hashlib
import json
import shutil
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fantasy_projections import ml_ensemble as me
from fantasy_projections import ml_features as mf
from fantasy_projections import ml_forest as ff
from fantasy_projections import ml_replay as mr
from fantasy_projections import model as model_module
from fantasy_projections import replay_origin as replay
from fantasy_projections import scoring_line as sl

DEFAULT_DATASET = ROOT / "data/eval/20261227/v2-diagnostic-full"
DEFAULT_OUTPUT = ROOT / "data/eval/20261227/forest-oof"
DRAW_COUNT = 320

# Predeclared, frozen BEFORE any fold was fitted. No tuning was performed.
FROZEN_CONFIG = {
    "nEstimators": 200,
    "maxDepth": 10,
    "minSamplesLeaf": 40,
    "maxFeatures": 0.75,
    "randomState": 20261220,
    "nJobs": 2,
}
BRIER_THRESHOLDS = (10.6, 16.5, 19.95, 22.35)

EVIDENCE_KIND = "diagnostic_retrospective_non_authoritative"

# Separate already-inspected development diagnostic block requested by the
# protocol. The pseudo fold id 0 exists only because the legacy export helper
# requires an integer fold key; this block is NOT one of the OOF folds 1-6.
DIAGNOSTIC_BLOCK = {
    "blockId": "diagnostic",
    "split": "reserved_diagnostic",
    "fold": 0,
    "trainEnd": "2026-11-30",  # naive pre-window comparison cutoff only
    "validationStart": "2026-12-01",
    "validationEnd": "2026-12-15",
    "expectedEarliestValidationOrigin": "2026-11-24T12:00:00+00:00",
    "expectedStaticFitCutoff": "2026-11-24T11:59:59.999999+00:00",
    "expectedTrainingMaxTargetDate": "2026-11-23",
}


def _utc_now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_info(path):
    path = Path(path)
    return {"bytes": int(path.stat().st_size), "sha256": _sha256_file(path)}


def _json_safe(value):
    return ff._json_safe(value)


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(value), indent=2, sort_keys=True,
                      allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def _canonical_sha256(value):
    return mr.canonical_sha256(_json_safe(value))


def _parse_folds(text):
    folds = []
    for token in str(text).split(","):
        token = token.strip()
        if not token:
            continue
        folds.append(int(token))
    if not folds:
        raise ValueError("at least one fold is required")
    if len(set(folds)) != len(folds):
        raise ValueError("duplicate folds requested")
    return sorted(folds)


def _read_jsonl_gz(path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _fit_candidate(config):
    """Legacy candidate constructor with the frozen hyperparameters."""
    return ff.ForestDonorCandidate(
        max_depth=int(config["maxDepth"]),
        min_samples_leaf=int(config["minSamplesLeaf"]),
        n_estimators=int(config["nEstimators"]),
        max_features=float(config["maxFeatures"]),
        random_state=int(config["randomState"]),
        n_jobs=int(config["nJobs"]),
    )


class _MetricAccumulator:
    """Weighted simple metrics over exported primary score draws."""

    def __init__(self):
        self.cases = 0
        self.weight_sum = 0.0
        self.sums = defaultdict(float)
        self.brier = {threshold: 0.0 for threshold in BRIER_THRESHOLDS}
        self.brier_weight = {threshold: 0.0 for threshold in BRIER_THRESHOLDS}
        self.outcomes = set()
        self.folds = set()

    def add(self, fold, metrics, actual, weight, outcome_id):
        weight = float(weight)
        self.cases += 1
        self.folds.add(int(fold))
        self.outcomes.add(str(outcome_id))
        self.weight_sum += weight
        for key in ("crps", "medianMae", "coverage50", "coverage80",
                    "width50", "width80", "pinballLower10",
                    "pinballUpper90", "pinballMedian"):
            value = metrics.get(key)
            if value is not None:
                self.sums[key] += weight * float(value)
        probabilities = metrics.get("strictBeatProbabilities") or {}
        for threshold in BRIER_THRESHOLDS:
            probability = probabilities.get(threshold)
            if probability is None:
                continue
            outcome = 1.0 if float(actual) > threshold else 0.0
            self.brier[threshold] += weight * float((probability - outcome) ** 2)
            self.brier_weight[threshold] += weight

    def summary(self):
        if self.weight_sum <= 0:
            return {"cases": self.cases, "distinctOutcomes": len(self.outcomes),
                    "weightSum": self.weight_sum, "metrics": None,
                    "strictBeatBrierByThreshold": {},
                    "folds": sorted(self.folds)}
        return {
            "cases": self.cases,
            "distinctOutcomes": len(self.outcomes),
            "weightSum": float(self.weight_sum),
            "metrics": {key: float(value / self.weight_sum)
                        for key, value in sorted(self.sums.items())},
            "strictBeatBrierByThreshold": {
                str(threshold): (
                    float(self.brier[threshold] / self.brier_weight[threshold])
                    if self.brier_weight[threshold] > 0 else None)
                for threshold in BRIER_THRESHOLDS
            },
            "brierWeightSumByThreshold": {
                str(threshold): float(self.brier_weight[threshold])
                for threshold in BRIER_THRESHOLDS
            },
            "folds": sorted(self.folds),
        }


def _prepare_fold(fold, cases, outcomes):
    """Validate cutoff/leakage rules and return all per-fold inputs."""
    spec = ff._fold_spec_for(fold)
    validation_start = str(spec["validationStart"])[:10]
    validation_end = str(spec["validationEnd"])[:10]
    legacy_train_end = str(spec["trainEnd"])[:10]
    val_cases = ff._sort_cases_shared(
        ff._cases_in_date_range(cases, validation_start, validation_end))
    if not val_cases:
        raise RuntimeError(f"fold {fold}: no validation cases in window")

    origins = [
        replay.canonical_origin(case.get("origin"),
                                context=f"fold {fold} validation origin")
        for case in val_cases
    ]
    origin_times = [replay.parse_timestamp(item) for item in origins]
    earliest_origin = min(origins, key=replay.parse_timestamp)
    earliest_dt = min(origin_times)
    static_cutoff_dt = earliest_dt - timedelta(microseconds=1)
    static_cutoff = static_cutoff_dt.isoformat()
    # Conservative label availability: a game on cutoff UTC date is not final
    # before the cutoff instant, so only strictly earlier targetDates are used.
    training_max_date = (
        static_cutoff_dt.date() - timedelta(days=1)).isoformat()

    legacy_train_cases = ff._cases_in_date_range(
        cases, mf.SPLIT_TRAINING[0], legacy_train_end)
    legacy_train_outcomes = ff._training_outcomes_for_cases(
        legacy_train_cases, outcomes)

    candidate_train_cases = ff._cases_in_date_range(
        cases, mf.SPLIT_TRAINING[0], training_max_date)
    train_cases = []
    origin_filtered = 0
    for case in candidate_train_cases:
        origin = replay.canonical_origin(
            case.get("origin"), context=f"fold {fold} training origin")
        if replay.parse_timestamp(origin) < static_cutoff_dt:
            train_cases.append(case)
        else:
            origin_filtered += 1
    train_outcomes = ff._training_outcomes_for_cases(train_cases, outcomes)

    removed_origin_after_cutoff = 0
    for case in legacy_train_cases:
        origin = replay.canonical_origin(
            case.get("origin"), context=f"fold {fold} legacy training origin")
        if replay.parse_timestamp(origin) >= static_cutoff_dt:
            removed_origin_after_cutoff += 1

    train_target_dates = sorted(
        {str(case.get("targetDate", ""))[:10] for case in train_cases})
    train_outcome_dates = sorted(
        {str(outcome.get("targetDate", ""))[:10]
         for outcome in train_outcomes.values()})
    val_target_dates = sorted(
        {str(case.get("targetDate", ""))[:10] for case in val_cases})
    train_case_ids = {str(case.get("caseId")) for case in train_cases}
    val_case_ids = {str(case.get("caseId")) for case in val_cases}
    train_outcome_ids = set(train_outcomes)
    val_outcome_ids = {str(case.get("outcomeId")) for case in val_cases}

    checks = {
        "staticFitCutoffStrictlyBeforeEarliestValidationOrigin":
            static_cutoff_dt < earliest_dt,
        "allValidationOriginsStrictlyAfterStaticCutoff":
            all(time > static_cutoff_dt for time in origin_times),
        "allTrainingCaseOriginsStrictlyBeforeStaticCutoff":
            origin_filtered == 0 and all(
                replay.parse_timestamp(replay.canonical_origin(
                    case.get("origin"),
                    context=f"fold {fold} training origin")) < static_cutoff_dt
                for case in train_cases),
        "allTrainingCaseTargetDatesOnOrBeforeConservativeMax":
            bool(train_target_dates)
            and train_target_dates[-1] <= training_max_date,
        "allTrainingOutcomeTargetDatesOnOrBeforeConservativeMax":
            bool(train_outcome_dates)
            and train_outcome_dates[-1] <= training_max_date,
        "validationTargetDatesWithinWindow":
            bool(val_target_dates)
            and val_target_dates[0] >= validation_start
            and val_target_dates[-1] <= validation_end,
        "legacyTrainEndStrictlyBeforeValidationStart":
            legacy_train_end < validation_start,
        "noCaseIdOverlapTrainingValidation":
            not (train_case_ids & val_case_ids),
        "noOutcomeIdOverlapTrainingValidation":
            not (train_outcome_ids & val_outcome_ids),
        "trainingCasesPresent": bool(train_cases),
    }
    if not all(checks.values()):
        failed = sorted(key for key, value in checks.items() if not value)
        raise RuntimeError(
            f"fold {fold}: cutoff/leakage validation failed: {failed}")

    return {
        "spec": spec,
        "validation_start": validation_start,
        "validation_end": validation_end,
        "legacy_train_end": legacy_train_end,
        "earliest_origin": earliest_origin,
        "static_cutoff": static_cutoff,
        "static_cutoff_dt": static_cutoff_dt,
        "training_max_date": training_max_date,
        "val_cases": val_cases,
        "train_cases": train_cases,
        "train_outcomes": train_outcomes,
        "legacy_train_case_count": len(legacy_train_cases),
        "legacy_train_outcome_count": len(legacy_train_outcomes),
        "removed_origin_after_cutoff": removed_origin_after_cutoff,
        "origin_filtered": origin_filtered,
        "train_target_dates": train_target_dates,
        "train_outcome_dates": train_outcome_dates,
        "val_target_dates": val_target_dates,
        "val_outcome_ids": val_outcome_ids,
        "checks": checks,
    }


def _load_or_fit(fold, prepared, output_dir, *, reuse_artifacts,
                 artifact_name=None):
    artifact_path = (output_dir / "artifacts"
                     / (artifact_name or f"fold{fold}"))
    candidate = None
    reused = False
    if reuse_artifacts and (artifact_path / "artifact_manifest.json").exists():
        try:
            loaded = _fit_candidate(FROZEN_CONFIG).load(
                artifact_path, read_only=True)
            if (ff._normalize_config(loaded.config)
                    == ff._normalize_config(FROZEN_CONFIG)
                    and str(loaded.training_cutoff)
                    == prepared["static_cutoff"]):
                candidate = loaded
                reused = True
        except Exception:
            candidate = None
    fit_seconds = 0.0
    if candidate is None:
        candidate = _fit_candidate(FROZEN_CONFIG)
        fit_start = time.perf_counter()
        candidate.fit(
            prepared["train_cases"],
            prepared["train_outcomes"],
            training_cutoff=prepared["static_cutoff"],
            enforce_origin_before_cutoff=True,
        )
        fit_seconds = float(time.perf_counter() - fit_start)
        artifact_path.mkdir(parents=True, exist_ok=True)
        candidate.save(artifact_path)
    artifact_info = ff._artifact_info(artifact_path)
    return candidate, artifact_info, reused, fit_seconds


def _export_one_fold(fold, candidate, artifact_info, val_cases, outcomes,
                     output_dir, draw_count, *, export_name=None):
    export_dir = output_dir / "exports" / (export_name or f"fold{fold}")
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    summary = ff.export_development_fold_lines(
        {int(fold): candidate},
        {int(fold): val_cases},
        outcomes,
        output_dir=export_dir,
        draw_count=int(draw_count),
        artifact_info={f"fold{fold}": artifact_info},
    )
    elapsed = float(time.perf_counter() - started)
    verification = ff.verify_development_export(export_dir)
    return {
        "directory": str(export_dir.relative_to(output_dir)),
        "summary": summary,
        "verification": verification,
        "elapsedSeconds": elapsed,
    }


def _read_export_dir(export_dir):
    export_dir = Path(export_dir)
    with np.load(export_dir / "development_lines.npz",
                 allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    metadata = _read_jsonl_gz(export_dir / "cases.jsonl.gz")
    if len(metadata) != int(arrays["drawLineIndex"].shape[0]):
        raise RuntimeError(
            f"{export_dir}: metadata rows do not match draw rows")
    return arrays, metadata


def _combine_exports(successful_folds, output_dir, draw_count, *,
                     export_names=None):
    """Combine per-fold compact exports into one reconstructible package."""
    export_names = dict(export_names or {})
    line_keys = {}
    line_rows = []
    line_minutes = []
    line_discipline = []
    fold_line_mappings = {}
    draw_line_index_chunks = []
    row_fold_chunks = []
    row_seed_chunks = []
    row_weight_chunks = []
    row_played_chunks = []
    row_override_chunks = []
    metadata_rows = []

    for fold in sorted(successful_folds):
        export_dir = (output_dir / "exports"
                      / (export_names.get(int(fold)) or f"fold{fold}"))
        arrays, metadata = _read_export_dir(export_dir)
        line_table = np.asarray(arrays["lineTable"])
        minutes_array = np.asarray(arrays["lineMinutes"], dtype=np.float64)
        discipline_array = np.asarray(
            arrays["lineDisciplineVerified"], dtype=np.int8)
        mapping = np.empty((line_table.shape[0],), dtype=np.int64)
        for line_index in range(line_table.shape[0]):
            key = (
                tuple(int(value) for value in line_table[line_index]),
                float(minutes_array[line_index]),
                int(discipline_array[line_index]),
            )
            new_index = line_keys.get(key)
            if new_index is None:
                new_index = len(line_rows)
                line_keys[key] = new_index
                line_rows.append(key[0])
                line_minutes.append(key[1])
                line_discipline.append(key[2])
            mapping[line_index] = new_index
        fold_line_mappings[int(fold)] = mapping
        old_indices = np.asarray(arrays["drawLineIndex"], dtype=np.int64)
        new_indices = mapping[old_indices]
        draw_line_index_chunks.append(new_indices)
        row_fold_chunks.append(np.full((new_indices.shape[0],), int(fold),
                                       dtype=np.uint8))
        row_seed_chunks.append(np.asarray(arrays["rowSeed"], dtype=np.uint64))
        row_weight_chunks.append(
            np.asarray(arrays["rowCaseWeight"], dtype=np.float32))
        row_played_chunks.append(
            np.asarray(arrays["rowPlayedVerified"], dtype=np.uint8))
        row_override_chunks.append(
            np.asarray(arrays["rowOverrideApplied"], dtype=np.uint8))
        for row_index, item in enumerate(metadata):
            if int(item["rowIndex"]) != row_index:
                raise RuntimeError(
                    f"fold {fold}: export rowIndex is not sequential")
            if int(item["fold"]) != int(fold):
                raise RuntimeError(f"fold {fold}: export row fold mismatch")
            metadata_rows.append(item)

    if not metadata_rows:
        raise RuntimeError("no exported case rows to combine")

    line_table = np.asarray(line_rows, dtype=np.int16)
    if line_table.size and int(line_table.max()) > 32767:
        line_table = np.asarray(line_rows, dtype=np.int32)
    line_table = line_table.reshape((len(line_rows), len(model_module.COUNTS)))
    line_minutes_array = np.asarray(line_minutes, dtype=np.float64)
    line_discipline_array = np.asarray(line_discipline, dtype=np.int8)
    line_box_arrays = {
        field: line_table[:, column]
        for column, field in enumerate(model_module.COUNTS)
    }
    line_scores_primary = sl.score_box_arrays(
        line_box_arrays, dict(mr.PRIMARY_WEIGHTS),
        minutes=line_minutes_array, context="combined predictions primary")
    line_scores_alternate = sl.score_box_arrays(
        line_box_arrays, dict(mr.ALTERNATE_WEIGHTS),
        minutes=line_minutes_array, context="combined predictions alternate")
    line_scores_minute = sl.score_box_arrays(
        line_box_arrays, dict(mr.MINUTE_WEIGHTS),
        minutes=line_minutes_array, context="combined predictions minute")
    draw_line_index = np.concatenate(draw_line_index_chunks, axis=0)
    if int(draw_line_index.max(initial=0)) >= line_table.shape[0]:
        raise RuntimeError("combined draw index out of line table bounds")
    if line_table.shape[0] <= 65535:
        draw_index_dtype = np.uint16
    else:
        draw_index_dtype = np.uint32
    draw_line_index = draw_line_index.astype(draw_index_dtype)
    if draw_line_index.shape[1] != int(draw_count):
        raise RuntimeError("combined draw count mismatch")

    # Verify every per-fold stored line score against the recomputed global
    # table (exactness of compact per-fold exports after remapping).
    max_score_diffs = {}
    for fold in sorted(successful_folds):
        export_dir = (output_dir / "exports"
                      / (export_names.get(int(fold)) or f"fold{fold}"))
        arrays, _ = _read_export_dir(export_dir)
        mapping = fold_line_mappings[int(fold)]
        diffs = {}
        for label, stored_key, global_scores in (
                ("primary", "lineScoresPrimary", line_scores_primary),
                ("alternate", "lineScoresAlternate", line_scores_alternate),
                ("minute", "lineScoresMinute", line_scores_minute)):
            stored = np.asarray(arrays[stored_key], dtype=np.float64)
            diff = float(np.max(np.abs(global_scores[mapping] - stored))) \
                if len(stored) else 0.0
            if diff > 1e-9:
                raise RuntimeError(
                    f"fold {fold}: {label} score mismatch after remap: {diff}")
            diffs[label] = diff
        max_score_diffs[str(fold)] = diffs

    column = lambda name: np.asarray(
        [str(item.get(name)) for item in metadata_rows], dtype=str)
    return {
        "metadata": metadata_rows,
        "drawLineIndex": draw_line_index,
        "rowFold": np.concatenate(row_fold_chunks, axis=0),
        "rowSeed": np.concatenate(row_seed_chunks, axis=0),
        "rowCaseWeight": np.concatenate(row_weight_chunks, axis=0),
        "rowPlayedVerified": np.concatenate(row_played_chunks, axis=0),
        "rowOverrideApplied": np.concatenate(row_override_chunks, axis=0),
        "lineTable": line_table,
        "lineMinutes": line_minutes_array,
        "lineDisciplineVerified": line_discipline_array,
        "lineScoresPrimary": line_scores_primary,
        "lineScoresAlternate": line_scores_alternate,
        "lineScoresMinute": line_scores_minute,
        "caseIds": column("caseId"),
        "outcomeIds": column("outcomeId"),
        "targetDates": column("targetDate"),
        "origins": column("origin"),
        "playerIds": column("playerId"),
        "gameIds": column("gameId"),
        "fitIds": column("fitId"),
        "trainingCutoffs": column("trainingCutoff"),
        "maxScoreDiffsAfterRemap": max_score_diffs,
    }


def _compute_metrics(combined, outcomes):
    draw_scores = combined["lineScoresPrimary"][combined["drawLineIndex"]]
    weighted = {fold: _MetricAccumulator() for fold in
                sorted({int(value) for value in combined["rowFold"]})}
    unweighted = {fold: _MetricAccumulator() for fold in weighted}
    pooled_weighted = _MetricAccumulator()
    pooled_unweighted = _MetricAccumulator()
    scored_rows = 0
    skipped_played_rows = 0
    for row_index, item in enumerate(combined["metadata"]):
        if not int(combined["rowPlayedVerified"][row_index]):
            continue
        outcome = outcomes.get(str(item.get("outcomeId")))
        if outcome is None:
            skipped_played_rows += 1
            continue
        actual = ff._safe_score_outcome(outcome, dict(mr.PRIMARY_WEIGHTS))
        if actual is None:
            skipped_played_rows += 1
            continue
        fold = int(combined["rowFold"][row_index])
        metric = mr.case_score_metrics(
            draw_scores[row_index], actual, BRIER_THRESHOLDS)
        weight = float(combined["rowCaseWeight"][row_index])
        weighted[fold].add(fold, metric, actual, weight, item["outcomeId"])
        unweighted[fold].add(fold, metric, actual, 1.0, item["outcomeId"])
        pooled_weighted.add(fold, metric, actual, weight, item["outcomeId"])
        pooled_unweighted.add(fold, metric, actual, 1.0, item["outcomeId"])
        scored_rows += 1
    return {
        "scoredRows": scored_rows,
        "skippedPlayedRows": skipped_played_rows,
        "perFold": {
            str(fold): {
                "fold": fold,
                "primaryWeighted": weighted[fold].summary(),
                "primaryUnweighted": unweighted[fold].summary(),
            } for fold in sorted(weighted)
        },
        "pooled": {
            "primaryWeighted": pooled_weighted.summary(),
            "primaryUnweighted": pooled_unweighted.summary(),
        },
    }


def _verify_manifest_canonical(manifest):
    recorded = manifest.get("manifestSha256")
    unsigned = {key: value for key, value in manifest.items()
                if key != "manifestSha256"}
    if recorded != _canonical_sha256(unsigned):
        raise ValueError("existing manifest canonical hash mismatch")


def _run_diagnostic_only(args):
    """Add the separate already-inspected reserved_diagnostic block.

    Existing folds 1-6 artifacts and exports are not refitted or rewritten;
    the diagnostic block is kept in separate prediction/metrics files and is
    never added to folds 1-6 OOF pooling or weight fitting.
    """
    started = time.perf_counter()
    dataset_dir = Path(args.dataset).resolve()
    output_dir = Path(args.output_dir).resolve()
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(
            "existing folds 1-6 manifest.json is required for "
            "--diagnostic-only")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _verify_manifest_canonical(manifest)
    if str(manifest.get("evidenceStatus", {}).get("evidenceKind")) != \
            EVIDENCE_KIND:
        raise RuntimeError("existing manifest evidenceKind mismatch")
    if not (output_dir / "predictions.npz").exists():
        raise RuntimeError("existing folds 1-6 predictions.npz is required")
    for name, info in (manifest.get("dataset", {}).get("files") or {}).items():
        current = _file_info(dataset_dir / name)
        if current != info:
            raise RuntimeError(
                f"dataset file changed vs existing manifest: {name}")

    load_started = time.perf_counter()
    data = ff.load_compact_dataset(str(dataset_dir))
    load_seconds = float(time.perf_counter() - load_started)
    cases = data["cases"]
    outcomes = data["outcomes"]
    print(f"[{_utc_now_iso()}] loaded dataset in {load_seconds:.1f}s",
          flush=True)

    spec = dict(DIAGNOSTIC_BLOCK)
    prepared = _prepare_fold(spec, cases, outcomes)
    expected_origin = replay.parse_timestamp(
        DIAGNOSTIC_BLOCK["expectedEarliestValidationOrigin"])
    expected_cutoff = replay.parse_timestamp(
        DIAGNOSTIC_BLOCK["expectedStaticFitCutoff"])
    if replay.parse_timestamp(prepared["earliest_origin"]) != expected_origin:
        raise RuntimeError(
            "diagnostic earliest validation origin mismatch: "
            f"{prepared['earliest_origin']}")
    if prepared["static_cutoff_dt"] != expected_cutoff:
        raise RuntimeError(
            f"diagnostic static cutoff mismatch: {prepared['static_cutoff']}")
    if prepared["training_max_date"] != \
            DIAGNOSTIC_BLOCK["expectedTrainingMaxTargetDate"]:
        raise RuntimeError(
            "diagnostic training max targetDate mismatch: "
            f"{prepared['training_max_date']}")
    bad_splits = sorted({
        str(case.get("split")) for case in prepared["val_cases"]
        if str(case.get("split")) != DIAGNOSTIC_BLOCK["split"]})
    if bad_splits:
        raise RuntimeError(
            f"diagnostic validation cases outside reserved_diagnostic "
            f"split: {bad_splits}")

    print(f"[{_utc_now_iso()}] diagnostic block: static cutoff "
          f"{prepared['static_cutoff']} earliest origin "
          f"{prepared['earliest_origin']} train <= "
          f"{prepared['training_max_date']}", flush=True)
    candidate, artifact_info, reused, fit_seconds = _load_or_fit(
        0, prepared, output_dir, reuse_artifacts=True,
        artifact_name="diagnostic")
    print(f"[{_utc_now_iso()}] diagnostic fit done in {fit_seconds:.1f}s "
          f"(reused={reused})", flush=True)
    export_info = _export_one_fold(
        0, candidate, artifact_info, prepared["val_cases"], outcomes,
        output_dir, int(args.draw_count), export_name="diagnostic")
    print(f"[{_utc_now_iso()}] diagnostic export "
          f"{export_info['elapsedSeconds']:.1f}s "
          f"lines={export_info['summary']['lineCount']}", flush=True)

    combined = _combine_exports(
        [0], output_dir, int(args.draw_count),
        export_names={0: "diagnostic"})
    score_draws = combined["lineScoresPrimary"][
        combined["drawLineIndex"]].astype(np.float64)
    minutes_draws = combined["lineMinutes"][
        combined["drawLineIndex"]].astype(np.float64)
    predictions_path = output_dir / "predictions_diagnostic.npz"
    np.savez_compressed(
        predictions_path,
        blockIds=np.asarray(
            ["reserved_diagnostic"] * int(combined["caseIds"].shape[0]),
            dtype=str),
        caseIds=combined["caseIds"],
        outcomeIds=combined["outcomeIds"],
        targetDates=combined["targetDates"],
        origins=combined["origins"],
        playerIds=combined["playerIds"],
        gameIds=combined["gameIds"],
        seeds=combined["rowSeed"],
        caseWeights=combined["rowCaseWeight"],
        playedVerified=combined["rowPlayedVerified"],
        overrideApplied=combined["rowOverrideApplied"],
        fitIds=combined["fitIds"],
        trainingCutoffs=combined["trainingCutoffs"],
        scoreDraws=score_draws,
        minutesDraws=minutes_draws,
        boxLineIndex=combined["drawLineIndex"],
        lineTable=combined["lineTable"],
        lineMinutes=combined["lineMinutes"],
        lineDisciplineVerified=combined["lineDisciplineVerified"],
        lineScoresPrimary=combined["lineScoresPrimary"],
        lineScoresAlternate=combined["lineScoresAlternate"],
        lineScoresMinute=combined["lineScoresMinute"],
    )

    n_rows = int(combined["caseIds"].shape[0])
    row_case_ids = [str(item) for item in combined["caseIds"]]
    expected_case_ids = {
        str(case["caseId"]) for case in prepared["val_cases"]}
    origin_times = [
        replay.parse_timestamp(
            replay.canonical_origin(origin, context="diagnostic row origin"))
        for origin in combined["origins"]
    ]
    checks = {
        "caseCount": n_rows,
        "uniqueCaseIdCount": len(set(row_case_ids)),
        "noDuplicateCaseIds": len(set(row_case_ids)) == n_rows,
        "matchesValidationWindowCaseIds":
            set(row_case_ids) == expected_case_ids,
        "alignedLengths": (
            n_rows == int(combined["outcomeIds"].shape[0])
            == int(combined["targetDates"].shape[0])
            == int(combined["rowSeed"].shape[0])
            == int(score_draws.shape[0])
            == int(minutes_draws.shape[0])
            == int(combined["drawLineIndex"].shape[0])),
        "drawShape": list(score_draws.shape),
        "finiteScoreDraws": bool(np.all(np.isfinite(score_draws))),
        "finiteMinutesDraws": bool(np.all(np.isfinite(minutes_draws))),
        "finiteLineTable": bool(np.all(np.isfinite(combined["lineTable"]))),
        "finiteLineMinutes": bool(
            np.all(np.isfinite(combined["lineMinutes"]))),
        "drawLineIndexWithinTable": bool(
            int(combined["drawLineIndex"].max(initial=0))
            < int(combined["lineTable"].shape[0])),
        "scoreDrawsReconstructFromLineTable": bool(
            np.array_equal(
                score_draws,
                combined["lineScoresPrimary"][
                    combined["drawLineIndex"]])),
        "minutesDrawsReconstructFromLineTable": bool(
            np.array_equal(
                minutes_draws,
                combined["lineMinutes"][
                    combined["drawLineIndex"]])),
        "allRowOriginsStrictlyAfterStaticCutoff": bool(all(
            value > prepared["static_cutoff_dt"] for value in origin_times)),
        "allRowsUseStaticCutoff": bool(all(
            str(item.get("trainingCutoff")) == prepared["static_cutoff"]
            for item in combined["metadata"])),
        "allTargetDatesWithinBlock": bool(all(
            prepared["validation_start"]
            <= str(item.get("targetDate", ""))[:10]
            <= prepared["validation_end"]
            for item in combined["metadata"])),
        "allRowsUseDiagnosticFitId": bool(all(
            str(item.get("fitId")) == str(candidate.fit_id)
            for item in combined["metadata"])),
    }
    if not all(value for value in checks.values()
               if isinstance(value, bool)):
        raise RuntimeError(
            "diagnostic predictions validation failed: "
            + ", ".join(key for key, value in checks.items()
                        if isinstance(value, bool) and not value))

    metrics = _compute_metrics(combined, outcomes)
    block_metrics = metrics["perFold"]["0"]
    weighted = dict(block_metrics["primaryWeighted"])
    unweighted = dict(block_metrics["primaryUnweighted"])
    weighted.pop("folds", None)
    unweighted.pop("folds", None)
    metrics_payload = {
        "evidenceKind": EVIDENCE_KIND,
        "diagnosticOnly": True,
        "nonAuthoritative": True,
        "activationAllowed": False,
        "releaseEvidence": False,
        "blockId": "diagnostic",
        "split": DIAGNOSTIC_BLOCK["split"],
        "alreadyInspectedDevelopmentDiagnostic": True,
        "untouched": False,
        "label": (
            "Already-inspected development diagnostic (reserved_diagnostic "
            "2026-12-01..2026-12-15), not untouched/holdout; excluded from "
            "folds 1-6 OOF pooling and weight fitting."),
        "scoring": {
            "label": "primary",
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "weights": dict(mr.PRIMARY_WEIGHTS),
        },
        "brierThresholds": list(BRIER_THRESHOLDS),
        "metricDefinition": (
            "Weighted mean over playedVerified rows with scorable outcome; "
            "weights are exported caseWeight (1/origins). CRPS and interval "
            "coverage from 320 primary score draws; threshold Brier is "
            "(strictBeatProbability - 1[actual > threshold])^2."),
        "primaryWeighted": weighted,
        "primaryUnweighted": unweighted,
        "scoredRows": metrics["scoredRows"],
        "skippedPlayedRows": metrics["skippedPlayedRows"],
    }
    metrics_path = output_dir / "metrics_diagnostic.json"
    _write_json(metrics_path, metrics_payload)

    partition = dict(candidate.fit_summary.get("partition") or {})
    fit_info = {
        "fitId": candidate.fit_id,
        "trainingCutoff": str(candidate.training_cutoff),
        "config": dict(candidate.config),
        "partition": partition,
        "poolOutcomeCount": int(candidate.pool_count),
        "rawPoolInvalidReasons": candidate.fit_summary.get(
            "rawPoolInvalidReasons"),
        "fitManifestSha256": candidate.fit_summary.get("fitManifestSha256"),
        "sourceVersions": candidate.fit_summary.get("sourceVersions"),
        "artifact": artifact_info,
    }
    export_summary = export_info["summary"]
    verification = export_info["verification"]
    new_files = {
        "predictions_diagnostic.npz": _file_info(predictions_path),
        "metrics_diagnostic.json": _file_info(metrics_path),
    }
    for child in sorted((output_dir / "exports" / "diagnostic").iterdir()):
        if child.is_file():
            new_files[f"exports/diagnostic/{child.name}"] = _file_info(child)
    for child in sorted((output_dir / "artifacts" / "diagnostic").iterdir()):
        if child.is_file():
            new_files[f"artifacts/diagnostic/{child.name}"] = _file_info(child)

    block_entry = {
        "blockId": "diagnostic",
        "split": DIAGNOSTIC_BLOCK["split"],
        "status": (
            "already-inspected development diagnostic; not untouched or "
            "holdout"),
        "alreadyInspected": True,
        "untouched": False,
        "excludedFromOofWeightFitting": True,
        "notIncludedInPredictionsNpz": True,
        "pseudoExportFoldId": 0,
        "pseudoFoldIdNote": (
            "Legacy export helper requires an integer fold key; 0 is a "
            "diagnostic sentinel and is not one of the OOF folds 1-6."),
        "validationStart": prepared["validation_start"],
        "validationEnd": prepared["validation_end"],
        "legacyComparisonTrainEnd": prepared["legacy_train_end"],
        "earliestValidationOrigin": prepared["earliest_origin"],
        "staticFitCutoff": prepared["static_cutoff"],
        "trainingMaxTargetDate": prepared["training_max_date"],
        "validationCaseCount": len(prepared["val_cases"]),
        "validationOutcomeCount": len(prepared["val_outcome_ids"]),
        "legacyTrainCaseCount": prepared["legacy_train_case_count"],
        "legacyTrainOutcomeCount": prepared["legacy_train_outcome_count"],
        "staticTrainCaseCount": len(prepared["train_cases"]),
        "staticTrainOutcomeCount": len(prepared["train_outcomes"]),
        "removedTrainingCaseCount": (
            prepared["legacy_train_case_count"]
            - len(prepared["train_cases"])),
        "removedTrainingOutcomeCount": (
            prepared["legacy_train_outcome_count"]
            - len(prepared["train_outcomes"])),
        "legacyTrainingCasesWithOriginAtOrAfterStaticCutoff":
            prepared["removed_origin_after_cutoff"],
        "trainingCasesExcludedByOriginFilter":
            prepared["origin_filtered"],
        "config": dict(FROZEN_CONFIG),
        "fit": fit_info,
        "artifactReused": bool(reused),
        "fitSeconds": fit_seconds,
        "checks": prepared["checks"],
        "validatedPredictionsChecks": checks,
        "artifact": artifact_info,
        "export": export_info,
        "coverage": {
            "validationCaseCount": len(prepared["val_cases"]),
            "exportedCaseCount": export_summary["caseCount"],
            "validationOutcomeCount": len(prepared["val_outcome_ids"]),
            "lineCount": export_summary["lineCount"],
            "drawCount": export_summary["drawCount"],
            "overrideAppliedRows": export_summary["overrideAppliedRows"],
            "verified": verification.get("verified"),
            "exportManifestSha256": export_summary.get("manifestSha256"),
            "exportManifestFileSha256": export_summary.get(
                "manifestFileSha256"),
        },
        "predictionsFile": "predictions_diagnostic.npz",
        "metricsFile": "metrics_diagnostic.json",
        "metrics": {
            "primaryWeighted": weighted,
            "primaryUnweighted": unweighted,
            "scoredRows": metrics["scoredRows"],
            "skippedPlayedRows": metrics["skippedPlayedRows"],
        },
        "scoring": {
            "label": "primary",
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "weights": dict(mr.PRIMARY_WEIGHTS),
        },
        "brierThresholds": list(BRIER_THRESHOLDS),
    }

    files = dict(manifest.get("files") or {})
    files.update(new_files)
    manifest["files"] = files
    manifest["diagnosticBlock"] = block_entry
    predictions_info = dict(manifest.get("predictions") or {})
    predictions_info["separateDiagnosticBlockFile"] = \
        "predictions_diagnostic.npz"
    manifest["predictions"] = predictions_info
    limitations = list(manifest.get("limitations") or [])
    diagnostic_limitation = (
        "Separate diagnostic block (targetDate 2026-12-01..2026-12-15, "
        "reserved_diagnostic split) is already-inspected development "
        "diagnostic material, not untouched/holdout. It is stored in "
        "predictions_diagnostic.npz and metrics_diagnostic.json, excluded "
        "from folds 1-6 predictions.npz and OOF pooling/weight fitting.")
    if diagnostic_limitation not in limitations:
        limitations.append(diagnostic_limitation)
    manifest["limitations"] = limitations
    timings = dict(manifest.get("timings") or {})
    timings["diagnosticBlockDatasetLoadSeconds"] = load_seconds
    timings["diagnosticBlockRunSeconds"] = float(
        time.perf_counter() - started)
    manifest["timings"] = timings
    manifest["updatedAtUtc"] = _utc_now_iso()
    body = _json_safe(manifest)
    body.pop("manifestSha256", None)
    body["manifestSha256"] = _canonical_sha256(body)
    _write_json(manifest_path, body)
    print(f"[{_utc_now_iso()}] diagnostic block added: cases={n_rows} "
          f"lines={combined['lineTable'].shape[0]} "
          f"scored={metrics['scoredRows']}", flush=True)
    print(f"predictions_diagnostic.npz sha256="
          f"{new_files['predictions_diagnostic.npz']['sha256']}", flush=True)
    print(f"manifestSha256={body['manifestSha256']}", flush=True)
    print(f"manifestFileSha256={_sha256_file(manifest_path)}", flush=True)
    print(f"totalSeconds={time.perf_counter() - started:.1f}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Diagnostic earlier-fold OOF forest box predictions")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--folds", default="1,2,3,4,5,6")
    parser.add_argument("--draw-count", type=int, default=DRAW_COUNT)
    parser.add_argument("--no-reuse-artifacts", action="store_true")
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument(
        "--diagnostic-only", action="store_true",
        help="Only add/update the separate reserved_diagnostic block; "
             "reuse existing folds 1-6 artifacts and outputs")
    args = parser.parse_args(argv)

    if args.diagnostic_only:
        return _run_diagnostic_only(args)

    started = time.perf_counter()
    folds = _parse_folds(args.folds)
    draw_count = int(args.draw_count)
    if draw_count <= 0:
        raise ValueError("draw count must be positive")
    dataset_dir = Path(args.dataset).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{_utc_now_iso()}] loading {dataset_dir}", flush=True)
    load_start = time.perf_counter()
    data = ff.load_compact_dataset(str(dataset_dir))
    load_seconds = float(time.perf_counter() - load_start)
    cases = data["cases"]
    outcomes = data["outcomes"]
    dataset_manifest = data.get("manifest") or {}
    if dataset_manifest.get("datasetVersion") != \
            "part2-task1-feature-dataset-2":
        raise ValueError("unexpected datasetVersion")
    if dataset_manifest.get("featureVersion") != mf.FEATURE_VERSION:
        raise ValueError("unexpected featureVersion")
    if dataset_manifest.get("featureContractVersion") != \
            "origin-only-feature-contract-1":
        raise ValueError("unexpected featureContractVersion")
    dataset_files = {
        name: _file_info(dataset_dir / name)
        for name in ("manifest.json", "cases.jsonl.gz", "features.npz",
                     "outcomes.jsonl.gz")
    }
    print(
        f"[{_utc_now_iso()}] loaded {len(cases)} cases / {len(outcomes)} "
        f"outcomes in {load_seconds:.1f}s", flush=True)

    fold_records = {}
    failures = []
    fitted = {}
    successful_export_folds = []
    artifacts = {}
    for fold in folds:
        fold_started = time.perf_counter()
        print(f"[{_utc_now_iso()}] fold {fold}: preparing", flush=True)
        try:
            prepared = _prepare_fold(fold, cases, outcomes)
            candidate, artifact_info, reused, fit_seconds = _load_or_fit(
                fold, prepared, output_dir,
                reuse_artifacts=not args.no_reuse_artifacts)
            fitted[int(fold)] = candidate
            artifacts[str(fold)] = artifact_info
            partition = dict(
                candidate.fit_summary.get("partition") or {})
            fit_info = {
                "fitId": candidate.fit_id,
                "trainingCutoff": str(candidate.training_cutoff),
                "config": dict(candidate.config),
                "partition": partition,
                "poolOutcomeCount": int(candidate.pool_count),
                "rawPoolInvalidReasons": candidate.fit_summary.get(
                    "rawPoolInvalidReasons"),
                "fitManifestSha256": candidate.fit_summary.get(
                    "fitManifestSha256"),
                "sourceVersions": candidate.fit_summary.get("sourceVersions"),
                "artifact": artifact_info,
            }
            record = {
                "fold": int(fold),
                "legacyTrainEnd": prepared["legacy_train_end"],
                "staticFitCutoff": prepared["static_cutoff"],
                "earliestValidationOrigin": prepared["earliest_origin"],
                "validationStart": prepared["validation_start"],
                "validationEnd": prepared["validation_end"],
                "trainingMaxTargetDate": prepared["training_max_date"],
                "legacyTrainCaseCount": prepared["legacy_train_case_count"],
                "legacyTrainOutcomeCount":
                    prepared["legacy_train_outcome_count"],
                "staticTrainCaseCount": len(prepared["train_cases"]),
                "staticTrainOutcomeCount": len(prepared["train_outcomes"]),
                "removedTrainingCaseCount": (
                    prepared["legacy_train_case_count"]
                    - len(prepared["train_cases"])),
                "removedTrainingOutcomeCount": (
                    prepared["legacy_train_outcome_count"]
                    - len(prepared["train_outcomes"])),
                "legacyTrainingCasesWithOriginAtOrAfterStaticCutoff":
                    prepared["removed_origin_after_cutoff"],
                "trainingCasesExcludedByOriginFilter":
                    prepared["origin_filtered"],
                "staticTrainTargetDateRange": [
                    prepared["train_target_dates"][0]
                    if prepared["train_target_dates"] else None,
                    prepared["train_target_dates"][-1]
                    if prepared["train_target_dates"] else None],
                "staticTrainOutcomeTargetDateRange": [
                    prepared["train_outcome_dates"][0]
                    if prepared["train_outcome_dates"] else None,
                    prepared["train_outcome_dates"][-1]
                    if prepared["train_outcome_dates"] else None],
                "validationCaseCount": len(prepared["val_cases"]),
                "validationOutcomeCount": len(prepared["val_outcome_ids"]),
                "fit": fit_info,
                "artifactReused": bool(reused),
                "fitSeconds": fit_seconds,
                "checks": prepared["checks"],
            }
            if not args.fit_only:
                print(f"[{_utc_now_iso()}] fold {fold}: exporting "
                      f"{len(prepared['val_cases'])} cases x {draw_count}",
                      flush=True)
                export_info = _export_one_fold(
                    fold, candidate, artifact_info, prepared["val_cases"],
                    outcomes, output_dir, draw_count)
                record["export"] = export_info
                successful_export_folds.append(int(fold))
                print(f"[{_utc_now_iso()}] fold {fold}: export "
                      f"{export_info['elapsedSeconds']:.1f}s "
                      f"lines={export_info['summary']['lineCount']}",
                      flush=True)
            fold_records[int(fold)] = record
            print(f"[{_utc_now_iso()}] fold {fold}: done in "
                  f"{time.perf_counter() - fold_started:.1f}s "
                  f"(fit {fit_seconds:.1f}s reused={reused})", flush=True)
        except Exception as error:
            failure = {
                "fold": int(fold),
                "stage": "fit_or_export",
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
                "elapsedSeconds": float(time.perf_counter() - fold_started),
            }
            failures.append(failure)
            failure_dir = output_dir / "failures"
            failure_dir.mkdir(parents=True, exist_ok=True)
            _write_json(failure_dir / f"fold{fold}.json", failure)
            print(f"[{_utc_now_iso()}] fold {fold}: FAILED "
                  f"{failure['error']}", flush=True)

    predictions = None
    metrics = None
    combined_checks = {}
    if successful_export_folds and not args.fit_only:
        print(f"[{_utc_now_iso()}] combining {successful_export_folds}",
              flush=True)
        try:
            combined = _combine_exports(
                successful_export_folds, output_dir, draw_count)
            score_draws = combined["lineScoresPrimary"][
                combined["drawLineIndex"]].astype(np.float64)
            minutes_draws = combined["lineMinutes"][
                combined["drawLineIndex"]].astype(np.float64)
            predictions_path = output_dir / "predictions.npz"
            np.savez_compressed(
                predictions_path,
                caseIds=combined["caseIds"],
                outcomeIds=combined["outcomeIds"],
                targetDates=combined["targetDates"],
                origins=combined["origins"],
                playerIds=combined["playerIds"],
                gameIds=combined["gameIds"],
                folds=combined["rowFold"],
                seeds=combined["rowSeed"],
                caseWeights=combined["rowCaseWeight"],
                playedVerified=combined["rowPlayedVerified"],
                overrideApplied=combined["rowOverrideApplied"],
                fitIds=combined["fitIds"],
                trainingCutoffs=combined["trainingCutoffs"],
                scoreDraws=score_draws,
                minutesDraws=minutes_draws,
                boxLineIndex=combined["drawLineIndex"],
                lineTable=combined["lineTable"],
                lineMinutes=combined["lineMinutes"],
                lineDisciplineVerified=combined["lineDisciplineVerified"],
                lineScoresPrimary=combined["lineScoresPrimary"],
                lineScoresAlternate=combined["lineScoresAlternate"],
                lineScoresMinute=combined["lineScoresMinute"],
            )
            # Basic alignment/finiteness/identity validation.
            n_rows = int(combined["caseIds"].shape[0])
            case_ids = [str(item) for item in combined["caseIds"]]
            score_by_fold = {
                str(fold): record["staticFitCutoff"]
                for fold, record in fold_records.items()
            }
            origin_times = [
                replay.parse_timestamp(
                    replay.canonical_origin(origin, context="row origin"))
                for origin in combined["origins"]
            ]
            cutoff_by_row = [
                replay.parse_timestamp(
                    replay.canonical_origin(
                        score_by_fold[str(int(fold))],
                        context="row static cutoff"))
                for fold in combined["rowFold"]
            ]
            combined_checks = {
                "caseIdCount": n_rows,
                "uniqueCaseIdCount": len(set(case_ids)),
                "noDuplicateCaseIds": len(set(case_ids)) == n_rows,
                "alignedLengths": (
                    n_rows == int(combined["outcomeIds"].shape[0])
                    == int(combined["targetDates"].shape[0])
                    == int(combined["rowFold"].shape[0])
                    == int(combined["rowSeed"].shape[0])
                    == int(score_draws.shape[0])
                    == int(minutes_draws.shape[0])
                    == int(combined["drawLineIndex"].shape[0])),
                "drawShape": list(score_draws.shape),
                "finiteScoreDraws": bool(np.all(np.isfinite(score_draws))),
                "finiteMinutesDraws": bool(
                    np.all(np.isfinite(minutes_draws))),
                "finiteLineTable": bool(
                    np.all(np.isfinite(combined["lineTable"]))),
                "finiteLineMinutes": bool(
                    np.all(np.isfinite(combined["lineMinutes"]))),
                "drawLineIndexWithinTable": bool(
                    int(combined["drawLineIndex"].max(initial=0))
                    < int(combined["lineTable"].shape[0])),
                "scoreDrawsReconstructFromLineTable": bool(
                    np.array_equal(
                        score_draws,
                        combined["lineScoresPrimary"][
                            combined["drawLineIndex"]])),
                "minutesDrawsReconstructFromLineTable": bool(
                    np.array_equal(
                        minutes_draws,
                        combined["lineMinutes"][
                            combined["drawLineIndex"]])),
                "allRowOriginsStrictlyAfterStaticCutoff": bool(all(
                    origin > cutoff
                    for origin, cutoff in zip(origin_times, cutoff_by_row))),
                "allRowsUseFoldStaticCutoff": bool(all(
                    str(item.get("trainingCutoff"))
                    == score_by_fold[str(int(fold))]
                    for item, fold in zip(
                        combined["metadata"], combined["rowFold"]))),
                "maxScoreDiffsAfterRemap":
                    combined["maxScoreDiffsAfterRemap"],
            }
            duplicate_by_fold = {}
            for fold in successful_export_folds:
                mask = combined["rowFold"] == fold
                ids = [str(item) for item in combined["caseIds"][mask]]
                duplicate_by_fold[str(fold)] = {
                    "rows": len(ids),
                    "unique": len(set(ids)),
                }
            combined_checks["perFoldCaseIdentity"] = duplicate_by_fold
            combined_checks["allFoldsHaveUniqueCaseIdsPerFold"] = all(
                item["rows"] == item["unique"]
                for item in duplicate_by_fold.values())
            if not all(value for key, value in combined_checks.items()
                       if key.startswith(("no", "aligned", "finite",
                                          "drawLineIndex",
                                          "scoreDraws",
                                          "minutesDraws",
                                          "allRow", "allRows",
                                          "allFolds"))):
                raise RuntimeError(
                    "combined predictions validation failed: "
                    + ", ".join(key for key, value in combined_checks.items()
                                if isinstance(value, bool) and not value))

            metrics = _compute_metrics(combined, outcomes)
            metrics_payload = {
                "evidenceKind": EVIDENCE_KIND,
                "diagnosticOnly": True,
                "nonAuthoritative": True,
                "activationAllowed": False,
                "releaseEvidence": False,
                "scoring": {
                    "label": "primary",
                    "scoringVersion": mr.PRIMARY_SCORING_VERSION,
                    "weights": dict(mr.PRIMARY_WEIGHTS),
                },
                "brierThresholds": list(BRIER_THRESHOLDS),
                "metricDefinition": (
                    "Weighted mean over playedVerified rows with scorable "
                    "outcome; weights are exported caseWeight (1/origins). "
                    "CRPS and interval coverage from 320 primary score draws; "
                    "threshold Brier is (strictBeatProbability - "
                    "1[actual > threshold])^2."),
                "perFold": metrics["perFold"],
                "pooled": metrics["pooled"],
                "scoredRows": metrics["scoredRows"],
                "skippedPlayedRows": metrics["skippedPlayedRows"],
            }
            _write_json(output_dir / "metrics.json", metrics_payload)
            print(f"[{_utc_now_iso()}] predictions.npz rows={n_rows} "
                  f"lines={combined['lineTable'].shape[0]} "
                  f"scored={metrics['scoredRows']}", flush=True)
        except Exception as error:
            failure = {
                "fold": None,
                "stage": "combine_and_predictions",
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
            failures.append(failure)
            failure_dir = output_dir / "failures"
            failure_dir.mkdir(parents=True, exist_ok=True)
            _write_json(failure_dir / "combine.json", failure)
            print(f"[{_utc_now_iso()}] COMBINE FAILED {failure['error']}",
                  flush=True)

    # Build file hash inventory for outputs that this run owns.
    files = {}
    if (output_dir / "predictions.npz").exists():
        files["predictions.npz"] = _file_info(output_dir / "predictions.npz")
    if (output_dir / "metrics.json").exists():
        files["metrics.json"] = _file_info(output_dir / "metrics.json")
    for fold in successful_export_folds:
        export_dir = output_dir / "exports" / f"fold{fold}"
        for child in sorted(export_dir.iterdir()):
            if child.is_file():
                key = f"exports/fold{fold}/{child.name}"
                files[key] = _file_info(child)
    for fold in sorted(fitted):
        artifact_dir = output_dir / "artifacts" / f"fold{fold}"
        for child in sorted(artifact_dir.iterdir()):
            if child.is_file():
                key = f"artifacts/fold{fold}/{child.name}"
                files[key] = _file_info(child)
    for failure in failures:
        fold = failure.get("fold")
        name = f"failures/fold{fold}.json" if fold is not None \
            else "failures/combine.json"
        target = output_dir / name
        if target.exists():
            files[name] = _file_info(target)

    coverage_per_fold = {}
    for fold, record in fold_records.items():
        export_info = record.get("export")
        if export_info:
            export_summary = export_info["summary"]
            verification = export_info["verification"]
            coverage_per_fold[str(fold)] = {
                "validationCaseCount": record["validationCaseCount"],
                "exportedCaseCount": export_summary["caseCount"],
                "validationOutcomeCount": record["validationOutcomeCount"],
                "lineCount": export_summary["lineCount"],
                "drawCount": export_summary["drawCount"],
                "overrideAppliedRows": export_summary[
                    "overrideAppliedRows"],
                "verified": verification.get("verified"),
                "exportManifestSha256": export_summary.get(
                    "manifestSha256"),
                "exportManifestFileSha256": export_summary.get(
                    "manifestFileSha256"),
            }
        else:
            coverage_per_fold[str(fold)] = {
                "validationCaseCount": record["validationCaseCount"],
                "exportedCaseCount": 0,
                "validationOutcomeCount": record["validationOutcomeCount"],
                "verified": False,
                "exportMissing": True,
            }

    total_exported = sum(
        item.get("exportedCaseCount", 0)
        for item in coverage_per_fold.values())
    total_validation = sum(
        item.get("validationCaseCount", 0)
        for item in coverage_per_fold.values())
    scored_rows = metrics["scoredRows"] if metrics else 0
    played_rows = 0
    if (output_dir / "predictions.npz").exists():
        with np.load(output_dir / "predictions.npz",
                     allow_pickle=False) as archive:
            if "playedVerified" in archive.files:
                played_rows = int(
                    np.asarray(archive["playedVerified"], dtype=np.int64).sum())
                combined_checks["playedVerifiedRows"] = played_rows

    manifest = {
        "runVersion": "forest-oof-v2-diagnostic-1",
        "createdAtUtc": _utc_now_iso(),
        "evidenceStatus": {
            "evidenceKind": EVIDENCE_KIND,
            "diagnosticOnly": True,
            "nonAuthoritative": True,
            "retrospective": True,
            "authoritativePointInTime": False,
            "activationAllowed": False,
            "releaseEvidence": False,
            "claim": (
                "Retrospective diagnostic earlier-fold OOF forest draws from "
                "the current-feature v2-diagnostic-full dataset. Not "
                "authoritative point-in-time evidence and never activation or "
                "release evidence."),
        },
        "candidate": {
            "candidateId": ff.FOREST_CANDIDATE_ID,
            "candidateVersion": ff.FOREST_CANDIDATE_VERSION,
            "artifactVersion": ff.FOREST_ARTIFACT_VERSION,
            "exportVersion": ff.FOREST_EXPORT_VERSION,
        },
        "config": {
            "frozen": dict(FROZEN_CONFIG),
            "normalized": ff._normalize_config(FROZEN_CONFIG),
            "predeclaredBeforeFitting": True,
            "tuning": {
                "performed": False,
                "foldsUsed": [],
                "note": (
                    "Single config frozen a priori; no development folds 5/6 "
                    "or any other folds were used for selection. Archived "
                    "depth-12/leaf-25 config was not used."),
            },
        },
        "drawCount": draw_count,
        "brierThresholds": list(BRIER_THRESHOLDS),
        "dataset": {
            "path": str(dataset_dir),
            "datasetVersion": dataset_manifest.get("datasetVersion"),
            "featureVersion": dataset_manifest.get("featureVersion"),
            "featureContractVersion": dataset_manifest.get(
                "featureContractVersion"),
            "splitManifestVersion": dataset_manifest.get(
                "splitManifestVersion"),
            "caseCount": len(cases),
            "outcomeCount": len(outcomes),
            "folds": [
                {
                    "fold": int(spec["fold"]),
                    "trainEnd": spec["trainEnd"],
                    "validationStart": spec["validationStart"],
                    "validationEnd": spec["validationEnd"],
                    "legacyTrainingCaseCount": spec.get(
                        "trainingCaseCount"),
                    "validationCaseCount": spec.get("validationCaseCount"),
                }
                for spec in (ff._fold_spec_for(fold) for fold in folds)
            ],
            "files": dataset_files,
            "manifestSha256": _sha256_file(dataset_dir / "manifest.json"),
        },
        "folds": [fold_records[fold] for fold in sorted(fold_records)],
        "foldFailures": failures,
        "eligibility": {
            "rule": (
                "ForestDonorCandidate.fit eligibility (playedVerified donor "
                "outcome, coverage.usableForPlayedModeling true, valid "
                "complete donor box line, outcome present in pool, valid "
                "feature vector) applied to training cases limited to "
                "targetDate <= conservative max date and origin strictly "
                "before the static fit cutoff."),
            "perFold": {
                str(fold): {
                    "legacyTrainCaseCount": record["legacyTrainCaseCount"],
                    "staticTrainCaseCount": record["staticTrainCaseCount"],
                    "removedTrainingCaseCount":
                        record["removedTrainingCaseCount"],
                    "legacyTrainOutcomeCount":
                        record["legacyTrainOutcomeCount"],
                    "staticTrainOutcomeCount":
                        record["staticTrainOutcomeCount"],
                    "removedTrainingOutcomeCount":
                        record["removedTrainingOutcomeCount"],
                    "fitRejections": record["fit"]["partition"].get(
                        "rejections"),
                    "fitTrainingCaseCount": record["fit"]["partition"].get(
                        "trainingCaseCount"),
                    "fitTrainingOutcomeCount":
                        record["fit"]["partition"].get(
                            "trainingOutcomeCount"),
                }
                for fold, record in sorted(fold_records.items())
            },
        },
        "coverage": {
            "requestedFolds": folds,
            "successfulFitFolds": sorted(fitted),
            "successfulExportFolds": successful_export_folds,
            "failedFolds": sorted({item["fold"] for item in failures
                                   if item.get("fold") is not None}),
            "totalValidationCases": total_validation,
            "totalExportedCases": total_exported,
            "allValidationCasesExported": total_exported == total_validation,
            "playedVerifiedRows": int(played_rows),
            "scoredRows": int(scored_rows),
            "perFold": coverage_per_fold,
        },
        "metrics": {
            "file": "metrics.json",
            "perFold": metrics["perFold"] if metrics else {},
            "pooled": metrics["pooled"] if metrics else {},
            "scoredRows": int(scored_rows),
            "skippedPlayedRows": int(metrics["skippedPlayedRows"])
            if metrics else None,
        },
        "predictions": {
            "path": "predictions.npz",
            "description": (
                "Combined compact reconstructible draws. scoreDraws and "
                "minutesDraws are row-aligned [case, draw]. boxLineIndex "
                "indexes lineTable plus lineMinutes/lineDisciplineVerified; "
                "lineScoresPrimary/Alternate/Minute allow exact rescoring "
                "without recomputation."),
            "rowOrder": "fold ascending, then module _sort_cases_shared",
        },
        "validation": {
            "foldChecks": {
                str(fold): record["checks"]
                for fold, record in sorted(fold_records.items())
            },
            "combinedChecks": combined_checks,
        },
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scikitLearn": __import__("sklearn").__version__,
            "forestCandidateId": ff.FOREST_CANDIDATE_ID,
            "forestCandidateVersion": ff.FOREST_CANDIDATE_VERSION,
            "forestArtifactVersion": ff.FOREST_ARTIFACT_VERSION,
            "forestExportVersion": ff.FOREST_EXPORT_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "featureContractVersion": dataset_manifest.get(
                "featureContractVersion"),
            "datasetVersion": dataset_manifest.get("datasetVersion"),
            "splitManifestVersion": dataset_manifest.get(
                "splitManifestVersion"),
            "modelVersion": model_module.VERSION,
            "contractVersion": mf.CONTRACT_VERSION,
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
        },
        "timings": {
            "datasetLoadSeconds": load_seconds,
            "totalSeconds": float(time.perf_counter() - started),
        },
        "limitations": [
            "Dataset v2-diagnostic-full is retrospective diagnostic material "
            "built from current final DB rows and lacks corrected per-case "
            "inputProvenance; it is not point-in-time authoritative.",
            "Static fold cutoffs are derived from earliest validation origins "
            "and conservative targetDate label availability (cutoff UTC date "
            "minus one day). Outcomes have no revisionKnownFrom timestamps in "
            "this dataset.",
            "The forest candidate includes its built-in legacy thin-support "
            "and zero-donor raw-simulator fallbacks; these draws are the "
            "candidate's outputs, not pure forest-only draws.",
            "Metrics are simple primary-scoring diagnostic summaries over "
            "playedVerified scored rows weighted by exported caseWeight; they "
            "are not release or activation gates.",
            "No hyperparameter tuning was performed. Archived depth-12/leaf-25 "
            "selection was not used.",
            "Any candidate activation, release comparison, or authoritative "
            "OOF claim requires the corrected provenance/revision inputs and "
            "separate confirmation evidence.",
        ],
        "files": files,
    }
    manifest_body = _json_safe(manifest)
    manifest_body.pop("manifestSha256", None)
    manifest_body["manifestSha256"] = _canonical_sha256(manifest_body)
    manifest_path = output_dir / "manifest.json"
    _write_json(manifest_path, manifest_body)
    manifest_file_sha = _sha256_file(manifest_path)
    print(f"[{_utc_now_iso()}] wrote {manifest_path}", flush=True)
    print(f"manifestSha256={manifest_body['manifestSha256']}", flush=True)
    print(f"manifestFileSha256={manifest_file_sha}", flush=True)
    print(f"totalSeconds={time.perf_counter() - started:.1f}", flush=True)
    if failures:
        print(f"FAILURES={len(failures)} see failures/ and manifest", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
