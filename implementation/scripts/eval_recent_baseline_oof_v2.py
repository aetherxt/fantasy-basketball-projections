#!/usr/bin/env python3
"""Build the recent-scores diagnostic baseline reference for the v2 dataset.

This script evaluates ``fantasy_projections.ml_replay.RecentEmpiricalBaseline``
(the Part II recent-empirical diagnostic baseline, *not* the released
production model) on the rolling validation folds 1-6 of the current-feature
``part2-task1-feature-dataset-2`` dataset.

Correctness / isolation rules implemented here:

* Validation windows are the fold ``validationStart..validationEnd`` target
  date windows from the dataset manifest; they are not changed.
* For each fold, the outcome pool supplied to the baseline is pre-filtered to
  outcome target dates strictly before a fold-static evidence cutoff.  The
  static cutoff is the earlier of (a) the module's strict origin date bound for
  the earliest validation origin in that fold and (b) the legacy statistical
  ``trainEnd`` inclusive date plus one day.  The baseline's own per-case
  origin date bound remains active, so predictions never use an outcome at or
  after a case's origin.
* A full-outcome counterfactual selection audit reports every authoritative
  outcome row that the module *would* have selected had the full outcomes file
  been supplied (these rows are excluded by the fold static pre-filter).
* 320 draws are generated per case using that case's stored seed and the
  canonical primary scoring weights.  No DNP/non-played row is scored as zero.
* Metrics are computed only for cases whose outcome has authoritative played
  scoring evidence.  Provisional/unverified and DNP outcomes are reported and
  excluded, never zero-filled.

Outputs are diagnostic only.  This script does not modify the database,
plans, defaults, shared package source, or any production path.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fantasy_projections import grading_evidence as ge  # noqa: E402
from fantasy_projections import ml_features as mf  # noqa: E402
from fantasy_projections import ml_replay as mr  # noqa: E402
from fantasy_projections import replay_origin as replay  # noqa: E402
from fantasy_projections import scoring_line as sl  # noqa: E402


ARTIFACT_KIND = "part2-recent-empirical-baseline-diagnostic-oof-v2"
ARTIFACT_VERSION = "recent-empirical-baseline-oof-v2-2-diagnostic-block"
DRAW_COUNT = 320
METRIC_THRESHOLDS = (10.6, 16.5, 19.95, 22.35)
RESERVED_DIAGNOSTIC_THRESHOLDS = (10.55, 16.5, 19.95, 22.35)
EXPECTED_DIAGNOSTIC_CASE_COUNT = 6090
EXPECTED_DIAGNOSTIC_OUTCOME_COUNT = 2030
EXPECTED_DIAGNOSTIC_OUTCOME_IDS_SHA256 = (
    "86aea20ad809aa4f891534504c257976257c1178b8c7096b59811634df4b37ed")
EXPECTED_DIAGNOSTIC_EARLIEST_ORIGIN = "2026-11-24T12:00:00+00:00"
EXPECTED_DATASET_VERSION = "part2-task1-feature-dataset-2"
EXPECTED_FEATURE_VERSION = "pit-ml-features-2"
EXPECTED_FEATURE_CONTRACT_VERSION = "origin-only-feature-contract-1"
EXPECTED_SCORING_VERSION = "37f110a6426b573b"
EXPECTED_CASE_COUNT = 127638
EXPECTED_OUTCOME_COUNT = 42546
EXPECTED_CASE_COUNTS_BY_SPLIT = {
    "training": 96501,
    "development": 25047,
    "reserved_diagnostic": 6090,
}
EXPECTED_FOLD_IDS = (1, 2, 3, 4, 5, 6)
SOURCE_FILES_FOR_HASH = (
    "fantasy_projections/ml_replay.py",
    "fantasy_projections/ml_features.py",
    "fantasy_projections/grading_evidence.py",
    "fantasy_projections/result_evidence.py",
    "fantasy_projections/scoring_line.py",
    "fantasy_projections/replay_origin.py",
    "fantasy_projections/model.py",
    "fantasy_projections/calibration.py",
)


def _json_ready(value):
    """Convert numpy scalars and containers into strict JSON values."""
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("manifest contains a non-finite float")
        return value
    return value


def _round(value, digits=10):
    if value is None:
        return None
    return float(round(float(value), digits))


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _canonical_sha256(value):
    return replay.canonical_sha256(value)


def _array_sha256(array):
    return _sha256_bytes(np.ascontiguousarray(array).tobytes())


def _parse_date(value):
    return datetime.fromisoformat(str(value)[:10]).date()


def _manifest_paths(dataset_dir):
    return {
        "cases": dataset_dir / "cases.jsonl.gz",
        "outcomes": dataset_dir / "outcomes.jsonl.gz",
        "features": dataset_dir / "features.npz",
        "manifest": dataset_dir / "manifest.json",
    }


def _read_dataset_manifest(paths):
    with open(paths["manifest"], "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("datasetVersion") != EXPECTED_DATASET_VERSION:
        raise ValueError(
            f"unexpected datasetVersion {data.get('datasetVersion')!r}")
    if data.get("featureVersion") != EXPECTED_FEATURE_VERSION:
        raise ValueError(
            f"unexpected featureVersion {data.get('featureVersion')!r}")
    if data.get("featureContractVersion") != EXPECTED_FEATURE_CONTRACT_VERSION:
        raise ValueError(
            "unexpected featureContractVersion "
            f"{data.get('featureContractVersion')!r}")
    if data.get("scoringVersion") != EXPECTED_SCORING_VERSION:
        raise ValueError(
            f"unexpected scoringVersion {data.get('scoringVersion')!r}")
    if data.get("source", {}).get("builderSummaries", {}).get("cases") != EXPECTED_CASE_COUNT:
        raise ValueError("dataset manifest case count does not match expected")
    manifest_feature_sha = mf.feature_columns_sha256()
    if data.get("featureColumnsSha256") != manifest_feature_sha:
        raise ValueError("dataset manifest featureColumnsSha256 mismatch")
    return data


def _validate_features(path, dataset_manifest):
    with np.load(path, allow_pickle=False) as archive:
        features = archive["features"]
        columns = archive["featureColumns"]
        shape = (int(features.shape[0]), int(features.shape[1]))
        dtype = str(features.dtype)
        column_list = [str(column) for column in columns]
    if shape[0] != EXPECTED_CASE_COUNT:
        raise ValueError(f"features row count {shape[0]} != {EXPECTED_CASE_COUNT}")
    if shape[1] != len(column_list):
        raise ValueError("features shape disagrees with featureColumns")
    if _canonical_sha256(column_list) != dataset_manifest["featureColumnsSha256"]:
        raise ValueError("features.npz featureColumns hash mismatch")
    if shape[1] != int(dataset_manifest.get("featureVectorLength", shape[1])):
        raise ValueError("features vector length disagrees with manifest")
    return {
        "shape": [shape[0], shape[1]],
        "dtype": dtype,
        "featureColumnsSha256": _canonical_sha256(column_list),
    }


def _load_outcomes(path):
    outcomes = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            outcome = json.loads(line)
            outcome_id = str(outcome.get("outcomeId"))
            if not outcome_id:
                raise ValueError("outcome record without outcomeId")
            # gradingByCase embeds per-case grading records for all origins.  It
            # is never consulted by the empirical baseline or by scoring; drop
            # it to keep the in-memory reference compact.
            outcome.pop("gradingByCase", None)
            outcomes[outcome_id] = outcome
    if len(outcomes) != EXPECTED_OUTCOME_COUNT:
        raise ValueError(
            f"loaded {len(outcomes)} outcomes, expected {EXPECTED_OUTCOME_COUNT}")
    return outcomes


def _fold_definitions(dataset_manifest):
    rolling = dataset_manifest.get("rollingFolds") or []
    folds = {}
    for entry in rolling:
        fold = int(entry["fold"])
        if fold not in EXPECTED_FOLD_IDS:
            continue
        folds[fold] = {
            "fold": fold,
            "validationStart": str(entry["validationStart"]),
            "validationEnd": str(entry["validationEnd"]),
            "trainCutoff": str(entry.get("trainCutoff", "")),
            "trainEnd": str(entry.get("trainEnd", "")),
            "trainingCaseCount": int(entry.get("trainingCaseCount", 0)),
            "trainingOutcomeCount": int(entry.get("trainingOutcomeCount", 0)),
            "validationCaseCount": int(entry.get("validationCaseCount", 0)),
            "validationOutcomeCount": int(entry.get("validationOutcomeCount", 0)),
            "trainingOutcomeIdsSha256": entry.get("trainingOutcomeIdsSha256"),
            "validationOutcomeIdsSha256": entry.get("validationOutcomeIdsSha256"),
        }
    if tuple(sorted(folds)) != EXPECTED_FOLD_IDS:
        raise ValueError(f"expected folds 1-6, found {sorted(folds)}")
    return folds


def _select_cases(path, fold_defs, dataset_manifest):
    windows = [
        (fold_defs[fold]["validationStart"], fold_defs[fold]["validationEnd"], fold)
        for fold in sorted(fold_defs)
    ]
    diagnostic_split = (dataset_manifest.get("splits") or {}).get(
        "reserved_diagnostic") or {}
    diagnostic_start = str(diagnostic_split.get("start", ""))
    diagnostic_end = str(diagnostic_split.get("end", ""))
    if (diagnostic_start, diagnostic_end) != ("2026-12-01", "2026-12-15"):
        raise ValueError(
            "unexpected reserved_diagnostic date window "
            f"{diagnostic_start!r}..{diagnostic_end!r}")
    by_fold = {fold: [] for fold in sorted(fold_defs)}
    diagnostic_cases = []
    total = 0
    all_splits = Counter()
    selected_splits = Counter()
    diagnostic_splits = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            case = json.loads(line)
            total += 1
            all_splits[str(case.get("split"))] += 1
            target_date = str(case.get("targetDate", ""))
            selected_fold = None
            for start, end, fold in windows:
                if start <= target_date <= end:
                    selected_fold = fold
                    break
            is_diagnostic = (
                selected_fold is None
                and diagnostic_start <= target_date <= diagnostic_end
                and str(case.get("split")) == "reserved_diagnostic")
            if selected_fold is None and not is_diagnostic:
                continue
            if case.get("featureVersion") != EXPECTED_FEATURE_VERSION:
                raise ValueError(
                    f"selected case {case.get('caseId')} featureVersion "
                    f"{case.get('featureVersion')!r}")
            if case.get("featureColumnsSha256") != dataset_manifest["featureColumnsSha256"]:
                raise ValueError(
                    f"selected case {case.get('caseId')} feature hash mismatch")
            # Keep only the fields the baseline, validators, and report need.
            minimal_case = {
                "caseId": str(case["caseId"]),
                "outcomeId": str(case["outcomeId"]),
                "origin": str(case["origin"]),
                "knownDateBound": (str(case.get("knownDateBound"))
                                   if case.get("knownDateBound") not in (None, "") else None),
                "targetDate": target_date,
                "gameId": (str(case.get("gameId"))
                           if case.get("gameId") not in (None, "") else None),
                "playerId": str(case.get("playerId")),
                "seed": int(case["seed"]),
                "split": str(case.get("split")),
                "caseWeight": float(case.get("caseWeight", 1.0)),
                "scoringVersion": str(case.get("scoringVersion")),
                "featureVersion": str(case.get("featureVersion")),
                "league": (str(case.get("league"))
                           if case.get("league") not in (None, "") else None),
                "season": (str(case.get("season"))
                           if case.get("season") not in (None, "") else None),
            }
            if selected_fold is not None:
                selected_splits[str(case.get("split"))] += 1
                by_fold[selected_fold].append(minimal_case)
            else:
                diagnostic_splits[str(case.get("split"))] += 1
                diagnostic_cases.append(minimal_case)
    if total != EXPECTED_CASE_COUNT:
        raise ValueError(f"read {total} cases, expected {EXPECTED_CASE_COUNT}")
    if dict(all_splits) != EXPECTED_CASE_COUNTS_BY_SPLIT:
        raise ValueError(f"unexpected case split counts {dict(all_splits)}")
    manifest_split_counts = {
        str(name): int(entry.get("caseCount", 0))
        for name, entry in (dataset_manifest.get("splits") or {}).items()
    }
    if dict(all_splits) != manifest_split_counts:
        raise ValueError("case split counts disagree with dataset manifest")
    return (
        by_fold,
        diagnostic_cases,
        dict(all_splits),
        dict(selected_splits),
        dict(diagnostic_splits),
    )


def _build_outcome_info(outcomes, weights):
    info = {}
    bucket_counts = Counter()
    for outcome_id, outcome in outcomes.items():
        classification = mf.outcome_evidence(outcome, weights)
        authoritative = bool(ge.is_authoritative_played(classification))
        provisional = bool(ge.is_provisional_played(classification))
        result_state = classification.get("resultState")
        actual = None
        score_error = None
        if authoritative:
            try:
                actual = mf.score_outcome(outcome, weights)
            except (sl.ScoringLineError, ValueError, TypeError, KeyError) as error:
                score_error = f"{type(error).__name__}: {error}"
            if actual is None and score_error is None:
                score_error = "score_unavailable"
        if authoritative and actual is not None:
            evidence_bucket = "authoritativePlayed"
        elif authoritative:
            evidence_bucket = "authoritativeScoreUnavailable"
        elif provisional:
            evidence_bucket = "provisionalPlayed"
        else:
            evidence_bucket = str(result_state or "unknown")
        info[outcome_id] = {
            "targetDate": str(outcome.get("targetDate", ""))[:10],
            "playerId": str(outcome.get("playerId", "")),
            "resultState": result_state,
            "authoritativePlayed": authoritative,
            "provisionalPlayed": provisional,
            "evidenceBucket": evidence_bucket,
            "actual": actual,
            "scoreError": score_error,
        }
        bucket_counts[evidence_bucket] += 1
    return info, dict(sorted(bucket_counts.items()))


def _select_history_rows(baseline, case, bound):
    """Recompute the module's selected history rows for verification/audit."""
    player_rows = [entry for entry in baseline.by_player.get(str(case["playerId"]), ())
                   if entry["date"] < bound]
    if player_rows:
        return player_rows[-20:], "player_recent_scores", "usable"
    league_rows = [entry for entry in baseline.league if entry["date"] < bound][-200:]
    if league_rows:
        return league_rows, "league_pool_fallback_scores", "fallback"
    return [], None, None


def _new_metric_accumulator(thresholds=METRIC_THRESHOLDS):
    return {
        "cases": 0,
        "outcomes": set(),
        "crpsSum": 0.0,
        "coverage50Sum": 0.0,
        "coverage80Sum": 0.0,
        "thresholds": tuple(thresholds),
        "brierSums": {threshold: 0.0 for threshold in thresholds},
    }


def _accumulate_metrics(accumulator, draws, actual, threshold_results):
    accumulator["cases"] += 1
    accumulator["crpsSum"] += float(threshold_results["crps"])
    accumulator["coverage50Sum"] += float(threshold_results["coverage50"])
    accumulator["coverage80Sum"] += float(threshold_results["coverage80"])
    for threshold in accumulator["thresholds"]:
        probability = float(threshold_results["strictBeatProbabilities"][threshold])
        outcome = 1.0 if float(actual) > threshold else 0.0
        accumulator["brierSums"][threshold] += (probability - outcome) ** 2


def _finalize_metrics(accumulator, *, cases, distinct_outcomes):
    count = int(accumulator["cases"])
    thresholds = tuple(accumulator["thresholds"])
    if count == 0:
        return {
            "cases": 0,
            "distinctOutcomes": 0,
            "crps": None,
            "coverage50": None,
            "coverage80": None,
            "strictBrier": {f"{t:g}": None for t in thresholds},
            "strictBrierMeanAcrossThresholds": None,
        }
    brier = {
        f"{threshold:g}": _round(accumulator["brierSums"][threshold] / count)
        for threshold in thresholds
    }
    return {
        "cases": count,
        "distinctOutcomes": int(distinct_outcomes),
        "crps": _round(accumulator["crpsSum"] / count),
        "coverage50": _round(accumulator["coverage50Sum"] / count),
        "coverage80": _round(accumulator["coverage80Sum"] / count),
        "strictBrier": brier,
        "strictBrierMeanAcrossThresholds": _round(
            sum(accumulator["brierSums"].values()) / count / len(thresholds)),
    }


def _source_versions():
    versions = {
        "python": platform.python_version(),
        "pythonImplementation": platform.python_implementation(),
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    for package in ("scipy", "pyarrow"):
        try:
            import importlib.metadata as metadata
            versions[package] = metadata.version(package)
        except Exception:
            versions[package] = None
    return versions


def _git_info():
    info = {"commit": None, "dirty": None, "branch": None}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
            check=True, capture_output=True, text=True, timeout=20)
        info["commit"] = commit.stdout.strip()
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=PROJECT_ROOT,
            check=True, capture_output=True, text=True, timeout=20)
        info["branch"] = branch.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=PROJECT_ROOT,
            check=True, capture_output=True, text=True, timeout=20)
        info["dirty"] = bool(status.stdout.strip())
    except Exception:
        pass
    return info


def _source_file_hashes():
    result = {}
    for relative in SOURCE_FILES_FOR_HASH:
        path = PROJECT_ROOT / relative
        if path.exists():
            result[relative] = _sha256_file(path)
    script_path = Path(__file__).resolve()
    result[str(script_path.relative_to(PROJECT_ROOT))] = _sha256_file(script_path)
    return result


def _run_diagnostic_block(
    cases,
    *,
    outcomes,
    outcome_info,
    full_baseline,
    weights,
    dataset_manifest,
    reserved_thresholds,
):
    """Run the separate reserved-diagnostic block with the same helpers/schema.

    The block uses only authoritative outcome rows with targetDate strictly
    before the earliest diagnostic validation origin (2026-11-24T12:00Z).
    """
    block_start = time.perf_counter()
    case_count = len(cases)
    if case_count != EXPECTED_DIAGNOSTIC_CASE_COUNT:
        raise ValueError("diagnostic case count changed")
    origins = [replay.parse_timestamp(case["origin"]) for case in cases]
    earliest_origin_dt = min(origins)
    earliest_origin = earliest_origin_dt.isoformat()
    earliest_origin_date = earliest_origin_dt.date().isoformat()
    if earliest_origin != EXPECTED_DIAGNOSTIC_EARLIEST_ORIGIN:
        raise ValueError(
            f"unexpected earliest diagnostic origin {earliest_origin!r}")
    earliest_origin_cutoff_exclusive = replay.known_date_bound(
        earliest_origin, None, policy="strict")
    static_cutoff_exclusive = earliest_origin_cutoff_exclusive
    static_cutoff_inclusive = (
        _parse_date(static_cutoff_exclusive) - timedelta(days=1)).isoformat()
    if static_cutoff_exclusive <= earliest_origin_date:
        pass
    else:
        raise ValueError("diagnostic static cutoff is not before earliest origin")

    block_outcomes = {
        outcome_id: outcome for outcome_id, outcome in outcomes.items()
        if outcome_info[outcome_id]["targetDate"] < static_cutoff_exclusive
    }
    pool_rows_at_or_after_static = sum(
        1 for outcome_id in block_outcomes
        if outcome_info[outcome_id]["targetDate"] >= static_cutoff_exclusive)
    pool_rows_at_or_after_origin_date = sum(
        1 for outcome_id in block_outcomes
        if outcome_info[outcome_id]["targetDate"] >= earliest_origin_date)
    if pool_rows_at_or_after_static or pool_rows_at_or_after_origin_date:
        raise ValueError("diagnostic pool guard failed")

    baseline_start = time.perf_counter()
    baseline = mr.RecentEmpiricalBaseline(
        block_outcomes, scoring_weights=weights)
    baseline_init_seconds = time.perf_counter() - baseline_start
    if not baseline.league:
        raise ValueError("diagnostic baseline has no eligible history")
    pool_max_date = max(entry["date"] for entry in baseline.league)
    player_max_date = max(
        (entry["date"] for rows in baseline.by_player.values() for entry in rows),
        default=None)
    if pool_max_date >= static_cutoff_exclusive:
        raise ValueError("diagnostic baseline league sees too-new outcome")
    if pool_max_date >= earliest_origin_date:
        raise ValueError("diagnostic baseline league sees outcome at/after origin")
    if player_max_date is not None and player_max_date >= static_cutoff_exclusive:
        raise ValueError("diagnostic baseline player pool sees too-new outcome")

    expected_eligible = sum(
        1 for info in outcome_info.values()
        if info["targetDate"] < static_cutoff_exclusive
        and info["authoritativePlayed"] and info["actual"] is not None)
    if len(baseline.league) != expected_eligible:
        raise ValueError(
            "diagnostic baseline eligible count disagrees with precomputed info")

    training_bucket_counts = Counter()
    for info in outcome_info.values():
        if info["targetDate"] < static_cutoff_exclusive:
            training_bucket_counts[info["evidenceBucket"]] += 1

    unique_block_outcome_ids = sorted({case["outcomeId"] for case in cases})
    block_evidence_bucket_unique = Counter(
        outcome_info[outcome_id]["evidenceBucket"]
        for outcome_id in unique_block_outcome_ids)
    block_evidence_bucket_cases = Counter()
    metric_thresholds_union = tuple(sorted(
        set(METRIC_THRESHOLDS) | set(reserved_thresholds)))
    common_metric_acc = _new_metric_accumulator(METRIC_THRESHOLDS)
    reserved_metric_acc = _new_metric_accumulator(reserved_thresholds)
    common_metric_outcomes = set()
    reserved_metric_outcomes = set()
    coverage_status_counts = Counter()
    coverage_source_counts = Counter()
    sampled_candidates_counts = Counter()
    history_min = None
    history_max = None
    history_sum = 0.0
    latest_date_min = None
    latest_date_max = None
    module_cutoff_min = None
    module_cutoff_max = None
    selected_at_or_after_static = 0
    selected_at_or_after_origin = 0
    selected_equals_target = 0
    module_cutoff_not_before_static = True
    selected_before_origin_cutoff = True

    score_draws = np.empty((case_count, DRAW_COUNT), dtype=np.float32)
    coverage_status = [""] * case_count
    coverage_source = [""] * case_count
    module_strict_cutoffs = [""] * case_count
    static_cutoffs = [""] * case_count
    latest_selected_dates = [""] * case_count
    history_outcomes = np.empty(case_count, dtype=np.int32)
    sampled_candidates = np.empty(case_count, dtype=np.int32)

    prediction_metrics_start = time.perf_counter()
    for index, case in enumerate(cases):
        expected_bound = replay.known_date_bound(
            replay.canonical_origin(case["origin"]),
            case.get("targetDate"), policy="strict")
        if case.get("knownDateBound") is not None and \
                case["knownDateBound"] != expected_bound:
            raise ValueError(
                f"diagnostic case {case['caseId']} knownDateBound disagrees")
        result = baseline.predict(
            case, DRAW_COUNT, int(case["seed"]), weights)
        if result is None:
            raise RuntimeError(
                f"diagnostic baseline returned unavailable for case "
                f"{case['caseId']}; refusing to fabricate draws")
        provenance = result["provenance"]
        if provenance.get("strictDateCutoff") != expected_bound:
            raise ValueError(
                f"diagnostic case {case['caseId']} provenance cutoff disagrees")
        if expected_bound < static_cutoff_exclusive:
            raise ValueError(
                f"diagnostic case {case['caseId']} origin bound precedes static cutoff")
        module_cutoff_not_before_static = (
            module_cutoff_not_before_static
            and expected_bound >= static_cutoff_exclusive)
        module_cutoff_min = (
            expected_bound if module_cutoff_min is None
            else min(module_cutoff_min, expected_bound))
        module_cutoff_max = (
            expected_bound if module_cutoff_max is None
            else max(module_cutoff_max, expected_bound))

        selected_rows, expected_source, expected_status = _select_history_rows(
            baseline, case, expected_bound)
        if not selected_rows:
            raise RuntimeError(
                f"diagnostic case {case['caseId']} has no selected history")
        if provenance.get("source") != expected_source:
            raise ValueError(
                f"diagnostic case {case['caseId']} source disagrees")
        if result["coverage"].get("source") != expected_source:
            raise ValueError(
                f"diagnostic case {case['caseId']} coverage source disagrees")
        if result["coverage"].get("status") != expected_status:
            raise ValueError(
                f"diagnostic case {case['caseId']} coverage status disagrees")
        if int(provenance.get("sampledCandidates", -1)) != len(selected_rows):
            raise ValueError(
                f"diagnostic case {case['caseId']} sampledCandidates disagrees")
        if int(provenance.get("historyOutcomes", -1)) != len(selected_rows):
            raise ValueError(
                f"diagnostic case {case['caseId']} historyOutcomes disagrees")
        selected_dates = [entry["date"] for entry in selected_rows]
        if any(date >= expected_bound for date in selected_dates):
            selected_before_origin_cutoff = False
        selected_at_or_after_static += sum(
            1 for date in selected_dates if date >= static_cutoff_exclusive)
        selected_at_or_after_origin += sum(
            1 for date in selected_dates if date >= earliest_origin_date)
        if any(entry["outcomeId"] == case["outcomeId"]
               for entry in selected_rows):
            selected_equals_target += 1
        latest_date = max(selected_dates)
        latest_selected_dates[index] = latest_date
        latest_date_min = (
            latest_date if latest_date_min is None
            else min(latest_date_min, latest_date))
        latest_date_max = (
            latest_date if latest_date_max is None
            else max(latest_date_max, latest_date))

        draws = np.asarray(result["scoreDraws"], dtype=np.float32)
        if draws.shape != (DRAW_COUNT,):
            raise ValueError(
                f"diagnostic case {case['caseId']} draw shape {draws.shape}")
        if not np.all(np.isfinite(draws)):
            raise ValueError(
                f"diagnostic case {case['caseId']} contains non-finite draws")
        score_draws[index] = draws
        coverage_status[index] = result["coverage"]["status"]
        coverage_source[index] = result["coverage"]["source"]
        module_strict_cutoffs[index] = expected_bound
        static_cutoffs[index] = static_cutoff_exclusive
        history_outcomes[index] = int(provenance["historyOutcomes"])
        sampled_candidates[index] = int(provenance["sampledCandidates"])

        coverage_status_counts[result["coverage"]["status"]] += 1
        coverage_source_counts[result["coverage"]["source"]] += 1
        sampled_candidates_counts[int(provenance["sampledCandidates"])] += 1
        history_value = int(provenance["historyOutcomes"])
        history_min = history_value if history_min is None else min(history_min, history_value)
        history_max = history_value if history_max is None else max(history_max, history_value)
        history_sum += history_value

        outcome_entry = outcome_info[case["outcomeId"]]
        block_evidence_bucket_cases[outcome_entry["evidenceBucket"]] += 1
        if outcome_entry["actual"] is not None:
            metrics = mr.case_score_metrics(
                draws, outcome_entry["actual"], metric_thresholds_union,
                strict=True)
            _accumulate_metrics(common_metric_acc, draws, outcome_entry["actual"], metrics)
            _accumulate_metrics(reserved_metric_acc, draws, outcome_entry["actual"], metrics)
            common_metric_outcomes.add(case["outcomeId"])
            reserved_metric_outcomes.add(case["outcomeId"])
    prediction_metrics_seconds = time.perf_counter() - prediction_metrics_start

    leak_start = time.perf_counter()
    leaked_ids = set()
    leak_case_references = 0
    leak_cases = 0
    for index, case in enumerate(cases):
        bound = module_strict_cutoffs[index]
        selected_rows, _source, _status = _select_history_rows(
            full_baseline, case, bound)
        leaked_rows = [
            entry for entry in selected_rows
            if entry["date"] >= static_cutoff_exclusive]
        if not leaked_rows:
            continue
        leak_cases += 1
        leak_case_references += len(leaked_rows)
        for entry in leaked_rows:
            leaked_ids.add(str(entry["outcomeId"]))
    leaked_sorted = sorted(leaked_ids)
    leaked_dates = Counter(
        outcome_info[outcome_id]["targetDate"] for outcome_id in leaked_sorted)
    leaked_after_origin = sorted(
        outcome_id for outcome_id in leaked_sorted
        if outcome_info[outcome_id]["targetDate"] >= earliest_origin_date)
    leaked_before_origin = sorted(
        outcome_id for outcome_id in leaked_sorted
        if outcome_info[outcome_id]["targetDate"] < earliest_origin_date)
    leak_audit_seconds = time.perf_counter() - leak_start

    if selected_at_or_after_static or selected_at_or_after_origin or selected_equals_target:
        raise ValueError("diagnostic selected-history guard failed")
    if not module_cutoff_not_before_static or not selected_before_origin_cutoff:
        raise ValueError("diagnostic origin-cutoff guard failed")

    common_metrics = _finalize_metrics(
        common_metric_acc, cases=common_metric_acc["cases"],
        distinct_outcomes=len(common_metric_outcomes))
    common_metrics["weightedByCaseWeight"] = False
    common_metrics["metricScope"] = (
        "reserved-diagnostic cases whose outcome has authoritative "
        "verified-played scoring evidence and a finite primary-score actual; "
        "provisional/DNP/unavailable rows excluded, never zero-filled")
    common_metrics["thresholds"] = list(METRIC_THRESHOLDS)
    common_metrics["thresholdStrictRule"] = "FPTS > threshold (ties do not beat)"
    reserved_metrics = _finalize_metrics(
        reserved_metric_acc, cases=reserved_metric_acc["cases"],
        distinct_outcomes=len(reserved_metric_outcomes))
    reserved_metrics["weightedByCaseWeight"] = False
    reserved_metrics["metricScope"] = common_metrics["metricScope"]
    reserved_metrics["thresholds"] = list(reserved_thresholds)
    reserved_metrics["thresholdStrictRule"] = "FPTS > threshold (ties do not beat)"
    reserved_metrics["note"] = (
        "These are the reserved_diagnostic frozen thresholds from the dataset "
        "manifest, supplied in addition to the common fold-reference "
        "thresholds; they do not replace the common metrics.")

    arrays = {
        "caseIds": np.asarray([case["caseId"] for case in cases], dtype=str),
        "outcomeIds": np.asarray([case["outcomeId"] for case in cases], dtype=str),
        "targetDates": np.asarray([case["targetDate"] for case in cases], dtype=str),
        "seeds": np.asarray([case["seed"] for case in cases], dtype=np.uint64),
        "scoreDraws": score_draws,
        "coverageStatus": np.asarray(coverage_status, dtype=str),
        "coverageSource": np.asarray(coverage_source, dtype=str),
        "historyOutcomes": history_outcomes,
        "sampledCandidates": sampled_candidates,
        "moduleStrictDateCutoff": np.asarray(module_strict_cutoffs, dtype=str),
        "foldStaticEvidenceCutoffExclusive": np.asarray(
            static_cutoffs, dtype=str),
        "latestSelectedHistoryDate": np.asarray(
            latest_selected_dates, dtype=str),
        "baselineKind": np.asarray(mr.EMPIRICAL_BASELINE_KIND, dtype=str),
        "baselineLabel": np.asarray(mr.EMPIRICAL_BASELINE_LABEL, dtype=str),
        "blockLabel": np.asarray(
            "development diagnostic / recent-score reference only", dtype=str),
        "scoringVersion": np.asarray(EXPECTED_SCORING_VERSION, dtype=str),
        "drawCount": np.asarray(DRAW_COUNT, dtype=np.int32),
        "metricThresholds": np.asarray(METRIC_THRESHOLDS, dtype=np.float64),
        "reservedDiagnosticMetricThresholds": np.asarray(
            reserved_thresholds, dtype=np.float64),
    }
    for name, array in arrays.items():
        if array.dtype == object:
            raise ValueError(f"diagnostic output array {name} uses object dtype")

    split_manifest = (dataset_manifest.get("splits") or {}).get(
        "reserved_diagnostic") or {}
    block = {
        "blockType": "development_diagnostic",
        "role": {
            "classification": "development_diagnostic_recent_score_reference",
            "label": "development diagnostic / recent-score reference only",
            "explanation": (
                "Separate reserved-diagnostic recent-scores reference block. "
                "Not the released production model, not a production "
                "comparator, and not an untouched future holdout."),
            "diagnosticOnly": True,
            "authoritative": False,
            "productionEquivalent": False,
            "modelKind": mr.EMPIRICAL_BASELINE_KIND,
        },
        "split": "reserved_diagnostic",
        "dateWindow": {
            "start": str(split_manifest.get("start")),
            "end": str(split_manifest.get("end")),
            "targetDateRule": "inclusive",
            "restrictionReason": split_manifest.get("restrictionReason"),
            "untouchedHoldout": split_manifest.get("untouchedHoldout"),
        },
        "legacyManifestCounts": {
            "splitCaseCount": split_manifest.get("caseCount"),
            "splitOutcomeCount": split_manifest.get("outcomeCount"),
            "splitPlayedOutcomeCount": split_manifest.get("playedOutcomeCount"),
            "splitOutcomeIdsSha256": split_manifest.get("outcomeIdsSha256"),
        },
        "counts": {
            "diagnosticCases": case_count,
            "diagnosticUniqueOutcomes": len(unique_block_outcome_ids),
            "datasetSplitCounts": dict(sorted(Counter(
                case["split"] for case in cases).items())),
            "caseWeightsObserved": dict(sorted(Counter(
                str(round(case["caseWeight"], 6)) for case in cases).items())),
            "outcomeEvidenceBucketCases": dict(
                sorted(block_evidence_bucket_cases.items())),
            "outcomeEvidenceBucketUniqueOutcomes": dict(
                sorted(block_evidence_bucket_unique.items())),
            "metricScoreableCases": int(common_metric_acc["cases"]),
            "metricScoreableUniqueOutcomes": len(common_metric_outcomes),
            "metricExcludedCases": int(case_count - common_metric_acc["cases"]),
            "diagnosticOutcomeIdsSha256": _canonical_sha256(unique_block_outcome_ids),
        },
        "evidenceCutoffs": {
            "legacyTrainEndInclusive": None,
            "earliestDiagnosticOrigin": earliest_origin,
            "earliestDiagnosticOriginDateUtc": earliest_origin_date,
            "earliestOriginStrictBoundExclusive": earliest_origin_cutoff_exclusive,
            "staticEvidenceCutoffExclusive": static_cutoff_exclusive,
            "staticEvidenceCutoffInclusive": static_cutoff_inclusive,
            "staticCutoffSource": "earliestDiagnosticOriginStrictBound",
            "moduleStrictDateCutoffMinAcrossCases": module_cutoff_min,
            "moduleStrictDateCutoffMaxAcrossCases": module_cutoff_max,
            "latestSelectedHistoryDateMin": latest_date_min,
            "latestSelectedHistoryDateMax": latest_date_max,
        },
        "baselineHistoryCounts": {
            "outcomeRowsBeforeStaticCutoff": int(
                sum(1 for info in outcome_info.values()
                    if info["targetDate"] < static_cutoff_exclusive)),
            "authoritativeScoreableOutcomesBeforeStaticCutoff": int(
                training_bucket_counts.get("authoritativePlayed", 0)),
            "provisionalPlayedOutcomesBeforeStaticCutoff": int(
                training_bucket_counts.get("provisionalPlayed", 0)),
            "verifiedDnpOutcomesBeforeStaticCutoff": int(
                training_bucket_counts.get("verified_dnp", 0)),
            "otherOutcomesBeforeStaticCutoff": int(
                sum(count for bucket, count in training_bucket_counts.items()
                    if bucket not in {
                        "authoritativePlayed", "provisionalPlayed",
                        "verified_dnp"})),
            "baselineHistoryOutcomes": int(len(baseline.league)),
            "baselineHistoryPlayers": int(len(baseline.by_player)),
            "baselineExcludedEntries": int(baseline.excluded_entries),
            "baselineProvisionalEntries": int(len(baseline.provisional_entries)),
        },
        "coverage": {
            "statusCounts": dict(sorted(coverage_status_counts.items())),
            "sourceCounts": dict(sorted(coverage_source_counts.items())),
            "usableFraction": _round(
                coverage_status_counts.get("usable", 0) / case_count),
            "fallbackFraction": _round(
                coverage_status_counts.get("fallback", 0) / case_count),
            "historyOutcomesMin": history_min,
            "historyOutcomesMax": history_max,
            "historyOutcomesMean": _round(history_sum / case_count),
            "sampledCandidatesCounts": dict(
                sorted(sampled_candidates_counts.items())),
        },
        "metrics": common_metrics,
        "metricsReservedDiagnosticThresholds": reserved_metrics,
        "leakAudit": {
            "description": (
                "Counterfactual full-outcomes selection using the same "
                "per-case origin bounds as the real diagnostic run; rows "
                "listed would have been selected without the earliest-origin "
                "static pre-filter and were excluded by it."),
            "wouldHaveLeakedUnderFullOutcomesPerCaseRule": {
                "distinctAuthoritativeOutcomeRows": len(leaked_sorted),
                "diagnosticCaseReferences": leak_case_references,
                "diagnosticCasesWithAnyLeak": leak_cases,
                "rowsAtOrAfterEarliestDiagnosticOriginDate": len(
                    leaked_after_origin),
                "rowsBeforeEarliestDiagnosticOriginDate": len(
                    leaked_before_origin),
                "outcomeIdsSha256": _canonical_sha256(leaked_sorted),
                "outcomeIds": leaked_sorted,
                "dateCounts": dict(sorted(leaked_dates.items())),
            },
            "hardGuards": {
                "blockPoolOutcomeRowsAtOrAfterStaticCutoff": 0,
                "blockPoolOutcomeRowsAtOrAfterEarliestDiagnosticOriginDate": 0,
                "selectedHistoryRowsAtOrAfterStaticCutoff": selected_at_or_after_static,
                "selectedHistoryRowsAtOrAfterEarliestDiagnosticOriginDate": (
                    selected_at_or_after_origin),
                "selectedHistoryRowsEqualToCaseTargetOutcome": selected_equals_target,
                "allSelectedHistoryDatesStrictlyBeforeCaseOriginCutoff": (
                    selected_before_origin_cutoff),
                "moduleStrictDateCutoffNeverBeforeStaticCutoff": (
                    module_cutoff_not_before_static),
                "baselineLeagueMaxOutcomeDate": pool_max_date,
                "baselinePlayerPoolMaxOutcomeDate": player_max_date,
            },
        },
        "timingsSeconds": {
            "totalBlock": round(time.perf_counter() - block_start, 3),
            "baselineInit": round(baseline_init_seconds, 3),
            "predictionAndMetrics": round(prediction_metrics_seconds, 3),
            "leakAudit": round(leak_audit_seconds, 3),
        },
    }
    return arrays, block


def _run(args):
    started = time.perf_counter()
    dataset_dir = Path(args.dataset).resolve()
    output_dir = Path(args.output).resolve()
    paths = _manifest_paths(dataset_dir)
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"missing input {name}: {path}")

    timings = {}
    stage_start = time.perf_counter()
    dataset_manifest = _read_dataset_manifest(paths)
    feature_info = _validate_features(paths["features"], dataset_manifest)
    fold_defs = _fold_definitions(dataset_manifest)
    weights = dict(dataset_manifest["canonicalScoringWeights"]["primary"]["weights"])
    if dataset_manifest["canonicalScoringWeights"]["primary"]["scoringVersion"] != EXPECTED_SCORING_VERSION:
        raise ValueError("canonical primary scoringVersion mismatch")
    if dataset_manifest["canonicalScoringWeights"]["primary"]["leagueId"] != dataset_manifest["league"]:
        raise ValueError("canonical primary leagueId mismatch")
    timings["inputsAndManifestSeconds"] = round(time.perf_counter() - stage_start, 3)

    stage_start = time.perf_counter()
    outcomes = _load_outcomes(paths["outcomes"])
    timings["outcomesLoadSeconds"] = round(time.perf_counter() - stage_start, 3)

    stage_start = time.perf_counter()
    (
        by_fold,
        diagnostic_cases,
        dataset_split_counts,
        selected_split_counts,
        diagnostic_split_counts,
    ) = _select_cases(paths["cases"], fold_defs, dataset_manifest)
    timings["casesSelectSeconds"] = round(time.perf_counter() - stage_start, 3)

    fold_order = sorted(by_fold)
    counts_per_fold = {fold: len(by_fold[fold]) for fold in fold_order}
    total_cases = sum(counts_per_fold.values())
    if total_cases == 0:
        raise ValueError("no validation cases selected")

    offsets = {}
    cursor = 0
    for fold in fold_order:
        offsets[fold] = cursor
        cursor += counts_per_fold[fold]

    all_cases = [case for fold in fold_order for case in by_fold[fold]]
    case_ids = [case["caseId"] for case in all_cases]
    outcome_ids = [case["outcomeId"] for case in all_cases]
    target_dates = [case["targetDate"] for case in all_cases]
    folds_array = np.array(
        [fold for fold in fold_order for _ in by_fold[fold]], dtype=np.int8)
    seeds_array = np.array([case["seed"] for case in all_cases], dtype=np.uint64)

    # Validation: case ids unique; fold outcome-id hashes match the dataset
    # manifest; fold outcome sets are disjoint.
    if len(set(case_ids)) != total_cases:
        raise ValueError("duplicate caseId in selected validation cases")
    fold_outcome_id_sets = {}
    validation_report = {
        "foldSelectionRule": (
            "targetDate in [validationStart, validationEnd] inclusive from "
            "dataset manifest rollingFolds; windows unchanged"),
        "totalValidationCases": total_cases,
        "allCaseIdsUnique": True,
        "allOutcomeIdsPresent": True,
        "caseWeightsObserved": dict(sorted(Counter(
            str(round(case["caseWeight"], 6)) for case in all_cases).items())),
        "datasetSplitCounts": dict(sorted(selected_split_counts.items())),
        "perFold": {},
    }
    seen_outcome_ids_overall = set()
    for fold in fold_order:
        fold_cases = by_fold[fold]
        definition = fold_defs[fold]
        ids = {case["outcomeId"] for case in fold_cases}
        fold_outcome_id_sets[fold] = ids
        if ids & seen_outcome_ids_overall:
            raise ValueError(f"fold {fold} outcome ids overlap an earlier fold")
        seen_outcome_ids_overall |= ids
        for case in fold_cases:
            if case["outcomeId"] not in outcomes:
                raise ValueError(
                    f"missing outcome {case['outcomeId']} for case {case['caseId']}")
        computed_hash = _canonical_sha256(sorted(ids))
        if len(fold_cases) != definition["validationCaseCount"]:
            raise ValueError(
                f"fold {fold} case count {len(fold_cases)} != manifest "
                f"{definition['validationCaseCount']}")
        if len(ids) != definition["validationOutcomeCount"]:
            raise ValueError(
                f"fold {fold} outcome count {len(ids)} != manifest "
                f"{definition['validationOutcomeCount']}")
        if computed_hash != definition["validationOutcomeIdsSha256"]:
            raise ValueError(
                f"fold {fold} validationOutcomeIdsSha256 mismatch")
        validation_report["perFold"][str(fold)] = {
            "validationCaseCount": len(fold_cases),
            "validationUniqueOutcomeCount": len(ids),
            "validationOutcomeIdsSha256": computed_hash,
            "matchesDatasetManifest": True,
        }
    validation_report["totalUniqueOutcomes"] = len(seen_outcome_ids_overall)
    validation_report["foldOutcomeIdsDisjoint"] = True

    # Separate reserved-diagnostic block selection validation.
    diagnostic_ids = {case["outcomeId"] for case in diagnostic_cases}
    for case in diagnostic_cases:
        if case["outcomeId"] not in outcomes:
            raise ValueError(
                f"missing diagnostic outcome {case['outcomeId']} for case "
                f"{case['caseId']}")
    if len(diagnostic_cases) != EXPECTED_DIAGNOSTIC_CASE_COUNT:
        raise ValueError(
            f"diagnostic case count {len(diagnostic_cases)} != "
            f"{EXPECTED_DIAGNOSTIC_CASE_COUNT}")
    if len(diagnostic_ids) != EXPECTED_DIAGNOSTIC_OUTCOME_COUNT:
        raise ValueError(
            f"diagnostic outcome count {len(diagnostic_ids)} != "
            f"{EXPECTED_DIAGNOSTIC_OUTCOME_COUNT}")
    diagnostic_outcome_ids_sha = _canonical_sha256(sorted(diagnostic_ids))
    if diagnostic_outcome_ids_sha != EXPECTED_DIAGNOSTIC_OUTCOME_IDS_SHA256:
        raise ValueError("diagnostic outcomeIds SHA-256 mismatch")
    if len({case["caseId"] for case in diagnostic_cases}) != len(diagnostic_cases):
        raise ValueError("duplicate caseId in diagnostic cases")
    if diagnostic_ids & seen_outcome_ids_overall:
        raise ValueError("diagnostic outcome ids overlap fold validation ids")

    stage_start = time.perf_counter()
    outcome_info, outcome_bucket_counts = _build_outcome_info(outcomes, weights)
    timings["outcomeInfoSeconds"] = round(time.perf_counter() - stage_start, 3)

    # Full-outcome baseline is used only for the counterfactual leak audit.
    stage_start = time.perf_counter()
    full_baseline = mr.RecentEmpiricalBaseline(outcomes, scoring_weights=weights)
    expected_full_eligible = sum(
        1 for info in outcome_info.values()
        if info["authoritativePlayed"] and info["actual"] is not None)
    if len(full_baseline.league) != expected_full_eligible:
        raise ValueError(
            "full baseline eligible count disagrees with precomputed outcome info: "
            f"{len(full_baseline.league)} != {expected_full_eligible}")
    timings["fullBaselineInitSeconds"] = round(time.perf_counter() - stage_start, 3)

    score_draws = np.empty((total_cases, DRAW_COUNT), dtype=np.float32)
    coverage_status = [""] * total_cases
    coverage_source = [""] * total_cases
    module_strict_cutoffs = [""] * total_cases
    fold_static_cutoffs = [""] * total_cases
    latest_selected_dates = [""] * total_cases
    history_outcomes = np.empty(total_cases, dtype=np.int32)
    sampled_candidates = np.empty(total_cases, dtype=np.int32)

    fold_manifests = {}
    overall_metric_acc = _new_metric_accumulator()
    overall_coverage_status = Counter()
    overall_coverage_source = Counter()
    overall_evidence_bucket_cases = Counter()
    total_metric_cases = 0

    for fold in fold_order:
        fold_start = time.perf_counter()
        definition = fold_defs[fold]
        fold_cases = by_fold[fold]
        start = offsets[fold]
        end = start + len(fold_cases)

        origins = [replay.parse_timestamp(case["origin"]) for case in fold_cases]
        earliest_origin_dt = min(origins)
        earliest_origin = earliest_origin_dt.isoformat()
        earliest_origin_date = earliest_origin_dt.date().isoformat()
        earliest_origin_cutoff_exclusive = replay.known_date_bound(
            earliest_origin, None, policy="strict")
        legacy_train_end = str(definition["trainEnd"])[:10]
        legacy_exclusive = (
            _parse_date(legacy_train_end) + timedelta(days=1)).isoformat()
        static_cutoff_exclusive = min(
            earliest_origin_cutoff_exclusive, legacy_exclusive)
        static_cutoff_inclusive = (
            _parse_date(static_cutoff_exclusive) - timedelta(days=1)).isoformat()
        if static_cutoff_exclusive <= earliest_origin_date:
            pass
        else:
            raise ValueError(
                f"fold {fold} static cutoff {static_cutoff_exclusive} is not "
                f"strictly before earliest origin date {earliest_origin_date}")
        if static_cutoff_exclusive == earliest_origin_cutoff_exclusive:
            static_cutoff_source = "earliestValidationOriginStrictBound"
        else:
            static_cutoff_source = "legacyTrainEnd"

        # Fold-static pre-filter: the module must never see these rows.
        fold_outcomes = {
            outcome_id: outcome for outcome_id, outcome in outcomes.items()
            if outcome_info[outcome_id]["targetDate"] < static_cutoff_exclusive
        }
        pool_rows_at_or_after_static = sum(
            1 for outcome_id in fold_outcomes
            if outcome_info[outcome_id]["targetDate"] >= static_cutoff_exclusive)
        pool_rows_at_or_after_origin_date = sum(
            1 for outcome_id in fold_outcomes
            if outcome_info[outcome_id]["targetDate"] >= earliest_origin_date)
        if pool_rows_at_or_after_static or pool_rows_at_or_after_origin_date:
            raise ValueError(f"fold {fold} pool guard failed")

        baseline_start = time.perf_counter()
        baseline = mr.RecentEmpiricalBaseline(
            fold_outcomes, scoring_weights=weights)
        baseline_init_seconds = time.perf_counter() - baseline_start
        if not baseline.league:
            raise ValueError(f"fold {fold} baseline has no eligible history")
        pool_max_date = max(entry["date"] for entry in baseline.league)
        player_max_date = max(
            (entry["date"] for rows in baseline.by_player.values() for entry in rows),
            default=None)
        if pool_max_date >= static_cutoff_exclusive:
            raise ValueError(f"fold {fold} baseline league sees too-new outcome")
        if pool_max_date >= earliest_origin_date:
            raise ValueError(
                f"fold {fold} baseline league sees outcome at/after earliest origin")
        if player_max_date is not None and player_max_date >= static_cutoff_exclusive:
            raise ValueError(f"fold {fold} baseline player pool sees too-new outcome")

        expected_eligible = sum(
            1 for outcome_id, info in outcome_info.items()
            if info["targetDate"] < static_cutoff_exclusive
            and info["authoritativePlayed"] and info["actual"] is not None)
        if len(baseline.league) != expected_eligible:
            raise ValueError(
                f"fold {fold} baseline eligible count {len(baseline.league)} "
                f"!= precomputed {expected_eligible}")

        training_bucket_counts = Counter()
        for info in outcome_info.values():
            if info["targetDate"] < static_cutoff_exclusive:
                training_bucket_counts[info["evidenceBucket"]] += 1

        unique_fold_outcome_ids = sorted(fold_outcome_id_sets[fold])
        fold_evidence_bucket_unique = Counter(
            outcome_info[outcome_id]["evidenceBucket"]
            for outcome_id in unique_fold_outcome_ids)
        fold_evidence_bucket_cases = Counter()
        fold_metric_outcomes = set()
        fold_metric_acc = _new_metric_accumulator()
        coverage_status_counts = Counter()
        coverage_source_counts = Counter()
        sampled_candidates_counts = Counter()
        history_min = None
        history_max = None
        history_sum = 0.0
        latest_date_min = None
        latest_date_max = None
        module_cutoff_min = None
        module_cutoff_max = None
        selected_at_or_after_static = 0
        selected_at_or_after_origin = 0
        selected_equals_target = 0
        module_cutoff_not_before_static = True
        selected_before_origin_cutoff = True

        prediction_metrics_start = time.perf_counter()
        for index, case in enumerate(fold_cases):
            global_index = start + index
            expected_bound = replay.known_date_bound(
                replay.canonical_origin(case["origin"]),
                case.get("targetDate"), policy="strict")
            if case.get("knownDateBound") is not None and \
                    case["knownDateBound"] != expected_bound:
                raise ValueError(
                    f"case {case['caseId']} knownDateBound disagrees with "
                    "module strict origin bound")

            result = baseline.predict(
                case, DRAW_COUNT, int(case["seed"]), weights)
            if result is None:
                raise RuntimeError(
                    f"baseline returned unavailable for case {case['caseId']}; "
                    "refusing to fabricate draws")
            provenance = result["provenance"]
            if provenance.get("strictDateCutoff") != expected_bound:
                raise ValueError(
                    f"case {case['caseId']} provenance cutoff disagrees")
            if expected_bound < static_cutoff_exclusive:
                raise ValueError(
                    f"case {case['caseId']} origin bound precedes static cutoff")
            module_cutoff_not_before_static = (
                module_cutoff_not_before_static
                and expected_bound >= static_cutoff_exclusive)
            module_cutoff_min = (
                expected_bound if module_cutoff_min is None
                else min(module_cutoff_min, expected_bound))
            module_cutoff_max = (
                expected_bound if module_cutoff_max is None
                else max(module_cutoff_max, expected_bound))

            selected_rows, expected_source, expected_status = _select_history_rows(
                baseline, case, expected_bound)
            if not selected_rows:
                raise RuntimeError(
                    f"fold {fold} case {case['caseId']} has no selected history")
            if provenance.get("source") != expected_source:
                raise ValueError(
                    f"case {case['caseId']} source disagrees with selection")
            if result["coverage"].get("source") != expected_source:
                raise ValueError(
                    f"case {case['caseId']} coverage source disagrees")
            if result["coverage"].get("status") != expected_status:
                raise ValueError(
                    f"case {case['caseId']} coverage status disagrees")
            if int(provenance.get("sampledCandidates", -1)) != len(selected_rows):
                raise ValueError(
                    f"case {case['caseId']} sampledCandidates disagrees")
            if int(provenance.get("historyOutcomes", -1)) != len(selected_rows):
                raise ValueError(
                    f"case {case['caseId']} historyOutcomes disagrees")
            selected_dates = [entry["date"] for entry in selected_rows]
            if any(date >= expected_bound for date in selected_dates):
                selected_before_origin_cutoff = False
            selected_at_or_after_static += sum(
                1 for date in selected_dates if date >= static_cutoff_exclusive)
            selected_at_or_after_origin += sum(
                1 for date in selected_dates if date >= earliest_origin_date)
            if any(entry["outcomeId"] == case["outcomeId"]
                   for entry in selected_rows):
                selected_equals_target += 1
            latest_date = max(selected_dates)
            latest_selected_dates[global_index] = latest_date
            latest_date_min = (
                latest_date if latest_date_min is None
                else min(latest_date_min, latest_date))
            latest_date_max = (
                latest_date if latest_date_max is None
                else max(latest_date_max, latest_date))

            draws = np.asarray(result["scoreDraws"], dtype=np.float32)
            if draws.shape != (DRAW_COUNT,):
                raise ValueError(
                    f"case {case['caseId']} draw shape {draws.shape}")
            if not np.all(np.isfinite(draws)):
                raise ValueError(
                    f"case {case['caseId']} contains non-finite draws")
            score_draws[global_index] = draws
            coverage_status[global_index] = result["coverage"]["status"]
            coverage_source[global_index] = result["coverage"]["source"]
            module_strict_cutoffs[global_index] = expected_bound
            fold_static_cutoffs[global_index] = static_cutoff_exclusive
            history_outcomes[global_index] = int(provenance["historyOutcomes"])
            sampled_candidates[global_index] = int(provenance["sampledCandidates"])

            coverage_status_counts[result["coverage"]["status"]] += 1
            coverage_source_counts[result["coverage"]["source"]] += 1
            sampled_candidates_counts[int(provenance["sampledCandidates"])] += 1
            history_value = int(provenance["historyOutcomes"])
            history_min = history_value if history_min is None else min(history_min, history_value)
            history_max = history_value if history_max is None else max(history_max, history_value)
            history_sum += history_value

            outcome_info_entry = outcome_info[case["outcomeId"]]
            fold_evidence_bucket_cases[outcome_info_entry["evidenceBucket"]] += 1
            if outcome_info_entry["actual"] is not None:
                metrics = mr.case_score_metrics(
                    draws, outcome_info_entry["actual"], METRIC_THRESHOLDS,
                    strict=True)
                _accumulate_metrics(fold_metric_acc, draws, outcome_info_entry["actual"], metrics)
                _accumulate_metrics(
                    overall_metric_acc, draws, outcome_info_entry["actual"], metrics)
                fold_metric_outcomes.add(case["outcomeId"])
                total_metric_cases += 1

        prediction_metrics_seconds = time.perf_counter() - prediction_metrics_start

        # Counterfactual leak audit: use the full-outcome baseline and the same
        # per-case origin bounds the real run used.  Any selected row at or
        # after the fold static cutoff would have been visible without the
        # pre-filter.
        leak_start = time.perf_counter()
        leaked_ids = set()
        leak_case_references = 0
        leak_cases = 0
        for index, case in enumerate(fold_cases):
            bound = module_strict_cutoffs[start + index]
            selected_rows, _source, _status = _select_history_rows(
                full_baseline, case, bound)
            leaked_rows = [
                entry for entry in selected_rows
                if entry["date"] >= static_cutoff_exclusive]
            if not leaked_rows:
                continue
            leak_cases += 1
            leak_case_references += len(leaked_rows)
            for entry in leaked_rows:
                leaked_ids.add(str(entry["outcomeId"]))
        leaked_sorted = sorted(leaked_ids)
        leaked_dates = Counter(
            outcome_info[outcome_id]["targetDate"] for outcome_id in leaked_sorted)
        leaked_after_origin = sorted(
            outcome_id for outcome_id in leaked_sorted
            if outcome_info[outcome_id]["targetDate"] >= earliest_origin_date)
        leaked_before_origin = sorted(
            outcome_id for outcome_id in leaked_sorted
            if outcome_info[outcome_id]["targetDate"] < earliest_origin_date)
        leaked_through_legacy = sorted(
            outcome_id for outcome_id in leaked_sorted
            if outcome_info[outcome_id]["targetDate"] <= legacy_train_end)
        leaked_after_legacy = sorted(
            outcome_id for outcome_id in leaked_sorted
            if outcome_info[outcome_id]["targetDate"] > legacy_train_end)
        legacy_gap_all = [
            outcome_id for outcome_id, info in outcome_info.items()
            if static_cutoff_exclusive <= info["targetDate"] <= legacy_train_end]
        legacy_gap_authoritative = [
            outcome_id for outcome_id in legacy_gap_all
            if outcome_info[outcome_id]["authoritativePlayed"]
            and outcome_info[outcome_id]["actual"] is not None]
        between_legacy_and_origin = [
            outcome_id for outcome_id, info in outcome_info.items()
            if legacy_train_end < info["targetDate"] < earliest_origin_date]
        leak_audit_seconds = time.perf_counter() - leak_start

        if selected_at_or_after_static or selected_at_or_after_origin or selected_equals_target:
            raise ValueError(f"fold {fold} selected-history guard failed")
        if not module_cutoff_not_before_static or not selected_before_origin_cutoff:
            raise ValueError(f"fold {fold} origin-cutoff guard failed")
        if pool_rows_at_or_after_static or pool_rows_at_or_after_origin_date:
            raise ValueError(f"fold {fold} pool guard failed")

        fold_metric_acc["outcomes"] = fold_metric_outcomes
        fold_metrics = _finalize_metrics(
            fold_metric_acc, cases=fold_metric_acc["cases"],
            distinct_outcomes=len(fold_metric_outcomes))
        fold_metrics["weightedByCaseWeight"] = False
        fold_metrics["metricScope"] = (
            "cases whose outcome has authoritative verified-played scoring "
            "evidence and a finite primary-score actual; provisional/DNP/"
            "unavailable rows excluded, never zero-filled")
        fold_metrics["thresholds"] = list(METRIC_THRESHOLDS)
        fold_metrics["thresholdStrictRule"] = "FPTS > threshold (ties do not beat)"

        overall_coverage_status.update(coverage_status_counts)
        overall_coverage_source.update(coverage_source_counts)
        overall_evidence_bucket_cases.update(fold_evidence_bucket_cases)

        coverage_total = len(fold_cases)
        fold_manifest = {
            "fold": fold,
            "validationDateWindow": {
                "start": definition["validationStart"],
                "end": definition["validationEnd"],
                "targetDateRule": "inclusive",
            },
            "legacyManifestCounts": {
                "trainingCaseCount": definition["trainingCaseCount"],
                "trainingOutcomeCount": definition["trainingOutcomeCount"],
                "trainingOutcomeIdsSha256": definition["trainingOutcomeIdsSha256"],
                "validationCaseCount": definition["validationCaseCount"],
                "validationOutcomeCount": definition["validationOutcomeCount"],
                "validationOutcomeIdsSha256": definition["validationOutcomeIdsSha256"],
                "trainCutoff": definition["trainCutoff"],
                "trainEnd": definition["trainEnd"],
            },
            "counts": {
                "validationCases": len(fold_cases),
                "validationUniqueOutcomes": len(unique_fold_outcome_ids),
                "datasetSplitCounts": dict(sorted(Counter(
                    case["split"] for case in fold_cases).items())),
                "caseWeightsObserved": dict(sorted(Counter(
                    str(round(case["caseWeight"], 6))
                    for case in fold_cases).items())),
                "outcomeEvidenceBucketCases": dict(
                    sorted(fold_evidence_bucket_cases.items())),
                "outcomeEvidenceBucketUniqueOutcomes": dict(
                    sorted(fold_evidence_bucket_unique.items())),
                "metricScoreableCases": int(fold_metric_acc["cases"]),
                "metricScoreableUniqueOutcomes": len(fold_metric_outcomes),
                "metricExcludedCases": int(
                    len(fold_cases) - fold_metric_acc["cases"]),
            },
            "evidenceCutoffs": {
                "legacyTrainEndInclusive": legacy_train_end,
                "earliestValidationOrigin": earliest_origin,
                "earliestValidationOriginDateUtc": earliest_origin_date,
                "earliestOriginStrictBoundExclusive": earliest_origin_cutoff_exclusive,
                "staticEvidenceCutoffExclusive": static_cutoff_exclusive,
                "staticEvidenceCutoffInclusive": static_cutoff_inclusive,
                "staticCutoffSource": static_cutoff_source,
                "moduleStrictDateCutoffMinAcrossCases": module_cutoff_min,
                "moduleStrictDateCutoffMaxAcrossCases": module_cutoff_max,
                "latestSelectedHistoryDateMin": latest_date_min,
                "latestSelectedHistoryDateMax": latest_date_max,
            },
            "baselineHistoryCounts": {
                "outcomeRowsBeforeStaticCutoff": int(
                    sum(1 for info in outcome_info.values()
                        if info["targetDate"] < static_cutoff_exclusive)),
                "authoritativeScoreableOutcomesBeforeStaticCutoff": int(
                    training_bucket_counts.get("authoritativePlayed", 0)),
                "provisionalPlayedOutcomesBeforeStaticCutoff": int(
                    training_bucket_counts.get("provisionalPlayed", 0)),
                "verifiedDnpOutcomesBeforeStaticCutoff": int(
                    training_bucket_counts.get("verified_dnp", 0)),
                "otherOutcomesBeforeStaticCutoff": int(
                    sum(count for bucket, count in training_bucket_counts.items()
                        if bucket not in {
                            "authoritativePlayed", "provisionalPlayed",
                            "verified_dnp"})),
                "baselineHistoryOutcomes": int(len(baseline.league)),
                "baselineHistoryPlayers": int(len(baseline.by_player)),
                "baselineExcludedEntries": int(baseline.excluded_entries),
                "baselineProvisionalEntries": int(len(baseline.provisional_entries)),
            },
            "coverage": {
                "statusCounts": dict(sorted(coverage_status_counts.items())),
                "sourceCounts": dict(sorted(coverage_source_counts.items())),
                "usableFraction": _round(
                    coverage_status_counts.get("usable", 0) / coverage_total),
                "fallbackFraction": _round(
                    coverage_status_counts.get("fallback", 0) / coverage_total),
                "historyOutcomesMin": history_min,
                "historyOutcomesMax": history_max,
                "historyOutcomesMean": _round(history_sum / coverage_total),
                "sampledCandidatesCounts": dict(
                    sorted(sampled_candidates_counts.items())),
            },
            "metrics": fold_metrics,
            "leakAudit": {
                "description": (
                    "Counterfactual full-outcomes selection using the same "
                    "per-case origin bounds as the real run; rows listed would "
                    "have been selected by RecentEmpiricalBaseline without the "
                    "fold-static pre-filter, and were excluded by it."),
                "legacyTrainEndGap": {
                    "range": [static_cutoff_exclusive, legacy_train_end],
                    "allOutcomeRows": len(legacy_gap_all),
                    "authoritativeScoreableOutcomeRows": len(legacy_gap_authoritative),
                    "note": (
                        "Rows in this gap would be included by a baseline "
                        "statically cut at legacy trainEnd but are excluded by "
                        "the origin-bound pre-filter."),
                },
                "betweenLegacyTrainEndAndEarliestOriginOutcomeRows": len(
                    between_legacy_and_origin),
                "wouldHaveLeakedUnderFullOutcomesPerCaseRule": {
                    "distinctAuthoritativeOutcomeRows": len(leaked_sorted),
                    "validationCaseReferences": leak_case_references,
                    "validationCasesWithAnyLeak": leak_cases,
                    "rowsAtOrAfterEarliestValidationOriginDate": len(
                        leaked_after_origin),
                    "rowsBeforeEarliestValidationOriginDate": len(
                        leaked_before_origin),
                    "rowsThroughLegacyTrainEnd": len(leaked_through_legacy),
                    "rowsAfterLegacyTrainEnd": len(leaked_after_legacy),
                    "outcomeIdsSha256": _canonical_sha256(leaked_sorted),
                    "outcomeIds": leaked_sorted,
                    "dateCounts": dict(sorted(leaked_dates.items())),
                },
                "hardGuards": {
                    "foldPoolOutcomeRowsAtOrAfterStaticCutoff": 0,
                    "foldPoolOutcomeRowsAtOrAfterEarliestValidationOriginDate": 0,
                    "selectedHistoryRowsAtOrAfterStaticCutoff": selected_at_or_after_static,
                    "selectedHistoryRowsAtOrAfterEarliestValidationOriginDate": (
                        selected_at_or_after_origin),
                    "selectedHistoryRowsEqualToCaseTargetOutcome": selected_equals_target,
                    "allSelectedHistoryDatesStrictlyBeforeCaseOriginCutoff": (
                        selected_before_origin_cutoff),
                    "moduleStrictDateCutoffNeverBeforeStaticCutoff": (
                        module_cutoff_not_before_static),
                    "baselineLeagueMaxOutcomeDate": pool_max_date,
                    "baselinePlayerPoolMaxOutcomeDate": player_max_date,
                },
            },
            "timingsSeconds": {
                "totalFold": None,
                "baselineInit": round(baseline_init_seconds, 3),
                "predictionAndMetrics": round(prediction_metrics_seconds, 3),
                "leakAudit": round(leak_audit_seconds, 3),
            },
        }
        fold_manifest["timingsSeconds"]["totalFold"] = round(
            time.perf_counter() - fold_start, 3)
        fold_manifests[str(fold)] = fold_manifest
        print(
            f"fold {fold}: cases={len(fold_cases)} "
            f"metricCases={fold_metric_acc['cases']} "
            f"staticCutoff={static_cutoff_exclusive} "
            f"usable={coverage_status_counts.get('usable', 0)} "
            f"fallback={coverage_status_counts.get('fallback', 0)} "
            f"leakRows={len(leaked_sorted)} "
            f"seconds={fold_manifest['timingsSeconds']['totalFold']}",
            flush=True)

    # Separate reserved-diagnostic block (Dec 1-15, 2026).  It is intentionally
    # kept out of the folds 1-6 predictions file and has its own aligned NPZ.
    stage_start = time.perf_counter()
    reserved_thresholds = tuple(float(value) for value in (
        dataset_manifest.get("frozenThresholds", {})
        .get("reserved_diagnostic", {})
        .get("thresholds") or RESERVED_DIAGNOSTIC_THRESHOLDS))
    if reserved_thresholds != RESERVED_DIAGNOSTIC_THRESHOLDS:
        raise ValueError(
            f"unexpected reserved_diagnostic thresholds {reserved_thresholds}")
    diagnostic_arrays, diagnostic_block = _run_diagnostic_block(
        diagnostic_cases,
        outcomes=outcomes,
        outcome_info=outcome_info,
        full_baseline=full_baseline,
        weights=weights,
        dataset_manifest=dataset_manifest,
        reserved_thresholds=reserved_thresholds,
    )
    timings["diagnosticBlockSeconds"] = round(
        time.perf_counter() - stage_start, 3)
    print(
        f"diagnostic: cases={len(diagnostic_cases)} "
        f"metricCases={diagnostic_block['metrics']['cases']} "
        f"staticCutoff="
        f"{diagnostic_block['evidenceCutoffs']['staticEvidenceCutoffExclusive']} "
        f"usable={diagnostic_block['coverage']['statusCounts'].get('usable', 0)} "
        f"fallback={diagnostic_block['coverage']['statusCounts'].get('fallback', 0)} "
        f"leakRows="
        f"{diagnostic_block['leakAudit']['wouldHaveLeakedUnderFullOutcomesPerCaseRule']['distinctAuthoritativeOutcomeRows']} "
        f"seconds={diagnostic_block['timingsSeconds']['totalBlock']}",
        flush=True)

    overall_metrics = _finalize_metrics(
        overall_metric_acc, cases=overall_metric_acc["cases"],
        distinct_outcomes=len({
            case["outcomeId"] for case in all_cases
            if outcome_info[case["outcomeId"]]["actual"] is not None
        }))
    overall_metrics["weightedByCaseWeight"] = False
    overall_metrics["metricScope"] = (
        "all folds combined; authoritative verified-played scoring evidence "
        "only; provisional/DNP/unavailable rows excluded, never zero-filled")
    overall_metrics["thresholds"] = list(METRIC_THRESHOLDS)
    overall_metrics["thresholdStrictRule"] = "FPTS > threshold (ties do not beat)"

    stage_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.npz"
    arrays = {
        "caseIds": np.asarray(case_ids, dtype=str),
        "outcomeIds": np.asarray(outcome_ids, dtype=str),
        "targetDates": np.asarray(target_dates, dtype=str),
        "folds": folds_array,
        "seeds": seeds_array,
        "scoreDraws": score_draws,
        "coverageStatus": np.asarray(coverage_status, dtype=str),
        "coverageSource": np.asarray(coverage_source, dtype=str),
        "historyOutcomes": history_outcomes,
        "sampledCandidates": sampled_candidates,
        "moduleStrictDateCutoff": np.asarray(module_strict_cutoffs, dtype=str),
        "foldStaticEvidenceCutoffExclusive": np.asarray(
            fold_static_cutoffs, dtype=str),
        "latestSelectedHistoryDate": np.asarray(
            latest_selected_dates, dtype=str),
        "baselineKind": np.asarray(mr.EMPIRICAL_BASELINE_KIND, dtype=str),
        "baselineLabel": np.asarray(mr.EMPIRICAL_BASELINE_LABEL, dtype=str),
        "scoringVersion": np.asarray(EXPECTED_SCORING_VERSION, dtype=str),
        "drawCount": np.asarray(DRAW_COUNT, dtype=np.int32),
        "metricThresholds": np.asarray(METRIC_THRESHOLDS, dtype=np.float64),
    }
    for name, array in arrays.items():
        if array.dtype == object:
            raise ValueError(f"output array {name} unexpectedly uses object dtype")
    np.savez_compressed(predictions_path, **arrays)
    predictions_sha256 = _sha256_file(predictions_path)
    timings["outputsSaveSeconds"] = round(time.perf_counter() - stage_start, 3)

    # Re-open the written file for a final shape/dtype/finiteness check.
    with np.load(predictions_path, allow_pickle=False) as saved:
        saved_keys = list(saved.files)
        saved_shapes = {key: list(saved[key].shape) for key in saved_keys}
        saved_dtypes = {key: str(saved[key].dtype) for key in saved_keys}
        if saved["scoreDraws"].shape != (total_cases, DRAW_COUNT):
            raise ValueError("saved scoreDraws shape mismatch")
        if saved["scoreDraws"].dtype != np.float32:
            raise ValueError("saved scoreDraws is not float32")
        if not np.all(np.isfinite(saved["scoreDraws"])):
            raise ValueError("saved scoreDraws contains non-finite values")
        if len(set(saved["caseIds"].tolist())) != total_cases:
            raise ValueError("saved caseIds are not unique")
        if not (saved["folds"].min() == 1 and saved["folds"].max() == 6):
            raise ValueError("saved folds range mismatch")
        for key in ("caseIds", "outcomeIds", "targetDates", "folds", "seeds",
                    "scoreDraws", "coverageStatus", "coverageSource",
                    "moduleStrictDateCutoff", "foldStaticEvidenceCutoffExclusive"):
            if len(saved[key]) != total_cases:
                raise ValueError(f"saved array {key} length mismatch")
        saved_forecast_basis = saved["baselineKind"].item() if "baselineKind" in saved else None

    diagnostic_save_start = time.perf_counter()
    diagnostic_path = output_dir / "diagnostic-predictions.npz"
    np.savez_compressed(diagnostic_path, **diagnostic_arrays)
    diagnostic_sha256 = _sha256_file(diagnostic_path)
    with np.load(diagnostic_path, allow_pickle=False) as saved_diagnostic:
        diagnostic_keys = list(saved_diagnostic.files)
        diagnostic_shapes = {
            key: list(saved_diagnostic[key].shape) for key in diagnostic_keys}
        diagnostic_dtypes = {
            key: str(saved_diagnostic[key].dtype) for key in diagnostic_keys}
        if saved_diagnostic["scoreDraws"].shape != (
                EXPECTED_DIAGNOSTIC_CASE_COUNT, DRAW_COUNT):
            raise ValueError("saved diagnostic scoreDraws shape mismatch")
        if saved_diagnostic["scoreDraws"].dtype != np.float32:
            raise ValueError("saved diagnostic scoreDraws is not float32")
        if not np.all(np.isfinite(saved_diagnostic["scoreDraws"])):
            raise ValueError("saved diagnostic scoreDraws contains non-finite values")
        if len(set(saved_diagnostic["caseIds"].tolist())) != (
                EXPECTED_DIAGNOSTIC_CASE_COUNT):
            raise ValueError("saved diagnostic caseIds are not unique")
        for key in ("caseIds", "outcomeIds", "targetDates", "seeds",
                    "scoreDraws", "coverageStatus", "coverageSource",
                    "moduleStrictDateCutoff",
                    "foldStaticEvidenceCutoffExclusive",
                    "latestSelectedHistoryDate"):
            if len(saved_diagnostic[key]) != EXPECTED_DIAGNOSTIC_CASE_COUNT:
                raise ValueError(f"saved diagnostic array {key} length mismatch")
    diagnostic_array_hashes = {
        "caseIdsSha256": _canonical_sha256([
            str(value) for value in diagnostic_arrays["caseIds"]]),
        "outcomeIdsSha256": _canonical_sha256([
            str(value) for value in diagnostic_arrays["outcomeIds"]]),
        "targetDatesSha256": _canonical_sha256([
            str(value) for value in diagnostic_arrays["targetDates"]]),
        "seedsSha256": _canonical_sha256([
            int(value) for value in diagnostic_arrays["seeds"]]),
        "scoreDrawsSha256": _array_sha256(diagnostic_arrays["scoreDraws"]),
    }
    diagnostic_block["outputs"] = {
        "directory": str(output_dir),
        "predictionsFile": "diagnostic-predictions.npz",
        "predictionsSha256": diagnostic_sha256,
        "predictionsBytes": diagnostic_path.stat().st_size,
        "npzKeys": diagnostic_keys,
        "arrayShapes": diagnostic_shapes,
        "arrayDtypes": diagnostic_dtypes,
        "arrayHashes": diagnostic_array_hashes,
        "alignedOrder": (
            "targetDate 2026-12-01..2026-12-15 (split "
            "reserved_diagnostic), cases.jsonl.gz input order"),
    }
    timings["diagnosticOutputsSaveSeconds"] = round(
        time.perf_counter() - diagnostic_save_start, 3)

    environment = _source_versions()
    source_hashes = _source_file_hashes()
    git_info = _git_info()
    dataset_files_sha = {
        "cases.jsonl.gz": _sha256_file(paths["cases"]),
        "outcomes.jsonl.gz": _sha256_file(paths["outcomes"]),
        "features.npz": _sha256_file(paths["features"]),
        "manifest.json": _sha256_file(paths["manifest"]),
    }
    weights_sha = _canonical_sha256(weights)
    output_array_hashes = {
        "caseIdsSha256": _canonical_sha256([str(value) for value in case_ids]),
        "outcomeIdsSha256": _canonical_sha256([str(value) for value in outcome_ids]),
        "targetDatesSha256": _canonical_sha256([str(value) for value in target_dates]),
        "seedsSha256": _canonical_sha256([int(value) for value in seeds_array]),
        "foldsSha256": _canonical_sha256([int(value) for value in folds_array]),
        "scoreDrawsSha256": _array_sha256(score_draws),
    }

    manifest_out = {
        "artifactKind": ARTIFACT_KIND,
        "artifactVersion": ARTIFACT_VERSION,
        "createdAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "role": {
            "classification": "recent_score_reference_diagnostic_only",
            "label": "recent-score reference / diagnostic only",
            "explanation": (
                "Part II recent-empirical score baseline, explicitly NOT the "
                "released production model. Do not use as a production "
                "comparator, fitted forecast, or authoritative production "
                "reference."),
            "diagnosticOnly": True,
            "authoritative": False,
            "productionEquivalent": False,
            "verifiedProduction": False,
            "releasedProductionModel": False,
            "modelClass": "fantasy_projections.ml_replay.RecentEmpiricalBaseline",
            "modelKind": mr.EMPIRICAL_BASELINE_KIND,
            "modelLabel": mr.EMPIRICAL_BASELINE_LABEL,
        },
        "dataset": {
            "path": str(dataset_dir),
            "datasetVersion": dataset_manifest.get("datasetVersion"),
            "featureVersion": dataset_manifest.get("featureVersion"),
            "featureContractVersion": dataset_manifest.get("featureContractVersion"),
            "scoringVersion": dataset_manifest.get("scoringVersion"),
            "league": dataset_manifest.get("league"),
            "caseCount": dataset_manifest.get("source", {}).get(
                "builderSummaries", {}).get("cases"),
            "outcomeRecordCount": len(outcomes),
            "featureInfo": feature_info,
            "manifestFeatureColumnsSha256": dataset_manifest.get(
                "featureColumnsSha256"),
            "filesSha256": dataset_files_sha,
            "caseIdRule": dataset_manifest.get("caseIdRule"),
            "outcomeIdRule": dataset_manifest.get("outcomeIdRule"),
            "splitCounts": dataset_split_counts,
            "selectedValidationSplitCounts": selected_split_counts,
            "selectedDiagnosticSplitCounts": diagnostic_split_counts,
        },
        "scoring": {
            "source": "dataset manifest canonicalScoringWeights.primary",
            "leagueId": dataset_manifest["canonicalScoringWeights"]["primary"]["leagueId"],
            "scoringVersion": dataset_manifest["canonicalScoringWeights"]["primary"]["scoringVersion"],
            "weights": weights,
            "weightsSha256": weights_sha,
        },
        "sampling": {
            "drawCount": DRAW_COUNT,
            "seedRule": "case.seed passed unchanged to RecentEmpiricalBaseline.predict",
            "moduleRngRule": (
                "RecentEmpiricalBaseline uses replay.paired_seed(seed, "
                "'empirical-baseline') and np.random.default_rng; all draws are "
                "deterministic and independent of the evaluation outcome"),
            "drawsDtype": "float32",
            "historyRule": (
                "existing module eligibility: authoritative verified-played "
                "outcome scoring lines strictly before the per-case origin "
                "strict date bound; last 20 player rows, otherwise last 200 "
                "league rows; no minutes/zero fabrication"),
            "foldStaticCutoffRule": (
                "targetDate < staticEvidenceCutoffExclusive = min("
                "module strict bound of earliest validation origin, legacy "
                "trainEnd + 1 day); module per-case origin bound remains "
                "active; static cutoff is more restrictive"),
            "validationDateWindows": "unchanged targetDate validationStart..validationEnd",
        },
        "foldSelection": validation_report,
        "folds": fold_manifests,
        "diagnostic": diagnostic_block,
        "overall": {
            "cases": total_cases,
            "uniqueOutcomes": len(seen_outcome_ids_overall),
            "coverageStatusCounts": dict(sorted(overall_coverage_status.items())),
            "coverageSourceCounts": dict(sorted(overall_coverage_source.items())),
            "outcomeEvidenceBucketCases": dict(
                sorted(overall_evidence_bucket_cases.items())),
            "metrics": overall_metrics,
        },
        "outputs": {
            "directory": str(output_dir),
            "predictionsFile": "predictions.npz",
            "predictionsSha256": predictions_sha256,
            "predictionsBytes": predictions_path.stat().st_size,
            "npzKeys": saved_keys,
            "arrayShapes": saved_shapes,
            "arrayDtypes": saved_dtypes,
            "arrayHashes": output_array_hashes,
            "alignedOrder": (
                "fold ascending (1..6), then dataset cases.jsonl.gz input "
                "order within each fold"),
            "baselineKindScalar": saved_forecast_basis,
            "diagnosticPredictionsFile": "diagnostic-predictions.npz",
            "diagnosticPredictionsSha256": diagnostic_sha256,
            "diagnosticPredictionsBytes": diagnostic_path.stat().st_size,
        },
        "environment": {
            "packageVersions": environment,
            "sourceFilesSha256": source_hashes,
            "git": git_info,
        },
        "timingsSeconds": {
            **timings,
            "totalRun": round(time.perf_counter() - started, 3),
        },
        "commands": {
            "workingDirectory": str(PROJECT_ROOT),
            "environment": "PYTHONDONTWRITEBYTECODE=1",
            "interpreter": str(Path(sys.executable).resolve()),
            "argv": list(sys.argv),
        },
        "limitations": [
            "RecentEmpiricalBaseline is a diagnostic recent-score reference, not the released production model and not an authoritative production comparator.",
            "Predictions are score-conditioned-on-appearance distributions; the baseline does not model DNP/non-appearance probability.",
            "Metrics use only outcomes with authoritative verified-played scoring evidence. Provisional/unverified and DNP rows are excluded, not zero-filled.",
            "Fold-static cutoffs intentionally remove in-window rolling updates; only outcomes strictly before each fold cutoff are visible to that fold baseline.",
            "Fold 5 legacy trainEnd (2026-09-30) precedes its earliest validation origin (2026-10-13); the static cutoff follows the earlier legacy trainEnd.",
            "The four common strict-Brier thresholds [10.6, 16.5, 19.95, 22.35] were requested for this reference and are not each fold's own frozen thresholds; the separate diagnostic block additionally reports the reserved_diagnostic frozen thresholds [10.55, 16.5, 19.95, 22.35].",
            "Case weights in the selected validation cases are constant 1/3, so the reported unweighted per-case metrics equal case-weight-weighted means; metrics are case-level across all three origins per outcome.",
            "Outcome evidence is grading-only final evidence from outcomes.jsonl.gz; revision-known timestamps are not consulted beyond the module's existing outcome-date/origin-bound eligibility logic.",
            "The dataset split labels (training/development/reserved_diagnostic) are not the rolling-fold split; folds 1-4 validation windows fall in dataset training dates and folds 5-6 in development dates.",
            "The separate diagnostic block covers the reserved_diagnostic split (2026-12-01..2026-12-15), which the dataset manifest marks diagnosticOnly with an untouched-holdout restriction; it is a development diagnostic/recent-score reference, not a fresh untouched future holdout, and has no rolling legacy trainEnd.",
        ],
    }
    manifest_out = _json_ready(manifest_out)
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest_out, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    manifest_sha256 = _sha256_file(manifest_path)

    print(
        f"WROTE {predictions_path} sha256={predictions_sha256} "
        f"bytes={predictions_path.stat().st_size}",
        flush=True)
    print(
        f"WROTE {manifest_path} sha256={manifest_sha256}", flush=True)
    print(
        f"TOTAL cases={total_cases} uniqueOutcomes={len(seen_outcome_ids_overall)} "
        f"metricCases={total_metric_cases} seconds={manifest_out['timingsSeconds']['totalRun']}",
        flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="data/eval/20261227/v2-diagnostic-full",
        help="path to the current-feature v2 diagnostic dataset directory")
    parser.add_argument(
        "--output",
        default="data/eval/20261227/recent-baseline",
        help="path to the diagnostic baseline output directory")
    args = parser.parse_args(argv)
    _run(args)


if __name__ == "__main__":
    main()
