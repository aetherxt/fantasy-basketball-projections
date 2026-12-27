#!/usr/bin/env python3
"""Portable Part II task 7 real-head development replay.

Resolves the shared dataset, compact fitted task 4-6 heads, task 2 comparator
reference, task 8 predeclaration, scratch directory and output directory from a
versioned run manifest or explicit arguments (validated by
``fantasy_projections.ml_replay_runner``).  It builds the indexed training-split
donor pool, evaluates the predeclared bounded chronological development cohort
with the shared task 1 replay/metrics, compares arms/ablations against the
frozen recent-empirical baseline, and exports the selected coherent development
arm for task 8.

``--check-inputs``/``--dry-run`` resolve and validate every path and hash without
loading ML libraries or writing runner output.  Fixture manifests are accepted
for preflight only and are rejected for actual runs.  This script is not part of
the production package and does not change any production default, API, schema,
database or model selection.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fantasy_projections import ml_components as mc  # noqa: E402
from fantasy_projections import ml_components_real as mcr  # noqa: E402
from fantasy_projections import ml_ensemble as me  # noqa: E402
from fantasy_projections import ml_features as mf  # noqa: E402
from fantasy_projections import ml_forest as mfst  # noqa: E402
from fantasy_projections import ml_replay as mr  # noqa: E402
from fantasy_projections import ml_replay_runner as mrr  # noqa: E402
from fantasy_projections import model as model_module  # noqa: E402

EVALUATION_VERSION = "part2-task7-real-head-evaluation-1"
FROZEN_THRESHOLDS = (10.6, 16.5, 19.95, 22.35)
ARMS = (
    ("independent_heads__combined", "independent_heads", "combined"),
    ("independent_heads__minutes_only", "independent_heads", "minutes_only"),
    ("independent_heads__shooting_only", "independent_heads", "shooting_only"),
    ("independent_heads__non_shooting_only", "independent_heads",
     "non_shooting_only"),
    ("residual_dependence__combined", "residual_dependence", "combined"),
)
COMPARISON_KEYS = (
    "crps", "strictBeatBrier", "medianMae", "pinballLower10",
    "pinballUpper90", "pinballMedian", "coverage50", "coverage80",
    "width50", "width80",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def week_block(day_value):
    parsed = date.fromisoformat(str(day_value)[:10])
    iso = parsed.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = me.to_json_safe(payload)
    text = json.dumps(safe, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return {"path": str(path), "sha256": hashlib.sha256(
        text.encode("utf-8")).hexdigest(), "bytes": len(text.encode("utf-8"))}


def safe_case_record(case):
    """Copy a case and convert float32 feature vector with NaN into JSON-safe list."""
    record = dict(case)
    features = record.get("features")
    if features is not None:
        if isinstance(features, np.ndarray) or hasattr(features, "tolist"):
            values = np.asarray(features, dtype=float).ravel().tolist()
        else:
            values = list(features)
        record["features"] = [
            None if value is None or not math.isfinite(float(value))
            else float(value) for value in values]
    return record


def feature_nonfinite_count(case):
    features = case.get("features")
    if features is None:
        return 0
    values = np.asarray(features, dtype=float).ravel()
    return int((~np.isfinite(values)).sum())


class RecordingCandidate:
    """Replay proxy capturing validated score draws keyed by caseId."""

    def __init__(self, candidate):
        self._candidate = candidate
        self.candidateId = candidate.candidateId
        self.candidateVersion = candidate.candidateVersion
        self.score_draws = {}
        self.case_meta = {}
        self.predict_calls = 0

    def __getattr__(self, name):
        return getattr(self._candidate, name)

    def fit(self, *args, **kwargs):
        return self._candidate.fit(*args, **kwargs)

    def predict(self, case, draw_count=320, seed=None, scoring_weights=None,
                metadata=None):
        output = self._candidate.predict(
            case, draw_count=int(draw_count), seed=seed,
            scoring_weights=scoring_weights, metadata=metadata)
        self.predict_calls += 1
        case_id = case["caseId"]
        draws = output.get("scoreDraws")
        if draws is not None:
            self.score_draws[case_id] = np.asarray(draws, dtype=np.float64).copy()
        coverage = output.get("coverage") or {}
        provenance = output.get("provenance") or {}
        dependence = provenance.get("dependence") or {}
        box = output.get("boxScoreDraws") or {}
        self.case_meta[case_id] = {
            "forecastBasis": output.get("forecastBasis"),
            "coverageStatus": coverage.get("status"),
            "coverageReason": coverage.get("reason"),
            "fallbackDraws": int(sum(
                1 for flag in output.get("fallbackFlags") or [] if flag)),
            "hasBoxScoreDraws": bool(
                box and all(len(box.get(field) or ()) == int(draw_count)
                            for field in mc.BOX_FIELDS)),
            "dependenceAvailable": bool(dependence.get("available")),
            "dependenceApplied": bool(dependence.get("applied")),
            "dependenceMode": dependence.get("mode"),
            "dependenceReason": dependence.get("reason"),
            "sourceVersions": output.get("sourceVersions") or {},
            "trainingCutoff": output.get("trainingCutoff"),
        }
        return output


class CachedBaselinePredictor:
    """Return the exact precomputed RecentEmpiricalBaseline output for a case."""

    def __init__(self, outputs, seeds):
        self.outputs = outputs
        self.seeds = seeds
        self.calls = 0

    def predict(self, case, draw_count, seed, scoring_weights=None):
        case_id = case["caseId"]
        self.calls += 1
        if case_id not in self.outputs:
            raise KeyError(f"baseline cache missing case {case_id}")
        if int(self.seeds[case_id]) != int(seed):
            raise ValueError("baseline cache seed mismatch")
        output = self.outputs[case_id]
        if len(output["scoreDraws"]) != int(draw_count):
            raise ValueError("baseline cache draw_count mismatch")
        return output


def precompute_baseline(outcomes, cases, draw_count, scoring_weights):
    baseline = mr.RecentEmpiricalBaseline(
        outcomes, scoring_weights=scoring_weights)
    outputs = {}
    seeds = {}
    score_draws = {}
    sources = Counter()
    for case in cases:
        seed = int(case.get("seed", mf.case_seed(
            case["origin"], case["targetDate"], case["gameId"],
            case["playerId"], model_module.scoring_version(scoring_weights),
            case["featureVersion"])))
        output = baseline.predict(
            case, draw_count, seed, scoring_weights=scoring_weights)
        if output is None or output.get("scoreDraws") is None:
            raise RuntimeError(f"baseline unavailable for {case['caseId']}")
        outputs[case["caseId"]] = output
        seeds[case["caseId"]] = seed
        score_draws[case["caseId"]] = np.asarray(
            output["scoreDraws"], dtype=np.float64).copy()
        sources[str((output.get("provenance") or {}).get("source"))] += 1
    return outputs, seeds, score_draws, dict(sources)


def records_from_draws(cases, outcomes, draws_by_case, scoring_weights,
                       thresholds, allowed_ids=None):
    records = []
    for case in cases:
        case_id = case["caseId"]
        if allowed_ids is not None and case_id not in allowed_ids:
            continue
        draws = draws_by_case.get(case_id)
        if draws is None:
            continue
        outcome = outcomes.get(case.get("outcomeId"))
        if not outcome or not outcome.get("playedVerified"):
            continue
        actual = float(mf.score_outcome(outcome, scoring_weights))
        metrics = mr.case_score_metrics(draws, actual, thresholds)
        records.append({
            "caseId": case_id,
            "outcomeId": case["outcomeId"],
            "targetDate": str(case["targetDate"])[:10],
            "weekBlock": week_block(case["targetDate"]),
            "caseWeight": float(case.get("caseWeight", 1.0)),
            "actual": actual,
            "metrics": metrics,
            "strata": copy.deepcopy(case.get("strata") or {}),
        })
    return records


def compare_summary_to_replay(summary, replay_result):
    replay_summary = replay_result["metrics"]["pooledScored"]
    replay_metrics = replay_summary.get("metrics") or {}
    summary_metrics = summary.get("metrics") or {}
    diffs = {}
    for key in list(mr.SCALAR_METRIC_KEYS) + ["weightSum"]:
        left = summary.get(key) if key == "weightSum" else summary_metrics.get(key)
        right = replay_summary.get(key) if key == "weightSum" else replay_metrics.get(key)
        if left is None and right is None:
            continue
        if left is None or right is None:
            diffs[key] = None
        else:
            diffs[key] = abs(float(left) - float(right))
    threshold_diffs = {}
    left_t = summary.get("strictBeatBrierByThreshold") or {}
    right_t = replay_summary.get("strictBeatBrierByThreshold") or {}
    for threshold in sorted(set(left_t) | set(right_t)):
        if threshold not in left_t or threshold not in right_t:
            threshold_diffs[threshold] = None
        else:
            threshold_diffs[threshold] = abs(
                float(left_t[threshold]) - float(right_t[threshold]))
    bad = [value for value in list(diffs.values()) + list(threshold_diffs.values())
           if value is None or value > 1e-9]
    return {
        "caseCountMatches": summary.get("cases") == replay_summary.get("cases"),
        "metricMaxAbsDiff": max(
            [value for value in diffs.values() if value is not None] or [0.0]),
        "maxAbsDiff": max(
            [value for value in list(diffs.values()) + list(threshold_diffs.values())
             if value is not None] or [0.0]),
        "differences": diffs,
        "thresholdDifferences": threshold_diffs,
        "matches": not bad and summary.get("cases") == replay_summary.get("cases"),
    }


def lock_in_summary(records, thresholds):
    total_weight = 0.0
    probability_sum = {threshold: 0.0 for threshold in thresholds}
    observed_sum = {threshold: 0.0 for threshold in thresholds}
    for record in records:
        weight = float(record.get("caseWeight", 1.0))
        total_weight += weight
        actual = float(record["actual"])
        probabilities = record["metrics"].get("strictBeatProbabilities") or {}
        for threshold in thresholds:
            probability_sum[threshold] += weight * float(
                probabilities.get(threshold, 0.0))
            observed_sum[threshold] += weight * (
                1.0 if actual > float(threshold) else 0.0)
    probabilities_out = {}
    observed_out = {}
    calibration_error = {}
    for threshold in thresholds:
        key = str(threshold)
        probabilities_out[key] = (
            probability_sum[threshold] / total_weight if total_weight > 0 else None)
        observed_out[key] = (
            observed_sum[threshold] / total_weight if total_weight > 0 else None)
        calibration_error[key] = (
            abs(probabilities_out[key] - observed_out[key])
            if total_weight > 0 else None)
    errors = [value for value in calibration_error.values() if value is not None]
    summary = mr.summarize_case_records(records)
    return {
        "rule": "FPTS > threshold (strict; ties do not beat)",
        "thresholds": list(thresholds),
        "probabilities": probabilities_out,
        "observedBeatRates": observed_out,
        "calibrationErrorByThreshold": calibration_error,
        "meanCalibrationError": float(np.mean(errors)) if errors else None,
        "meanStrictBeatBrier": (summary.get("metrics") or {}).get("strictBeatBrier"),
        "strictBeatBrierByThreshold": summary.get("strictBeatBrierByThreshold") or {},
    }


def coverage_error(value, nominal):
    return None if value is None else abs(float(value) - float(nominal))


def paired_comparison(left_records, right_records, *, left_label, right_label,
                      bootstrap_replicates, bootstrap_seed, compact=False):
    left_by = {record["caseId"]: record for record in left_records}
    right_by = {record["caseId"]: record for record in right_records}
    common = sorted(set(left_by) & set(right_by))
    left_common = [left_by[case_id] for case_id in common]
    right_common = [right_by[case_id] for case_id in common]
    left_summary = mr.summarize_case_records(left_common)
    right_summary = mr.summarize_case_records(right_common)
    left_metrics = left_summary.get("metrics") or {}
    right_metrics = right_summary.get("metrics") or {}
    metric_means = {}
    for key in COMPARISON_KEYS:
        left_value = left_metrics.get(key)
        right_value = right_metrics.get(key)
        metric_means[key] = {
            "leftMean": left_value,
            "rightMean": right_value,
            "differenceLeftMinusRight": (
                float(left_value) - float(right_value)
                if left_value is not None and right_value is not None else None),
        }
    case_diffs = []
    for case_id in common:
        left = left_by[case_id]
        right = right_by[case_id]
        diffs = {}
        for key in mr.SCALAR_METRIC_KEYS:
            left_value = left["metrics"].get(key)
            right_value = right["metrics"].get(key)
            if left_value is not None and right_value is not None:
                diffs[key] = float(left_value) - float(right_value)
        case_diffs.append({
            "caseId": case_id,
            "outcomeId": left["outcomeId"],
            "date": left["targetDate"],
            "weekBlock": left["weekBlock"],
            "weight": min(float(left["caseWeight"]), float(right["caseWeight"])),
            "diffs": diffs,
        })
    bootstrap = mr.paired_block_bootstrap(
        case_diffs, replicates=int(bootstrap_replicates),
        seed=int(bootstrap_seed))
    if compact:
        for block_key in ("weekBlockBootstrap", "dateBootstrap"):
            block = bootstrap.get(block_key)
            if block:
                metrics = block.get("metrics") or {}
                for key in list(metrics):
                    if key not in COMPARISON_KEYS:
                        metrics.pop(key, None)
    return {
        "left": left_label,
        "right": right_label,
        "matchedCases": len(common),
        "matchedDistinctOutcomes": len({left_by[c]["outcomeId"] for c in common}),
        "weekBlocks": len({left_by[c]["weekBlock"] for c in common}),
        "weekBlockList": sorted({left_by[c]["weekBlock"] for c in common}),
        "metricMeans": metric_means,
        "bootstrap": bootstrap,
    }


def build_gate(arm_records, baseline_records, *, bootstrap_replicates,
               bootstrap_seed, thresholds, arm_label, arm_role="candidate",
               predeclaration_info=None):
    common_ids = sorted(
        {record["caseId"] for record in arm_records} &
        {record["caseId"] for record in baseline_records})
    arm_by = {record["caseId"]: record for record in arm_records}
    base_by = {record["caseId"]: record for record in baseline_records}
    arm_common = [arm_by[case_id] for case_id in common_ids]
    base_common = [base_by[case_id] for case_id in common_ids]
    arm_summary = mr.summarize_case_records(arm_common)
    base_summary = mr.summarize_case_records(base_common)
    arm_metrics = arm_summary.get("metrics") or {}
    base_metrics = base_summary.get("metrics") or {}
    comparison = paired_comparison(
        arm_common, base_common, left_label=arm_label,
        right_label="recent_empirical_baseline",
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed, compact=True)
    observed_crps_diff = (
        float(arm_metrics["crps"]) - float(base_metrics["crps"])
        if arm_metrics.get("crps") is not None
        and base_metrics.get("crps") is not None else None)
    improvement_relative = (
        float(-observed_crps_diff) / float(base_metrics["crps"])
        if observed_crps_diff is not None and base_metrics.get("crps") else None)
    brier_diff = (
        float(arm_metrics["strictBeatBrier"]) - float(base_metrics["strictBeatBrier"])
        if arm_metrics.get("strictBeatBrier") is not None
        and base_metrics.get("strictBeatBrier") is not None else None)
    coverage_errors = {}
    for interval, nominal in (("50", 0.50), ("80", 0.80)):
        arm_cov = arm_metrics.get(f"coverage{interval}")
        base_cov = base_metrics.get(f"coverage{interval}")
        arm_error = coverage_error(arm_cov, nominal)
        base_error = coverage_error(base_cov, nominal)
        coverage_errors[interval] = {
            "nominal": nominal,
            "candidateCoverage": arm_cov,
            "baselineCoverage": base_cov,
            "candidateAbsError": arm_error,
            "baselineAbsError": base_error,
            "errorDeterioration": (
                float(arm_error) - float(base_error)
                if arm_error is not None and base_error is not None else None),
            "widthCandidate": arm_metrics.get(f"width{interval}"),
            "widthBaseline": base_metrics.get(f"width{interval}"),
        }
    per_threshold_diff = {}
    arm_thresholds = arm_summary.get("strictBeatBrierByThreshold") or {}
    base_thresholds = base_summary.get("strictBeatBrierByThreshold") or {}
    for threshold in sorted(set(arm_thresholds) & set(base_thresholds)):
        key = str(threshold)
        if threshold.startswith("0.") and float(threshold) not in thresholds:
            # normalize string threshold keys back to canonical threshold text
            pass
        per_threshold_diff[str(threshold)] = float(
            arm_thresholds[threshold]) - float(base_thresholds[threshold])
    arm_pinball = float(np.mean([
        arm_metrics.get(key) for key in (
            "pinballLower10", "pinballUpper90", "pinballMedian")
        if arm_metrics.get(key) is not None]))
    base_pinball = float(np.mean([
        base_metrics.get(key) for key in (
            "pinballLower10", "pinballUpper90", "pinballMedian")
        if base_metrics.get(key) is not None]))
    pinball_relative = (
        float(arm_pinball - base_pinball) / float(base_pinball)
        if base_pinball else None)
    median_mae_diff = (
        float(arm_metrics["medianMae"] - base_metrics["medianMae"])
        if arm_metrics.get("medianMae") is not None
        and base_metrics.get("medianMae") is not None else None)
    arm_lock_in = lock_in_summary(arm_common, thresholds)
    base_lock_in = lock_in_summary(base_common, thresholds)
    lock_in_brier_diff = (
        float(arm_lock_in["meanStrictBeatBrier"])
        - float(base_lock_in["meanStrictBeatBrier"])
        if arm_lock_in["meanStrictBeatBrier"] is not None
        and base_lock_in["meanStrictBeatBrier"] is not None else None)
    lock_in_calibration_diff = (
        float(arm_lock_in["meanCalibrationError"])
        - float(base_lock_in["meanCalibrationError"])
        if arm_lock_in["meanCalibrationError"] is not None
        and base_lock_in["meanCalibrationError"] is not None else None)
    gate = me.PREDECLARED_GATE
    tolerances = gate["secondaryTolerances"]
    week_boot = comparison["bootstrap"].get(
        "weekBlockBootstrap", {"blocks": 0, "metrics": {}})
    boot_crps = (week_boot.get("metrics") or {}).get("crps", {})
    boot_upper = boot_crps.get("ciUpper95")
    distinct_outcomes = len({record["outcomeId"] for record in arm_common})
    weeks = len({record["weekBlock"] for record in arm_common})
    checks = {
        "minDistinctOutcomes": {
            "pass": distinct_outcomes >= int(gate["developmentMinDistinctOutcomes"]),
            "observed": distinct_outcomes,
            "required": int(gate["developmentMinDistinctOutcomes"])},
        "minWeeks": {
            "pass": weeks >= int(gate["developmentMinWeeks"]),
            "observed": weeks,
            "required": int(gate["developmentMinWeeks"])},
        "crpsImprovementAtLeast1pct": {
            "pass": (improvement_relative is not None
                     and improvement_relative
                     >= float(gate["minCrpsImprovementRelative"])),
            "observedRelativeImprovement": improvement_relative,
            "requiredRelativeImprovement": gate["minCrpsImprovementRelative"]},
        "strictBrierDeteriorationAtMost0.001": {
            "pass": (brier_diff is not None and brier_diff
                     <= float(gate["maxMeanStrictBrierDeterioration"])),
            "observedDeterioration": brier_diff,
            "maxDeterioration": gate["maxMeanStrictBrierDeterioration"]},
        "coverage50ErrorDeteriorationAtMost0.02": {
            "pass": (coverage_errors["50"]["errorDeterioration"] is not None
                     and coverage_errors["50"]["errorDeterioration"]
                     <= float(gate["maxCoverageErrorWorseThanBaseline"])),
            "observedDeterioration": coverage_errors["50"]["errorDeterioration"],
            "maxDeterioration": gate["maxCoverageErrorWorseThanBaseline"]},
        "coverage80ErrorDeteriorationAtMost0.02": {
            "pass": (coverage_errors["80"]["errorDeterioration"] is not None
                     and coverage_errors["80"]["errorDeterioration"]
                     <= float(gate["maxCoverageErrorWorseThanBaseline"])),
            "observedDeterioration": coverage_errors["80"]["errorDeterioration"],
            "maxDeterioration": gate["maxCoverageErrorWorseThanBaseline"]},
        "bootstrapWeekBlockCrpsUpper95BelowZero": {
            "pass": (boot_upper is not None and float(boot_upper) < 0.0),
            "observedUpper95": boot_upper,
            "required": "< 0",
            "blocks": week_boot.get("blocks", 0),
            "replicates": week_boot.get("replicates", int(bootstrap_replicates))},
    }
    primary_pass = all(check["pass"] for check in checks.values())
    secondary_checks = {
        "medianMaeDeteriorationAtMostTolerance": {
            "pass": (median_mae_diff is not None and median_mae_diff
                     <= float(tolerances["maxMedianMaeDeterioration"])),
            "observedDeterioration": median_mae_diff,
            "maxDeterioration": tolerances["maxMedianMaeDeterioration"]},
        "pinballRelativeDeteriorationAtMostTolerance": {
            "pass": (pinball_relative is not None and pinball_relative
                     <= float(tolerances["maxPinballRelativeDeterioration"])),
            "observedRelativeDeterioration": pinball_relative,
            "maxRelativeDeterioration": tolerances[
                "maxPinballRelativeDeterioration"]},
        "perThresholdStrictBrierDeterioration": {
            "pass": (bool(per_threshold_diff)
                     and max(per_threshold_diff.values())
                     <= float(tolerances["maxPerThresholdStrictBrierDeterioration"])),
            "observedMaxDeterioration": (
                max(per_threshold_diff.values()) if per_threshold_diff else None),
            "maxDeterioration": tolerances[
                "maxPerThresholdStrictBrierDeterioration"],
            "byThreshold": per_threshold_diff},
        "lockInOddsBrierDeterioration": {
            "pass": (lock_in_brier_diff is not None and lock_in_brier_diff
                     <= float(tolerances["maxLockInOddsBrierDeterioration"])),
            "observedDeterioration": lock_in_brier_diff,
            "maxDeterioration": tolerances["maxLockInOddsBrierDeterioration"]},
        "lockInOddsMeanCalibrationErrorDeterioration": {
            "pass": (lock_in_calibration_diff is not None
                     and lock_in_calibration_diff
                     <= float(tolerances[
                         "maxLockInOddsMeanCalibrationErrorDeterioration"])),
            "observedDeterioration": lock_in_calibration_diff,
            "maxDeterioration": tolerances[
                "maxLockInOddsMeanCalibrationErrorDeterioration"]},
    }
    secondary_pass = all(check["pass"] for check in secondary_checks.values())
    primary_except_weeks = all(
        check["pass"] for key, check in checks.items() if key != "minWeeks")
    pass_except_weeks = bool(primary_except_weeks and secondary_pass)
    confirmation_holdout = {
        "confirmation": {
            "start": "2026-12-16", "end": "2027-01-31",
            "requiredDistinctOutcomes": int(gate["confirmationMinDistinctOutcomes"]),
            "requiredWeeks": int(gate["confirmationMinWeeks"]),
            "status": "pending_unobserved_future_block",
            "availableCases": 0, "pass": False},
        "untouchedHoldout": {
            "start": "2027-02-01", "end": "2027-03-31",
            "requiredDistinctOutcomes": int(gate["untouchedHoldoutMinDistinctOutcomes"]),
            "requiredWeeks": int(gate["untouchedHoldoutMinWeeks"]),
            "status": "pending_unobserved_future_block",
            "availableCases": 0, "pass": False},
    }
    activation_allowed = False
    activation_status = (
        "experimental_inactive_development_only_pending_untouched_blocks")
    predecl_info = predeclaration_info or {}
    predecl_name = (
        Path(predecl_info["path"]).name
        if predecl_info.get("path") else "predeclaration.json")
    predecl_hash = predecl_info.get("rawSha256")
    return {
        "gateSource": (
            "Part II task 8 frozen predeclaration "
            f"{predecl_name} "
            f"(sha256 {predecl_hash}) applied to task 7 "
            "real-head development replay"),
        "armRole": arm_role,
        "cohort": {
            "pairedScoredCases": len(arm_common),
            "pairedDistinctOutcomes": distinct_outcomes,
            "pairedDistinctWeeks": weeks,
            "weeks": sorted({record["weekBlock"] for record in arm_common}),
        },
        "metrics": {
            "candidate": arm_metrics,
            "baseline": base_metrics,
            "candidateStrictBeatBrierByThreshold":
                arm_summary.get("strictBeatBrierByThreshold") or {},
            "baselineStrictBeatBrierByThreshold":
                base_summary.get("strictBeatBrierByThreshold") or {},
            "widths": {
                "candidate50": arm_metrics.get("width50"),
                "baseline50": base_metrics.get("width50"),
                "candidate80": arm_metrics.get("width80"),
                "baseline80": base_metrics.get("width80"),
            },
        },
        "comparisonVsBaseline": comparison,
        "coverage": coverage_errors,
        "perThresholdStrictBrierDeterioration": per_threshold_diff,
        "lockInOdds": {
            "candidate": arm_lock_in,
            "baseline": base_lock_in,
            "brierDeterioration": lock_in_brier_diff,
            "meanCalibrationErrorDeterioration": lock_in_calibration_diff,
        },
        "checks": checks,
        "secondaryChecks": secondary_checks,
        "primaryGatePass": bool(primary_pass),
        "secondaryGatePass": bool(secondary_pass),
        "developmentGatePass": bool(primary_pass and secondary_pass),
        "primaryChecksExceptMinWeeksPass": bool(primary_except_weeks),
        "developmentChecksExceptMinWeeksPass": pass_except_weeks,
        "confirmationAndHoldout": confirmation_holdout,
        "activationAllowed": activation_allowed,
        "activationStatus": activation_status,
        "activationReason": (
            "development-only bounded cohort (7 week blocks < 8 required) and "
            "genuine untouched confirmation (2026-12-16..2027-01-31) and holdout "
            "(2027-02-01..2027-03-31) blocks are pending/unobserved; default "
            "forecast unchanged"),
        "defaultForecastChanged": False,
    }


def subgroup_report_for_arm(arm_records, baseline_records, thresholds):
    arm_by = {record["caseId"]: record for record in arm_records}
    base_by = {record["caseId"]: record for record in baseline_records}
    common_ids = sorted(set(arm_by) & set(base_by))
    cases = []
    arm_list = []
    base_list = []
    for case_id in common_ids:
        arm = arm_by[case_id]
        base = base_by[case_id]
        cases.append({
            "caseId": case_id, "outcomeId": arm["outcomeId"],
            "targetDate": arm["targetDate"], "weekBlock": arm["weekBlock"],
            "actual": arm["actual"], "caseWeight": arm["caseWeight"],
            "strata": arm.get("strata") or {},
        })
        arm_list.append(arm)
        base_list.append(base)
    return me._subgroup_report(
        cases, arm_list, base_list, [], thresholds=thresholds,
        min_outcomes=int(me.PREDECLARED_GATE["subgroupMinDistinctOutcomes"]),
        min_weeks=int(me.PREDECLARED_GATE["subgroupMinWeeks"]))


def compact_arm_summary(replay_result):
    keys = (
        "replayVersion", "candidateId", "candidateVersion", "league",
        "scoringVersion", "scoringWeights", "featureVersion",
        "evaluationMode", "evaluationSplits", "trainingSplit",
        "trainingCutoff", "drawCount", "seedRule", "bootstrapSeed",
        "bootstrapReplicates", "thresholds", "thresholdProvenance",
        "interface", "caseCounts", "statusCounts", "fallbackReasons",
        "excludedReasons", "metrics", "strata",
    )
    output = {key: copy.deepcopy(replay_result.get(key)) for key in keys}
    output["rawStorage"] = replay_result.get("rawStorage")
    return output


def run(args, preflight):
    if not preflight.get("ok"):
        raise mrr.ReplayPreflightError(preflight)
    started = time.time()
    output_dir = Path(args.output_dir).resolve()
    eval_dir = output_dir / "evaluation"
    arms_dir = eval_dir / "arms"
    temp_dir = Path(args.temp_dir).resolve()
    if args.overwrite and output_dir.exists():
        if output_dir.is_symlink() or not output_dir.is_dir():
            raise RuntimeError(
                f"refusing to overwrite non-directory output path {output_dir}")
        shutil.rmtree(output_dir)
    arms_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    artifact_root = Path(args.artifact_root).resolve()
    shared_dir = Path(args.shared_dir).resolve()
    t2_reference_path = Path(args.task2_reference).resolve()
    predecl_info = preflight["inputs"].get("predeclaration") or {}

    print(f"[task7] output_dir={output_dir}", flush=True)
    print(f"[task7] loading dataset from {shared_dir}", flush=True)
    dataset_start = time.time()
    dataset = mfst.load_compact_dataset(
        shared_dir, splits=["training", "development"])
    cases_all = dataset["cases"]
    outcomes = dataset["outcomes"]
    dev_cases = [case for case in cases_all if case.get("split") == "development"]
    train_cases = [case for case in cases_all if case.get("split") == "training"]
    train_outcome_ids = {case["outcomeId"] for case in train_cases}
    train_outcomes = {
        outcome_id: outcomes[outcome_id]
        for outcome_id in sorted(train_outcome_ids) if outcome_id in outcomes}
    print(
        f"[task7] dataset loaded {len(cases_all)} cases "
        f"({len(train_cases)} train / {len(dev_cases)} dev), "
        f"{len(outcomes)} outcomes, {len(train_outcomes)} training outcomes "
        f"in {time.time() - dataset_start:.1f}s", flush=True)

    cohort = mcr.select_chronological_cohort(
        dev_cases, outcomes, split="development", lead_offsets=(1,),
        date_count=14, cap_per_date=100)
    cohort_cases = cohort["cases"]
    cohort_meta = cohort["meta"]
    if args.limit:
        cohort_cases = cohort_cases[:int(args.limit)]
    cohort_safe = [safe_case_record(case) for case in cohort_cases]
    nonfinite_total = sum(feature_nonfinite_count(case) for case in cohort_cases)
    print(
        f"[task7] cohort selected {len(cohort_cases)} cases "
        f"({cohort_meta['selectedDistinctOutcomes']} distinct outcomes, "
        f"{cohort_meta['weekBlockCount']} week blocks), "
        f"nonfinite feature values sanitized={nonfinite_total}", flush=True)

    # Compare cohort date counts to task 2 reference counts when available.
    task2_reference = None
    task2_reference_sha = None
    if t2_reference_path.exists():
        task2_reference = json.loads(t2_reference_path.read_text(encoding="utf-8"))
        task2_reference_sha = sha256_file(t2_reference_path)
    our_counts = {
        day: entry["selectedCases"]
        for day, entry in sorted(cohort_meta["perDate"].items())}
    task2_meta = (task2_reference or {}).get("cohort") or {}
    task2_counts = {
        day: entry.get("selectedCases")
        for day, entry in sorted((task2_meta.get("perDate") or {}).items())}
    cohort_counts_match_task2 = bool(
        task2_counts and our_counts == task2_counts
        and cohort_meta["selectedDates"] == task2_meta.get("selectedDates")
        and cohort_meta["weekBlocks"] == task2_meta.get("weekBlocks"))

    manifest = {}
    manifest_path = shared_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = sha256_file(manifest_path) if manifest_path.exists() else None
    scoring_weights = dict(mr.PRIMARY_WEIGHTS)
    scoring_version = model_module.scoring_version(scoring_weights)
    if scoring_version != manifest.get("scoringVersion"):
        raise RuntimeError(
            f"scoring version mismatch: {scoring_version} != "
            f"{manifest.get('scoringVersion')}")
    frozen_block = manifest.get("frozenThresholds") or {}
    frozen_values = frozen_block.get("values")
    if frozen_values is None and isinstance(frozen_block.get("development"), dict):
        frozen_values = frozen_block["development"].get("thresholds")
    manifest_thresholds = tuple(float(value) for value in (frozen_values or ()))
    if manifest_thresholds and manifest_thresholds != tuple(FROZEN_THRESHOLDS):
        raise RuntimeError(
            f"frozen threshold mismatch: {manifest_thresholds}")

    print("[task7] loading real task 4-6 heads and training-split donors", flush=True)
    heads = mcr.load_real_heads(artifact_root)
    donor_pool = mcr.donor_pool_from_training_outcomes(train_outcomes)
    baseline_provider = mcr.fit_real_baseline_exposure_provider(
        train_cases, train_outcomes, training_cutoff="2026-09-30")
    print(
        f"[task7] heads loaded cutoff={heads.training_cutoff}, donor pool="
        f"{len(donor_pool)} (fastPrefix={donor_pool._fast_prefix}), "
        f"baseline exposure provider={baseline_provider.source_version} "
        f"rows={baseline_provider.donor_row_count}", flush=True)

    print("[task7] precomputing frozen recent-empirical baseline draws", flush=True)
    baseline_start = time.time()
    baseline_outputs, baseline_seeds, baseline_draws, baseline_sources = \
        precompute_baseline(outcomes, cohort_safe, args.draw_count, scoring_weights)
    baseline_predictor = CachedBaselinePredictor(baseline_outputs, baseline_seeds)
    baseline_records = records_from_draws(
        cohort_safe, outcomes, baseline_draws, scoring_weights, FROZEN_THRESHOLDS)
    baseline_summary = mr.summarize_case_records(baseline_records)
    print(
        f"[task7] baseline draws ready in {time.time() - baseline_start:.1f}s, "
        f"sources={baseline_sources}", flush=True)

    arm_results = {}
    arm_records = {}
    arm_score_draws = {}
    arm_meta = {}
    for arm_name, arm, ablation in ARMS:
        arm_json_path = arms_dir / f"{arm_name}.json"
        arm_temp_npz = temp_dir / f"score_{arm_name}.npz"
        if args.resume and arm_json_path.exists() and arm_temp_npz.exists():
            saved = json.loads(arm_json_path.read_text(encoding="utf-8"))
            with np.load(arm_temp_npz) as archive:
                case_ids = [str(item) for item in archive["caseIds"].tolist()]
                draws_matrix = np.asarray(archive["scoreDraws"], dtype=np.float64)
            draws = {
                case_id: draws_matrix[index].copy()
                for index, case_id in enumerate(case_ids)}
            replay_result = saved["runReplay"]
            meta = saved["runner"]
            if saved.get("drawCount") != int(args.draw_count):
                raise RuntimeError(f"resume drawCount mismatch for {arm_name}")
            arm_meta[arm_name] = meta
            arm_results[arm_name] = replay_result
            arm_score_draws[arm_name] = draws
            scored_ids = set(saved.get("scoredCaseIds") or [])
            if saved.get("allCohortCasesScored"):
                scored_ids = {case["caseId"] for case in cohort_safe}
            records = records_from_draws(
                cohort_safe, outcomes, draws, scoring_weights,
                FROZEN_THRESHOLDS, allowed_ids=scored_ids)
            arm_records[arm_name] = records
            print(f"[task7] resumed {arm_name}: {len(records)} scored records",
                  flush=True)
            continue

        print(f"[task7] running arm {arm_name}", flush=True)
        arm_start = time.time()
        candidate = mcr.build_real_components_candidate(
            heads, baseline_exposure_provider=baseline_provider,
            donors=donor_pool, arm=arm, ablation=ablation,
            dependence_mode="donor_rank", fallback_mode="exclude",
            candidate_version=mcr.REAL_HEADS_CANDIDATE_VERSION)
        recording = RecordingCandidate(candidate)
        replay_result = mr.run_replay(
            recording,
            cases=cohort_safe,
            outcomes=outcomes,
            evaluation_split="development",
            training_split="training",
            draw_count=args.draw_count,
            scoring_weights=scoring_weights,
            league=str(cohort_safe[0].get("league") or "unknown"),
            fit=False,
            baseline_predictor=baseline_predictor,
            thresholds=list(FROZEN_THRESHOLDS),
            bootstrap_replicates=args.bootstrap_replicates,
            bootstrap_seed=args.bootstrap_seed,
            metadata=None,
            raw_store_dir=None,
            include_case_lists=True,
        )
        elapsed = time.time() - arm_start
        status_lists = replay_result.pop(
            "caseIdsByPredictionStatus", {})
        scored_ids = set(status_lists.get("usable", [])) | set(
            status_lists.get("fallback", []))
        if recording.predict_calls != len(scored_ids):
            # Validation exclusions still have predict-called draws; keep only
            # scored case IDs for metric comparisons.
            pass
        records = records_from_draws(
            cohort_safe, outcomes, recording.score_draws, scoring_weights,
            FROZEN_THRESHOLDS, allowed_ids=scored_ids)
        summary = mr.summarize_case_records(records)
        verification = compare_summary_to_replay(summary, replay_result)
        if not verification["matches"]:
            raise RuntimeError(
                f"captured draws differ from run_replay summary for {arm_name}: "
                f"{verification}")
        meta = {
            "arm": arm,
            "ablation": ablation,
            "drawCount": int(args.draw_count),
            "predictCalls": recording.predict_calls,
            "capturedDraws": len(recording.score_draws),
            "scoredCases": len(scored_ids),
            "allCohortCasesScored": scored_ids == {
                case["caseId"] for case in cohort_safe},
            "elapsedSeconds": round(elapsed, 3),
            "summaryVerification": verification,
            "caseMetaCounts": {
                "dependenceApplied": int(sum(
                    1 for item in recording.case_meta.values()
                    if item["dependenceApplied"])),
                "dependenceAvailable": int(sum(
                    1 for item in recording.case_meta.values()
                    if item["dependenceAvailable"])),
                "hasBoxScoreDraws": int(sum(
                    1 for item in recording.case_meta.values()
                    if item["hasBoxScoreDraws"])),
                "coverageStatuses": dict(Counter(
                    str(item["coverageStatus"])
                    for item in recording.case_meta.values())),
                "forecastBases": dict(Counter(
                    str(item["forecastBasis"])
                    for item in recording.case_meta.values())),
                "trainingCutoffs": dict(Counter(
                    str(item["trainingCutoff"])
                    for item in recording.case_meta.values())),
                "sourceVersionsSample": (
                    next(iter(recording.case_meta.values()))["sourceVersions"]
                    if recording.case_meta else {}),
            },
        }
        saved_payload = {
            "armName": arm_name,
            "arm": arm,
            "ablation": ablation,
            "drawCount": int(args.draw_count),
            "scoredCaseIds": sorted(scored_ids) if meta["allCohortCasesScored"] is False else [],
            "allCohortCasesScored": meta["allCohortCasesScored"],
            "runner": meta,
            "runReplay": compact_arm_summary(replay_result),
        }
        write_json(arm_json_path, saved_payload)
        case_ids = sorted(recording.score_draws)
        draws_matrix = np.stack(
            [recording.score_draws[case_id] for case_id in case_ids]
        ).astype(np.float64)
        np.savez_compressed(
            arm_temp_npz,
            caseIds=np.asarray(case_ids),
            scoreDraws=draws_matrix)
        arm_meta[arm_name] = meta
        arm_results[arm_name] = compact_arm_summary(replay_result)
        arm_score_draws[arm_name] = {
            case_id: recording.score_draws[case_id] for case_id in case_ids}
        arm_records[arm_name] = records
        print(
            f"[task7] arm {arm_name} done in {elapsed:.1f}s: "
            f"scored={len(records)}, crps="
            f"{summary['metrics']['crps']:.6f}, brier="
            f"{summary['metrics']['strictBeatBrier']:.6f}, statuses="
            f"{replay_result['statusCounts']}", flush=True)

    # Per-arm gates, subgroups and comparisons against baseline.
    gate_results = {}
    subgroup_results = {}
    print("[task7] computing paired gates, subgroups and comparisons", flush=True)
    for arm_name, arm, ablation in ARMS:
        gate = build_gate(
            arm_records[arm_name], baseline_records,
            bootstrap_replicates=args.bootstrap_replicates,
            bootstrap_seed=args.bootstrap_seed,
            thresholds=FROZEN_THRESHOLDS, arm_label=arm_name,
            arm_role="component_ablation" if ablation != "combined" else "arm",
            predeclaration_info=predecl_info)
        gate_results[arm_name] = gate
        subgroups = subgroup_report_for_arm(
            arm_records[arm_name], baseline_records, FROZEN_THRESHOLDS)
        subgroup_results[arm_name] = subgroups
        print(
            f"[task7] gate {arm_name}: primary={gate['primaryGatePass']} "
            f"secondary={gate['secondaryGatePass']} "
            f"devChecksExceptWeeks={gate['developmentChecksExceptMinWeeksPass']} "
            f"crpsRel={gate['checks']['crpsImprovementAtLeast1pct']['observedRelativeImprovement']}",
            flush=True)

    comparisons = {}
    for arm_name, _, ablation in ARMS:
        label = f"{arm_name}_vs_baseline"
        comparisons[label] = paired_comparison(
            arm_records[arm_name], baseline_records,
            left_label=arm_name, right_label="recent_empirical_baseline",
            bootstrap_replicates=args.bootstrap_replicates,
            bootstrap_seed=args.bootstrap_seed)
    residual_name = "residual_dependence__combined"
    independent_name = "independent_heads__combined"
    if residual_name in arm_records and independent_name in arm_records:
        comparisons["residual_dependence__combined_vs_independent_heads__combined"] = \
            paired_comparison(
                arm_records[residual_name], arm_records[independent_name],
                left_label=residual_name, right_label=independent_name,
                bootstrap_replicates=args.bootstrap_replicates,
                bootstrap_seed=args.bootstrap_seed)
    for ablation_name in (
            "independent_heads__minutes_only",
            "independent_heads__shooting_only",
            "independent_heads__non_shooting_only"):
        if ablation_name in arm_records:
            comparisons[
                f"{ablation_name}_vs_independent_heads__combined"] = \
                paired_comparison(
                    arm_records[ablation_name], arm_records[independent_name],
                    left_label=ablation_name,
                    right_label="independent_heads__combined",
                    bootstrap_replicates=args.bootstrap_replicates,
                    bootstrap_seed=args.bootstrap_seed)

    # Selection rule (development diagnostic only; no activation claim).
    selection = {
        "eligibleArms": [independent_name, residual_name],
        "rule": (
            "Select residual_dependence__combined only if it has lower pooled "
            "development CRPS with paired week-block bootstrap upper 95% CI of "
            "CRPS difference (residual minus independent) < 0, all development "
            "primary checks except the unavailable 8-week minimum pass, and all "
            "secondary tolerances pass vs baseline; otherwise select "
            "independent_heads__combined. No activation; task 8 frozen gate "
            "requires genuine untouched confirmation/holdout blocks."),
    }
    residual_vs_ind = comparisons.get(
        "residual_dependence__combined_vs_independent_heads__combined")
    use_residual = False
    if residual_vs_ind:
        boot = residual_vs_ind["bootstrap"]["weekBlockBootstrap"]["metrics"]
        crps_boot = boot.get("crps") or {}
        crps_obs = residual_vs_ind["metricMeans"]["crps"][
            "differenceLeftMinusRight"]
        use_residual = bool(
            crps_obs is not None and crps_obs < 0
            and crps_boot.get("ciUpper95") is not None
            and float(crps_boot["ciUpper95"]) < 0
            and gate_results[residual_name][
                "developmentChecksExceptMinWeeksPass"])
    selected_arm_name = residual_name if use_residual else independent_name
    selected_arm, selected_ablation = next(
        (arm, ablation) for name, arm, ablation in ARMS
        if name == selected_arm_name)
    selection.update({
        "residualPreferred": bool(use_residual),
        "selectedArmName": selected_arm_name,
        "selectedArm": selected_arm,
        "selectedAblation": selected_ablation,
        "selectedDevelopmentCandidateVersion":
            mcr.REAL_HEADS_DEV_CANDIDATE_VERSION,
        "activationAllowed": False,
        "activationStatus":
            "experimental_inactive_development_selection_only",
        "defaultForecastChanged": False,
    })

    export_info = None
    export_verification = None
    if not args.skip_export:
        print(f"[task7] exporting selected arm {selected_arm_name}", flush=True)
        export_start = time.time()
        export_candidate = mcr.build_real_components_candidate(
            heads, baseline_exposure_provider=baseline_provider,
            donors=donor_pool, arm=selected_arm,
            ablation=selected_ablation, dependence_mode="donor_rank",
            fallback_mode="exclude",
            candidate_version=mcr.REAL_HEADS_DEV_CANDIDATE_VERSION)
        export_cohort_meta = {
            "definition": cohort_meta["definition"],
            "split": cohort_meta["split"],
            "requestedDateCount": cohort_meta["requestedDateCount"],
            "capPerDate": cohort_meta["capPerDate"],
            "selectedDates": cohort_meta["selectedDates"],
            "selectedCases": len(cohort_safe),
            "selectedDistinctOutcomes": len(
                {case["outcomeId"] for case in cohort_safe}),
            "weekBlocks": cohort_meta["weekBlocks"],
            "weekBlockCount": cohort_meta["weekBlockCount"],
            "perDate": cohort_meta["perDate"],
            "exclusionCounts": cohort_meta["exclusionCounts"],
            "selectionStrideRule": cohort_meta["selectionStrideRule"],
            "task2ReferenceCohortCountsMatch": cohort_counts_match_task2,
            "caseSelectionIdentityCaveat": (
                "task 2 simulator-comparison.json retained counts/origins only; "
                "individual case IDs are reconstructed deterministically by sorted "
                "caseId/gameId/playerId stride and cannot be verified identical to "
                "task 2's private case selection"),
        }
        export_info = mcr.export_real_predictions_artifacts(
            output_dir, export_candidate, cohort_safe, outcomes,
            scoring_weights=scoring_weights,
            league_id=str(cohort_safe[0].get("league") or "unknown"),
            scoring_version=scoring_version,
            draw_count=args.draw_count,
            cohort_meta=export_cohort_meta,
            export_arm=selected_arm,
            export_ablation=selected_ablation,
            dependence_mode="donor_rank", fallback_mode="exclude",
            evaluation_split="development")
        # Verify exported draws match the replay draws for this arm row-by-row.
        manifest_out = json.loads(
            Path(output_dir, "predictions_manifest.json").read_text(
                encoding="utf-8"))
        with np.load(Path(output_dir, "predictions.npz")) as archive:
            exported_draws = np.asarray(
                archive["scoreDraws"], dtype=np.float64)
            exported_shape = list(exported_draws.shape)
        max_draw_diff = 0.0
        matched_rows = 0
        for row_index, case_id in enumerate(manifest_out["caseOrder"]):
            replay_draws = arm_score_draws[selected_arm_name].get(case_id)
            if replay_draws is None:
                continue
            diff = float(np.max(np.abs(
                exported_draws[row_index] - replay_draws)))
            max_draw_diff = max(max_draw_diff, diff)
            matched_rows += 1
        export_verification = {
            "exportedRows": exported_shape[0] if exported_shape else 0,
            "exportedDrawCount": exported_shape[1] if len(exported_shape) > 1 else 0,
            "matchedReplayRows": matched_rows,
            "maxAbsScoreDrawDifferenceVsReplay": max_draw_diff,
            "matchesReplay": bool(
                matched_rows == len(manifest_out["caseOrder"])
                and max_draw_diff <= 1e-9),
            "elapsedSeconds": round(time.time() - export_start, 3),
        }
        if not export_verification["matchesReplay"]:
            raise RuntimeError(
                f"selected arm export does not match replay draws: "
                f"{export_verification}")
        print(
            f"[task7] export done in {export_verification['elapsedSeconds']:.1f}s "
            f"({export_info['caseCount']} cases, {export_info['lineCount']} lines, "
            f"drawsMatchReplay={export_verification['matchesReplay']})",
            flush=True)

    # Compact task 2 production-simulator reference copy + descriptive compare.
    production_reference = None
    if task2_reference is not None:
        ref_arms = task2_reference.get("arms") or {}
        reference_copy_path = eval_dir / "reference_task2_simulator_comparison.json"
        if not args.limit:
            shutil.copy2(t2_reference_path, reference_copy_path)
            copied_sha = sha256_file(reference_copy_path)
        else:
            copied_sha = None
        production_metrics = {
            name: {
                "cases": (entry or {}).get("cases"),
                "distinctOutcomes": (entry or {}).get("distinctOutcomes"),
                "metrics": (entry or {}).get("metrics"),
                "strictBeatBrierByThreshold":
                    (entry or {}).get("strictBeatBrierByThreshold"),
            }
            for name, entry in sorted(ref_arms.items())
            if name in ("productionSimulator", "recentEmpiricalBaseline",
                        "directCalibrated")
        }
        production_vs_baseline = (
            task2_reference.get("pairedComparisons") or {}).get(
                "productionSimulator->recentEmpiricalBaseline") or {}
        production_reference = {
            "sourcePath": str(t2_reference_path),
            "sourceSha256": task2_reference_sha,
            "copiedPath": (
                str(reference_copy_path) if not args.limit else None),
            "copiedSha256": copied_sha,
            "comparisonVersion":
                task2_reference.get("comparisonVersion"),
            "drawCount": task2_reference.get("drawCount"),
            "seedRule": task2_reference.get("seedRule"),
            "cohortCountsMatch": cohort_counts_match_task2,
            "cohort": {
                "selectedCases": task2_meta.get("selectedCases"),
                "selectedDistinctOutcomes":
                    task2_meta.get("selectedDistinctOutcomes"),
                "selectedDates": task2_meta.get("selectedDates"),
                "weekBlocks": task2_meta.get("weekBlocks"),
            },
            "arms": production_metrics,
            "productionVsRecentEmpiricalBaseline": {
                "matchedCases": production_vs_baseline.get("matchedCases"),
                "metricMeans": {
                    key: value for key, value in (
                        production_vs_baseline.get("metricMeans") or {}).items()
                    if key in COMPARISON_KEYS},
                "bootstrap": production_vs_baseline.get("bootstrap"),
            },
            "notes": task2_reference.get("notes"),
        }

    current_simulator_arm = {
        "status": "blocked_adapter_missing_complete_box_draws",
        "reason": (
            "Production model.forecast exposes FPTS draws (_draws), minutes "
            "draws and quantile/threshold/stat summaries, but no complete "
            "16-field box-score draw arrays. The task 7 current_simulator "
            "adapter requires complete coherent 16-field box draws; "
            "reconstructing box lines from marginal summaries would fabricate "
            "distributions and is prohibited."),
        "descriptiveReference": (
            "task 2 simulator-comparison.json productionSimulator arm "
            "(Part I production-equivalent prefix-calibrated replay, 1000 draws, "
            "same cohort recipe/counts, aggregate only, no per-case draws or "
            "case IDs; unpaired/descriptive comparison, not a paired gate arm)"),
        "reference": production_reference,
    }

    # Summarize per-arm evidence compactly.
    arms_summary = {}
    for arm_name, arm, ablation in ARMS:
        arms_summary[arm_name] = {
            "arm": arm,
            "ablation": ablation,
            "candidateVersion": mcr.REAL_HEADS_CANDIDATE_VERSION,
            "runner": arm_meta[arm_name],
            "replay": {
                "drawCount": arm_results[arm_name].get("drawCount"),
                "seedRule": arm_results[arm_name].get("seedRule"),
                "thresholds": arm_results[arm_name].get("thresholds"),
                "thresholdProvenance":
                    arm_results[arm_name].get("thresholdProvenance"),
                "caseCounts": arm_results[arm_name].get("caseCounts"),
                "statusCounts": arm_results[arm_name].get("statusCounts"),
                "fallbackReasons":
                    arm_results[arm_name].get("fallbackReasons"),
                "excludedReasons":
                    arm_results[arm_name].get("excludedReasons"),
                "metrics": arm_results[arm_name].get("metrics"),
            },
            "gate": gate_results[arm_name],
            "subgroups": subgroup_results[arm_name],
            "summaryFile": str(arms_dir / f"{arm_name}.json"),
        }

    summary_payload = {
        "evaluationVersion": EVALUATION_VERSION,
        "createdUtc": utc_now(),
        "runPreflight": {
            "preflightVersion": preflight["preflightVersion"],
            "manifest": preflight.get("manifest"),
            "identity": preflight["identity"],
            "identitySha256": preflight["identitySha256"],
            "bundleIdentity": preflight["identity"]["bundleIdentity"],
            "predeclaration": {
                "rawSha256": predecl_info.get("rawSha256"),
                "canonicalSha256": predecl_info.get("canonicalSha256"),
                "sidecarHashMode": predecl_info.get("sidecarHashMode"),
                "sidecarHashValue": predecl_info.get("sidecarHashValue"),
                "predeclarationVersion":
                    predecl_info.get("predeclarationVersion"),
            },
        },
        "command": {
            "executable": sys.executable,
            "script": str(Path(__file__).resolve()),
            "argv": [str(item) for item in sys.argv],
            "workingDirectory": str(Path.cwd()),
            "threadEnvironment": {
                key: __import__("os").environ.get(key)
                for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                            "JOBLIB_NUM_THREADS")
            },
        },
        "versions": {
            "python": sys.version,
            "numpy": np.__version__,
            "mlComponentsModule": "part2-task7-components-1",
            "mlComponentsRealModule": mcr.REAL_HEADS_MODULE_VERSION,
            "composerVersion": mc.COMPOSER_VERSION,
            "candidateId": mc.CANDIDATE_ID,
            "replayVersion": mr.REPLAY_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "scoringVersion": scoring_version,
            "scoringWeights": scoring_weights,
            "evidenceKind": "real",
            "strictRule": "FPTS > threshold (ties do not beat)",
        },
        "dataset": {
            "path": str(shared_dir),
            "manifestPath": str(manifest_path),
            "manifestSha256": manifest_sha,
            "datasetVersion": manifest.get("datasetVersion"),
            "splitManifestVersion": manifest.get("splitManifestVersion"),
            "featureVersion": manifest.get("featureVersion"),
            "scoringVersion": manifest.get("scoringVersion"),
            "trainingCaseCount": len(train_cases),
            "trainingOutcomeCount": len(train_outcomes),
            "developmentCaseCount": len(dev_cases),
            "featureVectorLength": len(mf.FEATURE_COLUMNS),
            "featureNonFiniteValuesSanitized": nonfinite_total,
            "featureSanitizationRule": (
                "float32 feature arrays converted per selected case to "
                "JSON-safe lists with non-finite values -> None before replay; "
                "real heads reject NaN feature contexts"),
        },
        "heads": {
            "artifactRoot": str(artifact_root),
            "artifactPaths": heads.artifact_paths,
            "trainingCutoff": heads.training_cutoff,
            "sourceVersions": heads.source_versions,
            "baselineExposureProvider": {
                "candidateId": baseline_provider.candidate.candidateId,
                "sourceVersion": baseline_provider.source_version,
                "trainingCutoff": baseline_provider.training_cutoff,
                "donorRowCount": baseline_provider.donor_row_count,
                "fitSplit": "training",
                "note": (
                    "task 4 CurrentMinutesDonorCandidate fitted on training "
                    "cases/outcomes with trainingCutoff=2026-09-30 for explicit "
                    "shooting/non-shooting ablations; not the production default"),
            },
            "donorPool": {
                "source": donor_pool.source,
                "count": len(donor_pool),
                "fastPrefix": donor_pool._fast_prefix,
                "trainingSplitOnly": True,
                "outcomeIdsUsed": "training-split played outcomes only",
                "dateRange": [
                    donor_pool.donors[0]["targetDate"],
                    donor_pool.donors[-1]["targetDate"]] if donor_pool.donors else [],
                "strictEarlierRule": (
                    "donor targetDate < min(targetDate, origin date) and "
                    "known strictly before origin; existing donor_available rules"),
            },
        },
        "cohort": dict(cohort_meta),
        "cohortComparisonToTask2Reference": {
            "countsAndDatesMatch": cohort_counts_match_task2,
            "task2SelectedCases": task2_meta.get("selectedCases"),
            "runnerSelectedCases": len(cohort_cases),
            "caveat": (
                "task 2 saved counts/origins only; runner reconstructs the same "
                "deterministic recipe with sorted stride selection; individual "
                "case IDs cannot be verified identical"),
        },
        "evaluationConfig": {
            "drawCount": int(args.draw_count),
            "bootstrapReplicates": int(args.bootstrap_replicates),
            "bootstrapSeed": int(args.bootstrap_seed),
            "coldThresholds": {
                "values": list(FROZEN_THRESHOLDS),
                "source": (
                    "Part II task 8 frozen predeclaration + shared dataset "
                    "manifest frozenThresholds; FPTS > threshold strict"),
            },
            "baseline": {
                "implementation": "ml_replay.RecentEmpiricalBaseline",
                "sourceOutcomes": len(outcomes),
                "sourcesByCase": baseline_sources,
                "summary": baseline_summary,
                "strictDateCutoffRule":
                    "knownDateBound/date strictly before bound; last 20 player "
                    "played scores else last 200 league played scores",
            },
            "evaluationSplit": "development",
            "fitPerformed": False,
            "prefittedArtifactHeads": True,
        },
        "arms": arms_summary,
        "pairedComparisons": comparisons,
        "currentSimulatorArm": current_simulator_arm,
        "selection": selection,
        "export": export_info,
        "exportVerification": export_verification,
        "blockers": [
            "No genuine untouched confirmation block (2026-12-16..2027-01-31) "
            "or untouched holdout block (2027-02-01..2027-03-31) exists at the "
            "2026-12-15 database cutoff; reserved_diagnostic 2026-12-01..12-15 "
            "is diagnostic-only and was not used as a holdout.",
            "Development bounded cohort spans 7 ISO week blocks (2026-W43.."
            "2026-W49) vs the predeclared 8-week development minimum, so the "
            "development sample-size gate cannot pass as defined.",
            "Current simulator 16-field box-draw adapter blocked: production "
            "model.forecast returns FPTS/minute draws and summaries only; task 2 "
            "aggregate reference is descriptive/unpaired.",
            "Earlier OOF folds 1-4 component distributions for task 8 are "
            "unavailable (task 2/3 export only folds 5-6; real task 4-6 heads "
            "were trained using outcomes spanning those earlier periods).",
        ],
        "handoffForTask8": {
            "selectedDevelopmentExport": str(output_dir),
            "selectedArm": selected_arm,
            "selectedAblation": selected_ablation,
            "selectedCandidateVersion": mcr.REAL_HEADS_DEV_CANDIDATE_VERSION,
            "predictionsManifest":
                str(output_dir / "predictions_manifest.json"),
            "replacesTask7FixtureMockPlaceholder": True,
            "realHeadsPresent": True,
            "evidenceKind": "real",
            "activationStatus": "inactive_experimental",
            "defaultForecastChanged": False,
            "note": (
                "Selected real-head development export is bounded chronological "
                "development evidence only; task 8 fit/validation must label "
                "missing earlier folds 1-4 and pending confirmation/holdout and "
                "keep the ensemble inactive."),
        },
        "elapsedTotalSeconds": None,
    }
    summary_payload["elapsedTotalSeconds"] = round(time.time() - started, 3)

    summary_json_path = eval_dir / "evaluation_summary.json"
    summary_file_info = write_json(summary_json_path, summary_payload)
    checksum_entries = []
    for relative in sorted(
            str(path.relative_to(eval_dir))
            for path in eval_dir.rglob("*")
            if path.is_file() and path.name != "SHA256SUMS"):
        checksum_entries.append(
            f"{sha256_file(eval_dir / relative)}  {relative}")
    (eval_dir / "SHA256SUMS").write_text(
        "\n".join(checksum_entries) + "\n", encoding="utf-8")
    elapsed = time.time() - started
    print(
        f"[task7] evaluation summary written {summary_json_path} "
        f"(sha256 {summary_file_info['sha256']}, {elapsed:.1f}s total)",
        flush=True)
    print(
        f"[task7] selected arm={selected_arm_name} "
        f"export={export_info['directory'] if export_info else None}", flush=True)
    print("[task7] arm CRPS summary:", flush=True)
    for arm_name, arm, ablation in ARMS:
        metrics = arm_results[arm_name]["metrics"]["pooledScored"]["metrics"]
        print(
            f"  {arm_name}: crps={metrics['crps']:.6f} "
            f"brier={metrics['strictBeatBrier']:.6f} "
            f"cov50={metrics['coverage50']:.4f} "
            f"cov80={metrics['coverage80']:.4f}", flush=True)
    baseline_metrics = baseline_summary["metrics"]
    print(
        f"  recent_empirical_baseline: crps={baseline_metrics['crps']:.6f} "
        f"brier={baseline_metrics['strictBeatBrier']:.6f} "
        f"cov50={baseline_metrics['coverage50']:.4f} "
        f"cov80={baseline_metrics['coverage80']:.4f}", flush=True)
    return summary_payload


def _apply_preflight(args, preflight):
    resolved = preflight["resolvedPaths"]
    settings = preflight["runnerSettings"]
    args.shared_dir = resolved["sharedDatasetDir"]
    args.artifact_root = resolved["artifactRoot"]
    args.task2_reference = resolved["task2Reference"]
    args.predeclaration = resolved["predeclaration"]
    args.temp_dir = resolved["scratchDir"]
    args.output_dir = resolved["outputDir"]
    args.draw_count = settings["drawCount"]
    args.bootstrap_replicates = settings["bootstrapReplicates"]
    args.bootstrap_seed = settings["bootstrapSeed"]
    args.limit = settings["limit"]
    args.skip_export = settings["skipExport"]
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Portable task 7 real-head evaluation and export")
    mrr.add_manifest_arguments(parser, runner="task7-real-heads")
    parser.add_argument("--draw-count", type=int)
    parser.add_argument("--bootstrap-replicates", type=int)
    parser.add_argument("--bootstrap-seed", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-export", action="store_true", default=None)
    args = parser.parse_args(argv)
    preflight = mrr.preflight_from_args(
        "task7-real-heads", args, fallback_project_root=ROOT)
    if mrr.is_check_only(args):
        report = mrr.finish_check_inputs(
            preflight, getattr(args, "report_output", None))
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        return report
    mrr.raise_for_preflight(preflight)
    _apply_preflight(args, preflight)
    return run(args, preflight)


if __name__ == "__main__":
    try:
        main()
    except mrr.ReplayPreflightError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False,
                         allow_nan=False), file=sys.stderr)
        sys.exit(1)
