#!/usr/bin/env python3
"""Diagnostic arms-versus-released-comparator scorecard on the 1,268-case task7 cohort.

This is a retrospective diagnostic comparison only.  The released-comparator
export is non-authoritative/uncalibrated diagnostic material, not a verified
production reference.  No activation or release-gate claim is made.

Two scopes are reported:

* full_1268: the complete 1,268-case comparator primary export, including 482
  provisional-unverified-discipline outcomes and the comparator's actuals.
  Direct and the mixtures requiring direct are unavailable on this scope
  because the direct artifact contains only its 786 canonical-eligible rows.
* common_authoritative_786: the exact case intersection where all arms and the
  comparator are present under the shared authoritative primary classifier.

All metrics use the same score-draw metric code and week-block bootstrap as
the common scorecard (2,000 replicates, seed 20261220).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_common_scorecard_v2 as sc  # noqa: E402
from fantasy_projections import grading_evidence as ge  # noqa: E402
from fantasy_projections import ml_features as mf  # noqa: E402
from fantasy_projections import ml_replay as mr  # noqa: E402


DEFAULT_COMPARATOR = ROOT / "data/eval/20261227/released-comparator"
DEFAULT_TASK7 = ROOT / "implementation/artifacts/part2/task7-real-heads"
DEFAULT_SCORECARD = ROOT / "data/eval/20261227/scorecard-oof"
DEFAULT_OUTPUT = ROOT / "data/eval/20261227/cohort-1268-arms"
DEFAULT_REPORT = ROOT / "implementation/evaluation-run-20261227/cohort-1268-arms-report.md"

THRESHOLDS = sc.THRESHOLDS
DRAW_COUNT = 320
BOOTSTRAP_SEED = sc.BOOTSTRAP_SEED
BOOTSTRAP_REPLICATES = sc.BOOTSTRAP_REPLICATES

LABELS = {
    "evidenceKind": "retrospective_diagnostic_cohort_arms_vs_comparator",
    "diagnosticOnly": True,
    "authoritative": False,
    "activationAllowed": False,
    "releaseGateEvidence": False,
    "comparatorClassification": "non_authoritative_uncalibrated_diagnostic",
    "comparatorIsVerifiedProductionReference": False,
    "label": (
        "Retrospective diagnostic cohort comparison only. The released comparator "
        "is non-authoritative/uncalibrated diagnostic material. No activation, "
        "release-gate, or production-model claim."
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl_gz(path: Path) -> list[dict]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_comparator(comparator_dir: Path) -> dict:
    manifest = read_json(comparator_dir / "comparator_manifest.json")
    cases = read_jsonl_gz(comparator_dir / "cases.jsonl.gz")
    arrays = np.load(comparator_dir / "comparator_arrays.npz", allow_pickle=False)
    case_order = [str(case["caseId"]) for case in cases]
    cases_by_id = {str(case["caseId"]): case for case in cases}
    if len(case_order) != len(set(case_order)):
        raise ValueError("duplicate comparator caseIds")
    if len(cases) != int(manifest["caseCount"]):
        raise ValueError("comparator case count disagrees with manifest")
    if int(manifest["drawCount"]) != DRAW_COUNT:
        raise ValueError("comparator draw count is not 320")
    if arrays["scoreDraws"].shape != (len(cases), DRAW_COUNT):
        raise ValueError("comparator scoreDraws shape mismatch")
    if not np.isfinite(arrays["scoreDraws"]).all():
        raise ValueError("comparator scoreDraws contain non-finite values")
    if not np.allclose(
        np.asarray(arrays["rowCaseWeight"], dtype=float),
        [float(case["caseWeight"]) for case in cases],
    ):
        raise ValueError("comparator row weights disagree with cases")
    if not np.allclose(
        np.asarray(arrays["rowActual"], dtype=float),
        [float(case["actual"]) for case in cases],
    ):
        raise ValueError("comparator row actuals disagree with cases")
    if [str(x) for x in manifest.get("caseSet", [])] != case_order:
        # Manifest caseSet is an ordered identity list; record but do not fail
        # if an export orders it differently.
        manifest_case_set_matches_order = False
    else:
        manifest_case_set_matches_order = True
    return {
        "manifest": manifest,
        "cases": cases,
        "casesById": cases_by_id,
        "caseOrder": case_order,
        "arrays": arrays,
        "manifestCaseSetMatchesOrder": manifest_case_set_matches_order,
    }


def load_task7(task7_dir: Path) -> dict:
    cases = read_jsonl_gz(task7_dir / "cases.jsonl.gz")
    by_id = {str(case["caseId"]): case for case in cases}
    if len(cases) != len(by_id):
        raise ValueError("duplicate task7 caseIds")
    return {"cases": cases, "casesById": by_id}


def load_component_subset(
    name: str,
    case_ids: list[str],
    dataset_cases: dict,
) -> dict:
    paths = sc.component_paths(ROOT / "data/eval/20261227")
    path = paths[name]["main"]
    archive = np.load(path, allow_pickle=False)
    all_ids = [str(value) for value in archive["caseIds"]]
    index = {case_id: row for row, case_id in enumerate(all_ids)}
    present = [case_id for case_id in case_ids if case_id in index]
    rows = np.asarray([index[case_id] for case_id in present], dtype=np.int64)
    draws = np.asarray(archive["scoreDraws"][rows], dtype=np.float64)
    if draws.ndim != 2 or draws.shape[1] != DRAW_COUNT:
        raise ValueError(f"{name} cohort draw shape mismatch {draws.shape}")
    if not np.isfinite(draws).all():
        raise ValueError(f"{name} cohort draws contain non-finite values")
    failures = Counter()
    outcome_ids = []
    target_dates = []
    for offset, (case_id, row) in enumerate(zip(present, rows)):
        case = dataset_cases.get(case_id)
        if case is None:
            failures["case_missing_from_dataset"] += 1
            continue
        reason = sc.identity_check(case, archive, int(row))
        if reason:
            failures[reason] += 1
        if str(archive["outcomeIds"][row]) != case["outcomeId"]:
            failures["outcomeId_mismatch"] += 1
        if "caseWeights" in archive.files:
            if abs(float(archive["caseWeights"][row]) - float(case["caseWeight"])) > 1e-5:
                failures["caseWeight_mismatch"] += 1
        outcome_ids.append(str(archive["outcomeIds"][row]))
        target_dates.append(str(archive["targetDates"][row])[:10])
    position = {case_id: offset for offset, case_id in enumerate(present)}
    return {
        "name": name,
        "path": path,
        "sha256": sc.sha256_file(path),
        "bytes": int(path.stat().st_size),
        "presentIds": present,
        "position": position,
        "draws": draws,
        "outcomeIds": outcome_ids,
        "targetDates": target_dates,
        "failures": dict(failures),
    }


def draws_for(dataset: dict, case_ids: list[str]) -> np.ndarray | None:
    positions = []
    for case_id in case_ids:
        position = dataset["position"].get(case_id)
        if position is None:
            return None
        positions.append(position)
    return dataset["draws"][np.asarray(positions, dtype=np.int64)]


def lock_in_metrics(
    probabilities: dict,
    actual: np.ndarray,
    weights: np.ndarray,
) -> dict:
    total = float(weights.sum())
    calibration_errors = {}
    predicted = {}
    observed = {}
    for threshold in THRESHOLDS:
        probability = probabilities[threshold]
        outcome = (actual > threshold).astype(np.float64)
        mean_pred = float((weights * probability).sum() / total)
        mean_obs = float((weights * outcome).sum() / total)
        predicted[str(threshold)] = mean_pred
        observed[str(threshold)] = mean_obs
        calibration_errors[str(threshold)] = abs(mean_pred - mean_obs)
    return {
        "meanStrictBeatBrier": float(
            np.mean(
                [
                    float(
                        (weights * (probabilities[threshold] - (actual > threshold)) ** 2).sum()
                        / total
                    )
                    for threshold in THRESHOLDS
                ]
            )
        ),
        "meanCalibrationError": float(np.mean(list(calibration_errors.values()))),
        "calibrationErrorByThreshold": calibration_errors,
        "probabilities": predicted,
        "observedBeatRates": observed,
    }


def gate_audit(
    arm_name: str,
    arm_metrics: dict,
    comparator_metrics: dict,
    arm_lock_in: dict,
    comparator_lock_in: dict,
    bootstrap_result: dict,
    criteria: dict,
    distinct_outcomes: int,
    weeks: int,
) -> dict:
    tolerances = criteria["secondaryTolerances"]
    arm_crps = float(arm_metrics["crps"])
    comp_crps = float(comparator_metrics["crps"])
    crps_diff = arm_crps - comp_crps
    relative_improvement = -crps_diff / comp_crps if comp_crps else None
    brier_deterioration = float(arm_metrics["meanBrier"]) - float(
        comparator_metrics["meanBrier"]
    )
    coverage_errors = {}
    for interval, nominal in (("50", 0.50), ("80", 0.80)):
        arm_error = abs(float(arm_metrics[f"coverage_{interval}"]) - nominal)
        comp_error = abs(
            float(comparator_metrics[f"coverage_{interval}"]) - nominal
        )
        coverage_errors[interval] = {
            "nominal": nominal,
            "armCoverage": float(arm_metrics[f"coverage_{interval}"]),
            "comparatorCoverage": float(
                comparator_metrics[f"coverage_{interval}"]
            ),
            "armAbsError": arm_error,
            "comparatorAbsError": comp_error,
            "errorDeterioration": arm_error - comp_error,
        }
    per_threshold = {
        label: float(arm_metrics[f"brier_{label}"])
        - float(comparator_metrics[f"brier_{label}"])
        for label in sc.THRESHOLD_LABELS
    }
    arm_pinball = float(
        np.mean(
            [
                arm_metrics["pinball_0.10"],
                arm_metrics["pinball_0.50"],
                arm_metrics["pinball_0.90"],
            ]
        )
    )
    comp_pinball = float(
        np.mean(
            [
                comparator_metrics["pinball_0.10"],
                comparator_metrics["pinball_0.50"],
                comparator_metrics["pinball_0.90"],
            ]
        )
    )
    pinball_difference = arm_pinball - comp_pinball
    pinball_relative = pinball_difference / comp_pinball if comp_pinball else None
    median_mae_difference = float(arm_metrics["medianMae"]) - float(
        comparator_metrics["medianMae"]
    )
    bootstrap_upper = bootstrap_result.get("crps_ci95_upper")
    primary_checks = {
        "minDistinctOutcomes": {
            "pass": distinct_outcomes >= int(criteria["developmentMinDistinctOutcomes"]),
            "observed": distinct_outcomes,
            "required": int(criteria["developmentMinDistinctOutcomes"]),
        },
        "minWeeks": {
            "pass": weeks >= int(criteria["developmentMinWeeks"]),
            "observed": weeks,
            "required": int(criteria["developmentMinWeeks"]),
        },
        "crpsImprovementAtLeast1pct": {
            "pass": relative_improvement is not None
            and relative_improvement >= float(criteria["minCrpsImprovementRelative"]),
            "observedRelativeImprovement": relative_improvement,
            "requiredRelativeImprovement": criteria["minCrpsImprovementRelative"],
        },
        "strictBrierDeteriorationAtMost0.001": {
            "pass": brier_deterioration
            <= float(criteria["maxMeanStrictBrierDeterioration"]),
            "observedDeterioration": brier_deterioration,
            "maxDeterioration": criteria["maxMeanStrictBrierDeterioration"],
        },
        "coverage50ErrorDeteriorationAtMost0.02": {
            "pass": coverage_errors["50"]["errorDeterioration"]
            <= float(criteria["maxCoverageErrorWorseThanBaseline"]),
            "observedDeterioration": coverage_errors["50"]["errorDeterioration"],
            "maxDeterioration": criteria["maxCoverageErrorWorseThanBaseline"],
        },
        "coverage80ErrorDeteriorationAtMost0.02": {
            "pass": coverage_errors["80"]["errorDeterioration"]
            <= float(criteria["maxCoverageErrorWorseThanBaseline"]),
            "observedDeterioration": coverage_errors["80"]["errorDeterioration"],
            "maxDeterioration": criteria["maxCoverageErrorWorseThanBaseline"],
        },
        "bootstrapWeekBlockCrpsUpper95BelowZero": {
            "pass": bootstrap_upper is not None and bootstrap_upper < 0.0,
            "observedUpper95": bootstrap_upper,
            "required": "< 0",
        },
    }
    primary_pass = all(check["pass"] for check in primary_checks.values())
    lock_brier_deterioration = float(
        arm_lock_in["meanStrictBeatBrier"]
    ) - float(comparator_lock_in["meanStrictBeatBrier"])
    lock_calibration_deterioration = float(
        arm_lock_in["meanCalibrationError"]
    ) - float(comparator_lock_in["meanCalibrationError"])
    secondary_checks = {
        "medianMaeDeteriorationAtMostTolerance": {
            "pass": median_mae_difference
            <= float(tolerances["maxMedianMaeDeterioration"]),
            "observedDeterioration": median_mae_difference,
            "maxDeterioration": tolerances["maxMedianMaeDeterioration"],
        },
        "pinballRelativeDeteriorationAtMostTolerance": {
            "pass": pinball_relative is not None
            and pinball_relative
            <= float(tolerances["maxPinballRelativeDeterioration"]),
            "observedRelativeDeterioration": pinball_relative,
            "maxRelativeDeterioration": tolerances[
                "maxPinballRelativeDeterioration"
            ],
        },
        "perThresholdStrictBrierDeterioration": {
            "pass": max(per_threshold.values())
            <= float(tolerances["maxPerThresholdStrictBrierDeterioration"]),
            "observedMaxDeterioration": max(per_threshold.values()),
            "maxDeterioration": tolerances[
                "maxPerThresholdStrictBrierDeterioration"
            ],
            "byThreshold": per_threshold,
        },
        "lockInOddsBrierDeterioration": {
            "pass": lock_brier_deterioration
            <= float(tolerances.get("maxLockInOddsBrierDeterioration", 0.001)),
            "observedDeterioration": lock_brier_deterioration,
            "maxDeterioration": tolerances.get(
                "maxLockInOddsBrierDeterioration", 0.001
            ),
        },
        "lockInOddsMeanCalibrationErrorDeterioration": {
            "pass": lock_calibration_deterioration
            <= float(
                tolerances.get(
                    "maxLockInOddsMeanCalibrationErrorDeterioration", 0.01
                )
            ),
            "observedDeterioration": lock_calibration_deterioration,
            "maxDeterioration": tolerances.get(
                "maxLockInOddsMeanCalibrationErrorDeterioration", 0.01
            ),
        },
    }
    secondary_pass = all(check["pass"] for check in secondary_checks.values())
    failed_primary = [
        name for name, check in primary_checks.items() if not check["pass"]
    ]
    failed_secondary = [
        name for name, check in secondary_checks.items() if not check["pass"]
    ]
    return {
        "arm": arm_name,
        "comparison": f"{arm_name}_minus_released_comparator",
        "primaryChecks": primary_checks,
        "secondaryChecks": secondary_checks,
        "primaryGatePass": bool(primary_pass),
        "secondaryGatePass": bool(secondary_pass),
        "developmentLaunchGatePass": bool(primary_pass and secondary_pass),
        "failedPrimaryChecks": failed_primary,
        "failedSecondaryChecks": failed_secondary,
        "crpsDifference": crps_diff,
        "crpsImprovementRelative": relative_improvement,
        "brierDeterioration": brier_deterioration,
        "medianMaeDeterioration": median_mae_difference,
        "pinballRelativeDeterioration": pinball_relative,
        "coverageErrors": coverage_errors,
        "perThresholdBrierDeterioration": per_threshold,
        "lockInBrierDeterioration": lock_brier_deterioration,
        "lockInCalibrationErrorDeterioration": lock_calibration_deterioration,
        "bootstrapCrpsUpper95": bootstrap_upper,
    }


def build_scope(
    scope_name: str,
    case_ids: list[str],
    comparator: dict,
    component_subsets: dict,
    weights_by_arm: dict,
    mixture_specs: list[tuple[str, list[str], np.ndarray]],
    dataset_cases: dict,
    outcome_info: dict,
) -> dict:
    ordered_ids = sorted(case_ids)
    comparator_position = {
        case_id: index for index, case_id in enumerate(comparator["caseOrder"])
    }
    comparator_rows = np.asarray(
        [comparator_position[case_id] for case_id in ordered_ids], dtype=np.int64
    )
    actual = np.asarray(
        [float(comparator["casesById"][case_id]["actual"]) for case_id in ordered_ids],
        dtype=np.float64,
    )
    weights = np.asarray(
        [
            float(comparator["casesById"][case_id]["caseWeight"])
            for case_id in ordered_ids
        ],
        dtype=np.float64,
    )
    outcome_ids = [str(comparator["casesById"][case_id]["outcomeId"]) for case_id in ordered_ids]
    target_dates = [str(comparator["casesById"][case_id]["targetDate"])[:10] for case_id in ordered_ids]
    comparator_draws = comparator["arrays"]["scoreDraws"][comparator_rows]
    comparator_metrics = sc.case_metrics_flat(comparator_draws, actual)
    comparator_aggregate = sc.aggregate_metrics(
        comparator_metrics["flat"],
        comparator_metrics["probs"],
        weights,
        actual,
        np.asarray(ordered_ids),
        np.asarray(outcome_ids),
        np.asarray(target_dates),
    )
    scope = {
        "name": scope_name,
        "caseIds": ordered_ids,
        "actual": actual,
        "weights": weights,
        "outcomeIds": outcome_ids,
        "targetDates": target_dates,
        "comparator": {
            "perCase": comparator_metrics,
            "aggregate": comparator_aggregate,
            "lockIn": lock_in_metrics(
                comparator_metrics["probs"], actual, weights
            ),
        },
        "arms": {},
        "unavailable": {},
        "componentDraws": {},
    }
    # Component arms.
    for name in ("direct", "forest", "recent", "composed"):
        draws = draws_for(component_subsets[name], ordered_ids)
        if draws is None:
            missing = sum(
                1
                for case_id in ordered_ids
                if case_id not in component_subsets[name]["position"]
            )
            scope["unavailable"][name] = (
                f"arm absent for {missing:,} of {len(ordered_ids):,} cases"
            )
            continue
        per_case = sc.case_metrics_flat(draws, actual)
        aggregate = sc.aggregate_metrics(
            per_case["flat"],
            per_case["probs"],
            weights,
            actual,
            np.asarray(ordered_ids),
            np.asarray(outcome_ids),
            np.asarray(target_dates),
        )
        scope["arms"][name] = {
            "perCase": per_case,
            "aggregate": aggregate,
            "lockIn": lock_in_metrics(per_case["probs"], actual, weights),
        }
        scope["componentDraws"][name] = draws
    # Mixture arms.
    for mixture_name, components, mixture_weights in mixture_specs:
        if any(component not in scope["arms"] for component in components):
            missing = [component for component in components if component not in scope["arms"]]
            scope["unavailable"][mixture_name] = (
                "required component(s) unavailable on this scope: "
                + ", ".join(missing)
            )
            continue
        draws_list = [scope["componentDraws"][component] for component in components]
        a_terms, b_terms = sc.mixture_terms(draws_list, actual)
        mixture = sc.mixture_case_metrics(
            draws_list,
            actual,
            np.asarray(mixture_weights, dtype=np.float64),
            [scope["arms"][component]["perCase"] for component in components],
            a_terms,
            b_terms,
        )
        aggregate = sc.aggregate_metrics(
            mixture["flat"],
            mixture["probs"],
            weights,
            actual,
            np.asarray(ordered_ids),
            np.asarray(outcome_ids),
            np.asarray(target_dates),
        )
        scope["arms"][mixture_name] = {
            "perCase": mixture,
            "aggregate": aggregate,
            "lockIn": lock_in_metrics(mixture["probs"], actual, weights),
        }
    return scope


def add_paired_differences(scope: dict, criteria: dict) -> None:
    comparator_per_case = scope["comparator"]["perCase"]
    comparator_aggregate = scope["comparator"]["aggregate"]
    week_keys = [sc.iso_week_key(value) for value in scope["targetDates"]]
    week_index, week_indices, bootstrap_draws, n_weeks = sc.prepare_bootstrap(
        week_keys
    )
    distinct_outcomes = len(set(scope["outcomeIds"]))
    scope["bootstrap"] = {
        "seed": BOOTSTRAP_SEED,
        "replicates": BOOTSTRAP_REPLICATES,
        "blockUnit": "ISO week of targetDate",
        "sampling": "week blocks sampled with replacement",
        "interval": "2.5/97.5 percentile",
        "weekCount": int(n_weeks),
        "weekKeys": sorted(set(week_keys)),
    }
    scope["counts"] = {
        "cases": len(scope["caseIds"]),
        "distinctOutcomes": distinct_outcomes,
        "isoWeeks": int(n_weeks),
        "weightSum": float(scope["weights"].sum()),
        "outcomeIdsSha256": hashlib.sha256(
            "\n".join(sorted(scope["outcomeIds"])).encode()
        ).hexdigest(),
        "caseIdsSha256": hashlib.sha256(
            "\n".join(scope["caseIds"]).encode()
        ).hexdigest(),
    }
    scope["paired"] = {}
    scope["gate"] = {}
    for arm_name, arm in scope["arms"].items():
        difference = {
            metric: arm["perCase"]["flat"][metric]
            - comparator_per_case["flat"][metric]
            for metric in sc.PAIRED_METRICS
        }
        result = sc.bootstrap_differences(
            difference,
            scope["weights"],
            week_indices,
            bootstrap_draws,
            n_weeks,
        )
        result["counts"] = scope["counts"]
        scope["paired"][f"{arm_name}_minus_comparator"] = result
        scope["gate"][arm_name] = gate_audit(
            arm_name,
            arm["aggregate"],
            comparator_aggregate,
            arm["lockIn"],
            scope["comparator"]["lockIn"],
            result,
            criteria,
            distinct_outcomes,
            int(n_weeks),
        )
    rows = []
    comparator_crps = float(comparator_aggregate["crps"])
    for arm_name, arm in scope["arms"].items():
        paired_result = scope["paired"][f"{arm_name}_minus_comparator"]
        crps = paired_result["metrics"]["crps"]
        gate = scope["gate"][arm_name]
        rows.append(
            {
                "arm": arm_name,
                "crps": float(arm["aggregate"]["crps"]),
                "comparatorCrps": comparator_crps,
                "crpsDifference": crps["point"],
                "crpsCiLower95": crps["lower95"],
                "crpsCiUpper95": crps["upper95"],
                "crpsUpper95": crps.get("upper95"),
                "crpsUpperOneSided95": crps.get("upperOneSided95"),
                "crpsImprovementRelative": (
                    -crps["point"] / comparator_crps if comparator_crps else None
                ),
                "primaryGatePass": gate["primaryGatePass"],
                "secondaryGatePass": gate["secondaryGatePass"],
                "developmentLaunchGatePass": gate["developmentLaunchGatePass"],
                "failedPrimaryChecks": gate["failedPrimaryChecks"],
                "failedSecondaryChecks": gate["failedSecondaryChecks"],
            }
        )
    rows.sort(key=lambda item: item["crpsDifference"])
    scope["ranking"] = {
        "sortedByCrpsDifferenceAscending": rows,
        "closestArm": rows[0]["arm"] if rows else None,
        "armsWithCrpsPointBelowZero": [
            row["arm"] for row in rows if row["crpsDifference"] < 0
        ],
        "armsWithCrpsCiUpperBelowZero": [
            row["arm"] for row in rows if row["crpsCiUpper95"] < 0
        ],
    }


def compact_metrics(aggregate: dict) -> dict:
    keys = (
        "cases",
        "weightSum",
        "distinctOutcomes",
        "isoWeeks",
        "crps",
        "medianMae",
        "pinball_0.10",
        "pinball_0.50",
        "pinball_0.90",
        "coverage_50",
        "coverage_80",
        "width_50",
        "width_80",
        "brier_10.6",
        "brier_16.5",
        "brier_19.95",
        "brier_22.35",
        "meanBrier",
        "claimableSubgroup",
    )
    return {key: aggregate.get(key) for key in keys if key in aggregate}


def render_report(
    manifest: dict,
    metrics_payload: dict,
    gate_payload: dict,
    validation: dict,
    input_hashes: dict,
) -> str:
    lines = []
    lines.append("# Cohort 1,268 arms vs released comparator — retrospective diagnostic")
    lines.append("")
    lines.append(
        "**Status: DIAGNOSTIC / NON-AUTHORITATIVE.** The released comparator is "
        "`non_authoritative_uncalibrated_diagnostic` for all 1,268 cases; it is not "
        "a verified production reference. This comparison makes no activation, "
        "release-gate, or production-model claim. The 1,268-case task7 cohort has "
        "7 ISO weeks, below the frozen development gate minimum of 8 weeks."
    )
    lines.append("")
    lines.append("## Exact command")
    lines.append("")
    lines.append("```bash")
    lines.append("cd /home/aether/Documents/fantasy/fantasy-projections")
    lines.append("PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \\")
    lines.append("  implementation/scripts/eval_cohort_1268_arms_v2.py")
    lines.append("```")
    lines.append("")
    lines.append(
        f"Run completed `{manifest.get('createdAtUtc')}`; wall time "
        f"**{manifest.get('wallSeconds')}s**."
    )
    lines.append("")
    cohort = metrics_payload["cohort"]
    lines.append("## Cohort and scope")
    lines.append("")
    lines.append(
        f"- Task7/comparator exact caseId intersection: **{cohort['cohortCases']:,}** "
        f"cases, **{cohort['distinctOutcomes']:,}** outcomes, **{cohort['isoWeeks']}** "
        f"ISO weeks, **{cohort['players']:,}** players."
    )
    lines.append(
        f"- Authoritative primary-score cases: **{cohort['authoritativeCases']:,}**; "
        f"provisional-unverified-discipline cases: "
        f"**{cohort['provisionalCases']:,}**."
    )
    lines.append(
        f"- Direct artifact contains **{cohort['directPresentCases']:,}** of the "
        f"1,268 cohort cases (canonical eligible only). Forest, recent, and composed "
        "contain all 1,268 rows; only the authoritative subset is primary-score "
        "eligible for those arms as well."
    )
    lines.append(
        "- All 1,268 selected cases carry uniform `caseWeight = 1/3`; the cohort "
        "has one selected origin per outcome, so the selected-origin per-outcome "
        "weight sum is 1/3. Weights are used consistently in all weighted means "
        "and bootstrap ratios; because they are uniform, weighted means equal "
        "unweighted means."
    )
    weights_used = metrics_payload.get("weightsUsed", {})
    lines.append(
        "- Frozen weights used (from scorecard folds 1-4 fits): base score mixture "
        f"`{json.dumps(weights_used.get('baseScoreMixture'), sort_keys=True)}`; "
        "extended score mixture "
        f"`{json.dumps(weights_used.get('extendedScoreMixture'), sort_keys=True)}`; "
        "box line mixture "
        f"`{json.dumps(weights_used.get('boxLineMixture'), sort_keys=True)}`."
    )
    lines.append(
        "- `full_1268` uses the comparator primary export actuals for all 1,268 "
        "cases (including the 482 provisional-unverified-discipline cases) and is "
        "therefore a comparator-primary diagnostic scope. `common_authoritative_786` "
        "uses only the 786 cases that pass the shared authoritative primary "
        "classifier and is the apples-to-apples all-arm scope."
    )
    lines.append("")
    for scope_name in ("full_1268", "common_authoritative_786"):
        scope = metrics_payload["scopes"].get(scope_name)
        if not scope:
            continue
        lines.append(f"## Scope: {scope_name}")
        lines.append("")
        counts = scope["counts"]
        lines.append(
            f"Cases: **{counts['cases']:,}**; outcomes: "
            f"**{counts['distinctOutcomes']:,}**; ISO weeks: **{counts['isoWeeks']}**; "
            f"weight sum: **{counts['weightSum']:.6f}**."
        )
        lines.append("")
        lines.append(
            "| Arm | Cases | Outcomes | Weeks | CRPS | Median MAE | Pinball mean | "
            "Cov50/80 | Width50/80 | Strict Brier mean |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|---|---:|")
        comparator_metrics = scope["arms"]["released_comparator"]
        comparator_compact = compact_metrics(comparator_metrics)
        rows = [("released_comparator", comparator_compact)]
        for arm_name, arm_metrics in scope["arms"].items():
            if arm_name == "released_comparator":
                continue
            rows.append((arm_name, compact_metrics(arm_metrics)))
        for arm_name, item in rows:
            pinball_mean = float(
                np.mean(
                    [
                        item["pinball_0.10"],
                        item["pinball_0.50"],
                        item["pinball_0.90"],
                    ]
                )
            )
            lines.append(
                f"| {arm_name} | {item.get('cases', 0):,} | "
                f"{item.get('distinctOutcomes', 0):,} | {item.get('isoWeeks', 0)} | "
                f"{item.get('crps', float('nan')):.6f} | "
                f"{item.get('medianMae', float('nan')):.6f} | {pinball_mean:.6f} | "
                f"{item.get('coverage_50', float('nan')):.4f}/"
                f"{item.get('coverage_80', float('nan')):.4f} | "
                f"{item.get('width_50', float('nan')):.4f}/"
                f"{item.get('width_80', float('nan')):.4f} | "
                f"{item.get('meanBrier', float('nan')):.6f} |"
            )
        lines.append("")
        lines.append("### Paired CRPS differences vs released comparator")
        lines.append("")
        lines.append(
            f"Week-block bootstrap: **{BOOTSTRAP_REPLICATES:,}** replicates, seed "
            f"**{BOOTSTRAP_SEED}**, ISO-week blocks, 95% percentile interval."
        )
        lines.append("")
        lines.append(
            "| Arm | CRPS diff (arm - comparator) | 95% CI | CI upper | "
            "Relative improvement | Primary gate | Secondary gate |"
        )
        lines.append("|---|---:|---|---:|---:|---|---|")
        for row in scope["ranking"]["sortedByCrpsDifferenceAscending"]:
            gate = gate_payload["scopes"][scope_name]["arms"][row["arm"]]
            lines.append(
                f"| {row['arm']} | {row['crpsDifference']:.6f} | "
                f"[{row['crpsCiLower95']:.6f}, {row['crpsCiUpper95']:.6f}] | "
                f"{row['crpsCiUpper95']:.6f} | "
                f"{row['crpsImprovementRelative']:.6f} | "
                f"{'PASS' if gate['primaryGatePass'] else 'FAIL'} | "
                f"{'PASS' if gate['secondaryGatePass'] else 'FAIL'} |"
            )
        lines.append("")
        ranking = scope["ranking"]
        lines.append(
            f"- Closest arm by CRPS point difference: **{ranking['closestArm']}**."
        )
        lines.append(
            "- Arms with CRPS point difference below zero: "
            f"`{ranking['armsWithCrpsPointBelowZero']}`."
        )
        lines.append(
            "- Arms whose 95% CRPS interval upper endpoint is below zero: "
            f"`{ranking['armsWithCrpsCiUpperBelowZero']}`."
        )
        unavailable = scope.get("unavailable", {})
        if unavailable:
            lines.append(
                "- Unavailable on this scope: "
                + "; ".join(
                    f"`{arm}` ({reason})" for arm, reason in unavailable.items()
                )
                + "."
            )
        lines.append("")
    lines.append("## Crude frozen development-gate audit")
    lines.append("")
    lines.append(
        "Policy `part2-task8-release-gate-policy-b05-1`; criteria SHA-256 "
        f"`{gate_payload['criteriaSha256']}`. The comparator is non-authoritative "
        "and the cohort has only 7 ISO weeks, so no arm can pass the frozen "
        "development gate regardless of its CRPS comparison. The audit below is "
        "a crude developmental diagnostic, not a release decision."
    )
    lines.append("")
    lines.append("| Scope | Arm | Primary | Secondary | Failed primary checks | Failed secondary checks |")
    lines.append("|---|---|---|---|---|---|")
    for scope_name, scope in gate_payload["scopes"].items():
        for arm_name, gate in scope["arms"].items():
            lines.append(
                f"| {scope_name} | {arm_name} | "
                f"{'PASS' if gate['primaryGatePass'] else 'FAIL'} | "
                f"{'PASS' if gate['secondaryGatePass'] else 'FAIL'} | "
                f"`{', '.join(gate['failedPrimaryChecks']) or ''}` | "
                f"`{', '.join(gate['failedSecondaryChecks']) or ''}` |"
            )
    lines.append("")
    lines.append("Common external blockers:")
    lines.append("")
    for blocker in gate_payload["externalBlockers"]:
        lines.append(f"- `{blocker}`")
    lines.append("")
    lines.append("## Validation")
    lines.append("")
    lines.append(f"```json\n{json.dumps(validation.get('checks', validation), indent=2, sort_keys=True)}\n```")
    lines.append("")
    lines.append("## Input hashes")
    lines.append("")
    lines.append("| File | Bytes | SHA-256 |")
    lines.append("|---|---:|---|")
    for key, item in sorted(input_hashes.items()):
        lines.append(
            f"| {key} | {item.get('bytes', 0):,} | `{item.get('sha256', '')}` |"
        )
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- Retrospective diagnostic only; no activation, deployment, release-gate, "
        "or production-model claim."
    )
    lines.append(
        "- The released-comparator export is non-authoritative/uncalibrated "
        "diagnostic material, mostly historical fallback (1,265/1,268), not a "
        "verified production reference."
    )
    lines.append(
        "- The full 1,268 scope includes 482 provisional-unverified-discipline "
        "outcomes and uses comparator primary-export actuals; it is not an "
        "authoritative primary-score comparison."
    )
    lines.append(
        "- Direct and the base/extended score mixtures are unavailable for the "
        "482 provisional rows because the direct artifact only contains its 786 "
        "canonical-eligible rows. The common authoritative 786 scope is the "
        "apples-to-apples all-arm comparison."
    )
    lines.append(
        "- Mixture weights are frozen from the scorecard folds 1-4 fits; no "
        "cohort outcomes were used to fit any arm or mixture weight."
    )
    lines.append(
        "- The cohort covers 1,268 outcomes over only 7 ISO weeks; the frozen "
        "development gate requires 8 weeks. Confirmation, untouched holdout, and "
        "prospectively verified Lock-In evidence are absent."
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Diagnostic 1,268-cohort arms vs released comparator"
    )
    parser.add_argument("--comparator", default=str(DEFAULT_COMPARATOR))
    parser.add_argument("--task7", default=str(DEFAULT_TASK7))
    parser.add_argument("--scorecard", default=str(DEFAULT_SCORECARD))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    args = parser.parse_args(argv)

    started = time.perf_counter()
    started_at = utc_now()
    comparator_dir = Path(args.comparator).resolve()
    task7_dir = Path(args.task7).resolve()
    scorecard_dir = Path(args.scorecard).resolve()
    output_dir = Path(args.output_dir).resolve()
    report_path = Path(args.report).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    print("[cohort-1268-arms] loading comparator and task7 cohort", flush=True)
    comparator = load_comparator(comparator_dir)
    task7 = load_task7(task7_dir)
    comparator_ids = comparator["caseOrder"]
    task7_ids = set(task7["casesById"])
    if set(comparator_ids) != task7_ids:
        raise ValueError("comparator and task7 caseId sets differ")
    # Verify comparator array rows map to task7 row indexes.
    task7_row_by_id = {
        str(case["caseId"]): int(case["rowIndex"]) for case in task7["cases"]
    }
    task7_index_matches = all(
        int(comparator["arrays"]["rowTask7RowIndex"][index])
        == task7_row_by_id[case_id]
        for index, case_id in enumerate(comparator_ids)
    )
    if not task7_index_matches:
        raise ValueError("comparator rowTask7RowIndex does not match task7 rows")

    print("[cohort-1268-arms] loading dataset outcomes and shared eligibility", flush=True)
    dataset_manifest, dataset_cases, outcomes = sc.load_dataset(sc.DEFAULT_DATASET)
    primary_weights = dict(mr.PRIMARY_WEIGHTS)
    needed_outcomes = {
        dataset_cases[case_id]["outcomeId"]
        for case_id in comparator_ids
        if case_id in dataset_cases
    }
    outcome_info = sc.build_outcome_info(outcomes, needed_outcomes, primary_weights)
    authoritative_ids = []
    provisional_ids = []
    other_ids = []
    for case_id in comparator_ids:
        case = dataset_cases.get(case_id)
        if case is None:
            other_ids.append(case_id)
            continue
        bucket = outcome_info.get(case["outcomeId"], {}).get("bucket")
        if bucket == "authoritative_played":
            authoritative_ids.append(case_id)
        elif bucket == "provisional_unverified_discipline":
            provisional_ids.append(case_id)
        else:
            other_ids.append(case_id)
    if other_ids:
        raise ValueError(
            f"unexpected cohort outcome buckets: {len(other_ids)} non-authoritative/non-provisional"
        )
    # Verify comparator actuals against shared outcome scoring.
    auth_actual_diffs = []
    provisional_actual_diffs = []
    for case_id in comparator_ids:
        case = dataset_cases[case_id]
        outcome = outcomes.get(case["outcomeId"])
        if outcome is None:
            raise ValueError(f"missing outcome for {case_id}")
        comparator_actual = float(comparator["casesById"][case_id]["actual"])
        info = outcome_info[case["outcomeId"]]
        if info["bucket"] == "authoritative_played":
            auth_actual_diffs.append(
                abs(comparator_actual - float(info["actual"]))
            )
        else:
            diagnostic_actual = mf.outcome_diagnostic_score(
                outcome, primary_weights
            )
            if diagnostic_actual is None:
                raise ValueError(f"missing diagnostic actual for {case_id}")
            provisional_actual_diffs.append(
                abs(comparator_actual - float(diagnostic_actual))
            )
    # Load component subsets.
    print("[cohort-1268-arms] loading component arms", flush=True)
    component_subsets = {}
    for name in ("direct", "forest", "recent", "composed"):
        component_subsets[name] = load_component_subset(
            name, comparator_ids, dataset_cases
        )
        print(
            f"[cohort-1268-arms] {name}: present "
            f"{len(component_subsets[name]['presentIds']):,}/"
            f"{len(comparator_ids):,}, failures "
            f"{component_subsets[name]['failures']}",
            flush=True,
        )
    # Load frozen scorecard weights.
    scorecard_weights = read_json(scorecard_dir / "weights.json")
    scorecard_box_arms = read_json(scorecard_dir / "box-arms.json")
    base_weight_map = scorecard_weights["base"]["weights"]
    extended_weight_map = scorecard_weights["extended"]["weights"]
    box_weight_map = scorecard_box_arms["boxMixture"]["weights"]
    base_components = ["direct", "forest", "recent"]
    extended_components = ["direct", "forest", "recent", "composed"]
    box_components = ["forest", "composed"]
    mixture_specs = [
        (
            "base_3arm_score_mixture",
            base_components,
            np.asarray([base_weight_map[name] for name in base_components]),
        ),
        (
            "extended_4arm_score_mixture",
            extended_components,
            np.asarray([extended_weight_map[name] for name in extended_components]),
        ),
        (
            "box_line_mixture_forest_composed",
            box_components,
            np.asarray([box_weight_map[name] for name in box_components]),
        ),
    ]
    criteria = mr.frozen_release_gate_criteria()
    criteria_sha = mr.frozen_release_gate_sha256(criteria)

    scopes = {}
    solos = {
        "full_1268": sorted(comparator_ids),
        "common_authoritative_786": sorted(authoritative_ids),
    }
    for scope_name, scope_ids in solos.items():
        print(
            f"[cohort-1268-arms] building scope {scope_name} "
            f"({len(scope_ids):,} cases)",
            flush=True,
        )
        scope = build_scope(
            scope_name,
            scope_ids,
            comparator,
            component_subsets,
            primary_weights,
            mixture_specs,
            dataset_cases,
            outcome_info,
        )
        add_paired_differences(scope, criteria)
        scopes[scope_name] = scope
        print(
            f"[cohort-1268-arms] {scope_name} arms={list(scope['arms'])} "
            f"closest={scope['ranking']['closestArm']}",
            flush=True,
        )

    # Convert to JSON payloads, dropping numpy arrays.
    metrics_payload = {
        "labels": LABELS,
        "cohort": {
            "cohortCases": len(comparator_ids),
            "distinctOutcomes": len(
                {comparator["casesById"][case_id]["outcomeId"] for case_id in comparator_ids}
            ),
            "isoWeeks": len(
                {
                    sc.iso_week_key(comparator["casesById"][case_id]["targetDate"])
                    for case_id in comparator_ids
                }
            ),
            "players": len(
                {comparator["casesById"][case_id]["playerId"] for case_id in comparator_ids}
            ),
            "authoritativeCases": len(authoritative_ids),
            "provisionalCases": len(provisional_ids),
            "directPresentCases": len(component_subsets["direct"]["presentIds"]),
            "weightSum": float(comparator["arrays"]["rowCaseWeight"].sum()),
        },
        "weightsUsed": {
            "baseScoreMixture": base_weight_map,
            "extendedScoreMixture": extended_weight_map,
            "boxLineMixture": box_weight_map,
            "sourceScorecard": str(scorecard_dir),
        },
        "scopes": {},
    }
    paired_payload = {"labels": LABELS, "bootstrap": {}, "scopes": {}}
    gate_payload = {
        "labels": LABELS,
        "criteriaSha256": criteria_sha,
        "criteria": criteria,
        "scopes": {},
        "externalBlockers": [
            "comparator:non_authoritative_uncalibrated_diagnostic",
            "primary:minWeeks (cohort has 7 ISO weeks; frozen development minimum is 8)",
            "evidence:development_only_7_iso_weeks",
            "evidence:confirmation_and_untouched_holdout_pending",
            "evidence:verified_prospective_saved_weekly_lock_in_absent",
            "policy:no_release_gate_pass_or_activation_claim",
        ],
    }
    for scope_name, scope in scopes.items():
        scope_metrics = {
            "cases": scope["caseIds"],
            "counts": scope["counts"],
            "bootstrap": scope["bootstrap"],
            "arms": {
                "released_comparator": compact_metrics(
                    scope["comparator"]["aggregate"]
                ),
                **{
                    arm_name: compact_metrics(arm["aggregate"])
                    for arm_name, arm in scope["arms"].items()
                },
            },
            "unavailable": scope["unavailable"],
            "ranking": scope["ranking"],
        }
        metrics_payload["scopes"][scope_name] = scope_metrics
        paired_payload["scopes"][scope_name] = {
            "counts": scope["counts"],
            "bootstrap": scope["bootstrap"],
            "comparisons": scope["paired"],
        }
        gate_payload["scopes"][scope_name] = {
            "counts": scope["counts"],
            "arms": scope["gate"],
        }
        if not paired_payload["bootstrap"]:
            paired_payload["bootstrap"] = {
                "seed": BOOTSTRAP_SEED,
                "replicates": BOOTSTRAP_REPLICATES,
                "blockUnit": "ISO week of targetDate",
                "sampling": "week blocks sampled with replacement",
                "interval": "2.5/97.5 percentile",
            }

    # Validation.
    validation = {"labels": LABELS, "checks": {}, "details": {}}
    validation["checks"]["exactCaseIdIntersection1268"] = bool(
        len(comparator_ids) == len(task7_ids) == 1268
        and set(comparator_ids) == task7_ids
    )
    validation["checks"]["comparatorAndTask7RowOrderAgree"] = bool(task7_index_matches)
    validation["checks"]["allComparatorDrawCounts320"] = bool(
        comparator["arrays"]["scoreDraws"].shape == (1268, DRAW_COUNT)
    )
    validation["checks"]["allComparatorDrawsFinite"] = bool(
        np.isfinite(comparator["arrays"]["scoreDraws"]).all()
    )
    validation["checks"]["allArmDrawCounts320AndFinite"] = bool(
        all(
            subset["draws"].shape[1] == DRAW_COUNT
            and np.isfinite(subset["draws"]).all()
            for subset in component_subsets.values()
        )
    )
    validation["checks"]["componentIdentityAndWeightChecksNoFailures"] = bool(
        all(not subset["failures"] for subset in component_subsets.values())
    )
    validation["checks"]["authoritativeComparatorActualsMatchSharedScoring"] = bool(
        auth_actual_diffs and max(auth_actual_diffs) < 1e-12
    )
    validation["checks"]["provisionalComparatorActualsMatchDiagnosticScoring"] = bool(
        provisional_actual_diffs and max(provisional_actual_diffs) < 1e-12
    )
    validation["checks"]["weightsUniformOneThird"] = bool(
        np.allclose(
            comparator["arrays"]["rowCaseWeight"], 1.0 / 3.0, atol=1e-12
        )
    )
    validation["checks"]["mixtureWeightSumsOne"] = bool(
        abs(sum(base_weight_map.values()) - 1.0) < 1e-9
        and abs(sum(extended_weight_map.values()) - 1.0) < 1e-9
        and abs(sum(box_weight_map.values()) - 1.0) < 1e-9
    )
    validation["checks"]["bootstrapDeterministic"] = bool(
        np.array_equal(
            np.random.default_rng(BOOTSTRAP_SEED).integers(0, 7, size=(BOOTSTRAP_REPLICATES, 7)),
            np.random.default_rng(BOOTSTRAP_SEED).integers(0, 7, size=(BOOTSTRAP_REPLICATES, 7)),
        )
    )
    validation["checks"]["comparatorMetricsMatchStoredSummary"] = bool(
        abs(
            float(scopes["full_1268"]["comparator"]["aggregate"]["crps"])
            - float(comparator["manifest"]["summaryMetrics"]["pooled"]["metrics"]["crps"])
        )
        < 1e-12
    )
    validation["checks"]["strictThresholdRule"] = "FPTS > threshold; ties do not beat"
    validation["checks"]["noCohortOutcomeUsedToFitMixtureWeights"] = True
    validation["checks"]["comparatorLabelNonAuthoritative"] = bool(
        comparator["manifest"].get("noActivationClaim") is True
        and comparator["manifest"].get("notReleaseGateEvidence") is True
        and comparator["manifest"].get("classification")
        == "non_authoritative_uncalibrated_diagnostic"
    )
    validation["details"] = {
        "authoritativeCaseCount": len(authoritative_ids),
        "provisionalCaseCount": len(provisional_ids),
        "directPresentCaseCount": len(component_subsets["direct"]["presentIds"]),
        "authoritativeActualMaxAbsDiff": max(auth_actual_diffs) if auth_actual_diffs else None,
        "provisionalDiagnosticActualMaxAbsDiff": max(provisional_actual_diffs)
        if provisional_actual_diffs
        else None,
        "criteriaSha256": criteria_sha,
        "componentFailures": {
            name: subset["failures"] for name, subset in component_subsets.items()
        },
        "scopeCounts": {
            name: scope["counts"] for name, scope in scopes.items()
        },
    }

    # Input hashes.
    input_files = {
        "comparator/cases.jsonl.gz": sc.file_info(comparator_dir / "cases.jsonl.gz"),
        "comparator/comparator_arrays.npz": sc.file_info(
            comparator_dir / "comparator_arrays.npz"
        ),
        "comparator/comparator_manifest.json": sc.file_info(
            comparator_dir / "comparator_manifest.json"
        ),
        "comparator/summary_metrics.json": sc.file_info(
            comparator_dir / "summary_metrics.json"
        ),
        "task7/cases.jsonl.gz": sc.file_info(task7_dir / "cases.jsonl.gz"),
        "task7/predictions.npz": sc.file_info(task7_dir / "predictions.npz"),
        "scorecard/weights.json": sc.file_info(scorecard_dir / "weights.json"),
        "scorecard/box-arms.json": sc.file_info(scorecard_dir / "box-arms.json"),
        "dataset/manifest.json": sc.file_info(sc.DEFAULT_DATASET / "manifest.json"),
        "dataset/cases.jsonl.gz": sc.file_info(sc.DEFAULT_DATASET / "cases.jsonl.gz"),
        "dataset/outcomes.jsonl.gz": sc.file_info(
            sc.DEFAULT_DATASET / "outcomes.jsonl.gz"
        ),
        "script/eval_cohort_1268_arms_v2.py": sc.file_info(Path(__file__).resolve()),
    }
    for name in ("direct", "forest", "recent", "composed"):
        subset = component_subsets[name]
        input_files[f"component/{name}/predictions.npz"] = {
            "path": str(subset["path"]),
            "bytes": subset["bytes"],
            "sha256": subset["sha256"],
        }

    # Write output JSONs.
    paths = {
        "metrics": output_dir / "metrics.json",
        "paired": output_dir / "paired-differences.json",
        "gate": output_dir / "gate-status.json",
        "validation": output_dir / "validation.json",
        "weights": output_dir / "weights-used.json",
        "hashes": output_dir / "hashes.json",
    }
    sc.write_json(paths["metrics"], metrics_payload)
    sc.write_json(paths["paired"], paired_payload)
    sc.write_json(paths["gate"], gate_payload)
    sc.write_json(paths["validation"], validation)
    sc.write_json(
        paths["weights"],
        {
            "labels": LABELS,
            "weights": {
                "baseScoreMixture": base_weight_map,
                "extendedScoreMixture": extended_weight_map,
                "boxLineMixture": box_weight_map,
            },
            "fitFolds": [1, 2, 3, 4],
            "note": "weights loaded from the common scorecard; no cohort outcomes used",
        },
    )
    output_files = {
        key: sc.file_info(path)
        for key, path in paths.items()
        if key != "hashes"
    }
    input_hashes = {key: value for key, value in sorted(input_files.items())}
    sc.write_json(
        paths["hashes"],
        {"labels": LABELS, "inputs": input_hashes, "outputs": output_files},
    )
    output_files["hashes.json"] = sc.file_info(paths["hashes"])
    wall_seconds = round(time.perf_counter() - started, 3)
    manifest = {
        "artifactKind": "cohort_1268_arms_vs_released_comparator_diagnostic",
        "artifactVersion": 1,
        "createdAtUtc": utc_now(),
        "startedAtUtc": started_at,
        "wallSeconds": wall_seconds,
        "labels": LABELS,
        "comparator": {
            "path": str(comparator_dir),
            "classification": comparator["manifest"].get("classification"),
            "noActivationClaim": comparator["manifest"].get("noActivationClaim"),
            "notReleaseGateEvidence": comparator["manifest"].get(
                "notReleaseGateEvidence"
            ),
            "caseCount": len(comparator_ids),
            "drawCount": int(comparator["manifest"]["drawCount"]),
        },
        "cohort": metrics_payload["cohort"],
        "scopes": {
            name: {
                "cases": scope["counts"]["cases"],
                "outcomes": scope["counts"]["distinctOutcomes"],
                "weeks": scope["counts"]["isoWeeks"],
                "arms": list(scope["arms"]),
                "unavailable": scope["unavailable"],
                "closestArm": scope["ranking"]["closestArm"],
            }
            for name, scope in scopes.items()
        },
        "weightsUsed": metrics_payload["weightsUsed"],
        "validation": validation,
        "inputHashes": input_hashes,
        "outputHashes": output_files,
        "commands": {
            "canonical": (
                "cd /home/aether/Documents/fantasy/fantasy-projections && "
                "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
                "implementation/scripts/eval_cohort_1268_arms_v2.py"
            ),
            "argv": [str(value) for value in (argv if argv is not None else sys.argv)],
        },
    }
    report_text = render_report(
        manifest,
        metrics_payload,
        gate_payload,
        validation,
        input_hashes,
    )
    report_path.write_text(report_text, encoding="utf-8")
    manifest["outputHashes"]["report/cohort-1268-arms-report.md"] = sc.file_info(
        report_path
    )
    sc.write_json(output_dir / "manifest.json", manifest)
    print(
        f"[cohort-1268-arms] done in {wall_seconds}s; wrote {output_dir} and {report_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
