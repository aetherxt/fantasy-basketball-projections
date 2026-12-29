#!/usr/bin/env python3
"""Grade the frozen Dec 16-29 predictions and role-HMM ablation."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from fantasy_projections import grading_evidence as ge  # noqa: E402
from fantasy_projections import ml_features as mf  # noqa: E402
from fantasy_projections import ml_replay as mr  # noqa: E402
from fantasy_projections import model as model_module  # noqa: E402
from fantasy_projections import replay_origin as replay  # noqa: E402

import eval_common_scorecard_v2 as score  # noqa: E402

FREEZE = ROOT / "implementation/evaluation-run-20261229/dec16-29/freeze.json"
CHALLENGERS = ROOT / "data/eval/20261229/dec16-29/predictions/challengers.npz"
RELEASED = ROOT / "data/eval/20261229/dec16-29/predictions/released.npz"
TEST_DATASET = ROOT / "data/eval/20261229/dec16-29/test-dataset"
DEFAULT_DB = (
    ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"
)
DEFAULT_OUTPUT = ROOT / "data/eval/20261229/dec16-29/scorecard"
DEFAULT_REPORT = (
    ROOT
    / "implementation/evaluation-run-20261229/dec16-29/scorecard-report.md"
)
PRIMARY = dict(mr.PRIMARY_WEIGHTS)
THRESHOLDS = score.THRESHOLDS
MAIN_ARMS = ("released", "direct", "forest", "composed", "recent")
ROLE_ARMS = ("released", "released_role_off")
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261220


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _draws(array) -> np.ndarray:
    return np.asarray(array, dtype=np.float64)


def _present_mask(draws: np.ndarray) -> np.ndarray:
    if draws.ndim != 2:
        return np.zeros(len(draws), dtype=bool)
    return np.all(np.isfinite(draws), axis=1)


def _outcome_state(outcome) -> tuple[float | None, float | None, str, str | None]:
    if not isinstance(outcome, dict):
        return None, None, "OUTCOME_RECORD_ABSENT", "OUTCOME_RECORD_ABSENT"
    actual = None
    scoring_error = None
    try:
        actual = mf.score_outcome(outcome, PRIMARY)
    except Exception as error:  # malformed line: explicit, never filled
        scoring_error = f"{type(error).__name__}: {error}"
    try:
        classification = mf.outcome_evidence(outcome, PRIMARY)
        summary = ge.evidence_summary(classification)
    except Exception as error:
        return (
            None, None, "classification_error",
            scoring_error or f"{type(error).__name__}: {error}",
        )
    result_state = str(summary.get("resultState") or "")
    reason = summary.get("reason") or summary.get("scoringReason")
    if actual is not None:
        minutes = outcome.get("minutes")
        minutes_value = float(minutes) if _finite(minutes) else None
        return float(actual), minutes_value, "authoritative_played", None
    if result_state == "verified_dnp":
        return None, None, "verified_dnp", reason
    if result_state == "verified_played":
        return None, None, "provisional_played", reason
    return None, None, result_state or "unavailable", scoring_error or reason


def _minutes_flat(minutes_draws: np.ndarray, actual_minutes: np.ndarray) -> dict:
    quantiles = np.quantile(
        minutes_draws, [0.10, 0.25, 0.50, 0.75, 0.90], axis=1
    )
    q10, q25, q50, q75, q90 = quantiles
    return {
        "minutesMedianMae": np.abs(q50 - actual_minutes),
        "minutesCoverage50": (
            (q25 <= actual_minutes) & (actual_minutes <= q75)
        ).astype(float),
        "minutesCoverage80": (
            (q10 <= actual_minutes) & (actual_minutes <= q90)
        ).astype(float),
        "minutesWidth50": q75 - q25,
        "minutesWidth80": q90 - q10,
    }


def _aggregate_flat(
    flat: dict,
    weights: np.ndarray,
    case_ids: np.ndarray,
    outcome_ids: np.ndarray,
    target_dates: np.ndarray,
) -> dict:
    total = float(weights.sum())
    result = {
        "cases": int(len(case_ids)),
        "weightSum": total,
        "distinctOutcomes": int(len({str(x) for x in outcome_ids})),
        "isoWeeks": int(
            len({score.iso_week_key(str(x)[:10]) for x in target_dates})
        ),
    }
    for name, values in flat.items():
        result[name] = (
            float((weights * np.asarray(values, dtype=float)).sum() / total)
            if total > 0 else None
        )
    return result


def _fpts_aggregate(draws, actual, weights, case_ids, outcome_ids, target_dates):
    cm = score.case_metrics_flat(draws, actual)
    agg = score.aggregate_metrics(
        cm["flat"], cm["probs"], weights, actual, case_ids,
        outcome_ids, target_dates,
    )
    return cm, agg


def _bootstrap_differences(
    diff_flat: dict,
    weights: np.ndarray,
    target_dates: np.ndarray,
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    names = sorted(diff_flat)
    week_keys = [score.iso_week_key(str(x)[:10]) for x in target_dates]
    weeks = sorted(set(week_keys))
    week_index = {week: index for index, week in enumerate(weeks)}
    indices = np.asarray([week_index[key] for key in week_keys], dtype=np.int64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(weeks), size=(replicates, len(weeks)))
    difference = np.stack(
        [np.asarray(diff_flat[name], dtype=float) for name in names], axis=1
    )
    weighted = difference * np.asarray(weights, dtype=float)[:, None]
    week_sums = np.zeros((len(weeks), len(names)), dtype=float)
    np.add.at(week_sums, indices, weighted)
    week_weights = np.bincount(
        indices, weights=np.asarray(weights, dtype=float),
        minlength=len(weeks),
    )
    sampled = week_sums[draws].sum(axis=1)
    sampled_weights = week_weights[draws].sum(axis=1)
    boot = sampled / sampled_weights[:, None]
    point = weighted.sum(axis=0) / float(weights.sum())
    lower = np.percentile(boot, 2.5, axis=0)
    upper = np.percentile(boot, 97.5, axis=0)
    upper_one_sided = np.percentile(boot, 95.0, axis=0)
    metrics = {}
    for index, name in enumerate(names):
        metrics[name] = {
            "point": float(point[index]),
            "lower95": float(lower[index]),
            "upper95": float(upper[index]),
            "upperOneSided95": float(upper_one_sided[index]),
        }
    return {
        "seed": seed,
        "replicates": replicates,
        "weekBlocks": len(weeks),
        "metrics": metrics,
    }


def _role_change_stats(histories: dict, player_id: str) -> dict:
    rows = []
    for row in histories.get(str(player_id), []) or []:
        if not isinstance(row, dict):
            continue
        if str(row.get("status", "")).casefold() != "played":
            continue
        minutes = row.get("min")
        if not _finite(minutes) or float(minutes) <= 0:
            continue
        rows.append(row)
    rows.sort(key=lambda row: (str(row.get("date", "")), str(row.get("game", ""))))
    prior_count = len(rows)
    last_minutes = float(rows[-1]["min"]) if rows else None
    last_starter = bool(rows[-1].get("starter")) if rows else None
    prior5_mean = None
    if len(rows) >= 6:
        prior5_mean = float(np.mean(
            [float(row["min"]) for row in rows[-6:-1]]
        ))
    one_game_spike = bool(
        len(rows) >= 6 and last_minutes is not None
        and last_minutes >= 24.0
        and last_minutes >= prior5_mean + 8.0
    )
    events = []
    for index, row in enumerate(rows):
        minutes = float(row["min"])
        jump = False
        if index >= 5:
            previous5 = float(np.mean(
                [float(previous["min"]) for previous in rows[index - 5:index]]
            ))
            jump = (
                minutes >= 24.0 and minutes >= previous5 + 8.0
            )
        starter_change = False
        if index >= 8 and bool(row.get("starter")):
            previous_start_rate = float(np.mean([
                1.0 if bool(previous.get("starter")) else 0.0
                for previous in rows[index - 8:index]
            ]))
            starter_change = previous_start_rate < 0.25
        if jump or starter_change:
            events.append({
                "index": index,
                "date": str(row.get("date"))[:10],
                "game": str(row.get("game")),
                "types": (
                    ["minutes_jump"] if jump else []
                ) + (["starter_change"] if starter_change else []),
            })
    latest_change = events[-1] if events else None
    role_change = False
    forecast_index = None
    lag_days = None
    change_date = None
    change_types = []
    if latest_change is not None and prior_count >= 8:
        forecast_index = prior_count - int(latest_change["index"])
        if 1 <= forecast_index <= 5:
            role_change = True
            change_date = latest_change["date"]
            change_types = list(latest_change["types"])
    return {
        "priorPlayedCount": prior_count,
        "lastMinutes": last_minutes,
        "lastStarter": last_starter,
        "prior5Mean": prior5_mean,
        "oneGameSpike": one_game_spike,
        "roleChange": role_change,
        "roleChangeForecastIndex": (
            forecast_index if role_change else None
        ),
        "roleChangeDate": change_date,
        "roleChangeTypes": change_types,
        "finalLagDays": lag_days,
    }


def _load_history_for_groups(db_path: Path, cases: list[dict]) -> dict:
    con = sqlite3.connect(
        "file:" + str(db_path.resolve()) + "?mode=ro&immutable=1", uri=True
    )
    con.execute("PRAGMA query_only = ON")
    index = replay.EvidenceIndex(con)
    cache = {}
    try:
        for case in cases:
            key = (
                str(case.get("origin")),
                str(case.get("targetDate"))[:10],
                case.get("league"),
                case.get("season"),
                case.get("roster") or case.get("rosterId"),
            )
            if key in cache:
                continue
            try:
                evidence = index.evidence(
                    key[0], target_date=key[1], policy="strict",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_opportunity=False,
                    include_schedule=False, league=key[2], season=key[3],
                    roster=key[4],
                    fallback_weights=dict(PRIMARY),
                    fallback_scoring_provenance="dec16_29_cohort_history",
                )
                cache[key] = evidence.get("histories") or {}
            except Exception:
                cache[key] = {}
    finally:
        con.close()
    return cache


def _arm_arrays(challengers, released, arms_names):
    result = {}
    for arm in ("direct", "forest", "composed", "recent"):
        draws = _draws(challengers[f"{arm}_scoreDraws"])
        present = np.asarray(challengers[f"{arm}_present"], dtype=bool)
        result[arm] = (draws, present & _present_mask(draws))
    for arm, key in (("released", "role_on"), ("released_role_off", "role_off")):
        draws = _draws(released[f"{key}_scoreDraws"])
        present = np.asarray(released[f"{key}_present"], dtype=bool)
        result[arm] = (draws, present & _present_mask(draws))
    return result


def _minutes_for_role_arm(released, key: str) -> np.ndarray:
    return _draws(released[f"{key}_minutesDraws"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--freeze", type=Path, default=FREEZE)
    parser.add_argument("--challengers", type=Path, default=CHALLENGERS)
    parser.add_argument("--released", type=Path, default=RELEASED)
    parser.add_argument("--dataset", type=Path, default=TEST_DATASET)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    challengers = np.load(args.challengers)
    released = np.load(args.released)
    case_ids = np.asarray(challengers["caseIds"]).astype(str)
    released_case_ids = np.asarray(released["caseIds"]).astype(str)
    if not np.array_equal(case_ids, released_case_ids):
        raise ValueError("challenger and released case orders differ")
    dataset = mf.read_feature_dataset(args.dataset)
    case_by_id = {
        str(case.get("caseId")): case for case in dataset["cases"]
    }
    cases = [case_by_id[str(case_id)] for case_id in case_ids]
    outcome_ids = np.asarray([str(case.get("outcomeId")) for case in cases])
    target_dates = np.asarray(
        [str(case.get("targetDate"))[:10] for case in cases]
    )
    origins = np.asarray([str(case.get("origin")) for case in cases])
    weights = np.asarray(
        [float(case.get("caseWeight", 1.0)) for case in cases],
        dtype=np.float64,
    )
    actual = np.full(len(cases), np.nan, dtype=np.float64)
    actual_minutes = np.full(len(cases), np.nan, dtype=np.float64)
    outcome_state = np.asarray([""] * len(cases), dtype="U80")
    outcome_reason = np.asarray([""] * len(cases), dtype="U160")
    for index, case in enumerate(cases):
        outcome = dataset["outcomes"].get(str(case.get("outcomeId")))
        value, minutes, state, reason = _outcome_state(outcome)
        outcome_state[index] = state
        outcome_reason[index] = reason or ""
        if value is not None:
            actual[index] = value
        if minutes is not None:
            actual_minutes[index] = minutes
    metric_mask = np.isfinite(actual)
    if not metric_mask.any():
        raise ValueError("no authoritative played outcomes in the test window")
    draws_by_arm = _arm_arrays(challengers, released, MAIN_ARMS)
    all_present = np.ones(len(cases), dtype=bool)
    for arm in MAIN_ARMS:
        all_present &= draws_by_arm[arm][1]
    headline = np.flatnonzero(metric_mask & all_present)
    role_mask = np.flatnonzero(
        metric_mask & draws_by_arm["released"][1]
        & draws_by_arm["released_role_off"][1]
        & np.isfinite(actual_minutes)
    )
    print(
        f"[grade] cases={len(cases)} metric={int(metric_mask.sum())} "
        f"headline={len(headline)} role={len(role_mask)}",
        flush=True,
    )
    # Per-origin HMM application record (all eligible cases for the released arm).
    role_on_applied = np.asarray(released["role_on_roleApplied"], dtype=bool)
    role_on_available = np.asarray(
        released["role_on_roleHmmAvailable"], dtype=bool
    )
    role_on_status = np.asarray(released["role_on_roleStatus"]).astype(str)
    role_on_classification = np.asarray(
        released["role_on_classification"]
    ).astype(str)
    role_off_applied = np.asarray(released["role_off_roleApplied"], dtype=bool)
    role_off_available = np.asarray(
        released["role_off_roleHmmAvailable"], dtype=bool
    )
    role_per_origin = {}
    for origin in sorted(set(origins.tolist())):
        mask = origins == origin
        role_per_origin[origin] = {
            "cases": int(mask.sum()),
            "roleApplied": int((role_on_applied & mask).sum()),
            "roleHmmAvailable": int((role_on_available & mask).sum()),
            "roleStatusCounts": dict(Counter(role_on_status[mask].tolist())),
        }
    # History-derived cohorts.
    histories = _load_history_for_groups(args.db, cases)
    cohort_rows = []
    for index, case in enumerate(cases):
        origin = str(case.get("origin"))
        key = (
            origin, str(case.get("targetDate"))[:10],
            case.get("league"), case.get("season"),
            case.get("roster") or case.get("rosterId"),
        )
        stats = _role_change_stats(
            histories.get(key, {}), str(case.get("playerId"))
        )
        origin_dt = replay.parse_timestamp(origin)
        lag_days = None
        if stats["roleChange"] and stats["roleChangeDate"]:
            lag_days = (
                origin_dt.date()
                - date.fromisoformat(stats["roleChangeDate"])
            ).days
        stats["finalLagDays"] = lag_days
        stats["caseId"] = str(case.get("caseId"))
        stats["playerId"] = str(case.get("playerId"))
        stats["targetDate"] = str(case.get("targetDate"))[:10]
        stats["origin"] = origin
        cohort_rows.append(stats)
    cohort_by_id = {row["caseId"]: row for row in cohort_rows}
    # Headline metrics on the common all-arm set.
    headline_result = {}
    for arm in MAIN_ARMS:
        draws, _present = draws_by_arm[arm]
        if len(headline):
            cm, agg = _fpts_aggregate(
                draws[headline], actual[headline], weights[headline],
                case_ids[headline], outcome_ids[headline],
                target_dates[headline],
            )
            headline_result[arm] = {"metrics": agg}
        else:
            headline_result[arm] = {"metrics": {"cases": 0}}
    # Blend on headline.
    blend_weights = freeze["arms"]["frozen_blend"]["weights"]
    blend_components = freeze["arms"]["frozen_blend"]["components"]
    blend_result = {"cases": 0}
    if len(headline):
        component_draws = [
            draws_by_arm[component][0][headline]
            for component in blend_components
        ]
        component_metrics = [
            score.case_metrics_flat(draws, actual[headline])
            for draws in component_draws
        ]
        a_terms, b_terms = score.mixture_terms(
            component_draws, actual[headline]
        )
        mixture = score.mixture_case_metrics(
            component_draws, actual[headline],
            [float(blend_weights[component]) for component in blend_components],
            component_metrics, a_terms, b_terms,
        )
        blend_metric = score.aggregate_metrics(
            mixture["flat"], mixture["probs"], weights[headline],
            actual[headline], case_ids[headline], outcome_ids[headline],
            target_dates[headline],
        )
        blend_flat = mixture["flat"]
        blend_result = {
            "metrics": blend_metric,
            "weights": {key: float(value) for key, value in blend_weights.items()},
            "components": list(blend_components),
        }
    # Pairwise and per-arm coverage on own evaluated set.
    coverage = {}
    arm_standalone = {}
    for arm in MAIN_ARMS:
        draws, present = draws_by_arm[arm]
        evaluated = np.flatnonzero(metric_mask & present)
        coverage[arm] = {
            "eligibleCases": int(len(cases)),
            "presentCases": int(present.sum()),
            "verifiedPlayedCases": int(metric_mask.sum()),
            "evaluatedCases": int(len(evaluated)),
            "evaluatedDistinctOutcomes": int(
                len({str(outcome_ids[i]) for i in evaluated})
            ),
            "headlineCases": int(len(headline)),
        }
        if len(evaluated):
            _cm, agg = _fpts_aggregate(
                draws[evaluated], actual[evaluated], weights[evaluated],
                case_ids[evaluated], outcome_ids[evaluated],
                target_dates[evaluated],
            )
            arm_standalone[arm] = agg
        else:
            arm_standalone[arm] = {"cases": 0}
    paired_vs_released = {}
    if len(headline):
        released_cm = score.case_metrics_flat(
            draws_by_arm["released"][0][headline], actual[headline]
        )
        for arm in ("direct", "forest", "composed", "recent"):
            draws = draws_by_arm[arm][0]
            cm = score.case_metrics_flat(draws[headline], actual[headline])
            diff = {
                name: cm["flat"][name] - released_cm["flat"][name]
                for name in score.PAIRED_METRICS
            }
            paired_vs_released[arm] = _bootstrap_differences(
                diff, weights[headline], target_dates[headline]
            )
        diff_blend = {
            name: blend_flat[name] - released_cm["flat"][name]
            for name in score.PAIRED_METRICS
        }
        paired_vs_released["frozen_blend"] = _bootstrap_differences(
            diff_blend, weights[headline], target_dates[headline]
        )
    # Gate status uses the common all-arm set and the existing release rules.
    gate_status = {}
    if len(headline):
        rel_metrics = headline_result["released"]["metrics"]
        for arm, arm_payload in [
            (name, headline_result[name])
            for name in ("direct", "forest", "composed", "recent")
        ] + [("frozen_blend", blend_result)]:
            metrics = arm_payload.get("metrics", {})
            if not metrics or metrics.get("cases", 0) == 0:
                gate_status[arm] = {
                    "candidateVersion": (
                        freeze["arms"].get(arm, {}).get("candidateVersion")
                    ),
                    "primaryGatePass": False,
                    "gatePass": False,
                    "reasons": ["NO_COMMON_CASES"],
                }
                continue
            crps_difference = paired_vs_released[arm]["metrics"]["crps"]
            crps_relative = (
                (rel_metrics["crps"] - metrics["crps"]) / rel_metrics["crps"]
            )
            brier_deterioration = (
                metrics["meanBrier"] - rel_metrics["meanBrier"]
            )
            cov50_deterioration = (
                abs(metrics["coverage_50"] - 0.5)
                - abs(rel_metrics["coverage_50"] - 0.5)
            )
            cov80_deterioration = (
                abs(metrics["coverage_80"] - 0.8)
                - abs(rel_metrics["coverage_80"] - 0.8)
            )
            checks = {
                "minDistinctOutcomes": {
                    "observed": metrics["distinctOutcomes"],
                    "required": 500,
                    "pass": metrics["distinctOutcomes"] >= 500,
                },
                "minWeeks": {
                    "observed": metrics["isoWeeks"],
                    "required": 8,
                    "pass": metrics["isoWeeks"] >= 8,
                },
                "crpsImprovementAtLeast1pct": {
                    "observedRelativeImprovement": crps_relative,
                    "requiredRelativeImprovement": 0.01,
                    "pass": crps_relative >= 0.01,
                },
                "bootstrapCrpsUpperBelowZero": {
                    "observedUpper95": crps_difference["upper95"],
                    "pass": crps_difference["upper95"] < 0.0,
                },
                "strictBrierDeteriorationAtMost0.001": {
                    "observed": brier_deterioration,
                    "maximum": 0.001,
                    "pass": brier_deterioration <= 0.001,
                },
                "coverage50ErrorDeteriorationAtMost0.02": {
                    "observed": cov50_deterioration,
                    "maximum": 0.02,
                    "pass": cov50_deterioration <= 0.02,
                },
                "coverage80ErrorDeteriorationAtMost0.02": {
                    "observed": cov80_deterioration,
                    "maximum": 0.02,
                    "pass": cov80_deterioration <= 0.02,
                },
            }
            reasons = [name for name, value in checks.items() if not value["pass"]]
            if metrics["distinctOutcomes"] < 500:
                reasons.append("shortWindowBelowDevelopmentMinimum")
            reasons.extend([
                "comparatorNonAuthoritativeOrUncalibratedIfClassifiedSo",
                "noConfirmationOrHoldoutEvidence",
                "noVerifiedContemporaneousLockInEvidence",
            ])
            gate_status[arm] = {
                "candidateVersion": (
                    freeze["arms"].get(arm, {}).get("candidateVersion")
                    if arm != "frozen_blend" else "frozen_extended_4arm_score_mixture"
                ),
                "primaryGatePass": all(value["pass"] for value in checks.values()),
                "gatePass": False,
                "activationAllowed": False,
                "checks": checks,
                "reasons": sorted(set(reasons)),
            }
    else:
        gate_status = {"status": "no_common_cases", "activationAllowed": False}
    # Role-HMM ablation on the paired role mask.
    role_result = {"cases": 0}
    if len(role_mask):
        role_on_draws = draws_by_arm["released"][0][role_mask]
        role_off_draws = draws_by_arm["released_role_off"][0][role_mask]
        role_on_minutes = _minutes_for_role_arm(released, "role_on")[
            role_mask
        ]
        role_off_minutes = _minutes_for_role_arm(released, "role_off")[
            role_mask
        ]
        minutes_actual = actual_minutes[role_mask]
        role_on_cm = score.case_metrics_flat(
            role_on_draws, actual[role_mask]
        )
        role_off_cm = score.case_metrics_flat(
            role_off_draws, actual[role_mask]
        )
        role_on_agg = score.aggregate_metrics(
            role_on_cm["flat"], role_on_cm["probs"], weights[role_mask],
            actual[role_mask], case_ids[role_mask], outcome_ids[role_mask],
            target_dates[role_mask],
        )
        role_off_agg = score.aggregate_metrics(
            role_off_cm["flat"], role_off_cm["probs"], weights[role_mask],
            actual[role_mask], case_ids[role_mask], outcome_ids[role_mask],
            target_dates[role_mask],
        )
        role_on_minutes_flat = _minutes_flat(
            role_on_minutes, minutes_actual
        )
        role_off_minutes_flat = _minutes_flat(
            role_off_minutes, minutes_actual
        )
        role_on_minutes_agg = _aggregate_flat(
            role_on_minutes_flat, weights[role_mask], case_ids[role_mask],
            outcome_ids[role_mask], target_dates[role_mask],
        )
        role_off_minutes_agg = _aggregate_flat(
            role_off_minutes_flat, weights[role_mask], case_ids[role_mask],
            outcome_ids[role_mask], target_dates[role_mask],
        )
        role_diff_flat = {
            name: role_on_cm["flat"][name] - role_off_cm["flat"][name]
            for name in score.PAIRED_METRICS
        }
        role_diff_flat.update({
            name: role_on_minutes_flat[name] - role_off_minutes_flat[name]
            for name in role_on_minutes_flat
        })
        role_paired = _bootstrap_differences(
            role_diff_flat, weights[role_mask], target_dates[role_mask]
        )
        role_result = {
            "cases": int(len(role_mask)),
            "weightSum": float(weights[role_mask].sum()),
            "distinctOutcomes": int(len(set(outcome_ids[role_mask].tolist()))),
            "isoWeeks": int(len({
                score.iso_week_key(str(x)[:10])
                for x in target_dates[role_mask]
            })),
            "roleOn": {
                "fpts": role_on_agg,
                "minutes": role_on_minutes_agg,
                "roleAppliedCount": int(
                    (role_on_applied[role_mask]).sum()
                ),
                "roleHmmAvailableCount": int(
                    (role_on_available[role_mask]).sum()
                ),
                "roleStatusCounts": dict(Counter(
                    role_on_status[role_mask].tolist()
                )),
                "classificationCounts": dict(Counter(
                    role_on_classification[role_mask].tolist()
                )),
            },
            "roleOff": {
                "fpts": role_off_agg,
                "minutes": role_off_minutes_agg,
                "roleAppliedCount": int(
                    (role_off_applied[role_mask]).sum()
                ),
                "roleHmmAvailableCount": int(
                    (role_off_available[role_mask]).sum()
                ),
            },
            "pairedRoleOnMinusRoleOff": role_paired,
        }
        # Cohort tables (role-on/role-off on the same paired role set).
        def cohort_summary(mask_local):
            indices = role_mask[mask_local]
            if len(indices) == 0:
                return {"cases": 0}
            on_cm = score.case_metrics_flat(
                draws_by_arm["released"][0][indices], actual[indices]
            )
            off_cm = score.case_metrics_flat(
                draws_by_arm["released_role_off"][0][indices],
                actual[indices],
            )
            on_agg = score.aggregate_metrics(
                on_cm["flat"], on_cm["probs"], weights[indices],
                actual[indices], case_ids[indices], outcome_ids[indices],
                target_dates[indices],
            )
            off_agg = score.aggregate_metrics(
                off_cm["flat"], off_cm["probs"], weights[indices],
                actual[indices], case_ids[indices], outcome_ids[indices],
                target_dates[indices],
            )
            on_min = _minutes_flat(
                _minutes_for_role_arm(released, "role_on")[indices],
                actual_minutes[indices],
            )
            off_min = _minutes_flat(
                _minutes_for_role_arm(released, "role_off")[indices],
                actual_minutes[indices],
            )
            on_min_agg = _aggregate_flat(
                on_min, weights[indices], case_ids[indices],
                outcome_ids[indices], target_dates[indices],
            )
            off_min_agg = _aggregate_flat(
                off_min, weights[indices], case_ids[indices],
                outcome_ids[indices], target_dates[indices],
            )
            return {
                "cases": int(len(indices)),
                "distinctOutcomes": int(len(set(
                    outcome_ids[indices].tolist()
                ))),
                "isoWeeks": int(len({
                    score.iso_week_key(str(x)[:10])
                    for x in target_dates[indices]
                })),
                "roleOnFptsCrps": on_agg["crps"],
                "roleOffFptsCrps": off_agg["crps"],
                "roleOnMinutesMae": on_min_agg["minutesMedianMae"],
                "roleOffMinutesMae": off_min_agg["minutesMedianMae"],
                "roleOnCoverage50": on_agg["coverage_50"],
                "roleOnCoverage80": on_agg["coverage_80"],
                "roleOnWidth50": on_agg["width_50"],
                "roleOnWidth80": on_agg["width_80"],
                "roleOnFpts": on_agg,
                "roleOffFpts": off_agg,
                "roleOnMinutes": on_min_agg,
                "roleOffMinutes": off_min_agg,
            }
        cohort_payload = {}
        for label, predicate in (
            ("rookie", lambda row: row["priorPlayedCount"] == 0),
            ("thinHistory", lambda row: 1 <= row["priorPlayedCount"] <= 7),
            ("establishedRecentRoleChange",
             lambda row: row["roleChange"]),
            ("oneGameSpike", lambda row: row["oneGameSpike"]),
        ):
            local = np.asarray([
                bool(predicate(cohort_by_id[str(case_id)]))
                for case_id in case_ids[role_mask]
            ])
            cohort_payload[label] = cohort_summary(local)
        for index_value in range(1, 6):
            local = np.asarray([
                bool(cohort_by_id[str(case_id)].get(
                    "roleChangeForecastIndex") == index_value)
                for case_id in case_ids[role_mask]
            ])
            cohort_payload[f"roleChangeForecast{index_value}"] = (
                cohort_summary(local)
            )
        # One-game-spike responsiveness and false-breakout counts.
        spike_indices = role_mask[
            np.asarray([
                bool(cohort_by_id[str(case_id)]["oneGameSpike"])
                for case_id in case_ids[role_mask]
            ])
        ]
        spike_summary = {"cases": int(len(spike_indices))}
        if len(spike_indices):
            upward_flags = []
            false_breakout_flags = []
            for index in spike_indices:
                stats = cohort_by_id[str(case_ids[index])]
                if stats["prior5Mean"] is None:
                    continue
                median_minutes = float(np.median(
                    _minutes_for_role_arm(released, "role_on")[index]
                ))
                upward = median_minutes > stats["prior5Mean"] + 3.0
                actual_minutes_value = actual_minutes[index]
                sustained = (
                    actual_minutes_value >= stats["prior5Mean"] + 4.0
                )
                upward_flags.append(upward)
                false_breakout_flags.append(upward and not sustained)
            spike_summary.update({
                "upwardRevisionCases": int(sum(upward_flags)),
                "falseBreakoutCases": int(sum(false_breakout_flags)),
                "falseBreakoutRateAmongUpward": (
                    float(sum(
                        1 for up, bad in zip(upward_flags, false_breakout_flags)
                        if up and bad
                    )) / float(sum(upward_flags))
                    if sum(upward_flags) else None
                ),
            })
        role_change_mask = np.asarray([
            bool(cohort_by_id[str(case_id)]["roleChange"])
            for case_id in case_ids
        ])
        lag_values = [
            cohort_by_id[str(case_ids[index])]["finalLagDays"]
            for index in np.flatnonzero(role_change_mask)
            if cohort_by_id[str(case_ids[index])]["finalLagDays"] is not None
        ]
        role_result["cohorts"] = cohort_payload
        role_result["oneGameSpike"] = spike_summary
        role_result["roleChangeLagDays"] = {
            "cases": len(lag_values),
            "min": min(lag_values) if lag_values else None,
            "median": float(np.median(lag_values)) if lag_values else None,
            "max": max(lag_values) if lag_values else None,
        }
        role_result["perOriginHmmApplication"] = role_per_origin
        role_result["thinHistoryCounts"] = {
            "rookie": int(sum(
                1 for row in cohort_rows if row["priorPlayedCount"] == 0
            )),
            "thin1to7": int(sum(
                1 for row in cohort_rows
                if 1 <= row["priorPlayedCount"] <= 7
            )),
            "hmmAvailable": int(role_on_available.sum()),
            "hmmUnavailable": int((~role_on_available).sum()),
            "roleApplied": int(role_on_applied.sum()),
            "roleNotApplied": int((~role_on_applied).sum()),
        }
    # Outcome and coverage summary.
    outcome_counts = dict(Counter(outcome_state.tolist()))
    coverage_summary = {
        "eligibleCases": int(len(cases)),
        "authoritativePlayedCases": int(metric_mask.sum()),
        "headlineCommonCases": int(len(headline)),
        "rolePairedCases": int(len(role_mask)),
        "outcomeStateCounts": outcome_counts,
        "targetDateCounts": dict(Counter(target_dates.tolist())),
        "originCounts": dict(Counter(origins.tolist())),
    }
    scorecard = {
        "schemaVersion": "dec16-29-scorecard-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "labels": {
            "diagnosticOnly": True,
            "authoritative": False,
            "activationAllowed": False,
            "releaseGateEvidence": False,
            "historicalReconstruction": True,
            "testOutcomesUsedForTuning": False,
        },
        "freeze": {
            "path": str(args.freeze.relative_to(ROOT)),
            "sha256": sha256_file(args.freeze),
            "trainingCutoff": freeze["trainingCutoff"],
            "testWindow": freeze["testWindow"],
        },
        "inputs": {
            "testDataset": str(args.dataset.relative_to(ROOT)),
            "testDatasetManifestSha256": sha256_file(
                args.dataset / "manifest.json"
            ),
            "database": {
                "path": str(args.db.relative_to(ROOT)),
                "sha256": sha256_file(args.db),
            },
            "challengerPredictionsSha256": sha256_file(args.challengers),
            "releasedPredictionsSha256": sha256_file(args.released),
        },
        "coverage": coverage_summary,
        "headline": {
            "cases": int(len(headline)),
            "distinctOutcomes": (
                int(len(set(outcome_ids[headline].tolist())))
                if len(headline) else 0
            ),
            "isoWeeks": (
                int(len({
                    score.iso_week_key(str(x)[:10])
                    for x in target_dates[headline]
                })) if len(headline) else 0
            ),
            "arms": headline_result,
            "frozenBlend": blend_result,
            "pairedVsReleased": paired_vs_released,
        },
        "armCoverage": coverage,
        "armStandalone": arm_standalone,
        "gateStatus": gate_status,
        "roleHmmAblation": role_result,
        "cohorts": {
            field: {
                "counts": dict(Counter(
                    bool(row.get(field)) for row in cohort_rows
                )),
            }
            for field in ("roleChange", "oneGameSpike")
        },
        "reproduction": [
            "cd /home/aether/Documents/fantasy/fantasy-projections",
            "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
            "implementation/scripts/stage2_live_capture_20261228.py --mode prepare "
            "--working-db data/eval/20261229/dec16-29/working/coverage.sqlite3 "
            "--run-root data/eval/20261229/dec16-29/refresh-runs",
            "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
            "-m fantasy_projections ml build-features "
            "--db data/eval/20261229/dec16-29/working/coverage.sqlite3 "
            "--start 2026-12-16 --end 2026-12-29 --scoring primary --origins 3 "
            "--output data/eval/20261229/dec16-29/test-dataset",
            "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
            "implementation/scripts/eval_dec16_29_predict_challengers.py",
            "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
            "implementation/scripts/eval_dec16_29_predict_released.py",
            "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
            "implementation/scripts/eval_dec16_29_grade.py",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "scorecard.json", scorecard)
    # Case-level audit sheet.
    with gzip.open(args.output_dir / "case-labels.jsonl.gz", "wt", encoding="utf-8") as handle:
        for index, case in enumerate(cases):
            row = {
                "caseId": str(case_ids[index]),
                "outcomeId": str(outcome_ids[index]),
                "targetDate": str(target_dates[index]),
                "origin": str(origins[index]),
                "outcomeState": str(outcome_state[index]),
                "outcomeReason": str(outcome_reason[index]),
                "actual": (
                    float(actual[index]) if np.isfinite(actual[index]) else None
                ),
                "actualMinutes": (
                    float(actual_minutes[index])
                    if np.isfinite(actual_minutes[index]) else None
                ),
                **{
                    key: value
                    for key, value in cohort_by_id[str(case_ids[index])].items()
                },
                "releasedPresent": bool(
                    draws_by_arm["released"][1][index]
                ),
                "releasedRoleApplied": bool(role_on_applied[index]),
                "releasedRoleHmmAvailable": bool(role_on_available[index]),
            }
            handle.write(json.dumps(_jsonable(row), sort_keys=True) + "\n")
    # Markdown report.
    lines = [
        "# December 16-29, 2026 evaluation scorecard (diagnostic)",
        "",
        "**Status: retrospective diagnostic only. No activation; no release-gate claim.**",
        "",
        "## Inputs",
        "",
        f"- Freeze manifest: `{scorecard['freeze']['path']}` "
        f"(SHA-256 `{scorecard['freeze']['sha256']}`)",
        f"- Training cutoff: `{freeze['trainingCutoff']}`",
        f"- Test target dates: `{freeze['testWindow']['targetDateStart']}` "
        f"through `{freeze['testWindow']['targetDateEnd']}`",
        f"- Test dataset: `{scorecard['inputs']['testDataset']}`",
        f"- Private DB: `{scorecard['inputs']['database']['path']}` "
        f"(SHA-256 `{scorecard['inputs']['database']['sha256']}`)",
        "",
        "## Case coverage and outcomes",
        "",
        f"- Eligible cases: {coverage_summary['eligibleCases']}",
        f"- Authoritative played cases: "
        f"{coverage_summary['authoritativePlayedCases']}",
        f"- Headline common-all-arm cases: "
        f"{coverage_summary['headlineCommonCases']}",
        f"- Outcome states: `{outcome_counts}`",
        f"- Target-date counts: `{coverage_summary['targetDateCounts']}`",
        "",
        "### Per-arm coverage",
        "",
        "| Arm | Present | Verified played | Evaluated | Headline |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in MAIN_ARMS:
        item = coverage[arm]
        lines.append(
            f"| {arm} | {item['presentCases']} | "
            f"{item['verifiedPlayedCases']} | {item['evaluatedCases']} | "
            f"{item['headlineCases']} |"
        )
    lines += [
        "",
        "## Common headline scorecard",
        "",
        f"Common cases: **{len(headline)}**; distinct outcomes: "
        f"**{scorecard['headline']['distinctOutcomes']}**; ISO weeks: "
        f"**{scorecard['headline']['isoWeeks']}**.",
        "",
        "| Arm | CRPS | Median MAE | Cov50 | Cov80 | Width50 | Width80 | Mean Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    headline_metrics = {
        arm: headline_result[arm].get("metrics", {})
        for arm in MAIN_ARMS
    }
    headline_metrics["frozen_blend"] = blend_result.get("metrics", {})
    for arm in ("released", "direct", "forest", "composed", "recent",
                "frozen_blend"):
        m = headline_metrics.get(arm) or {}
        if not m or m.get("cases", 0) == 0:
            lines.append(f"| {arm} | — | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {arm} | {m['crps']:.6f} | {m['medianMae']:.6f} | "
            f"{m['coverage_50']:.4f} | {m['coverage_80']:.4f} | "
            f"{m['width_50']:.4f} | {m['width_80']:.4f} | "
            f"{m['meanBrier']:.6f} |"
        )
    lines += [
        "",
        "Paired CRPS differences (arm minus released, ISO-week-block bootstrap, "
        "2,000 replicates, seed 20261220):",
        "",
        "| Arm | Point | 95% CI |",
        "|---|---:|---|",
    ]
    for arm, paired in paired_vs_released.items():
        crps = (paired.get("metrics") or {}).get("crps") or {}
        lines.append(
            f"| {arm} | {crps.get('point')} | "
            f"[{crps.get('lower95')}, {crps.get('upper95')}] |"
        )
    lines += [
        "",
        "## Gate status",
        "",
        "The existing release gate requires at least 500 distinct played "
        "outcomes over at least 8 ISO weeks in development, an authoritative "
        "released comparator, confirmation/holdout evidence, and verified "
        "Lock-In evidence. This short window does not satisfy those minima; "
        "all arms are therefore non-activation evidence.",
        "",
        f"`gateStatus` is recorded in full in the JSON scorecard. "
        f"Activation allowed: **false**.",
        "",
        "## Role-HMM ablation (released model)",
        "",
    ]
    if role_result.get("cases", 0):
        r_on = role_result["roleOn"]["fpts"]
        r_off = role_result["roleOff"]["fpts"]
        m_on = role_result["roleOn"]["minutes"]
        m_off = role_result["roleOff"]["minutes"]
        role_paired_crps = (
            role_result["pairedRoleOnMinusRoleOff"].get("metrics", {})
            .get("crps", {})
        )
        role_paired_minutes = (
            role_result["pairedRoleOnMinusRoleOff"].get("metrics", {})
            .get("minutesMedianMae", {})
        )
        lines += [
            f"- Paired cases: {role_result['cases']}; distinct outcomes: "
            f"{role_result['distinctOutcomes']}; ISO weeks: "
            f"{role_result['isoWeeks']}",
            f"- Role-on FPTS CRPS: {r_on['crps']:.6f}; role-off: "
            f"{r_off['crps']:.6f}; paired CRPS difference: "
            f"{role_paired_crps.get('point')} "
            f"(95% CI {role_paired_crps.get('lower95')}.."
            f"{role_paired_crps.get('upper95')})",
            f"- Role-on minutes median MAE: {m_on['minutesMedianMae']:.6f}; "
            f"role-off: {m_off['minutesMedianMae']:.6f}; paired difference: "
            f"{role_paired_minutes.get('point')} "
            f"(95% CI {role_paired_minutes.get('lower95')}.."
            f"{role_paired_minutes.get('upper95')})",
            f"- Role-applied cases: "
            f"{role_result['roleOn']['roleAppliedCount']}; HMM-available: "
            f"{role_result['roleOn']['roleHmmAvailableCount']}; "
            f"role status counts: "
            f"`{role_result['roleOn']['roleStatusCounts']}`",
            f"- One-game spikes: {role_result['oneGameSpike'].get('cases')}; "
            f"upward revisions: "
            f"{role_result['oneGameSpike'].get('upwardRevisionCases')}; "
            f"false breakouts: "
            f"{role_result['oneGameSpike'].get('falseBreakoutCases')}; "
            f"rate among upward revisions: "
            f"{role_result['oneGameSpike'].get('falseBreakoutRateAmongUpward')}",
            f"- Role-change lag (days from documented change to origin): "
            f"`{role_result.get('roleChangeLagDays')}`",
            "- Per-origin HMM application is in `scorecard.json` under "
            "`roleHmmAblation.perOriginHmmApplication`.",
        ]
    else:
        lines.append("No paired role-HMM cases were available.")
    lines += [
        "",
        "## Reproduction",
        "",
        "```bash",
        *scorecard["reproduction"],
        "```",
        "",
        "Detailed metrics, gate checks, paired bootstraps, cohort tables and "
        "hashes are in `scorecard.json`.",
        "",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "ok",
                "scorecard": str(args.output_dir / "scorecard.json"),
                "report": str(args.report),
                "cases": len(cases),
                "headlineCases": int(len(headline)),
                "roleCases": int(len(role_mask)),
                "elapsedSeconds": round(time.perf_counter() - started, 3),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
