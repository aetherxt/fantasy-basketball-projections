#!/usr/bin/env python3
"""Tune Task 2 candidate hyperparameters on the development block only.

The development block outcomes select the minutes, opportunity-rate,
conversion and residual-scale settings for ``pooled_fixed``/``online_update``
and the simple ``recent_workload`` reference, using the fast likelihood/MAE
rules frozen in the evaluation plan.  No confirmation/final-validation outcome
is read.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import math
import pickle
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import online_role_eval as oe  # noqa: E402
from model import replay_origin as ro  # noqa: E402
from model import ml_features as mf  # noqa: E402

DEFAULT_DB = ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"
DEFAULT_CASES = ROOT / "data/eval/20261230/online-role-updates/cases/cases.jsonl.gz"
DEFAULT_OUTCOMES = ROOT / "data/eval/20261230/online-role-updates/cases/outcomes.jsonl.gz"
DEFAULT_PRIORS = (
    ROOT / "data/eval/20261230/online-role-updates/priors/development.pkl"
)
DEFAULT_OUTPUT = (
    ROOT / "implementation/evaluation-run-20261230/online-role-updates/tuning-params.json"
)

COUNT_CHANNELS = ("fga2", "fga3", "fta", "ast", "oreb", "dreb", "stl", "blk", "tov")
SHOT_CHANNELS = ("fg2", "fg3", "ft")
_WORKER = {}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")


def load_outcomes(path: Path) -> dict[str, dict]:
    outcomes = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                outcomes[str(record.get("outcomeId"))] = record
    return outcomes


def actual_from_outcome(outcome: dict) -> dict | None:
    if not isinstance(outcome, dict):
        return None
    if not outcome.get("playedVerified"):
        return None
    if not mf.outcome_authoritative(outcome, oe.PRIMARY_WEIGHTS):
        return None
    minutes = outcome.get("minutes")
    box = outcome.get("boxScore") or {}
    if minutes is None or not math.isfinite(float(minutes)):
        return None
    fga = int(box.get("fga", 0) or 0)
    fg3a = int(box.get("fg3a", 0) or 0)
    fgm = int(box.get("fgm", 0) or 0)
    fg3m = int(box.get("fg3m", 0) or 0)
    ftm = int(box.get("ftm", 0) or 0)
    return {
        "minutes": float(minutes),
        "counts": {
            "fga2": max(0, fga - fg3a), "fga3": fg3a,
            "fta": int(box.get("fta", 0) or 0),
            "ast": int(box.get("ast", 0) or 0),
            "oreb": int(box.get("oreb", 0) or 0),
            "dreb": int(box.get("dreb", 0) or 0),
            "stl": int(box.get("stl", 0) or 0),
            "blk": int(box.get("blk", 0) or 0),
            "tov": int(box.get("tov", 0) or 0),
        },
        "conversion": {
            "fg2": (max(0, fgm - fg3m), max(0, fga - fg3a)),
            "fg3": (fg3m, fg3a),
            "ft": (ftm, int(box.get("fta", 0) or 0)),
        },
    }


def _worker_init(db_path: str, prior_path: str):
    connection = sqlite3.connect(
        "file:" + str(Path(db_path).resolve()) + "?mode=ro&immutable=1", uri=True)
    connection.execute("PRAGMA query_only = ON")
    index = ro.EvidenceIndex(connection)
    with open(prior_path, "rb") as handle:
        prior_pool = pickle.load(handle)
    _WORKER.update({
        "connection": connection, "index": index, "prior_pool": prior_pool,
    })


def _empty_accumulators():
    pool = oe.POOLED_TUNING
    recent = oe.RECENT_TUNING
    n_s0, n_s1 = len(pool["sigmaS0"]), len(pool["sigmaS1"])
    r_s0, r_s1 = len(recent["sigmaS0"]), len(recent["sigmaS1"])
    return {
        "pooled_minutes_abs": np.zeros((len(pool["minutesHalfLives"]),
                                        len(pool["minutesPriorGames"]))),
        "pooled_minutes_sq": np.zeros_like(
            np.zeros((len(pool["minutesHalfLives"]), len(pool["minutesPriorGames"])))),
        "pooled_minutes_w": np.zeros_like(
            np.zeros((len(pool["minutesHalfLives"]), len(pool["minutesPriorGames"])))),
        "pooled_sigma_nll": np.zeros((len(pool["minutesHalfLives"]),
                                      len(pool["minutesPriorGames"]), n_s0, n_s1)),
        "pooled_rate_nll": np.zeros((len(pool["rateHalfLives"]),
                                     len(pool["ratePriorMinutes"]))),
        "pooled_conv_nll": np.zeros((len(pool["conversionHalfLives"]),
                                     len(pool["conversionPriorAttempts"]))),
        "recent_minutes_abs": np.zeros((len(recent["minutesHalfLives"]),
                                        len(recent["minutesPriorGames"]))),
        "recent_minutes_sq": np.zeros((len(recent["minutesHalfLives"]),
                                       len(recent["minutesPriorGames"]))),
        "recent_minutes_w": np.zeros((len(recent["minutesHalfLives"]),
                                      len(recent["minutesPriorGames"]))),
        "recent_sigma_nll": np.zeros((len(recent["minutesHalfLives"]),
                                      len(recent["minutesPriorGames"]), r_s0, r_s1)),
        "recent_rate_nll": np.zeros((len(recent["rateHalfLives"]),
                                     len(recent["ratePriorMinutes"]))),
        "recent_conv_nll": np.zeros((len(recent["conversionHalfLives"]),
                                     len(recent["conversionPriorAttempts"]))),
        "caseCount": 0,
        "weightSum": 0.0,
    }


def _sum_into(target: dict, source: dict):
    for key, value in source.items():
        if isinstance(value, np.ndarray):
            target[key] = target[key] + value
        elif key == "weightSum":
            target[key] += float(value)
        elif key == "caseCount":
            target[key] += int(value)


def _run_origin(spec: dict):
    origin = spec["origin"]
    cases = spec["cases"]
    prior_pool = _WORKER["prior_pool"]
    index = _WORKER["index"]
    evidence = index.evidence(
        origin, target_date=str(origin)[:10], policy="strict",
        calibration_mode="none", include_team=False,
        include_role_events=False, include_injuries=False,
        include_opportunity=False, include_schedule=False,
        fallback_weights=dict(oe.PRIMARY_WEIGHTS),
        fallback_scoring_provenance="online_role_eval_primary_fallback",
    )
    histories = evidence.get("histories") or {}
    acc = _empty_accumulators()
    pool = oe.POOLED_TUNING
    recent = oe.RECENT_TUNING
    s0_grid, s1_grid = np.meshgrid(
        np.asarray(pool["sigmaS0"], dtype=float),
        np.asarray(pool["sigmaS1"], dtype=float), indexing="ij")
    rs0_grid, rs1_grid = np.meshgrid(
        np.asarray(recent["sigmaS0"], dtype=float),
        np.asarray(recent["sigmaS1"], dtype=float), indexing="ij")
    for case in cases:
        weight = float(case.get("caseWeight", 1.0 / 3.0))
        actual = case["actual"]
        pid = str(case.get("playerId"))
        target_day = str(case.get("targetDate"))[:10]
        team = case.get("team")
        rows = oe._played_rows(histories.get(pid, []), target_day)
        fixed_through = case.get("fixedThroughDate")
        rows_fixed = (
            [row for row in rows
             if str(row.get("date", ""))[:10] <= str(fixed_through)[:10]]
            if fixed_through else [])
        cohort = oe.assign_case_cohort(rows_fixed, prior_pool, target_day)
        use_rookie = bool(case.get("trueRookie")) and int(
            case.get("priorVerifiedAppearances") or 0) <= 5
        return_case = bool(case.get("injuryReturn")) and case.get("returnHorizon") is not None
        multiplier = float(pool["returnHalfLifeMultiplier"]) if return_case else 1.0
        prior = oe._pool_prior_means(prior_pool, cohort,
                                     use_rookie_pool=use_rookie)
        m_prior = prior["minutesMean"]
        rates_prior = prior["rates"]
        conv_prior = prior["conversion"]
        league_prior = ((prior_pool.get("priors") or {}).get("league") or {})
        league_rates = league_prior.get("rates", {})
        league_conv = league_prior.get("conversion", {})
        league_minutes = float(
            ((prior_pool.get("pools") or {}).get(None) or {}).get(
                "minutesMean", 22.0))
        minutes = np.asarray([float(r.get("min", 0) or 0) for r in rows],
                             dtype=float)
        counts_rows = [oe.form._counts(r) for r in rows] if rows else []
        actual_minutes = float(actual["minutes"])
        actual_counts = actual["counts"]
        actual_conv = actual["conversion"]
        abs_m = actual["minutes"]

        # Pooled minutes / sigma.
        for hi, h in enumerate(pool["minutesHalfLives"]):
            w = oe._daily_weights(rows, target_day, float(h) * multiplier, team) \
                if rows else np.zeros(0)
            e_eff = float(w.sum())
            s_min = float(np.dot(w, minutes)) if rows else 0.0
            for ni, n in enumerate(pool["minutesPriorGames"]):
                m_hat = (s_min + float(n) * m_prior) / max(e_eff + float(n), 1e-9)
                residual = actual_minutes - m_hat
                acc["pooled_minutes_abs"][hi, ni] += weight * abs(residual)
                acc["pooled_minutes_sq"][hi, ni] += weight * residual * residual
                acc["pooled_minutes_w"][hi, ni] += weight
                denom = max(e_eff + float(n), 1.0)
                sigma2 = s0_grid ** 2 + s1_grid ** 2 / denom
                sigma2 = np.maximum(sigma2, 1e-6)
                nll = 0.5 * np.log(2.0 * math.pi * sigma2) \
                    + (residual * residual) / (2.0 * sigma2)
                acc["pooled_sigma_nll"][hi, ni] += weight * nll
        # Pooled rates.
        for hi, h in enumerate(pool["rateHalfLives"]):
            w = oe._daily_weights(rows, target_day, float(h) * multiplier, team) \
                if rows else np.zeros(0)
            e_eff = float(np.dot(w, minutes)) if rows else 0.0
            totals = {key: 0.0 for key in COUNT_CHANNELS}
            for i, counts in enumerate(counts_rows):
                wi = float(w[i])
                for key in COUNT_CHANNELS:
                    totals[key] += wi * float(counts.get(key, 0) or 0)
            for ei, e0 in enumerate(pool["ratePriorMinutes"]):
                nll = 0.0
                for key in COUNT_CHANNELS:
                    prior_rate = float(rates_prior.get(key, 0.0) or 0.0)
                    pred = (totals[key] + float(e0) * prior_rate) \
                        / max(e_eff + float(e0), 1e-9)
                    mean_count = max(actual_minutes * pred, 1e-9)
                    y = float(actual_counts.get(key, 0) or 0)
                    nll += mean_count - y * math.log(mean_count)
                acc["pooled_rate_nll"][hi, ei] += weight * nll
        # Pooled conversion.
        for hi, h in enumerate(pool["conversionHalfLives"]):
            w = oe._daily_weights(rows, target_day, float(h) * multiplier, team) \
                if rows else np.zeros(0)
            a_eff = {key: 0.0 for key in SHOT_CHANNELS}
            m_eff = {key: 0.0 for key in SHOT_CHANNELS}
            for i, counts in enumerate(counts_rows):
                wi = float(w[i])
                a_eff["fg2"] += wi * counts["fga2"]
                a_eff["fg3"] += wi * counts["fga3"]
                a_eff["ft"] += wi * counts["fta"]
                m_eff["fg2"] += wi * counts["fg2m"]
                m_eff["fg3"] += wi * counts["fg3m"]
                m_eff["ft"] += wi * counts["ftm"]
            for ai, a0 in enumerate(pool["conversionPriorAttempts"]):
                nll = 0.0
                for key in SHOT_CHANNELS:
                    p0 = float(conv_prior.get(key, 0.45) or 0.45)
                    alpha = m_eff[key] + float(a0) * p0
                    beta = (a_eff[key] - m_eff[key]) + float(a0) * (1.0 - p0)
                    makes, attempts = actual_conv[key]
                    alpha = max(alpha, 1e-6)
                    beta = max(beta, 1e-6)
                    nll -= (
                        math.lgamma(makes + alpha)
                        + math.lgamma(attempts - makes + beta)
                        - math.lgamma(attempts + alpha + beta)
                        - (math.lgamma(alpha) + math.lgamma(beta)
                           - math.lgamma(alpha + beta))
                    )
                acc["pooled_conv_nll"][hi, ai] += weight * nll

        # Recent-workload reference.
        h_long = float(recent["longRunHalfLifeDays"])
        n_long = float(recent["longRunMinutesPriorGames"])
        e_long = float(recent["longRunRatePriorMinutes"])
        a_long = float(recent["longRunConversionPriorAttempts"])
        w_long = oe._daily_weights(rows, target_day, h_long, team) \
            if rows else np.zeros(0)
        e_long_eff = float(w_long.sum())
        s_long_min = float(np.dot(w_long, minutes)) if rows else 0.0
        m_long = (s_long_min + n_long * league_minutes) \
            / max(e_long_eff + n_long, 1e-9)
        long_rate_exposure = float(np.dot(w_long, minutes)) if rows else 0.0
        long_rate_totals = {key: 0.0 for key in COUNT_CHANNELS}
        long_conv_attempts = {key: 0.0 for key in SHOT_CHANNELS}
        long_conv_makes = {key: 0.0 for key in SHOT_CHANNELS}
        for i, counts in enumerate(counts_rows):
            wl = float(w_long[i])
            for key in COUNT_CHANNELS:
                long_rate_totals[key] += wl * float(counts.get(key, 0) or 0)
            long_conv_attempts["fg2"] += wl * counts["fga2"]
            long_conv_attempts["fg3"] += wl * counts["fga3"]
            long_conv_attempts["ft"] += wl * counts["fta"]
            long_conv_makes["fg2"] += wl * counts["fg2m"]
            long_conv_makes["fg3"] += wl * counts["fg3m"]
            long_conv_makes["ft"] += wl * counts["ftm"]
        for hi, h in enumerate(recent["minutesHalfLives"]):
            w = oe._daily_weights(rows, target_day, float(h), team) \
                if rows else np.zeros(0)
            e_eff = float(w.sum())
            s_min = float(np.dot(w, minutes)) if rows else 0.0
            for ni, n in enumerate(recent["minutesPriorGames"]):
                m_hat = (s_min + float(n) * m_long) / max(e_eff + float(n), 1e-9)
                residual = actual_minutes - m_hat
                acc["recent_minutes_abs"][hi, ni] += weight * abs(residual)
                acc["recent_minutes_sq"][hi, ni] += weight * residual * residual
                acc["recent_minutes_w"][hi, ni] += weight
                denom = max(e_eff + float(n), 1.0)
                sigma2 = rs0_grid ** 2 + rs1_grid ** 2 / denom
                sigma2 = np.maximum(sigma2, 1e-6)
                nll = 0.5 * np.log(2.0 * math.pi * sigma2) \
                    + (residual * residual) / (2.0 * sigma2)
                acc["recent_sigma_nll"][hi, ni] += weight * nll
        for hi, h in enumerate(recent["rateHalfLives"]):
            w = oe._daily_weights(rows, target_day, float(h), team) \
                if rows else np.zeros(0)
            e_eff = float(np.dot(w, minutes)) if rows else 0.0
            totals = {key: 0.0 for key in COUNT_CHANNELS}
            for i, counts in enumerate(counts_rows):
                wi = float(w[i])
                for key in COUNT_CHANNELS:
                    totals[key] += wi * float(counts.get(key, 0) or 0)
            for ei, e0 in enumerate(recent["ratePriorMinutes"]):
                nll = 0.0
                for key in COUNT_CHANNELS:
                    league_rate = float(league_rates.get(key, 0.0) or 0.0)
                    long_mean = (
                        long_rate_totals[key] + e_long * league_rate
                    ) / max(long_rate_exposure + e_long, 1e-9)
                    pred = (totals[key] + float(e0) * long_mean) \
                        / max(e_eff + float(e0), 1e-9)
                    mean_count = max(actual_minutes * pred, 1e-9)
                    y = float(actual_counts.get(key, 0) or 0)
                    nll += mean_count - y * math.log(mean_count)
                acc["recent_rate_nll"][hi, ei] += weight * nll
        for hi, h in enumerate(recent["conversionHalfLives"]):
            w = oe._daily_weights(rows, target_day, float(h), team) \
                if rows else np.zeros(0)
            a_eff = {key: 0.0 for key in SHOT_CHANNELS}
            m_eff = {key: 0.0 for key in SHOT_CHANNELS}
            for i, counts in enumerate(counts_rows):
                wi = float(w[i])
                a_eff["fg2"] += wi * counts["fga2"]
                a_eff["fg3"] += wi * counts["fga3"]
                a_eff["ft"] += wi * counts["fta"]
                m_eff["fg2"] += wi * counts["fg2m"]
                m_eff["fg3"] += wi * counts["fg3m"]
                m_eff["ft"] += wi * counts["ftm"]
            for ai, a0 in enumerate(recent["conversionPriorAttempts"]):
                nll = 0.0
                for key in SHOT_CHANNELS:
                    league_pct = float(league_conv.get(key, 0.45) or 0.45)
                    long_pct = (
                        long_conv_makes[key] + a_long * league_pct
                    ) / max(long_conv_attempts[key] + a_long, 1e-9)
                    alpha = m_eff[key] + float(a0) * long_pct
                    beta = (a_eff[key] - m_eff[key]) + float(a0) * (1.0 - long_pct)
                    makes, attempts = actual_conv[key]
                    alpha = max(alpha, 1e-6)
                    beta = max(beta, 1e-6)
                    nll -= (
                        math.lgamma(makes + alpha)
                        + math.lgamma(attempts - makes + beta)
                        - math.lgamma(attempts + alpha + beta)
                        - (math.lgamma(alpha) + math.lgamma(beta)
                           - math.lgamma(alpha + beta))
                    )
                acc["recent_conv_nll"][hi, ai] += weight * nll
        acc["caseCount"] += 1
        acc["weightSum"] += weight
    return acc


def _select_minutes(acc: dict, prefix: str, tuning: dict):
    abs_m = acc[f"{prefix}_minutes_abs"]
    sq = acc[f"{prefix}_minutes_sq"]
    weights = acc[f"{prefix}_minutes_w"]
    sigma_nll = acc[f"{prefix}_sigma_nll"]
    best = None
    for hi, h in enumerate(tuning["minutesHalfLives"]):
        for ni, n in enumerate(tuning["minutesPriorGames"]):
            w = float(weights[hi, ni])
            if w <= 0:
                continue
            mae = float(abs_m[hi, ni] / w)
            rmse = math.sqrt(max(0.0, float(sq[hi, ni] / w)))
            flat_index = int(np.argmin(sigma_nll[hi, ni]))
            s0i, s1i = np.unravel_index(flat_index, sigma_nll[hi, ni].shape)
            key = (mae, rmse, -float(h))
            if best is None or key < best["key"]:
                best = {
                    "key": key, "mae": mae, "rmse": rmse,
                    "minutesHalfLifeDays": int(h),
                    "minutesPriorGames": int(n),
                    "sigmaS0": int(tuning["sigmaS0"][int(s0i)]),
                    "sigmaS1": int(tuning["sigmaS1"][int(s1i)]),
                    "sigmaNll": float(sigma_nll[hi, ni, s0i, s1i]),
                    "hi": hi, "ni": ni,
                }
    if best is None:
        raise ValueError("no valid minutes grid values")
    best.pop("key", None)
    return best


def _select_grid(acc: dict, key: str, grid_a: tuple, grid_b: tuple,
                 name_a: str, name_b: str, tie_break):
    values = acc[key]
    best_index = None
    for i, a in enumerate(grid_a):
        for j, b in enumerate(grid_b):
            value = float(values[i, j])
            candidate = (value,) + tie_break(a, b)
            if best_index is None or candidate < best_index[0]:
                best_index = (candidate, i, j, value)
    _, i, j, value = best_index
    return {name_a: int(grid_a[i]), name_b: int(grid_b[j]), "value": value}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--outcomes", type=Path, default=DEFAULT_OUTCOMES)
    parser.add_argument("--priors", type=Path, default=DEFAULT_PRIORS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    outcomes = load_outcomes(args.outcomes)
    cases = []
    with gzip.open(args.cases, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            case = json.loads(line)
            if case.get("block") != "development":
                continue
            actual = actual_from_outcome(outcomes.get(str(case.get("outcomeId"))))
            if actual is None:
                continue
            case = dict(case)
            case["actual"] = actual
            cases.append(case)
    if not cases:
        raise SystemExit("no authoritative development cases")
    groups: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        groups[str(case.get("origin"))].append(case)
    specs = [{"origin": origin, "cases": rows}
             for origin, rows in sorted(groups.items())]
    print(f"[tune] {len(cases)} authoritative dev cases in {len(specs)} origins; "
          f"workers={args.workers}", flush=True)
    acc = _empty_accumulators()
    safe_workers = oe.memory_aware_worker_limit(args.workers, hard_cap=6)
    if safe_workers < int(args.workers):
        print(f"[{("tune" if "dispersion" not in name else "dispersion")}] capping workers {args.workers} -> {safe_workers}", flush=True)
    workers = max(1, min(safe_workers, len(specs)))
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, initializer=_worker_init,
            initargs=(str(args.db), str(args.priors))) as pool:
        futures = [pool.submit(_run_origin, spec) for spec in specs]
        done = 0
        for future in concurrent.futures.as_completed(futures):
            _sum_into(acc, future.result())
            done += 1
            if done % 10 == 0 or done == len(specs):
                print(f"[tune] {done}/{len(specs)} origins", flush=True)
    pooled_minutes = _select_minutes(acc, "pooled", oe.POOLED_TUNING)
    recent_minutes = _select_minutes(acc, "recent", oe.RECENT_TUNING)
    pooled_rates = _select_grid(
        acc, "pooled_rate_nll", oe.POOLED_TUNING["rateHalfLives"],
        oe.POOLED_TUNING["ratePriorMinutes"], "rateHalfLifeDays",
        "ratePriorMinutes", lambda a, b: (a, b))
    pooled_conv = _select_grid(
        acc, "pooled_conv_nll", oe.POOLED_TUNING["conversionHalfLives"],
        oe.POOLED_TUNING["conversionPriorAttempts"], "conversionHalfLifeDays",
        "conversionPriorAttempts", lambda a, b: (a, b))
    recent_rates = _select_grid(
        acc, "recent_rate_nll", oe.RECENT_TUNING["rateHalfLives"],
        oe.RECENT_TUNING["ratePriorMinutes"], "rateHalfLifeDays",
        "ratePriorMinutes", lambda a, b: (a, b))
    recent_conv = _select_grid(
        acc, "recent_conv_nll", oe.RECENT_TUNING["conversionHalfLives"],
        oe.RECENT_TUNING["conversionPriorAttempts"], "conversionHalfLifeDays",
        "conversionPriorAttempts", lambda a, b: (a, b))
    pooled = {
        "minutesHalfLifeDays": pooled_minutes["minutesHalfLifeDays"],
        "minutesPriorGames": pooled_minutes["minutesPriorGames"],
        "rateHalfLifeDays": pooled_rates["rateHalfLifeDays"],
        "ratePriorMinutes": pooled_rates["ratePriorMinutes"],
        "conversionHalfLifeDays": pooled_conv["conversionHalfLifeDays"],
        "conversionPriorAttempts": pooled_conv["conversionPriorAttempts"],
        "sigmaS0": pooled_minutes["sigmaS0"],
        "sigmaS1": pooled_minutes["sigmaS1"],
        "returnHalfLifeMultiplier": float(
            oe.POOLED_TUNING["returnHalfLifeMultiplier"]),
        "returnExtraSigma": float(oe.POOLED_TUNING["returnExtraSigma"]),
        "returnSigmaDecay": float(oe.POOLED_TUNING["returnSigmaDecay"]),
    }
    recent = {
        "minutesHalfLifeDays": recent_minutes["minutesHalfLifeDays"],
        "minutesPriorGames": recent_minutes["minutesPriorGames"],
        "rateHalfLifeDays": recent_rates["rateHalfLifeDays"],
        "ratePriorMinutes": recent_rates["ratePriorMinutes"],
        "conversionHalfLifeDays": recent_conv["conversionHalfLifeDays"],
        "conversionPriorAttempts": recent_conv["conversionPriorAttempts"],
        "sigmaS0": recent_minutes["sigmaS0"],
        "sigmaS1": recent_minutes["sigmaS1"],
        "longRunHalfLifeDays": float(oe.RECENT_TUNING["longRunHalfLifeDays"]),
        "longRunMinutesPriorGames": float(
            oe.RECENT_TUNING["longRunMinutesPriorGames"]),
        "longRunRatePriorMinutes": float(
            oe.RECENT_TUNING["longRunRatePriorMinutes"]),
        "longRunConversionPriorAttempts": float(
            oe.RECENT_TUNING["longRunConversionPriorAttempts"]),
    }
    payload = {
        "schemaVersion": "online-role-tuning-params-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "labels": {
            "tunedOn": "development", "confirmationOutcomesOpened": False,
            "finalValidationOutcomesOpened": False,
        },
        "developmentCases": len(cases),
        "weightSum": float(acc["weightSum"]),
        "pooled": pooled,
        "recent": recent,
        "objectives": {
            "pooledMinutes": pooled_minutes,
            "pooledRates": pooled_rates,
            "pooledConversion": pooled_conv,
            "recentMinutes": recent_minutes,
            "recentRates": recent_rates,
            "recentConversion": recent_conv,
            "pooledRateNllGrid": acc["pooled_rate_nll"].tolist(),
            "pooledConvNllGrid": acc["pooled_conv_nll"].tolist(),
            "recentRateNllGrid": acc["recent_rate_nll"].tolist(),
            "recentConvNllGrid": acc["recent_conv_nll"].tolist(),
        },
        "grids": {
            "pooled": oe.POOLED_TUNING,
            "recent": oe.RECENT_TUNING,
        },
        "inputs": {
            "database": {"path": str(args.db), "sha256": oe.sha256_file(args.db)},
            "cases": {"path": str(args.cases), "sha256": oe.sha256_file(args.cases)},
            "outcomes": {"path": str(args.outcomes),
                         "sha256": oe.sha256_file(args.outcomes)},
            "priors": {"path": str(args.priors),
                       "sha256": oe.sha256_file(args.priors)},
            "script": {"path": str(Path(__file__).resolve()),
                       "sha256": oe.sha256_file(Path(__file__).resolve())},
        },
        "elapsedSeconds": round(time.perf_counter() - started, 3),
    }
    write_json(args.output, payload)
    print(json.dumps({"pooled": pooled, "recent": recent,
                      "developmentCases": len(cases),
                      "elapsedSeconds": payload["elapsedSeconds"]},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
