"""Shared input envelope, scoring and evaluation runner for prospective-2027.

Part II challengers and the Part I grader share one evaluation vocabulary:

* the **input envelope** exposes origin-known cases, verified outcome labels,
  cohort/strata fields, scoring identity and the paired forecast seed rule;
* the **evaluation runner** consumes arm forecasts keyed by canonical case key
  (or a contract-shaped forecast package) and reports coverage denominators,
  matched-set metrics, paired week-block bootstrap contrasts, and per-block
  breakdowns;
* diagnostics built on already-inspected Task 2 blocks are labelled
  ``development`` or ``diagnostic`` (never confirmation/final validation), and
  records are marked ``diagnostic`` so they can never qualify an arm for
  release.

Data sources (read-only)
------------------------
Retrospective envelope (default):
``data/eval/20261230/online-role-updates/`` (Task 2 point-in-time dataset,
cases, outcomes, features) joined with the committed Task 2 case labels
``implementation/evaluation-run-20261230/online-role-updates/scorecard/case-labels.jsonl.gz``
and optionally the retained paired arm predictions under
``data/eval/20261230/online-role-updates/predictions/predictions-merged.npz``.
Source hashes are verified against Task 2 ``source-hashes.json``.

The synthetic envelope fixture lives at
``model/fixtures/prospective-2027/envelope/`` and covers a normal pair, a
verified DNP, an unverified outcome, repeated origins for one outcome and two
ISO weeks.

Metrics match the Task 2 grader formulas: empirical CRPS, median MAE, 50/80%
central-interval coverage and width, strict-beat Brier over the frozen
threshold grid, weighted means by case weight, and an ISO-week block bootstrap
(2,000 replicates, seed 20261220) with a player-cluster sensitivity check.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import pickle
import tempfile
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from . import prospective_contract as pc

ROOT = Path(__file__).resolve().parents[1]
EVAL_VERSION = "prospective-2027-eval-1"
SCORECARD_VERSION = "prospective-2027-scorecard-1"
ENVELOPE_VERSION = pc.ENVELOPE_VERSION
# Bump when the materialized retrospective envelope changes shape so stale
# pickled caches are ignored and rebuilt.
ENVELOPE_BUILD = "envelope-build-2"

DEFAULT_RETRO_ROOT = ROOT / "data/eval/20261230/online-role-updates"
DEFAULT_TASK2_SOURCE_HASHES = (
    ROOT / "implementation/evaluation-run-20261230/online-role-updates/"
    "source-hashes.json"
)
DEFAULT_TASK2_LABELS = (
    ROOT / "implementation/evaluation-run-20261230/online-role-updates/"
    "scorecard/case-labels.jsonl.gz"
)
DEFAULT_TASK2_PREDICTIONS = (
    ROOT / "data/eval/20261230/online-role-updates/predictions/"
    "predictions-merged.npz"
)
DEFAULT_RETRO_DB = ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"
DEFAULT_ENVELOPE_FIXTURE = ROOT / "model/fixtures/prospective-2027/envelope"

METRIC_NAMES = (
    "fptsCrps",
    "fptsMedianMae",
    "fptsCoverage50",
    "fptsCoverage80",
    "fptsWidth50",
    "fptsWidth80",
    "meanBrier",
    "minutesMedianMae",
    "minutesCoverage50",
    "minutesCoverage80",
    "minutesWidth50",
    "minutesWidth80",
)
CONTRAST_METRICS = (
    "fptsCrps",
    "fptsMedianMae",
    "meanBrier",
    "minutesMedianMae",
)
RESULT_CATEGORIES = ("issued", "fallback", "official_zero", "diagnostic")
FORECAST_CATEGORIES = (
    "issued",
    "fallback",
    "official_zero",
    "diagnostic",
    "abstained",
    "error",
    "missing",
)
OUTCOME_STATE_ORDER = (
    pc.OUTCOME_VERIFIED_PLAYED,
    pc.OUTCOME_VERIFIED_DNP,
    pc.OUTCOME_PENDING,
    pc.OUTCOME_MISSING,
    pc.OUTCOME_UNVERIFIED,
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _read_jsonl(path) -> list[dict]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"malformed JSON at {path}:{line_number}: {exc}") from exc
    return rows


def _write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(pc.canonical_json(row) + "\n")


def iso_week(target_date) -> str:
    if isinstance(target_date, datetime):
        day = target_date.date()
    elif isinstance(target_date, date):
        day = target_date
    else:
        day = date.fromisoformat(str(target_date)[:10])
    year, week, _ = day.isocalendar()
    return f"{year}-W{week:02d}"


def _case_target_date(case) -> str:
    target = case.get("targetDate") or case.get("target_date")
    if target:
        return str(target)[:10]
    tipoff = case.get("scheduledTipoffUtc") or case.get("targetScheduledTipoff")
    if tipoff:
        return str(tipoff)[:10]
    origin = case.get("scheduledOriginUtc") or case.get("origin")
    if origin:
        return str(origin)[:10]
    raise ValueError("case has no target date")


def eval_key(case) -> str:
    """Canonical forecast key for an envelope case."""
    if "caseKey" in case and case.get("canonicalCase"):
        return str(case["caseKey"])
    canonical = case.get("canonicalCase")
    if isinstance(canonical, dict) and canonical.get("caseKey"):
        return str(canonical["caseKey"])
    if "caseKey" in case:
        return str(case["caseKey"])
    raise ValueError("case has no canonical caseKey")


def player_game_key(case) -> str:
    if case.get("playerGameKey"):
        return str(case["playerGameKey"])
    canonical = case.get("canonicalCase") or {}
    return pc.player_game_key(
        str(case.get("season") or canonical.get("season")),
        str(case.get("gameId") or canonical.get("gameId")),
        str(case.get("playerId") or canonical.get("playerId")),
    )


def primary_scoring() -> dict:
    return pc.scoring_block()


# ---------------------------------------------------------------------------
# Flat metric arrays (parity with the Task 2 scorecard formulas)
# ---------------------------------------------------------------------------


def fpts_flat_metrics(draws, actual, *, thresholds=pc.THRESHOLDS) -> dict:
    draws = np.asarray(draws, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[0] != actual.shape[0]:
        raise ValueError("fpts draws must be (n_cases, n_draws) matching actual")
    if draws.shape[0] == 0:
        return {name: np.zeros(0, dtype=np.float64) for name in (
            "fptsCrps", "fptsMedianMae", "fptsCoverage50", "fptsCoverage80",
            "fptsWidth50", "fptsWidth80", "meanBrier")}
    n_draws = draws.shape[1]
    sorted_draws = np.sort(draws, axis=1)
    abs_error = np.abs(draws - actual[:, None])
    first = abs_error.mean(axis=1)
    index = np.arange(n_draws, dtype=np.float64)
    second = (sorted_draws * (2.0 * index - n_draws + 1.0)).sum(axis=1) / (
        n_draws * n_draws)
    crps = first - second
    q10, q25, q50, q75, q90 = np.quantile(
        draws, [0.10, 0.25, 0.50, 0.75, 0.90], axis=1)
    brier_sum = np.zeros(draws.shape[0], dtype=np.float64)
    for threshold in thresholds:
        probability = (draws > threshold).mean(axis=1)
        outcome = (actual > threshold).astype(np.float64)
        brier_sum += (probability - outcome) ** 2
    return {
        "fptsCrps": crps,
        "fptsMedianMae": np.abs(q50 - actual),
        "fptsCoverage50": ((q25 <= actual) & (actual <= q75)).astype(np.float64),
        "fptsCoverage80": ((q10 <= actual) & (actual <= q90)).astype(np.float64),
        "fptsWidth50": q75 - q25,
        "fptsWidth80": q90 - q10,
        "meanBrier": brier_sum / len(thresholds),
    }


def minutes_flat_metrics(draws, actual) -> dict:
    draws = np.asarray(draws, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[0] != actual.shape[0]:
        raise ValueError(
            "minutes draws must be (n_cases, n_draws) matching actual")
    if draws.shape[0] == 0:
        return {name: np.zeros(0, dtype=np.float64) for name in (
            "minutesMedianMae", "minutesCoverage50", "minutesCoverage80",
            "minutesWidth50", "minutesWidth80")}
    q10, q25, q50, q75, q90 = np.quantile(
        draws, [0.10, 0.25, 0.50, 0.75, 0.90], axis=1)
    return {
        "minutesMedianMae": np.abs(q50 - actual),
        "minutesCoverage50": ((q25 <= actual) & (actual <= q75)).astype(np.float64),
        "minutesCoverage80": ((q10 <= actual) & (actual <= q90)).astype(np.float64),
        "minutesWidth50": q75 - q25,
        "minutesWidth80": q90 - q10,
    }


def weighted_mean(values, weights, mask=None) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        values = values[mask]
        weights = weights[mask]
    if not len(values):
        return None
    total = float(weights.sum())
    if total <= 0:
        return None
    return float((values * weights).sum() / total)


# ---------------------------------------------------------------------------
# Week-block bootstrap (2,000 replicates, seed 20261220)
# ---------------------------------------------------------------------------


def _week_design(week_keys, *, seed, replicates):
    weeks = sorted(set(str(week) for week in week_keys))
    week_index = {week: index for index, week in enumerate(weeks)}
    indices = np.asarray([week_index[str(week)] for week in week_keys],
                         dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, len(weeks), size=(int(replicates), len(weeks))) \
        if weeks else np.zeros((int(replicates), 0), dtype=np.int64)
    return {"weeks": weeks, "indices": indices, "draws": draws,
            "seed": int(seed), "replicates": int(replicates)}


def _bootstrap_from_design(diff_arrays: dict, weights, design, *,
                           names=None, cluster_indices=None, cluster_count=None):
    names = list(names or sorted(diff_arrays))
    weights = np.asarray(weights, dtype=np.float64)
    n_names = len(names)
    total_weight = float(weights.sum())
    n_blocks = len(design["weeks"])
    result = {"blocks": n_blocks, "seed": design["seed"],
              "replicates": design["replicates"]}
    if n_blocks == 0 or n_names == 0 or total_weight <= 0:
        result["metrics"] = {}
        return result
    matrix = np.stack([np.asarray(diff_arrays[name], dtype=np.float64)
                       for name in names], axis=1)
    weighted = matrix * weights[:, None]
    block_sums = np.zeros((n_blocks, n_names), dtype=np.float64)
    np.add.at(block_sums, design["indices"], weighted)
    block_weights = np.bincount(design["indices"], weights=weights,
                                minlength=n_blocks)
    sampled = block_sums[design["draws"]].sum(axis=1)
    sampled_weights = block_weights[design["draws"]].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = sampled / sampled_weights[:, None]
    point = weighted.sum(axis=0) / total_weight
    lower = np.percentile(boot, 2.5, axis=0)
    upper = np.percentile(boot, 97.5, axis=0)
    one_sided = np.percentile(boot, 95.0, axis=0)
    result["metrics"] = {
        name: {
            "point": float(point[index]),
            "lower95": float(lower[index]),
            "upper95": float(upper[index]),
            "upperOneSided95": float(one_sided[index]),
        }
        for index, name in enumerate(names)
    }
    return result


def paired_bootstrap(diff_arrays: dict, weights, week_keys, *,
                     player_keys=None, seed=pc.BOOTSTRAP_SEED,
                     replicates=pc.BOOTSTRAP_REPLICATES,
                     names=None) -> dict:
    """Week-block bootstrap with a player-cluster sensitivity check."""
    week_design = _week_design(week_keys, seed=seed, replicates=replicates)
    week = _bootstrap_from_design(diff_arrays, weights, week_design,
                                  names=names)
    out = {"weekBlock": week, "playerCluster": None}
    if player_keys is not None:
        players = sorted(set(str(key) for key in player_keys))
        player_index = {player: index for index, player in enumerate(players)}
        indices = np.asarray([player_index[str(key)] for key in player_keys],
                             dtype=np.int64)
        rng = np.random.default_rng(int(seed))
        draws = rng.integers(0, len(players),
                             size=(int(replicates), len(players))) \
            if players else np.zeros((int(replicates), 0), dtype=np.int64)
        design = {"weeks": players, "indices": indices, "draws": draws,
                  "seed": int(seed), "replicates": int(replicates)}
        out["playerCluster"] = _bootstrap_from_design(
            diff_arrays, weights, design, names=names)
    return out


# ---------------------------------------------------------------------------
# Forecast normalization
# ---------------------------------------------------------------------------


def _parse_result_block(block, *, kind_hint=None):
    """Return (fpts, minutes) arrays from a contract result block or dict."""
    if not isinstance(block, dict):
        return None, None
    minutes = block.get("minutes")
    fpts = block.get("fpts")
    box_lines = block.get("boxLines")
    minutes_arr = None
    fpts_arr = None
    if minutes is not None:
        minutes_arr = np.asarray(minutes, dtype=np.float64)
    if fpts is not None:
        fpts_arr = np.asarray(fpts, dtype=np.float64)
    elif box_lines is not None:
        weights = pc.PRIMARY_WEIGHTS if kind_hint is None else kind_hint
        _, scored, errors = pc.validate_box_lines(
            box_lines, weights=weights, expected_fpts=None, draw_count=None)
        if errors:
            return None, None
        fpts_arr = np.asarray(scored, dtype=np.float64)
    return fpts_arr, minutes_arr


def normalize_forecast(item) -> dict:
    """Normalize a forecast record or result mapping for evaluation.

    Returns a dict with keys: category, rawStatus, reason, diagnostic,
    provenanceKind, fpts, minutes, hasResult, fallback.
    """
    if item is None:
        return {"category": "missing", "rawStatus": "missing",
                "reason": pc.REASON_MISSING_FORECAST, "diagnostic": False,
                "provenanceKind": None, "fpts": None, "minutes": None,
                "hasResult": False, "fallback": None}
    if not isinstance(item, dict):
        raise TypeError(f"forecast must be a dict or None, got {type(item)!r}")
    if item.get("recordType") == "forecast":
        status = item.get("status")
        reason = item.get("reason")
        provenance = item.get("provenance") or {}
        kind = provenance.get("kind")
        diagnostic = bool(item.get("diagnostic"))
        if kind == "retrospective_diagnostic":
            diagnostic = True
        result = item.get("result")
        if status not in pc.FORECAST_RESULT_STATUSES:
            return {"category": status if status in ("abstained", "error")
                    else "error",
                    "rawStatus": status or "error",
                    "reason": reason or "unspecified",
                    "diagnostic": diagnostic, "provenanceKind": kind,
                    "fpts": None, "minutes": None, "hasResult": False,
                    "fallback": item.get("fallback")}
        weights = None
        if item.get("arm") == "released_baseline":
            weights = pc.PRIMARY_WEIGHTS
        fpts, minutes = _parse_result_block(result, kind_hint=weights)
        if status == pc.FORECAST_STATUS_OFFICIAL_ZERO and fpts is None \
                and minutes is None:
            # Official zero without explicit draws: deterministic zeros.
            fpts = np.zeros(pc.DRAW_COUNT, dtype=np.float64)
            minutes = np.zeros(pc.DRAW_COUNT, dtype=np.float64)
        diagnostic = diagnostic or status == pc.FORECAST_STATUS_DIAGNOSTIC
        if diagnostic:
            category = "diagnostic"
        elif status == pc.FORECAST_STATUS_FALLBACK:
            category = "fallback"
        elif status == pc.FORECAST_STATUS_OFFICIAL_ZERO:
            category = "official_zero"
        else:
            category = "issued"
        return {"category": category, "rawStatus": status,
                "reason": reason, "diagnostic": diagnostic,
                "provenanceKind": kind, "fpts": fpts, "minutes": minutes,
                "hasResult": fpts is not None and minutes is not None,
                "fallback": item.get("fallback")}
    # Normalized mapping form.
    status = str(item.get("status") or "missing")
    reason = item.get("reason")
    diagnostic = bool(item.get("diagnostic"))
    kind = item.get("provenanceKind", item.get("kind"))
    if kind == "retrospective_diagnostic":
        diagnostic = True
    if status in ("missing", "abstained", "error"):
        return {"category": status if status != "missing" else "missing",
                "rawStatus": status, "reason": reason,
                "diagnostic": diagnostic, "provenanceKind": kind,
                "fpts": None, "minutes": None, "hasResult": False,
                "fallback": item.get("fallback")}
    fpts, minutes = _parse_result_block(item)
    if fpts is None and minutes is None and \
            status == pc.FORECAST_STATUS_OFFICIAL_ZERO:
        n = int(item.get("drawCount") or pc.DRAW_COUNT)
        fpts = np.zeros(n, dtype=np.float64)
        minutes = np.zeros(n, dtype=np.float64)
    if diagnostic or status == pc.FORECAST_STATUS_DIAGNOSTIC:
        category = "diagnostic"
    elif status == pc.FORECAST_STATUS_FALLBACK:
        category = "fallback"
    elif status == pc.FORECAST_STATUS_OFFICIAL_ZERO:
        category = "official_zero"
    elif status == pc.FORECAST_STATUS_ISSUED:
        category = "issued"
    else:
        category = "error"
    return {"category": category, "rawStatus": status, "reason": reason,
            "diagnostic": diagnostic, "provenanceKind": kind,
            "fpts": fpts, "minutes": minutes,
            "hasResult": fpts is not None and minutes is not None,
            "fallback": item.get("fallback")}


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------


def _case_weight(case, weights=None) -> float:
    if weights is not None and eval_key(case) in weights:
        return float(weights[eval_key(case)])
    value = case.get("caseWeight", case.get("case_weight"))
    return 1.0 if value is None else float(value)


def _case_block(case, block_field="block") -> str:
    if block_field in case and case[block_field]:
        return str(case[block_field])
    return "all"


def _result_mask(norm) -> bool:
    return (norm["category"] in RESULT_CATEGORIES and norm["hasResult"]
            and norm["fpts"] is not None and norm["minutes"] is not None)


def _coverage_summary(cases, norms, arm, masks):
    n = len(cases)
    outcome_states = masks["outcomeStates"]
    authoritative = masks["authoritative"]
    result_mask = masks["resultMask"]
    release_mask = masks["releaseEligible"]
    categories = Counter()
    categories_authoritative = Counter()
    raw_statuses = Counter()
    kinds = Counter()
    for index in range(n):
        norm = norms[index]
        categories[norm["category"]] += 1
        raw_statuses[str(norm["rawStatus"])] += 1
        if norm["provenanceKind"]:
            kinds[str(norm["provenanceKind"])] += 1
        if authoritative[index]:
            categories_authoritative[norm["category"]] += 1
    outcome_counts = {state: int((outcome_states == state).sum())
                      for state in OUTCOME_STATE_ORDER}
    auth_count = int(authoritative.sum())
    result_auth = int((result_mask & authoritative).sum())
    release_auth = int((release_mask & authoritative).sum())
    distinct_outcomes = len({player_game_key(case) for case in cases})
    auth_outcomes = len({
        player_game_key(case) for index, case in enumerate(cases)
        if authoritative[index]})
    weeks = sorted({iso_week(_case_target_date(case)) for case in cases})
    auth_weeks = sorted({
        iso_week(_case_target_date(case)) for index, case in enumerate(cases)
        if authoritative[index]})
    return {
        "cases": n,
        "distinctOutcomes": distinct_outcomes,
        "isoWeeks": len(weeks),
        "weightSum": float(sum(_case_weight(case) for case in cases)),
        "authoritativeCases": auth_count,
        "authoritativeOutcomes": auth_outcomes,
        "authoritativeIsoWeeks": len(auth_weeks),
        "outcomeStates": outcome_counts,
        "forecastCategories": {key: int(categories.get(key, 0))
                               for key in FORECAST_CATEGORIES},
        "forecastCategoriesOnAuthoritative": {
            key: int(categories_authoritative.get(key, 0))
            for key in FORECAST_CATEGORIES},
        "rawStatusCounts": dict(sorted(raw_statuses.items())),
        "provenanceKinds": dict(sorted(kinds.items())),
        "forecastAvailableOnAuthoritative": result_auth,
        "forecastAvailableRate": (result_auth / auth_count) if auth_count else None,
        "releaseEligibleOnAuthoritative": release_auth,
        "releaseEligibleRate": (release_auth / auth_count) if auth_count else None,
    }


def _arm_metrics_on_mask(cases, masks, arm, mask):
    mask = np.asarray(mask, dtype=bool)
    indices = np.flatnonzero(mask)
    if not len(indices):
        return {"counts": {"cases": 0, "distinctOutcomes": 0, "isoWeeks": 0,
                           "weightSum": 0.0}, "metrics": {}}
    actual_fpts = masks["actualFpts"][indices]
    actual_minutes = masks["actualMinutes"][indices]
    weights = masks["weights"][indices]
    fpts = np.stack([masks["fpts"][arm][index] for index in indices])
    minutes = np.stack([masks["minutes"][arm][index] for index in indices])
    flat = {}
    flat.update(fpts_flat_metrics(fpts, actual_fpts))
    flat.update(minutes_flat_metrics(minutes, actual_minutes))
    metrics = {name: weighted_mean(flat[name], weights)
               for name in METRIC_NAMES}
    outcomes = {player_game_key(cases[index]) for index in indices}
    weeks = {iso_week(_case_target_date(cases[index])) for index in indices}
    return {
        "counts": {
            "cases": int(len(indices)),
            "distinctOutcomes": len(outcomes),
            "isoWeeks": len(weeks),
            "weekKeys": sorted(weeks),
            "weightSum": float(weights.sum()),
        },
        "metrics": metrics,
    }


def _contrast(cases, masks, left, right, mask, *,
              bootstrap_replicates=pc.BOOTSTRAP_REPLICATES,
              bootstrap_seed=pc.BOOTSTRAP_SEED):
    mask = np.asarray(mask, dtype=bool)
    indices = np.flatnonzero(mask)
    if len(indices) < 2:
        return {"counts": {"cases": int(len(indices)),
                           "distinctOutcomes": len({
                               player_game_key(cases[i]) for i in indices}),
                           "isoWeeks": len({
                               iso_week(_case_target_date(cases[i]))
                               for i in indices}),
                           "weightSum": float(masks["weights"][indices].sum())},
                "metrics": {}, "point": {}, "relativeFptsCrpsPct": None}
    actual_fpts = masks["actualFpts"][indices]
    actual_minutes = masks["actualMinutes"][indices]
    weights = masks["weights"][indices]
    left_fpts = np.stack([masks["fpts"][left][i] for i in indices])
    left_min = np.stack([masks["minutes"][left][i] for i in indices])
    right_fpts = np.stack([masks["fpts"][right][i] for i in indices])
    right_min = np.stack([masks["minutes"][right][i] for i in indices])
    lf = {}
    lf.update(fpts_flat_metrics(left_fpts, actual_fpts))
    lf.update(minutes_flat_metrics(left_min, actual_minutes))
    rf = {}
    rf.update(fpts_flat_metrics(right_fpts, actual_fpts))
    rf.update(minutes_flat_metrics(right_min, actual_minutes))
    diff = {name: lf[name] - rf[name] for name in METRIC_NAMES}
    point = {name: weighted_mean(diff[name], weights) for name in METRIC_NAMES}
    rel = None
    right_crps = weighted_mean(rf["fptsCrps"], weights)
    left_crps = weighted_mean(lf["fptsCrps"], weights)
    if right_crps not in (None, 0.0) and left_crps is not None:
        rel = 100.0 * (left_crps - right_crps) / right_crps
    weeks = [_case_target_date(cases[i]) for i in indices]
    week_keys = [iso_week(day) for day in weeks]
    players = [player_game_key(cases[i]) for i in indices]
    contrast_arrays = {name: diff[name] for name in CONTRAST_METRICS}
    boot = paired_bootstrap(
        contrast_arrays, weights, week_keys, player_keys=players,
        seed=bootstrap_seed, replicates=bootstrap_replicates)
    outcomes = {player_game_key(cases[i]) for i in indices}
    return {
        "counts": {
            "cases": int(len(indices)),
            "distinctOutcomes": len(outcomes),
            "isoWeeks": len({iso_week(day) for day in weeks}),
            "weekKeys": sorted({iso_week(day) for day in weeks}),
            "weightSum": float(weights.sum()),
        },
        "point": {name: point[name] for name in CONTRAST_METRICS},
        "metrics": {name: point[name] for name in METRIC_NAMES},
        "relativeFptsCrpsPct": rel,
        "bootstrap": {
            "weekBlock": boot["weekBlock"],
            "playerCluster": boot["playerCluster"],
            "seed": int(bootstrap_seed),
            "replicates": int(bootstrap_replicates),
        },
        "leftMetrics": {name: weighted_mean(lf[name], weights)
                        for name in METRIC_NAMES},
        "rightMetrics": {name: weighted_mean(rf[name], weights)
                         for name in METRIC_NAMES},
    }


def evaluate_forecasts(cases, forecasts, outcomes, *,
                       control_arm=None, candidate_arms=None, arms=None,
                       block_field="block", thresholds=pc.THRESHOLDS,
                       bootstrap_replicates=pc.BOOTSTRAP_REPLICATES,
                       bootstrap_seed=pc.BOOTSTRAP_SEED,
                       include_blocks=True) -> dict:
    """Evaluate arm forecasts against verified labels on an envelope slice.

    ``cases`` are envelope cases (canonical ``caseKey`` + ``playerGameKey``,
    ``targetDate``, ``caseWeight``, optional ``block``/``evidenceRole``).
    ``forecasts`` maps ``arm -> {caseKey: forecast record or normalized
    mapping}``.  ``outcomes`` maps ``playerGameKey -> outcome label``.
    """
    cases = list(cases)
    if not cases:
        raise ValueError("evaluate_forecasts requires at least one case")
    outcomes = outcomes or {}
    all_arms: list[str] = []
    if arms is not None:
        all_arms = list(arms)
    else:
        for arm in forecasts:
            if arm not in all_arms:
                all_arms.append(arm)
    for arm in list(forecasts):
        if arm not in all_arms:
            all_arms.append(arm)
    if control_arm is not None and control_arm not in all_arms:
        all_arms.append(control_arm)
    if candidate_arms is None:
        candidate_arms = [arm for arm in all_arms if arm != control_arm]
    else:
        candidate_arms = list(candidate_arms)
    n = len(cases)
    keys = [eval_key(case) for case in cases]
    if len(set(keys)) != n:
        raise ValueError("cases contain duplicate canonical case keys")
    weights = np.asarray([_case_weight(case) for case in cases], dtype=np.float64)
    target_dates = [_case_target_date(case) for case in cases]
    weeks = [iso_week(day) for day in target_dates]
    player_keys = [player_game_key(case) for case in cases]

    outcome_states = np.empty(n, dtype=object)
    actual_fpts = np.full(n, np.nan, dtype=np.float64)
    actual_minutes = np.full(n, np.nan, dtype=np.float64)
    for index, case in enumerate(cases):
        outcome = outcomes.get(player_game_key(case))
        if outcome is None:
            outcome_states[index] = pc.OUTCOME_MISSING
            continue
        state = outcome.get("outcomeState") or outcome.get("outcome_state")
        if state not in OUTCOME_STATE_ORDER:
            raise ValueError(f"unknown outcome state {state!r}")
        outcome_states[index] = state
        if state == pc.OUTCOME_VERIFIED_PLAYED:
            fpts = outcome.get("actualFpts", outcome.get("fpts"))
            minutes = outcome.get("actualMinutes", outcome.get("minutes"))
            if fpts is None or minutes is None:
                raise ValueError(
                    "verified_played label requires actualFpts and "
                    f"actualMinutes ({player_game_key(case)})")
            actual_fpts[index] = float(fpts)
            actual_minutes[index] = float(minutes)
    authoritative = outcome_states == pc.OUTCOME_VERIFIED_PLAYED

    norms: dict[str, list[dict]] = {}
    fpts_arrays: dict[str, list] = {}
    minute_arrays: dict[str, list] = {}
    result_masks: dict[str, np.ndarray] = {}
    release_masks: dict[str, np.ndarray] = {}
    for arm in all_arms:
        arm_forecasts = (forecasts or {}).get(arm, {}) or {}
        arm_norms = [normalize_forecast(arm_forecasts.get(key)) for key in keys]
        norms[arm] = arm_norms
        fpts_list = [None] * n
        minutes_list = [None] * n
        result_mask = np.zeros(n, dtype=bool)
        release_mask = np.zeros(n, dtype=bool)
        for index, norm in enumerate(arm_norms):
            if not _result_mask(norm):
                continue
            fpts = norm["fpts"]
            minutes = norm["minutes"]
            if fpts.ndim != 1 or minutes.ndim != 1 or len(fpts) != len(minutes):
                raise ValueError(
                    f"{arm} case {keys[index]}: fpts/minutes draw lengths differ")
            if not (np.isfinite(fpts).all() and np.isfinite(minutes).all()):
                raise ValueError(
                    f"{arm} case {keys[index]}: non-finite forecast draws")
            fpts_list[index] = fpts
            minutes_list[index] = minutes
            result_mask[index] = True
            release_mask[index] = (
                not norm["diagnostic"]
                and norm["provenanceKind"] in (None, "serving"))
        fpts_arrays[arm] = fpts_list
        minute_arrays[arm] = minutes_list
        result_masks[arm] = result_mask
        release_masks[arm] = release_mask
    draw_counts = {int(len(fpts_arrays[arm][i]))
                   for arm in all_arms for i in range(n)
                   if result_masks[arm][i]}
    if len(draw_counts) > 1:
        raise ValueError(f"inconsistent draw counts across forecasts: {draw_counts}")
    draw_count = next(iter(draw_counts)) if draw_counts else None

    base_masks = {
        "outcomeStates": outcome_states,
        "authoritative": authoritative,
        "actualFpts": actual_fpts,
        "actualMinutes": actual_minutes,
        "weights": weights,
        "resultMaskByArm": result_masks,
        "releaseMaskByArm": release_masks,
        "fpts": fpts_arrays,
        "minutes": minute_arrays,
        "weeks": weeks,
        "playerKeys": player_keys,
    }

    common_arms_mask = np.ones(n, dtype=bool)
    for arm in all_arms:
        common_arms_mask &= result_masks[arm]
    common_all = authoritative & common_arms_mask

    coverage = {arm: _coverage_summary(
        cases, norms[arm], arm,
        {"outcomeStates": outcome_states, "authoritative": authoritative,
         "resultMask": result_masks[arm],
         "releaseEligible": release_masks[arm]})
        for arm in all_arms}

    arm_payloads = {}
    for arm in all_arms:
        standalone_mask = authoritative & result_masks[arm]
        arm_payloads[arm] = {
            "coverage": coverage[arm],
            "standalone": _arm_metrics_on_mask(cases, base_masks, arm,
                                               standalone_mask),
            "common": _arm_metrics_on_mask(cases, base_masks, arm, common_all),
        }

    contrasts = {}
    for candidate in candidate_arms:
        if candidate == control_arm:
            continue
        if control_arm is None:
            continue
        pair_mask = authoritative & result_masks[candidate] & \
            result_masks[control_arm]
        contrasts[f"{candidate} - {control_arm}"] = _contrast(
            cases, base_masks, candidate, control_arm, pair_mask,
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed)

    blocks_present = sorted({_case_block(case, block_field) for case in cases})
    by_block = {}
    for block in (blocks_present if include_blocks else []):
        block_mask = np.asarray(
            [_case_block(case, block_field) == block for case in cases],
            dtype=bool)
        block_cases = [case for case, keep in zip(cases, block_mask) if keep]
        if not block_cases:
            continue
        sub = _evaluate_slice(
            block_cases,
            {arm: {key: (forecasts or {}).get(arm, {}).get(key)
                   for key in keys}
             for arm in all_arms},
            outcomes, all_arms=all_arms, control_arm=control_arm,
            candidate_arms=candidate_arms, block_field=block_field,
            thresholds=thresholds, bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed, include_blocks=False)
        by_block[block] = {
            "arms": sub["arms"],
            "contrasts": sub["contrasts"],
            "coverage": sub["coverage"],
        }

    evidence_roles = Counter(
        str(case.get("evidenceRole") or case.get("evidence_role") or "unspecified")
        for case in cases)
    result = {
        "schemaVersion": SCORECARD_VERSION,
        "evaluationVersion": EVAL_VERSION,
        "generatedAtUtc": pc.utc_now(),
        "labels": {
            "retrospective": True,
            "diagnosticOnly": True,
            "activationAllowed": False,
            "note": (
                "Retrospective/diagnostic evaluation only; inspected blocks "
                "are never confirmation evidence and diagnostic records never "
                "qualify an arm for release."),
        },
        "metadata": {
            "arms": all_arms,
            "controlArm": control_arm,
            "candidateArms": candidate_arms,
            "caseCount": n,
            "distinctOutcomes": len({player_game_key(case) for case in cases}),
            "authoritativeCases": int(authoritative.sum()),
            "authoritativeOutcomes": len({
                player_game_key(case) for index, case in enumerate(cases)
                if authoritative[index]}),
            "isoWeeks": len(set(weeks)),
            "weekKeys": sorted(set(weeks)),
            "drawCount": draw_count,
            "thresholds": list(thresholds),
            "bootstrapSeed": int(bootstrap_seed),
            "bootstrapReplicates": int(bootstrap_replicates),
            "weights": "caseWeight (retrospective: 1/3 per lead origin)",
            "blocks": blocks_present,
            "evidenceRoles": dict(sorted(evidence_roles.items())),
            "metricFormulas": {
                "fptsCrps": "E|X-y| - 0.5*E|X-X'| (sorted-draw identity)",
                "fptsMedianMae": "|median(fpts draws) - actual FPTS|",
                "coverage": "central 50/80% interval contains actual",
                "meanBrier": "mean over frozen thresholds of "
                             "(P(FPTS>t) - 1[actual>t])^2",
                "minutesMedianMae": "|median(minutes draws) - actual minutes|",
            },
        },
        "coverage": coverage,
        "arms": arm_payloads,
        "contrasts": contrasts,
        "byBlock": by_block,
        "caseIndex": {
            "caseKeys": keys,
            "targetDates": target_dates,
            "isoWeeks": weeks,
            "playerGameKeys": player_keys,
            "caseWeights": [float(value) for value in weights],
            "outcomeStates": [str(value) for value in outcome_states],
        },
    }
    return result


def _evaluate_slice(cases, forecasts, outcomes, *, all_arms, control_arm,
                    candidate_arms, block_field, thresholds,
                    bootstrap_replicates, bootstrap_seed,
                    include_blocks=False):
    """Evaluate one block slice using the same forecast mapping."""
    case_keys = [eval_key(case) for case in cases]
    key_set = set(case_keys)
    sub_forecasts = {
        arm: {key: value for key, value in arm_map.items() if key in key_set}
        for arm, arm_map in forecasts.items()
    }
    return evaluate_forecasts(
        cases, sub_forecasts, outcomes, control_arm=control_arm,
        candidate_arms=candidate_arms, arms=all_arms, block_field=block_field,
        thresholds=thresholds, bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed, include_blocks=include_blocks)


def evaluate_store(store_dir, cases, outcomes, *, control_arm=None,
                   candidate_arms=None, arms=None, block_field="block",
                   thresholds=pc.THRESHOLDS) -> dict:
    """Evaluate a contract-shaped forecast store against envelope labels."""
    package = pc.load_forecast_package(store_dir)
    manifest = package["manifest"]
    records = package["records"]
    forecast_arms = list(arms) if arms is not None else list(
        manifest["candidateArtifacts"].keys())
    for record in records:
        if record["arm"] not in forecast_arms:
            forecast_arms.append(record["arm"])
    forecasts: dict[str, dict] = {arm: {} for arm in forecast_arms}
    for record in records:
        key = record["case"]["caseKey"]
        entry = forecasts.setdefault(record["arm"], {})
        existing = entry.get(key)
        # Highest forecast revision wins for evaluation; conflicting content in
        # the same revision cannot exist in a validated store.  Late/corrected
        # label revisions never modify the store.
        if existing is None or record["forecastRevision"] > \
                existing["forecastRevision"]:
            entry[key] = record
    return evaluate_forecasts(
        cases, forecasts, outcomes, control_arm=control_arm,
        candidate_arms=candidate_arms, arms=forecast_arms,
        block_field=block_field, thresholds=thresholds)


# ---------------------------------------------------------------------------
# Scorecard serialization
# ---------------------------------------------------------------------------


def _fmt(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_pct(value, digits=2):
    if value is None:
        return "—"
    return f"{100.0 * value:.{digits}f}%"


def render_scorecard_tables(scorecard: dict) -> str:
    """Render compact markdown tables for a scorecard dict."""
    meta = scorecard["metadata"]
    lines: list[str] = []
    lines.append("# Prospective-2027 retrospective/diagnostic scorecard")
    lines.append("")
    lines.append(
        "**Retrospective/diagnostic only; `activationAllowed=false`.** "
        "Inspected Task 2 blocks are labelled development/diagnostic.")
    lines.append("")
    lines.append(
        f"- Cases: {meta['caseCount']:,} "
        f"({meta['authoritativeCases']:,} authoritative played; "
        f"{meta['distinctOutcomes']:,} distinct outcomes; "
        f"{meta['isoWeeks']} ISO weeks)")
    lines.append(
        f"- Arms: {', '.join(meta['arms'])}; control: {meta['controlArm']}")
    lines.append(
        f"- Draw count: {meta['drawCount']}; bootstrap: "
        f"{meta['bootstrapReplicates']:,} week-block replicates, seed "
        f"{meta['bootstrapSeed']}")
    lines.append("")
    lines.append("## Coverage (full eligible cohort)")
    lines.append("")
    lines.append(
        "| Arm | Cases | Auth played | Forecast available | Release-eligible | "
        "Issued | Fallback | Official zero | Diagnostic | Abstained | Error | "
        "Missing | Verified DNP | Pending | Missing outcome | Unverified |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in meta["arms"]:
        cov = scorecard["coverage"][arm]
        cats = cov["forecastCategories"]
        states = cov["outcomeStates"]
        lines.append(
            f"| {arm} | {cov['cases']:,} | {cov['authoritativeCases']:,} | "
            f"{_fmt_pct(cov['forecastAvailableRate'])} | "
            f"{_fmt_pct(cov['releaseEligibleRate'])} | "
            f"{cats['issued']:,} | {cats['fallback']:,} | "
            f"{cats['official_zero']:,} | {cats['diagnostic']:,} | "
            f"{cats['abstained']:,} | {cats['error']:,} | "
            f"{cats['missing']:,} | {states['verified_dnp']:,} | "
            f"{states['pending']:,} | {states['missing']:,} | "
            f"{states['unverified']:,} |")
    lines.append("")
    lines.append("## Matched performance on authoritative played outcomes")
    lines.append("")
    lines.append(
        "| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | "
        "FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | "
        "Min cov50 | Min cov80 | Min w80 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in meta["arms"]:
        payload = scorecard["arms"][arm]
        for label, key in (("common", "common"), ("standalone", "standalone")):
            bundle = payload[key]
            m = bundle["metrics"]
            c = bundle["counts"]
            if not m:
                continue
            lines.append(
                f"| {arm} | {label} | {c['cases']:,} | "
                f"{c['distinctOutcomes']:,} | {c['isoWeeks']} | "
                f"{_fmt(m['fptsCrps'])} | {_fmt(m['fptsMedianMae'])} | "
                f"{_fmt(m['fptsCoverage50'])} | {_fmt(m['fptsCoverage80'])} | "
                f"{_fmt(m['fptsWidth80'])} | {_fmt(m['meanBrier'], 5)} | "
                f"{_fmt(m['minutesMedianMae'])} | "
                f"{_fmt(m['minutesCoverage50'])} | "
                f"{_fmt(m['minutesCoverage80'])} | "
                f"{_fmt(m['minutesWidth80'])} |")
    lines.append("")
    contrasts = scorecard.get("contrasts") or {}
    if contrasts:
        lines.append("## Paired contrasts (left minus right; negative is better)")
        lines.append("")
        lines.append(
            "| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | "
            "Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |")
        lines.append("|---|---:|---:|---:|---|---:|---:|---:|")
        for name, data in contrasts.items():
            c = data["counts"]
            boot = data["bootstrap"]["weekBlock"]["metrics"]
            def _ci(metric):
                if metric not in boot:
                    return "—"
                item = boot[metric]
                return (f"{item['point']:+.5f} "
                        f"[{item['lower95']:+.5f}, {item['upper95']:+.5f}]")
            lines.append(
                f"| {name} | {c['cases']:,} | {c['distinctOutcomes']:,} | "
                f"{c['isoWeeks']} | {_ci('fptsCrps')} | "
                f"{_fmt(data['relativeFptsCrpsPct'], 2)} | "
                f"{_ci('meanBrier')} | {_ci('minutesMedianMae')} |")
        lines.append("")
    if scorecard.get("byBlock"):
        lines.append("## By block")
        lines.append("")
        for block, data in scorecard["byBlock"].items():
            lines.append(f"### {block}")
            lines.append("")
            lines.append(
                "| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | "
                "FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for arm, payload in data["arms"].items():
                bundle = payload["common"]
                m = bundle["metrics"]
                c = bundle["counts"]
                if not m:
                    lines.append(f"| {arm} | 0 | 0 | 0 | — | — | — | — | — | — | — |")
                    continue
                lines.append(
                    f"| {arm} | {c['cases']:,} | {c['distinctOutcomes']:,} | "
                    f"{c['isoWeeks']} | {_fmt(m['fptsCrps'])} | "
                    f"{_fmt(m['meanBrier'], 5)} | "
                    f"{_fmt(m['fptsCoverage50'])} | {_fmt(m['fptsCoverage80'])} | "
                    f"{_fmt(m['minutesMedianMae'])} | "
                    f"{_fmt(m['minutesCoverage50'])} | "
                    f"{_fmt(m['minutesCoverage80'])} |")
            lines.append("")
            for name, data in (data.get("contrasts") or {}).items():
                c = data["counts"]
                boot = data["bootstrap"]["weekBlock"]["metrics"]
                if "fptsCrps" in boot:
                    item = boot["fptsCrps"]
                    lines.append(
                        f"- {name}: n={c['cases']:,}, outcomes="
                        f"{c['distinctOutcomes']:,}; FPTS CRPS Δ "
                        f"{item['point']:+.5f} [{item['lower95']:+.5f}, "
                        f"{item['upper95']:+.5f}]; relative "
                        f"{_fmt(data['relativeFptsCrpsPct'], 2)}%")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_scorecard(scorecard: dict, *, directory) -> dict:
    """Write ``scorecard.json`` and ``scorecard-tables.md`` to a directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "scorecard.json"
    table_path = directory / "scorecard-tables.md"
    json_path.write_text(
        json.dumps(scorecard, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    table_path.write_text(render_scorecard_tables(scorecard), encoding="utf-8")
    return {
        "scorecardJson": str(json_path),
        "scorecardJsonSha256": pc.sha256_file(json_path),
        "scorecardTables": str(table_path),
        "scorecardTablesSha256": pc.sha256_file(table_path),
    }


# ---------------------------------------------------------------------------
# Envelope: shared input data
# ---------------------------------------------------------------------------


class Envelope:
    """Origin-known cases, labels, features and retained paired predictions."""

    def __init__(self, *, name, cases, outcomes, manifest, features=None,
                 feature_columns=(), feature_rows=None,
                 features_by_case=None, retained=None):
        self.name = name
        self.cases = list(cases)
        self.outcomes = dict(outcomes)
        self.manifest = dict(manifest)
        self.features = features
        self.feature_columns = list(feature_columns)
        self.feature_rows = feature_rows or {}
        self.features_by_case = features_by_case or {}
        self._retained = retained
        self.predictions_path = None
        self.cases_by_key = {eval_key(case): case for case in self.cases}
        self.outcomes_by_player_game = {
            player_game_key(case): self.outcomes.get(
                case.get("outcomeId") or player_game_key(case))
            for case in self.cases
        }
        # Prefer explicit playerGameKey-keyed outcomes.
        for key, value in self.outcomes.items():
            if key:
                self.outcomes_by_player_game.setdefault(str(key), value)
        self._by_outcome_id = {
            str(outcome.get("outcomeId")): outcome
            for outcome in self.outcomes.values()
            if isinstance(outcome, dict) and outcome.get("outcomeId")
        }

    # -- selection ---------------------------------------------------------
    def select(self, *, blocks=None, evidence_role=None, lead_offsets=None,
               target_start=None, target_end=None, cohorts=None,
               exclude_cohorts=None, limit=0, sample_seed=None,
               where=None) -> list[dict]:
        """Select a bounded, deterministically ordered slice of cases.

        ``cohorts``: mapping ``field -> expected value`` or list of fields that
        must be truthy.  ``exclude_cohorts``: same with falsy/not-equal
        requirement.  When ``limit`` is set and ``sample_seed`` is given, cases
        are ordered by a stable seed hash instead of date so a bounded slice
        is reproducible without depending on file order.
        """
        selected: list[dict] = []
        block_set = None if blocks is None else set(
            blocks if not isinstance(blocks, str) else [blocks])
        role_set = None if evidence_role is None else set(
            evidence_role if not isinstance(evidence_role, str)
            else [evidence_role])
        leads = None if lead_offsets is None else {
            int(value) for value in lead_offsets}
        for case in self.cases:
            if block_set is not None and str(case.get("block")) not in block_set:
                continue
            if role_set is not None and \
                    str(case.get("evidenceRole")) not in role_set:
                continue
            if leads is not None:
                lead = case.get("leadOffsetDays")
                if lead is None or int(round(float(lead))) not in leads:
                    continue
            day = _case_target_date(case)
            if target_start is not None and day < str(target_start):
                continue
            if target_end is not None and day > str(target_end):
                continue
            if cohorts:
                ok = True
                if isinstance(cohorts, dict):
                    for field, expected in cohorts.items():
                        value = case.get(field)
                        if expected is True and bool(value):
                            continue
                        if expected is False and not value:
                            continue
                        if value != expected:
                            ok = False
                            break
                else:
                    ok = all(bool(case.get(field)) for field in cohorts)
                if not ok:
                    continue
            if exclude_cohorts:
                if isinstance(exclude_cohorts, dict):
                    if any(case.get(field) == expected
                           for field, expected in exclude_cohorts.items()):
                        continue
                elif any(bool(case.get(field)) for field in exclude_cohorts):
                    continue
            if where is not None and not where(case):
                continue
            selected.append(case)
        if sample_seed is not None:
            selected.sort(key=lambda case: (
                hashlib.sha256(
                    f"{sample_seed}|{eval_key(case)}".encode()).hexdigest(),
                eval_key(case)))
        else:
            selected.sort(key=lambda case: (
                _case_target_date(case), eval_key(case)))
        if limit:
            selected = selected[:int(limit)]
        return selected

    # -- lookups -----------------------------------------------------------
    def outcome_for(self, case) -> dict | None:
        key = player_game_key(case)
        if key in self.outcomes_by_player_game and \
                self.outcomes_by_player_game[key] is not None:
            return self.outcomes_by_player_game[key]
        outcome_id = case.get("outcomeId")
        if outcome_id is not None:
            return self._by_outcome_id.get(str(outcome_id))
        return self.outcomes.get(key)

    def actual_for(self, case) -> tuple[float | None, float | None]:
        outcome = self.outcome_for(case)
        if not outcome or outcome.get("outcomeState") != pc.OUTCOME_VERIFIED_PLAYED:
            return None, None
        return outcome.get("actualFpts"), outcome.get("actualMinutes")

    def features_for(self, case) -> dict:
        key = eval_key(case)
        if key in self.features_by_case:
            return dict(self.features_by_case[key])
        row = case.get("featureRow", self.feature_rows.get(key))
        if row is None or self.features is None:
            return {}
        values = self.features[int(row)]
        missing = None
        if getattr(self, "missingness", None) is not None:
            missing = self.missingness[int(row)]
        result = {}
        for column_index, column in enumerate(self.feature_columns):
            value = float(values[column_index])
            if missing is not None and missing[column_index]:
                result[column] = None
            elif math.isfinite(value):
                result[column] = value
            else:
                result[column] = None
        return result

    def feature_vector(self, case, *, fill: float = float("nan")) -> np.ndarray:
        key = eval_key(case)
        if key in self.features_by_case:
            vector = np.full(len(self.feature_columns), fill, dtype=np.float64)
            mapping = self.features_by_case[key]
            for index, column in enumerate(self.feature_columns):
                value = mapping.get(column)
                if value is not None:
                    try:
                        vector[index] = float(value)
                    except (TypeError, ValueError):
                        pass
            return vector
        row = case.get("featureRow", self.feature_rows.get(key))
        if row is None or self.features is None:
            return np.full(len(self.feature_columns), fill, dtype=np.float64)
        vector = np.asarray(self.features[int(row)], dtype=np.float64).copy()
        if getattr(self, "missingness", None) is not None:
            missing = np.asarray(self.missingness[int(row)], dtype=bool)
            vector[missing] = fill
        vector[~np.isfinite(vector)] = fill
        return vector

    def retained_predictions(self, arms, *, predictions_path=None,
                             verify=True) -> "RetainedPredictions":
        path = Path(predictions_path or self.predictions_path
                    or DEFAULT_TASK2_PREDICTIONS)
        if verify:
            expected = _recorded_hashes().get("predictions_npz")
            if expected and pc.sha256_file(path) != expected:
                raise pc.ContractError(
                    [f"retained predictions hash mismatch: {path}"],
                    kind="envelope")
        legacy = {eval_key(case): case.get("legacyCaseId")
                  for case in self.cases if case.get("legacyCaseId")}
        return RetainedPredictions(path, list(arms), legacy)

    def manifest_summary(self) -> dict:
        return {
            "envelopeVersion": ENVELOPE_VERSION,
            "name": self.name,
            "caseCount": len(self.cases),
            "distinctOutcomes": len({
                player_game_key(case) for case in self.cases}),
            "blocks": sorted({str(case.get("block")) for case in self.cases}),
            "evidenceRoles": sorted({
                str(case.get("evidenceRole")) for case in self.cases}),
            "featureColumns": len(self.feature_columns),
            "manifest": self.manifest,
        }


class RetainedPredictions:
    """Lazy access to the retained paired Task 2 arm predictions."""

    def __init__(self, path, arms, legacy_case_ids):
        self.path = Path(path)
        self.arms = list(arms)
        self.legacy_case_ids = dict(legacy_case_ids)
        self._npz = None
        self._index = None
        self._arm_cache: dict[str, dict] = {}

    def _load(self):
        if self._npz is None:
            self._npz = np.load(self.path, allow_pickle=False)
            ids = [str(value) for value in self._npz["caseIds"]]
            self._index = {case_id: index for index, case_id in enumerate(ids)}
        return self._npz

    def _load_arm(self, arm):
        if arm in self._arm_cache:
            return self._arm_cache[arm]
        npz = self._load()
        required = (f"{arm}_scoreDraws", f"{arm}_minutesDraws",
                    f"{arm}_present", f"{arm}_status",
                    f"{arm}_forecastBasis")
        missing = [key for key in required if key not in npz.files]
        if missing:
            raise KeyError(f"retained predictions missing keys for {arm}: {missing}")
        payload = {
            "fpts": np.asarray(npz[f"{arm}_scoreDraws"], dtype=np.float32),
            "minutes": np.asarray(npz[f"{arm}_minutesDraws"], dtype=np.float32),
            "present": np.asarray(npz[f"{arm}_present"], dtype=bool),
            "status": np.asarray(npz[f"{arm}_status"]),
            "forecastBasis": np.asarray(npz[f"{arm}_forecastBasis"]),
        }
        self._arm_cache[arm] = payload
        return payload

    def status(self, arm, case_key) -> dict:
        payload = self._load_arm(arm)
        legacy = self.legacy_case_ids.get(case_key)
        if legacy is None or legacy not in self._index:
            return {"status": "no_prediction_row", "present": False,
                    "forecastBasis": None, "drawIds": None,
                    "fpts": None, "minutes": None}
        index = self._index[legacy]
        present = bool(payload["present"][index])
        status = str(payload["status"][index])
        return {
            "status": status if status else ("usable" if present else "unavailable"),
            "present": present,
            "forecastBasis": str(payload["forecastBasis"][index]),
            "drawIds": list(range(payload["fpts"].shape[1])) if present else None,
            "fpts": np.asarray(payload["fpts"][index], dtype=np.float64)
            if present else None,
            "minutes": np.asarray(payload["minutes"][index], dtype=np.float64)
            if present else None,
        }

    def as_forecast_results(self, arm, case_keys) -> dict:
        """Return normalized forecast results for one arm and case keys."""
        out = {}
        for case_key in case_keys:
            item = self.status(arm, case_key)
            if not item["present"]:
                out[case_key] = {
                    "status": "abstained" if item["status"] == "unavailable"
                    else "missing",
                    "reason": f"retained_{item['status']}",
                    "diagnostic": True,
                    "provenanceKind": "retrospective_diagnostic",
                    "fpts": None, "minutes": None,
                }
                continue
            out[case_key] = {
                "status": "issued",
                "reason": None,
                "diagnostic": True,
                "provenanceKind": "retrospective_diagnostic",
                "fpts": item["fpts"],
                "minutes": item["minutes"],
            }
        return out


def _recorded_hashes() -> dict:
    if not DEFAULT_TASK2_SOURCE_HASHES.exists():
        return {}
    try:
        payload = json.loads(DEFAULT_TASK2_SOURCE_HASHES.read_text(
            encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    files = payload.get("files") or {}
    return {key: value.get("sha256") for key, value in files.items()
            if isinstance(value, dict)}


def _retro_evidence_role(block: str) -> str:
    return "development" if block == "development" else "diagnostic"


def _load_tipoffs(db_path) -> dict[str, str]:
    """Read game tipoffs from a replay DB when available (read-only)."""
    path = Path(db_path) if db_path else None
    if path is None or not path.exists():
        return {}
    import sqlite3

    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error:
        return {}
    try:
        rows = con.execute(
            "select game, tipoff from final_game_coverage "
            "where tipoff is not null").fetchall()
    except sqlite3.Error:
        return {}
    finally:
        con.close()
    return {str(game): str(tipoff) for game, tipoff in rows}


def _build_retro_canonical(case: dict, tipoff: str | None,
                           origin: str) -> dict:
    lead = int(case.get("originLeadOffsetDays",
                        case.get("leadOffsetDays", 1)))
    origin_text = pc.iso_utc(origin)
    tipoff_text = pc.iso_utc(tipoff) if tipoff else None
    if tipoff_text is not None and \
            pc.parse_utc(tipoff_text) <= pc.parse_utc(origin_text):
        tipoff_text = None
    slot_name = f"R{lead}"
    payload = {
        "season": str(case.get("season")),
        "gameId": str(case.get("gameId")),
        "playerId": str(case.get("playerId")),
        "league": str(case.get("league") or pc.PRIMARY_LEAGUE),
        "scoringRevision": str(case.get("scoringVersion") or pc.SCORING_REVISION),
        "originSlot": f"{slot_name}@{origin_text}",
        "slotName": slot_name,
        "scheduledOriginUtc": origin_text,
        "targetDate": str(case.get("targetDate")),
    }
    if tipoff_text is not None:
        payload["scheduledTipoffUtc"] = tipoff_text
    payload["caseKey"] = pc.case_key(payload)
    return payload


def _envelope_cache_path(key: str) -> Path:
    return (ROOT / "data/eval/prospective-2027/envelope-cache"
            / f"task2-envelope-{key[:16]}.pkl")


_COMPACT_DATASET_FIELDS = (
    "caseId", "origin", "targetDate", "gameId", "playerId", "season",
    "league", "scoringVersion", "caseWeight", "outcomeWeight", "seed",
    "split", "originLeadOffsetDays", "team", "teamAbbr", "opponent",
    "homeAway", "strata", "targetScheduledTipoff", "forecastLeadHours",
    "leadBucket",
)


def _compact_dataset_row(row: dict, feature_row: int) -> dict:
    coverage = row.get("coverage") or {}
    known = row.get("knownStatus") or {}
    compact = {key: row.get(key) for key in _COMPACT_DATASET_FIELDS}
    compact["featureRow"] = feature_row
    compact["coverageSummary"] = {
        "status": coverage.get("status"),
        "reasons": list(coverage.get("reasons") or []),
        "usableForPlayedModeling": coverage.get("usableForPlayedModeling"),
        "forecastDisposition": coverage.get("forecastDisposition"),
        "missingFeatureCount": coverage.get("missingFeatureCount"),
        "historyGames": coverage.get("historyGames"),
        "originMatchupCertified": coverage.get("originMatchupCertified"),
        "originScheduleAuthoritative": coverage.get(
            "originScheduleAuthoritative"),
    }
    compact["knownStatusSummary"] = {
        "reported": known.get("reported"),
        "category": known.get("category"),
        "publishedAt": known.get("publishedAt"),
        "observedAt": known.get("observedAt"),
        "authoritative": known.get("authoritative"),
        "diagnosticOnly": known.get("diagnosticOnly"),
    }
    return compact


def _compact_dataset_path(cache_dir: Path, source_key: str) -> Path:
    return cache_dir / f"dataset-compact-{source_key[:16]}.jsonl.gz"


def _ensure_compact_dataset(cases_file: Path, cache_dir: Path,
                            source_key: str) -> Path:
    """Build (once) a slim dataset-case cache with positional feature rows."""
    path = _compact_dataset_path(cache_dir, source_key)
    if path.exists():
        return path
    cache_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".dataset-compact.", suffix=".gz.tmp", dir=str(cache_dir))
    os.close(fd)
    try:
        with gzip.open(cases_file, "rt", encoding="utf-8") as source, \
                gzip.open(tmp_name, "wt", encoding="utf-8") as target:
            for row_index, line in enumerate(source):
                if not line.strip():
                    continue
                row = json.loads(line)
                compact = _compact_dataset_row(row, row_index)
                target.write(pc.canonical_json(compact) + "\n")
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def _label_row_selected(row, *, block_set, role_set, leads,
                        target_start, target_end):
    block = str(row.get("block"))
    if block_set is not None and block not in block_set:
        return False
    role = _retro_evidence_role(block)
    if role_set is not None and role not in role_set:
        return False
    if leads is not None:
        lead = row.get("leadOffsetDays")
        if lead is None or int(round(float(lead))) not in leads:
            return False
    target = str(row.get("targetDate") or "")[:10]
    if target_start is not None and target < str(target_start):
        return False
    if target_end is not None and target > str(target_end):
        return False
    return True


def _select_label_rows(label_rows, *, blocks=None, evidence_role=None,
                       lead_offsets=None, target_start=None, target_end=None,
                       limit=0, sample_seed=None):
    block_set = None if blocks is None else (
        {blocks} if isinstance(blocks, str) else set(blocks))
    role_set = None if evidence_role is None else (
        {evidence_role} if isinstance(evidence_role, str)
        else set(evidence_role))
    leads = None if lead_offsets is None else {
        int(value) for value in lead_offsets}
    selected = [
        row for row in label_rows
        if _label_row_selected(
            row, block_set=block_set, role_set=role_set, leads=leads,
            target_start=target_start, target_end=target_end)]
    return _finalize_selected_labels(
        selected, limit=limit, sample_seed=sample_seed)


def _finalize_selected_labels(selected, *, limit=0, sample_seed=None):
    if limit:
        if sample_seed is not None:
            selected.sort(key=lambda row: (
                hashlib.sha256(
                    f"{sample_seed}|{row['caseId']}".encode()).hexdigest(),
                row["caseId"]))
        else:
            selected.sort(key=lambda row: (
                str(row.get("targetDate")), row["caseId"]))
        selected = selected[:int(limit)]
    return selected


def _stream_selected_labels(labels_path, *, blocks=None, evidence_role=None,
                            lead_offsets=None, target_start=None,
                            target_end=None, limit=0, sample_seed=None):
    """Stream label rows, retaining only the selected bounded slice."""
    block_set = None if blocks is None else (
        {blocks} if isinstance(blocks, str) else set(blocks))
    role_set = None if evidence_role is None else (
        {evidence_role} if isinstance(evidence_role, str)
        else set(evidence_role))
    leads = None if lead_offsets is None else {
        int(value) for value in lead_offsets}
    path = Path(labels_path)
    opener = gzip.open if path.suffix == ".gz" else open
    selected = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if _label_row_selected(
                    row, block_set=block_set, role_set=role_set, leads=leads,
                    target_start=target_start, target_end=target_end):
                selected.append(row)
    return _finalize_selected_labels(
        selected, limit=limit, sample_seed=sample_seed)


def load_retrospective_envelope(*, retro_root=None, labels_path=None,
                                predictions_path=None,
                                include_features=True,
                                verify_sources=True,
                                cache=True,
                                blocks=None, evidence_role=None,
                                lead_offsets=None, target_start=None,
                                target_end=None, limit=0,
                                sample_seed=None) -> Envelope:
    """Load the shared retrospective input envelope from Task 2 artifacts.

    All Task 2 blocks are already inspected: ``evidenceRole`` is
    ``development`` for the development block and ``diagnostic`` for
    confirmation, final validation and diagnostic repeat.  Retained arm
    predictions are loaded lazily via :meth:`Envelope.retained_predictions`.

    ``blocks``, ``evidence_role``, ``lead_offsets``, ``target_start``,
    ``target_end``, ``limit`` and ``sample_seed`` select a bounded slice
    before feature rows are materialized, so challenger diagnostics can run
    in a small memory footprint.  The full default load is cached as a pickle
    under ``data/eval/prospective-2027/envelope-cache/`` keyed by the
    recorded source hashes; pass ``cache=False`` to bypass it.
    """
    retro_root = Path(retro_root or DEFAULT_RETRO_ROOT)
    labels_path = Path(labels_path or DEFAULT_TASK2_LABELS)
    predictions_path = Path(predictions_path or DEFAULT_TASK2_PREDICTIONS)
    dataset_dir = retro_root / "dataset"
    cases_file = dataset_dir / "cases.jsonl.gz"
    outcomes_file = dataset_dir / "outcomes.jsonl.gz"
    features_file = dataset_dir / "features.npz"
    manifest_file = dataset_dir / "manifest.json"
    for path in (cases_file, outcomes_file, features_file, manifest_file,
                 labels_path):
        if not path.exists():
            raise FileNotFoundError(
                f"retrospective envelope input missing: {path}")
    recorded = _recorded_hashes() if verify_sources else {}
    expected_map = {
        "dataset_cases": cases_file,
        "dataset_outcomes": outcomes_file,
        "dataset_features": features_file,
        "dataset_manifest": manifest_file,
        "scorecard_case_labels": labels_path,
    }
    verified = {}
    for key, path in expected_map.items():
        expected = recorded.get(key)
        if expected is None:
            continue
        actual = pc.sha256_file(path)
        if actual != expected:
            raise pc.ContractError(
                [f"source hash mismatch for {key}: {path} expected {expected} "
                 f"got {actual}"], kind="envelope")
        verified[key] = actual

    default_roots = (retro_root == DEFAULT_RETRO_ROOT
                     and labels_path == Path(DEFAULT_TASK2_LABELS))
    filtered = any((blocks is not None, evidence_role is not None,
                    lead_offsets is not None, target_start is not None,
                    target_end is not None, limit, sample_seed is not None))
    use_cache = bool(cache and default_roots and include_features
                     and not filtered)
    cache_key = None
    cache_file = None
    if use_cache:
        cache_key = pc.sha256_canonical({
            "build": ENVELOPE_BUILD,
            **{key: recorded.get(key) for key in (
                "dataset_cases", "dataset_outcomes", "dataset_features",
                "scorecard_case_labels")},
        })
        cache_file = _envelope_cache_path(cache_key)
        if cache_file.exists():
            try:
                with open(cache_file, "rb") as handle:
                    cached = pickle.load(handle)
                if isinstance(cached, Envelope) and \
                        cached.manifest.get("cacheKey") == cache_key:
                    cached.predictions_path = predictions_path
                    return cached
            except Exception:  # noqa: BLE001 - rebuild on stale/corrupt cache
                pass

    dataset_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    source_key = recorded.get("dataset_cases") or pc.sha256_file(cases_file)
    cache_dir = ROOT / "data/eval/prospective-2027/envelope-cache"
    compact_path = _ensure_compact_dataset(cases_file, cache_dir, source_key)

    selected_labels = _stream_selected_labels(
        labels_path, blocks=blocks, evidence_role=evidence_role,
        lead_offsets=lead_offsets, target_start=target_start,
        target_end=target_end, limit=limit, sample_seed=sample_seed)
    selected_ids = {str(row["caseId"]) for row in selected_labels}

    dataset_cases: dict[str, dict] = {}
    with gzip.open(compact_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row["caseId"]) in selected_ids:
                dataset_cases[str(row["caseId"])] = row

    if include_features:
        npz = np.load(features_file, allow_pickle=False)
        full_features = np.asarray(npz["features"], dtype=np.float32)
        full_missingness = np.asarray(npz["missingness"], dtype=np.uint8)
        feature_columns = [str(value) for value in npz["featureColumns"]]
    else:
        full_features = None
        full_missingness = None
        feature_columns = []

    tipoffs = _load_tipoffs(DEFAULT_RETRO_DB)
    cases: list[dict] = []
    outcomes: dict[str, dict] = {}
    selected_feature_rows: list[int] = []
    for label in selected_labels:
        case_id = str(label["caseId"])
        dataset_row = dataset_cases.get(case_id, {})
        block = str(label.get("block"))
        origin = str(dataset_row.get("origin") or label.get("origin"))
        target_date = str(label.get("targetDate") or dataset_row.get("targetDate"))
        game_id = str(label.get("gameId") or dataset_row.get("gameId"))
        player_id = str(label.get("playerId") or dataset_row.get("playerId"))
        season = str(label.get("season") or dataset_row.get("season"))
        scoring_revision = str(
            dataset_row.get("scoringVersion") or pc.SCORING_REVISION)
        lead = int(label.get("leadOffsetDays",
                             dataset_row.get("originLeadOffsetDays", 1)))
        origin_text = pc.iso_utc(origin)
        tipoff = tipoffs.get(game_id)
        if tipoff is None:
            tipoff = f"{target_date}T23:00:00Z"
        canonical = _build_retro_canonical(
            {"season": season, "gameId": game_id, "playerId": player_id,
             "league": label.get("league") or dataset_row.get("league"),
             "scoringVersion": scoring_revision, "originLeadOffsetDays": lead,
             "targetDate": target_date},
            tipoff, origin)
        key = canonical["caseKey"]
        if canonical.get("scheduledTipoffUtc"):
            lead_hours = (pc.parse_utc(canonical["scheduledTipoffUtc"])
                          - pc.parse_utc(origin_text)).total_seconds() / 3600.0
        else:
            lead_hours = float(lead) * 24.0
        pg_key = pc.player_game_key(season, game_id, player_id)
        original_state = str(label.get("outcomeState"))
        if original_state == "authoritative_played":
            outcome_state = pc.OUTCOME_VERIFIED_PLAYED
            reason = pc.REASON_VERIFIED_PLAYED
        elif original_state == "provisional_played":
            outcome_state = pc.OUTCOME_UNVERIFIED
            reason = "provisional_played"
        elif original_state == "verified_dnp":
            outcome_state = pc.OUTCOME_VERIFIED_DNP
            reason = pc.REASON_VERIFIED_DNP
        else:
            outcome_state = pc.OUTCOME_UNVERIFIED
            reason = f"unmapped_{original_state}"
        actual_fpts = label.get("actualFpts")
        actual_minutes = label.get("actualMinutes")
        outcome = {
            "playerGameKey": pg_key,
            "outcomeId": str(label.get("outcomeId")),
            "season": season,
            "gameId": game_id,
            "playerId": player_id,
            "targetDate": target_date,
            "outcomeState": outcome_state,
            "originalOutcomeState": original_state,
            "reason": reason,
            "authoritative": outcome_state == pc.OUTCOME_VERIFIED_PLAYED,
            "eligible": bool(label.get("eligible")),
            "actualFpts": float(actual_fpts)
            if outcome_state == pc.OUTCOME_VERIFIED_PLAYED and actual_fpts is not None
            else None,
            "actualMinutes": float(actual_minutes)
            if outcome_state == pc.OUTCOME_VERIFIED_PLAYED
            and actual_minutes is not None else None,
            "revisionId": "task2-case-labels-1",
            "verified": outcome_state in pc.VERIFIED_OUTCOME_STATES,
            "verifiedTipoffUtc": canonical.get("scheduledTipoffUtc"),
            "scheduleRevision": None,
            "source": "task2-case-labels",
        }
        outcomes[pg_key] = outcome
        merged = dict(dataset_row)
        merged.pop("coverageSummary", None)
        merged.pop("knownStatusSummary", None)
        # Merge the Task 2 case-label fields (cohorts, actuals, outcome state,
        # per-arm statuses, strata labels) so `env.select(cohorts=...)` works.
        merged.update(label)
        merged.update({
            "caseKey": key,
            "canonicalCase": canonical,
            "playerGameKey": pg_key,
            "outcomeId": outcome["outcomeId"],
            "season": season,
            "gameId": game_id,
            "playerId": player_id,
            "targetDate": target_date,
            "block": block,
            "evidenceRole": _retro_evidence_role(block),
            "leadOffsetDays": lead,
            "leadHours": round(float(lead_hours), 4),
            "scheduledOriginUtc": origin_text,
            "scheduledTipoffUtc": canonical.get("scheduledTipoffUtc"),
            "origin": origin,
            "caseWeight": float(label.get("caseWeight",
                                          dataset_row.get("caseWeight", 1.0))),
            "legacyCaseId": case_id,
            "legacyCaseKey": dataset_row.get("caseKey"),
            "featureRow": dataset_row.get("featureRow"),
            "outcome": outcome,
        })
        if not merged.get("seed"):
            merged["seed"] = dataset_row.get("seed")
        cases.append(merged)
        if include_features and dataset_row.get("featureRow") is not None:
            selected_feature_rows.append(int(dataset_row["featureRow"]))
        elif include_features:
            selected_feature_rows.append(-1)

    if include_features and full_features is not None:
        if filtered:
            valid_rows = [row for row in selected_feature_rows if row >= 0]
            if len(valid_rows) == len(cases):
                features = full_features[selected_feature_rows].copy()
                missingness = full_missingness[selected_feature_rows].copy()
            else:
                features = np.full((len(cases), len(feature_columns)),
                                   np.nan, dtype=np.float32)
                missingness = np.ones((len(cases), len(feature_columns)),
                                      dtype=np.uint8)
                for index, row in enumerate(selected_feature_rows):
                    if row >= 0:
                        features[index] = full_features[row]
                        missingness[index] = full_missingness[row]
            for index, case in enumerate(cases):
                case["featureRow"] = index
        else:
            features = full_features
            missingness = full_missingness
    else:
        features = None
        missingness = None

    manifest = {
        "envelopeVersion": ENVELOPE_VERSION,
        "name": ("task2-retrospective-inspected"
                 if not filtered else "task2-retrospective-slice"),
        "source": "data/eval/20261230/online-role-updates",
        "sourceHashes": verified,
        "datasetManifest": {
            "datasetVersion": dataset_manifest.get("datasetVersion"),
            "caseUniverseVersion": dataset_manifest.get("caseUniverseVersion"),
            "featureVersion": dataset_manifest.get("featureVersion"),
            "featureColumnsSha256": dataset_manifest.get("featureColumnsSha256"),
            "scoringVersion": dataset_manifest.get("scoringVersion"),
            "league": dataset_manifest.get("league"),
        },
        "scoring": pc.scoring_block(),
        "drawCount": pc.DRAW_COUNT,
        "seed": {
            "bootstrapSeed": pc.BOOTSTRAP_SEED,
            "bootstrapReplicates": pc.BOOTSTRAP_REPLICATES,
            "caseSeedPolicy": "prepared case seed (ml_features.case_seed) "
                              "shared by every retained arm",
        },
        "evidencePolicy": (
            "Development block is development; confirmation, final validation "
            "and diagnostic repeat were already inspected in Task 2 and are "
            "labelled diagnostic.  Retrospective diagnostics never qualify an "
            "arm for release."),
        "featureColumns": feature_columns,
        "selection": {
            "blocks": list(blocks) if blocks is not None else None,
            "evidenceRole": evidence_role,
            "leadOffsets": list(lead_offsets) if lead_offsets is not None else None,
            "targetStart": target_start,
            "targetEnd": target_end,
            "limit": int(limit),
            "sampleSeed": sample_seed,
            "caseCount": len(cases),
        },
        "cacheKey": cache_key,
    }
    env = Envelope(
        name=manifest["name"], cases=cases, outcomes=outcomes,
        manifest=manifest, features=features,
        feature_columns=feature_columns,
        feature_rows={eval_key(case): case.get("featureRow") for case in cases},
    )
    env.missingness = missingness
    env.predictions_path = predictions_path
    if cache_file is not None and cache_key is not None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            del dataset_cases, selected_labels, full_features, full_missingness
            import gc
            gc.collect()
            fd, tmp_name = tempfile.mkstemp(
                prefix=".envelope.", suffix=".tmp", dir=str(cache_file.parent))
            with os.fdopen(fd, "wb") as handle:
                pickle.dump(env, handle, protocol=pickle.HIGHEST_PROTOCOL)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, cache_file)
        except Exception:  # noqa: BLE001 - cache is an optimization only
            pass
    return env


def load_envelope(root=None, *, verify_sources=True) -> Envelope:
    """Load a synthetic/contract envelope directory or the retrospective one."""
    if root is None:
        return load_retrospective_envelope(verify_sources=verify_sources)
    root = Path(root)
    config_path = root / "envelope.json"
    if not config_path.exists():
        raise FileNotFoundError(f"envelope.json missing under {root}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("envelopeVersion") != ENVELOPE_VERSION:
        raise pc.ContractError(
            [f"unsupported envelopeVersion {config.get('envelopeVersion')!r}"],
            kind="envelope")
    cases = _read_jsonl(root / config.get("casesFile", "cases.jsonl"))
    outcomes_rows = _read_jsonl(
        root / config.get("outcomesFile", "outcomes.jsonl"))
    outcomes: dict[str, dict] = {}
    for row in outcomes_rows:
        pg_key = row.get("playerGameKey") or pc.player_game_key(
            row["season"], row["gameId"], row["playerId"])
        row.setdefault("playerGameKey", pg_key)
        outcomes[pg_key] = row
    features_by_case: dict[str, dict] = {}
    feature_columns: list[str] = []
    features_file = root / config.get("featuresFile", "features.json")
    if features_file.exists():
        payload = json.loads(features_file.read_text(encoding="utf-8"))
        features_by_case = {
            str(key): dict(value)
            for key, value in (payload.get("cases") or {}).items()}
        feature_columns = list(payload.get("featureColumns") or [])
        if not feature_columns:
            columns: list[str] = []
            for mapping in features_by_case.values():
                for column in mapping:
                    if column not in columns:
                        columns.append(column)
            feature_columns = columns
    for case in cases:
        key = eval_key(case)
        if "canonicalCase" not in case:
            canonical = pc.build_case(
                season=case["season"], gameId=case["gameId"],
                playerId=case["playerId"],
                league=case.get("league", pc.PRIMARY_LEAGUE),
                scoringRevision=case.get("scoringRevision", pc.SCORING_REVISION),
                slotName=case["slotName"],
                scheduledOriginUtc=case["scheduledOriginUtc"],
                scheduledTipoffUtc=case.get("scheduledTipoffUtc"),
                targetDate=case.get("targetDate"))
            case["canonicalCase"] = canonical
            case["caseKey"] = canonical["caseKey"]
        else:
            errors = pc.validate_case(case["canonicalCase"])
            if errors:
                raise pc.ContractError(
                    [f"case {key}: {item}" for item in errors], kind="envelope")
        case.setdefault("playerGameKey", player_game_key(case))
        case.setdefault("targetDate", _case_target_date(case))
        case.setdefault("caseWeight", 1.0)
        case.setdefault("evidenceRole", "diagnostic")
        if case.get("block") is None:
            case["block"] = case["evidenceRole"]
        key = eval_key(case)
        if key in features_by_case:
            case.setdefault("features", features_by_case[key])
    manifest = {
        "envelopeVersion": ENVELOPE_VERSION,
        "name": config.get("name", root.name),
        "scoring": config.get("scoring") or pc.scoring_block(),
        "drawCount": int(config.get("drawCount", pc.DRAW_COUNT)),
        "seed": config.get("seed") or {
            "bootstrapSeed": pc.BOOTSTRAP_SEED,
            "bootstrapReplicates": pc.BOOTSTRAP_REPLICATES,
            "caseSeedPolicy": "fixture deterministic",
        },
        "evidencePolicy": config.get("evidencePolicy", "fixture"),
    }
    env = Envelope(
        name=manifest["name"], cases=cases, outcomes=outcomes,
        manifest=manifest, feature_columns=feature_columns,
        features_by_case=features_by_case,
    )
    return env


# ---------------------------------------------------------------------------
# Retrospective record helper for Part II diagnostic packages
# ---------------------------------------------------------------------------


def build_retrospective_record(manifest, case, arm, fpts, minutes, *,
                               model_version, source, fit_cutoff=None,
                               forecast_revision=1, status="issued",
                               reason=None, fallback=None, evidence_ids=(),
                               calibration=None, extra_provenance=None,
                               forecast_revision_note=None) -> dict:
    """Build a diagnostic contract record for a retained Task 2 envelope case.

    The recorded ``actualIssueUtc`` is the case's scheduled origin slot; the
    verified tipoff is the replay tipoff when available (else targetDate
    23:00Z).  Provenance kind is ``retrospective_diagnostic`` so the record can
    never qualify an arm for release.
    """
    canonical = case.get("canonicalCase")
    if canonical is None:
        canonical = pc.build_case(
            season=case["season"], gameId=case["gameId"],
            playerId=case["playerId"],
            league=case.get("league", pc.PRIMARY_LEAGUE),
            scoringRevision=case.get("scoringRevision", pc.SCORING_REVISION),
            slotName=case["slotName"],
            scheduledOriginUtc=case["scheduledOriginUtc"],
            scheduledTipoffUtc=case.get("scheduledTipoffUtc"),
            targetDate=case.get("targetDate"))
    origin = canonical["scheduledOriginUtc"]
    tipoff = canonical.get("scheduledTipoffUtc") or (
        f"{_case_target_date(case)}T23:00:00Z")
    fit = fit_cutoff or case.get("blockPriorFitOrigin") or origin
    fit = pc.iso_utc(fit)
    if pc.parse_utc(fit) > pc.parse_utc(origin):
        fit = origin
    provenance = {
        "kind": "retrospective_diagnostic",
        "source": source,
        "modelVersion": model_version,
        "calibration": calibration or {
            "applied": False,
            "reason": "retrospective diagnostic reconstruction",
        },
        "consumedEvidence": {
            "originSlot": canonical["originSlot"],
            "caseId": case.get("legacyCaseId") or eval_key(case),
            "evidenceIds": list(evidence_ids),
        },
    }
    if extra_provenance:
        provenance.update(extra_provenance)
    result = None
    if status in pc.FORECAST_RESULT_STATUSES:
        fpts_arr = np.asarray(fpts, dtype=np.float64)
        minutes_arr = np.asarray(minutes, dtype=np.float64)
        if fpts_arr.ndim != 1 or minutes_arr.ndim != 1 or \
                len(fpts_arr) != len(minutes_arr):
            raise ValueError("fpts/minutes must be aligned 1-D draw arrays")
        result = {
            "drawIds": list(range(len(fpts_arr))),
            "minutes": [round(float(value), 6) for value in minutes_arr],
            "fpts": [round(float(value), 6) for value in fpts_arr],
            "jointGroupIds": None,
        }
        if status == pc.FORECAST_STATUS_OFFICIAL_ZERO:
            result["minutes"] = [0.0] * len(fpts_arr)
            result["fpts"] = [0.0] * len(fpts_arr)
    extra = {"forecastRevisionNote": forecast_revision_note} \
        if forecast_revision_note else None
    return pc.build_forecast_record(
        manifest=manifest, case=canonical, arm=arm,
        forecastRevision=forecast_revision,
        actualIssueUtc=origin, verifiedTipoffUtc=tipoff,
        scheduleRevision="task2-retrospective-schedule",
        fitCutoffUtc=fit, consumedSourceCutoffUtc=origin,
        evidenceIds=list(evidence_ids) or [f"retro:{eval_key(case)}"],
        provenance=provenance, status=status,
        reason=reason if reason is not None else (
            pc.REASON_OFFICIAL_ZERO if status == pc.FORECAST_STATUS_OFFICIAL_ZERO
            else None),
        result=result, fallback=fallback, diagnostic=True, extra=extra,
    )


# ---------------------------------------------------------------------------
# Diagnostic manifest helper for Part II retrospective diagnostics
# ---------------------------------------------------------------------------


def retrospective_manifest(arms, *, protocol_id="prospective-challenger-diagnostic",
                           name="Part II retrospective/diagnostic comparison",
                           version=1, artifact_versions=None,
                           source_hashes=None, fit_hashes=None,
                           draw_count=pc.DRAW_COUNT) -> dict:
    """Build a validated manifest for a bounded retrospective diagnostic.

    The manifest is explicitly a diagnostic-entry manifest: provenance on
    records is ``retrospective_diagnostic`` and the Task 2 noon-UTC lead
    origins are labelled R1/R3/R7 rather than prospective H24 windows.
    """
    arms = list(arms)
    artifact_versions = dict(artifact_versions or {})
    artifacts = {}
    for arm in arms:
        version_text = str(artifact_versions.get(arm) or "fixture-1")
        artifacts[arm] = {
            "version": version_text,
            "sha256": pc.sha256_canonical({"arm": arm, "version": version_text}),
        }
    if fit_hashes is None:
        fit_hashes = {
            arm: {"sha256": pc.sha256_canonical({"fit": arm, "version": "1"}),
                  "cutoffUtc": "2025-11-15T12:00:00Z"}
            for arm in arms
        }
    if source_hashes is None:
        source_hashes = {
            "task2:dataset": pc.sha256_canonical(
                {"source": "data/eval/20261230/online-role-updates"}),
        }
    return pc.build_manifest(
        protocol={
            "id": protocol_id,
            "version": int(version),
            "name": name,
            "status": "draft",
            "part": "part-2-diagnostic",
        },
        representation={
            "version": "aligned-draws-1",
            "drawCount": int(draw_count),
            "drawIds": f"0..{int(draw_count) - 1}",
            "fields": ["minutes", "fpts"],
            "jointGroupIds": "optional",
        },
        scoring=pc.scoring_block(),
        candidateArtifacts=artifacts,
        sourceHashes=source_hashes,
        fitHashes=fit_hashes,
        drawCount=int(draw_count),
        originPolicy={
            "primarySlot": "R1",
            "slotOffsetHours": 24,
            "publicationToleranceMinutes": 30,
            "requirePublicationBeforeTipoff": True,
            "secondarySlots": [
                {"slotName": "R3", "slotOffsetHours": 72},
                {"slotName": "R7", "slotOffsetHours": 168},
            ],
            "note": (
                "Retrospective Task 2 noon-UTC lead origins R1/R3/R7; not "
                "prospective H24 windows and not eligible for release."),
        },
        cutoffPolicy={
            "fitCutoff": "strictly before the case origin slot",
            "consumedSourceCutoff": "not after the origin slot",
            "lateCorrections": (
                "retain issued forecasts; grade latest verified label revision"),
        },
        eligibility={
            "season": "retrospective",
            "seasonType": "regular",
            "headlineMinimum": {
                "distinctVerifiedPlayedOutcomes": 500, "isoWeeks": 8},
            "note": "retrospective diagnostics only; sample minima are not met "
                    "by bounded slices and no release decision may follow.",
        },
        labels={"finalLabelPackage": "task2-case-labels",
                "retrospectiveDiagnostic": True},
    )


# ---------------------------------------------------------------------------
# Synthetic envelope fixture
# ---------------------------------------------------------------------------

_SYNTHETIC_CASES = [
    # (game, tipoff, targetDate, player, originSlotName, originUtc, weight,
    #  outcomeState, actualFpts, actualMinutes)
    ("0022600478", "2026-12-31T20:00:00Z", "2026-12-31", "101108", "H24",
     "2026-12-30T20:00:00Z", 1.0, pc.OUTCOME_VERIFIED_PLAYED, 34.0, 31.0),
    ("0022600478", "2026-12-31T20:00:00Z", "2026-12-31", "1626156", "H24",
     "2026-12-30T20:00:00Z", 1.0, pc.OUTCOME_VERIFIED_DNP, None, None),
    ("0022600479", "2026-12-31T20:00:00Z", "2026-12-31", "1641705", "H24",
     "2026-12-30T20:00:00Z", 1.0, pc.OUTCOME_VERIFIED_PLAYED, 14.2, 18.5),
    ("0022600479", "2026-12-31T20:00:00Z", "2026-12-31", "1641706", "H24",
     "2026-12-30T20:00:00Z", 1.0, pc.OUTCOME_UNVERIFIED, None, None),
    ("0022600480", "2027-01-01T20:00:00Z", "2027-01-01", "1641707", "H24",
     "2026-12-31T20:00:00Z", 0.5, pc.OUTCOME_VERIFIED_PLAYED, 20.0, 28.0),
    ("0022600480", "2027-01-01T20:00:00Z", "2027-01-01", "1641707", "H3",
     "2027-01-01T17:00:00Z", 0.5, pc.OUTCOME_VERIFIED_PLAYED, 20.0, 28.0),
    ("0022600481", "2027-01-04T02:00:00Z", "2027-01-04", "1641708", "H24",
     "2027-01-03T02:00:00Z", 1.0, pc.OUTCOME_VERIFIED_PLAYED, 25.0, 33.0),
]

_SYNTHETIC_FEATURES = {
    "101108": {
        "priorMinutes": [29.0, 31.0, 30.0, 28.0, 32.0],
        "priorOpportunities": [18.0, 20.0, 19.0, 17.0, 21.0],
        "position": "SF", "age": 32.0, "draftBand": "lottery",
        "teammateAvailable": True, "roleUncertainty": 0.18,
        "historyDepth": 40, "daysSinceLastGame": 2.0,
        "minutesCenter": 31.0, "fptsCenter": 34.0,
    },
    "1626156": {
        "priorMinutes": [26.0, 24.0, 27.0, 25.0, 23.0],
        "priorOpportunities": [15.0, 14.0, 16.0, 13.0, 15.0],
        "position": "PG", "age": 27.0, "draftBand": "first_round",
        "teammateAvailable": True, "roleUncertainty": 0.22,
        "historyDepth": 30, "daysSinceLastGame": 2.0,
        "minutesCenter": 25.0, "fptsCenter": 26.0,
    },
    "1641705": {
        "priorMinutes": [17.0, 19.0, 16.0, 18.0, 20.0],
        "priorOpportunities": [9.0, 10.0, 8.0, 9.0, 11.0],
        "position": "SG", "age": 23.0, "draftBand": "second_round",
        "teammateAvailable": False, "roleUncertainty": 0.35,
        "historyDepth": 12, "daysSinceLastGame": 3.0,
        "minutesCenter": 18.5, "fptsCenter": 14.2,
    },
    "1641706": {
        "priorMinutes": [8.0, 10.0, 7.0, 9.0, 11.0],
        "priorOpportunities": [4.0, 5.0, 3.0, 4.0, 5.0],
        "position": "PF", "age": 21.0, "draftBand": "undrafted",
        "teammateAvailable": True, "roleUncertainty": 0.45,
        "historyDepth": 4, "daysSinceLastGame": 5.0,
        "minutesCenter": 9.0, "fptsCenter": 7.0,
    },
    "1641707": {
        "priorMinutes": [24.0, 26.0, 25.0, 27.0, 28.0],
        "priorOpportunities": [13.0, 14.0, 13.0, 15.0, 14.0],
        "position": "C", "age": 25.0, "draftBand": "lottery",
        "teammateAvailable": True, "roleUncertainty": 0.2,
        "historyDepth": 20, "daysSinceLastGame": 1.0,
        "minutesCenter": 28.0, "fptsCenter": 20.0,
    },
    "1641708": {
        "priorMinutes": [30.0, 32.0, 31.0, 29.0, 33.0],
        "priorOpportunities": [17.0, 18.0, 19.0, 16.0, 20.0],
        "position": "PG", "age": 29.0, "draftBand": "first_round",
        "teammateAvailable": True, "roleUncertainty": 0.15,
        "historyDepth": 35, "daysSinceLastGame": 2.0,
        "minutesCenter": 33.0, "fptsCenter": 25.0,
    },
}


def build_synthetic_envelope() -> dict:
    """Return the compact synthetic envelope fixture (normal and edge states)."""
    cases: list[dict] = []
    outcomes: dict[str, dict] = {}
    for (game_id, tipoff, target_date, player_id, slot_name, origin,
         weight, state, actual_fpts, actual_minutes) in _SYNTHETIC_CASES:
        canonical = pc.build_case(
            season="2027", gameId=game_id, playerId=player_id,
            league=pc.PRIMARY_LEAGUE, scoringRevision=pc.SCORING_REVISION,
            slotName=slot_name, scheduledOriginUtc=origin,
            scheduledTipoffUtc=tipoff, targetDate=target_date)
        key = canonical["caseKey"]
        pg_key = pc.player_game_key("2027", game_id, player_id)
        features = dict(_SYNTHETIC_FEATURES[player_id])
        cases.append({
            "caseId": key,
            "caseKey": key,
            "canonicalCase": canonical,
            "playerGameKey": pg_key,
            "outcomeId": pc.outcome_id(target_date, game_id, player_id),
            "season": "2027",
            "gameId": game_id,
            "playerId": player_id,
            "targetDate": target_date,
            "team": "1610612739",
            "opponent": "1610612743",
            "origin": origin,
            "scheduledOriginUtc": origin,
            "scheduledTipoffUtc": tipoff,
            "leadOffsetDays": int(round(
                (pc.parse_utc(tipoff) - pc.parse_utc(origin)).total_seconds()
                / 86400.0)),
            "leadHours": round(
                (pc.parse_utc(tipoff) - pc.parse_utc(origin)).total_seconds()
                / 3600.0, 4),
            "caseWeight": weight,
            "seed": int(pc.sha256_canonical({"fixture-seed": key})[:8], 16),
            "block": "diagnostic",
            "evidenceRole": "diagnostic",
            "features": features,
        })
        if pg_key not in outcomes:
            reason = {
                pc.OUTCOME_VERIFIED_PLAYED: pc.REASON_VERIFIED_PLAYED,
                pc.OUTCOME_VERIFIED_DNP: pc.REASON_VERIFIED_DNP,
                pc.OUTCOME_UNVERIFIED: "unverified_final",
            }[state]
            outcomes[pg_key] = {
                "playerGameKey": pg_key,
                "outcomeId": pc.outcome_id(target_date, game_id, player_id),
                "season": "2027",
                "gameId": game_id,
                "playerId": player_id,
                "targetDate": target_date,
                "outcomeState": state,
                "reason": reason,
                "authoritative": state == pc.OUTCOME_VERIFIED_PLAYED,
                "actualFpts": actual_fpts,
                "actualMinutes": actual_minutes,
                "revisionId": "fixture-final-rev-1",
                "verified": state in pc.VERIFIED_OUTCOME_STATES,
                "verifiedTipoffUtc": tipoff,
                "scheduleRevision": "sched-2026-fixture",
                "source": "synthetic-envelope-fixture",
            }
    feature_columns: list[str] = []
    features_by_case: dict[str, dict] = {}
    for case in cases:
        features_by_case[case["caseKey"]] = case.pop("features")
        for column in features_by_case[case["caseKey"]]:
            if column not in feature_columns:
                feature_columns.append(column)
    return {
        "config": {
            "envelopeVersion": ENVELOPE_VERSION,
            "name": "synthetic-prospective-envelope",
            "scoring": pc.scoring_block(),
            "drawCount": pc.DRAW_COUNT,
            "seed": {
                "bootstrapSeed": pc.BOOTSTRAP_SEED,
                "bootstrapReplicates": pc.BOOTSTRAP_REPLICATES,
                "caseSeedPolicy": "fixture deterministic",
            },
            "evidencePolicy": (
                "Synthetic fixture for contract, runner and adapter tests; "
                "diagnostic only, never release evidence."),
            "casesFile": "cases.jsonl",
            "outcomesFile": "outcomes.jsonl",
            "featuresFile": "features.json",
        },
        "cases": cases,
        "outcomes": list(outcomes.values()),
        "featureColumns": feature_columns,
        "features": {"featureColumns": feature_columns,
                     "cases": features_by_case},
    }


def write_synthetic_envelope(root) -> dict:
    """Write the synthetic envelope fixture and return its hashes."""
    root = Path(root)
    bundle = build_synthetic_envelope()
    root.mkdir(parents=True, exist_ok=True)
    cases_path = root / "cases.jsonl"
    _write_jsonl(cases_path, bundle["cases"])
    outcomes_path = root / "outcomes.jsonl"
    _write_jsonl(outcomes_path, bundle["outcomes"])
    features_path = root / "features.json"
    features_path.write_text(
        json.dumps(bundle["features"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    config_path = root / "envelope.json"
    config_path.write_text(
        json.dumps(bundle["config"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    summary = {
        "envelopeVersion": ENVELOPE_VERSION,
        "caseCount": len(bundle["cases"]),
        "outcomeCount": len(bundle["outcomes"]),
        "casesSha256": pc.sha256_file(cases_path),
        "outcomesSha256": pc.sha256_file(outcomes_path),
        "featuresSha256": pc.sha256_file(features_path),
        "configSha256": pc.sha256_file(config_path),
        "distinctOutcomes": len({
            case["playerGameKey"] for case in bundle["cases"]}),
        "authoritativePlayedOutcomes": sum(
            1 for item in bundle["outcomes"]
            if item["outcomeState"] == pc.OUTCOME_VERIFIED_PLAYED),
        "isoWeeks": sorted({iso_week(case["targetDate"])
                            for case in bundle["cases"]}),
    }
    (root / "expected.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return summary


if __name__ == "__main__":  # pragma: no cover - small regeneration helper
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-example", type=Path, default=None)
    parser.add_argument("--write-envelope", type=Path, default=None)
    args = parser.parse_args()
    if args.write_example is not None:
        print(json.dumps(pc.write_example_package(args.write_example),
                         indent=2, sort_keys=True))
    if args.write_envelope is not None:
        print(json.dumps(write_synthetic_envelope(args.write_envelope),
                         indent=2, sort_keys=True))
