"""Evaluation-only online role-update candidates for the Task 2 backtest.

This module never changes serving defaults or saved tables.  It builds
alternative pre-tip profiles from origin-known histories and runs them through
the existing ``model.forecast`` simulator, and it provides the deterministic
workload-dispersion transform used by the calibration-only arm.  The frozen
protocol is in
``implementation/evaluation-run-20261230/online-role-updates/evaluation-plan.md``.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import form, model, replay_origin, thin_history
from .model import PERIOD_COUNTS

EVAL_VERSION = "online-role-eval-2"
# Prior update-rule versions for ``build_pooled_profile``.  ``v2_single_empty``
# is the corrected rule: the prior contributes its specified exposure
# (``ratePriorMinutes`` minutes / ``minutesPriorGames`` games) exactly once in
# both the empty-history and populated-history cases.  ``v1_double_empty`` is
# the archived compatibility rule used only to reproduce the v1
# (``online-role-eval-1``) Task 2 online-role-updates predictions and the v1
# Part II.1 diagnostic; it seeds the empty-history totals with the prior
# pseudo-counts that the common shrinkage block adds again (2x prior rates for
# zero-history profiles).  See Fix 5 in ``plan/tasks.md``.
LEGACY_EVAL_VERSION = "online-role-eval-1"
PRIOR_UPDATE_RULE = "v2_single_empty"
LEGACY_PRIOR_UPDATE_RULE = "v1_double_empty"
PRIOR_UPDATE_RULES = (PRIOR_UPDATE_RULE, LEGACY_PRIOR_UPDATE_RULE)
PRIMARY_LEAGUE = "1411448359499075584"
PRIMARY_WEIGHTS = {
    "ast": 0.75, "blk": 1.5, "bonus_ast_15p": 3.0, "bonus_pt_40p": 2.5,
    "bonus_pt_50p": 5.0, "bonus_reb_20p": 3.0, "dd": 1.25, "dreb": 0.5,
    "ff": -1.0, "fga": 0.15, "fgmi": -0.2, "oreb": 0.7, "pts": 0.5,
    "reb": 0.0, "stl": 1.5, "td": 2.5, "tf": -0.5, "to": -0.5,
    "tpm": 0.4,
}
THRESHOLDS = (10.6, 16.5, 19.95, 22.35)
DRAW_COUNT = 320
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261220
DISPERSION_SEED = 20261230

BLOCKS = (
    {
        "name": "development",
        "start": "2025-11-22",
        "end": "2026-01-15",
        "priorFitOrigin": "2025-11-15T12:00:00+00:00",
    },
    {
        "name": "confirmation",
        "start": "2026-01-16",
        "end": "2026-04-15",
        "priorFitOrigin": "2026-01-09T12:00:00+00:00",
    },
    {
        "name": "final_validation",
        "start": "2026-10-21",
        "end": "2026-12-15",
        "priorFitOrigin": "2026-10-14T12:00:00+00:00",
    },
    {
        "name": "diagnostic",
        "start": "2026-12-16",
        "end": "2026-12-28",
        "priorFitOrigin": "2026-12-09T12:00:00+00:00",
    },
)
BLOCK_NAMES = tuple(block["name"] for block in BLOCKS)
WARMUP_START = "2025-10-21"
WARMUP_END = "2025-11-21"

ARMS = (
    "hmm_current",
    "hmm_role_off",
    "hmm_dispersion",
    "recent_workload",
    "pooled_fixed",
    "online_update",
)
CANDIDATE_ARMS = ("recent_workload", "pooled_fixed", "online_update")
HMM_ARMS = ("hmm_current", "hmm_role_off", "hmm_dispersion")

COMMON_ARM_CONFIG = {
    "historicalWeight": 0.0,
    "matchupEnabled": False,
    "countStats": list(PERIOD_COUNTS),
    "boxScoreCountStats": [],
}
OPPORTUNITY_STATS = ("fga", "fg3a", "fta", "ast", "reb", "stl", "blk", "tov")

POOLED_TUNING = {
    "minutesHalfLives": (7, 14, 21, 28, 45),
    "minutesPriorGames": (2, 4, 6, 8, 12, 16),
    "rateHalfLives": (14, 21, 28, 45, 60),
    "ratePriorMinutes": (60, 90, 120, 180, 240),
    "conversionHalfLives": (120, 300, 1000),
    "conversionPriorAttempts": (25, 50, 100),
    "sigmaS0": (2, 3, 4, 5, 6),
    "sigmaS1": (5, 10, 15, 20, 25, 30),
    "returnHalfLifeMultiplier": 3.0,
    "returnExtraSigma": 2.5,
    "returnSigmaDecay": 0.6,
    "rookiePriorGames": 10,
    "rookiePoolMaxRows": 1200,
    "rookiePoolRecencyHalfLifeDays": 45.0,
    "rookiePoolMinimumRows": 200,
}
RECENT_TUNING = {
    "minutesHalfLives": (7, 14, 21, 28, 45),
    "minutesPriorGames": (1, 2, 4, 6, 8),
    "rateHalfLives": (7, 14, 28, 45),
    "ratePriorMinutes": (15, 30, 60, 120),
    "conversionHalfLives": (120, 300, 1000),
    "conversionPriorAttempts": (10, 25, 50),
    "sigmaS0": (2, 3, 4, 5, 6),
    "sigmaS1": (5, 10, 15, 20, 25, 30),
    "longRunHalfLifeDays": 365.0,
    "longRunMinutesPriorGames": 4.0,
    "longRunRatePriorMinutes": 120.0,
    "longRunConversionPriorAttempts": 50.0,
}
DISPERSION_GRID = tuple(round(1.0 + 0.05 * i, 2) for i in range(13))

SKIP_KEYS = {
    "features", "missingness", "missingnessFlags", "featureRow",
    "approximations", "caseKey", "unavailable",
}


def _date(value) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def resolve_prior_update_rule(prior_update_rule=None) -> str:
    """Validate and normalize ``prior_update_rule`` (None -> current rule)."""
    rule = (PRIOR_UPDATE_RULE if prior_update_rule is None
            else str(prior_update_rule))
    if rule not in PRIOR_UPDATE_RULES:
        raise ValueError(
            f"unknown prior_update_rule {rule!r}; expected one of "
            f"{PRIOR_UPDATE_RULES}")
    return rule


def season_year(value) -> int:
    day = _date(value)
    return day.year if day.month >= 7 else day.year - 1


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def memory_aware_worker_limit(requested, *, per_worker_mb=2400,
                              reserve_mb=8000, hard_cap=6):
    """Bound a parallel worker count by currently available memory.

    EvidenceIndex workers use roughly 2.2-2.5 GB RSS each.  Always keep at
    least ``reserve_mb`` available for the shell, browser and other sessions.
    """
    try:
        requested = int(requested)
    except (TypeError, ValueError):
        requested = 1
    requested = max(1, requested)
    available_mb = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    available_mb = float(line.split()[1]) / 1024.0
                    break
    except OSError:
        available_mb = None
    if available_mb is None:
        return max(1, min(requested, hard_cap))
    budget = int((available_mb - float(reserve_mb)) // float(per_worker_mb))
    return max(1, min(requested, int(hard_cap), max(1, budget)))


def load_bios(path) -> dict[str, int]:
    """Load ``{playerId: firstSeasonYear}`` from the archived bio JSONL."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    result: dict[str, int] = {}
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            pid = str(row.get("playerId"))
            first = row.get("firstSeasonYear")
            if first is None:
                first = row.get("rookieSeasonYear")
            if first is None:
                first = row.get("fromYear")
            if first is not None:
                try:
                    result[pid] = int(first)
                except (TypeError, ValueError):
                    continue
    return result


def final_rows_by_player(db, *, through=None) -> dict[str, list[dict]]:
    """Grading-only final appearance rows grouped by player (for prior pools)."""
    outcomes = replay_origin.load_outcomes(db, start=WARMUP_START, end=through)
    return outcomes["byPlayer"]


def fit_prior_pool(histories, cutoff_day, pace, *, bios=None,
                   final_rows=None) -> dict:
    """Fit the block-start role/league priors, donor pools and rookie pool.

    ``histories`` are the origin-known rows available at the block's prior-fit
    origin.  The rookie pool is built from verified true rookies' first
    ``rookiePriorGames`` career appearances dated strictly before
    ``cutoff_day``; final outcome rows before the block are used only for this
    prior construction.
    """
    cutoff_day = _date(cutoff_day)
    base = thin_history.fit_prior_pool(
        histories, cutoff_day, pace or {},
    )
    league_rates = (base.get("priors", {}).get("league", {}) or {}).get("rates", {})
    league_conv = (base.get("priors", {}).get("league", {}) or {}).get(
        "conversion", {})
    rookie_pool = None
    if bios and final_rows:
        rookie_pool = fit_rookie_pool(
            final_rows, bios, cutoff_day,
            league_rates=league_rates, league_conversion=league_conv,
            max_games=POOLED_TUNING["rookiePriorGames"],
            max_rows=POOLED_TUNING["rookiePoolMaxRows"],
            half_life=POOLED_TUNING["rookiePoolRecencyHalfLifeDays"],
            minimum_rows=POOLED_TUNING["rookiePoolMinimumRows"],
        )
    base["rookiePool"] = rookie_pool
    base["rookiePoolStatus"] = (
        "available" if rookie_pool is not None else "fallback_league_pool")
    return base


def fit_rookie_pool(final_rows, bios, cutoff_day, *, league_rates,
                    league_conversion, max_games=10, max_rows=1200,
                    half_life=45.0, minimum_rows=200):
    cutoff = _date(cutoff_day)
    selected: list[dict] = []
    weights: list[float] = []
    players: set[str] = set()
    for pid, rows in (final_rows or {}).items():
        first = bios.get(str(pid)) if bios else None
        if first is None:
            continue
        played = sorted(
            [r for r in rows
             if float(r.get("min", 0) or 0) > 0
             and str(r.get("date", ""))[:10] < cutoff.isoformat()],
            key=lambda r: (str(r.get("date", "")), str(r.get("game", ""))),
        )
        if not played:
            continue
        if season_year(str(played[0].get("date"))[:10]) != int(first):
            continue
        career = played[:max_games]
        if not career:
            continue
        players.add(str(pid))
        for row in career:
            age = max(0, (cutoff - _date(row.get("date"))).days)
            weights.append((0.5 ** (age / half_life)) / max_games)
            selected.append(row)
    if len(selected) < int(minimum_rows):
        return None
    if len(selected) > int(max_rows):
        order = np.argsort(np.asarray(weights, dtype=float))[-int(max_rows):]
        selected = [selected[int(i)] for i in order]
        weights = [weights[int(i)] for i in order]
    w = np.asarray(weights, dtype=float)
    if w.sum() <= 0:
        return None
    w = w / w.sum()
    mins = np.asarray([float(r.get("min", 0) or 0) for r in selected], dtype=float)
    mean = float(np.dot(w, mins))
    std = float(math.sqrt(max(0.0, float(np.dot(w, (mins - mean) ** 2)))))
    exposure = float(np.dot(w, mins))
    totals = {key: 0.0 for key in (
        "fga2", "fga3", "fta", "ast", "oreb", "dreb", "stl", "blk", "tov")}
    for i, row in enumerate(selected):
        counts = form._counts(row)
        wi = float(w[i])
        for key in totals:
            totals[key] += wi * float(counts.get(key, 0) or 0)
    prior_exposure = 60.0
    rates = {}
    for key in totals:
        prior = float(league_rates.get(key, 0.0) or 0.0)
        rates[key] = (
            (totals[key] + prior_exposure * prior) / (exposure + prior_exposure)
            if exposure + prior_exposure > 0 else prior
        )
    attempts = {key: 0.0 for key in ("fg2", "fg3", "ft")}
    makes = {key: 0.0 for key in ("fg2", "fg3", "ft")}
    for i, row in enumerate(selected):
        counts = form._counts(row)
        wi = float(w[i])
        attempts["fg2"] += wi * counts["fga2"]
        attempts["fg3"] += wi * counts["fga3"]
        attempts["ft"] += wi * counts["fta"]
        makes["fg2"] += wi * counts["fg2m"]
        makes["fg3"] += wi * counts["fg3m"]
        makes["ft"] += wi * counts["ftm"]
    prior_attempts = 50.0
    conversion = {}
    for key in ("fg2", "fg3", "ft"):
        prior = float(league_conversion.get(key, 0.45) or 0.45)
        conversion[key] = (
            (makes[key] + prior_attempts * prior)
            / (attempts[key] + prior_attempts)
        )
    return {
        "rows": selected,
        "weights": w,
        "minutesMean": mean,
        "minutesStd": std,
        "rates": rates,
        "conversion": conversion,
        "trainingPlayers": len(players),
        "rowCount": len(selected),
        "through": cutoff.isoformat(),
    }


def _played_rows(rows, target_day, *, fixed_through=None) -> list[dict]:
    target_day = _date(target_day)
    limit = None if fixed_through is None else _date(fixed_through)
    unique: dict[tuple[str, str], dict] = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        day = str(row.get("date", ""))[:10]
        if not day or day >= target_day.isoformat():
            continue
        if limit is not None and day > limit.isoformat():
            continue
        try:
            minutes = float(row.get("min", 0) or 0)
        except (TypeError, ValueError):
            continue
        if minutes > 0:
            key = (
                str(row.get("game") or f"{day}|{row.get('team')}"),
                str(row.get("player") or ""),
            )
            # Duplicate deliveries replace rather than double-count; the
            # profile is always rebuilt from the unique verified prefix.
            unique[key] = row
    result = list(unique.values())
    result.sort(key=lambda r: (str(r.get("date", "")), str(r.get("game", ""))))
    return result


def _team_factor(row, team) -> float:
    if team is None:
        return 1.0
    return 1.0 if str(row.get("team")) == str(team) else 0.33


def _normalize_weights(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0 or values.sum() <= 0:
        return np.ones(max(1, values.size), dtype=float) / max(1, values.size)
    return values / values.sum()


def _valid_quarter(row) -> bool:
    quarter = row.get("quarter")
    if not isinstance(quarter, list) or len(quarter) < 4:
        return False
    return any(float(cell.get("seconds", 0) or 0) > 0 for cell in quarter[:4])


def _templates(rows_used, pool_rows, *, max_templates=6):
    templates = []
    seen = set()
    for source in (rows_used[-10:] if rows_used else [],
                   pool_rows[-20:] if pool_rows else []):
        for row in reversed(source):
            if not _valid_quarter(row):
                continue
            key = (str(row.get("date")), str(row.get("game")), str(row.get("player")),
                   str(row.get("team")))
            if key in seen:
                continue
            seen.add(key)
            templates.append(row)
            if len(templates) >= max_templates:
                return templates
    return templates


def _safe_template_row(template, *, minutes, target_day, team):
    row = {key: value for key, value in (template or {}).items()
           if key != "quarter"}
    for key in ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb",
                "dreb", "ast", "stl", "blk", "tov", "pf", "tf", "ff"):
        if row.get(key) is None:
            row[key] = 0
    row["min"] = float(minutes)
    row["date"] = target_day.isoformat()
    row["game"] = "synthetic"
    row["player"] = str(row.get("player") or "synthetic")
    row["team"] = str(row.get("team") or team or "UNKNOWN")
    row["status"] = "played"
    return row


def _quarter_shape(quarter):
    base = np.zeros(4, dtype=float)
    if isinstance(quarter, list):
        for index in range(min(4, len(quarter))):
            base[index] = float((quarter[index] or {}).get("seconds", 0) or 0) / 60.0
    if base.sum() <= 0:
        base = np.array([12.0, 12.0, 12.0, 12.0])
    return base


def _minute_grid(m_hat, sigma, *, templates, target_day, team):
    grid = np.concatenate([np.arange(0.5, 48.0 + 0.5, 0.5),
                           np.array([50.0, 52.0, 55.0, 58.0])])
    edges_low = np.concatenate([[0.0], (grid[:-1] + grid[1:]) / 2.0])
    edges_high = np.concatenate([(grid[:-1] + grid[1:]) / 2.0, [60.0]])
    sigma = max(float(sigma), 0.5)
    cdf = lambda x: 0.5 * (1.0 + math.erf((x - float(m_hat)) / (sigma * math.sqrt(2.0))))
    mass = np.array([max(0.0, cdf(h) - cdf(l)) for l, h in zip(edges_low, edges_high)])
    if mass.sum() <= 0:
        mass = np.ones_like(grid)
    mass = mass / mass.sum()
    rows = []
    weights = []
    shape_cache = [_quarter_shape(t.get("quarter")) for t in templates]
    k = len(templates)
    for m, p in zip(grid, mass):
        if p <= 1e-9:
            continue
        for template, base in zip(templates, shape_cache):
            row = _safe_template_row(template, minutes=float(m),
                                     target_day=target_day, team=team)
            regulation = min(float(m), 48.0)
            overtime = max(0.0, float(m) - 48.0)
            if regulation > 0:
                share = base / base.sum()
                seconds = [float(share[i] * regulation * 60.0) for i in range(4)]
            else:
                seconds = [0.0, 0.0, 0.0, 0.0]
            seconds.append(float(overtime * 60.0))
            row["quarter"] = [
                {"seconds": round(seconds[i], 3), "attempts": [0, 0, 0],
                 "makes": [0, 0, 0]}
                for i in range(5)
            ]
            rows.append(row)
            weights.append(float(p) / k)
    weights = _normalize_weights(weights)
    return rows, weights


def _pool_prior_means(prior_pool, cohort, *, use_rookie_pool):
    priors = prior_pool.get("priors") or {}
    pools = prior_pool.get("pools") or {}
    if use_rookie_pool and prior_pool.get("rookiePool"):
        info = prior_pool["rookiePool"]
        return {
            "rows": info.get("rows") or [],
            "weights": info.get("weights"),
            "minutesMean": float(info.get("minutesMean", 22.0)),
            "minutesStd": float(info.get("minutesStd", 10.0)),
            "rates": dict(info.get("rates") or {}),
            "conversion": dict(info.get("conversion") or {}),
            "source": "rookie_pool",
        }
    key = cohort if cohort in pools and (pools.get(cohort) or {}).get("rows") else None
    info = pools.get(key) or pools.get(None) or {}
    rates = form._prior_for(priors, cohort if key is not None else None, "rates")
    conversion = form._prior_for(priors, cohort if key is not None else None, "conversion")
    return {
        "rows": info.get("rows") or [],
        "weights": info.get("weights"),
        "minutesMean": float(info.get("minutesMean", 23.0)),
        "minutesStd": float(info.get("minutesStd", 9.0)),
        "rates": dict(rates),
        "conversion": dict(conversion),
        "source": f"role_pool:{key}",
    }


def assign_case_cohort(rows_fixed, prior_pool, target_day) -> int | None:
    """Role cohort index from the fixed-prior anchor rows (or None for league)."""
    priors = (prior_pool or {}).get("priors") or {}
    if not priors or not rows_fixed:
        return None
    observations = [o for o in form.prepare_observations(rows_fixed, None,
                                                         strict_before=_date(target_day))
                    if o.get("played")]
    if len(observations) < 8:
        return None
    try:
        return form.assign_cohort(observations, priors)
    except Exception:  # noqa: BLE001 - fall back to league prior
        return None


def _daily_weights(rows, reference_day, half_life, team):
    ref = _date(reference_day)
    ages = np.array([max(0, (ref - _date(r.get("date"))).days) for r in rows],
                    dtype=float)
    factors = np.array([_team_factor(r, team) for r in rows], dtype=float)
    return factors * (0.5 ** (ages / max(float(half_life), 1e-6)))


def _post_return_count(rows_used, fixed_through) -> int:
    if fixed_through is None:
        return 0
    limit = _date(fixed_through)
    return sum(1 for r in rows_used if _date(r.get("date")) > limit)


def _base_profile(rows_used, pool_rows, pool_weights, templates, *,
                  target_day, team, m_hat, sigma, rate_vec, conv_vec,
                  count_params, count_games, metadata, sampling="quarter"):
    if not templates:
        return None
    target_day = _date(target_day)
    quarter_rows, quarter_weights = _minute_grid(
        m_hat, sigma, templates=templates, target_day=target_day, team=team)
    if not quarter_rows:
        return None
    if rows_used:
        profile_rows = list(rows_used[-10:])
        weights = _normalize_weights([_team_factor(r, team) for r in profile_rows])
    else:
        profile_rows = list(pool_rows[-10:])
        if not profile_rows:
            profile_rows = [dict(row) for row in templates[:10]]
        if pool_weights is not None and len(pool_weights) == len(pool_rows[-10:]):
            weights = _normalize_weights(pool_weights[-10:])
        else:
            weights = _normalize_weights(
                [_team_factor(r, team) for r in profile_rows])
    return {
        "rows": profile_rows,
        "weights": weights,
        "usual": float(np.median([float(r.get("min", 0) or 0)
                                  for r in profile_rows[-8:]])),
        "recentStarts": None,
        "roleGames": 0,
        "quarterGames": len(quarter_rows),
        "quarterMinutes": round(float(np.sum(
            [sum(cell.get("seconds", 0) for cell in row["quarter"]) / 60.0
             for row in quarter_rows])), 1),
        "quarterRows": quarter_rows,
        "quarterWeights": quarter_weights,
        "rates": np.tile(np.asarray(rate_vec, dtype=float), (5, 1)),
        "conversion": np.tile(np.asarray(conv_vec, dtype=float), (5, 1)),
        "countParameters": dict(count_params),
        "countGames": dict(count_games),
        "onlineRoleMetadata": dict(metadata),
    }


def build_pooled_profile(rows_used, target_day, team, prior_pool, params, *,
                         cohort=None, use_rookie_pool=False,
                         return_case=False, post_return_appearances=None,
                         as_of_date=None, arm_label="online_update",
                         prior_update_rule=None):
    """Build a profile from the block pooled prior and personal rows.

    ``rows_used`` is the exact origin-known (or anchor-frozen) history the arm
    is allowed to consume.  ``as_of_date`` sets the decay clock: the target
    day for online updates, the anchor date for the fixed-prior arm.

    ``prior_update_rule`` selects how the prior pseudo-observations enter the
    exposure shrinkage.  The default ``v2_single_empty`` (``online-role-eval-2``)
    contributes the prior exactly once in both branches: rates are
    ``(personal_count + e0*prior_rate) / (personal_exposure + e0)`` and count
    shapes are ``(personal_count + e0*prior_rate, personal_exposure + e0)``
    with no personal rows, so a zero-history profile has rates equal to the
    prior rates and expected count means equal to the prior rates (up to the
    non-negativity floor).  ``v1_double_empty`` reproduces the archived
    ``online-role-eval-1`` bug where the empty-history branch seeded the same
    ``e0*prior_rate`` pseudo-counts that the shrinkage block adds again,
    giving exactly 2x prior rates/count means for zero-history profiles;
    populated-history profiles are mathematically identical under both rules.
    """
    rule = resolve_prior_update_rule(prior_update_rule)
    prior = _pool_prior_means(prior_pool, cohort, use_rookie_pool=use_rookie_pool)
    as_of = _date(target_day if as_of_date is None else as_of_date)
    target_day = _date(target_day)
    # Retry/duplicate safe: the state is always rebuilt from the unique
    # verified prefix, so a duplicate delivery cannot double-count exposure.
    rows_used = _played_rows(rows_used or [], target_day)
    pool_rows = list(prior.get("rows") or [])
    pool_weights = prior.get("weights")
    templates = _templates(rows_used, pool_rows)
    if not templates:
        return None
    multiplier = float(params.get("returnHalfLifeMultiplier", 3.0)) if return_case else 1.0
    h_min = float(params["minutesHalfLifeDays"]) * multiplier
    h_rate = float(params["rateHalfLifeDays"]) * multiplier
    h_conv = float(params["conversionHalfLifeDays"]) * multiplier
    n_min = float(params["minutesPriorGames"])
    e0_rate = float(params["ratePriorMinutes"])
    a0_conv = float(params["conversionPriorAttempts"])
    minutes = np.array([float(r.get("min", 0) or 0) for r in rows_used], dtype=float)
    if rows_used:
        w_min = _daily_weights(rows_used, as_of, h_min, team)
        w_rate = _daily_weights(rows_used, as_of, h_rate, team)
        w_conv = _daily_weights(rows_used, as_of, h_conv, team)
        m_prior = prior["minutesMean"]
        m_hat = float((np.dot(w_min, minutes) + n_min * m_prior)
                      / (w_min.sum() + n_min))
        exposure_weight = float(w_min.sum())
        rate_exposure = float(np.dot(w_rate, minutes))
        conv_exposure = float(np.dot(w_conv, minutes))
        totals = {key: 0.0 for key in (
            "fga2", "fga3", "fta", "ast", "oreb", "dreb", "stl", "blk", "tov")}
        conv_attempts = {key: 0.0 for key in ("fg2", "fg3", "ft")}
        conv_makes = {key: 0.0 for key in ("fg2", "fg3", "ft")}
        for i, row in enumerate(rows_used):
            counts = form._counts(row)
            wr = float(w_rate[i])
            wc = float(w_conv[i])
            for key in totals:
                totals[key] += wr * float(counts.get(key, 0) or 0)
            conv_attempts["fg2"] += wc * counts["fga2"]
            conv_attempts["fg3"] += wc * counts["fga3"]
            conv_attempts["ft"] += wc * counts["fta"]
            conv_makes["fg2"] += wc * counts["fg2m"]
            conv_makes["fg3"] += wc * counts["fg3m"]
            conv_makes["ft"] += wc * counts["ftm"]
    else:
        m_prior = prior["minutesMean"]
        m_hat = float(m_prior)
        exposure_weight = 0.0
        rate_exposure = 0.0
        conv_exposure = 0.0
        # The shrinkage block below adds the prior pseudo-counts
        # ``e0_rate * prior_rate`` exactly once over ``e0_rate`` pseudo-minutes
        # (and the count shapes over the same beta), so a zero-history profile
        # has rate = (0 + e0*prior_rate) / (0 + e0) = prior_rate.  The archived
        # v1 rule seeded those same pseudo-counts here as well, so the common
        # block added them a second time (2x prior rate and 2x count mean).
        empty_prior_seed = (e0_rate if rule == LEGACY_PRIOR_UPDATE_RULE
                            else 0.0)
        totals = {key: empty_prior_seed
                  * float(prior["rates"].get(key, 0.0) or 0.0)
                  for key in ("fga2", "fga3", "fta", "ast", "oreb", "dreb",
                              "stl", "blk", "tov")}
        conv_attempts = {key: 0.0 for key in ("fg2", "fg3", "ft")}
        conv_makes = {key: 0.0 for key in ("fg2", "fg3", "ft")}
    sigma = math.sqrt(
        float(params["sigmaS0"]) ** 2
        + float(params["sigmaS1"]) ** 2 / max(1.0, exposure_weight + n_min))
    if return_case:
        post = _post_return_count(rows_used, None)
        if post_return_appearances is not None:
            post = int(post_return_appearances)
        extra = float(params.get("returnExtraSigma", 2.5)) * (
            float(params.get("returnSigmaDecay", 0.6)) ** post)
        sigma = math.sqrt(sigma * sigma + extra * extra)
    prior_rates = prior["rates"]
    prior_conv = prior["conversion"]
    rate_vec = []
    for key, prior_key in (("fga2", "fga2"), ("fga3", "fga3"), ("fta", "fta")):
        prior_rate = float(prior_rates.get(prior_key, 0.0) or 0.0)
        value = (totals.get(key, 0.0) + e0_rate * prior_rate) / max(
            rate_exposure + e0_rate, 1e-9)
        rate_vec.append(max(0.0, float(value)))
    conv_vec = []
    for key in ("fg2", "fg3", "ft"):
        prior_pct = float(prior_conv.get(key, 0.45) or 0.45)
        value = (conv_makes[key] + a0_conv * prior_pct) / max(
            conv_attempts[key] + a0_conv, 1e-9)
        conv_vec.append(min(0.99, max(0.01, float(value))))
    count_params = {}
    for stat in ("oreb", "dreb", "ast", "stl", "blk", "tov"):
        prior_rate = float(prior_rates.get(stat, 0.0) or 0.0)
        shape = max(0.2, totals.get(stat, 0.0) + e0_rate * prior_rate)
        beta = max(1e-6, rate_exposure + e0_rate)
        count_params[stat] = (float(shape), float(beta))
    metadata = {
        "version": (LEGACY_EVAL_VERSION
                    if rule == LEGACY_PRIOR_UPDATE_RULE else EVAL_VERSION),
        "priorUpdateRule": rule,
        "arm": arm_label,
        "priorSource": prior["source"],
        "rookiePool": bool(use_rookie_pool and prior_pool.get("rookiePool")),
        "returnCase": bool(return_case),
        "rowsUsed": len(rows_used),
        "asOf": as_of.isoformat(),
        "targetDate": target_day.isoformat(),
        "mHat": round(float(m_hat), 4),
        "sigma": round(float(sigma), 4),
        "minutesHalfLifeDays": h_min,
        "rateHalfLifeDays": h_rate,
        "conversionHalfLifeDays": h_conv,
        "priorMinutesMean": round(float(m_prior), 4),
        "exposureWeight": round(float(exposure_weight), 4),
        "rateExposureMinutes": round(float(rate_exposure), 4),
    }
    return _base_profile(
        rows_used, pool_rows, pool_weights, templates,
        target_day=target_day, team=team, m_hat=m_hat, sigma=sigma,
        rate_vec=rate_vec, conv_vec=conv_vec, count_params=count_params,
        count_games={"n": len(rows_used)},
        metadata=metadata, sampling="quarter")


def build_recent_profile(rows_used, target_day, team, prior_pool, params, *,
                         arm_label="recent_workload",
                         prior_update_rule=None):
    """Simple recent-workload reference: EWMA with long-run shrinkage.

    The recent-workload update rule already shrinks toward the long-run league
    rate once (``(0 + e_long * long_mean) / (0 + e_long) = long_mean``) when no
    personal rows exist, so it has no empty-history double count and its
    numbers are identical under both prior-update-rule versions.
    ``prior_update_rule`` only selects the evaluation-version label recorded in
    ``onlineRoleMetadata`` so that archived ``online-role-eval-1`` replay can
    report a consistent version across arms.
    """
    rule = resolve_prior_update_rule(prior_update_rule)
    target_day = _date(target_day)
    rows_used = _played_rows(rows_used or [], target_day)
    priors = (prior_pool or {}).get("priors") or {}
    pools = (prior_pool or {}).get("pools") or {}
    league_info = pools.get(None) or {}
    league_rates = (priors.get("league") or {}).get("rates", {})
    league_conv = (priors.get("league") or {}).get("conversion", {})
    league_minutes = float(league_info.get("minutesMean", 22.0))
    pool_rows = list(league_info.get("rows") or [])
    pool_weights = league_info.get("weights")
    templates = _templates(rows_used, pool_rows)
    if not templates:
        return None
    h_min = float(params["minutesHalfLifeDays"])
    h_rate = float(params["rateHalfLifeDays"])
    h_conv = float(params["conversionHalfLifeDays"])
    n_min = float(params["minutesPriorGames"])
    e0_rate = float(params["ratePriorMinutes"])
    a0_conv = float(params["conversionPriorAttempts"])
    h_long = float(params.get("longRunHalfLifeDays", 365.0))
    n_long = float(params.get("longRunMinutesPriorGames", 4.0))
    e_long = float(params.get("longRunRatePriorMinutes", 120.0))
    a_long = float(params.get("longRunConversionPriorAttempts", 50.0))
    minutes = np.array([float(r.get("min", 0) or 0) for r in rows_used], dtype=float)
    if rows_used:
        w_long = _daily_weights(rows_used, target_day, h_long, team)
        m_long = float((np.dot(w_long, minutes) + n_long * league_minutes)
                       / (w_long.sum() + n_long))
        w_min = _daily_weights(rows_used, target_day, h_min, team)
        m_hat = float((np.dot(w_min, minutes) + n_min * m_long)
                      / (w_min.sum() + n_min))
        exposure_weight = float(w_min.sum())
        w_rate = _daily_weights(rows_used, target_day, h_rate, team)
        w_conv = _daily_weights(rows_used, target_day, h_conv, team)
        long_rate_exposure = float(np.dot(w_long, minutes))
        long_totals = {key: 0.0 for key in (
            "fga2", "fga3", "fta", "ast", "oreb", "dreb", "stl", "blk", "tov")}
        rate_exposure = float(np.dot(w_rate, minutes))
        rate_totals = {key: 0.0 for key in long_totals}
        long_conv_attempts = {key: 0.0 for key in ("fg2", "fg3", "ft")}
        long_conv_makes = {key: 0.0 for key in ("fg2", "fg3", "ft")}
        conv_attempts = {key: 0.0 for key in ("fg2", "fg3", "ft")}
        conv_makes = {key: 0.0 for key in ("fg2", "fg3", "ft")}
        for i, row in enumerate(rows_used):
            counts = form._counts(row)
            wl = float(w_long[i])
            wr = float(w_rate[i])
            wc = float(w_conv[i])
            for key in long_totals:
                long_totals[key] += wl * float(counts.get(key, 0) or 0)
                rate_totals[key] += wr * float(counts.get(key, 0) or 0)
            for key, attempt_key in (("fg2", "fga2"), ("fg3", "fga3"), ("ft", "fta")):
                long_conv_attempts[key] += wl * counts[attempt_key]
                long_conv_makes[key] += wl * counts[key + "m"]
                conv_attempts[key] += wc * counts[attempt_key]
                conv_makes[key] += wc * counts[key + "m"]
    else:
        m_long = league_minutes
        m_hat = m_long
        exposure_weight = 0.0
        long_rate_exposure = 0.0
        rate_exposure = 0.0
        long_totals = {}
        rate_totals = {}
        long_conv_attempts = {}
        long_conv_makes = {}
        conv_attempts = {}
        conv_makes = {}
    sigma = math.sqrt(
        float(params["sigmaS0"]) ** 2
        + float(params["sigmaS1"]) ** 2 / max(1.0, exposure_weight + n_min))
    rate_vec = []
    for key in ("fga2", "fga3", "fta"):
        league_rate = float(league_rates.get(key, 0.0) or 0.0)
        long_mean = (
            (long_totals.get(key, 0.0) + e_long * league_rate)
            / max(long_rate_exposure + e_long, 1e-9))
        value = (
            (rate_totals.get(key, 0.0) + e0_rate * long_mean)
            / max(rate_exposure + e0_rate, 1e-9))
        rate_vec.append(max(0.0, float(value)))
    conv_vec = []
    for key in ("fg2", "fg3", "ft"):
        league_pct = float(league_conv.get(key, 0.45) or 0.45)
        long_pct = (
            (long_conv_makes.get(key, 0.0) + a_long * league_pct)
            / max(long_conv_attempts.get(key, 0.0) + a_long, 1e-9))
        value = (
            (conv_makes.get(key, 0.0) + a0_conv * long_pct)
            / max(conv_attempts.get(key, 0.0) + a0_conv, 1e-9))
        conv_vec.append(min(0.99, max(0.01, float(value))))
    count_params = {}
    for stat in ("oreb", "dreb", "ast", "stl", "blk", "tov"):
        league_rate = float(league_rates.get(stat, 0.0) or 0.0)
        long_mean = (
            (long_totals.get(stat, 0.0) + e_long * league_rate)
            / max(long_rate_exposure + e_long, 1e-9))
        shape = max(0.2, rate_totals.get(stat, 0.0) + e0_rate * long_mean)
        beta = max(1e-6, rate_exposure + e0_rate)
        count_params[stat] = (float(shape), float(beta))
    metadata = {
        "version": (LEGACY_EVAL_VERSION
                    if rule == LEGACY_PRIOR_UPDATE_RULE else EVAL_VERSION),
        "arm": arm_label,
        "priorSource": "recent_long_run",
        "returnCase": False,
        "rowsUsed": len(rows_used),
        "asOf": target_day.isoformat(),
        "targetDate": target_day.isoformat(),
        "mHat": round(float(m_hat), 4),
        "sigma": round(float(sigma), 4),
        "minutesHalfLifeDays": h_min,
        "rateHalfLifeDays": h_rate,
        "conversionHalfLifeDays": h_conv,
        "priorMinutesMean": round(float(m_long), 4),
        "exposureWeight": round(float(exposure_weight), 4),
        "rateExposureMinutes": round(float(rate_exposure), 4),
    }
    return _base_profile(
        rows_used, pool_rows, pool_weights, templates,
        target_day=target_day, team=team, m_hat=m_hat, sigma=sigma,
        rate_vec=rate_vec, conv_vec=conv_vec, count_params=count_params,
        count_games={"n": len(rows_used)}, metadata=metadata,
        sampling="quarter")


def _fast_weights(weights):
    terms = []
    for key, value in dict(weights).items():
        if key in model.SUPPORTED and value:
            scaled = float(value) * 100.0
            if abs(scaled - round(scaled)) > 1e-9:
                return None
            terms.append((key, int(round(scaled))))
    return terms


def fast_score_lines(lines, weights) -> np.ndarray:
    """Vectorized equivalent of model.score for integer-cent league weights."""
    terms = _fast_weights(weights)
    if terms is None:
        return np.asarray([model.score(line, weights) for line in lines],
                          dtype=float)
    n = len(lines)
    out = np.zeros(n, dtype=np.int64)
    for key, weight in terms:
        if key in model.ALIASES:
            key = model.ALIASES[key]
        if key == "reb":
            values = np.array([(line.get("oreb", 0) or 0) + (line.get("dreb", 0) or 0)
                               for line in lines], dtype=np.int64)
        elif key == "fgmi":
            values = np.array([(line.get("fga", 0) or 0) - (line.get("fgm", 0) or 0)
                               for line in lines], dtype=np.int64)
        elif key == "ftmi":
            values = np.array([(line.get("fta", 0) or 0) - (line.get("ftm", 0) or 0)
                               for line in lines], dtype=np.int64)
        elif key == "dd":
            values = np.array([
                int(sum(int(line.get(k, 0) or 0) >= 10 for k in
                        ("pts", "ast", "stl", "blk"))
                    + int((float(line.get("oreb", 0) or 0)
                           + float(line.get("dreb", 0) or 0)) >= 10) >= 2)
                for line in lines], dtype=np.int64)
        elif key == "td":
            values = np.array([
                int(sum(int(line.get(k, 0) or 0) >= 10 for k in
                        ("pts", "ast", "stl", "blk"))
                    + int((float(line.get("oreb", 0) or 0)
                           + float(line.get("dreb", 0) or 0)) >= 10) >= 3)
                for line in lines], dtype=np.int64)
        elif key in model.BONUSES:
            stat, threshold = model.BONUSES[key]
            if stat == "reb":
                values = np.array([
                    (line.get("oreb", 0) or 0) + (line.get("dreb", 0) or 0)
                    for line in lines], dtype=np.int64) >= threshold
            else:
                values = np.array([line.get(stat, 0) or 0 for line in lines],
                                  dtype=np.int64) >= threshold
            values = values.astype(np.int64)
        else:
            values = np.array([line.get(key, 0) or 0 for line in lines],
                              dtype=np.int64)
        out += weight * values
    return out.astype(float) / 100.0


def opportunity_summary(lines) -> dict:
    """Per-case forecast opportunity means/medians from coherent lines."""
    result = {}
    count = max(1, len(lines))
    for stat in OPPORTUNITY_STATS:
        if stat == "reb":
            values = np.array([
                float((line.get("oreb", 0) or 0) + (line.get("dreb", 0) or 0))
                for line in lines], dtype=float)
        else:
            values = np.array([float(line.get(stat, 0) or 0) for line in lines],
                              dtype=float)
        result[f"{stat}Mean"] = float(values.mean()) if len(values) else 0.0
        result[f"{stat}Median"] = float(np.median(values)) if len(values) else 0.0
    return result


def simulate_profile(profile, *, player_id, team, game, weights, seed,
                     n=DRAW_COUNT):
    player = {"id": str(player_id), "team": None if team is None else str(team),
              "nbaTeamId": None if team is None else str(team)}
    game_obj = {
        "id": str(game.get("gameId")),
        "gameId": str(game.get("gameId")),
        "date": str(game.get("targetDate"))[:10],
        "home": None if team is None else str(team),
        "away": None,
        "week": int(game.get("week") or 0),
        "tipoff": None,
    }
    return model.forecast(
        player, game_obj, profile["rows"], dict(weights), None, n=int(n),
        profile=profile, matchup=None, calibration=dict(COMMON_ARM_CONFIG),
        closing_probability=None, seed=int(seed), research_export=True,
    )


def run_hmm_common(evidence, case, *, include_role=True, n=DRAW_COUNT):
    """Run the current serving model core under the common config."""
    internal = {}
    team = case.get("team")
    game = {
        "id": str(case.get("gameId")), "gameId": str(case.get("gameId")),
        "date": str(case.get("targetDate"))[:10],
        "home": team, "away": None, "week": 0, "tipoff": None,
    }
    result = replay_origin.production_forecast(
        evidence, player_id=str(case.get("playerId")), game=game, team=team,
        target_date=str(case.get("targetDate"))[:10], n=int(n),
        seed=int(case.get("seed")), arm_config=dict(COMMON_ARM_CONFIG),
        include_role=bool(include_role), include_closing=False,
        include_context=False, include_calibration=True,
        use_evidence_injury=False,
        research_export=True, internal=internal,
    )
    return result, internal


def _scale_line_counts(line, ratio, rng):
    """Scale a donor line's count fields coherently for a changed minutes level."""
    if ratio <= 0:
        ratio = 0.0
    scaled = {}
    for key in ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                "ast", "stl", "blk", "tov", "pf", "tf", "ff"):
        value = int(round(float(line.get(key, 0) or 0)))
        if ratio >= 1.0:
            extra = rng.poisson(max(0.0, value * (ratio - 1.0)))
            scaled[key] = value + int(extra)
        else:
            scaled[key] = int(rng.binomial(value, max(0.0, min(1.0, ratio))))
    scaled["fgm"] = min(scaled["fgm"], scaled["fga"])
    scaled["fg3m"] = min(scaled["fg3m"], scaled["fg3a"])
    scaled["ftm"] = min(scaled["ftm"], scaled["fta"])
    return scaled


def dispersion_lines(base_lines, base_minutes, profile, dispersion, *,
                     seed, n=DRAW_COUNT):
    """Deterministic conditional re-simulation for the dispersion-only arm.

    Returns ``(lines, minutes, score_draws)``.  With ``dispersion == 1.0`` the
    base lines/minutes are returned unchanged (paired-identical to the current
    arm).
    """
    if dispersion is None or abs(float(dispersion) - 1.0) < 1e-12:
        scores = fast_score_lines(base_lines, PRIMARY_WEIGHTS) \
            if len(base_lines) else np.asarray([], dtype=float)
        return base_lines, np.asarray(base_minutes, dtype=float), scores
    m = np.asarray(base_minutes, dtype=float)
    center = float(np.median(m)) if len(m) else 0.0
    new_minutes = np.clip(center + float(dispersion) * (m - center), 0.5, 58.0)
    rng = np.random.default_rng([int(seed), DISPERSION_SEED])
    pace = rng.lognormal(-0.02, 0.20, size=len(m))
    rates = np.asarray(profile.get("rates", np.zeros((5, 3))), dtype=float)
    conv = np.asarray(profile.get("conversion", np.zeros((5, 3))), dtype=float)
    rate_bar = rates[:4].mean(axis=0) if rates.ndim == 2 and rates.shape[0] >= 4 \
        else np.zeros(3)
    conv_bar = conv[:4].mean(axis=0) if conv.ndim == 2 and conv.shape[0] >= 4 \
        else np.full(3, 0.45)
    attempts = rng.poisson(
        np.clip(new_minutes[:, None] * rate_bar[None, :] * pace[:, None],
                0.0, 200.0))
    makes = rng.binomial(attempts, np.clip(conv_bar[None, :], 0.01, 0.99))
    count_params = profile.get("countParameters") or {}
    count_draws = {}
    for stat in ("oreb", "dreb", "ast", "stl", "blk", "tov"):
        if stat in count_params:
            shape, rate_param = count_params[stat]
            shape_arr = np.asarray(shape, dtype=float)
            rate_arr = np.asarray(rate_param, dtype=float)
            if shape_arr.ndim == 0 and rate_arr.ndim == 0:
                stat_rate = rng.gamma(
                    max(0.05, float(shape_arr)),
                    1.0 / max(1e-9, float(rate_arr)), size=len(m))
                count_draws[stat] = rng.poisson(
                    np.clip(new_minutes * stat_rate * pace, 0.0, 200.0))
            elif shape_arr.ndim == 1 and shape_arr.shape[0] == 5:
                # make_profile may expose per-quarter Gamma parameters when
                # verified periodCounts are available (diagnostic origins).
                exposure = np.zeros((len(m), 5), dtype=float)
                exposure[:, :4] = (np.minimum(new_minutes, 48.0) / 4.0)[:, None]
                exposure[:, 4] = np.maximum(new_minutes - 48.0, 0.0)
                if rate_arr.ndim == 0:
                    rate_arr = np.full(5, float(rate_arr))
                if rate_arr.ndim == 1 and rate_arr.shape[0] == 5:
                    shape_b = np.broadcast_to(np.maximum(shape_arr, 0.05),
                                              (len(m), 5))
                    rate_b = np.broadcast_to(np.maximum(rate_arr, 1e-9),
                                             (len(m), 5))
                    stat_rate = rng.gamma(shape_b, 1.0 / rate_b)
                    count_draws[stat] = rng.poisson(
                        np.clip(exposure * stat_rate * pace[:, None],
                                0.0, 200.0)).sum(axis=1)
                else:
                    mean_shape = max(0.05, float(np.mean(shape_arr)))
                    mean_rate = max(1e-9, float(np.mean(rate_arr)))
                    stat_rate = rng.gamma(mean_shape, 1.0 / mean_rate, size=len(m))
                    count_draws[stat] = rng.poisson(
                        np.clip(new_minutes * stat_rate * pace, 0.0, 200.0))
            else:
                mean_shape = max(0.05, float(np.mean(shape_arr)))
                mean_rate = max(1e-9, float(np.mean(rate_arr)))
                stat_rate = rng.gamma(mean_shape, 1.0 / mean_rate, size=len(m))
                count_draws[stat] = rng.poisson(
                    np.clip(new_minutes * stat_rate * pace, 0.0, 200.0))
        else:
            count_draws[stat] = None
    lines = []
    for i, base in enumerate(base_lines):
        line = dict(base)
        old_minutes = float(base.get("min", 0) or 0)
        if old_minutes <= 0:
            old_minutes = float(m[i]) if i < len(m) else 1.0
        ratio = float(new_minutes[i]) / max(old_minutes, 1e-9)
        scaled = _scale_line_counts(line, ratio,
                                    np.random.default_rng([int(seed), DISPERSION_SEED, i, 17]))
        twos, threes, free = map(int, attempts[i])
        two_m, three_m, free_m = map(int, makes[i])
        line.update(
            min=round(float(new_minutes[i]), 3),
            fga=twos + threes, fg3a=threes, fta=free,
            fgm=two_m + three_m, fg3m=three_m, ftm=free_m,
            pts=2 * two_m + 3 * three_m + free_m,
        )
        for stat in ("oreb", "dreb", "ast", "stl", "blk", "tov"):
            if count_draws[stat] is not None:
                line[stat] = int(count_draws[stat][i])
            else:
                line[stat] = int(scaled.get(stat, 0))
        for stat in ("pf", "tf", "ff"):
            line[stat] = int(scaled.get(stat, line.get(stat, 0) or 0))
        lines.append(line)
    scores = fast_score_lines(lines, PRIMARY_WEIGHTS)
    return lines, new_minutes, scores


def dispersion_scale_metrics(base_minutes, actual_minutes, base_scores,
                             actual_scores, weights, *, dispersion, profile,
                             seed, base_lines=None):
    """Evaluate one dispersion factor for development tuning."""
    if base_lines is None:
        # Only minutes are transformed; scores fall back to a cheap scaling
        # based on minutes is NOT used by the tuning script.
        raise ValueError("base_lines are required to score the dispersion arm")
    lines, minutes, scores = dispersion_lines(
        base_lines, base_minutes, profile, dispersion, seed=seed)
    return lines, minutes, scores


__all__ = [
    "ARMS", "BLOCKS", "BLOCK_NAMES", "BOOTSTRAP_REPLICATES",
    "BOOTSTRAP_SEED", "CANDIDATE_ARMS", "COMMON_ARM_CONFIG", "DISPERSION_GRID",
    "DRAW_COUNT", "EVAL_VERSION", "HMM_ARMS", "LEGACY_EVAL_VERSION",
    "LEGACY_PRIOR_UPDATE_RULE", "OPPORTUNITY_STATS",
    "POOLED_TUNING", "PRIMARY_LEAGUE", "PRIMARY_WEIGHTS", "RECENT_TUNING",
    "PRIOR_UPDATE_RULES", "PRIOR_UPDATE_RULE", "THRESHOLDS", "WARMUP_END",
    "WARMUP_START",
    "assign_case_cohort", "build_pooled_profile", "build_recent_profile",
    "dispersion_lines", "fast_score_lines", "final_rows_by_player",
    "fit_prior_pool", "fit_rookie_pool", "load_bios", "opportunity_summary",
    "resolve_prior_update_rule", "run_hmm_common", "season_year",
    "sha256_file", "simulate_profile",
]
