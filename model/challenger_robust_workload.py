"""Part II.2: fast workload state with a robust change trigger.

This module is an evaluation-only challenger for the Part II.2 task in
``plan/tasks.md``.  It compares the frozen Task 2 ``recent_workload`` arm with
a robust online workload update that:

* tracks minutes and per-minute opportunities in separate channels;
* isolates overtime minutes from the minutes channel (regulation minutes drive
  the state and the trigger; expected overtime is a slowly estimated allowance);
* standardises one-step residuals by a pooled scale fitted on an earlier
  chronological development fold;
* clips each update's influence (winsorised residual) before it enters the
  state;
* requires repeated same-direction evidence before switching that channel to
  a fast forgetting half-life;
* keeps the slow exposure-weighted shooting-conversion update identical in
  both arms;
* uses actual minutes as rate exposure, treats verified zero attempts as zero
  opportunity events, and leaves a channel untouched when its raw counts are
  missing; and
* runs through the same ``model.online_role_eval.simulate_profile`` simulator
  as the control, with the same 320 draws, weights and case seed.

The base control can be used in either of two forms:

* ``recent_workload`` -- the retained Task 2 predictions (320 aligned draws,
  same case seed), loaded through ``model.prospective_eval.Envelope``; or
* ``recent_workload_rebuilt`` -- the same ``recent_workload`` profile rebuilt
  through the origin-known history pipeline used here and simulated in the
  same process/simulator.  With clearing disabled (huge clip/persistence and
  ``slowHalfLifeDays == minutesHalfLifeDays == rateHalfLifeDays``) the robust
  state reduces exactly to the recent-workload profile; see
  ``tests/test_challenger_robust_workload.py``.

Nothing here changes serving defaults or writes data.  All source reads are
read-only.  Fitted parameters are frozen in
``implementation/prospective-2027/part-2-task-2/robust-params.json``.
"""
from __future__ import annotations

import copy
import gzip
import json
import math
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import form, online_role_eval as oe, revision_store
from .replay_origin import known_date_bound

ROOT = Path(__file__).resolve().parents[1]
ROBUST_VERSION = "robust-workload-update-1"
FIT_SCHEMA_VERSION = "robust-workload-fit-1"
EPISODE_SCHEMA_VERSION = "robust-workload-episode-export-1"

ARM_ROBUST = "robust_workload"
ARM_BASE_REBUILT = "recent_workload_rebuilt"
ARM_CONTROL = "recent_workload"

PRIMARY_WEIGHTS = dict(oe.PRIMARY_WEIGHTS)
DRAW_COUNT = int(oe.DRAW_COUNT)
OPPORTUNITY_FT_WEIGHT = 0.44
#: Per-minute opportunity rate channels tracked separately.
RATE_STATS = ("fga2", "fga3", "fta", "ast", "oreb", "dreb", "stl", "blk", "tov")
#: Channels that feed the count (Gamma-Poisson) parameters.
COUNT_STATS = ("oreb", "dreb", "ast", "stl", "blk", "tov")
#: Weight of each rate in the fit/accuracy opportunity score
#: ``fga + 0.44 * fta + ast`` (same definition as the Part I.2 episode grade).
OPPORTUNITY_RATE_WEIGHTS = {
    "fga2": 1.0, "fga3": 1.0, "fta": OPPORTUNITY_FT_WEIGHT, "ast": 1.0,
}
REQUIRED_FIELDS = {
    "fga2": ("fga", "fg3a"),
    "fga3": ("fg3a",),
    "fta": ("fta",),
    "ast": ("ast",),
    "oreb": ("oreb",),
    "dreb": ("dreb",),
    "stl": ("stl",),
    "blk": ("blk",),
    "tov": ("tov",),
}
DEFAULT_PARAMS_PATH = (
    ROOT / "implementation/prospective-2027/part-2-task-2/robust-params.json"
)
DEFAULT_DB = ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"

#: Frozen Task 2 ``recent_workload`` tuning (``tuning.json`` -> ``recent``).
DEFAULT_BASE_PARAMS = {
    "conversionHalfLifeDays": 120,
    "conversionPriorAttempts": 50,
    "longRunConversionPriorAttempts": 50.0,
    "longRunHalfLifeDays": 365.0,
    "longRunMinutesPriorGames": 4.0,
    "longRunRatePriorMinutes": 120.0,
    "minutesHalfLifeDays": 14,
    "minutesPriorGames": 1,
    "rateHalfLifeDays": 45,
    "ratePriorMinutes": 120,
    "sigmaS0": 5,
    "sigmaS1": 10,
}
#: Built-in defaults, overwritten by the frozen fit.  Values are only sane
#: fallbacks for fixtures/unit tests that do not pass an explicit fit.
DEFAULT_ROBUST_PARAMS = {
    "clip": 1.0,
    "persistence": 2,
    "fastHalfLifeDays": 7,
    "slowHalfLifeDays": 14,
    "evidenceThreshold": 1.0,
    "minRateEvidenceMinutes": 4.0,
    "otPriorMean": 0.6,
    "scales": {
        "minutes": 7.5,
        "rates": {
            "fga2": 0.11, "fga3": 0.09, "fta": 0.08, "ast": 0.09,
            "oreb": 0.06, "dreb": 0.09, "stl": 0.05, "blk": 0.04,
            "tov": 0.07,
        },
    },
}
#: Fit grid.  ``persistence >= 2`` enforces the task requirement that a fast
#: forgetting rate needs *repeated* same-direction evidence, never one game.
FIT_GRID = {
    "clip": (0.75, 1.0, 1.5),
    "persistence": (2, 3, 4),
    "fastHalfLifeDays": (4, 7, 10),
    "slowHalfLifeDays": (14, 28),
    "evidenceThreshold": (1.0, 1.5),
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _date(value: Any) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def _parse_dt(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _iso(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    if not text:
        return ""
    parsed = _parse_dt(text)
    return parsed.astimezone(timezone.utc).isoformat() if parsed else text


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _clip(value: float, limit: float) -> float:
    if value > limit:
        return limit
    if value < -limit:
        return -limit
    return value


def _played_rows(rows: Iterable[Mapping[str, Any]], target_day: Any) -> list[dict]:
    """Origin-known played rows (``min > 0``) strictly before ``target_day``."""
    return oe._played_rows(list(rows or []), _date(target_day))


def minutes_parts(row: Mapping[str, Any], total_min: float) -> tuple[float, float | None, bool]:
    """Return ``(regulation_minutes, overtime_minutes, ot_verified)``.

    Quarter cells are the reconciled per-period exposure recorded in the
    appearance body (``quarter[:4]`` regulation, ``quarter[4:]`` overtime).
    When the quarter cells are absent or carry an explicit non-verified
    ``periodEvidence.quarter.status`` the row is flagged ``ot_verified=False``:
    the minutes channel uses the total minutes at the slow forgetting rate
    only and the row cannot trigger a fast shift.
    """
    quarters = row.get("quarter")
    evidence = row.get("periodEvidence")
    if isinstance(evidence, Mapping):
        qstatus = evidence.get("quarter")
        if isinstance(qstatus, Mapping):
            status = str(qstatus.get("status") or "").strip().casefold()
            if status and status != "verified":
                return float(total_min), None, False
    if not isinstance(quarters, (list, tuple)) or len(quarters) < 4:
        return float(total_min), None, False
    seconds: list[float] = []
    for cell in quarters:
        if not isinstance(cell, Mapping):
            return float(total_min), None, False
        try:
            seconds.append(max(0.0, float(cell.get("seconds", 0) or 0)))
        except (TypeError, ValueError):
            return float(total_min), None, False
    reg = sum(seconds[:4]) / 60.0
    if reg <= 0:
        return float(total_min), None, False
    ot = sum(seconds[4:]) / 60.0
    return reg, ot, True


def stat_observation(row: Mapping[str, Any], stat: str) -> float | None:
    """Verified count for ``stat`` or ``None`` when a required raw field is missing.

    A present raw field with value ``0`` is a verified zero attempt and returns
    ``0.0``; only a missing/``None``/non-finite field makes the observation
    missing.  ``fga2 = max(0, fga - fg3a)`` and ``fga3 = fg3a`` mirror
    ``model.form._counts``.
    """
    values: dict[str, float] = {}
    for field in REQUIRED_FIELDS[stat]:
        value = _num(row.get(field))
        if value is None:
            return None
        values[field] = max(0.0, value)
    if stat == "fga2":
        return max(0.0, values["fga"] - values["fg3a"])
    if stat == "fga3":
        return values["fg3a"]
    if stat == "fta":
        return values["fta"]
    return values[stat]


def _rate_of(values: Mapping[float, float] | None) -> dict[str, float]:
    return {key: float(value) for key, value in (values or {}).items()}


def normalize_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Fill missing parameter fields from the module defaults."""
    if params is None:
        return {
            "base": dict(DEFAULT_BASE_PARAMS),
            "robust": copy.deepcopy(DEFAULT_ROBUST_PARAMS),
        }
    normalized = copy.deepcopy(dict(params))
    normalized.pop("fit", None)
    base = dict(DEFAULT_BASE_PARAMS)
    base.update(normalized.get("base") or {})
    robust = copy.deepcopy(DEFAULT_ROBUST_PARAMS)
    supplied = normalized.get("robust") or {}
    scales = copy.deepcopy(DEFAULT_ROBUST_PARAMS["scales"])
    supplied_scales = supplied.get("scales") or {}
    if "minutes" in supplied_scales:
        scales["minutes"] = float(supplied_scales["minutes"])
    rates = dict(scales["rates"])
    for key, value in (supplied_scales.get("rates") or {}).items():
        rates[str(key)] = float(value)
    scales["rates"] = rates
    robust.update({key: value for key, value in supplied.items() if key != "scales"})
    robust["scales"] = scales
    normalized["base"] = base
    normalized["robust"] = robust
    return normalized


def load_params(path: str | Path | None = None) -> dict[str, Any]:
    """Load the frozen fitted parameters (or the in-module defaults)."""
    target = Path(path) if path is not None else DEFAULT_PARAMS_PATH
    if not target.exists():
        if path is not None:
            raise FileNotFoundError(f"robust params not found: {target}")
        return normalize_params(None)
    payload = json.loads(target.read_text(encoding="utf-8"))
    return normalize_params(payload)


# ---------------------------------------------------------------------------
# Shared slow baseline (mirrors ``online_role_eval.build_recent_profile``)
# ---------------------------------------------------------------------------

def _baseline(rows_used: Sequence[Mapping[str, Any]], target_day: date, team: Any,
              prior_pool: Mapping[str, Any] | None,
              params: Mapping[str, Any]) -> dict[str, Any]:
    """Slow long-run baseline shared by both arms.

    Mirrors the long-run shrinkage and shooting-conversion formulas of
    ``online_role_eval.build_recent_profile`` so the robust arm differs only in
    how the recent level and per-minute opportunity rates are updated.
    """
    base = params["base"]
    priors = (prior_pool or {}).get("priors") or {}
    pools = (prior_pool or {}).get("pools") or {}
    league_info = pools.get(None) or {}
    league_rates = (priors.get("league") or {}).get("rates", {})
    league_conv = (priors.get("league") or {}).get("conversion", {})
    league_minutes = float(league_info.get("minutesMean", 22.0))
    pool_rows = list(league_info.get("rows") or [])
    pool_weights = league_info.get("weights")
    h_long = float(base.get("longRunHalfLifeDays", 365.0))
    n_long = float(base.get("longRunMinutesPriorGames", 4.0))
    e_long = float(base.get("longRunRatePriorMinutes", 120.0))
    a_long = float(base.get("longRunConversionPriorAttempts", 50.0))
    h_conv = float(base["conversionHalfLifeDays"])
    a0_conv = float(base["conversionPriorAttempts"])
    minutes = np.array([float(r.get("min", 0) or 0) for r in rows_used], dtype=float)
    long_totals = {key: 0.0 for key in RATE_STATS}
    long_exposure = {key: 0.0 for key in RATE_STATS}
    long_conv_attempts = {"fg2": 0.0, "fg3": 0.0, "ft": 0.0}
    long_conv_makes = {"fg2": 0.0, "fg3": 0.0, "ft": 0.0}
    conv_attempts = {"fg2": 0.0, "fg3": 0.0, "ft": 0.0}
    conv_makes = {"fg2": 0.0, "fg3": 0.0, "ft": 0.0}
    if rows_used:
        w_long = oe._daily_weights(rows_used, target_day, h_long, team)
        w_conv = oe._daily_weights(rows_used, target_day, h_conv, team)
        m_long = float((np.dot(w_long, minutes) + n_long * league_minutes)
                       / (w_long.sum() + n_long))
        long_rate_exposure = float(np.dot(w_long, minutes))
        for i, row in enumerate(rows_used):
            counts = form._counts(row)
            wl = float(w_long[i])
            wc = float(w_conv[i])
            for key in RATE_STATS:
                observed = stat_observation(row, key)
                if observed is None:
                    continue
                long_totals[key] += wl * observed
                long_exposure[key] += wl * float(minutes[i])
            for key, attempt_key in (("fg2", "fga2"), ("fg3", "fga3"), ("ft", "fta")):
                long_conv_attempts[key] += wl * counts[attempt_key]
                long_conv_makes[key] += wl * counts[key + "m"]
                conv_attempts[key] += wc * counts[attempt_key]
                conv_makes[key] += wc * counts[key + "m"]
    else:
        m_long = league_minutes
        long_rate_exposure = 0.0
    long_means: dict[str, float] = {}
    for key in RATE_STATS:
        league_rate = float(league_rates.get(key, 0.0) or 0.0)
        if rows_used:
            long_means[key] = float(
                (long_totals[key] + e_long * league_rate)
                / max(long_exposure[key] + e_long, 1e-9))
        else:
            long_means[key] = max(0.0, league_rate)
    conv_vec: list[float] = []
    for key in ("fg2", "fg3", "ft"):
        league_pct = float(league_conv.get(key, 0.45) or 0.45)
        if rows_used:
            long_pct = float(
                (long_conv_makes[key] + a_long * league_pct)
                / max(long_conv_attempts[key] + a_long, 1e-9))
            value = float(
                (conv_makes[key] + a0_conv * long_pct)
                / max(conv_attempts[key] + a0_conv, 1e-9))
        else:
            value = league_pct
        conv_vec.append(min(0.99, max(0.01, value)))
    return {
        "rowsUsed": len(rows_used),
        "minutes": minutes,
        "mLong": m_long,
        "longMeans": long_means,
        "convVec": conv_vec,
        "poolRows": pool_rows,
        "poolWeights": pool_weights,
        "leagueMinutes": league_minutes,
        "longRateExposure": long_rate_exposure,
        "version": ROBUST_VERSION,
    }


# ---------------------------------------------------------------------------
# Robust channel scan
# ---------------------------------------------------------------------------

def _new_channel(prior: float, scale: float, h_slow: float) -> dict[str, Any]:
    return {
        "prior": float(prior),
        "scale": float(scale),
        "S": 0.0,
        "E": 0.0,
        "run": 0,
        "lastDir": 0,
        "hPrev": float(h_slow),
        "lastDate": None,
        "observed": 0,
        "evidence": 0,
        "fastRows": 0,
        "triggered": False,
    }


def _decay(channel: dict[str, Any], day: date) -> None:
    if channel["lastDate"] is None:
        return
    gap = (day - channel["lastDate"]).days
    if gap > 0:
        decay = 0.5 ** (gap / max(float(channel["hPrev"]), 1e-6))
        channel["S"] *= decay
        channel["E"] *= decay


def _update_trigger(channel: dict[str, Any], direction: int, persistence: int,
                    h_fast: float, h_slow: float) -> bool:
    if direction:
        channel["run"] = channel["run"] + 1 if direction == channel["lastDir"] else 1
        channel["lastDir"] = direction
        channel["evidence"] += 1
    else:
        channel["run"] = 0
        channel["lastDir"] = 0
    fast = channel["run"] >= persistence
    channel["hPrev"] = float(h_fast) if fast else float(h_slow)
    if fast:
        channel["fastRows"] += 1
        channel["triggered"] = True
    return fast


def scan_state(rows_used: Sequence[Mapping[str, Any]], baseline: Mapping[str, Any],
               target_day: Any, team: Any, params: Mapping[str, Any], *,
               stats: Sequence[str] = RATE_STATS,
               collect: dict[str, Any] | None = None) -> dict[str, Any]:
    """Scan origin-known played rows and return the robust workload state.

    The scan is causal in row order: each channel's prediction before a game
    is its decayed state shrunk to the slow long-run prior, the update uses a
    winsorised residual, and the forgetting half-life switches to
    ``fastHalfLifeDays`` only after ``persistence`` consecutive same-direction
    standardised residuals at or beyond ``evidenceThreshold``.
    """
    target_day = _date(target_day)
    robust = params["robust"]
    clip = float(robust["clip"])
    tau = float(robust["evidenceThreshold"])
    persistence = max(1, int(robust["persistence"]))
    h_fast = float(robust["fastHalfLifeDays"])
    h_slow = float(robust["slowHalfLifeDays"])
    min_rate_exp = float(robust.get("minRateEvidenceMinutes", 4.0))
    n_min = float(params["base"]["minutesPriorGames"])
    e0 = float(params["base"]["ratePriorMinutes"])
    scales = robust["scales"]
    scale_min = max(1e-6, float(scales["minutes"]))
    rate_scales = {key: max(1e-6, float(scales["rates"].get(key, 0.05)))
                   for key in stats}
    m_long = float(baseline["mLong"])
    long_means = baseline["longMeans"]
    minutes_channel = _new_channel(prior=m_long, scale=scale_min, h_slow=h_slow)
    rate_channels = {
        key: _new_channel(prior=float(long_means.get(key, 0.0)),
                          scale=rate_scales[key], h_slow=h_slow)
        for key in stats
    }
    if collect is not None:
        collect.setdefault("minutes", [])
        rates = collect.setdefault("rates", {})
        for key in stats:
            rates.setdefault(key, [])
    ot_rows = 0
    ot_unverified = 0
    ot_verified_rows: list[tuple[date, float, float]] = []
    for row in rows_used:
        day = _date(row["date"])
        total_min = float(row.get("min", 0) or 0)
        if total_min <= 0:
            continue
        team_w = float(oe._team_factor(row, team))
        reg, ot, ot_verified = minutes_parts(row, total_min)
        # --- minutes channel (regulation minutes; OT isolated / flagged) ---
        _decay(minutes_channel, day)
        pred = ((minutes_channel["S"] + n_min * m_long)
                / (minutes_channel["E"] + n_min))
        obs = float(reg) if ot_verified else float(total_min)
        residual = obs - pred
        if collect is not None:
            collect["minutes"].append(residual)
        raw_z = residual / scale_min
        z = _clip(raw_z, clip)
        robust_obs = pred + z * scale_min
        if ot_verified and abs(raw_z) >= tau:
            direction = 1 if raw_z > 0 else -1
        else:
            direction = 0
        _update_trigger(minutes_channel, direction, persistence, h_fast, h_slow)
        minutes_channel["S"] += team_w * robust_obs
        minutes_channel["E"] += team_w
        minutes_channel["observed"] += 1
        minutes_channel["lastDate"] = day
        # --- per-minute opportunity channels (actual minutes as exposure) ---
        exposure = total_min
        w_exp = team_w * exposure
        for key in stats:
            count = stat_observation(row, key)
            if count is None:
                # Missing opportunity: leave that channel untouched (no decay,
                # no update, no evidence, run state preserved).
                continue
            channel = rate_channels[key]
            _decay(channel, day)
            pred_rate = ((channel["S"] + e0 * float(long_means.get(key, 0.0)))
                         / (channel["E"] + e0))
            obs_rate = float(count) / exposure
            raw = obs_rate - pred_rate
            if collect is not None:
                collect["rates"][key].append(raw)
            raw_zr = raw / channel["scale"]
            zr = _clip(raw_zr, clip)
            robust_rate = pred_rate + zr * channel["scale"]
            if exposure >= min_rate_exp and abs(raw_zr) >= tau:
                direction = 1 if raw_zr > 0 else -1
            else:
                direction = 0
            _update_trigger(channel, direction, persistence, h_fast, h_slow)
            channel["S"] += w_exp * robust_rate
            channel["E"] += w_exp
            channel["observed"] += 1
            channel["lastDate"] = day
        # --- overtime allowance (slow; isolated from the minutes trigger) ---
        if ot_verified and ot is not None:
            ot_rows += 1
            ot_verified_rows.append((day, float(ot), team_w))
        else:
            ot_unverified += 1
    # --- final decay to the target day and point forecasts ---
    _decay(minutes_channel, target_day)
    for key in stats:
        _decay(rate_channels[key], target_day)
    m_reg = ((minutes_channel["S"] + n_min * m_long)
             / (minutes_channel["E"] + n_min))
    exposure_eff = float(minutes_channel["E"])
    sigma = math.sqrt(
        float(params["base"]["sigmaS0"]) ** 2
        + float(params["base"]["sigmaS1"]) ** 2
        / max(1.0, exposure_eff + n_min))
    # expected overtime minutes: slow EWMA over verified-OT rows + pooled prior
    ot_prior = float(robust.get("otPriorMean", 0.0))
    h_ot = float(params["base"].get("longRunHalfLifeDays", 365.0))
    n_ot = float(params["base"].get("longRunMinutesPriorGames", 4.0))
    ot_sum = 0.0
    ot_weight = 0.0
    for day, ot_minutes, team_w in ot_verified_rows:
        age = max(0, (target_day - day).days)
        weight = team_w * (0.5 ** (age / max(h_ot, 1e-6)))
        ot_sum += weight * ot_minutes
        ot_weight += weight
    ot_hat = (ot_sum + n_ot * ot_prior) / max(ot_weight + n_ot, 1e-9)
    m_hat = m_reg + ot_hat
    rates = {
        key: max(0.0, float((rate_channels[key]["S"] + e0 * float(long_means.get(key, 0.0)))
                            / (rate_channels[key]["E"] + e0)))
        for key in stats
    }
    triggers = {
        "minutes": {
            "mode": "fast" if minutes_channel["run"] >= persistence else "slow",
            "run": minutes_channel["run"], "evidenceGames": minutes_channel["evidence"],
            "fastRows": minutes_channel["fastRows"],
            "triggered": bool(minutes_channel["triggered"]),
            "hPrev": float(minutes_channel["hPrev"]),
        },
        "rates": {
            key: {
                "mode": "fast" if rate_channels[key]["run"] >= persistence else "slow",
                "run": rate_channels[key]["run"],
                "evidenceGames": rate_channels[key]["evidence"],
                "fastRows": rate_channels[key]["fastRows"],
                "triggered": bool(rate_channels[key]["triggered"]),
                "hPrev": float(rate_channels[key]["hPrev"]),
            }
            for key in stats
        },
    }
    return {
        "version": ROBUST_VERSION,
        "rowsUsed": len(rows_used),
        "mRegHat": float(m_reg),
        "otHat": float(ot_hat),
        "mHat": float(m_hat),
        "sigma": float(sigma),
        "exposureWeight": exposure_eff,
        "minutesState": {
            "S": float(minutes_channel["S"]),
            "W": float(minutes_channel["E"]),
            "prior": m_long,
            "nPrior": n_min,
        },
        "rates": rates,
        "rateExposures": {key: float(rate_channels[key]["E"]) for key in stats},
        "rateStates": {
            key: {"S": float(rate_channels[key]["S"]),
                  "E": float(rate_channels[key]["E"]),
                  "prior": float(long_means.get(key, 0.0))}
            for key in stats
        },
        "conversion": list(baseline["convVec"]),
        "longMeans": {key: float(long_means.get(key, 0.0)) for key in RATE_STATS},
        "triggers": triggers,
        "ot": {
            "verifiedRows": ot_rows,
            "unverifiedRows": ot_unverified,
            "priorMean": ot_prior,
        },
    }


# ---------------------------------------------------------------------------
# Profile builders and simulator adapter
# ---------------------------------------------------------------------------

def build_robust_profile(rows: Iterable[Mapping[str, Any]], target_day: Any,
                         team: Any, prior_pool: Mapping[str, Any] | None,
                         params: Mapping[str, Any] | None = None, *,
                         arm_label: str = ARM_ROBUST,
                         stats: Sequence[str] = RATE_STATS) -> dict[str, Any] | None:
    """Build the simulator profile for the robust workload arm.

    ``rows`` must already be origin-known for the forecast origin; the function
    only uses played rows strictly before ``target_day``.  The returned dict is
    consumed by ``online_role_eval.simulate_profile`` exactly like the
    ``recent_workload`` profile.
    """
    params = normalize_params(params)
    target_day = _date(target_day)
    rows_used = _played_rows(rows, target_day)
    baseline = _baseline(rows_used, target_day, team, prior_pool, params)
    templates = oe._templates(rows_used, baseline["poolRows"])
    if not templates:
        return None
    state = scan_state(rows_used, baseline, target_day, team, params, stats=stats)
    count_params: dict[str, tuple[float, float]] = {}
    e0 = float(params["base"]["ratePriorMinutes"])
    long_means = baseline["longMeans"]
    for stat in COUNT_STATS:
        if stat not in state["rateStates"]:
            continue
        channel = state["rateStates"][stat]
        shape = float(channel["S"] + e0 * float(long_means.get(stat, 0.0)))
        beta = float(channel["E"] + e0)
        count_params[stat] = (max(1e-6, shape), max(1e-6, beta))
    rate_vec = [max(0.0, float(state["rates"][key]))
                for key in ("fga2", "fga3", "fta")]
    metadata = {
        "version": ROBUST_VERSION,
        "arm": arm_label,
        "priorSource": "robust_recent_long_run",
        "returnCase": False,
        "rowsUsed": state["rowsUsed"],
        "asOf": target_day.isoformat(),
        "targetDate": target_day.isoformat(),
        "mHat": round(state["mHat"], 4),
        "mRegHat": round(state["mRegHat"], 4),
        "otHat": round(state["otHat"], 4),
        "sigma": round(state["sigma"], 4),
        "minutesHalfLifeDays": float(params["robust"]["slowHalfLifeDays"]),
        "fastHalfLifeDays": float(params["robust"]["fastHalfLifeDays"]),
        "clip": float(params["robust"]["clip"]),
        "persistence": int(params["robust"]["persistence"]),
        "evidenceThreshold": float(params["robust"]["evidenceThreshold"]),
        "rateHalfLifeDays": float(params["robust"]["slowHalfLifeDays"]),
        "conversionHalfLifeDays": float(params["base"]["conversionHalfLifeDays"]),
        "priorMinutesMean": round(float(baseline["mLong"]), 4),
        "exposureWeight": round(float(state["exposureWeight"]), 4),
        "triggers": {
            "minutes": state["triggers"]["minutes"],
            "rateFast": sorted(key for key, item in state["triggers"]["rates"].items()
                               if item["triggered"]),
        },
        "ot": state["ot"],
    }
    return oe._base_profile(
        rows_used, baseline["poolRows"], baseline["poolWeights"], templates,
        target_day=target_day, team=team, m_hat=float(state["mHat"]),
        sigma=float(state["sigma"]), rate_vec=rate_vec,
        conv_vec=list(baseline["convVec"]), count_params=count_params,
        count_games={"n": len(rows_used)}, metadata=metadata, sampling="quarter")


def build_base_profile(rows: Iterable[Mapping[str, Any]], target_day: Any,
                       team: Any, prior_pool: Mapping[str, Any] | None,
                       params: Mapping[str, Any] | None = None, *,
                       arm_label: str = ARM_BASE_REBUILT) -> dict[str, Any] | None:
    """Rebuild the frozen ``recent_workload`` profile for the same-simulator control."""
    params = normalize_params(params)
    return oe.build_recent_profile(
        list(rows or []), _date(target_day), team, prior_pool,
        dict(params["base"]), arm_label=arm_label)


def forecast_profile(profile: Mapping[str, Any] | None, *, player_id: Any, team: Any,
                     game: Mapping[str, Any], seed: int,
                     n: int = DRAW_COUNT) -> dict[str, Any]:
    """Run a workload profile through the shared simulator and summarise draws."""
    if profile is None:
        return {
            "present": False, "usable": False, "status": "unavailable",
            "forecastBasis": "unavailable", "reason": "NO_PROFILE",
            "fpts": None, "minutes": None, "lines": [],
            "minutesMedian": None, "meanOpportunity": None,
            "opportunitySummary": {},
        }
    result = oe.simulate_profile(
        profile, player_id=str(player_id), team=team,
        game={"gameId": str(game.get("gameId")), "targetDate": str(game.get("targetDate"))[:10]},
        weights=PRIMARY_WEIGHTS, seed=int(seed), n=int(n))
    lines = (result.get("_research") or {}).get("lines") or []
    basis = str(result.get("forecastBasis") or "unknown")
    reason = ",".join(str(code) for code in (result.get("reasonCodes") or []))[:80]
    present = False
    score = minutes = None
    if basis == "assumes_playing":
        score = np.asarray(result.get("_draws") or [], dtype=float)
        minutes = np.asarray(result.get("_minutesDraws") or [], dtype=float)
        if score.shape == (int(n),) and minutes.shape == (int(n),):
            present = bool(np.all(np.isfinite(score)) and np.all(np.isfinite(minutes)))
        if not present:
            reason = "NONFINITE_OR_SHORT_DRAWS"
    usable = present
    summary = oe.opportunity_summary(lines) if present else {}
    mean_opportunity = None
    if summary:
        mean_opportunity = float(
            summary.get("fgaMean", 0.0)
            + OPPORTUNITY_FT_WEIGHT * summary.get("ftaMean", 0.0)
            + summary.get("astMean", 0.0))
    return {
        "present": present,
        "usable": usable,
        "status": "usable" if usable else "unavailable",
        "forecastBasis": basis if present else "unavailable",
        "reason": "" if usable else (reason or "UNAVAILABLE"),
        "fpts": score if present else None,
        "minutes": minutes if present else None,
        "lines": lines if present else [],
        "minutesMedian": float(np.median(minutes)) if present else None,
        "meanOpportunity": mean_opportunity,
        "opportunitySummary": summary,
    }


def forecast_case(case: Mapping[str, Any], rows: Iterable[Mapping[str, Any]],
                  prior_pool: Mapping[str, Any] | None,
                  params: Mapping[str, Any] | None = None, *,
                  arm: str = ARM_ROBUST, seed: int | None = None,
                  n: int = DRAW_COUNT) -> dict[str, Any]:
    """Convenience one-case adapter used by the diagnostic runner and II.3."""
    params = normalize_params(params)
    target_day = str(case.get("targetDate"))[:10]
    team = case.get("team")
    if arm == ARM_ROBUST:
        profile = build_robust_profile(rows, target_day, team, prior_pool, params)
    elif arm == ARM_BASE_REBUILT:
        profile = build_base_profile(rows, target_day, team, prior_pool, params)
    else:
        raise ValueError(f"unsupported arm: {arm}")
    return forecast_profile(
        profile, player_id=case.get("playerId"), team=team,
        game={"gameId": case.get("gameId"), "targetDate": target_day},
        seed=int(case.get("seed") if seed is None else seed), n=n)


def episode_forecast_row(case: Mapping[str, Any], arm: str,
                         forecast: Mapping[str, Any]) -> dict[str, Any]:
    """Export one forecast row in the ``model.episode_grade`` input format."""
    origin = str(case.get("origin") or "")
    origin_day = origin[:10]
    return {
        "caseId": str(case.get("caseId") or ""),
        "arm": str(arm),
        "playerId": str(case.get("playerId") or ""),
        "targetDate": str(case.get("targetDate"))[:10],
        "origin": origin,
        "originDate": origin_day,
        "leadOffsetDays": int(case.get("leadOffsetDays", 1)),
        "block": str(case.get("block") or ""),
        "season": str(case.get("season") or ""),
        "roleForecastIndex": case.get("roleForecastIndex"),
        "usable": bool(forecast.get("usable")),
        "present": bool(forecast.get("present")),
        "status": forecast.get("status", "unavailable"),
        "forecastBasis": forecast.get("forecastBasis", "unavailable"),
        "minutesMedian": forecast.get("minutesMedian"),
        "meanOpportunity": forecast.get("meanOpportunity"),
    }


# ---------------------------------------------------------------------------
# Origin-known history loader (read-only SQLite; mirrors EvidenceIndex)
# ---------------------------------------------------------------------------

def _rows_sqlite(conn: sqlite3.Connection, table: str, players: Sequence[str],
                 chunk: int = 400) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    for start in range(0, len(players), chunk):
        part = list(players[start:start + chunk])
        placeholders = ",".join("?" for _ in part)
        sql = {"appearances": "SELECT game,player,date,body,known_from FROM appearances",
               "appearance_revisions": "SELECT game,player,date,known_from,known_until,body FROM appearance_revisions"}[table]
        rows.extend(conn.execute(f"{sql} WHERE player IN ({placeholders})", part).fetchall())
    return rows


def load_origin_histories(db_path: str | Path,
                          origin_players: Mapping[str, Iterable[str]], *,
                          verify: bool = True) -> dict[str, dict[str, list[dict]]]:
    """Load origin-known player histories for ``{origin: player_ids}``.

    Selection mirrors ``replay_origin.EvidenceIndex.evidence(policy="strict")``
    for appearances: rows dated strictly before the strict noon-UTC known-date
    bound; per (game, player) the as-of eligible revision
    (``known_from <= origin`` and not expired, legacy blank ``known_from``
    known from the beginning) with the latest version rank; current
    ``appearances`` rows only when eligible.  No outcome table is read.
    """
    db_path = Path(db_path)
    conn = sqlite3.connect("file:" + str(db_path.resolve()) + "?mode=ro&immutable=1", uri=True)
    conn.execute("PRAGMA query_only = ON")
    try:
        all_players = sorted({str(pid) for players in origin_players.values()
                              for pid in players})
        current_rows = _rows_sqlite(conn, "appearances", all_players)
        revision_rows = _rows_sqlite(conn, "appearance_revisions", all_players)
    finally:
        conn.close()
    records: dict[str, list[dict[str, Any]]] = {}
    for game, player, date_text, body, known_from in current_rows:
        try:
            row = revision_store.unpack(body)
        except Exception:  # noqa: BLE001 - corrupt body rows are skipped
            continue
        player = str(row.get("player", player))
        row["player"] = player
        row["game"] = str(row.get("game", game))
        row["date"] = str(row.get("date", date_text))[:10]
        records.setdefault(player, []).append({
            "game": str(game), "player": player, "date": str(date_text)[:10],
            "row": row, "knownFrom": _parse_dt(known_from), "knownUntil": None,
            "current": True, "bodySha256": revision_store.body_digest(body),
        })
    for game, player, date_text, known_from, known_until, body in revision_rows:
        try:
            row = revision_store.unpack(body)
        except Exception:  # noqa: BLE001
            continue
        player = str(row.get("player", player))
        row["player"] = player
        row["game"] = str(row.get("game", game))
        row["date"] = str(row.get("date", date_text))[:10]
        records.setdefault(player, []).append({
            "game": str(game), "player": player, "date": str(date_text)[:10],
            "row": row, "knownFrom": _parse_dt(known_from),
            "knownUntil": _parse_dt(known_until), "current": False,
            "bodySha256": revision_store.body_digest(body),
        })
    for player_records in records.values():
        player_records.sort(key=lambda rec: (rec["date"], rec["game"],
                                             rec["current"],
                                             "" if rec["knownFrom"] is None
                                             else rec["knownFrom"].isoformat()))
    out: dict[str, dict[str, list[dict]]] = {}
    stats = {"originPlayerPairs": 0, "rowsSelected": 0, "futureKnownExcluded": 0,
             "missingPlayers": 0}
    for origin, players in origin_players.items():
        origin_iso = _iso(origin)
        origin_dt = _parse_dt(origin_iso)
        bound = known_date_bound(origin_iso, None, policy="strict")
        player_map: dict[str, list[dict]] = {}
        for player in sorted({str(pid) for pid in players}):
            stats["originPlayerPairs"] += 1
            player_records = records.get(player)
            if not player_records:
                stats["missingPlayers"] += 1
                continue
            frame: dict[tuple[str, str], list[dict]] = {}
            for record in player_records:
                if record["date"] >= bound:
                    continue
                if not revision_store.version_eligible(record, origin_dt):
                    stats["futureKnownExcluded"] += 1
                    continue
                frame.setdefault((record["game"], record["date"]), []).append(record)
            chosen_rows: list[dict] = []
            for (game, _day), candidates in frame.items():
                chosen = revision_store.select_version(candidates, origin_dt)
                if chosen is None:
                    continue
                row = dict(chosen["row"])
                row["player"] = player
                row["game"] = str(game)
                row["_known_from"] = (chosen["knownFrom"].isoformat()
                                      if chosen["knownFrom"] is not None else None)
                row["_known_until"] = (chosen["knownUntil"].isoformat()
                                       if chosen["knownUntil"] is not None else None)
                row["_revision_id"] = revision_store.revision_identity(
                    revision_store.APPEARANCE, chosen["game"], chosen["player"],
                    "" if chosen["knownFrom"] is None else chosen["knownFrom"].isoformat(),
                    chosen.get("bodySha256") or chosen.get("digest"))
                row["_current"] = bool(chosen["current"])
                chosen_rows.append(row)
            chosen_rows.sort(key=lambda r: (str(r.get("date", "")), str(r.get("game", ""))))
            player_map[player] = chosen_rows
            stats["rowsSelected"] += len(chosen_rows)
        out[origin_iso] = player_map
    if verify:
        for origin_iso, player_map in out.items():
            origin_dt = _parse_dt(origin_iso)
            bound = known_date_bound(origin_iso, None, policy="strict")
            for player, rows in player_map.items():
                seen: set[str] = set()
                for row in rows:
                    day = str(row.get("date", ""))[:10]
                    if day >= bound:
                        raise AssertionError(
                            f"look-ahead: {player} row {row.get('game')} date {day} "
                            f">= bound {bound} at origin {origin_iso}")
                    game = str(row.get("game", ""))
                    if game in seen:
                        raise AssertionError(f"duplicate game row {game} for {player}")
                    seen.add(game)
                    known = row.get("_known_from")
                    if known:
                        parsed = _parse_dt(known)
                        if parsed is not None and parsed > origin_dt:
                            raise AssertionError(
                                f"look-ahead: {player} row {game} known_from {known} "
                                f"after origin {origin_iso}")
    out_stats = dict(stats)
    out_stats["origins"] = len(out)
    out_stats["players"] = len({pid for players in origin_players.values() for pid in players})
    return out, out_stats


# ---------------------------------------------------------------------------
# Streaming tracker: duplicate/correction/late-final audits
# ---------------------------------------------------------------------------

_TRACK_FIELDS = ("date", "game", "min", "team", "fga", "fgm", "fg3a", "fg3m",
                 "fta", "ftm", "ast", "oreb", "dreb", "stl", "blk", "tov",
                 "pts", "pf", "tf", "ff", "starter")


def _body_signature(row: Mapping[str, Any]) -> tuple:
    values: list[Any] = []
    for field in _TRACK_FIELDS:
        value = row.get(field)
        if field == "date":
            values.append(str(value)[:10] if value is not None else None)
        elif field in ("game", "team"):
            values.append(None if value is None else str(value))
        elif field == "starter":
            values.append(row.get(field))
        else:
            values.append(_num(value))
    quarters = row.get("quarter")
    if isinstance(quarters, (list, tuple)):
        values.append(tuple(round(float(cell.get("seconds", 0) or 0), 4)
                            if isinstance(cell, Mapping) else None
                            for cell in quarters))
    else:
        values.append(None)
    return tuple(values)


class WorkloadTracker:
    """Stateful origin-known workload tracker for streaming/correction audits.

    The tracker holds the immutable body of every delivered final keyed by
    ``(game, player)``.  A repeated identical final is a no-op; a late final
    (``known_from`` after an earlier origin) is invisible to a forecast issued
    at that earlier origin; a corrected final replaces the body, so the next
    forecast equals a prefix rebuild from the corrected history.
    """

    def __init__(self, prior_pool: Mapping[str, Any] | None = None,
                 params: Mapping[str, Any] | None = None):
        self.prior_pool = prior_pool
        self.params = normalize_params(params)
        #: ``(game, player) -> [revision payloads]`` in delivery order.  Each
        #: revision keeps its own ``known_from`` so a late correction does not
        #: erase the revision that was eligible at an earlier origin.
        self.rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.history: list[dict[str, Any]] = []

    def add_final(self, row: Mapping[str, Any]) -> str:
        payload = copy.deepcopy(dict(row))
        game = str(payload.get("game") or payload.get("gameId") or "")
        player = str(payload.get("player") or payload.get("playerId") or "")
        if not game or not player:
            raise ValueError("tracker rows need game and player identities")
        payload["game"] = game
        payload["player"] = player
        payload["date"] = str(payload.get("date"))[:10]
        key = (game, player)
        revisions = self.rows.setdefault(key, [])
        signature = _body_signature(payload)
        if not revisions:
            revisions.append(payload)
            self.history.append({"action": "inserted", "game": game, "player": player})
            return "inserted"
        latest = revisions[-1]
        if _body_signature(latest) == signature:
            # Identical replay of the latest final: idempotent.
            if payload.get("known_from") not in (None, "") and \
                    latest.get("known_from") != payload.get("known_from"):
                # Same body delivered again at a later time: keep the earlier
                # known_from so the effective revision time does not move.
                self.history.append({"action": "unchanged", "game": game, "player": player})
                return "unchanged"
            self.history.append({"action": "unchanged", "game": game, "player": player})
            return "unchanged"
        if payload.get("known_from") in (None, "") and latest.get("known_from"):
            payload["known_from"] = latest["known_from"]
        revisions.append(payload)
        self.history.append({"action": "corrected", "game": game, "player": player})
        return "corrected"

    def rows_as_of(self, player: Any, origin: Any,
                   target_day: Any | None = None) -> list[dict[str, Any]]:
        origin_iso = _iso(origin)
        origin_dt = _parse_dt(origin_iso)
        bound = known_date_bound(origin_iso, None, policy="strict")
        if target_day is not None:
            bound = min(bound, _date(target_day).isoformat())
        selected: list[dict[str, Any]] = []
        for (game, _player), revisions in self.rows.items():
            if str(_player) != str(player):
                continue
            eligible: list[tuple[tuple[float, int], dict[str, Any]]] = []
            for position, row in enumerate(revisions):
                known = row.get("known_from")
                parsed = _parse_dt(known) if known not in (None, "") else None
                if parsed is not None and parsed > origin_dt:
                    continue
                rank = (float("-inf") if parsed is None else parsed.timestamp(), position)
                eligible.append((rank, row))
            if not eligible:
                continue
            chosen = max(eligible, key=lambda item: item[0])[1]
            day = str(chosen.get("date", ""))[:10]
            if not day or day >= bound:
                continue
            selected.append(copy.deepcopy(chosen))
        selected.sort(key=lambda r: (str(r.get("date", "")), str(r.get("game", ""))))
        return selected

    def forecast(self, player: Any, team: Any, target_day: Any, origin: Any,
                 prior_pool: Mapping[str, Any] | None = None, *,
                 params: Mapping[str, Any] | None = None,
                 arm: str = ARM_ROBUST, seed: int = 0,
                 n: int = DRAW_COUNT) -> dict[str, Any]:
        pool = self.prior_pool if prior_pool is None else prior_pool
        active = self.params if params is None else normalize_params(params)
        rows = self.rows_as_of(player, origin, target_day)
        if arm == ARM_ROBUST:
            profile = build_robust_profile(rows, target_day, team, pool, active)
        elif arm == ARM_BASE_REBUILT:
            profile = build_base_profile(rows, target_day, team, pool, active)
        else:
            raise ValueError(f"unsupported arm: {arm}")
        game = {"gameId": "", "targetDate": str(target_day)[:10]}
        forecast = forecast_profile(profile, player_id=player, team=team,
                                    game=game, seed=int(seed), n=n)
        forecast["origin"] = _iso(origin)
        forecast["targetDate"] = str(target_day)[:10]
        forecast["rowsUsed"] = len(rows)
        return forecast


# ---------------------------------------------------------------------------
# Chronological parameter fit (development folds only)
# ---------------------------------------------------------------------------

def _prepare_fit_cases(cases: Sequence[Mapping[str, Any]],
                       histories: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
                       outcomes: Mapping[str, Mapping[str, Any]],
                       prior_pool: Mapping[str, Any] | None,
                       base_params: Mapping[str, Any]) -> dict[str, Any]:
    params = {"base": dict(base_params), "robust": copy.deepcopy(DEFAULT_ROBUST_PARAMS)}
    prepared: list[dict[str, Any]] = []
    skipped = {"missingHistory": 0, "nonPlayedOutcome": 0, "missingOpportunity": 0}
    for case in cases:
        origin = _iso(case.get("origin"))
        target_day = str(case.get("targetDate"))[:10]
        player = str(case.get("playerId"))
        rows = (histories.get(origin) or {}).get(player)
        if rows is None:
            skipped["missingHistory"] += 1
            continue
        key = f"{target_day}|{case.get('gameId')}|{player}"
        outcome = outcomes.get(key)
        if not outcome or not outcome.get("playedVerified"):
            skipped["nonPlayedOutcome"] += 1
            continue
        box = outcome.get("boxScore") or {}
        minutes = _num(outcome.get("minutes"))
        fga = _num(box.get("fga"))
        fta = _num(box.get("fta"))
        ast = _num(box.get("ast"))
        if minutes is None or fga is None or fta is None or ast is None:
            skipped["missingOpportunity"] += 1
            continue
        rows_used = _played_rows(rows, target_day)
        baseline = _baseline(rows_used, target_day, case.get("team"), prior_pool, params)
        prepared.append({
            "case": dict(case),
            "origin": origin,
            "targetDay": target_day,
            "team": case.get("team"),
            "rowsUsed": rows_used,
            "baseline": baseline,
            "actualMinutes": float(minutes),
            "actualOpportunity": float(fga + OPPORTUNITY_FT_WEIGHT * fta + ast),
        })
    return {"prepared": prepared, "skipped": skipped}


def _opportunity_prediction(m_hat: float, rates: Mapping[str, float]) -> float:
    total_rate = sum(weight * float(rates.get(key, 0.0))
                     for key, weight in OPPORTUNITY_RATE_WEIGHTS.items())
    return float(m_hat) * total_rate


def _state_objective(prepared: Sequence[Mapping[str, Any]],
                     params: Mapping[str, Any],
                     stats: Sequence[str] = ("fga2", "fga3", "fta", "ast")) -> dict[str, Any]:
    abs_min = 0.0
    abs_opp = 0.0
    count = 0
    for item in prepared:
        state = scan_state(item["rowsUsed"], item["baseline"], item["targetDay"],
                           item["team"], params, stats=stats)
        pred_opp = _opportunity_prediction(state["mHat"], state["rates"])
        abs_min += abs(state["mHat"] - item["actualMinutes"])
        abs_opp += abs(pred_opp - item["actualOpportunity"])
        count += 1
    count = max(1, count)
    return {
        "cases": count,
        "minutesMae": abs_min / count,
        "opportunityMae": abs_opp / count,
        "objective": abs_min / count + abs_opp / count,
    }


def _base_state_objective(prepared: Sequence[Mapping[str, Any]],
                          base_params: Mapping[str, Any],
                          prior_pool: Mapping[str, Any] | None) -> dict[str, Any]:
    abs_min = 0.0
    abs_opp = 0.0
    count = 0
    for item in prepared:
        rows_used = item["rowsUsed"]
        profile = oe.build_recent_profile(
            rows_used, _date(item["targetDay"]), item["team"], prior_pool,
            dict(base_params), arm_label=ARM_BASE_REBUILT)
        if profile is None:
            continue
        m_hat = float((profile.get("onlineRoleMetadata") or {}).get("mHat") or 0.0)
        rates = np.asarray(profile.get("rates"), dtype=float)
        fga2, fga3, fta = (float(rates[0, 0]), float(rates[0, 1]), float(rates[0, 2]))
        shape_ast, beta_ast = profile["countParameters"]["ast"]
        ast_rate = float(shape_ast) / max(float(beta_ast), 1e-9)
        pred_opp = m_hat * (fga2 + fga3 + OPPORTUNITY_FT_WEIGHT * fta + ast_rate)
        abs_min += abs(m_hat - item["actualMinutes"])
        abs_opp += abs(pred_opp - item["actualOpportunity"])
        count += 1
    count = max(1, count)
    return {
        "cases": count,
        "minutesMae": abs_min / count,
        "opportunityMae": abs_opp / count,
        "objective": abs_min / count + abs_opp / count,
    }


def _pooled_scales(prepared: Sequence[Mapping[str, Any]],
                   params: Mapping[str, Any]) -> dict[str, Any]:
    collect: dict[str, Any] = {"minutes": [], "rates": {}}
    for item in prepared:
        scan_state(item["rowsUsed"], item["baseline"], item["targetDay"],
                   item["team"], params, stats=RATE_STATS, collect=collect)
    minute_values = np.asarray(collect["minutes"], dtype=float)
    minute_scale = float(np.std(minute_values, ddof=1)) if minute_values.size > 1 else 7.5
    rate_scales: dict[str, float] = {}
    for key in RATE_STATS:
        values = np.asarray(collect["rates"].get(key) or [], dtype=float)
        scale = float(np.std(values, ddof=1)) if values.size > 1 else 0.05
        rate_scales[key] = max(0.005, scale)
    return {"minutes": max(1.0, minute_scale), "rates": rate_scales,
            "residualCounts": {
                "minutes": int(minute_values.size),
                "rates": {key: int(len(collect["rates"].get(key) or []))
                          for key in RATE_STATS},
            }}


def _ot_prior_mean(cases: Sequence[Mapping[str, Any]],
                   histories: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
                   ) -> float:
    total = 0.0
    count = 0
    for case in cases:
        origin = _iso(case.get("origin"))
        rows = (histories.get(origin) or {}).get(str(case.get("playerId"))) or []
        for row in rows:
            minutes = float(row.get("min", 0) or 0)
            if minutes <= 0:
                continue
            _reg, ot, verified = minutes_parts(row, minutes)
            if verified and ot is not None:
                total += float(ot)
                count += 1
    return float(total / count) if count else 0.0


def fit_workload_parameters(
        fit_cases: Sequence[Mapping[str, Any]],
        validation_cases: Sequence[Mapping[str, Any]],
        histories: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
        outcomes: Mapping[str, Mapping[str, Any]],
        prior_pool: Mapping[str, Any] | None,
        base_params: Mapping[str, Any] | None = None,
        *,
        grid: Mapping[str, Sequence[Any]] | None = None,
        evidence_threshold: float = 1.0,
        min_rate_evidence_minutes: float = 4.0,
) -> dict[str, Any]:
    """Fit clip/persistence/fast-decay/slow-decay on earlier chronological folds.

    ``fit_cases`` is the earlier development fold (selection); ``validation_cases``
    is the later development fold (reported only, never used for selection).
    Scales are estimated by a first pass on the fit fold only.  The objective
    is the unweighted mean absolute error of next-game total minutes plus the
    mean absolute error of next-game ``fga + 0.44*fta + ast`` opportunities.
    """
    base_params = dict(DEFAULT_BASE_PARAMS if base_params is None else base_params)
    params = {"base": base_params, "robust": copy.deepcopy(DEFAULT_ROBUST_PARAMS)}
    grid = dict(FIT_GRID if grid is None else grid)
    fit_prepared = _prepare_fit_cases(fit_cases, histories, outcomes, prior_pool, base_params)
    val_prepared = _prepare_fit_cases(validation_cases, histories, outcomes, prior_pool, base_params)
    ot_prior = _ot_prior_mean(fit_cases, histories)
    # Pass 0: pooled residual scales from the fit fold only (clearing disabled).
    collect_params = copy.deepcopy(params)
    collect_params["robust"].update({
        "clip": 1e9, "evidenceThreshold": 1e9, "persistence": 10 ** 9,
        "fastHalfLifeDays": 14.0, "slowHalfLifeDays": 14.0,
        "scales": {"minutes": 1.0, "rates": {key: 1.0 for key in RATE_STATS}},
    })
    scales = _pooled_scales(fit_prepared["prepared"], collect_params)
    results: list[dict[str, Any]] = []
    thresholds = tuple(grid.get("evidenceThreshold", (evidence_threshold,)))
    for clip in grid["clip"]:
        for persistence in grid["persistence"]:
            for h_fast in grid["fastHalfLifeDays"]:
                for h_slow in grid["slowHalfLifeDays"]:
                    for threshold in thresholds:
                        candidate = copy.deepcopy(params)
                        candidate["robust"].update({
                            "clip": float(clip),
                            "persistence": int(persistence),
                            "fastHalfLifeDays": float(h_fast),
                            "slowHalfLifeDays": float(h_slow),
                            "evidenceThreshold": float(threshold),
                            "minRateEvidenceMinutes": float(min_rate_evidence_minutes),
                            "otPriorMean": float(ot_prior),
                            "scales": {"minutes": scales["minutes"],
                                       "rates": dict(scales["rates"])},
                        })
                        metrics = _state_objective(fit_prepared["prepared"], candidate)
                        results.append({
                            "clip": float(clip), "persistence": int(persistence),
                            "fastHalfLifeDays": float(h_fast),
                            "slowHalfLifeDays": float(h_slow),
                            "evidenceThreshold": float(threshold),
                            **metrics,
                        })
    results.sort(key=lambda item: (item["objective"], item["persistence"],
                                   -item["clip"], item["fastHalfLifeDays"],
                                   item["slowHalfLifeDays"],
                                   -item["evidenceThreshold"]))
    best = results[0]
    selected = copy.deepcopy(params)
    selected["robust"].update({
        "clip": float(best["clip"]),
        "persistence": int(best["persistence"]),
        "fastHalfLifeDays": float(best["fastHalfLifeDays"]),
        "slowHalfLifeDays": float(best["slowHalfLifeDays"]),
        "evidenceThreshold": float(best["evidenceThreshold"]),
        "minRateEvidenceMinutes": float(min_rate_evidence_minutes),
        "otPriorMean": float(ot_prior),
        "scales": {"minutes": scales["minutes"], "rates": dict(scales["rates"])},
    })
    fit_selected = _state_objective(fit_prepared["prepared"], selected)
    fit_base = _base_state_objective(fit_prepared["prepared"], base_params, prior_pool)
    val_selected = _state_objective(val_prepared["prepared"], selected)
    val_base = _base_state_objective(val_prepared["prepared"], base_params, prior_pool)
    payload = {
        "schemaVersion": FIT_SCHEMA_VERSION,
        "version": ROBUST_VERSION,
        "createdAtUtc": datetime.now(timezone.utc).isoformat(),
        "base": dict(base_params),
        "robust": selected["robust"],
        "fit": {
            "selectionRule": (
                "lowest unweighted fit-fold objective = mean |minutes error| + "
                "mean |opportunity error|; tie-break lower persistence, higher "
                "clip, shorter fast half-life, shorter slow half-life, higher "
                "evidence threshold"),
            "evidenceThresholdGrid": list(thresholds),
            "minRateEvidenceMinutes": float(min_rate_evidence_minutes),
            "grid": {key: list(values) for key, values in grid.items()},
            "fitFold": {
                "cases": len(fit_cases),
                "prepared": len(fit_prepared["prepared"]),
                "skipped": fit_prepared["skipped"],
                "selected": fit_selected,
                "baseRecentWorkload": fit_base,
            },
            "validationFold": {
                "cases": len(validation_cases),
                "prepared": len(val_prepared["prepared"]),
                "skipped": val_prepared["skipped"],
                "selected": val_selected,
                "baseRecentWorkload": val_base,
            },
            "scales": {"minutes": scales["minutes"],
                       "rates": dict(scales["rates"]),
                       "residualCounts": scales["residualCounts"]},
            "otPriorMean": float(ot_prior),
            "gridResults": results,
        },
    }
    return payload


# ---------------------------------------------------------------------------
# Episode-grade handoff (real Part I.2 grader; explicit pending error if absent)
# ---------------------------------------------------------------------------

def run_episode_grade(episodes: Iterable[Mapping[str, Any]],
                      forecast_rows: Iterable[Mapping[str, Any]],
                      outcomes: Iterable[Mapping[str, Any]], *,
                      arms: Sequence[str] | None = None,
                      event_types: Sequence[str] | None = None,
                      allow_stub: bool = False) -> dict[str, Any]:
    """Apply the Part I.2 episode grade to the one-step forecast export.

    Uses the real ``model.episode_grade`` endpoint (``build_alerts_from_forecasts``
    + ``grade_episode_alerts``).  A stub is only returned when the real module
    cannot be imported and ``allow_stub=True``; the diagnostic runner never
    enables the stub.
    """
    try:
        from . import episode_grade as eg
        build_alerts = eg.build_alerts_from_forecasts
        grade_alerts = eg.grade_episode_alerts
        schema_version = getattr(eg, "SCHEMA_VERSION", EPISODE_SCHEMA_VERSION)
    except Exception as error:  # noqa: BLE001 - explicit dependency failure
        if not allow_stub:
            raise RuntimeError(
                "model.episode_grade is required for the episode grade export; "
                f"import failed: {type(error).__name__}: {error}") from error
        return {
            "schemaVersion": "robust-workload-episode-stub-0",
            "engine": "stub",
            "alerts": [],
            "metrics": {"stub": True, "reason": f"{type(error).__name__}: {error}"},
            "arms": list(arms or []),
        }
    episode_list = [dict(row) for row in episodes]
    forecast_list = [dict(row) for row in forecast_rows]
    outcome_list = [dict(row) for row in outcomes]
    alerts = build_alerts(episode_list, forecast_list, arms=arms)
    metrics = grade_alerts(alerts, outcome_list, episodes=episode_list,
                           arms=arms, event_types=event_types)
    return {
        "schemaVersion": f"robust-workload-episode-export-1+{schema_version}",
        "engine": "model.episode_grade",
        "arms": list(arms or []),
        "episodes": len(episode_list),
        "forecastRows": len(forecast_list),
        "alerts": alerts,
        "metrics": metrics,
    }


def summarize_episode_metrics(result: Mapping[str, Any]) -> dict[str, Any]:
    """Compact per-arm episode summary extracted from ``grade_episode_alerts``."""
    metrics = result.get("metrics") or {}
    all_blocks = metrics.get("allBlocks") or {}
    by_arm: dict[str, Any] = {}
    for event_type, group in all_blocks.items():
        arms = group.get("arms") or {}
        for arm, values in arms.items():
            entry = by_arm.setdefault(arm, {"byEventType": {}})
            entry["byEventType"][event_type] = {
                "episodes": group.get("episodes", {}).get("episodes"),
                "sustained": group.get("episodes", {}).get("sustainedAll", {}).get("sustained"),
                "evaluable": group.get("episodes", {}).get("evaluable"),
                "episodesWithUsableForecast": values.get("forecastCoverage", {}).get("episodesWithUsableForecast"),
                "alerts": values.get("alerts", {}).get("alerts"),
                "alertsWithEvaluableFollowup": values.get("alerts", {}).get("alertsWithEvaluableFollowup"),
                "falseAlerts": values.get("falseAlerts", {}).get("falseAlerts"),
                "falseAlertRate": values.get("falseAlerts", {}).get("falseAlertRateAmongEvaluableAlerts"),
                "missedSustained": values.get("sustainedDetection", {}).get("missedSustained"),
                "missedRate": values.get("sustainedDetection", {}).get("missedRateAmongSustained"),
                "responseDelay": {
                    "ordinalMedian": (values.get("responseDelay", {}).get("targetOrdinal") or {}).get("median"),
                    "ordinalMean": (values.get("responseDelay", {}).get("targetOrdinal") or {}).get("mean"),
                    "elapsedDaysMedian": (values.get("responseDelay", {}).get("elapsedDays") or {}).get("median"),
                    "medianElapsedDaysTrueAlerts": values.get("responseDelay", {}).get("medianElapsedDaysTrueAlerts"),
                    "medianElapsedDaysFalseAlerts": values.get("responseDelay", {}).get("medianElapsedDaysFalseAlerts"),
                },
            }
    labels = metrics.get("labelDenominators") or {}
    return {
        "schemaVersion": result.get("schemaVersion"),
        "engine": result.get("engine"),
        "episodes": result.get("episodes"),
        "forecastRows": result.get("forecastRows"),
        "labelDenominators": {
            "followupEpisodes": labels.get("followupEpisodes"),
            "followupCensoredEpisodes": labels.get("followupCensoredEpisodes"),
        },
        "arms": by_arm,
    }


__all__ = [
    "ROBUST_VERSION",
    "FIT_SCHEMA_VERSION",
    "ARM_ROBUST",
    "ARM_BASE_REBUILT",
    "ARM_CONTROL",
    "DEFAULT_BASE_PARAMS",
    "DEFAULT_ROBUST_PARAMS",
    "DEFAULT_PARAMS_PATH",
    "DEFAULT_DB",
    "FIT_GRID",
    "RATE_STATS",
    "COUNT_STATS",
    "OPPORTUNITY_FT_WEIGHT",
    "OPPORTUNITY_RATE_WEIGHTS",
    "minutes_parts",
    "stat_observation",
    "normalize_params",
    "load_params",
    "scan_state",
    "build_robust_profile",
    "build_base_profile",
    "forecast_profile",
    "forecast_case",
    "episode_forecast_row",
    "load_origin_histories",
    "WorkloadTracker",
    "fit_workload_parameters",
    "run_episode_grade",
    "summarize_episode_metrics",
]
