"""Part II.4: role- and lead-aware minutes dispersion challenger.

This module extends the deterministic, symmetric workload-dispersion transform
introduced for the Task 2 calibration-only arm
(``model.online_role_eval.dispersion_lines``)::

    m' = clip(c + d * (m - c), lo, hi)

where ``c`` is the case's issued (base) median minutes and ``d`` is a
dispersion factor.  Chance counts are re-simulated conditional on ``m'`` from
the same per-player profile rates, conversion and count parameters, using the
same deterministic draw stream as the Task 2 transform (so ``d == 1`` returns
the base lines/minutes unchanged and bounds ``(0.5, 58.0)`` reproduce Task 2
exactly).

The challenger adds three things on top of the Task 2 form:

1. **Role/lead-aware factor selection.**  A case's factor may come from a
   pooled fit (``pooled``) or from a partially pooled fit over strata defined
   by actual forecast lead time (``leadHours``), role uncertainty
   (``hmm_predictive_*`` with ``hmm_state_*`` fallback) and verified history
   depth (``history_played_count`` / ``hist_games_*``).  Per-stratum scale
   estimates are shrunk toward the pooled transform with an empirical-Bayes
   weight ``n / (n + k)``; ``k`` is chosen on a held-out chronological fold
   (out-of-fold final-draw residuals) and the final fit uses the earlier fold.
2. **Configurable exposure bounds and explicit center.**  The transform centre
   defaults to the issued base median and bounds default to the Task 2 form
   ``(0.5, 58.0)``; alternative bounds are supported so post-bound median
   drift and minute-cap behaviour can be audited.
3. **Coherent rescoring adapter.**  Transformed lines are validated through
   the canonical ``model.scoring_line`` contract and rescored with the primary
   league weights; ``verify_rescoring`` proves the fast score vector matches
   the exact released scorer on every transformed draw.

Everything here is retrospective/diagnostic only: it never changes serving
defaults and no candidate in this module may be used for a release decision.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import online_role_eval as oe
from . import prospective_eval as pe
from . import scoring_line as sl

MODEL_VERSION = "challenger-dispersion-1"
SCHEMA_VERSION = "prospective-2027-dispersion-1"

#: Task 2 dispersion-only bounds (positive playing minutes, 48 + 2 OT).
DEFAULT_BOUNDS = (0.5, 58.0)
#: Candidate dispersion factors fitted on earlier out-of-fold residuals.
DEFAULT_D_GRID = tuple(round(0.85 + 0.05 * index, 2) for index in range(25))
#: Shrinkage strengths ``k`` (in distinct-outcome units) for partial pooling.
DEFAULT_SHRINKAGE_GRID = (0.0, 10.0, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1600.0)
#: Task 2 development-selected dispersion factor, retained as a reference arm.
TASK2_FIXED_FACTOR = 1.5

#: Default stratum thresholds.  Lead in hours: near <= 48, mid <= 120, far > 120.
#: Role uncertainty = relative HMM predictive interval width
#: ``(p90 - p10) / max(p50, 1.0)``: low < 0.5, mid < 0.9, high >= 0.9.
#: History depth = verified positive-minute appearances before origin:
#: thin < 20, medium < 60, deep >= 60.
DEFAULT_BINS = {
    "leadHours": {"near": 48.0, "mid": 120.0},
    "roleUncertainty": {"low": 0.50, "mid": 0.90},
    "roleEntropy": {"low": 0.50, "mid": 0.80},
    "historyDepth": {"thin": 20.0, "medium": 60.0},
    "restDaysGap": {"short": 3.0, "medium": 7.0},
}

STRATUM_AXES = ("lead", "roleUncertainty", "historyDepth")
LEAD_BINS = ("near", "mid", "far")
ROLE_BINS = ("low", "mid", "high")
HISTORY_BINS = ("thin", "medium", "deep")
REST_BINS = ("short", "medium", "long")

VARIANTS = ("raw", "pooled", "partially_pooled")
DEFAULT_ARMS = (
    "raw",
    "pooled",
    "partially_pooled",
    "partially_pooled_rest_gap",
    "task2_dispersion_1p5",
)

#: Field order used by the compact base-draw artifacts written by the
#: bounded diagnostic runner.
LINE_FIELDS = (
    "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "ast",
    "stl", "blk", "tov", "pf", "tf", "ff", "pts", "min",
)

TAIL_LEVELS = (0.05, 0.10, 0.90, 0.95)


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def _weighted_mean(values, weights) -> float:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    total = float(weights.sum())
    if not len(values) or total <= 0:
        return 0.0
    return float((values * weights).sum() / total)


def _crps_row(draws, actual) -> float:
    x = np.sort(np.asarray(draws, dtype=np.float64))
    n = len(x)
    if n == 0:
        return float("nan")
    index = np.arange(n, dtype=np.float64)
    return float(np.abs(x - actual).mean()
                 - float(np.dot(2.0 * index - n + 1.0, x) / (n * n)))


def _brier_row(draws, actual, thresholds=oe.THRESHOLDS) -> float:
    draws = np.asarray(draws, dtype=np.float64)
    total = 0.0
    for threshold in thresholds:
        probability = float((draws > threshold).mean())
        total += (probability - (1.0 if actual > threshold else 0.0)) ** 2
    return total / len(thresholds)


def _quantiles(draws) -> dict:
    q05, q10, q25, q50, q75, q90, q95 = np.quantile(
        np.asarray(draws, dtype=np.float64), [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    return {"q05": float(q05), "q10": float(q10), "q25": float(q25),
            "q50": float(q50), "q75": float(q75), "q90": float(q90),
            "q95": float(q95)}


# ---------------------------------------------------------------------------
# Profile compaction
# ---------------------------------------------------------------------------


def compact_profile(profile: Mapping[str, Any] | None) -> dict:
    """Return only the profile fields the dispersion re-simulation consumes."""
    profile = profile or {}
    rates = np.asarray(profile.get("rates", np.zeros((5, 3))), dtype=np.float64)
    conv = np.asarray(profile.get("conversion", np.zeros((5, 3))), dtype=np.float64)
    count: dict[str, list] = {}
    for stat, pair in (profile.get("countParameters") or {}).items():
        shape, rate = pair
        count[str(stat)] = [np.asarray(shape, dtype=np.float64).tolist(),
                            np.asarray(rate, dtype=np.float64).tolist()]
    return {"rates": rates.tolist(), "conversion": conv.tolist(),
            "countParameters": count}


def profile_from_json(payload: Mapping[str, Any] | None) -> dict:
    """Inverse of :func:`compact_profile` for persisted artifacts."""
    payload = payload or {}
    count = {}
    for stat, pair in (payload.get("countParameters") or {}).items():
        shape, rate = pair
        count[str(stat)] = (np.asarray(shape, dtype=np.float64),
                            np.asarray(rate, dtype=np.float64))
    return {
        "rates": np.asarray(payload.get("rates", np.zeros((5, 3))), dtype=np.float64),
        "conversion": np.asarray(payload.get("conversion", np.zeros((5, 3))),
                                 dtype=np.float64),
        "countParameters": count,
    }


# ---------------------------------------------------------------------------
# Stratification
# ---------------------------------------------------------------------------


def lead_hours_for(case: Mapping[str, Any], features: Mapping[str, Any]) -> tuple[float | None, str | None]:
    """Actual forecast lead time (hours from origin to tipoff).

    Preference order: envelope ``leadHours`` (actual replay tipoff minus
    origin), the origin-known ``forecast_lead_hours`` feature when present,
    then ``leadOffsetDays * 24``.  In the Task 2 retrospective envelope
    ``forecast_lead_hours`` is missing for every row because scheduled tipoff
    was not origin-known (``target_scheduled_tipoff_known == 0``), so the
    replay-tipoff ``leadHours`` is the operative actual lead.
    """
    value = case.get("leadHours")
    if value is not None:
        try:
            return float(value), "leadHours"
        except (TypeError, ValueError):
            pass
    value = features.get("forecast_lead_hours")
    if value is not None:
        try:
            return float(value), "forecast_lead_hours"
        except (TypeError, ValueError):
            pass
    value = case.get("leadOffsetDays")
    if value is not None:
        try:
            return float(value) * 24.0, "leadOffsetDays"
        except (TypeError, ValueError):
            pass
    return None, None


def role_uncertainty_for(features: Mapping[str, Any]) -> dict:
    """Role uncertainty from ``hmm_predictive_*`` with ``hmm_state_*`` fallback.

    Primary metric: relative predictive interval width
    ``(p90 - p10) / max(p50, 1.0)``.  Secondary metric: normalised Shannon
    entropy of the three HMM state probabilities.
    """
    p10 = features.get("hmm_predictive_p10")
    p50 = features.get("hmm_predictive_p50")
    p90 = features.get("hmm_predictive_p90")
    width = None
    if p10 is not None and p50 is not None and p90 is not None:
        p10, p50, p90 = float(p10), float(p50), float(p90)
        if all(math.isfinite(v) for v in (p10, p50, p90)):
            width = (p90 - p10) / max(abs(p50), 1.0)
    entropy = None
    probabilities = [features.get(f"hmm_state_{name}")
                     for name in ("reduced", "typical", "expanded")]
    if all(value is not None for value in probabilities):
        probs = np.clip(np.asarray([float(v) for v in probabilities], dtype=np.float64),
                        1e-12, 1.0)
        total = float(probs.sum())
        if total > 0 and np.all(np.isfinite(probs)):
            probs = probs / total
            entropy = float(-(probs * np.log(probs)).sum() / math.log(3.0))
    return {"relativeWidth": width, "stateEntropy": entropy}


def history_depth_for(features: Mapping[str, Any]) -> tuple[float | None, str | None]:
    """Verified history depth (prior positive-minute appearances).

    Prefers the uncapped ``history_played_count`` feature, then falls back to
    ``hist_games_l20`` / the window maximum or ``hmm_evidence_games``.
    """
    for name in ("history_played_count", "hist_games_l20", "hmm_evidence_games"):
        value = features.get(name)
        if value is not None:
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                return number, name
    windows = [features.get(f"hist_games_l{window}") for window in (3, 8, 20)]
    windows = [float(v) for v in windows if v is not None]
    if windows:
        return float(max(windows)), "hist_games_max"
    return None, None


def _bin_upper(value: float | None, thresholds: Mapping[str, float],
               labels: Sequence[str]) -> str | None:
    if value is None or not math.isfinite(value):
        return None
    cuts = list(thresholds.values())
    for cut, label in zip(cuts, labels):
        if value <= float(cut):
            return label
    return labels[-1]


def _role_bin(uncertainty: Mapping[str, Any], bins: Mapping[str, Any]) -> tuple[str | None, str | None]:
    width = uncertainty.get("relativeWidth")
    if width is not None and math.isfinite(width):
        return _bin_upper(width, bins["roleUncertainty"], ("low", "mid", "high")), "relativeWidth"
    entropy = uncertainty.get("stateEntropy")
    if entropy is not None and math.isfinite(entropy):
        return _bin_upper(entropy, bins["roleEntropy"], ("low", "mid", "high")), "stateEntropy"
    return None, None


def strata_for(case: Mapping[str, Any], features: Mapping[str, Any] | None = None,
               bins: Mapping[str, Any] = DEFAULT_BINS) -> dict:
    """Compute lead, role-uncertainty and history-depth strata for one case."""
    features = dict(features or {})
    lead_hours, lead_source = lead_hours_for(case, features)
    lead_bin = _bin_upper(lead_hours, bins["leadHours"], LEAD_BINS)
    uncertainty = role_uncertainty_for(features)
    role_bin, role_source = _role_bin(uncertainty, bins)
    history_depth, history_source = history_depth_for(features)
    history_bin = _bin_upper(history_depth, bins["historyDepth"], HISTORY_BINS)
    rest_gap = features.get("rest_days_gap")
    rest_gap = float(rest_gap) if rest_gap is not None else None
    rest_bin = _bin_upper(rest_gap, bins["restDaysGap"], REST_BINS)
    cell = None
    if None not in (lead_bin, role_bin, history_bin):
        cell = f"{lead_bin}|{role_bin}|{history_bin}"
    rest_cell = None
    if None not in (rest_bin, role_bin, history_bin):
        rest_cell = f"{rest_bin}|{role_bin}|{history_bin}"
    return {
        "leadHours": lead_hours,
        "leadSource": lead_source,
        "leadBin": lead_bin,
        "roleUncertainty": uncertainty["relativeWidth"],
        "roleEntropy": uncertainty["stateEntropy"],
        "roleBin": role_bin,
        "roleSource": role_source,
        "historyDepth": history_depth,
        "historySource": history_source,
        "historyBin": history_bin,
        "restDaysGap": rest_gap,
        "restGapBin": rest_bin,
        "cell": cell,
        "restCell": rest_cell,
    }


def overtime_flags(case: Mapping[str, Any], features: Mapping[str, Any] | None,
                   base_minutes: Sequence[float] | None = None) -> dict:
    """Overtime-related audit flags available at origin and in base draws.

    The Task 2 ``overtimeTrigger`` cohort flags a *prior* trigger game that
    went to overtime.  Origin-known OT tendency comes from
    ``quarter_ot_game_rate`` / ``quarter_ot_minutes_mean``; base draws above
    48 minutes indicate the forecast itself allows overtime exposure.
    """
    features = dict(features or {})
    ot_rate = features.get("quarter_ot_game_rate")
    ot_minutes = features.get("quarter_ot_minutes_mean")
    ot_rate = float(ot_rate) if ot_rate is not None else None
    ot_minutes = float(ot_minutes) if ot_minutes is not None else None
    base_minutes = np.asarray(base_minutes if base_minutes is not None else [],
                              dtype=np.float64)
    return {
        "overtimeTrigger": bool(case.get("overtimeTrigger")),
        "originOtGameRate": ot_rate,
        "originOtMinutesMean": ot_minutes,
        "originKnownOtTendency": bool((ot_rate or 0.0) > 0.0 or (ot_minutes or 0.0) > 0.0),
        "baseMinutesAbove48": bool(len(base_minutes) and float(base_minutes.max()) > 48.0),
        "baseMinutesMax": float(base_minutes.max()) if len(base_minutes) else None,
    }


# ---------------------------------------------------------------------------
# Coherent transform
# ---------------------------------------------------------------------------


def _resimulate_lines(base_lines: Sequence[Mapping[str, Any]],
                      base_minutes: np.ndarray,
                      profile: Mapping[str, Any] | None,
                      new_minutes: np.ndarray,
                      seed: int) -> tuple[list[dict], np.ndarray]:
    """Re-simulate coherent count/shot lines conditional on ``new_minutes``.

    This mirrors ``model.online_role_eval.dispersion_lines`` exactly (same
    RNG stream, same order of draws, same fallback scaling) so that with
    ``bounds=(0.5, 58.0)`` and the Task 2 centre the outputs are identical.
    """
    m = np.asarray(base_minutes, dtype=np.float64)
    rng = np.random.default_rng([int(seed), oe.DISPERSION_SEED])
    pace = rng.lognormal(-0.02, 0.20, size=len(m))
    profile = profile or {}
    rates = np.asarray(profile.get("rates", np.zeros((5, 3))), dtype=np.float64)
    conv = np.asarray(profile.get("conversion", np.zeros((5, 3))), dtype=np.float64)
    rate_bar = rates[:4].mean(axis=0) if rates.ndim == 2 and rates.shape[0] >= 4 \
        else np.zeros(3)
    conv_bar = conv[:4].mean(axis=0) if conv.ndim == 2 and conv.shape[0] >= 4 \
        else np.full(3, 0.45)
    attempts = rng.poisson(
        np.clip(new_minutes[:, None] * rate_bar[None, :] * pace[:, None],
                0.0, 200.0))
    makes = rng.binomial(attempts, np.clip(conv_bar[None, :], 0.01, 0.99))
    count_params = profile.get("countParameters") or {}
    count_draws: dict[str, np.ndarray | None] = {}
    for stat in ("oreb", "dreb", "ast", "stl", "blk", "tov"):
        if stat in count_params:
            shape, rate_param = count_params[stat]
            shape_arr = np.asarray(shape, dtype=np.float64)
            rate_arr = np.asarray(rate_param, dtype=np.float64)
            if shape_arr.ndim == 0 and rate_arr.ndim == 0:
                stat_rate = rng.gamma(
                    max(0.05, float(shape_arr)),
                    1.0 / max(1e-9, float(rate_arr)), size=len(m))
                count_draws[stat] = rng.poisson(
                    np.clip(new_minutes * stat_rate * pace, 0.0, 200.0))
            elif shape_arr.ndim == 1 and shape_arr.shape[0] == 5:
                exposure = np.zeros((len(m), 5), dtype=np.float64)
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
    lines: list[dict] = []
    for i, base in enumerate(base_lines):
        line = dict(base)
        old_minutes = float(base.get("min", 0) or 0)
        if old_minutes <= 0:
            old_minutes = float(m[i]) if i < len(m) else 1.0
        ratio = float(new_minutes[i]) / max(old_minutes, 1e-9)
        scaled = oe._scale_line_counts(
            line, ratio, np.random.default_rng([int(seed), oe.DISPERSION_SEED, i, 17]))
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
    scores = oe.fast_score_lines(lines, oe.PRIMARY_WEIGHTS)
    return lines, scores


def transform_draws(base_lines: Sequence[Mapping[str, Any]],
                    base_minutes: Sequence[float],
                    profile: Mapping[str, Any] | None,
                    factor: float | None,
                    *,
                    seed: int,
                    bounds: Sequence[float] = DEFAULT_BOUNDS,
                    center: float | None = None,
                    base_scores: Sequence[float] | None = None) -> dict:
    """Apply the symmetric dispersion transform to one case's base draws.

    Returns a dict with ``lines`` (list of coherent count lines), ``minutes``
    (float array), ``scores`` (float array), ``factor``, ``center`` and
    post-transform diagnostics (median drift, bound hits, zero dispersion,
    whether the line counts were re-simulated).
    """
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        raise ValueError(f"invalid dispersion bounds: {bounds!r}")
    m = np.asarray(base_minutes, dtype=np.float64)
    factor_value = 1.0 if factor is None else float(factor)
    if not math.isfinite(factor_value) or factor_value < 0.0:
        raise ValueError(f"invalid dispersion factor: {factor!r}")
    base_median = float(np.median(m)) if len(m) else 0.0
    centre = base_median if center is None else float(center)
    if len(m) >= 2:
        base_range = float(np.max(m) - np.min(m))
    else:
        base_range = 0.0
    zero_dispersion = bool(base_range <= 1e-9)
    if not len(m):
        raw = m.copy()
    elif abs(factor_value - 1.0) < 1e-12:
        # Preserve bit-identical draws for the identity factor; do not let
        # (centre + (m - centre)) introduce one-ulp drift.
        raw = m.copy()
    else:
        raw = centre + factor_value * (m - centre)
    new_minutes = np.clip(raw, lo, hi) if len(m) else m.copy()
    default_identity = (
        abs(factor_value - 1.0) < 1e-12
        and center is None
        and abs(lo - DEFAULT_BOUNDS[0]) < 1e-12
        and abs(hi - DEFAULT_BOUNDS[1]) < 1e-12
    )
    # Zero-dispersion guard: d cannot change exposure when every base draw is
    # identical, so the transform is an identity.  Task 2 would still
    # re-simulate chance counts at the unchanged exposure, which only injects
    # score noise where the dispersion factor has no exposure effect; the
    # confirmation-late audit flagged that artifact (9 zero-dispersion cases;
    # FPTS CRPS 5.79 raw vs 7.52 re-simulated), so the challenger returns the
    # base lines/scores unchanged for zero-dispersion cases.
    zero_identity = zero_dispersion and np.array_equal(new_minutes, m)
    if default_identity or zero_identity:
        lines = list(base_lines)
        if base_scores is not None:
            scores = np.asarray(base_scores, dtype=np.float64)
        elif len(base_lines):
            scores = oe.fast_score_lines(lines, oe.PRIMARY_WEIGHTS)
        else:
            scores = np.asarray([], dtype=np.float64)
        resimulated = False
    else:
        lines, scores = _resimulate_lines(base_lines, m, profile, new_minutes,
                                          seed)
        resimulated = True
    new_median = float(np.median(new_minutes)) if len(new_minutes) else 0.0
    base_at_lower = int(np.sum(m <= lo + 1e-9)) if len(m) else 0
    base_at_upper = int(np.sum(m >= hi - 1e-9)) if len(m) else 0
    lower_clipped = int(np.sum(raw < lo - 1e-12)) if len(raw) else 0
    upper_clipped = int(np.sum(raw > hi + 1e-12)) if len(raw) else 0
    return {
        "lines": lines,
        "minutes": new_minutes,
        "scores": scores,
        "factor": factor_value,
        "center": centre,
        "baseMedian": base_median,
        "newMedian": new_median,
        "medianShift": new_median - base_median,
        "absMedianShift": abs(new_median - base_median),
        "baseMin": float(m.min()) if len(m) else 0.0,
        "baseMax": float(m.max()) if len(m) else 0.0,
        "newMin": float(new_minutes.min()) if len(new_minutes) else 0.0,
        "newMax": float(new_minutes.max()) if len(new_minutes) else 0.0,
        "baseRange": base_range,
        "zeroDispersion": zero_dispersion,
        "lowerBoundDraws": int(np.sum(new_minutes <= lo + 1e-9)) if len(new_minutes) else 0,
        "upperBoundDraws": int(np.sum(new_minutes >= hi - 1e-9)) if len(new_minutes) else 0,
        "lowerClippedDraws": lower_clipped,
        "upperClippedDraws": upper_clipped,
        "baseLowerBoundDraws": base_at_lower,
        "baseUpperBoundDraws": base_at_upper,
        "resimulated": resimulated,
        "zeroDispersionIdentity": bool(zero_dispersion and not resimulated),
        "bounds": [lo, hi],
        "drawCount": int(len(new_minutes)),
    }


# ---------------------------------------------------------------------------
# Rescoring adapter (exact league rescoring of coherent transformed lines)
# ---------------------------------------------------------------------------


def rescore_lines(lines: Sequence[Mapping[str, Any]],
                  weights: Mapping[str, float] = oe.PRIMARY_WEIGHTS) -> np.ndarray:
    """Validate and rescore coherent lines with the released scorer.

    Fractional minutes are stripped from the count dict and passed separately
    to ``model.scoring_line.score_scoring_line``; any invalid count identity
    raises ``ScoringLineError``.
    """
    scores = []
    for index, line in enumerate(lines):
        counts = {key: value for key, value in line.items() if key != "min"}
        scores.append(sl.score_scoring_line(
            counts, dict(weights), minutes=float(line.get("min", 0.0)),
            context=f"transform draw {index}"))
    return np.asarray(scores, dtype=np.float64)


def verify_rescoring(lines: Sequence[Mapping[str, Any]],
                     claimed_scores: Sequence[float],
                     *, weights: Mapping[str, float] = oe.PRIMARY_WEIGHTS,
                     minutes_bounds: Sequence[float] = (0.0, 72.0),
                     atol: float = 1e-9) -> dict:
    """Verify every transformed line validates and rescores exactly.

    Returns counts of checked draws, invalid count identities, out-of-bounds
    minutes and the maximum absolute difference between the exact released
    scorer and the fast score vector carried on the draw.
    """
    claimed = np.asarray(claimed_scores, dtype=np.float64)
    if len(claimed) != len(lines):
        raise ValueError("lines and claimed_scores must be aligned")
    failures: list[str] = []
    exact: list[float] = []
    max_diff = 0.0
    invalid = 0
    out_of_bounds = 0
    lo, hi = float(minutes_bounds[0]), float(minutes_bounds[1])
    for index, line in enumerate(lines):
        minutes = float(line.get("min", 0.0))
        if not (math.isfinite(minutes) and lo <= minutes <= hi):
            out_of_bounds += 1
        counts = {key: value for key, value in line.items() if key != "min"}
        try:
            score = sl.score_scoring_line(
                counts, dict(weights), minutes=minutes,
                context=f"rescoring draw {index}")
        except Exception as error:  # noqa: BLE001 - report every invalid line
            invalid += 1
            if len(failures) < 10:
                failures.append(f"draw {index}: {type(error).__name__}: {error}")
            exact.append(float("nan"))
            continue
        exact.append(score)
        diff = abs(score - float(claimed[index]))
        max_diff = max(max_diff, diff)
    return {
        "checkedDraws": len(lines),
        "invalidLines": invalid,
        "outOfBoundsMinutes": out_of_bounds,
        "maxAbsDiff": float(max_diff),
        "withinTolerance": bool(invalid == 0 and max_diff <= atol),
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Per-case metrics
# ---------------------------------------------------------------------------


def fit_metrics_for_draws(scores, minutes, actual_fpts: float,
                          actual_minutes: float, thresholds=oe.THRESHOLDS) -> dict:
    """Cheap fit objective ingredients for one transformed case (single row)."""
    scores = np.asarray(scores, dtype=np.float64)
    minutes = np.asarray(minutes, dtype=np.float64)
    brier = _brier_row(scores, actual_fpts, thresholds)
    return {
        "fptsCrps": _crps_row(scores, actual_fpts),
        "minutesCrps": _crps_row(minutes, actual_minutes),
        "meanBrier": brier,
    }


def full_metrics_for_draws(scores, minutes, actual_fpts: float,
                           actual_minutes: float, thresholds=oe.THRESHOLDS) -> dict:
    """All reported metrics for one case/variant (coverage, width, tails)."""
    scores = np.asarray(scores, dtype=np.float64)
    minutes = np.asarray(minutes, dtype=np.float64)
    base = fit_metrics_for_draws(scores, minutes, actual_fpts, actual_minutes,
                                 thresholds)
    fq = _quantiles(scores)
    mq = _quantiles(minutes)
    base.update({
        "fptsMedianMae": abs(fq["q50"] - actual_fpts),
        "fptsCoverage50": float(fq["q25"] <= actual_fpts <= fq["q75"]),
        "fptsCoverage80": float(fq["q10"] <= actual_fpts <= fq["q90"]),
        "fptsWidth50": fq["q75"] - fq["q25"],
        "fptsWidth80": fq["q90"] - fq["q10"],
        "minutesMedianMae": abs(mq["q50"] - actual_minutes),
        "minutesCoverage50": float(mq["q25"] <= actual_minutes <= mq["q75"]),
        "minutesCoverage80": float(mq["q10"] <= actual_minutes <= mq["q90"]),
        "minutesWidth50": mq["q75"] - mq["q25"],
        "minutesWidth80": mq["q90"] - mq["q10"],
        # Tail calibration: nominal 10% lower/upper tails and 5% extremes.
        "fptsBelow10": float(actual_fpts < fq["q10"]),
        "fptsAbove90": float(actual_fpts > fq["q90"]),
        "fptsBelow05": float(actual_fpts < fq["q05"]),
        "fptsAbove95": float(actual_fpts > fq["q95"]),
        "minutesBelow10": float(actual_minutes < mq["q10"]),
        "minutesAbove90": float(actual_minutes > mq["q90"]),
        "minutesBelow05": float(actual_minutes < mq["q05"]),
        "minutesAbove95": float(actual_minutes > mq["q95"]),
    })
    return base


def fit_grid_for_case(base_lines, base_minutes, profile, actual_fpts: float,
                      actual_minutes: float, *, seed: int,
                      d_grid: Sequence[float] = DEFAULT_D_GRID,
                      bounds: Sequence[float] = DEFAULT_BOUNDS,
                      base_scores=None) -> dict:
    """Evaluate one case across the candidate dispersion grid (fit stage).

    ``d == 1.0`` uses the stored base draws directly (raw arm); every other
    factor re-simulates coherent lines from the same profile and seed.
    """
    grid = [float(d) for d in d_grid]
    metrics = {name: [] for name in ("fptsCrps", "minutesCrps", "meanBrier")}
    base_median = float(np.median(base_minutes)) if len(base_minutes) else 0.0
    for factor in grid:
        if abs(factor - 1.0) < 1e-12:
            scores = np.asarray(base_scores, dtype=np.float64) \
                if base_scores is not None else oe.fast_score_lines(
                    list(base_lines), oe.PRIMARY_WEIGHTS)
            minutes = np.asarray(base_minutes, dtype=np.float64)
        else:
            result = transform_draws(
                base_lines, base_minutes, profile, factor, seed=seed,
                bounds=bounds, center=base_median, base_scores=base_scores)
            scores = result["scores"]
            minutes = result["minutes"]
        row = fit_metrics_for_draws(scores, minutes, actual_fpts, actual_minutes)
        for name in metrics:
            metrics[name].append(row[name])
    return metrics


# ---------------------------------------------------------------------------
# Fit: pooled scale, per-cell raw scale, out-of-fold shrinkage selection
# ---------------------------------------------------------------------------


def _metric_array(record: Mapping[str, Any], name: str) -> np.ndarray:
    if "gridMetrics" in record:
        return np.asarray(record["gridMetrics"][name], dtype=np.float64)
    return np.asarray(record[name], dtype=np.float64)


def _interp_metric(d_grid: np.ndarray, values: np.ndarray, factor: float) -> float:
    factor = float(np.clip(factor, float(d_grid[0]), float(d_grid[-1])))
    return float(np.interp(factor, d_grid, np.asarray(values, dtype=np.float64)))


def _weighted_objective(records: Sequence[Mapping[str, Any]], d_grid: np.ndarray,
                        factors: Sequence[float] | None = None,
                        *, use_interp: bool = False,
                        metric_names: Sequence[str] = ("fptsCrps", "minutesCrps")) -> dict:
    """Weighted objective and tie-break Brier for a set of records.

    ``factors`` may give a per-record dispersion factor; when omitted each
    record is evaluated at every grid value (for selecting a single pooled or
    per-cell factor).
    """
    if factors is None:
        n = len(records)
        objective = np.zeros(len(d_grid), dtype=np.float64)
        brier = np.zeros(len(d_grid), dtype=np.float64)
        total = 0.0
        for record in records:
            weight = float(record.get("weight", 1.0))
            total += weight
            for name in metric_names:
                objective += weight * _metric_array(record, name)
            brier += weight * _metric_array(record, "meanBrier")
        if total <= 0:
            return {"objective": objective, "meanBrier": brier,
                    "weightSum": 0.0}
        return {"objective": objective / total, "meanBrier": brier / total,
                "weightSum": float(total)}
    objective = 0.0
    brier = 0.0
    total = 0.0
    for record, factor in zip(records, factors):
        weight = float(record.get("weight", 1.0))
        total += weight
        for name in metric_names:
            objective += weight * _interp_metric(
                d_grid, _metric_array(record, name), factor)
        brier += weight * _interp_metric(d_grid, _metric_array(record, "meanBrier"),
                                         factor)
    if total <= 0:
        return {"objective": float("nan"), "meanBrier": float("nan"),
                "weightSum": 0.0}
    return {"objective": objective / total, "meanBrier": brier / total,
            "weightSum": float(total)}


def _select_grid_factor(records, d_grid: np.ndarray,
                        metric_names=("fptsCrps", "minutesCrps")) -> dict:
    stats = _weighted_objective(records, d_grid, metric_names=metric_names)
    objective = stats["objective"]
    best = int(np.argmin(objective))
    # Tie-break on lower weighted mean Brier (same rule as Task 2 tuning).
    tied = np.flatnonzero(np.abs(objective - objective[best]) <= 1e-12)
    if len(tied) > 1:
        best = int(tied[np.argmin(stats["meanBrier"][tied])])
    return {
        "factor": float(d_grid[best]),
        "gridIndex": int(best),
        "objective": float(objective[best]),
        "meanBrier": float(stats["meanBrier"][best]),
        "atGridBoundary": bool(best == 0 or best == len(d_grid) - 1),
        "weightSum": float(stats["weightSum"]),
    }


def _cell_counts(records: Sequence[Mapping[str, Any]], cell_field: str) -> dict:
    cases: Counter = Counter()
    outcomes: dict[str, set] = defaultdict(set)
    for record in records:
        cell = record.get(cell_field)
        if cell is None:
            continue
        cases[str(cell)] += 1
        outcomes[str(cell)].add(str(record.get("playerGameKey", record.get("caseKey"))))
    return {cell: {"nCases": int(cases[cell]), "nOutcomes": len(outcomes[cell])}
            for cell in cases}


def _cell_raw_factors(records, d_grid, cell_field: str, metric_names) -> dict:
    grouped: dict[str, list] = defaultdict(list)
    for record in records:
        cell = record.get(cell_field)
        if cell is not None:
            grouped[str(cell)].append(record)
    result = {}
    for cell, rows in grouped.items():
        selected = _select_grid_factor(rows, d_grid, metric_names=metric_names)
        result[cell] = selected
    return result


def fit_dispersion(records: Sequence[Mapping[str, Any]], *,
                   d_grid: Sequence[float] = DEFAULT_D_GRID,
                   shrinkage_grid: Sequence[float] = DEFAULT_SHRINKAGE_GRID,
                   fold_split_date: str,
                   cell_field: str = "cell",
                   bins: Mapping[str, Any] = DEFAULT_BINS,
                   bounds: Sequence[float] = DEFAULT_BOUNDS,
                   min_cell_outcomes_for_raw: int = 1,
                   metric_names: Sequence[str] = ("fptsCrps", "minutesCrps"),
                   stratum_axes: Sequence[str] = STRATUM_AXES) -> dict:
    """Fit pooled scale, raw per-cell scales and shrinkage on an earlier fold.

    Chronological design (out-of-fold final-draw residuals):

    * fold A = records with ``targetDate <= fold_split_date``;
    * fold B = records with ``targetDate > fold_split_date``.

    Fold A selects the pooled factor and raw per-cell factors; the shrinkage
    strength ``k`` is selected on fold B only (factors fitted on A; metrics
    interpolated along each case's candidate grid) so the OOF choice is not
    made on the same residuals used to estimate the factors.  Final pooled and
    per-cell factors are then refitted on A + B with the selected ``k``, and
    every sparse cell is shrunk toward the pooled factor with weight
    ``n / (n + k)`` where ``n`` is the cell's distinct-outcome count.
    """
    d_grid_arr = np.asarray([float(d) for d in d_grid], dtype=np.float64)
    k_grid = [float(k) for k in shrinkage_grid]
    all_records = list(records)
    usable = [record for record in all_records
              if not bool(record.get("zeroDispersion", False))]
    zero_dispersion = len(all_records) - len(usable)
    fold_a = [record for record in usable
              if str(record.get("targetDate")) <= str(fold_split_date)]
    fold_b = [record for record in usable
              if str(record.get("targetDate")) > str(fold_split_date)]
    if not fold_a or not fold_b:
        raise ValueError("chronological fold split produced an empty fold")

    # Fold A: pooled and raw per-cell factors.
    pooled_a = _select_grid_factor(fold_a, d_grid_arr, metric_names)
    raw_a = _cell_raw_factors(fold_a, d_grid_arr, cell_field, metric_names)
    counts_a = _cell_counts(fold_a, cell_field)
    counts_b = _cell_counts(fold_b, cell_field)
    counts_all = _cell_counts(all_records, cell_field)

    # OOF shrinkage selection on fold B (factors fitted on A only).
    oof_rows = []
    for k in k_grid:
        factors = []
        fallback_cases = 0
        for record in fold_b:
            cell = record.get(cell_field)
            n_a = counts_a.get(str(cell), {}).get("nOutcomes", 0) if cell is not None else 0
            if cell is None or n_a <= 0 or str(cell) not in raw_a:
                factors.append(pooled_a["factor"])
                fallback_cases += 1
                continue
            raw = raw_a[str(cell)]["factor"]
            weight = n_a / (n_a + k) if (n_a + k) > 0 else 0.0
            factors.append(weight * raw + (1.0 - weight) * pooled_a["factor"])
        stats = _weighted_objective(fold_b, d_grid_arr, factors,
                                    use_interp=True, metric_names=metric_names)
        oof_rows.append({
            "k": float(k),
            "objective": float(stats["objective"]),
            "meanBrier": float(stats["meanBrier"]),
            "fallbackCases": int(fallback_cases),
            "cases": len(fold_b),
        })
    best_oof = min(oof_rows,
                   key=lambda row: (row["objective"], row["meanBrier"]))
    selected_k = float(best_oof["k"])

    # Refit pooled and raw per-cell factors on A + B.
    pooled_all = _select_grid_factor(usable, d_grid_arr, metric_names)
    raw_all = _cell_raw_factors(usable, d_grid_arr, cell_field, metric_names)

    cell_factors: dict[str, dict] = {}
    for cell in sorted(raw_all):
        raw = raw_all[cell]["factor"]
        n_outcomes = counts_all.get(cell, {}).get("nOutcomes", 0)
        n_cases = counts_all.get(cell, {}).get("nCases", 0)
        weight = n_outcomes / (n_outcomes + selected_k) \
            if (n_outcomes + selected_k) > 0 else 0.0
        factor = weight * raw + (1.0 - weight) * pooled_all["factor"]
        cell_factors[cell] = {
            "rawFactor": float(raw),
            "factor": float(factor),
            "nCases": int(n_cases),
            "nOutcomes": int(n_outcomes),
            "shrinkWeight": float(weight),
            "fallbackPooled": False,
            "rawAtGridBoundary": bool(raw_all[cell]["atGridBoundary"]),
            "rawObjective": float(raw_all[cell]["objective"]),
            "nFoldAOutcomes": int(counts_a.get(cell, {}).get("nOutcomes", 0)),
            "nFoldBOutcomes": int(counts_b.get(cell, {}).get("nOutcomes", 0)),
            "rawFactorFoldA": float(raw_a[cell]["factor"]) if cell in raw_a else None,
        }

    # OOF diagnostics for raw-cell (k=0), selected partial and pooled-A.
    oof_selected = next(row for row in oof_rows if row["k"] == selected_k)
    oof_raw = next(row for row in oof_rows if row["k"] == 0.0)
    pooled_a_stats = _weighted_objective(
        fold_b, d_grid_arr, [pooled_a["factor"]] * len(fold_b),
        use_interp=True, metric_names=metric_names)
    oof_pooled = {
        "factor": float(pooled_a["factor"]),
        "objective": float(pooled_a_stats["objective"]),
        "meanBrier": float(pooled_a_stats["meanBrier"]),
    }
    return {
        "schemaVersion": SCHEMA_VERSION,
        "modelVersion": MODEL_VERSION,
        "variant": "partially_pooled",
        "bounds": [float(bounds[0]), float(bounds[1])],
        "dGrid": [float(d) for d in d_grid_arr],
        "shrinkageGrid": [float(k) for k in k_grid],
        "selectedShrinkageK": selected_k,
        "pooledFactor": float(pooled_all["factor"]),
        "pooledFactorFoldA": float(pooled_a["factor"]),
        "pooledFactorFoldB": float(_select_grid_factor(fold_b, d_grid_arr, metric_names)["factor"]),
        "pooledFit": pooled_all,
        "cellFactors": cell_factors,
        "cellField": cell_field,
        "bins": dict(bins),
        "stratumAxes": list(stratum_axes),
        "metricNames": list(metric_names),
        "objectiveRule": (
            "lowest weighted (FPTS CRPS + minutes CRPS); tie-break lower "
            "weighted FPTS mean Brier; weights are case weights normalized "
            "within each fit fold"),
        "foldSplitDate": str(fold_split_date),
        "fit": {
            "allCases": len(all_records),
            "learningCases": len(usable),
            "zeroDispersionExcluded": int(zero_dispersion),
            "foldA": {"endDate": str(fold_split_date), "cases": len(fold_a),
                      "outcomes": len({r.get("playerGameKey") for r in fold_a}),
                      "weightSum": float(sum(float(r.get("weight", 1.0)) for r in fold_a))},
            "foldB": {"startDate": str(fold_split_date), "cases": len(fold_b),
                      "outcomes": len({r.get("playerGameKey") for r in fold_b}),
                      "weightSum": float(sum(float(r.get("weight", 1.0)) for r in fold_b))},
            "all": {"cases": len(usable),
                    "outcomes": len({r.get("playerGameKey") for r in usable}),
                    "weightSum": float(sum(float(r.get("weight", 1.0)) for r in usable))},
        },
        "oof": {
            "shrinkageSelection": oof_rows,
            "selected": oof_selected,
            "rawCellFoldA": {
                "objective": float(oof_raw["objective"]),
                "meanBrier": float(oof_raw["meanBrier"]),
                "fallbackCases": int(oof_raw["fallbackCases"]),
            },
            "pooledFoldA": oof_pooled,
        },
        "rawCellSelectionFoldA": {
            cell: {"factor": float(sel["factor"]),
                   "objective": float(sel["objective"]),
                   "atGridBoundary": bool(sel["atGridBoundary"]),
                   "nOutcomes": int(counts_a.get(cell, {}).get("nOutcomes", 0))}
            for cell, sel in sorted(raw_a.items())
        },
    }


# ---------------------------------------------------------------------------
# Factor lookup for forecasting / evaluation
# ---------------------------------------------------------------------------


def factor_for_strata(params: Mapping[str, Any], strata: Mapping[str, Any], *,
                      variant: str = "partially_pooled",
                      fixed_factor: float = TASK2_FIXED_FACTOR) -> dict:
    """Resolve the dispersion factor for one case from fitted params."""
    if variant == "raw":
        return {"factor": 1.0, "source": "raw", "cell": None, "shrinkWeight": 0.0}
    if variant == "pooled":
        return {"factor": float(params["pooledFactor"]), "source": "pooled",
                "cell": None, "shrinkWeight": 0.0}
    if variant == "task2_fixed":
        return {"factor": float(fixed_factor), "source": "task2_fixed",
                "cell": None, "shrinkWeight": 0.0}
    if variant in ("partially_pooled", "partially_pooled_rest_gap"):
        cell_field = "restCell" if variant.endswith("rest_gap") else "cell"
        cell = strata.get(cell_field)
        cells = params.get("cellFactors") or {}
        if cell is not None and str(cell) in cells:
            row = cells[str(cell)]
            return {
                "factor": float(row["factor"]),
                "source": "cell" if not row.get("fallbackPooled") else "pooled_fallback",
                "cell": str(cell),
                "shrinkWeight": float(row.get("shrinkWeight", 0.0)),
            }
        return {"factor": float(params["pooledFactor"]),
                "source": "pooled_fallback",
                "cell": None if cell is None else str(cell),
                "shrinkWeight": 0.0}
    raise ValueError(f"unknown dispersion variant: {variant!r}")


# ---------------------------------------------------------------------------
# Aggregation helpers for reported tables
# ---------------------------------------------------------------------------


def aggregate_metrics(case_metrics: Sequence[Mapping[str, Any]],
                      weights: Sequence[float],
                      names: Sequence[str] | None = None) -> dict:
    """Weighted means of per-case metrics with counts and weight sum."""
    weights = np.asarray(weights, dtype=np.float64)
    if not len(case_metrics):
        return {"cases": 0, "weightSum": 0.0}
    if names is None:
        names = sorted({key for row in case_metrics for key in row})
    out: dict[str, Any] = {"cases": len(case_metrics),
                           "weightSum": float(weights.sum())}
    for name in names:
        values = np.asarray([row.get(name, np.nan) for row in case_metrics],
                            dtype=np.float64)
        mask = np.isfinite(values)
        if not mask.any():
            out[name] = None
            continue
        out[name] = float((values[mask] * weights[mask]).sum()
                          / max(weights[mask].sum(), 1e-12))
    return out


def aggregate_variant_diagnostics(diagnostics: Sequence[Mapping[str, Any]],
                                  weights: Sequence[float]) -> dict:
    """Weighted summary of transform diagnostics (drift, bound hits, zero)."""
    weights = np.asarray(weights, dtype=np.float64)
    if not len(diagnostics):
        return {"cases": 0}
    out: dict[str, Any] = {"cases": len(diagnostics),
                           "weightSum": float(weights.sum())}

    def wmean(key):
        values = np.asarray([float(row.get(key, 0.0)) for row in diagnostics],
                            dtype=np.float64)
        return float((values * weights).sum() / max(weights.sum(), 1e-12))

    def count(key):
        return int(sum(1 for row in diagnostics if row.get(key)))

    out.update({
        "zeroDispersionCases": count("zeroDispersion"),
        "casesAnyLowerBoundDraw": count("lowerBoundDraws"),
        "casesAnyUpperBoundDraw": count("upperBoundDraws"),
        "casesAnyLowerClip": count("lowerClippedDraws"),
        "casesAnyUpperClip": count("upperClippedDraws"),
        "casesAnyBaseLowerBoundDraw": count("baseLowerBoundDraws"),
        "casesAnyBaseUpperBoundDraw": count("baseUpperBoundDraws"),
        "lowerBoundDraws": int(sum(int(row.get("lowerBoundDraws", 0)) for row in diagnostics)),
        "upperBoundDraws": int(sum(int(row.get("upperBoundDraws", 0)) for row in diagnostics)),
        "lowerClippedDraws": int(sum(int(row.get("lowerClippedDraws", 0)) for row in diagnostics)),
        "upperClippedDraws": int(sum(int(row.get("upperClippedDraws", 0)) for row in diagnostics)),
        "baseLowerBoundDraws": int(sum(int(row.get("baseLowerBoundDraws", 0)) for row in diagnostics)),
        "baseUpperBoundDraws": int(sum(int(row.get("baseUpperBoundDraws", 0)) for row in diagnostics)),
        "totalDraws": int(sum(int(row.get("drawCount", 0)) for row in diagnostics)),
        "meanMedianShift": wmean("medianShift"),
        "meanAbsMedianShift": wmean("absMedianShift"),
        "maxAbsMedianShift": max(float(row.get("absMedianShift", 0.0)) for row in diagnostics),
        "casesMedianShiftGt0_5": int(sum(
            1 for row in diagnostics if float(row.get("absMedianShift", 0.0)) > 0.5)),
        "maxNewMinutes": max(float(row.get("newMax", 0.0)) for row in diagnostics),
        "minNewMinutes": min(float(row.get("newMin", 0.0)) for row in diagnostics),
    })
    return out


def base_draw_diagnostics(base_minutes: Sequence[float],
                          base_scores: Sequence[float] | None = None) -> dict:
    """Baseline diagnostics (bounds contact, spread) for one untransformed case."""
    m = np.asarray(base_minutes, dtype=np.float64)
    if not len(m):
        return {"drawCount": 0, "zeroDispersion": True}
    base_range = float(m.max() - m.min())
    return {
        "drawCount": int(len(m)),
        "baseMin": float(m.min()),
        "baseMax": float(m.max()),
        "baseMedian": float(np.median(m)),
        "baseRange": base_range,
        "zeroDispersion": bool(base_range <= 1e-9),
        "baseLowerBoundDraws": int(np.sum(m <= DEFAULT_BOUNDS[0] + 1e-9)),
        "baseUpperBoundDraws": int(np.sum(m >= DEFAULT_BOUNDS[1] - 1e-9)),
        "baseAbove48Draws": int(np.sum(m > 48.0)),
    }


__all__ = [
    "DEFAULT_ARMS", "DEFAULT_BINS", "DEFAULT_BOUNDS", "DEFAULT_D_GRID",
    "DEFAULT_SHRINKAGE_GRID", "HISTORY_BINS", "LEAD_BINS", "LINE_FIELDS",
    "MODEL_VERSION", "REST_BINS", "ROLE_BINS", "SCHEMA_VERSION",
    "STRATUM_AXES", "TASK2_FIXED_FACTOR", "TAIL_LEVELS", "VARIANTS",
    "aggregate_metrics", "aggregate_variant_diagnostics",
    "base_draw_diagnostics", "compact_profile", "factor_for_strata",
    "fit_dispersion", "fit_grid_for_case", "fit_metrics_for_draws",
    "full_metrics_for_draws", "history_depth_for", "lead_hours_for",
    "overtime_flags", "profile_from_json", "rescore_lines",
    "role_uncertainty_for", "strata_for", "transform_draws",
    "verify_rescoring",
]
