"""Part II task 6: boosted non-shooting count heads (OREB/DREB/AST/STL/BLK/TOV).

Separate exposure-weighted Poisson HistGradientBoosting heads estimate
per-minute rates from pregame features; counts are simulated on exposures
supplied through the shared Part II exposure contract with stat-specific
Gamma-Poisson dispersion.  Optional verified opportunity denominators are
trained as separately labelled opportunity heads (events per verified
opportunity exposure plus a pregame denominator forecast distribution); when
no verified/forecastable denominator exists the per-minute head is retained.

This module is experimental and inactive: no default forecast, service or API
path imports or calls it.  Raw count draws are only written when an explicit
CLI/API output path is requested.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import pickle
import platform
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from . import ml_features as mf
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import model as model_module
from . import opportunity_denominator as od
from . import replay_origin as replay
from . import scoring_line as sl

# A16a compatibility bump: scores/minutes validation and minute-weighted
# configurations are now part of the count component contract.  Legacy fitted
# task 6 artifacts remain readable for A16b real-head integration.
MODULE_VERSION = "part2-task6-ml-counts-2"
CANDIDATE_ID = "boosted_poisson_count_heads"
CANDIDATE_VERSION = "part2-task6-counts-2"
ARTIFACT_KIND = "part2-task6-count-head-artifact-1"
LEGACY_MODULE_VERSIONS = ("part2-task6-ml-counts-1",)
LEGACY_CANDIDATE_VERSIONS = ("part2-task6-counts-1",)
OUTPUT_KIND = "rescoreable_box"


def _is_status_override_case(case):
    coverage = case.get("coverage") if isinstance(case, dict) else None
    if isinstance(coverage, dict) and coverage.get("statusOverride") is True:
        return True
    if isinstance(case, dict) and (
            case.get("statusOverride") is True
            or case.get("officialZeroOverride") is True):
        return True
    known = case.get("knownStatus") if isinstance(case, dict) else None
    if isinstance(known, dict):
        if known.get("override") is True:
            return True
        category = str(known.get("category") or known.get("raw") or "").strip().casefold()
        if category in mf.OVERRIDE_STATUSES:
            return True
    return False


COUNT_STATS = ("oreb", "dreb", "ast", "stl", "blk", "tov")
SHAPE_GRID = (2.0, 5.0, 10.0, 25.0, 100.0, math.inf)
SHAPE_GRID_LABELS = (2.0, 5.0, 10.0, 25.0, 100.0, "inf")
DEFAULT_HGB_PARAMS = {
    "loss": "poisson",
    "learning_rate": 0.05,
    "max_iter": 200,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "max_bins": 255,
}
HGB_TUNING_GRID = (
    {"max_leaf_nodes": 15, "min_samples_leaf": 40},
    {"max_leaf_nodes": 31, "min_samples_leaf": 40},
    {"max_leaf_nodes": 15, "min_samples_leaf": 80},
    {"max_leaf_nodes": 31, "min_samples_leaf": 80},
)
MODEL_SEED = 20261220
PRIOR_SHAPE = 3.0
PRIOR_EXPOSURE_MINUTES = 180.0
MIN_GROUP_WEIGHT = 60.0
DISPERSION_SHRINK_WEIGHT = 200.0
MIN_OPPORTUNITY_ROWS = 8
OPPORTUNITY_DENOMINATOR_SHAPE = 25.0
MAX_RATE_PER_MINUTE = 1.0e4
MAX_MEAN_COUNT = 1.0e12

# Stable stream tags: adding or reordering heads must not change another
# head's stream.  Tags are deliberately explicit (never enumerate()).
STAT_STREAM_TAGS = {
    "oreb": 601, "dreb": 602, "ast": 603,
    "stl": 604, "blk": 605, "tov": 606,
}
BASELINE_ROLE_STREAM_TAGS = {
    "oreb": 701, "dreb": 702, "ast": 703,
    "stl": 704, "blk": 705, "tov": 706,
}
BASELINE_HIST_STREAM_TAGS = {
    "oreb": 801, "dreb": 802, "ast": 803,
    "stl": 804, "blk": 805, "tov": 806,
}
OPPORTUNITY_DENOM_STREAM_TAGS = {
    "oreb": 901, "dreb": 902, "ast": 903,
    "stl": 904, "blk": 905, "tov": 906,
}
EXPOSURE_STREAM_TAG = 950

DEFAULT_RATES_PER_MINUTE = {
    "oreb": 0.10 / 36.0,
    "dreb": 0.28 / 36.0,
    "ast": 0.24 / 36.0,
    "stl": 0.07 / 36.0,
    "blk": 0.04 / 36.0,
    "tov": 0.13 / 36.0,
}

# C20 source-native verified opportunity denominator configuration.  Only
# canonical game-count denominator fields are accepted at the outcome root;
# per-stat shorthand is confined to a clearly typed opportunity-evidence
# record with source proof and explicit units.  Per-100 opponent features are
# retained only as origin-known predictors / per-minute fallback, never
# interchanged with game-count denominators and never converted without
# independently verified possession exposure and a documented formula.
OPPORTUNITY_DENOMINATOR_CONTRACT_VERSION = od.CONTRACT_VERSION
OPPORTUNITY_SPECS = {
    "oreb": {
        "key": "reboundChances", "denominator": "reboundChances",
        "feature": None,
        "aliases": (),
        "prohibitedAliases": ("rebound_chances", "reboundChancesPer100"),
        "unit": "game_count",
        "unitSemantics": "nonnegative_integer_count_per_player_game",
        "scope": "player_game",
        "teamGame": False,
        "sourceNativeField": "reboundChances",
        "definitionVersion": od.DENOMINATOR_DEFINITION_VERSION,
        "contractVersion": od.CONTRACT_VERSION,
        "eventSubsetOfOpportunity": True,
        "sharedWith": ("dreb",),
        "describeSharedDefinition": (
            "shared total player-game rebound chances; oreb and dreb are "
            "separate subsets with events-per-shared-total conversion context"),
        "description": "verified rebound chances",
    },
    "dreb": {
        "key": "reboundChances", "denominator": "reboundChances",
        "feature": None,
        "aliases": (),
        "prohibitedAliases": ("rebound_chances", "reboundChancesPer100"),
        "unit": "game_count",
        "unitSemantics": "nonnegative_integer_count_per_player_game",
        "scope": "player_game",
        "teamGame": False,
        "sourceNativeField": "reboundChances",
        "definitionVersion": od.DENOMINATOR_DEFINITION_VERSION,
        "contractVersion": od.CONTRACT_VERSION,
        "eventSubsetOfOpportunity": True,
        "sharedWith": ("oreb",),
        "describeSharedDefinition": (
            "shared total player-game rebound chances; oreb and dreb are "
            "separate subsets with events-per-shared-total conversion context"),
        "description": "verified rebound chances",
    },
    "ast": {
        "key": "potentialAssists", "denominator": "potentialAssists",
        "feature": None,
        "aliases": (),
        "prohibitedAliases": ("potential_assists", "potentialAssistsPer100"),
        "unit": "game_count",
        "unitSemantics": "nonnegative_integer_count_per_player_game",
        "scope": "player_game",
        "teamGame": False,
        "sourceNativeField": "potentialAssists",
        "definitionVersion": od.DENOMINATOR_DEFINITION_VERSION,
        "contractVersion": od.CONTRACT_VERSION,
        "eventSubsetOfOpportunity": True,
        "sharedWith": (),
        "description": "verified potential assists",
    },
    "stl": {
        "key": "opponentLiveBallTurnovers",
        "denominator": "opponentLiveBallTurnovers",
        "feature": "opp_live_ball_turnovers_committed_per100",
        "aliases": (),
        "prohibitedAliases": ("opponentLiveBallTurnoversPer100",
                              "opp_live_ball_turnovers_committed_per100"),
        "unit": "game_count",
        "unitSemantics": "nonnegative_integer_count_per_opponent_team_game",
        "scope": "opponent_team_game",
        "teamGame": True,
        "sourceNativeField": "opponentLiveBallTurnovers",
        "definitionVersion": od.DENOMINATOR_DEFINITION_VERSION,
        "contractVersion": od.CONTRACT_VERSION,
        "eventSubsetOfOpportunity": True,
        "sharedWith": (),
        "description": "opposing live-ball turnovers",
    },
    "blk": {
        "key": "opponentNearRimFga",
        "denominator": "opponentNearRimFga",
        "feature": "opp_near_rim_fga_per100",
        "aliases": (),
        "prohibitedAliases": ("opponentNearRimFgaPer100",
                              "opp_near_rim_fga_per100"),
        "unit": "game_count",
        "unitSemantics": "nonnegative_integer_count_per_opponent_team_game",
        "scope": "opponent_team_game",
        "teamGame": True,
        "sourceNativeField": "opponentNearRimFga",
        "definitionVersion": od.DENOMINATOR_DEFINITION_VERSION,
        "contractVersion": od.CONTRACT_VERSION,
        "eventSubsetOfOpportunity": True,
        "sharedWith": (),
        "description": "opposing near-rim attempts",
    },
}
# Turnovers have no verified opportunity denominator in the task 6 list.
OPPORTUNITY_SPECS["tov"] = {
    "key": None, "denominator": None, "feature": None, "aliases": (),
    "prohibitedAliases": (),
    "unit": None, "scope": None, "teamGame": None,
    "definitionVersion": od.DENOMINATOR_DEFINITION_VERSION,
    "contractVersion": od.CONTRACT_VERSION,
    "description": "per-minute only (no verified opportunity denominator)",
}

NON_COUNT_REQUIRED_FIELDS = (
    "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "pf", "tf", "ff",
)


# ---------------------------------------------------------------------------
# Shape / JSON helpers
def shape_label(shape):
    if shape is None:
        return "inf"
    value = float(shape)
    if math.isinf(value):
        return "inf"
    if value <= 0 or not math.isfinite(value):
        raise ValueError("dispersion shape must be positive finite or infinity")
    return value


def shape_value(label):
    if label is None or label == "inf" or label == "infinity" or label == "poisson":
        return math.inf
    value = float(label)
    if value <= 0 or not math.isfinite(value):
        raise ValueError("dispersion shape label must be positive finite or 'inf'")
    return value


def _safe_float(value, default=None):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def _json_clean(value):
    """Recursively convert numpy scalars/arrays and non-finite floats safely."""
    if isinstance(value, dict):
        return {str(k): _json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_clean(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        if math.isnan(value):
            return None
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _stream_rng(seed, *tags):
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be non-negative")
    entropy = [seed & ((1 << 64) - 1), *[int(tag) for tag in tags]]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def stat_rng(seed, stat):
    if stat not in STAT_STREAM_TAGS:
        raise ValueError(f"unsupported count stat: {stat!r}")
    return _stream_rng(seed, STAT_STREAM_TAGS[stat])


# ---------------------------------------------------------------------------
# Case / feature helpers
def role_group(case):
    strata = case.get("strata") or {}
    role = str(strata.get("roleBucket") or "").strip().lower()
    history = str(strata.get("historyBucket") or "").strip().lower()
    if history == "zero" or role == "unknown_zero_history":
        return "zero_history"
    if role == "starter":
        return "starter"
    if role == "bench":
        return "bench"
    if role in ("role_unknown", "unknown", ""):
        return "role_unknown"
    return role


def history_bucket(case):
    strata = case.get("strata") or {}
    return str(strata.get("historyBucket") or "unknown").strip().lower()


def dispersion_group(case):
    return f"{role_group(case)}:{history_bucket(case)}"


def resolve_feature_columns(feature_columns=None, feature_level="full"):
    if feature_columns is None:
        columns = mf.feature_columns(feature_level)
    else:
        columns = [str(column) for column in feature_columns]
    seen = set()
    result = []
    for column in columns:
        if column in seen:
            continue
        if column not in mf.FEATURE_INDEX:
            raise ValueError(f"unknown pregame feature column: {column!r}")
        seen.add(column)
        result.append(column)
    if not result:
        raise ValueError("at least one pregame feature column is required")
    return result


def case_feature_row(case, columns):
    values = case.get("features")
    if values is None:
        return None
    if isinstance(values, dict):
        return np.asarray([_safe_float(values.get(column), np.nan)
                           for column in columns], dtype=np.float32)
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError("case features must be one-dimensional")
    if len(arr) == len(mf.FEATURE_COLUMNS):
        index = [mf.FEATURE_INDEX[column] for column in columns]
        return arr[index].astype(np.float32)
    if len(arr) == len(columns):
        return arr.astype(np.float32)
    raise ValueError(
        f"case feature vector length {len(arr)} matches neither shared schema "
        f"({len(mf.FEATURE_COLUMNS)}) nor selected columns ({len(columns)})")


def case_feature_value(case, column):
    """Read one pregame feature value from a shared-schema case, safely."""
    values = case.get("features")
    if values is None:
        return None
    if isinstance(values, dict):
        return _safe_float(values.get(column))
    if column not in mf.FEATURE_INDEX:
        return None
    arr = np.asarray(values, dtype=float)
    index = mf.FEATURE_INDEX[column]
    if len(arr) == len(mf.FEATURE_COLUMNS):
        return _safe_float(arr[index])
    # A short vector is ambiguous for named lookup; only map when the caller
    # passed exactly the shared schema or a dict.
    return None


def feature_matrix(cases, columns):
    matrix = np.full((len(cases), len(columns)), np.nan, dtype=np.float32)
    for row_index, case in enumerate(cases):
        row = case_feature_row(case, columns)
        if row is not None:
            matrix[row_index] = row
    return matrix


def _case_weight(case, override=None):
    if override is not None:
        weight = _safe_float(override)
    else:
        weight = _safe_float(case.get("caseWeight"), 1.0)
    if weight is None or weight <= 0:
        return None
    return float(weight)


def _minutes(outcome):
    if outcome.get("playedVerified") is not True:
        return None
    if outcome.get("positiveMinutes") is False:
        return None
    try:
        minutes = sl.validate_minutes_value(
            outcome.get("minutes"), label="outcome minutes", allow_zero=True)
    except (TypeError, ValueError, sl.ScoringLineError):
        return None
    if minutes <= 0:
        return None
    return float(minutes)


def _canonical_box(outcome):
    """Validate/resolve one outcome box through the central A16a contract.

    Supplied count values, aliases, shooting/points/rebound/miss identities and
    duplicated derived fields are validated centrally.  Missing non-owned or
    discipline fields remain absent (A17 semantics); malformed supplied boxes
    are treated as unavailable on filtering/fit/evaluation paths.
    """
    box = outcome.get("boxScore")
    if not isinstance(box, dict):
        return None
    try:
        canonical = sl.validate_scoring_line(
            box, require_complete=False, context="count outcome boxScore")
    except sl.ScoringLineError:
        return None
    return dict(canonical)


def outcome_count(outcome, stat):
    box = _canonical_box(outcome)
    if box is None or stat not in box or box[stat] is None:
        return None
    value = _safe_float(box[stat])
    if value is None or value < 0 or abs(value - round(value)) > 1e-6:
        return None
    return int(round(value))


def outcome_opportunity_exposure(outcome, stat, *, cutoff=None,
                                 source_verifier=None,
                                 require_independent_source=False):
    """Return verified realized opportunity exposure from an outcome, if any.

    C20: requires a structured, source-bound opportunity record with explicit
    game-count units and canonical identity; never falls back to the realized
    target-stat field, legacy aliases or per-100 rate fields.  Genuine
    zero-opportunity / zero-event rows return ``0.0`` (informative zero);
    impossible/invalid values return ``None``.  Only training
    targets/denominators read this; it is never a predictor.
    """
    if not isinstance(outcome, dict):
        return None
    result = od.inspect_opportunity_evidence(
        outcome, stat, cutoff=cutoff, strict_availability=cutoff not in (
            None, ""),
        source_verifier=source_verifier,
        allow_fixture=True,
        require_independent_source=require_independent_source)
    if not result.get("eligible"):
        return None
    return float(result["exposure"])


# ---------------------------------------------------------------------------
# Count distribution utilities
def nb2_logpmf(y, mean, shape):
    """Log pmf of the Gamma-Poisson (NB2) predictive count distribution.

    ``mean`` may be a scalar/array.  ``shape`` is the Gamma shape (dispersion
    concentration); ``inf`` is the Poisson limit.  Vectorized over ``mean``.
    """
    from scipy.special import gammaln

    y = int(y)
    if y < 0:
        return -math.inf
    mu = np.asarray(mean, dtype=float)
    mu = np.where(np.isfinite(mu), np.maximum(mu, 0.0), 0.0)
    safe = np.maximum(mu, 1e-300)
    y_log_fact = gammaln(y + 1.0)
    if shape is None or math.isinf(float(shape)):
        result = y * np.log(safe) - mu - y_log_fact
        if y == 0:
            result = np.where(mu <= 0, 0.0, -mu)
        return result
    k = float(shape)
    if k <= 0 or not math.isfinite(k):
        raise ValueError("shape must be positive finite or infinity")
    result = (gammaln(y + k) - gammaln(k) - y_log_fact
              - k * np.log1p(mu / k)
              + y * (np.log(safe) - np.log(k + safe)))
    return result


def _nb2_logscore_matrix(actuals, means, shape):
    """Log pmf matrix [N, D] for Gamma-Poisson (or Poisson) observations.

    ``actuals`` is a length-N vector of nonnegative integer counts, ``means``
    a [N, D] matrix of conditional means and ``shape`` a scalar Gamma shape
    (``inf`` -> Poisson limit).
    """
    from scipy.special import gammaln

    y = np.asarray(actuals, dtype=float).reshape(-1, 1)
    mu = np.asarray(means, dtype=float)
    if mu.ndim == 1:
        mu = mu[:, None]
    if mu.ndim != 2 or mu.shape[0] != y.shape[0]:
        raise ValueError("mean matrix rows must align with actual counts")
    mu = np.where(np.isfinite(mu), np.maximum(mu, 1e-300), 1e-300)
    y_fact = gammaln(y + 1.0)
    if shape is None or math.isinf(float(shape)):
        return y * np.log(mu) - mu - y_fact
    k = float(shape)
    if k <= 0 or not math.isfinite(k):
        raise ValueError("shape must be positive finite or infinity")
    return (gammaln(y + k) - gammaln(k) - y_fact
            - k * np.log1p(mu / k)
            + y * (np.log(mu) - np.log(k + mu)))


def count_logscore_array(actuals, means, shape):
    """Vectorized log pmf of observed integer counts under NB2/Gamma-Poisson."""
    return _nb2_logscore_matrix(actuals, means, shape)[:, 0]


def mixture_logscore_array(actuals, mean_draws, shape):
    """Per-case log score of the predictive mixture over sampled exposures.

    For each case the predictive pmf is the equal-weight mixture of the
    conditional Gamma-Poisson (NB2) pmfs at each sampled exposure/denominator
    draw.  ``shape`` is a scalar or length-N order-preserving array of Gamma
    shapes (``inf`` = Poisson).  A 1-D ``mean_draws`` vector is treated as a
    single conditional mean per case.
    """
    y = np.asarray(actuals, dtype=float).reshape(-1)
    mu = np.asarray(mean_draws, dtype=float)
    if mu.ndim == 1:
        mu = mu[:, None]
    if mu.ndim != 2 or mu.shape[0] != len(y):
        raise ValueError("mean_draws must align with actual counts")
    n = len(y)
    if n == 0:
        return np.zeros(0, dtype=float)
    if shape is None:
        shape_array = np.full(n, math.inf, dtype=float)
    else:
        shape_array = np.asarray(shape, dtype=float)
        if shape_array.ndim == 0:
            shape_array = np.full(n, float(shape_array), dtype=float)
        elif shape_array.ndim != 1 or len(shape_array) != n:
            raise ValueError("dispersion shapes must be scalar or length N")
    result = np.empty(n, dtype=float)
    for value in np.unique(shape_array):
        indices = np.flatnonzero(shape_array == value)
        terms = _nb2_logscore_matrix(y[indices], mu[indices],
                                     float(value) if math.isfinite(value) else math.inf)
        max_terms = np.max(terms, axis=1)
        finite = np.isfinite(max_terms)
        out = np.full(len(indices), -math.inf, dtype=float)
        if finite.any():
            scaled = np.exp(terms[finite] - max_terms[finite, None])
            out[finite] = max_terms[finite] + np.log(np.mean(scaled, axis=1))
        result[indices] = out
    return result


def _mixture_zero_one_probs(mean_draws, shape):
    """Return analytic mixture [N] (P1+, P2+) over sampled exposure draws."""
    mu = np.asarray(mean_draws, dtype=float)
    if mu.ndim == 1:
        mu = mu[:, None]
    if mu.ndim != 2:
        raise ValueError("mean_draws must be 1-D or 2-D")
    mu = np.where(np.isfinite(mu), np.maximum(mu, 0.0), 0.0)
    n = mu.shape[0]
    if n == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    if shape is None:
        shape_array = np.full(n, math.inf, dtype=float)
    else:
        shape_array = np.asarray(shape, dtype=float)
        if shape_array.ndim == 0:
            shape_array = np.full(n, float(shape_array), dtype=float)
        elif shape_array.ndim != 1 or len(shape_array) != n:
            raise ValueError("dispersion shapes must be scalar or length N")
    p0 = np.empty_like(mu, dtype=float)
    p1 = np.empty_like(mu, dtype=float)
    for value in np.unique(shape_array):
        rows = np.flatnonzero(shape_array == value)
        block = mu[rows]
        if math.isinf(float(value)):
            log_p0 = -block
            p0_block = np.exp(log_p0)
            p1_block = p0_block * block
        else:
            k = float(value)
            if k <= 0 or not math.isfinite(k):
                raise ValueError("shape must be positive finite or infinity")
            p0_block = np.exp(-k * np.log1p(block / k))
            p1_block = p0_block * (k * block / (k + block))
        p0[rows] = p0_block
        p1[rows] = p1_block
    return (np.clip(np.mean(1.0 - p0, axis=1), 0.0, 1.0),
            np.clip(np.mean(1.0 - p0 - p1, axis=1), 0.0, 1.0))


def nb2_zero_one_probs(mean, shape):
    """Return (P0, P1) arrays for Gamma-Poisson/NB2 or Poisson."""
    mu = np.asarray(mean, dtype=float)
    mu = np.where(np.isfinite(mu), np.maximum(mu, 0.0), 0.0)
    if shape is None or math.isinf(float(shape)):
        p0 = np.exp(-mu)
        p1 = p0 * mu
        return p0, p1
    k = float(shape)
    if k <= 0 or not math.isfinite(k):
        raise ValueError("shape must be positive finite or infinity")
    log_p0 = -k * np.log1p(mu / k)
    p0 = np.exp(log_p0)
    p1 = p0 * (k * mu / (k + mu))
    return p0, p1


def mixture_prediction_summary(mean_draws, shape, actual):
    """Exact predictive summary conditional on sampled exposure/denominator draws.

    ``mean_draws`` is the conditional Poisson mean for each sampled exposure
    draw; mixing over those draws with Gamma-Poisson dispersion ``shape`` gives
    the conditional count predictive distribution for a case.
    """
    mu = np.asarray(mean_draws, dtype=float)
    if mu.ndim != 1 or not len(mu):
        raise ValueError("mean_draws must be a non-empty 1D array")
    mu = np.where(np.isfinite(mu), np.maximum(mu, 0.0), 0.0)
    p1_plus_arr, p2_plus_arr = _mixture_zero_one_probs(mu[None, :], shape)
    p1_plus = float(p1_plus_arr[0])
    p2_plus = float(p2_plus_arr[0])
    log_score = float(mixture_logscore_array(
        np.asarray([actual], dtype=float), mu[None, :], shape)[0])
    return {
        "expectedCount": float(np.mean(mu)),
        "p1Plus": p1_plus,
        "p2Plus": p2_plus,
        "logScore": log_score,
        "meanDraws": mu,
    }


def gamma_poisson_draws(mean, shape, rng):
    """Draw nonnegative integer counts for conditional means and shape."""
    mu = np.asarray(mean, dtype=float)
    mu = np.where(np.isfinite(mu), np.maximum(mu, 0.0), 0.0)
    mu = np.minimum(mu, MAX_MEAN_COUNT)
    if shape is None or math.isinf(float(shape)):
        lam = mu
    else:
        k = float(shape)
        if k <= 0 or not math.isfinite(k):
            raise ValueError("shape must be positive finite or infinity")
        multiplier = rng.gamma(shape=k, scale=1.0 / k, size=len(mu))
        lam = mu * multiplier
        lam = np.where(np.isfinite(lam), np.maximum(lam, 0.0), 0.0)
        lam = np.minimum(lam, MAX_MEAN_COUNT)
    counts = rng.poisson(lam)
    return np.asarray(counts, dtype=np.int64)


def sample_poisson_draws(mean, rng):
    mu = np.asarray(mean, dtype=float)
    mu = np.where(np.isfinite(mu), np.maximum(mu, 0.0), 0.0)
    return np.asarray(rng.poisson(np.minimum(mu, MAX_MEAN_COUNT)), dtype=np.int64)


# ---------------------------------------------------------------------------
# Role-pooled Gamma-Poisson prior / baseline
class RolePooledGammaPoisson:
    """Role-pooled empirical-Bayes Gamma-Poisson rates.

    Used both as the task 6 fallback/zero-target role prior and as the existing
    role-pooled Gamma-Poisson comparator.  For each role ``r`` and stat:
      lambda ~ Gamma(shape_r, rate_r), Y | m ~ Poisson(m * lambda)
    where shape_r = events_r + PRIOR_SHAPE and
    rate_r = minutes_r + PRIOR_SHAPE / pooled_rate.
    """

    def __init__(self, *, prior_shape=PRIOR_SHAPE,
                 prior_exposure_minutes=PRIOR_EXPOSURE_MINUTES,
                 default_rates=None):
        self.prior_shape = float(prior_shape)
        self.prior_exposure_minutes = float(prior_exposure_minutes)
        self.default_rates = dict(default_rates or DEFAULT_RATES_PER_MINUTE)
        self.params = {}
        self.fitted_rows = 0
        self.training_cutoff = None

    @classmethod
    def from_arrays(cls, roles, minutes, weights, counts, *, stats=COUNT_STATS,
                    cutoff=None, **kwargs):
        model = cls(**kwargs)
        model._fit_arrays(roles, minutes, weights, counts, stats=stats,
                          cutoff=cutoff)
        return model

    def _fit_arrays(self, roles, minutes, weights, counts, *, stats=COUNT_STATS,
                    cutoff=None):
        minutes = np.asarray(minutes, dtype=float)
        weights = np.asarray(weights, dtype=float)
        counts = np.asarray(counts, dtype=float)
        role_list = [str(role) for role in roles]
        if counts.ndim != 2 or counts.shape[1] != len(stats):
            raise ValueError("count matrix must be [rows, stats]")
        self.fitted_rows = int(len(minutes))
        self.training_cutoff = cutoff
        for stat_index, stat in enumerate(stats):
            default_rate = float(self.default_rates.get(stat, 1e-3))
            role_events = defaultdict(float)
            role_minutes = defaultdict(float)
            role_rows = defaultdict(int)
            total_events = 0.0
            total_minutes = 0.0
            for row_index in range(len(minutes)):
                count = counts[row_index, stat_index]
                minute = minutes[row_index]
                weight = weights[row_index]
                if (not math.isfinite(count) or count < 0 or
                        not math.isfinite(minute) or minute <= 0 or
                        not math.isfinite(weight) or weight <= 0):
                    continue
                role = role_list[row_index]
                role_events[role] += float(weight) * float(count)
                role_minutes[role] += float(weight) * float(minute)
                role_rows[role] += 1
                total_events += float(weight) * float(count)
                total_minutes += float(weight) * float(minute)
            pooled_rate = (
                (total_events + self.prior_exposure_minutes * default_rate)
                / (total_minutes + self.prior_exposure_minutes))
            pooled_rate = max(pooled_rate, 1e-12)
            pooled_shape = total_events + self.prior_shape
            pooled_rate_param = total_minutes + self.prior_shape / pooled_rate
            pooled_mean_rate = pooled_shape / pooled_rate_param
            role_params = {}
            for role in sorted(set(role_list) | set(role_events)):
                events = role_events.get(role, 0.0)
                parameter_minutes = role_minutes.get(role, 0.0)
                shape = events + self.prior_shape
                rate_param = parameter_minutes + self.prior_shape / pooled_rate
                role_params[role] = {
                    "shape": float(shape),
                    "rateParam": float(rate_param),
                    "meanRatePerMinute": float(shape / rate_param),
                    "trainingEvents": float(events),
                    "trainingMinutes": float(parameter_minutes),
                    "trainingRows": int(role_rows.get(role, 0)),
                }
            self.params[stat] = {
                "defaultRatePerMinute": float(default_rate),
                "pooledRatePerMinute": float(pooled_rate),
                "pooled": {
                    "shape": float(pooled_shape),
                    "rateParam": float(pooled_rate_param),
                    "meanRatePerMinute": float(pooled_mean_rate),
                    "trainingEvents": float(total_events),
                    "trainingMinutes": float(total_minutes),
                },
                "roles": role_params,
            }
        return self

    def params_for(self, stat, case):
        if stat not in self.params:
            raise ValueError(f"no role prior fitted for {stat}")
        entry = self.params[stat]
        role = role_group(case)
        if role in entry["roles"]:
            return dict(entry["roles"][role]), role
        return dict(entry["pooled"]), "__pooled__"

    def mean_rate(self, stat, case):
        params, role = self.params_for(stat, case)
        return params["meanRatePerMinute"], role, params

    def predict_mean_draws(self, stat, case, exposure):
        minutes = np.asarray(exposure["gameMinutes"], dtype=float)
        mean_rate, _, _ = self.mean_rate(stat, case)
        return mean_rate * minutes

    def predict_draws(self, stat, case, exposure, seed, *,
                      stream_tags=None):
        minutes = np.asarray(exposure["gameMinutes"], dtype=float)
        params, role = self.params_for(stat, case)
        tags = stream_tags or BASELINE_ROLE_STREAM_TAGS
        if stat not in tags:
            raise ValueError(f"missing baseline stream tag for {stat}")
        rng = _stream_rng(seed, tags[stat])
        lam = params["meanRatePerMinute"] * minutes
        return gamma_poisson_draws(lam, params["shape"], rng), role

    def metadata(self):
        return {
            "source": "role_pooled_gamma_poisson_prior",
            "priorShape": self.prior_shape,
            "priorExposureMinutes": self.prior_exposure_minutes,
            "fittedRows": self.fitted_rows,
            "trainingCutoff": self.training_cutoff,
            "stats": _json_clean(self.params),
        }


# ---------------------------------------------------------------------------
# Historical role/minute-band count baseline
HISTORICAL_MINUTE_BAND_EDGES = (8.0, 16.0, 24.0, 32.0)


def historical_minute_band(minutes):
    values = np.asarray(minutes, dtype=float)
    band = np.digitize(values, HISTORICAL_MINUTE_BAND_EDGES)
    return np.clip(band, 0, len(HISTORICAL_MINUTE_BAND_EDGES)).astype(int)


class HistoricalCountBaseline:
    """Empirical historical count distributions by role and minute band.

    Donor rows are unique played training outcomes (deduplicated by outcomeId,
    so repeated forecast origins never triple-count one game).  Each exposure
    draw maps to a minute band and samples that role/band empirical count
    distribution.  If a role/band cell is empty, it shrinks to the role pool,
    then the all-role pool.  This is the non-parametric historical comparator.
    """

    def __init__(self, *, stats=COUNT_STATS, minute_edges=HISTORICAL_MINUTE_BAND_EDGES):
        self.stats = tuple(stats)
        self.minute_edges = tuple(float(x) for x in minute_edges)
        self.max_support = {}
        self.pmf = {}
        self.donor_counts = {}
        self.training_cutoff = None
        self.donor_outcomes = 0

    @classmethod
    def fit(cls, cases, outcomes, *, case_weights=None, stats=COUNT_STATS,
            cutoff=None, roles_by_outcome=None):
        baseline = cls(stats=stats)
        baseline._fit(cases, outcomes, case_weights=case_weights, cutoff=cutoff,
                      roles_by_outcome=roles_by_outcome)
        return baseline

    def _fit(self, cases, outcomes, *, case_weights=None, cutoff=None,
             roles_by_outcome=None):
        n_bands = len(self.minute_edges) + 1
        counts_by_cell = {
            role: [[[] for _ in range(n_bands)] for _ in self.stats]
            for role in ()
        }
        role_map = defaultdict(lambda: [[[] for _ in range(n_bands)]
                                        for _ in self.stats])
        pooled_cell = [[[] for _ in range(n_bands)] for _ in self.stats]
        seen_outcomes = set()
        for index, case in enumerate(cases):
            outcome_id = case.get("outcomeId")
            if outcome_id in seen_outcomes:
                continue
            outcome = outcomes.get(outcome_id)
            if not isinstance(outcome, dict):
                continue
            minutes = _minutes(outcome)
            if minutes is None:
                continue
            box = _canonical_box(outcome)
            if box is None:
                continue
            counts = []
            valid = True
            for stat in self.stats:
                value = box.get(stat)
                value = _safe_float(value)
                if value is None or value < 0 or abs(value - round(value)) > 1e-6:
                    valid = False
                    break
                counts.append(int(round(value)))
            if not valid:
                continue
            seen_outcomes.add(outcome_id)
            role = (roles_by_outcome or {}).get(outcome_id) or role_group(case)
            band = int(historical_minute_band([minutes])[0])
            for stat_index, count in enumerate(counts):
                role_map[role][stat_index][band].append(count)
                pooled_cell[stat_index][band].append(count)
        self.donor_outcomes = len(seen_outcomes)
        self.training_cutoff = cutoff
        # Build support and smoothed empirical pmfs (Laplace 0.5 for log score).
        for stat_index, stat in enumerate(self.stats):
            all_counts = [count for band in pooled_cell[stat_index]
                          for count in band]
            max_support = max(all_counts) if all_counts else 0
            support = max(1, int(max_support))
            self.max_support[stat] = support

            def make_pmf(counts_list):
                if not counts_list:
                    return None
                counts_arr = np.clip(np.asarray(counts_list, dtype=int),
                                     0, support)
                pmf = np.bincount(counts_arr, minlength=support + 1).astype(float)
                # Small symmetric Laplace smoothing keeps unseen count values
                # finite under log score without overwhelming sparse cells.
                pmf = pmf + 0.5
                return pmf / float(pmf.sum())

            pooled_pmf_by_band = [
                make_pmf(pooled_cell[stat_index][band])
                for band in range(n_bands)
            ]
            pooled_all = make_pmf([
                count for band in pooled_cell[stat_index] for count in band
            ])
            if pooled_all is None:
                pooled_all = np.zeros(support + 1, dtype=float)
                pooled_all[0] = 1.0
            for band in range(n_bands):
                if pooled_pmf_by_band[band] is None:
                    pooled_pmf_by_band[band] = pooled_all
            pooled_stack = np.stack(pooled_pmf_by_band, axis=0)
            role_pmfs = {}
            for role, role_cells in role_map.items():
                bands = []
                for band in range(n_bands):
                    pmf = make_pmf(role_cells[stat_index][band])
                    bands.append(pmf if pmf is not None else pooled_stack[band])
                role_pmfs[role] = np.stack(bands, axis=0)
            self.pmf[stat] = {"__pooled__": pooled_stack, **role_pmfs}
            self.donor_counts[stat] = int(len(all_counts))
        return self

    def _pmf_stack(self, stat, case):
        stacks = self.pmf[stat]
        role = role_group(case)
        if role in stacks:
            return stacks[role]
        return stacks["__pooled__"]

    def mixture_pmf_for_exposure(self, stat, case, exposure):
        minutes = np.asarray(exposure["gameMinutes"], dtype=float)
        bands = historical_minute_band(minutes)
        stack = self._pmf_stack(stat, case)
        n_bands = stack.shape[0]
        weights = np.bincount(bands, minlength=n_bands).astype(float)
        weights = weights / max(weights.sum(), 1.0)
        return weights @ stack

    def predict_draws(self, stat, case, exposure, seed, *,
                      stream_tags=None):
        minutes = np.asarray(exposure["gameMinutes"], dtype=float)
        bands = historical_minute_band(minutes)
        stack = self._pmf_stack(stat, case)
        tags = stream_tags or BASELINE_HIST_STREAM_TAGS
        rng = _stream_rng(seed, tags[stat])
        support = np.arange(stack.shape[1], dtype=np.int64)
        draws = np.zeros(len(minutes), dtype=np.int64)
        for band in np.unique(bands):
            mask = bands == band
            pmf = stack[int(band)]
            pmf = pmf / max(pmf.sum(), 1e-12)
            # Inverse-CDF sampling is deterministic and avoids per-draw loops.
            draws[mask] = support[np.searchsorted(
                np.cumsum(pmf), rng.random(int(mask.sum())), side="right")]
            draws[mask] = np.minimum(draws[mask], support[-1])
        return draws, role_group(case)

    def summary_for_case(self, stat, case, exposure, actual):
        pmf = self.mixture_pmf_for_exposure(stat, case, exposure)
        support = np.arange(len(pmf), dtype=float)
        mean = float(np.dot(pmf, support))
        p0 = float(pmf[0]) if len(pmf) else 0.0
        p1 = float(pmf[1]) if len(pmf) > 1 else 0.0
        p1_plus = float(np.clip(1.0 - p0, 0.0, 1.0))
        p2_plus = float(np.clip(1.0 - p0 - p1, 0.0, 1.0))
        y = int(actual)
        prob = float(pmf[y]) if y < len(pmf) else 0.0
        log_score = math.log(max(prob, 1e-6))
        # Exact discrete CRPS from the mixture pmf over finite support; when an
        # observed count lies beyond stored support the constant tail terms add
        # (y - support - 1) to the finite-support sum.
        cdf = np.cumsum(pmf)
        indicator = (y <= support).astype(float)
        crps = float(np.sum((cdf - indicator) ** 2))
        if y > support[-1]:
            crps += float(y - int(support[-1]) - 1)
        return {
            "expectedCount": mean, "p1Plus": p1_plus, "p2Plus": p2_plus,
            "logScore": log_score, "crps": crps, "pmfSupport": int(len(pmf)),
        }

    def metadata(self):
        return {
            "source": "historical_role_minute_band_count_baseline",
            "minuteBandEdges": list(self.minute_edges),
            "donorOutcomes": self.donor_outcomes,
            "trainingCutoff": self.training_cutoff,
            "supportByStat": dict(self.max_support),
            "donorCountsByStat": dict(self.donor_counts),
            "logScoreFloor": 1e-6,
        }


# ---------------------------------------------------------------------------
# Shared exposure adapter
def _validate_case_identity(case):
    required = ("caseId", "outcomeId", "playerId", "gameId", "origin")
    for field in required:
        value = case.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"case missing identity field {field}")


def validate_exposure_for_case(case, exposure, *, expected_draw_count=None):
    """Validate a shared exposure fixture and bind it to this case identity.

    Alternative exposures for another case are rejected, never substituted.
    """
    _validate_case_identity(case)
    identity = {field: case[field]
                for field in ("caseId", "outcomeId", "playerId", "gameId", "origin")}
    result = mr.validate_exposure_fixture(
        exposure, expected_identity=identity,
        expected_draw_count=expected_draw_count)
    if expected_draw_count is not None and exposure.get("drawCount") != expected_draw_count:
        raise ValueError("exposure drawCount mismatch")
    return result


def _pregame_expected_minutes(case):
    for column in ("hmm_predictive_p50", "hmm_expected_minutes",
                   "ew_minutes_mean", "hist_minutes_mean_l8",
                   "hist_minutes_mean_l3", "hist_minutes_mean_l20",
                   "current_team_minutes_mean"):
        value = case_feature_value(case, column)
        if value is not None and value > 0:
            return min(float(value), 47.0), column
    history_zero = case_feature_value(case, "history_zero")
    if history_zero is not None and history_zero >= 0.5:
        return 12.0, "history_zero_default"
    return 18.0, "fallback_default_minutes"


def _generated_exposure_arrays(case, *, draw_count=320, seed=None):
    """Return deterministic pregame-only stand-in exposure arrays.

    Shared by ``generated_exposure_fixture`` and the standalone evaluator so
    evaluation uses exactly the same generated minutes a forecast would use.
    """
    _validate_case_identity(case)
    n = int(draw_count)
    if n <= 0:
        raise ValueError("draw_count must be positive")
    if seed is None:
        seed = int(case.get("seed", 0))
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be non-negative")
    rng = _stream_rng(seed, EXPOSURE_STREAM_TAG)
    base, source_column = _pregame_expected_minutes(case)
    p10 = case_feature_value(case, "hmm_predictive_p10")
    p90 = case_feature_value(case, "hmm_predictive_p90")
    if p10 is not None and p90 is not None and p90 > p10:
        sigma = max((p90 - p10) / 2.563, 3.0)
    else:
        sigma = max(0.38 * base, 4.0)
    regulation = np.clip(rng.normal(base, sigma, size=n), 1.0, 48.0)
    ot_rate = case_feature_value(case, "quarter_ot_game_rate")
    if ot_rate is None:
        ot_rate = 0.05
    ot_rate = float(np.clip(ot_rate, 0.0, 0.35))
    plays_ot = rng.random(n) < ot_rate
    overtime = np.zeros(n, dtype=float)
    if plays_ot.any():
        periods = rng.choice([1, 1, 1, 1, 2], size=int(plays_ot.sum()))
        overtime[plays_ot] = 5.0 * periods
    game = regulation + overtime
    return {
        "gameMinutes": game, "regulationMinutes": regulation,
        "overtimeMinutes": overtime, "seed": seed,
        "sourceColumn": source_column,
        "sourceFlags": "generated_pregame_exposure_fallback_not_task4",
    }


def generated_exposure_fixture(case, *, draw_count=320, seed=None):
    """Deterministic pregame-only stand-in exposure for standalone evaluation.

    This is NOT task 4's exposure head.  It exists so tasks 5-6 can validate
    contracts and count models before task 4 is available; every stand-in draw
    carries an explicit generated fallback source flag.  Only pregame case
    features are used (never realized target minutes).
    """
    _validate_case_identity(case)
    arrays = _generated_exposure_arrays(
        case, draw_count=draw_count, seed=seed)
    n = int(draw_count)
    seed = int(arrays["seed"])
    source_column = arrays["sourceColumn"]
    game = arrays["gameMinutes"]
    regulation = arrays["regulationMinutes"]
    overtime = arrays["overtimeMinutes"]
    case_id = case["caseId"]
    fixture = {
        "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "fixtureVersion": "part2-task6-generated-exposure-fallback-1",
        "caseId": case_id,
        "outcomeId": case["outcomeId"], "playerId": case["playerId"],
        "gameId": case["gameId"], "origin": case["origin"],
        "seed": seed, "drawCount": n,
        "gameMinutes": [float(x) for x in game],
        "regulationMinutes": [float(x) for x in regulation],
        "overtimeMinutes": [float(x) for x in overtime],
        "scenarioIds": [f"{case_id}::draw::{i:04d}" for i in range(n)],
        "fallbackFlags": [True] * n,
        "sourceFlags": ["generated_pregame_exposure_fallback_not_task4"] * n,
        "periodProfiles": None,
        "rng": {
            "algorithm": "numpy.random.Generator(PCG64)",
            "seed": seed, "stream": "part2-task6-generated-exposure-fallback-1",
            "deterministic": True,
        },
        "provenance": {
            "source": "task6_generated_pregame_exposure_fallback",
            "notTask4": True,
            "expectedMinutesFeature": source_column,
            "note": ("stand-in exposure for standalone task 6 development "
                     "validation; replace with task 4 real exposure output"),
        },
    }
    validate_exposure_for_case(case, fixture, expected_draw_count=n)
    return fixture


# ---------------------------------------------------------------------------
# Component assembly
def assemble_box_fields(count_fields, draw_count, base_fields=None):
    """Combine owned count heads with optional non-count base fields.

    Count heads own oreb/dreb/ast/stl/blk/tov; base fields (shooting/discipline
    from task 5/7) must not contain those stats or their aliases.  Aliases in
    base fields are resolved once through the shared resolver; output keys are
    canonical.  rebounds are computed as oreb + dreb (never split/subtracted).
    """
    for stat in COUNT_STATS:
        values = np.asarray(count_fields[stat])
        if values.ndim != 1 or len(values) != draw_count:
            raise ValueError(f"count field {stat} must have length N")
        if values.dtype.kind not in "iu" or np.any(values < 0):
            raise ValueError(f"count field {stat} must be nonnegative integers")
    if base_fields is not None:
        if not isinstance(base_fields, dict):
            raise ValueError("base_fields must be a mapping")
        for key in base_fields:
            canonical = model_module.ALIASES.get(str(key), str(key))
            if canonical in COUNT_STATS or canonical == "reb":
                raise ValueError(
                    f"base_fields must not include owned count/rebound field {key!r}")
    combined = {}
    for field in NON_COUNT_REQUIRED_FIELDS:
        combined[field] = np.zeros(draw_count, dtype=np.int64)
    if base_fields:
        for key, values in base_fields.items():
            arr = np.asarray(values)
            if arr.ndim != 1 or len(arr) != draw_count:
                raise ValueError(f"base field {key} must have length N={draw_count}")
            if arr.dtype.kind not in "iu":
                if arr.dtype.kind == "f" and np.all(np.isfinite(arr)) and \
                        np.all(arr == np.floor(arr)):
                    arr = arr.astype(np.int64)
                else:
                    raise ValueError(f"base field {key} must contain integers")
            if np.any(arr < 0):
                raise ValueError(f"base field {key} must be nonnegative")
            combined[str(key)] = arr.astype(np.int64)
    for stat in COUNT_STATS:
        combined[stat] = np.asarray(count_fields[stat], dtype=np.int64)
    resolved = mr.resolve_component_fields(combined)
    fields = dict(resolved["fields"])
    fields["reb"] = fields["oreb"] + fields["dreb"]
    # Re-validate the reb identity and all canonical fields.
    validated = mr.resolve_component_fields(fields)
    return validated["fields"]


# ---------------------------------------------------------------------------
# Dispersion selection on development predictions
def select_dispersion_grid(stat, means, actuals, weights, groups, *,
                           grid=SHAPE_GRID,
                           shrink_weight=DISPERSION_SHRINK_WEIGHT,
                           min_group_weight=MIN_GROUP_WEIGHT):
    """Select per-stat and role-history shrunk Gamma shape by count log score.

    ``means`` are per-case conditional count means ``rate * exposure`` for
    each sampled exposure draw ``[N, D]`` (a 1-D vector is treated as one
    conditional mean per case), ``actuals`` observed counts, ``weights`` case
    weights and ``groups`` role-history labels.  The log score for each shape
    is the exact log of the equal-weight mixture predictive pmf over sampled
    exposures.  Pooled shape minimizes weighted mean negative log score over
    the candidate grid; group scores are shrunk to the pooled score profile
    with weight ``shrink_weight``.
    """
    means = np.asarray(means, dtype=float)
    if means.ndim == 1:
        means = means[:, None]
    if means.ndim != 2:
        raise ValueError("dispersion means must be [N] or [N, D]")
    actuals = np.asarray(actuals, dtype=float)
    weights = np.asarray(weights, dtype=float)
    groups = [str(group) for group in groups]
    if not (means.shape[0] == len(actuals) == len(weights) == len(groups)):
        raise ValueError("dispersion selection arrays must align")
    mask = (np.all(np.isfinite(means), axis=1) & np.isfinite(actuals)
            & np.isfinite(weights) & (weights > 0) & (actuals >= 0))
    means, actuals, weights = means[mask], actuals[mask], weights[mask]
    groups = [group for group, keep in zip(groups, mask) if keep]
    if not len(means):
        return {
            "pooledShape": "inf", "groupShapes": {},
            "selectionMethod": "no_development_observations_default_poisson",
            "lossByShape": {}, "selectedGroupCounts": {},
        }
    y = np.rint(actuals).astype(float)
    total_weight = float(np.sum(weights))
    term_cache = {}
    losses = {}
    for shape in grid:
        terms = mixture_logscore_array(y, means, shape)
        term_cache[shape_label(shape)] = terms
        losses[shape_label(shape)] = float(
            -np.sum(weights * terms) / total_weight)
    pooled_label = min(losses, key=lambda label: losses[label])
    # Shrunk role-history group selection.
    group_indices = defaultdict(list)
    for index, group in enumerate(groups):
        group_indices[group].append(index)
    group_shapes = {}
    group_counts = {}
    for group in sorted(group_indices):
        indices = np.asarray(group_indices[group], dtype=int)
        group_weight = float(weights[indices].sum())
        group_counts[group] = {
            "cases": int(len(indices)), "weightSum": group_weight,
        }
        if group_weight < min_group_weight:
            group_shapes[group] = pooled_label
            continue
        group_losses = {}
        for shape in grid:
            label = shape_label(shape)
            terms = term_cache[label][indices]
            own_loss = float(-np.sum(weights[indices] * terms) / group_weight)
            shrunk = ((group_weight * own_loss + shrink_weight * losses[label])
                      / (group_weight + shrink_weight))
            group_losses[label] = shrunk
        group_shapes[group] = min(group_losses,
                                  key=lambda label: group_losses[label])
    return {
        "pooledShape": pooled_label,
        "groupShapes": group_shapes,
        "selectionMethod": "development_weighted_count_log_score_shrunk_to_pooled",
        "lossByShape": losses,
        "shrinkWeight": float(shrink_weight),
        "minGroupWeight": float(min_group_weight),
        "selectedGroupCounts": group_counts,
    }


# ---------------------------------------------------------------------------
# HGB helpers
def _hgb_params(overrides=None):
    params = dict(DEFAULT_HGB_PARAMS)
    if overrides:
        params.update(overrides)
    return params


def _make_hgb(params, seed=MODEL_SEED):
    from sklearn.ensemble import HistGradientBoostingRegressor
    options = dict(params)
    options.setdefault("loss", "poisson")
    options.setdefault("early_stopping", False)
    options.setdefault("random_state", int(seed) % (2 ** 31 - 1))
    return HistGradientBoostingRegressor(**options)


def _fit_poisson_hgb(features, targets, weights, params, seed=MODEL_SEED):
    estimator = _make_hgb(params, seed=seed)
    estimator.fit(features, np.asarray(targets, dtype=float),
                  sample_weight=np.asarray(weights, dtype=float))
    return estimator


def _predict_rates(estimator, features):
    raw = np.asarray(estimator.predict(features), dtype=float)
    return raw.reshape(-1)


def _clip_predicted_rate(rate):
    if rate is None or not math.isfinite(rate) or rate < 0:
        return None
    return float(min(max(rate, 1e-12), MAX_RATE_PER_MINUTE))


def _pregame_mean_minutes_estimate(case):
    base, _ = _pregame_expected_minutes(case)
    ot_rate = case_feature_value(case, "quarter_ot_game_rate")
    if ot_rate is None:
        ot_rate = 0.05
    ot_rate = float(np.clip(ot_rate, 0.0, 0.35))
    # Expected overtime minutes: 5 min for regulation ties, ~20% double OT.
    return float(base + ot_rate * 6.0)


# ---------------------------------------------------------------------------
# Fitted count head model / shared candidate
class CountHeadModel:
    """Boosted non-shooting count heads candidate (experimental/inactive)."""

    candidateId = CANDIDATE_ID
    candidateVersion = CANDIDATE_VERSION
    outputKind = OUTPUT_KIND

    def __init__(self, *, feature_level="full", feature_columns=None,
                 hgb_params=None, dispersion_config=None, seed=MODEL_SEED,
                 exposure_by_case=None, tuning_metadata=None,
                 opportunity_min_rows=MIN_OPPORTUNITY_ROWS):
        self.feature_level = feature_level
        self.firewall_columns = feature_columns
        self.hgb_params = _hgb_params(hgb_params)
        self.seed = int(seed)
        self.exposure_by_case = dict(exposure_by_case or {})
        self.tuning_metadata = copy.deepcopy(tuning_metadata or {})
        self.opportunity_min_rows = int(opportunity_min_rows)
        self.feature_columns = resolve_feature_columns(
            feature_columns, feature_level=feature_level)
        self.models = {}
        self.modes = {stat: "unfitted" for stat in COUNT_STATS}
        self.stat_metadata = {}
        self.opportunity_heads = {}
        self.opportunity_metadata = {}
        self.opportunity_ledger = None
        self.opportunity_ledger_binding = None
        self.opportunity_summary_data = {}
        self.opportunity_evidence_kind = None
        self.opportunity_authority = False
        self.opportunity_ledger_validated = False
        self.opportunity_authority_claimed = False
        self.opportunity_authority_verified = False
        self.opportunity_authority_reason = None
        self.role_prior = None
        self.dispersion = self._normalize_dispersion(dispersion_config)
        self.training_cutoff = None
        self.fit_manifest = None
        self._fit_execution_timestamp = None
        self._artifact_available_at = None
        self.trained_rows = 0
        self.training_metadata = {}
        self.source_versions = {}
        self.scoring_weights = None
        self.moduleVersion = MODULE_VERSION
        self.candidateVersion = CANDIDATE_VERSION
        self.fitted = False

    # -- dispersion config -------------------------------------------------
    def _normalize_dispersion(self, config):
        if not config:
            return {
                "grid": [shape_label(value) for value in SHAPE_GRID],
                "stats": {stat: {
                    "pooledShape": "inf", "groupShapes": {},
                    "selectionMethod": "default_poisson_until_tuned",
                    "lossByShape": {}, "selectedGroupCounts": {},
                } for stat in COUNT_STATS},
            }
        stats = {}
        raw_stats = config.get("stats", config)
        for stat in COUNT_STATS:
            entry = raw_stats.get(stat, {})
            pooled = entry.get("pooledShape", "inf")
            shape_value(pooled)
            group_shapes = {}
            for group, label in (entry.get("groupShapes") or {}).items():
                shape_value(label)
                group_shapes[str(group)] = str(label) if shape_label(label) == "inf" else shape_label(label)
            stats[stat] = {
                "pooledShape": shape_label(shape_value(pooled)),
                "groupShapes": group_shapes,
                "selectionMethod": entry.get("selectionMethod", "provided"),
                "lossByShape": _json_clean(entry.get("lossByShape") or {}),
                "selectedGroupCounts": _json_clean(
                    entry.get("selectedGroupCounts") or {}),
                "shrinkWeight": _safe_float(entry.get("shrinkWeight")),
                "minGroupWeight": _safe_float(entry.get("minGroupWeight")),
            }
        return {
            "grid": [_json_clean(x) for x in config.get("grid",
                                                       [shape_label(v) for v in SHAPE_GRID])],
            "stats": stats,
        }

    def set_dispersion_config(self, config):
        self.dispersion = self._normalize_dispersion(config)

    def effective_shape(self, stat, case):
        entry = self.dispersion["stats"][stat]
        group = dispersion_group(case)
        if group in entry["groupShapes"]:
            label = entry["groupShapes"][group]
            source = "fitted_role_history_group"
        else:
            label = entry["pooledShape"]
            source = "fitted_pooled"
        return shape_value(label), label, group, source

    # -- fit ---------------------------------------------------------------
    def _eligible_training_rows(self, training_cases, training_outcomes,
                                case_weights=None, *, cutoff=None,
                                opportunity_evidence=None,
                                opportunity_source_verifier=None):
        if isinstance(training_outcomes, dict):
            outcome_map = training_outcomes
        else:
            outcome_map = {record["outcomeId"]: record
                           for record in (training_outcomes or [])
                           if isinstance(record, dict) and record.get("outcomeId")}
        if case_weights is not None and len(case_weights) != len(training_cases):
            raise ValueError("case_weights must align with training_cases")
        supplied_opportunity = _outcome_map(opportunity_evidence) \
            if opportunity_evidence is not None else {}
        rejection_reasons = {stat: {} for stat in COUNT_STATS}
        eligible_rows_by_stat = {stat: 0 for stat in COUNT_STATS}
        informative_zero_by_stat = {stat: 0 for stat in COUNT_STATS}
        evidence_kinds = Counter()
        rows = []
        ledger_entries = []
        for index, case in enumerate(training_cases):
            outcome_id = case.get("outcomeId")
            outcome = outcome_map.get(outcome_id)
            if not isinstance(outcome, dict):
                continue
            minutes = _minutes(outcome)
            if minutes is None:
                continue
            weight_override = (case_weights[index]
                               if case_weights is not None else None)
            weight = _case_weight(case, weight_override)
            if weight is None:
                continue
            box = _canonical_box(outcome)
            if box is None:
                continue
            counts = np.full(len(COUNT_STATS), np.nan, dtype=float)
            for stat_index, stat in enumerate(COUNT_STATS):
                value = _safe_float(box.get(stat))
                if (value is not None and value >= 0 and
                        abs(value - round(value)) <= 1e-6):
                    counts[stat_index] = float(round(value))
            opportunity = {}
            opportunity_reasons = {}
            opportunity_meta = {}
            extra_claims = []
            supplied = supplied_opportunity.get(str(outcome_id))
            if isinstance(supplied, dict) and supplied is not outcome:
                extra_claims.append((
                    "supplied_opportunity_evidence", supplied))
            for stat_index, stat in enumerate(COUNT_STATS):
                if not (OPPORTUNITY_SPECS.get(stat) or {}).get("key"):
                    continue
                realized = (int(round(counts[stat_index]))
                            if np.isfinite(counts[stat_index]) else None)
                evidence = od.resolve_opportunity_stat_evidence(
                    outcome, stat, claims=extra_claims,
                    cutoff=cutoff, strict_availability=cutoff not in (
                        None, ""),
                    source_verifier=opportunity_source_verifier,
                    realized_event_count=realized,
                    allow_fixture=True,
                    require_independent_source=True)
                if evidence.get("eligible"):
                    opportunity[stat] = float(evidence["exposure"])
                    opportunity_meta[stat] = evidence
                    eligible_rows_by_stat[stat] += 1
                    if evidence.get("informativeZero"):
                        informative_zero_by_stat[stat] += 1
                    evidence_kinds[str(evidence.get("evidenceKind"))] += 1
                    entry = od.ledger_entry(
                        evidence, outcome_id=str(outcome_id),
                        outcome=outcome, cutoff=cutoff)
                    ledger_entries.append(entry)
                else:
                    reason = str(evidence.get("reason"))
                    opportunity_reasons[stat] = reason
                    rejection_reasons[stat][reason] = rejection_reasons[
                        stat].get(reason, 0) + 1
            rows.append({
                "case": case, "outcome": outcome, "outcomeId": outcome_id,
                "minutes": float(minutes), "caseWeight": float(weight),
                "counts": counts, "opportunity": opportunity,
                "opportunityReasons": opportunity_reasons,
                "opportunityEvidence": opportunity_meta,
                "role": role_group(case),
                "dispersionGroup": dispersion_group(case),
            })
        if ledger_entries:
            ledger = od.build_opportunity_consumed_ledger(
                ledger_entries, fit_cutoff=cutoff,
                rejection_reasons=rejection_reasons)
        else:
            ledger = od.build_opportunity_consumed_ledger(
                [], fit_cutoff=cutoff,
                rejection_reasons=rejection_reasons)
        self.opportunity_ledger = ledger
        self.opportunity_ledger_binding = od.ledger_binding_summary(ledger)
        any_fixture = any(stat_entry.get("fixtureRows", 0)
                          for stat_entry in ledger["byStat"].values())
        any_authoritative = any(stat_entry.get("authoritativeRows", 0)
                                for stat_entry in ledger["byStat"].values())
        if not ledger["entryCount"]:
            evidence_kind = (
                "unverified_real_claim" if any(
                    rejection_reasons[stat].get("opportunity_source_unverified", 0)
                    for stat in COUNT_STATS) else "unspecified")
        elif any_fixture and not any_authoritative:
            evidence_kind = "synthetic_fixture"
        elif any_fixture and any_authoritative:
            evidence_kind = "mixed_fixture_and_verified"
        else:
            evidence_kind = "verified_real"
        self.opportunity_evidence_kind = evidence_kind
        self.opportunity_authority = bool(
            any_authoritative and not any_fixture)
        self.opportunity_ledger_validated = True
        self.opportunity_authority_claimed = bool(self.opportunity_authority)
        self.opportunity_authority_verified = bool(self.opportunity_authority)
        self.opportunity_authority_reason = None
        self.opportunity_summary_data = {
            "contractVersion": od.CONTRACT_VERSION,
            "denominatorContracts": od.denominator_contracts_summary(),
            "rowCountSeen": len(training_cases),
            "rowsWithAnyOpportunityEvidence": sum(
                1 for case in training_cases
                if od.has_opportunity_evidence(
                    outcome_map.get(case.get("outcomeId")) or {})),
            "eligibleRowsByStat": eligible_rows_by_stat,
            "verifiedRowsByStat": {
                stat: int(eligible_rows_by_stat[stat] - informative_zero_by_stat[stat])
                for stat in COUNT_STATS},
            "informativeZeroRowsByStat": informative_zero_by_stat,
            "rejectedReasonsByStat": rejection_reasons,
            "evidenceKinds": dict(evidence_kinds),
            "evidenceKind": evidence_kind,
            "opportunityAuthority": self.opportunity_authority,
            "authoritativeOpportunitySourceAvailableInRepository": (
                od.AUTHORITATIVE_OPPORTUNITY_SOURCE_AVAILABLE),
            "ledgerSha256": ledger["ledgerSha256"],
            "entriesSha256": ledger["entriesSha256"],
            "tableAvailable": bool(ledger["entryCount"] > 0),
            "verifiedAvailable": bool(any(
                eligible_rows_by_stat[stat] > 0 for stat in COUNT_STATS)),
            "source": "outcome_opportunity_exposure_as_of_fit_cutoff",
        }
        return rows, outcome_map

    def fit(self, training_cases, training_outcomes, *, case_weights=None,
            feature_columns=None, scoring_weights=None,
            training_cutoff=None, metadata=None, opportunity_evidence=None,
            opportunity_source_verifier=None):
        if feature_columns is not None:
            columns = resolve_feature_columns(feature_columns)
        elif self.firewall_columns is not None:
            columns = resolve_feature_columns(self.firewall_columns)
        else:
            columns = self.feature_columns
        self.feature_columns = columns
        if scoring_weights is not None:
            self.scoring_weights = dict(scoring_weights)
        if training_cutoff in (None, "") or replay.is_placeholder_cutoff(training_cutoff):
            raise ValueError(
                "count model fit requires a resolvable non-placeholder training_cutoff")
        try:
            cutoff_res = replay.resolve_cutoff(
                training_cutoff, label="count model training_cutoff")
        except ValueError as error:
            raise ValueError(str(error)) from error
        cutoff_latest = cutoff_res["latestIncludedDate"]
        for case in training_cases:
            day = str(case.get("targetDate", ""))[:10]
            if day and day > cutoff_latest:
                raise ValueError(
                    f"training case targetDate {day} exceeds training_cutoff "
                    f"{cutoff_res['value']}")
        outcome_map_input = (training_outcomes if isinstance(training_outcomes, dict)
                             else {record.get("outcomeId"): record
                                   for record in (training_outcomes or [])
                                   if isinstance(record, dict)})
        training_case_ids = {str(case.get("outcomeId")) for case in training_cases}
        for oid in training_case_ids:
            outcome = outcome_map_input.get(oid)
            if isinstance(outcome, dict):
                day = str(outcome.get("targetDate", ""))[:10]
                if day and day > cutoff_latest:
                    raise ValueError(
                        f"training outcome targetDate {day} exceeds training_cutoff "
                        f"{cutoff_res['value']}")
        rows, _ = self._eligible_training_rows(
            training_cases, training_outcomes, case_weights=case_weights,
            cutoff=cutoff_res["value"],
            opportunity_evidence=opportunity_evidence,
            opportunity_source_verifier=opportunity_source_verifier)
        self.trained_rows = len(rows)
        training_cutoff = cutoff_res["value"]
        self.training_cutoff = training_cutoff
        self._fit_execution_timestamp = datetime.now(timezone.utc).isoformat()
        self._artifact_available_at = None
        used_outcome_ids = sorted({str(row["outcomeId"]) for row in rows
                                   if row.get("outcomeId") not in (None, "")})
        used_dates = sorted({
            str(row["case"].get("targetDate", ""))[:10]
            for row in rows if str(row["case"].get("targetDate", ""))[:10]})
        artifact_cutoffs = None
        if isinstance(metadata, dict):
            tuning_meta = metadata.get("tuningMetadata") or metadata.get("tuning")
            if isinstance(tuning_meta, dict):
                proto = tuning_meta.get("protocol") if isinstance(
                    tuning_meta.get("protocol"), dict) else {}
                fold_dates = []
                for key in ("developmentFoldDates", "tuningFoldDates"):
                    for entry in proto.get(key) or []:
                        if isinstance(entry, dict) and entry.get("validationEnd"):
                            fold_dates.append(str(entry["validationEnd"])[:10])
                if fold_dates:
                    artifact_cutoffs = {"dispersion_reference": max(fold_dates)}
        try:
            self.fit_manifest = mr.make_consumer_fit_manifest(
                model_version=self.candidateVersion,
                training_cutoff=training_cutoff,
                training_outcome_ids=used_outcome_ids,
                training_outcome_date_range=(
                    {"from": used_dates[0], "to": used_dates[-1]}
                    if used_dates else None),
                feature_version=mf.FEATURE_VERSION,
                preprocessing_version="count_heads_preprocessing_1",
                calibration_version="none",
                artifact_cutoffs=artifact_cutoffs,
                execution_timestamp=self._fit_execution_timestamp,
                extra={
                    "opportunityConsumedLedger": copy.deepcopy(
                        self.opportunity_ledger),
                    "opportunityConsumedLedgerSha256": (
                        self.opportunity_ledger.get("ledgerSha256")
                        if self.opportunity_ledger else None),
                    "opportunityEvidenceKind": self.opportunity_evidence_kind,
                    "opportunityAuthority": bool(self.opportunity_authority),
                },
                context="count model fit")
        except mr.ConsumerEvidenceError as error:
            raise ValueError(str(error)) from error
        source_versions = {}
        for case in training_cases:
            versions = case.get("sourceVersions")
            if isinstance(versions, dict) and versions:
                source_versions.update(versions)
                if len(source_versions) >= 3:
                    break
        source_versions.update({
            "featureVersion": mf.FEATURE_VERSION,
            "countsModuleVersion": self.moduleVersion,
            "candidateVersion": self.candidateVersion,
        })
        self.source_versions = _json_clean(source_versions)

        # Role-pooled prior uses all played rows (with zeros retained).
        roles = [row["role"] for row in rows]
        minutes = np.asarray([row["minutes"] for row in rows], dtype=float)
        weights = np.asarray([row["caseWeight"] for row in rows], dtype=float)
        counts = (np.stack([row["counts"] for row in rows], axis=0)
                  if rows else np.zeros((0, len(COUNT_STATS)), dtype=float))
        self.role_prior = RolePooledGammaPoisson.from_arrays(
            roles, minutes, weights, counts, cutoff=training_cutoff)
        features = (feature_matrix([row["case"] for row in rows], columns)
                    if rows else np.zeros((0, len(columns)), dtype=np.float32))

        requested_hgb = self.hgb_params
        if isinstance(metadata, dict):
            if metadata.get("hgbParams"):
                requested_hgb = _hgb_params(metadata["hgbParams"])
            if metadata.get("dispersionConfig"):
                self.set_dispersion_config(metadata["dispersionConfig"])
            if metadata.get("tuningMetadata"):
                self.tuning_metadata = copy.deepcopy(metadata["tuningMetadata"])
        self.hgb_params = dict(requested_hgb)
        self.models = {}
        self.opportunity_heads = {}
        self.opportunity_metadata = {}
        self.stat_metadata = {}
        for stat_index, stat in enumerate(COUNT_STATS):
            stat_mask = np.isfinite(counts[:, stat_index]) & (counts[:, stat_index] >= 0)
            stat_rows = int(stat_mask.sum())
            stat_counts = counts[stat_mask, stat_index] if stat_rows else np.zeros(0)
            stat_minutes = minutes[stat_mask] if stat_rows else np.zeros(0)
            stat_weights = weights[stat_mask] if stat_rows else np.zeros(0)
            stat_features = features[stat_mask] if stat_rows else features[:0]
            entry = {
                "stat": stat,
                "eligibleRows": stat_rows,
                "trainingCountSum": float(stat_counts.sum()) if stat_rows else 0.0,
                "trainingMinutes": float(stat_minutes.sum()) if stat_rows else 0.0,
                "weightedCountSum": (float(np.sum(stat_weights * stat_counts))
                                     if stat_rows else 0.0),
                "weightedMinutes": (float(np.sum(stat_weights * stat_minutes))
                                    if stat_rows else 0.0),
                "zeroTarget": bool(stat_rows == 0 or stat_counts.sum() <= 0),
            }
            if entry["zeroTarget"]:
                self.modes[stat] = "role_pooled_prior"
                entry["reason"] = "zero_training_target_role_pooled_prior"
                entry["hgbFitted"] = False
            else:
                targets = stat_counts / stat_minutes
                sample_weight = stat_minutes * stat_weights
                estimator = _fit_poisson_hgb(
                    stat_features, targets, sample_weight,
                    requested_hgb, seed=self.seed)
                self.models[stat] = estimator
                self.modes[stat] = "boosted_poisson"
                entry["hgbFitted"] = True
                entry["reason"] = None
            # Optional verified opportunity head (separately labelled).
            self._fit_opportunity_head(
                stat, rows, stat_mask, features, stat_counts, stat_minutes,
                stat_weights, stat_mask, requested_hgb)
            self.stat_metadata[stat] = entry
        if isinstance(metadata, dict) and metadata.get("fallbackByStat"):
            for stat, mode in metadata["fallbackByStat"].items():
                if stat not in COUNT_STATS:
                    continue
                if mode == "role_pooled_prior":
                    self.modes[stat] = "role_pooled_prior"
                    if stat in self.models:
                        self.stat_metadata[stat]["tunedFallback"] = True
                        self.stat_metadata[stat]["fallbackReason"] = (
                            "development_log_score_role_pooled_fallback")
        self.training_metadata = {
            "featureColumns": list(columns),
            "featureLevel": self.feature_level,
            "featureColumnsSha256": hashlib.sha256(
                json.dumps(columns, separators=(",", ":")).encode()).hexdigest(),
            "hgbParams": _json_clean(self.hgb_params),
            "rolePrior": self.role_prior.metadata(),
            "statTraining": _json_clean(self.stat_metadata),
            "opportunity": self.opportunity_summary(),
            "opportunityEvidenceSummary": copy.deepcopy(
                self.opportunity_summary_data),
            "opportunityLedgerBinding": copy.deepcopy(
                self.opportunity_ledger_binding),
            "opportunityEvidenceKind": self.opportunity_evidence_kind,
            "opportunityAuthority": bool(self.opportunity_authority),
            "trainedRows": self.trained_rows,
            "trainingCutoff": training_cutoff,
            "scoringVersion": (model_module.scoring_version(self.scoring_weights)
                               if self.scoring_weights else None),
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "moduleVersion": self.moduleVersion,
        }
        self.fitted = True
        return self

    def _opportunity_metadata_base(self, stat, spec):
        contract = od.contract_for(stat) or {}
        summary = self.opportunity_summary_data or {}
        by_stat = ((self.opportunity_ledger or {}).get("byStat") or {}).get(
            stat) or {}
        return {
            "denominatorContract": contract,
            "denominatorContractVersion": od.CONTRACT_VERSION,
            "definitionVersion": od.DENOMINATOR_DEFINITION_VERSION,
            "unit": "game_count",
            "scope": contract.get("scope"),
            "sourceNativeField": contract.get("sourceNativeField"),
            "denominatorSpec": spec.get("denominator"),
            "description": spec.get("description"),
            "evidenceKind": self.opportunity_evidence_kind,
            "opportunityAuthority": bool(self.opportunity_authority),
            "authoritativeSourceVerified": bool(
                self.opportunity_authority and by_stat.get("authoritativeRows")),
            "fixtureMarked": bool(by_stat.get("fixtureRows")),
            "notRealEvidence": bool(
                self.opportunity_evidence_kind == "synthetic_fixture"),
            "consumedLedgerSha256": (
                (self.opportunity_ledger or {}).get("ledgerSha256")),
            "consumedLedgerEntriesSha256": by_stat.get("entriesSha256"),
            "consumedLedgerFitCutoff": (self.opportunity_ledger or {}).get(
                "fitCutoff"),
            "consumedFields": list(by_stat.get("consumedFields") or []),
            "consumedSourceIds": list(by_stat.get("sourceIds") or []),
            "consumedSourceRevisionIds": list(
                by_stat.get("sourceRevisionIds") or []),
            "consumedSourceRecordSha256s": list(
                by_stat.get("sourceRecordSha256s") or []),
            "consumedContentSha256s": list(
                by_stat.get("contentSha256s") or []),
            "consumedLabelRevisionKnownFromValues": list(
                by_stat.get("labelRevisionKnownFromValues") or []),
            "consumedObservedAtValues": list(
                by_stat.get("observedAtValues") or []),
            "opportunityActivationAllowed": False,
            "defaultModelUnchanged": True,
            "informativeZeroRows": int(by_stat.get("informativeZeroRows") or 0),
            "rejectedReasonsByStat": copy.deepcopy(
                (summary.get("rejectedReasonsByStat") or {}).get(stat) or {}),
            "perMinuteFallbackRetained": True,
            "targetGameOpportunitiesUsedAsPredictors": False,
            "originValidatedAtCutoff": True,
            "evidenceSource": (
                "verified_outcome_opportunity_exposure_as_of_fit_cutoff"),
        }

    def _fit_opportunity_head(self, stat, rows, stat_mask, features,
                              stat_counts, stat_minutes, stat_weights,
                              same_mask, hgb_params):
        spec = OPPORTUNITY_SPECS.get(stat)
        if not spec or not spec.get("key"):
            self.opportunity_metadata[stat] = {
                "available": False,
                "opportunity_available": False,
                "denominator": "per_minute",
                "reason": "no_verified_opportunity_denominator_defined",
                "description": spec.get("description") if spec else None,
                "denominatorContract": od.contract_for(stat),
                "denominatorContractVersion": od.CONTRACT_VERSION,
                "unit": None,
                "scope": None,
                "perMinuteFallbackRetained": True,
                "targetGameOpportunitiesUsedAsPredictors": False,
                "opportunityTableAvailable": bool(
                    (self.opportunity_ledger or {}).get("entryCount", 0) > 0),
                "consumedLedgerSha256": (
                    (self.opportunity_ledger or {}).get("ledgerSha256")),
            }
            return
        base = self._opportunity_metadata_base(stat, spec)
        exposure_values = np.asarray([
            row["opportunity"].get(stat, np.nan) for row in rows
        ], dtype=float) if rows else np.zeros(0)
        valid = stat_mask & np.isfinite(exposure_values) & (exposure_values > 0)
        valid_count = int(valid.sum())
        informative_zero_count = int(np.sum(
            stat_mask & np.isfinite(exposure_values) & (exposure_values == 0)))
        table_available = bool(
            (self.opportunity_ledger or {}).get("entryCount", 0) > 0)
        if valid_count < self.opportunity_min_rows:
            rejections = copy.deepcopy(base.get("rejectedReasonsByStat") or {})
            if rejections.get("opportunity_source_unverified") and \
                    not table_available:
                reason = ("opportunity_source_unverified_fail_closed_"
                          "per_minute_fallback")
            elif rejections.get(
                    "opportunity_fixture_marker_in_authoritative_fit") and \
                    not table_available:
                reason = ("opportunity_fixture_evidence_not_authoritative_"
                          "per_minute_fallback")
            elif not table_available:
                reason = "opportunity_table_empty_per_minute_fallback"
            else:
                reason = (
                    "verified_opportunity_denominator_unavailable_or_"
                    "too_sparse")
            self.opportunity_metadata[stat] = {
                **base,
                "available": False,
                "opportunity_available": False,
                "denominator": "per_minute",
                "reason": reason,
                "verifiedRows": valid_count,
                "requiredRows": self.opportunity_min_rows,
                "informativeZeroRows": informative_zero_count,
                "opportunityTableAvailable": table_available,
                "informativeZeroLikelihoodHandling": (
                    "zero-exposure/zero-event rows are retained as informative "
                    "zeros in the ledger and contribute zero Poisson exposure "
                    "weight to event-rate fitting; per-minute fallback retained"),
            }
            return
        # stat_counts/stat_minutes/stat_weights are already sliced to
        # stat_mask rows; map the opportunity-valid mask onto that order.
        valid_after_base = valid[stat_mask]
        opp_counts = stat_counts[valid_after_base]
        opp_exposure = exposure_values[valid]
        opp_minutes = stat_minutes[valid_after_base]
        opp_weights = stat_weights[valid_after_base]
        opp_features = features[valid]
        if opp_counts.sum() <= 0:
            self.opportunity_metadata[stat] = {
                **base,
                "available": False,
                "opportunity_available": False,
                "denominator": "per_minute",
                "reason": "opportunity_head_zero_events",
                "verifiedRows": valid_count,
                "informativeZeroRows": informative_zero_count,
                "opportunityTableAvailable": table_available,
            }
            return
        event_targets = opp_counts / opp_exposure
        event_weights = opp_exposure * opp_weights
        count_estimator = _fit_poisson_hgb(
            opp_features, event_targets, event_weights, hgb_params,
            seed=self.seed)
        denominator_estimator = None
        denominator_reason = None
        denominator_target_unit = None
        if spec.get("teamGame"):
            denominator_target_unit = "game_count_per_opponent_team_game"
            denominator_targets = opp_exposure
            denominator_weights = opp_weights
            denominator_estimator = _fit_poisson_hgb(
                opp_features, denominator_targets, denominator_weights,
                hgb_params, seed=self.seed)
        elif opp_minutes is not None and np.all(opp_minutes > 0):
            denominator_target_unit = "game_count_per_player_minute"
            denominator_targets = opp_exposure / opp_minutes
            denominator_weights = opp_minutes * opp_weights
            denominator_estimator = _fit_poisson_hgb(
                opp_features, denominator_targets, denominator_weights,
                hgb_params, seed=self.seed)
        else:
            denominator_reason = "invalid_denominator_minutes"
        self.opportunity_heads[stat] = {
            "countEstimator": count_estimator,
            "denominatorEstimator": denominator_estimator,
            "spec": dict(spec),
            "verifiedRows": valid_count,
            "meanExposure": float(np.mean(opp_exposure)),
            "meanEvents": float(np.mean(opp_counts)),
            "denominatorTargetUnit": denominator_target_unit,
        }
        self.opportunity_metadata[stat] = {
            **base,
            "available": True,
            "opportunity_available": True,
            "denominator": spec["denominator"],
            "denominatorFeature": spec.get("feature"),
            "verifiedRows": valid_count,
            "informativeZeroRows": informative_zero_count,
            "trainingExposure": float(opp_exposure.sum()),
            "trainingEvents": float(opp_counts.sum()),
            "denominatorModelFitted": denominator_estimator is not None,
            "denominatorReason": denominator_reason,
            "denominatorTargetUnit": denominator_target_unit,
            "denominatorDistribution": (
                "gamma_25_opponent_team_game_exposure_model"
                if denominator_estimator is not None and spec.get("teamGame")
                else "gamma_25_player_minute_exposure_times_sampled_minutes"
                if denominator_estimator is not None else
                "per_minute_fallback_no_denominator_forecast_model"),
            "opportunityTableAvailable": table_available,
            "perMinuteFallbackPolicy": (
                "retain per-minute HGB head whenever verified opportunity "
                "evidence or denominator forecast is unavailable; per-100 "
                "features remain predictors only and are not converted"),
            "perMinuteFeatureFallbackRemoved": True,
            "informativeZeroLikelihoodHandling": (
                "zero-exposure/zero-event rows are retained as informative "
                "zeros in the ledger and contribute zero Poisson exposure "
                "weight to event-rate fitting"),
        }

    def opportunity_summary(self):
        return _json_clean({
            stat: self.opportunity_metadata.get(stat, {
                "available": False, "denominator": "per_minute",
                "reason": "not_fitted",
            }) for stat in COUNT_STATS
        })

    # -- inference ---------------------------------------------------------
    def _resolve_exposure(self, case, exposure=None, *, draw_count=None,
                          seed=None, metadata=None):
        if exposure is not None:
            validate_exposure_for_case(case, exposure,
                                       expected_draw_count=draw_count)
            return exposure, "explicit_shared_exposure"
        if isinstance(metadata, dict):
            if metadata.get("exposure") is not None:
                candidate = metadata["exposure"]
                validate_exposure_for_case(case, candidate,
                                           expected_draw_count=draw_count)
                return candidate, "metadata_shared_exposure"
            by_case = metadata.get("exposureByCaseId")
            if isinstance(by_case, dict) and case.get("caseId") in by_case:
                candidate = by_case[case["caseId"]]
                validate_exposure_for_case(case, candidate,
                                           expected_draw_count=draw_count)
                return candidate, "metadata_case_exposure"
        if case.get("caseId") in self.exposure_by_case:
            candidate = self.exposure_by_case[case["caseId"]]
            validate_exposure_for_case(case, candidate,
                                       expected_draw_count=draw_count)
            return candidate, "model_case_exposure"
        n = int(draw_count) if draw_count is not None else 320
        if seed is None:
            seed = int(case.get("seed", 0))
        generated = generated_exposure_fixture(case, draw_count=n, seed=seed)
        return generated, "generated_pregame_exposure_fallback"

    def _opportunity_head_allowed(self, stat, opp_meta):
        """D22: never apply an opportunity head unless its ledger was
        revalidated and any claimed authority has retained evidence."""
        if not getattr(self, "opportunity_ledger_validated", False):
            return False, "opportunity_ledger_not_revalidated_per_minute_fallback"
        if self.opportunity_ledger is None:
            return False, "missing_opportunity_consumed_ledger_per_minute_fallback"
        if bool((opp_meta or {}).get("opportunityAuthority")) and not bool(
                getattr(self, "opportunity_authority_verified", False)):
            return (
                False,
                "opportunity_authority_unverified_retained_evidence_per_"
                "minute_fallback")
        return True, None

    def _predict_stat(self, stat, case, exposure_minutes, features_row,
                      features_available, seed):
        minutes = np.asarray(exposure_minutes, dtype=float)
        n = len(minutes)
        mode = self.modes.get(stat, "unfitted")
        opp_meta_model = self.opportunity_metadata.get(stat, {}) or {}
        stat_meta = {
            "mode": mode, "fallback": False, "fallbackReason": None,
            "denominator": "per_minute",
            "denominatorContract": od.contract_for(stat),
            "denominatorContractVersion": od.CONTRACT_VERSION,
            "unit": "game_count" if od.contract_for(stat) else None,
            "scope": (od.contract_for(stat) or {}).get("scope"),
            "opportunityUsed": False,
            "opportunityAvailable": bool(
                self.opportunity_heads.get(stat) is not None),
            "opportunityEvidenceKind": opp_meta_model.get("evidenceKind"),
            "opportunityAuthority": bool(
                opp_meta_model.get("opportunityAuthority")),
            "opportunityLedgerSha256": (
                (self.opportunity_ledger or {}).get("ledgerSha256")),
            "consumedFields": copy.deepcopy(
                opp_meta_model.get("consumedFields")),
            "consumedSourceIds": copy.deepcopy(
                opp_meta_model.get("consumedSourceIds")),
            "consumedSourceRevisionIds": copy.deepcopy(
                opp_meta_model.get("consumedSourceRevisionIds")),
            "consumedSourceRecordSha256s": copy.deepcopy(
                opp_meta_model.get("consumedSourceRecordSha256s")),
            "consumedContentSha256s": copy.deepcopy(
                opp_meta_model.get("consumedContentSha256s")),
            "consumedLabelRevisionKnownFromValues": copy.deepcopy(
                opp_meta_model.get("consumedLabelRevisionKnownFromValues")),
            "consumedObservedAtValues": copy.deepcopy(
                opp_meta_model.get("consumedObservedAtValues")),
            "consumedLedgerFitCutoff": opp_meta_model.get(
                "consumedLedgerFitCutoff"),
            "opportunityActivationAllowed": False,
            "predictedOpportunitiesOriginKnownOnly": True,
            "targetGameOpportunitiesUsedAsPredictors": False,
            "per_minute_fallback": True,
        }
        if mode in ("unfitted",):
            raise ValueError("count head model is not fitted")
        zero_target = bool(self.stat_metadata.get(stat, {}).get("zeroTarget"))
        role_fallback = (mode in ("role_pooled_prior", "role_pooled_fallback")
                         or zero_target or stat not in self.models
                         or not features_available)
        if role_fallback:
            parameters, role_key = self.role_prior.params_for(stat, case)
            shape = parameters["shape"]
            mean_rate = parameters["meanRatePerMinute"]
            mean_draws = mean_rate * minutes
            rng = stat_rng(seed, stat)
            draws = gamma_poisson_draws(mean_draws, shape, rng)
            stat_meta.update({
                "denominator": "per_minute_role_pooled_prior",
                "fallback": True,
                "fallbackReason": (
                    "zero_training_target_role_pooled_prior" if zero_target else
                    "development_log_score_role_pooled_fallback"
                    if mode in ("role_pooled_fallback", "role_pooled_prior")
                    and features_available else
                    "missing_case_features_role_pooled_fallback"),
                "dispersion": {
                    "shape": shape_label(shape),
                    "source": "role_pooled_prior_posterior",
                    "group": role_key,
                    "requestedGridShape": None,
                },
                "meanRatePerMinute": float(mean_rate),
                "predictedMean": float(np.mean(mean_draws)),
                "streamTag": STAT_STREAM_TAGS[stat],
            })
            return draws, stat_meta
        # Boosted per-minute HGB head.
        estimator = self.models[stat]
        try:
            rate_per_minute = _clip_predicted_rate(
                float(_predict_rates(estimator, features_row[None, :])[0]))
        except Exception as error:  # pragma: no cover - defensive guard
            rate_per_minute = None
            stat_meta["predictionError"] = f"{type(error).__name__}: {error}"
        if rate_per_minute is None:
            parameters, role_key = self.role_prior.params_for(stat, case)
            shape = parameters["shape"]
            mean_rate = parameters["meanRatePerMinute"]
            mean_draws = mean_rate * minutes
            draws = gamma_poisson_draws(mean_draws, shape, stat_rng(seed, stat))
            stat_meta.update({
                "denominator": "per_minute_role_pooled_prior",
                "fallback": True,
                "fallbackReason": "invalid_hgb_rate_role_pooled_fallback",
                "dispersion": {
                    "shape": shape_label(shape),
                    "source": "role_pooled_prior_posterior",
                    "group": role_key, "requestedGridShape": None,
                },
                "meanRatePerMinute": float(mean_rate),
                "predictedMean": float(np.mean(mean_draws)),
                "streamTag": STAT_STREAM_TAGS[stat],
            })
            return draws, stat_meta
        mean_draws = rate_per_minute * minutes
        opp_meta_model = self.opportunity_metadata.get(stat, {}) or {}
        denominator_info = {
            "denominator": "per_minute",
            "denominatorContract": od.contract_for(stat),
            "denominatorContractVersion": od.CONTRACT_VERSION,
            "unit": "game_count" if od.contract_for(stat) else None,
            "scope": (od.contract_for(stat) or {}).get("scope"),
            "opportunityUsed": False,
            "opportunityAvailable": False,
            "opportunityEvidenceKind": opp_meta_model.get("evidenceKind"),
            "opportunityAuthority": bool(
                opp_meta_model.get("opportunityAuthority")),
            "opportunityLedgerSha256": (
                (self.opportunity_ledger or {}).get("ledgerSha256")),
            "predictedOpportunitiesOriginKnownOnly": True,
            "targetGameOpportunitiesUsedAsPredictors": False,
        }
        opp_head = self.opportunity_heads.get(stat)
        head_guard_reason = None
        if opp_head is not None:
            allowed, head_guard_reason = self._opportunity_head_allowed(
                stat, opp_meta_model)
            if not allowed:
                opp_head = None
        if opp_head is not None:
            spec = opp_head["spec"]
            opportunity_usable = False
            opp_rate = None
            try:
                opp_rate = _clip_predicted_rate(float(_predict_rates(
                    opp_head["countEstimator"], features_row[None, :])[0]))
            except Exception:
                opp_rate = None
            if opp_rate is None:
                denominator_info["opportunityFallbackReason"] = (
                    "opportunity_event_rate_prediction_unavailable")
            else:
                # C20: denominator forecast uses origin-known case features +
                # sampled game minutes (player scope) or opponent team-game
                # exposure model output (team scope) in compatible physical
                # units.  Per-100 features are predictors only and are never
                # directly interpreted as game-count opportunity exposure.
                denominator_estimator = opp_head.get("denominatorEstimator")
                if denominator_estimator is not None:
                    try:
                        denom_rate = _clip_predicted_rate(float(_predict_rates(
                            denominator_estimator, features_row[None, :])[0]))
                    except Exception:
                        denom_rate = None
                    if denom_rate is not None and denom_rate > 0:
                        denom_rng = _stream_rng(
                            seed, OPPORTUNITY_DENOM_STREAM_TAGS[stat])
                        team_game_scope = bool(spec.get("teamGame"))
                        if team_game_scope:
                            mean_denom = np.full(
                                len(minutes), float(denom_rate), dtype=float)
                            distribution = (
                                "gamma_25_opponent_team_game_exposure_model")
                        else:
                            mean_denom = denom_rate * minutes
                            distribution = (
                                "gamma_25_player_minute_exposure_model_times_"
                                "sampled_minutes")
                        shape_denom = OPPORTUNITY_DENOMINATOR_SHAPE
                        denom_draws = denom_rng.gamma(
                            shape=shape_denom,
                            scale=np.maximum(mean_denom, 0.0) / shape_denom)
                        mean_draws = opp_rate * denom_draws
                        denominator_info.update({
                            "denominator": spec["denominator"],
                            "opportunityUsed": True,
                            "opportunityAvailable": True,
                            "denominatorModelUsed": True,
                            "denominatorFeature": spec.get("feature"),
                            "denominatorDistribution": distribution,
                            "denominatorMean": float(np.mean(denom_draws)),
                            "denominatorTargetUnit": opp_head.get(
                                "denominatorTargetUnit"),
                            "denominatorPhysicsScope": spec.get("scope"),
                            "opportunityFallbackReason": None,
                        })
                        if team_game_scope:
                            denominator_info["denominatorRatePerGame"] = float(
                                denom_rate)
                        else:
                            denominator_info["denominatorRatePerMinute"] = (
                                float(denom_rate))
                        opportunity_usable = True
                    else:
                        denominator_info["opportunityFallbackReason"] = (
                            "denominator_forecast_unavailable_or_nonpositive")
                if not opportunity_usable:
                    feature_column = spec.get("feature")
                    feature_value = (case_feature_value(case, feature_column)
                                     if feature_column else None)
                    if feature_value is not None and feature_value > 0:
                        denominator_info["opportunityFallbackReason"] = (
                            "opportunity_per100_feature_retained_as_predictor_"
                            "only_no_verified_possession_conversion")
                        denominator_info["per100PredictorFeature"] = {
                            "column": feature_column,
                            "value": float(feature_value),
                            "usedAsDenominator": False,
                            "conversionPerformed": False,
                        }
                    else:
                        denominator_info["opportunityFallbackReason"] = (
                            "no_forecastable_pregame_opportunity_exposure")
            if not opportunity_usable:
                # Retain the per-minute head as fallback (mean_draws was set
                # from the per-minute HGB rate above).
                denominator_info["opportunityAvailable"] = False
                denominator_info["opportunityUsed"] = False
                denominator_info["denominator"] = "per_minute"
                denominator_info["fallbackReason"] = denominator_info.get(
                    "opportunityFallbackReason",
                    "opportunity_exposure_unforecastable_per_minute_fallback")
        else:
            opp_meta = self.opportunity_metadata.get(stat, {})
            denominator_info["opportunityAvailable"] = False
            denominator_info["opportunityFallbackReason"] = (
                head_guard_reason or
                opp_meta.get("reason") or
                "verified_opportunity_denominator_unavailable")
        shape, shape_lbl, group, shape_source = self.effective_shape(stat, case)
        rng = stat_rng(seed, stat)
        draws = gamma_poisson_draws(mean_draws, shape, rng)
        stat_meta.update({
            **denominator_info,
            "dispersion": {
                "shape": shape_lbl,
                "source": shape_source,
                "group": group,
                "requestedGridShape": shape_lbl,
            },
            "meanRatePerMinute": float(rate_per_minute),
            "predictedMean": float(np.mean(mean_draws)),
            "streamTag": STAT_STREAM_TAGS[stat],
        })
        return draws, stat_meta


    def _validate_prediction_evidence(self, case):
        if not self.fitted or not isinstance(self.fit_manifest, dict):
            raise mr.ConsumerEvidenceError(
                "missing_fit_evidence",
                f"{self.candidateId}: count model prediction requires fitted "
                "point-in-time fit evidence")
        if self.training_cutoff in (None, ""):
            raise mr.ConsumerEvidenceError(
                "missing_cutoff",
                f"{self.candidateId}: count model prediction requires trainingCutoff")
        evaluated_ids = ([str(case["outcomeId"])]
                         if case.get("outcomeId") not in (None, "") else None)
        return mr.validate_consumer_evidence(
            origin=case.get("origin"),
            training_cutoff=self.training_cutoff,
            fit_manifest=self.fit_manifest,
            evaluated_outcome_ids=evaluated_ids,
            artifact_available_at=self._artifact_available_at,
            target_date=case.get("targetDate"),
            fold=case.get("foldInfo", case.get("fold")),
            evaluation_start=case.get("evaluationStart"),
            context=f"{self.candidateId} prediction")

    def _excluded_component_output(self, case, error, seed, scoring_weights=None):
        if not isinstance(error, mr.ConsumerEvidenceError):
            error = mr.ConsumerEvidenceError(
                mr.classify_consumer_evidence_error(error), str(error))
        weights = dict(scoring_weights or self.scoring_weights or mr.PRIMARY_WEIGHTS)
        extra = {
            "outputKind": OUTPUT_KIND,
            "seed": int(seed),
            "countMetadata": {
                "excluded": True,
                "reasonCode": error.reason,
                "noDrawsEmitted": True,
                "trainingCutoff": self.training_cutoff,
            },
        }
        if isinstance(self.fit_manifest, dict):
            extra["fitManifest"] = copy.deepcopy(self.fit_manifest)
        if self._artifact_available_at not in (None, ""):
            extra["artifactAvailableAt"] = self._artifact_available_at
        return mr.make_model_excluded_output(
            self, case, error=error, scoring_weights=weights,
            seed=seed, training_cutoff=self.training_cutoff,
            source_versions=dict(self.source_versions or {
                "featureVersion": mf.FEATURE_VERSION,
                "candidateVersion": self.candidateVersion,
            }), extra=extra)

    def _excluded_prediction_result(self, case, error, seed, draw_count,
                                    scoring_weights=None):
        component = self._excluded_component_output(
            case, error, seed, scoring_weights=scoring_weights)
        return {
            "counts": {stat: None for stat in COUNT_STATS},
            "boxScoreDraws": None,
            "metadata": {"excluded": True, "reasonCode": error.reason},
            "scenarioIds": None,
            "minutesDraws": None,
            "componentOutput": component,
            "excluded": True,
            "reasonCode": error.reason,
        }

    def _predict_impl(self, case, exposure, *, seed, scoring_weights=None,
                      base_fields=None, include_component=True):
        n = int(exposure.get("drawCount", len(exposure["gameMinutes"])))
        if _is_status_override_case(case):
            exposure_minutes = np.zeros((int(n),), dtype=np.float64)
            scoring_weights = dict(scoring_weights or self.scoring_weights
                                   or mr.PRIMARY_WEIGHTS)
            scoring_version = model_module.scoring_version(scoring_weights)
            zero_minutes = [0.0] * int(n)
            box_fields = {field: np.zeros((int(n),), dtype=np.int64)
                          for field in model_module.COUNTS}
            scenario_ids = list(exposure.get("scenarioIds") or [
                f"{case['caseId']}::override::{i:04d}" for i in range(int(n))])
            reason = "official_status_override"
            provenance = {
                "source": "counts_candidate_status_override",
                "version": self.candidateVersion,
                "candidateId": self.candidateId,
                "candidateVersion": self.candidateVersion,
                "rule": "existing_out_or_doubtful_zero",
                "overrideRule": "existing_out_or_doubtful_zero_rule",
                "reason": reason,
                "usableDrawCount": int(n),
                "scoringIdentity": mpc.scoring_identity(
                    scoring_version, scoring_weights),
                "boxLinePolicy": "coherent_all_zero_official_override_box_lines",
            }
            coverage = {
                "status": "usable", "reason": reason,
                "overrideApplied": True,
                "normalizedStatus": mpc.STATUS_OFFICIAL_ZERO,
                "usableDrawCount": int(n),
                "scoringVersion": scoring_version,
                "boxLinePolicy": provenance["boxLinePolicy"],
                "caseFeaturesAvailable": True,
                "fallbackStats": [], "hasStatFallback": False,
                "allStatsFallback": False,
                "denominatorByStat": {stat: "per_minute" for stat in COUNT_STATS},
                "opportunityAvailableByStat": {stat: False for stat in COUNT_STATS},
                "dispersionByStat": {stat: {} for stat in COUNT_STATS},
                "exposureSourceFlags": [],
                "exposureFallbackDraws": False,
            }
            metadata = {
                "moduleVersion": self.moduleVersion,
                "candidateId": self.candidateId,
                "candidateVersion": self.candidateVersion,
                "countStats": list(COUNT_STATS),
                "coverage": coverage,
                "fallback": {"anyStatFallback": False, "allStatsFallback": False,
                             "fallbackStats": [], "reasons": {}},
                "denominator": {stat: "per_minute" for stat in COUNT_STATS},
                "dispersion": {stat: {} for stat in COUNT_STATS},
                "opportunity": {},
                "forecasts": {stat: {"mean": 0.0, "p1Plus": 0.0, "p2Plus": 0.0,
                                     "max": 0}
                              for stat in COUNT_STATS},
                "perStat": {},
                "exposure": {
                    "source": (exposure.get("provenance") or {}).get("source"),
                    "scenarioCount": int(n),
                    "meanGameMinutes": 0.0,
                    "fallbackFlagsAny": False,
                    "sourceFlags": [],
                },
                "officialStatusZero": True,
            }
            candidate_output = {
                "contractVersion": mr.COMPONENT_CONTRACT_VERSION,
                "caseId": case["caseId"], "outcomeId": case["outcomeId"],
                "playerId": case["playerId"], "gameId": case["gameId"],
                "origin": case["origin"], "scoringVersion": scoring_version,
                "scenarioIds": scenario_ids,
                "boxScoreDraws": {field: [int(x) for x in values]
                                  for field, values in box_fields.items()},
                "provenance": provenance,
                "seed": int(seed),
                "candidateId": self.candidateId,
                "candidateVersion": self.candidateVersion,
                "league": case.get("league") or "unknown",
                "featureVersion": case.get("featureVersion") or mf.FEATURE_VERSION,
                "outputKind": self.outputKind,
                "forecastBasis": "official_status_zero",
                "coverage": coverage,
                "trainingCutoff": self.training_cutoff or "unspecified",
                "sourceVersions": dict(self.source_versions or {
                    "featureVersion": mf.FEATURE_VERSION,
                    "candidateVersion": self.candidateVersion,
                }),
                "minutesDraws": zero_minutes,
                "scoreDraws": [0.0] * int(n),
                "countMetadata": metadata,
                "fallback": False,
                "overrideApplied": True,
            }
            candidate_output.update(mpc.official_zero_outcome_fields(
                scoring_version=scoring_version,
                scoring_weights=scoring_weights, draw_count=int(n),
                reason=reason, provenance=provenance))
            return {
                "counts": {stat: np.zeros((int(n),), dtype=np.int64)
                           for stat in COUNT_STATS},
                "boxScoreDraws": {field: [0] * int(n)
                                  for field in model_module.COUNTS},
                "metadata": metadata,
                "scenarioIds": scenario_ids,
                "minutesDraws": zero_minutes,
                "scoreDraws": [0.0] * int(n),
                "componentOutput": candidate_output,
            }
        if not self.fitted:
            raise ValueError("count head model must be fitted before predict")
        self._validate_prediction_evidence(case)
        n = int(exposure.get("drawCount", len(exposure["gameMinutes"])))
        exposure_minutes = sl.validate_minutes_array(
            exposure["gameMinutes"], label="exposure gameMinutes",
            length=n, allow_zero=True)
        features_row = case_feature_row(case, self.feature_columns)
        features_available = features_row is not None
        if features_row is None:
            features_row = np.full(len(self.feature_columns), np.nan,
                                   dtype=np.float32)
        count_fields = {}
        stat_metas = {}
        fallback_stats = []
        for stat in COUNT_STATS:
            draws, meta = self._predict_stat(
                stat, case, exposure_minutes, features_row,
                features_available, seed)
            count_fields[stat] = np.asarray(draws, dtype=np.int64)
            stat_metas[stat] = _json_clean(meta)
            if meta.get("fallback"):
                fallback_stats.append(stat)
        all_fallback = len(fallback_stats) == len(COUNT_STATS)
        forecasts = {}
        for stat in COUNT_STATS:
            arr = count_fields[stat]
            forecasts[stat] = {
                "mean": float(np.mean(arr)),
                "p1Plus": float(np.mean(arr >= 1)),
                "p2Plus": float(np.mean(arr >= 2)),
                "max": int(arr.max()) if n else 0,
            }
        denominator_summary = {
            stat: stat_metas[stat].get("denominator", "per_minute")
            for stat in COUNT_STATS
        }
        opportunity_available = {
            stat: bool(stat_metas[stat].get("opportunityAvailable"))
            for stat in COUNT_STATS
        }
        if isinstance(base_fields, np.ndarray):
            base_fields = {stat: base_fields[:, i]
                           for i, stat in enumerate(COUNT_STATS)}
        box_fields = assemble_box_fields(count_fields, n, base_fields=base_fields)
        base_source = ("caller_supplied_non_count_base_fields"
                       if base_fields else "zeros_placeholder_for_non_count_fields")
        scoring_weights = dict(scoring_weights or self.scoring_weights
                               or mr.PRIMARY_WEIGHTS)
        scoring_version = model_module.scoring_version(scoring_weights)
        score_draws = np.asarray(sl.score_box_arrays(
            box_fields, scoring_weights, minutes=exposure_minutes,
            context="count component box draws"), dtype=float)
        coverage = {
            "status": "fallback" if (all_fallback or not features_available) else "usable",
            "caseFeaturesAvailable": bool(features_available),
            "fallbackStats": fallback_stats,
            "hasStatFallback": bool(fallback_stats),
            "allStatsFallback": bool(all_fallback),
            "reason": (
                "missing_case_features_role_pooled_prior" if not features_available
                else "all_stats_role_pooled_prior" if all_fallback
                else "per_stat_role_pooled_prior" if fallback_stats
                else "all_boosted_heads_on_shared_exposure"),
            "denominatorByStat": denominator_summary,
            "opportunityAvailableByStat": opportunity_available,
            "dispersionByStat": {
                stat: stat_metas[stat].get("dispersion", {})
                for stat in COUNT_STATS
            },
            "exposureSourceFlags": sorted(set(str(x) for x in exposure.get(
                "sourceFlags", []))),
            "exposureFallbackDraws": bool(any(bool(x) for x in exposure.get(
                "fallbackFlags", []))),
        }
        forecast_basis = (
            "role_pooled_prior_fallback" if all_fallback or not features_available
            else "boosted_poisson_counts_shared_exposure")
        metadata = {
            "moduleVersion": self.moduleVersion,
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "countStats": list(COUNT_STATS),
            "denominator": denominator_summary,
            "dispersion": {
                stat: stat_metas[stat].get("dispersion", {})
                for stat in COUNT_STATS
            },
            "coverage": coverage,
            "fallback": {
                "anyStatFallback": bool(fallback_stats),
                "allStatsFallback": bool(all_fallback),
                "fallbackStats": fallback_stats,
                "reasons": {stat: stat_metas[stat].get("fallbackReason")
                            for stat in COUNT_STATS
                            if stat_metas[stat].get("fallbackReason")},
            },
            "opportunity": {
                stat: {
                    "used": bool(stat_metas[stat].get("opportunityUsed")),
                    "available": bool(stat_metas[stat].get("opportunityAvailable")),
                    "denominator": stat_metas[stat].get("denominator"),
                    "fallbackReason": stat_metas[stat].get(
                        "opportunityFallbackReason"),
                    "denominatorModelUsed": bool(
                        stat_metas[stat].get("denominatorModelUsed")),
                    "denominatorFeature": stat_metas[stat].get("denominatorFeature"),
                    "denominatorMean": stat_metas[stat].get("denominatorMean"),
                    "denominatorContract": stat_metas[stat].get(
                        "denominatorContract"),
                    "unit": stat_metas[stat].get("unit"),
                    "scope": stat_metas[stat].get("scope"),
                    "opportunityEvidenceKind": stat_metas[stat].get(
                        "opportunityEvidenceKind"),
                    "opportunityAuthority": bool(stat_metas[stat].get(
                        "opportunityAuthority")),
                    "opportunityLedgerSha256": stat_metas[stat].get(
                        "opportunityLedgerSha256"),
                    "predictedOpportunitiesOriginKnownOnly": bool(
                        stat_metas[stat].get(
                            "predictedOpportunitiesOriginKnownOnly")),
                    "opportunityActivationAllowed": False,
                } for stat in COUNT_STATS
            },
            "forecasts": forecasts,
            "perStat": stat_metas,
            "exposure": {
                "source": exposure.get("provenance", {}).get("source"),
                "fixtureVersion": exposure.get("fixtureVersion"),
                "scenarioCount": n,
                "meanGameMinutes": float(np.mean(exposure_minutes)),
                "minGameMinutes": float(np.min(exposure_minutes)),
                "maxGameMinutes": float(np.max(exposure_minutes)),
                "fallbackFlagsAny": bool(any(bool(x) for x in exposure.get(
                    "fallbackFlags", []))),
                "sourceFlags": sorted(set(str(x) for x in exposure.get(
                    "sourceFlags", []))),
            },
            "reboundsComputedAs": "oreb+dreb",
            "baseFieldsSource": base_source,
            "aliasResolution": "resolved_once_with_shared_resolve_component_fields",
            "targetGameOpportunitiesUsedAsPredictors": False,
            "predictedOpportunitiesGeneratedBeforeTargetOutcomes": True,
            "opportunityLedger": (
                od.ledger_binding_summary(self.opportunity_ledger,
                                          include_entries=True)
                if self.opportunity_ledger is not None else
                copy.deepcopy(self.opportunity_ledger_binding)),
            "opportunityActivationAllowed": False,
            "defaultModelUnchanged": True,
            "opportunityEvidenceKind": self.opportunity_evidence_kind,
            "opportunityAuthority": bool(self.opportunity_authority),
            "opportunityAuthorityClaimed": bool(
                self.opportunity_authority_claimed),
            "opportunityAuthorityVerified": bool(
                self.opportunity_authority_verified),
            "opportunityAuthorityReason": self.opportunity_authority_reason,
            "opportunityLedgerRevalidated": bool(
                self.opportunity_ledger_validated),
            "authoritativeOpportunitySourceAvailableInRepository": (
                od.AUTHORITATIVE_OPPORTUNITY_SOURCE_AVAILABLE),
            "opportunityDenominatorContractVersion": od.CONTRACT_VERSION,
            "opportunityForecastInputs": {
                "originKnownCaseFeatures": True,
                "sampledSharedExposureMinutes": True,
                "actualTargetStatsUsed": False,
                "laterOpportunitiesUsed": False,
                "per100FeaturesRole": "predictor_only_never_game_count_exposure",
            },
            "realizedTargetMinutesUsedAsPredictor": False,
        }
        metadata = _json_clean(metadata)
        provenance = {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "source": "part2_task6_boosted_count_heads",
            "moduleVersion": self.moduleVersion,
            "forecastBasis": forecast_basis,
            "trainingCutoff": self.training_cutoff or "unspecified",
            "featureVersion": mf.FEATURE_VERSION,
            "exposureSource": metadata["exposure"]["source"],
            "baseFieldsSource": base_source,
            "aliasResolution": metadata["aliasResolution"],
            "denominatorByStat": denominator_summary,
            "opportunityLedgerSha256": (
                (self.opportunity_ledger or {}).get("ledgerSha256")),
            "opportunityEvidenceKind": self.opportunity_evidence_kind,
            "opportunityAuthority": bool(self.opportunity_authority),
            "opportunityAuthorityClaimed": bool(
                self.opportunity_authority_claimed),
            "opportunityAuthorityVerified": bool(
                self.opportunity_authority_verified),
            "opportunityAuthorityReason": self.opportunity_authority_reason,
            "seed": int(seed),
            "fallbackStats": fallback_stats,
            "reboundsComputedAs": "oreb+dreb",
            "note": ("count component only; non-count fields are caller-supplied "
                     "or explicit zeros placeholders for standalone validation"),
        }
        component = mr.component_output_from_exposure(
            case, exposure, box_fields,
            candidate_id=self.candidateId,
            candidate_version=self.candidateVersion,
            scoring_version=scoring_version,
            provenance=provenance)
        component["seed"] = int(seed)
        component["minutesDraws"] = [float(x) for x in exposure_minutes]
        component["scoreDraws"] = [float(x) for x in score_draws]
        exposure_fallback = bool(coverage.get("exposureFallbackDraws"))
        base_fallback = str(coverage.get("status", "")).casefold() == \
            mpc.STATUS_FALLBACK
        has_fallback = bool(base_fallback or exposure_fallback)
        fallback_reason = str(coverage.get("reason") or forecast_basis)
        if has_fallback:
            if not base_fallback:
                fallback_reason = "generated_exposure_fallback"
                coverage["reason"] = fallback_reason
            coverage["status"] = mpc.STATUS_FALLBACK
            coverage["fallbackReason"] = fallback_reason
        scoring_identity = mpc.scoring_identity(scoring_version, scoring_weights)
        box_line_policy = (
            "complete_coherent_16_field_count_box_lines_with_aligned_minutes")
        coverage["usableDrawCount"] = int(n)
        coverage["scoringVersion"] = scoring_version
        coverage["scoringIdentity"] = scoring_identity
        coverage["boxLinePolicy"] = box_line_policy
        provenance["scoringIdentity"] = scoring_identity
        provenance["usableDrawCount"] = int(n)
        provenance["boxLinePolicy"] = box_line_policy
        provenance["independentEvidence"] = True
        provenance["delegatedToReleased"] = False
        candidate_output = {
            **component,
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "league": case.get("league") or "unknown",
            "scoringVersion": scoring_version,
            "featureVersion": case.get("featureVersion") or mf.FEATURE_VERSION,
            "origin": case["origin"], "gameId": case["gameId"],
            "playerId": case["playerId"],
            "outputKind": self.outputKind,
            "forecastBasis": forecast_basis,
            "coverage": coverage,
            "trainingCutoff": self.training_cutoff or "unspecified",
            "fitManifest": (copy.deepcopy(self.fit_manifest)
                            if isinstance(self.fit_manifest, dict) else None),
            "sourceVersions": dict(self.source_versions or {
                "featureVersion": mf.FEATURE_VERSION,
                "candidateVersion": self.candidateVersion,
            }),
            "seed": int(seed),
            "minutesDraws": [float(x) for x in exposure_minutes],
            "fallback": bool(has_fallback),
            "delegatedToReleased": False,
            "countMetadata": metadata,
        }
        fallback_meta = None
        if has_fallback:
            fallback_meta = mpc.build_fallback_metadata(
                source=self.candidateId, version=self.candidateVersion,
                reason=fallback_reason, usable_draw_count=int(n),
                scoring_version=scoring_version,
                scoring_weights=scoring_weights,
                delegated_to_released=False,
                extra={
                    "moduleVersion": self.moduleVersion,
                    "fallbackStats": list(fallback_stats),
                    "allStatsFallback": bool(all_fallback),
                    "exposureFallback": bool(exposure_fallback),
                    "boxLinePolicy": box_line_policy,
                    "scoringIdentity": scoring_identity,
                })
            coverage["fallback"] = copy.deepcopy(fallback_meta)
            coverage["fallbackSource"] = self.candidateId
            coverage["fallbackVersion"] = self.candidateVersion
            provenance["fallback"] = copy.deepcopy(fallback_meta)
            provenance["fallbackMetadata"] = copy.deepcopy(fallback_meta)
            provenance["fallbackReason"] = fallback_reason
            candidate_output["fallbackMetadata"] = copy.deepcopy(fallback_meta)
        candidate_output["predictionOutcome"] = mpc.build_prediction_outcome(
            candidate_output,
            status=mpc.STATUS_FALLBACK if has_fallback else mpc.STATUS_USABLE,
            reason=fallback_reason, fallback_metadata=fallback_meta,
            usable_draw_count=int(n), scoring_version=scoring_version,
            scoring_weights=scoring_weights, provenance=provenance)
        result = {
            "counts": {stat: count_fields[stat] for stat in COUNT_STATS},
            "boxScoreDraws": {key: [int(x) for x in value]
                              for key, value in box_fields.items()},
            "metadata": metadata,
            "scenarioIds": list(exposure["scenarioIds"]),
            "minutesDraws": exposure_minutes,
            "scoreDraws": [float(x) for x in score_draws],
            "componentOutput": candidate_output,
        }
        return result

    def predict_counts(self, case, exposure, *, seed=None, scoring_weights=None,
                       base_fields=None):
        if seed is None:
            seed = case_seed_for(case, scoring_weights or self.scoring_weights)
        n = int(exposure["drawCount"]) if isinstance(exposure, dict) else None
        exposure_validated = exposure
        if isinstance(exposure, dict):
            validate_exposure_for_case(case, exposure, expected_draw_count=n)
        else:
            raise ValueError("exposure must be a shared exposure fixture dict")
        try:
            return self._predict_impl(
                case, exposure_validated, seed=int(seed),
                scoring_weights=scoring_weights, base_fields=base_fields)
        except mr.ConsumerEvidenceError as error:
            return self._excluded_prediction_result(
                case, error, int(seed), int(n or 0),
                scoring_weights=scoring_weights)

    def predict(self, case, draw_count=320, seed=None, scoring_weights=None,
                metadata=None):
        if seed is None:
            seed = case_seed_for(case, scoring_weights or self.scoring_weights)
        if not _is_status_override_case(case):
            try:
                self._validate_prediction_evidence(case)
            except mr.ConsumerEvidenceError as error:
                return self._excluded_component_output(
                    case, error, int(seed), scoring_weights=scoring_weights)
        exposure, exposure_source = self._resolve_exposure(
            case, exposure=None, draw_count=int(draw_count), seed=int(seed),
            metadata=metadata)
        base_fields = None
        if isinstance(metadata, dict):
            base_fields = metadata.get("baseFields")
        try:
            result = self._predict_impl(
                case, exposure, seed=int(seed), scoring_weights=scoring_weights,
                base_fields=base_fields)
        except mr.ConsumerEvidenceError as error:
            return self._excluded_component_output(
                case, error, int(seed), scoring_weights=scoring_weights)
        output = result["componentOutput"]
        output["exposureResolution"] = exposure_source
        output["countMetadata"]["exposure"]["resolution"] = exposure_source
        return output

    # -- artifact roundtrip ------------------------------------------------
    def artifact_payload(self):
        if not self.fitted:
            raise ValueError("cannot export unfitted count head model")
        return {
            "artifactKind": ARTIFACT_KIND,
            "moduleVersion": self.moduleVersion,
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "modelFormat": "pickle_protocol5_sklearn_HGB_histogram_trees",
            "pythonVersion": platform.python_version(),
            "sklearnVersion": _sklearn_version(),
            "numpyVersion": np.__version__,
            "featureColumns": list(self.feature_columns),
            "featureLevel": self.feature_level,
            "hgbParams": _json_clean(self.hgb_params),
            "seed": self.seed,
            "trainingCutoff": self.training_cutoff,
            "fitManifest": (copy.deepcopy(self.fit_manifest)
                            if isinstance(self.fit_manifest, dict) else None),
            "fitManifestSha256": (mr.canonical_sha256(self.fit_manifest)
                                  if isinstance(self.fit_manifest, dict) else None),
            "trainedRows": self.trained_rows,
            "modes": dict(self.modes),
            "dispersion": _json_clean(self.dispersion),
            "statMetadata": _json_clean(self.stat_metadata),
            "rolePrior": (_json_clean(self.role_prior.metadata())
                          if self.role_prior else None),
            "opportunityMetadata": _json_clean(self.opportunity_metadata),
            "opportunityLedger": copy.deepcopy(self.opportunity_ledger),
            "opportunityLedgerBinding": copy.deepcopy(
                self.opportunity_ledger_binding),
            "opportunityLedgerSha256": (
                (self.opportunity_ledger or {}).get("ledgerSha256")),
            "opportunityEvidenceKind": self.opportunity_evidence_kind,
            "opportunityAuthority": bool(self.opportunity_authority),
            "opportunityAuthorityClaimed": bool(
                self.opportunity_authority_claimed),
            "opportunityAuthorityVerified": bool(
                self.opportunity_authority_verified),
            "opportunityAuthorityReason": self.opportunity_authority_reason,
            "opportunityLedgerRevalidated": bool(
                self.opportunity_ledger_validated),
            "opportunitySummaryData": copy.deepcopy(
                self.opportunity_summary_data),
            "trainingMetadata": _json_clean(self.training_metadata),
            "sourceVersions": _json_clean(self.source_versions),
            "tuningMetadata": _json_clean(self.tuning_metadata),
            "negativeOrInfAssetsSerializedAsString": True,
        }

    def save_artifact(self, path, *, arrays_compress=True):
        if not isinstance(self.fit_manifest, dict):
            raise mr.ConsumerEvidenceError(
                "missing_fit_evidence",
                "cannot save count artifact without point-in-time fit manifest")
        payload = self.artifact_payload()
        arrays = {}
        for stat in COUNT_STATS:
            if stat in self.models:
                arrays[f"model_{stat}"] = np.frombuffer(
                    pickle.dumps(self.models[stat], protocol=5), dtype=np.uint8)
            head = self.opportunity_heads.get(stat)
            if head is not None:
                arrays[f"opp_count_{stat}"] = np.frombuffer(
                    pickle.dumps(head["countEstimator"], protocol=5), dtype=np.uint8)
                if head.get("denominatorEstimator") is not None:
                    arrays[f"opp_denom_{stat}"] = np.frombuffer(
                        pickle.dumps(head["denominatorEstimator"], protocol=5),
                        dtype=np.uint8)
        manifest = mr.save_artifact(
            path, payload, candidate_id=self.candidateId,
            candidate_version=self.candidateVersion,
            training_cutoff=self.training_cutoff or "unspecified",
            fit_manifest=copy.deepcopy(self.fit_manifest),
            source_versions=self.source_versions,
            scoring_version=(model_module.scoring_version(self.scoring_weights)
                             if self.scoring_weights else None),
            arrays=arrays)
        return manifest

    @classmethod
    def load_artifact(cls, path, *, read_only=True, origin=None,
                      target_date=None, fold=None, evaluation_start=None,
                      evaluated_outcome_ids=None, require_authoritative=False,
                      opportunity_evidence_verifier=None):
        loaded = mr.load_artifact(
            path, read_only=read_only, origin=origin,
            target_date=target_date, fold=fold,
            evaluation_start=evaluation_start,
            evaluated_outcome_ids=evaluated_outcome_ids,
            require_authoritative=require_authoritative)
        manifest = loaded["manifest"]
        mr.reject_legacy_artifact_contract(
            manifest, context="count artifact")
        payload = loaded["payload"]
        arrays = loaded["arrays"] or {}
        fit_manifest = manifest.get("fitManifest")
        if not isinstance(fit_manifest, dict):
            fit_manifest = payload.get("fitManifest")
        if not isinstance(fit_manifest, dict):
            raise mr.ConsumerEvidenceError(
                "missing_fit_evidence", "count artifact missing required fitManifest")
        if (fit_manifest.get("fitManifestStatus")
                == replay.FIT_MANIFEST_PLACEHOLDER_STATUS
                or replay.is_placeholder_cutoff(fit_manifest.get("fitInformationCutoff"))):
            raise mr.ConsumerEvidenceError(
                "placeholder_artifact",
                "placeholder count artifact is rejected for prediction")
        try:
            validated_fit = replay.validate_fit_manifest(
                fit_manifest, require_authoritative=require_authoritative,
                context="count artifact fitManifest")
        except ValueError as error:
            raise mr.ConsumerEvidenceError(
                mr.classify_consumer_evidence_error(error), str(error),
                validatorError=str(error)) from error
        if payload.get("fitManifest") is not None and \
                mr.canonical_sha256(payload["fitManifest"]) != \
                mr.canonical_sha256(validated_fit):
            raise mr.ConsumerEvidenceError(
                "invalid_fit_manifest",
                "count payload fitManifest disagrees with manifest fitManifest")
        recorded_cutoff = payload.get("trainingCutoff") or manifest.get("trainingCutoff")
        if replay.is_placeholder_cutoff(recorded_cutoff):
            raise mr.ConsumerEvidenceError(
                "placeholder_cutoff", "count artifact trainingCutoff is a placeholder")
        try:
            resolved_cutoff = replay.resolve_cutoff(
                recorded_cutoff, label="count artifact trainingCutoff")
        except ValueError as error:
            raise mr.ConsumerEvidenceError(
                "unresolvable_cutoff", str(error)) from error
        if resolved_cutoff["value"] != validated_fit["fitInformationCutoff"]:
            raise mr.ConsumerEvidenceError(
                "invalid_fit_manifest",
                "count artifact trainingCutoff disagrees with fitManifest")
        mf.validate_feature_artifact_contract(
            manifest, payload, allow_subset_columns=True,
            context="counts artifact")
        if payload.get("artifactKind") != ARTIFACT_KIND:
            raise ValueError("artifact is not a task 6 count-head artifact")
        payload_module = str(payload.get("moduleVersion") or MODULE_VERSION)
        payload_candidate = str(payload.get("candidateVersion")
                                 or CANDIDATE_VERSION)
        if payload_module not in (MODULE_VERSION, *LEGACY_MODULE_VERSIONS):
            raise ValueError("unsupported count-head module version")
        if payload_candidate not in (CANDIDATE_VERSION,
                                     *LEGACY_CANDIDATE_VERSIONS):
            raise ValueError("unsupported count-head candidate version")
        if payload.get("sklearnVersion") != _sklearn_version():
            # Keep loading permissive for pinned 1.10.x patch-compatible envs.
            pass
        model = cls(
            feature_columns=payload.get("featureColumns"),
            feature_level=payload.get("featureLevel", "full"),
            hgb_params=payload.get("hgbParams"),
            dispersion_config=payload.get("dispersion"),
            seed=payload.get("seed", MODEL_SEED),
            tuning_metadata=payload.get("tuningMetadata"))
        # Preserve legacy fitted-artifact source versions read-only for A16b
        # integration while new fits/exports use the bumped versions.
        model.moduleVersion = payload_module
        model.candidateVersion = payload_candidate
        model.training_cutoff = resolved_cutoff["value"]
        model.fit_manifest = copy.deepcopy(validated_fit)
        model._fit_execution_timestamp = validated_fit.get("executionTimestamp")
        if manifest.get("availableAt") not in (None, ""):
            try:
                model._artifact_available_at = replay.canonical_timestamp(
                    manifest["availableAt"], label="availableAt")
            except ValueError as error:
                raise mr.ConsumerEvidenceError("invalid_evidence", str(error)) from error
        model.trained_rows = int(payload.get("trainedRows", 0))
        model.modes = dict(payload.get("modes") or {})
        model.stat_metadata = copy.deepcopy(payload.get("statMetadata") or {})
        model.source_versions = copy.deepcopy(payload.get("sourceVersions") or {})
        model.training_metadata = copy.deepcopy(payload.get("trainingMetadata") or {})
        model.opportunity_metadata = copy.deepcopy(
            payload.get("opportunityMetadata") or {})
        ledger_candidates = [
            payload.get("opportunityLedger"),
            fit_manifest.get("opportunityConsumedLedger"),
        ]
        ledger = next((item for item in ledger_candidates
                       if isinstance(item, dict)), None)
        any_opp_available = any(
            bool((entry or {}).get("available"))
            for entry in model.opportunity_metadata.values())
        opportunity_arrays = {
            key for key in arrays
            if key.startswith("opp_count_") or key.startswith("opp_denom_")}
        withheld_opportunity_stats = set()
        model.opportunity_ledger_validated = True
        if ledger is not None:
            audit = od.audit_opportunity_consumed_ledger(
                ledger, fit_cutoff=resolved_cutoff["value"],
                source_verifier=opportunity_evidence_verifier)
            if not audit.get("valid"):
                raise mr.ConsumerEvidenceError(
                    "invalid_opportunity_ledger", str(audit.get("reason")))
            metadata_ok, metadata_reason = \
                od.validate_opportunity_ledger_metadata(
                    ledger, audit, fit_manifest=fit_manifest,
                    payload=payload,
                    opportunity_metadata=model.opportunity_metadata,
                    artifact_synthetic_only=bool(
                        payload.get("syntheticOnly")
                        or fit_manifest.get("syntheticOnly")),
                    artifact_authoritative=bool(
                        fit_manifest.get("authoritative")))
            if not metadata_ok:
                raise mr.ConsumerEvidenceError(
                    "invalid_opportunity_ledger", str(metadata_reason))
            model.opportunity_ledger = copy.deepcopy(ledger)
            model.opportunity_ledger_binding = od.ledger_binding_summary(
                ledger)
            model.opportunity_evidence_kind = audit.get("derivedEvidenceKind")
            model.opportunity_authority_claimed = bool(
                audit.get("claimsRealAuthority"))
            if model.opportunity_authority_claimed and \
                    not audit.get("authorityVerified"):
                reason = (audit.get("authorityReason")
                          or "opportunity_ledger_authority_requires_retained_"
                             "evidence")
                if require_authoritative:
                    raise mr.ConsumerEvidenceError(
                        "opportunity_authority_unverified", str(reason))
                model.opportunity_authority = False
                model.opportunity_authority_verified = False
                model.opportunity_authority_reason = str(reason)
                model.opportunity_evidence_kind = "unverified_real_claim"
                for stat in COUNT_STATS:
                    meta = model.opportunity_metadata.get(stat)
                    if not isinstance(meta, dict):
                        continue
                    stat_summary = (audit.get("byStat") or {}).get(stat) or {}
                    if int(stat_summary.get("authoritativeRows") or 0) > 0 or \
                            meta.get("available") or \
                            meta.get("opportunity_available"):
                        withheld_opportunity_stats.add(stat)
                        meta["opportunityAuthority"] = False
                        meta["authoritativeSourceVerified"] = False
                        meta["evidenceKind"] = "unverified_real_claim"
                        meta["available"] = False
                        meta["opportunity_available"] = False
                        meta["denominator"] = "per_minute"
                        meta["reason"] = (
                            "opportunity_authority_requires_retained_evidence_"
                            "per_minute_fallback")
                        meta["authorityWithheldReason"] = str(reason)
            else:
                model.opportunity_authority = bool(
                    model.opportunity_authority_claimed and
                    audit.get("authorityVerified"))
                model.opportunity_authority_verified = bool(
                    audit.get("authorityVerified"))
                model.opportunity_authority_reason = audit.get(
                    "authorityReason")
        elif any_opp_available or opportunity_arrays:
            raise mr.ConsumerEvidenceError(
                "missing_opportunity_consumed_ledger",
                "legacy/fixture opportunity head without a C20 consumed-source "
                "ledger is not usable")
        else:
            model.opportunity_ledger = None
            model.opportunity_ledger_binding = None
            model.opportunity_evidence_kind = None
            model.opportunity_authority = False
            model.opportunity_authority_claimed = False
            model.opportunity_authority_verified = False
            model.opportunity_authority_reason = None
        # Missing estimator/ledger pair validation: an available opportunity
        # head must carry its estimator arrays, and arrays for unavailable or
        # unsupported stats are rejected.
        for stat in COUNT_STATS:
            meta = model.opportunity_metadata.get(stat) or {}
            meta_available = bool(
                meta.get("available") or meta.get("opportunity_available"))
            has_count = f"opp_count_{stat}" in arrays
            has_denom = f"opp_denom_{stat}" in arrays
            if stat in withheld_opportunity_stats:
                continue
            if ledger is not None:
                if meta_available and not has_count:
                    raise mr.ConsumerEvidenceError(
                        "missing_opportunity_estimator",
                        f"count artifact opportunity metadata for {stat} is "
                        "available but its estimator array is missing")
                if has_count and not meta_available:
                    raise mr.ConsumerEvidenceError(
                        "invalid_opportunity_metadata",
                        f"count artifact opportunity estimator for {stat} is "
                        "present while metadata marks it unavailable")
                if stat == "tov" and (has_count or has_denom):
                    raise mr.ConsumerEvidenceError(
                        "invalid_opportunity_metadata",
                        "count artifact carries an opportunity estimator for "
                        "unsupported stat tov")
                if has_denom and not has_count:
                    raise mr.ConsumerEvidenceError(
                        "missing_opportunity_estimator",
                        f"count artifact denominator estimator for {stat} has "
                        "no count estimator")
                if has_count and meta.get("denominatorModelFitted") is True \
                        and not has_denom:
                    raise mr.ConsumerEvidenceError(
                        "missing_opportunity_estimator",
                        f"count artifact denominator estimator for {stat} is "
                        "missing")
                if has_denom and meta.get("denominatorModelFitted") is False:
                    raise mr.ConsumerEvidenceError(
                        "invalid_opportunity_metadata",
                        f"count artifact denominator estimator for {stat} is "
                        "present while metadata marks it unfitted")
        model.opportunity_summary_data = copy.deepcopy(
            payload.get("opportunitySummaryData") or {})
        role_meta = payload.get("rolePrior")
        if role_meta:
            model.role_prior = RolePooledGammaPoisson()
            model.role_prior.prior_shape = float(role_meta.get(
                "priorShape", PRIOR_SHAPE))
            model.role_prior.prior_exposure_minutes = float(role_meta.get(
                "priorExposureMinutes", PRIOR_EXPOSURE_MINUTES))
            model.role_prior.fitted_rows = int(role_meta.get("fittedRows", 0))
            model.role_prior.training_cutoff = resolved_cutoff["value"]
            model.role_prior.params = copy.deepcopy(role_meta.get("stats") or {})
        for stat in COUNT_STATS:
            key = f"model_{stat}"
            if key in arrays:
                model.models[stat] = pickle.loads(bytes(arrays[key].tobytes()))
            count_key = f"opp_count_{stat}"
            if count_key in arrays and stat not in withheld_opportunity_stats:
                spec = copy.deepcopy(OPPORTUNITY_SPECS.get(stat, {}))
                head = {
                    "countEstimator": pickle.loads(bytes(arrays[count_key].tobytes())),
                    "denominatorEstimator": None,
                    "spec": spec,
                    "verifiedRows": model.opportunity_metadata.get(stat, {}).get(
                        "verifiedRows"),
                }
                denom_key = f"opp_denom_{stat}"
                if denom_key in arrays:
                    head["denominatorEstimator"] = pickle.loads(
                        bytes(arrays[denom_key].tobytes()))
                model.opportunity_heads[stat] = head
        model.fitted = True
        return model, manifest

    def model_summary(self):
        return {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "moduleVersion": self.moduleVersion,
            "fitted": self.fitted,
            "trainingCutoff": self.training_cutoff,
            "trainedRows": self.trained_rows,
            "featureColumnCount": len(self.feature_columns),
            "featureColumnsSha256": hashlib.sha256(
                json.dumps(self.feature_columns, separators=(",", ":")).encode()
            ).hexdigest(),
            "hgbParams": _json_clean(self.hgb_params),
            "modes": dict(self.modes),
            "dispersion": _json_clean(self.dispersion),
            "opportunity": self.opportunity_summary(),
            "opportunityLedgerSha256": (
                (self.opportunity_ledger or {}).get("ledgerSha256")),
            "opportunityEvidenceKind": self.opportunity_evidence_kind,
            "opportunityAuthority": bool(self.opportunity_authority),
            "opportunityAuthorityClaimed": bool(
                self.opportunity_authority_claimed),
            "opportunityAuthorityVerified": bool(
                self.opportunity_authority_verified),
            "opportunityAuthorityReason": self.opportunity_authority_reason,
            "opportunityLedgerRevalidated": bool(
                self.opportunity_ledger_validated),
            "opportunitySummaryData": copy.deepcopy(
                self.opportunity_summary_data),
            "trainingMetadata": _json_clean(self.training_metadata),
            "tuningMetadata": _json_clean(self.tuning_metadata),
            "sourceVersions": _json_clean(self.source_versions),
        }


def _sklearn_version():
    try:
        import sklearn
        return sklearn.__version__
    except Exception:  # pragma: no cover
        return "unavailable"


# ---------------------------------------------------------------------------
# Development tuning
def _outcome_map(outcomes):
    if isinstance(outcomes, dict):
        return outcomes
    return {record["outcomeId"]: record
            for record in (outcomes or []) if isinstance(record, dict)
            and record.get("outcomeId")}


def _extract_played_rows(cases, outcomes, *, case_weights=None):
    outcomes = _outcome_map(outcomes)
    if case_weights is not None and len(case_weights) != len(cases):
        raise ValueError("case_weights must align with cases")
    rows = []
    for index, case in enumerate(cases):
        outcome = outcomes.get(case.get("outcomeId"))
        if not isinstance(outcome, dict):
            continue
        minutes = _minutes(outcome)
        if minutes is None:
            continue
        weight = _case_weight(
            case, case_weights[index] if case_weights is not None else None)
        if weight is None:
            continue
        box = _canonical_box(outcome)
        if box is None:
            continue
        counts = np.full(len(COUNT_STATS), np.nan, dtype=float)
        for stat_index, stat in enumerate(COUNT_STATS):
            value = _safe_float(box.get(stat))
            if value is not None and value >= 0 and abs(value - round(value)) <= 1e-6:
                counts[stat_index] = float(round(value))
        opportunity = {}
        for stat in COUNT_STATS:
            exposure = outcome_opportunity_exposure(outcome, stat)
            if exposure is not None:
                opportunity[stat] = exposure
        rows.append({
            "case": case, "outcome": outcome,
            "outcomeId": case.get("outcomeId"), "minutes": float(minutes),
            "caseWeight": float(weight), "counts": counts,
            "opportunity": opportunity, "role": role_group(case),
            "group": dispersion_group(case),
        })
    return rows


def _fold_params(fold):
    if isinstance(fold, dict):
        return dict(fold)
    for spec in mf.ROLLING_FOLDS:
        if int(spec["fold"]) == int(fold):
            return dict(spec)
    raise ValueError(f"unknown rolling fold: {fold!r}")


def _fold_cases(cases, fold_spec):
    train_start = str(fold_spec.get("trainStart") or mf.SPLIT_TRAINING[0])[:10]
    train_end = str(fold_spec["trainEnd"])[:10]
    val_start = str(fold_spec["validationStart"])[:10]
    val_end = str(fold_spec["validationEnd"])[:10]
    training = [case for case in cases
                if train_start <= str(case.get("targetDate", ""))[:10] <= train_end]
    validation = [case for case in cases
                  if val_start <= str(case.get("targetDate", ""))[:10] <= val_end]
    return training, validation


def _role_prior_rates_for_cases(role_prior, stat, cases):
    entry = role_prior.params[stat]
    pooled = entry["pooled"]
    rates = np.empty(len(cases), dtype=float)
    shapes = np.empty(len(cases), dtype=float)
    for i, case in enumerate(cases):
        role = role_group(case)
        params = entry["roles"].get(role, pooled)
        rates[i] = params["meanRatePerMinute"]
        shapes[i] = params["shape"]
    return rates, shapes


def case_seed_for(case, scoring_weights=None):
    """Shared deterministic per-case seed rule (case seed or shared hash)."""
    explicit = case.get("seed")
    if explicit is not None:
        return int(explicit)
    weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    return int(mf.case_seed(
        case.get("origin"), case.get("targetDate"), case.get("gameId"),
        case.get("playerId"), model_module.scoring_version(weights),
        case.get("featureVersion", mf.FEATURE_VERSION)))


def _build_tuning_fold(cases, outcomes, columns, fold_spec, *,
                       exposure_sample_count=0, scoring_weights=None):
    train_cases, val_cases = _fold_cases(cases, fold_spec)
    train_rows = _extract_played_rows(train_cases, outcomes)
    val_rows = _extract_played_rows(val_cases, outcomes)
    train_features = feature_matrix([row["case"] for row in train_rows], columns)
    val_features = feature_matrix([row["case"] for row in val_rows], columns)
    train_counts = (np.stack([row["counts"] for row in train_rows], axis=0)
                    if train_rows else np.zeros((0, len(COUNT_STATS))))
    val_counts = (np.stack([row["counts"] for row in val_rows], axis=0)
                  if val_rows else np.zeros((0, len(COUNT_STATS))))
    train_minutes = np.asarray([row["minutes"] for row in train_rows], dtype=float)
    train_weights = np.asarray([row["caseWeight"] for row in train_rows], dtype=float)
    val_weights = np.asarray([row["caseWeight"] for row in val_rows], dtype=float)
    train_roles = [row["role"] for row in train_rows]
    role_prior = RolePooledGammaPoisson.from_arrays(
        train_roles, train_minutes, train_weights, train_counts,
        cutoff=fold_spec["trainEnd"])
    val_mean_minutes = np.asarray([
        _pregame_mean_minutes_estimate(row["case"]) for row in val_rows
    ], dtype=float)
    val_exposure_minutes = None
    if exposure_sample_count and val_rows:
        samples = int(exposure_sample_count)
        val_exposure_minutes = np.asarray([
            _generated_exposure_arrays(
                row["case"], draw_count=samples,
                seed=case_seed_for(row["case"], scoring_weights))["gameMinutes"]
            for row in val_rows
        ], dtype=float)
    val_prior_rates = {}
    val_prior_shapes = {}
    for stat in COUNT_STATS:
        rates, shapes = _role_prior_rates_for_cases(
            role_prior, stat, [row["case"] for row in val_rows])
        val_prior_rates[stat] = rates
        val_prior_shapes[stat] = shapes
    return {
        "fold": fold_spec.get("fold"), "spec": fold_spec,
        "trainFeatures": train_features, "trainCounts": train_counts,
        "trainMinutes": train_minutes, "trainWeights": train_weights,
        "trainRoles": train_roles,
        "valFeatures": val_features, "valCounts": val_counts,
        "valWeights": val_weights, "valMeanMinutes": val_mean_minutes,
        "valExposureMinutes": val_exposure_minutes,
        "valGroups": [row["group"] for row in val_rows],
        "valCasesCount": len(val_rows),
        "rolePriorRates": val_prior_rates,
        "rolePriorShapes": val_prior_shapes,
        "rolePrior": role_prior,
    }


def _fit_predict_fold_stat(fold_data, stat_index, stat, params, columns,
                           seed=MODEL_SEED):
    counts = fold_data["trainCounts"]
    minutes = fold_data["trainMinutes"]
    weights = fold_data["trainWeights"]
    mask = np.isfinite(counts[:, stat_index]) & (counts[:, stat_index] >= 0)
    stat_counts = counts[mask, stat_index]
    if len(stat_counts) == 0 or float(stat_counts.sum()) <= 0:
        rates = fold_data["rolePriorRates"][stat].copy()
        return rates, "role_pooled_prior"
    targets = stat_counts / minutes[mask]
    sample_weight = minutes[mask] * weights[mask]
    estimator = _fit_poisson_hgb(
        fold_data["trainFeatures"][mask], targets, sample_weight, params,
        seed=seed)
    raw_rates = _predict_rates(estimator, fold_data["valFeatures"])
    fallback = fold_data["rolePriorRates"][stat]
    rates = np.empty(len(raw_rates), dtype=float)
    for i, value in enumerate(raw_rates):
        clipped = _clip_predicted_rate(float(value))
        rates[i] = clipped if clipped is not None else float(fallback[i])
    return rates, "boosted_poisson"


def tune_count_heads(cases, outcomes, *, feature_columns=None,
                     feature_level="full", tuning_folds=(1, 2, 3, 4),
                     dev_folds=(5, 6), hgb_grid=HGB_TUNING_GRID,
                     shape_grid=SHAPE_GRID, seed=MODEL_SEED,
                     dev_exposure_samples=32, scoring_weights=None,
                     hgb_base_params=None, progress=None):
    """Tune shared HGB settings on earlier folds and dev dispersion/fallback.

    Tuning folds 1-4 are strictly inside the shared training split; dev folds
    5-6 are the frozen development blocks.  Reserved diagnostic rows are never
    read or used here.  HGB settings are selected by weighted Poisson count
    log score on folds 1-4 with the pregame expected-minutes point estimate;
    dispersion shapes and the per-stat boosted/role-pooled fallback are
    selected on dev OOF folds 5-6 using deterministic generated exposure
    draws (stand-in for task 4) and the exact mixture count log score over
    those draws, matching the exposure mixture used at inference.
    """
    columns = resolve_feature_columns(feature_columns, feature_level=feature_level)
    outcomes = _outcome_map(outcomes)
    fold_specs = {int(spec["fold"]): dict(spec) for spec in mf.ROLLING_FOLDS}
    tuning_fold_ids = [int(x) for x in tuning_folds]
    dev_fold_ids = [int(x) for x in dev_folds]
    for fold_id in tuning_fold_ids:
        if fold_id not in fold_specs:
            raise ValueError(f"unknown tuning fold {fold_id}")
        if fold_id > 4:
            raise ValueError("HGB tuning folds must be earlier folds 1-4")
    for fold_id in dev_fold_ids:
        if fold_id not in fold_specs:
            raise ValueError(f"unknown development fold {fold_id}")
    exposure_samples = int(dev_exposure_samples)
    if exposure_samples <= 0:
        raise ValueError("dev_exposure_samples must be positive")
    if progress:
        progress("building tuning fold matrices")
    tuning_data = [
        _build_tuning_fold(cases, outcomes, columns, fold_specs[fold_id])
        for fold_id in tuning_fold_ids
    ]
    base_params = _hgb_params(hgb_base_params)
    config_results = []
    for override in hgb_grid:
        params = dict(base_params)
        params.update(override)
        params["loss"] = "poisson"
        params["early_stopping"] = False
        per_stat_weighted_loss = {stat: 0.0 for stat in COUNT_STATS}
        per_stat_weight = {stat: 0.0 for stat in COUNT_STATS}
        if progress:
            progress(f"tuning HGB config leaves={params['max_leaf_nodes']} "
                     f"leaf={params['min_samples_leaf']}")
        for fold_data in tuning_data:
            val_counts = fold_data["valCounts"]
            val_weights = fold_data["valWeights"]
            mean_minutes = fold_data["valMeanMinutes"]
            for stat_index, stat in enumerate(COUNT_STATS):
                rates, _ = _fit_predict_fold_stat(
                    fold_data, stat_index, stat, params, columns, seed=seed)
                mask = np.isfinite(val_counts[:, stat_index]) & (val_counts[:, stat_index] >= 0)
                if not mask.any():
                    continue
                actual = val_counts[mask, stat_index]
                means = rates[mask] * mean_minutes[mask]
                logp = count_logscore_array(actual, means, math.inf)
                weights = val_weights[mask]
                per_stat_weighted_loss[stat] += float(-np.sum(weights * logp))
                per_stat_weight[stat] += float(np.sum(weights))
        per_stat_score = {
            stat: (per_stat_weighted_loss[stat] / per_stat_weight[stat]
                   if per_stat_weight[stat] > 0 else None)
            for stat in COUNT_STATS
        }
        config_results.append({
            "params": _json_clean(params),
            "perStatNegativeLogScore": _json_clean(per_stat_score),
            "meanNegativeLogScore": float(np.mean([
                per_stat_score[stat] for stat in COUNT_STATS
                if per_stat_score[stat] is not None
            ])) if any(per_stat_score[s] is not None for s in COUNT_STATS) else None,
        })
    selected_config = min(
        config_results,
        key=lambda entry: (entry["meanNegativeLogScore"] if
                           entry["meanNegativeLogScore"] is not None else math.inf))
    selected_hgb_params = dict(selected_config["params"])
    selected_hgb_params["loss"] = "poisson"
    selected_hgb_params["early_stopping"] = False
    if progress:
        progress("building development OOF predictions")
    dev_data = [
        _build_tuning_fold(
            cases, outcomes, columns, fold_specs[fold_id],
            exposure_sample_count=exposure_samples,
            scoring_weights=scoring_weights)
        for fold_id in dev_fold_ids
    ]
    # OOF per-stat rates + role-prior fallback statistics across dev folds,
    # expanded over deterministic generated exposure draws per validation case.
    # Each case retains its own [D] conditional means so dispersion selection
    # scores the exact mixture predictive pmf.
    stat_dev = {stat: {
        "means": [], "role_means": [], "role_shapes": [],
        "actuals": [], "weights": [], "groups": [],
        "case_groups": [], "case_weights": [],
    } for stat in COUNT_STATS}
    for fold_data in dev_data:
        val_counts = fold_data["valCounts"]
        val_weights = fold_data["valWeights"]
        groups = fold_data["valGroups"]
        exposure_minutes = fold_data["valExposureMinutes"]
        if exposure_minutes is None and len(val_counts):
            exposure_minutes = fold_data["valMeanMinutes"][:, None]
        for stat_index, stat in enumerate(COUNT_STATS):
            rates, _ = _fit_predict_fold_stat(
                fold_data, stat_index, stat, selected_hgb_params, columns,
                seed=seed)
            mask = np.isfinite(val_counts[:, stat_index]) & (val_counts[:, stat_index] >= 0)
            if not mask.any():
                continue
            actual = val_counts[mask, stat_index]
            weights = val_weights[mask]
            minutes = exposure_minutes[mask]
            if minutes.ndim == 1:
                minutes = minutes[:, None]
            means = rates[mask][:, None] * minutes
            role_means = fold_data["rolePriorRates"][stat][mask][:, None] * minutes
            role_shapes_case = fold_data["rolePriorShapes"][stat][mask]
            selected_groups = [group for group, keep in zip(groups, mask) if keep]
            stat_dev[stat]["means"].append(means)
            stat_dev[stat]["role_means"].append(role_means)
            stat_dev[stat]["role_shapes"].append(role_shapes_case)
            stat_dev[stat]["actuals"].append(actual)
            stat_dev[stat]["weights"].append(weights)
            stat_dev[stat]["groups"].extend(selected_groups)
            stat_dev[stat]["case_groups"].extend(selected_groups)
            stat_dev[stat]["case_weights"].extend(weights.tolist())
    dispersion_stats = {}
    fallback_comparison = {}
    fallback_by_stat = {}
    for stat in COUNT_STATS:
        means = (np.concatenate(stat_dev[stat]["means"], axis=0)
                 if stat_dev[stat]["means"] else np.zeros((0, exposure_samples)))
        actuals = (np.concatenate(stat_dev[stat]["actuals"])
                   if stat_dev[stat]["actuals"] else np.zeros(0))
        weights = (np.concatenate(stat_dev[stat]["weights"])
                   if stat_dev[stat]["weights"] else np.zeros(0))
        role_means = (np.concatenate(stat_dev[stat]["role_means"], axis=0)
                      if stat_dev[stat]["role_means"] else np.zeros((0, exposure_samples)))
        role_shapes = (np.concatenate(stat_dev[stat]["role_shapes"])
                       if stat_dev[stat]["role_shapes"] else np.zeros(0))
        groups = stat_dev[stat]["groups"]
        selection = select_dispersion_grid(
            stat, means, actuals, weights, groups, grid=shape_grid)
        case_groups = stat_dev[stat]["case_groups"]
        case_weights = stat_dev[stat]["case_weights"]
        selection["selectedGroupCounts"] = {
            str(group): {
                "cases": int(sum(1 for g in case_groups if g == group)),
                "weightSum": float(sum(
                    weight for g, weight in zip(case_groups, case_weights)
                    if g == group)),
            } for group in sorted(set(case_groups))
        }
        selection["dispersionEvaluationExposureSamplesPerCase"] = exposure_samples
        dispersion_stats[stat] = selection
        # Per-stat boosted vs role-pooled development mixture log score.
        boosted_terms = np.zeros(len(actuals), dtype=float)
        role_terms = np.zeros(len(actuals), dtype=float)
        if len(actuals):
            group_array = np.asarray(groups, dtype=object)
            for group in sorted(set(groups)):
                indices = np.flatnonzero(group_array == group)
                if not len(indices):
                    continue
                shape_label_value = selection["groupShapes"].get(
                    group, selection["pooledShape"])
                boosted_terms[indices] = mixture_logscore_array(
                    actuals[indices], means[indices], shape_value(shape_label_value))
            for role_shape in np.unique(role_shapes):
                indices = np.flatnonzero(role_shapes == role_shape)
                if not len(indices):
                    continue
                role_terms[indices] = mixture_logscore_array(
                    actuals[indices], role_means[indices], float(role_shape))
        total_weight = float(weights.sum()) if len(weights) else 0.0
        boosted_loss = (float(-np.sum(weights * boosted_terms) / total_weight)
                        if total_weight > 0 else None)
        role_loss = (float(-np.sum(weights * role_terms) / total_weight)
                     if total_weight > 0 else None)
        zero_target = False
        if boosted_loss is None or role_loss is None:
            selected_mode = "role_pooled_prior" if not len(weights) else "boosted_poisson"
            if not len(weights):
                zero_target = True
        elif boosted_loss <= role_loss:
            selected_mode = "boosted_poisson"
        else:
            selected_mode = "role_pooled_prior"
        fallback_by_stat[stat] = selected_mode
        fallback_comparison[stat] = {
            "boostedLogScore": boosted_loss,
            "rolePooledLogScore": role_loss,
            "selectedMode": selected_mode,
            "selectionRule": ("boosted when development mixture count log score <= "
                              "role-pooled Gamma-Poisson; otherwise role-pooled fallback"),
            "zeroTargetDetectedInOof": zero_target,
        }
    dispersion_config = {
        "grid": [shape_label(value) for value in shape_grid],
        "stats": dispersion_stats,
        "source": "task6_development_oof_mixture_count_log_score",
        "shrinkWeight": DISPERSION_SHRINK_WEIGHT,
        "minGroupWeight": MIN_GROUP_WEIGHT,
    }
    tuning = {
        "tuningVersion": "part2-task6-tuning-2",
        "moduleVersion": MODULE_VERSION,
        "protocol": {
            "tuningFolds": tuning_fold_ids,
            "developmentFolds": dev_fold_ids,
            "reservedDiagnosticUsed": False,
            "tuningFoldDates": [
                {k: fold_specs[fold_id][k] for k in
                 ("fold", "trainEnd", "validationStart", "validationEnd")}
                for fold_id in tuning_fold_ids],
            "developmentFoldDates": [
                {k: fold_specs[fold_id][k] for k in
                 ("fold", "trainEnd", "validationStart", "validationEnd")}
                for fold_id in dev_fold_ids],
            "tuningMetric": ("weighted Poisson count log score on pregame "
                             "expected-minutes point estimate (stand-in)"),
            "dispersionMetric": ("weighted mixed Gamma-Poisson/NB2 count log "
                                 "score over generated exposure draws"),
            "exposureForTuning": "pregame mean minutes estimate (stand-in)",
            "exposureForDispersionAndFallback": (
                "task6 deterministic generated pregame exposure stand-in "
                f"({exposure_samples} draws per case; not task 4 real output)"),
            "frequencyWeighting": (
                "caseWeight 1/origins (sum 1 per outcome); each case counted "
                "at its case weight in the exposure-mixture predictive log score"),
            "featureColumns": len(columns),
            "featureLevel": feature_level,
            "featureColumnsSha256": hashlib.sha256(
                json.dumps(columns, separators=(",", ":")).encode()).hexdigest(),
            "trainingRowsPerFold": [
                {"fold": fold_data["fold"],
                 "trainingPlayedCases": int(len(fold_data["trainMinutes"])),
                 "validationPlayedCases": fold_data["valCasesCount"]}
                for fold_data in tuning_data],
            "developmentRowsPerFold": [
                {"fold": fold_data["fold"],
                 "trainingPlayedCases": int(len(fold_data["trainMinutes"])),
                 "validationPlayedCases": fold_data["valCasesCount"]}
                for fold_data in dev_data],
        },
        "selectedHgbParams": _json_clean(selected_hgb_params),
        "hgbGridResults": _json_clean(config_results),
        "dispersionConfig": _json_clean(dispersion_config),
        "fallbackByStat": fallback_by_stat,
        "fallbackComparison": _json_clean(fallback_comparison),
        "seed": int(seed),
    }
    return tuning


# ---------------------------------------------------------------------------
# Batch inference for evaluation (matches the production prediction logic)
def _case_feature_matrix_with_mask(cases, columns):
    matrix = np.full((len(cases), len(columns)), np.nan, dtype=np.float32)
    available = np.zeros(len(cases), dtype=bool)
    for index, case in enumerate(cases):
        row = case_feature_row(case, columns)
        if row is not None:
            matrix[index] = row
            available[index] = True
    return matrix, available


def _role_prior_case_params(role_prior, stat, cases):
    entry = role_prior.params[stat]
    pooled = entry["pooled"]
    roles = entry["roles"]
    rates = np.empty(len(cases), dtype=float)
    shapes = np.empty(len(cases), dtype=float)
    keys = []
    for index, case in enumerate(cases):
        role = role_group(case)
        params = roles.get(role, pooled)
        rates[index] = params["meanRatePerMinute"]
        shapes[index] = params["shape"]
        keys.append(role if role in roles else "__pooled__")
    return rates, shapes, keys


def _batch_dispersion_shapes(model, stat, cases):
    entry = model.dispersion["stats"][stat]
    group_shapes = entry.get("groupShapes") or {}
    pooled_label = entry.get("pooledShape", "inf")
    shapes = np.empty(len(cases), dtype=float)
    labels = []
    sources = Counter()
    for index, case in enumerate(cases):
        group = dispersion_group(case)
        if group in group_shapes:
            label = group_shapes[group]
            source = "fitted_role_history_group"
        else:
            label = pooled_label
            source = "fitted_pooled"
        value = shape_value(label)
        shapes[index] = value
        labels.append(str(shape_label(value)))
        sources[source] += 1
    return shapes, labels, sources


def _batch_predict_stat(model, stat, cases, exposure_minutes, seeds,
                        features, features_available):
    """Vectorized mean draws + production-identical draws for one count stat.

    The conditional means are computed in batch (HGB batch predict, role prior
    lookup, optional opportunity denominator distribution) while the final
    draws use the exact per-case deterministic stat stream and the same
    ``gamma_poisson_draws`` call as ``CountHeadModel._predict_stat``.
    """
    if not model.fitted:
        raise ValueError("count head model must be fitted before evaluation")
    if stat not in COUNT_STATS:
        raise ValueError(f"unsupported count stat: {stat!r}")
    minutes = np.asarray(exposure_minutes, dtype=float)
    if minutes.ndim != 2:
        raise ValueError("exposure_minutes must be [N, D]")
    n, draw_count = minutes.shape
    if len(cases) != n or len(seeds) != n or features.shape[0] != n:
        raise ValueError("batch inputs must align on N cases")
    seeds = [int(seed) for seed in seeds]
    mode = model.modes.get(stat, "unfitted")
    if mode == "unfitted":
        raise ValueError("count head model is not fitted")
    stat_meta = model.stat_metadata.get(stat, {})
    zero_target = bool(stat_meta.get("zeroTarget"))
    role_rate, role_shape, _ = _role_prior_case_params(
        model.role_prior, stat, cases)
    fitted_shapes, fitted_labels, dispersion_sources = _batch_dispersion_shapes(
        model, stat, cases)
    mean_draws = np.empty((n, draw_count), dtype=float)
    final_shape = fitted_shapes.copy()
    final_labels = list(fitted_labels)
    fallback_mask = np.zeros(n, dtype=bool)
    fallback_reasons = Counter()
    mode_counts = Counter()
    denominator_counts = Counter()
    opportunity_used_count = 0
    denominator_model_used_count = 0
    opp_fallback_reasons = Counter()
    if mode in ("unfitted",):
        mode = "role_pooled_prior"
    base_role_fallback = (mode in ("role_pooled_prior", "role_pooled_fallback")
                          or zero_target or stat not in model.models)
    for index in range(n):
        if base_role_fallback or not bool(features_available[index]):
            fallback_mask[index] = True
            final_shape[index] = role_shape[index]
            final_labels[index] = shape_label(role_shape[index])
            mean_draws[index] = role_rate[index] * minutes[index]
            if zero_target:
                reason = "zero_training_target_role_pooled_prior"
            elif not bool(features_available[index]):
                reason = "missing_case_features_role_pooled_fallback"
            else:
                reason = "development_log_score_role_pooled_fallback"
            fallback_reasons[reason] += 1
            mode_counts["role_pooled_prior"] += 1
    boosted_rows = np.flatnonzero(~fallback_mask)
    if len(boosted_rows):
        estimator = model.models.get(stat)
        if estimator is None:
            for index in boosted_rows:
                fallback_mask[index] = True
                final_shape[index] = role_shape[index]
                final_labels[index] = shape_label(role_shape[index])
                mean_draws[index] = role_rate[index] * minutes[index]
                fallback_reasons["missing_hgb_estimator_role_pooled_fallback"] += 1
                mode_counts["role_pooled_prior"] += 1
        else:
            try:
                raw_rates = _predict_rates(estimator, features[boosted_rows])
            except Exception as error:  # pragma: no cover - defensive guard
                raw_rates = np.full(len(boosted_rows), np.nan, dtype=float)
                fallback_reasons[f"hgb_predict_error_{type(error).__name__}"] += 0
            for position, index in enumerate(boosted_rows):
                clipped = _clip_predicted_rate(float(raw_rates[position]))
                if clipped is None:
                    fallback_mask[index] = True
                    final_shape[index] = role_shape[index]
                    final_labels[index] = shape_label(role_shape[index])
                    mean_draws[index] = role_rate[index] * minutes[index]
                    fallback_reasons["invalid_hgb_rate_role_pooled_fallback"] += 1
                    mode_counts["role_pooled_prior"] += 1
                else:
                    mean_draws[index] = clipped * minutes[index]
                    mode_counts["boosted_poisson"] += 1
    # Optional verified opportunity denominator head.
    opp_head = model.opportunity_heads.get(stat)
    if opp_head is not None:
        using_rows = np.flatnonzero(~fallback_mask)
        if len(using_rows):
            try:
                opp_rate_raw = _predict_rates(
                    opp_head["countEstimator"], features[using_rows])
            except Exception:
                opp_rate_raw = None
            denominator_estimator = opp_head.get("denominatorEstimator")
            denominator_rate_raw = None
            if denominator_estimator is not None:
                try:
                    denominator_rate_raw = _predict_rates(
                        denominator_estimator, features[using_rows])
                except Exception:
                    denominator_rate_raw = None
            spec = opp_head["spec"]
            for position, index in enumerate(using_rows):
                opp_rate = (_clip_predicted_rate(float(opp_rate_raw[position]))
                            if opp_rate_raw is not None else None)
                if opp_rate is None:
                    denominator_counts["per_minute"] += 1
                    opp_fallback_reasons[
                        "opportunity_event_rate_prediction_unavailable"] += 1
                    continue
                usable = False
                if (denominator_estimator is not None
                        and denominator_rate_raw is not None):
                    denom_rate = _clip_predicted_rate(
                        float(denominator_rate_raw[position]))
                    if denom_rate is not None and denom_rate > 0:
                        denom_rng = _stream_rng(
                            seeds[index], OPPORTUNITY_DENOM_STREAM_TAGS[stat])
                        if spec.get("teamGame"):
                            mean_denom = np.full(
                                len(minutes[index]), float(denom_rate),
                                dtype=float)
                        else:
                            mean_denom = denom_rate * minutes[index]
                        shape_denom = OPPORTUNITY_DENOMINATOR_SHAPE
                        denom_draws = denom_rng.gamma(
                            shape=shape_denom,
                            scale=np.maximum(mean_denom, 0.0) / shape_denom)
                        mean_draws[index] = opp_rate * denom_draws
                        usable = True
                        denominator_counts[spec["denominator"]] += 1
                        denominator_model_used_count += 1
                        opportunity_used_count += 1
                    else:
                        opp_fallback_reasons[
                            "denominator_forecast_unavailable_or_nonpositive"] += 1
                if not usable:
                    feature_column = spec.get("feature")
                    feature_value = (case_feature_value(cases[index], feature_column)
                                     if feature_column else None)
                    if feature_value is not None and feature_value > 0:
                        opp_fallback_reasons[
                            "opportunity_per100_feature_retained_as_predictor_"
                            "only_no_verified_possession_conversion"] += 1
                    else:
                        opp_fallback_reasons[
                            "no_forecastable_pregame_opportunity_exposure"] += 1
                    denominator_counts["per_minute"] += 1
    if int(fallback_mask.sum()) > 0:
        denominator_counts["per_minute_role_pooled_prior"] = int(
            fallback_mask.sum())
    if opp_head is None and int((~fallback_mask).sum()) > 0:
        denominator_counts["per_minute"] += int((~fallback_mask).sum())
    draws = np.empty((n, draw_count), dtype=np.int64)
    for index in range(n):
        rng = stat_rng(seeds[index], stat)
        draws[index] = gamma_poisson_draws(
            mean_draws[index], float(final_shape[index]), rng)
    predicted_mean = mean_draws.mean(axis=1)
    p1_plus, p2_plus = _mixture_zero_one_probs(mean_draws, final_shape)
    metadata = {
        "mode": mode,
        "zeroTarget": zero_target,
        "tunedFallback": bool(stat_meta.get("tunedFallback")),
        "modeCounts": dict(mode_counts),
        "fallbackReasons": dict(fallback_reasons),
        "fallbackStatCount": int(fallback_mask.sum()),
        "denominatorCounts": dict(denominator_counts),
        "opportunityUsedCount": int(opportunity_used_count),
        "denominatorModelUsedCount": int(denominator_model_used_count),
        "opportunityFallbackReasons": dict(opp_fallback_reasons),
        "opportunityLedgerSha256": (
            (model.opportunity_ledger or {}).get("ledgerSha256")),
        "opportunityEvidenceKind": model.opportunity_evidence_kind,
        "opportunityAuthority": bool(model.opportunity_authority),
        "predictedOpportunitiesGeneratedBeforeTargetOutcomes": True,
        "targetGameOpportunitiesUsedAsPredictors": False,
        "dispersionSourceCounts": dict(dispersion_sources),
    }
    return {
        "meanDraws": mean_draws,
        "shapes": final_shape,
        "shapeLabels": final_labels,
        "draws": draws,
        "predictedMean": predicted_mean,
        "p1Plus": p1_plus,
        "p2Plus": p2_plus,
        "metadata": metadata,
    }


def _batch_role_baseline_stat(role_model, stat, cases, exposure_minutes, seeds):
    minutes = np.asarray(exposure_minutes, dtype=float)
    n, draw_count = minutes.shape
    rates, shapes, _ = _role_prior_case_params(role_model, stat, cases)
    mean_draws = rates[:, None] * minutes
    draws = np.empty((n, draw_count), dtype=np.int64)
    tag = BASELINE_ROLE_STREAM_TAGS[stat]
    for index in range(n):
        rng = _stream_rng(int(seeds[index]), tag)
        draws[index] = gamma_poisson_draws(
            mean_draws[index], float(shapes[index]), rng)
    predicted_mean = mean_draws.mean(axis=1)
    p1_plus, p2_plus = _mixture_zero_one_probs(mean_draws, shapes)
    return {
        "meanDraws": mean_draws,
        "shapes": shapes,
        "draws": draws,
        "predictedMean": predicted_mean,
        "p1Plus": p1_plus,
        "p2Plus": p2_plus,
    }


def _batch_historical_stat(hist_model, stat, cases, exposure_minutes, seeds,
                           actuals):
    minutes = np.asarray(exposure_minutes, dtype=float)
    n, draw_count = minutes.shape
    stacks = hist_model.pmf[stat]
    tag = BASELINE_HIST_STREAM_TAGS[stat]
    predicted_mean = np.empty(n, dtype=float)
    p1_plus = np.empty(n, dtype=float)
    p2_plus = np.empty(n, dtype=float)
    log_scores = np.empty(n, dtype=float)
    draws = np.empty((n, draw_count), dtype=np.int64)
    for index, case in enumerate(cases):
        stack = stacks.get(role_group(case), stacks["__pooled__"])
        bands = historical_minute_band(minutes[index])
        n_bands = stack.shape[0]
        band_weights = np.bincount(bands, minlength=n_bands).astype(float)
        band_weights = band_weights / max(band_weights.sum(), 1.0)
        pmf = band_weights @ stack
        support = np.arange(len(pmf), dtype=float)
        predicted_mean[index] = float(np.dot(pmf, support))
        p0 = float(pmf[0]) if len(pmf) else 0.0
        p1 = float(pmf[1]) if len(pmf) > 1 else 0.0
        p1_plus[index] = float(np.clip(1.0 - p0, 0.0, 1.0))
        p2_plus[index] = float(np.clip(1.0 - p0 - p1, 0.0, 1.0))
        observed = int(round(float(actuals[index])))
        probability = float(pmf[observed]) if observed < len(pmf) else 0.0
        log_scores[index] = math.log(max(probability, 1e-6))
        # Sampling matches HistoricalCountBaseline.predict_draws exactly.
        rng = _stream_rng(int(seeds[index]), tag)
        support_int = np.arange(stack.shape[1], dtype=np.int64)
        case_draws = np.zeros(draw_count, dtype=np.int64)
        for band in np.unique(bands):
            mask = bands == band
            band_pmf = stack[int(band)]
            band_pmf = band_pmf / max(band_pmf.sum(), 1e-12)
            values = support_int[np.searchsorted(
                np.cumsum(band_pmf), rng.random(int(mask.sum())), side="right")]
            case_draws[mask] = np.minimum(values, support_int[-1])
        draws[index] = case_draws
    return {
        "draws": draws,
        "predictedMean": predicted_mean,
        "p1Plus": p1_plus,
        "p2Plus": p2_plus,
        "logScore": log_scores,
    }


def _empirical_crps_matrix(draws, actuals):
    """Vectorized empirical CRPS matching ``ml_replay.empirical_crps``."""
    values = np.asarray(draws, dtype=float)
    y = np.asarray(actuals, dtype=float).reshape(-1)
    if values.ndim != 2 or values.shape[0] != len(y):
        raise ValueError("draws must be [N, D] aligned with actuals")
    n_cases, draw_count = values.shape
    if draw_count <= 0:
        raise ValueError("draws must contain at least one draw")
    if n_cases == 0:
        return np.zeros(0, dtype=float)
    ordered = np.sort(values, axis=1)
    first = np.mean(np.abs(ordered - y[:, None]), axis=1)
    coefficients = 2.0 * np.arange(draw_count, dtype=float) - draw_count + 1.0
    second = (ordered @ coefficients) / float(draw_count * draw_count)
    return first - second


# ---------------------------------------------------------------------------
# Evaluation metrics / calibration
def _week_block(day):
    parsed = date.fromisoformat(str(day)[:10])
    iso = parsed.isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"


def _weighted_mean(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return None
    return float(np.sum(values[mask] * weights[mask]) / np.sum(weights[mask]))


def _weighted_quantile(values, weights, quantile):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[mask], weights[mask]
    if not len(values):
        return None
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    if len(values) == 1:
        return float(values[0])
    total = float(np.sum(weights))
    positions = (np.cumsum(weights) - 0.5 * weights) / total
    return float(np.interp(float(quantile), positions, values))


def _quantile_bin_edges(values, weights, max_bins=5):
    edges = []
    for step in range(1, int(max_bins)):
        edge = _weighted_quantile(values, weights, step / float(max_bins))
        if edge is not None and (not edges or edge > edges[-1] + 1e-12):
            edges.append(float(edge))
    return edges


def _one_dimensional_bin_table(values, weights, *, targets=None,
                               probabilities=False, max_bins=5):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    targets = (np.asarray(targets, dtype=float) if targets is not None else None)
    if targets is not None:
        outcomes = targets
    else:
        outcomes = None
    edges = _quantile_bin_edges(values, weights, max_bins=max_bins)
    if not edges:
        assignments = np.zeros(len(values), dtype=int)
        boundaries = [float(np.min(values)), float(np.max(values))]
    else:
        assignments = np.searchsorted(edges, values, side="right")
        boundaries = [float(np.min(values)), *edges, float(np.max(values))]
    bins = []
    for index in sorted(set(int(x) for x in assignments)):
        mask = assignments == index
        if not mask.any():
            continue
        weight_sum = float(np.sum(weights[mask]))
        if weight_sum <= 0:
            continue
        entry = {
            "lower": float(boundaries[index]) if index < len(boundaries) else None,
            "upper": (float(boundaries[index + 1])
                      if index + 1 < len(boundaries) else None),
            "cases": int(mask.sum()),
            "weightSum": weight_sum,
            "predictedMean": float(np.sum(values[mask] * weights[mask]) / weight_sum),
        }
        if outcomes is not None:
            entry["observedMean"] = float(
                np.sum(outcomes[mask] * weights[mask]) / weight_sum)
            entry["observedRate"] = entry["observedMean"]
            if probabilities:
                entry["brier"] = float(np.sum(
                    (values[mask] - outcomes[mask]) ** 2 * weights[mask]) / weight_sum)
        bins.append(entry)
    return bins


def _fixed_mean_bins(predicted_mean, actuals, weights,
                     edges=(0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, math.inf)):
    predicted_mean = np.asarray(predicted_mean, dtype=float)
    actuals = np.asarray(actuals, dtype=float)
    weights = np.asarray(weights, dtype=float)
    bins = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        if math.isinf(upper):
            mask = predicted_mean >= lower
        else:
            mask = (predicted_mean >= lower) & (predicted_mean < upper)
        if not mask.any():
            continue
        weight_sum = float(np.sum(weights[mask]))
        if weight_sum <= 0:
            continue
        bins.append({
            "lower": float(lower),
            "upper": "inf" if math.isinf(upper) else float(upper),
            "cases": int(mask.sum()),
            "weightSum": weight_sum,
            "predictedMean": float(np.sum(
                predicted_mean[mask] * weights[mask]) / weight_sum),
            "observedMean": float(np.sum(
                actuals[mask] * weights[mask]) / weight_sum),
            "bias": float(np.sum(
                (predicted_mean[mask] - actuals[mask]) * weights[mask]) / weight_sum),
        })
    return bins


def _probability_reliability_bins(probabilities, outcomes, weights,
                                  max_bins=5):
    return _one_dimensional_bin_table(
        probabilities, weights, targets=outcomes, probabilities=True,
        max_bins=max_bins)


def _summarize_stat_metrics(actuals, weights, predicted_mean, p1_plus,
                            p2_plus, log_scores, crps, *,
                            include_detail=True):
    actuals = np.asarray(actuals, dtype=float)
    weights = np.asarray(weights, dtype=float)
    predicted_mean = np.asarray(predicted_mean, dtype=float)
    p1_plus = np.asarray(p1_plus, dtype=float)
    p2_plus = np.asarray(p2_plus, dtype=float)
    log_scores = np.asarray(log_scores, dtype=float)
    crps = np.asarray(crps, dtype=float)
    mask = (np.isfinite(actuals) & np.isfinite(weights) & (weights > 0)
            & np.isfinite(predicted_mean) & np.isfinite(p1_plus)
            & np.isfinite(p2_plus) & np.isfinite(log_scores)
            & np.isfinite(crps))
    if not mask.any():
        return {
            "cases": 0, "weightSum": 0.0, "observedMean": None,
            "predictedMean": None, "bias": None, "relativeBias": None,
            "meanAbsoluteError": None, "crps": None, "logScore": None,
            "p1Plus": None, "p2Plus": None,
            "calibration": None,
        }
    actuals = actuals[mask]
    weights = weights[mask]
    predicted_mean = predicted_mean[mask]
    p1_plus = p1_plus[mask]
    p2_plus = p2_plus[mask]
    log_scores = log_scores[mask]
    crps = crps[mask]
    weight_sum = float(np.sum(weights))
    observed_mean = float(np.sum(actuals * weights) / weight_sum)
    predicted = float(np.sum(predicted_mean * weights) / weight_sum)
    bias = predicted - observed_mean
    relative_bias = bias / observed_mean if observed_mean > 0 else None
    actual_p1 = (actuals >= 1.0).astype(float)
    actual_p2 = (actuals >= 2.0).astype(float)
    p1_error = p1_plus - actual_p1
    p2_error = p2_plus - actual_p2
    p1_pred = float(np.sum(p1_plus * weights) / weight_sum)
    p1_obs = float(np.sum(actual_p1 * weights) / weight_sum)
    p2_pred = float(np.sum(p2_plus * weights) / weight_sum)
    p2_obs = float(np.sum(actual_p2 * weights) / weight_sum)
    x_centered = predicted_mean - predicted
    y_centered = actuals - observed_mean
    variance_x = float(np.sum(x_centered ** 2 * weights) / weight_sum)
    covariance = float(np.sum(x_centered * y_centered * weights) / weight_sum)
    slope = covariance / variance_x if variance_x > 1e-12 else None
    intercept = observed_mean - slope * predicted if slope is not None else None
    summary = {
        "cases": int(len(actuals)),
        "weightSum": weight_sum,
        "observedMean": observed_mean,
        "predictedMean": predicted,
        "bias": float(bias),
        "relativeBias": float(relative_bias) if relative_bias is not None else None,
        "meanAbsoluteError": float(np.sum(
            np.abs(predicted_mean - actuals) * weights) / weight_sum),
        "crps": float(np.sum(crps * weights) / weight_sum),
        "logScore": float(np.sum(log_scores * weights) / weight_sum),
        "p1Plus": {
            "predictedMean": p1_pred,
            "observedRate": p1_obs,
            "bias": p1_pred - p1_obs,
            "brier": float(np.sum(p1_error ** 2 * weights) / weight_sum),
        },
        "p2Plus": {
            "predictedMean": p2_pred,
            "observedRate": p2_obs,
            "bias": p2_pred - p2_obs,
            "brier": float(np.sum(p2_error ** 2 * weights) / weight_sum),
        },
        "calibration": {
            "predictedMean": predicted,
            "observedMean": observed_mean,
            "slope": slope,
            "intercept": intercept,
            "weighting": "caseWeight",
        },
    }
    if include_detail:
        summary["conditionalExpectedCount"] = {
            "quantileBins": _one_dimensional_bin_table(
                predicted_mean, weights, targets=actuals, max_bins=5),
            "fixedMeanBins": _fixed_mean_bins(
                predicted_mean, actuals, weights),
        }
        summary["p1PlusReliabilityBins"] = _probability_reliability_bins(
            p1_plus, actual_p1, weights)
        summary["p2PlusReliabilityBins"] = _probability_reliability_bins(
            p2_plus, actual_p2, weights)
    return summary


def _paired_bootstrap(diffs, weights, dates, *, replicates, seed):
    items = []
    for index in range(len(weights)):
        metric_values = {}
        for key, values in diffs.items():
            value = float(values[index])
            if math.isfinite(value):
                metric_values[key] = value
        items.append({
            "date": str(dates[index])[:10],
            "weekBlock": _week_block(dates[index]),
            "weight": float(weights[index]),
            "diffs": metric_values,
        })
    return mr.paired_block_bootstrap(
        items, replicates=int(replicates), seed=int(seed))


def _utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compact_core_summary(summary):
    keys = ("cases", "weightSum", "observedMean", "predictedMean", "bias",
            "relativeBias", "meanAbsoluteError", "crps", "logScore",
            "p1Plus", "p2Plus", "calibration")
    return {key: summary.get(key) for key in keys}


# ---------------------------------------------------------------------------
# Exposure input helpers
def normalize_exposure_source(payload):
    """Normalize an explicit exposure JSON payload into a validated source.

    Supported shapes: a single shared exposure fixture, a mapping with
    ``exposureByCaseId`` (or ``exposuresByCaseId``), or a list of fixtures.
    Every fixture is validated and its identity is checked against any mapping
    key; a fixture can never be silently substituted for a different case.
    """
    if isinstance(payload, dict):
        for wrapper_key in ("exposureByCaseId", "exposuresByCaseId"):
            if wrapper_key in payload:
                mapping = payload[wrapper_key]
                if not isinstance(mapping, dict) or not mapping:
                    raise ValueError(f"{wrapper_key} must be a nonempty mapping")
                exposures = {}
                for case_id, fixture in mapping.items():
                    if not isinstance(fixture, dict):
                        raise ValueError("exposure mapping values must be fixtures")
                    mr.validate_exposure_fixture(fixture)
                    if str(fixture.get("caseId")) != str(case_id):
                        raise ValueError(
                            "exposureByCaseId key disagrees with fixture caseId")
                    exposures[str(case_id)] = fixture
                return {"kind": "byCaseId", "exposures": exposures,
                        "fixtureCount": len(exposures)}
        if "contractVersion" in payload or "caseId" in payload:
            info = mr.validate_exposure_fixture(payload)
            return {"kind": "single", "caseId": str(payload["caseId"]),
                    "exposure": payload, "drawCount": info["drawCount"],
                    "fixtureCount": 1}
        raise ValueError(
            "unrecognized exposure JSON: expected a fixture, a list or "
            "exposureByCaseId mapping")
    if isinstance(payload, list):
        if not payload:
            raise ValueError("exposure list must be nonempty")
        exposures = {}
        for fixture in payload:
            if not isinstance(fixture, dict):
                raise ValueError("exposure list entries must be fixtures")
            mr.validate_exposure_fixture(fixture)
            case_id = str(fixture["caseId"])
            if case_id in exposures:
                raise ValueError(
                    f"duplicate exposure fixture for case {case_id}; "
                    "refusing to mix alternative exposures")
            exposures[case_id] = fixture
        return {"kind": "byCaseId", "exposures": exposures,
                "fixtureCount": len(exposures)}
    raise ValueError("exposure JSON must be an object or list of fixtures")


def load_exposure_source(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return normalize_exposure_source(payload)


def _matching_explicit_exposure(case, exposure_source):
    if not exposure_source:
        return None
    kind = exposure_source.get("kind")
    if kind == "single":
        fixture = exposure_source.get("exposure")
        if fixture is not None and fixture.get("caseId") == case.get("caseId"):
            return fixture
        return None
    if kind == "byCaseId":
        return exposure_source.get("exposures", {}).get(case.get("caseId"))
    raise ValueError("unsupported normalized exposure source")


def _fixture_for_prediction(case, exposure_source, *, draw_count, seed):
    fixture = _matching_explicit_exposure(case, exposure_source)
    if fixture is not None:
        validate_exposure_for_case(case, fixture, expected_draw_count=draw_count)
        return fixture, "explicit_shared_exposure_fixture"
    generated = generated_exposure_fixture(case, draw_count=draw_count, seed=seed)
    return generated, "generated_pregame_exposure_fallback"


def _evaluation_exposure_minutes(case, exposure_source, *, draw_count, seed,
                                 allow_generated_fallback):
    minutes = None
    if exposure_source is not None:
        fixture = _matching_explicit_exposure(case, exposure_source)
        if fixture is not None:
            validate_exposure_for_case(case, fixture,
                                       expected_draw_count=draw_count)
            minutes = np.asarray(fixture["gameMinutes"], dtype=float)
        elif not allow_generated_fallback:
            raise ValueError(
                "explicit exposure source does not cover case "
                f"{case.get('caseId')}; refusing to mix exposure sources")
    if minutes is None:
        arrays = _generated_exposure_arrays(
            case, draw_count=draw_count, seed=seed)
        minutes = np.asarray(arrays["gameMinutes"], dtype=float)
        return minutes, "generated_pregame_exposure_fallback"
    return minutes, "explicit_shared_exposure_fixture"


# ---------------------------------------------------------------------------
# Dataset / split helpers
def load_counts_dataset(source):
    if isinstance(source, (str, Path)):
        return mf.read_feature_dataset(source)
    if isinstance(source, dict) and "cases" in source and "outcomes" in source:
        return source
    raise ValueError("dataset must be a prepared dataset path or dict")


def scoring_weights_for_name(name):
    key = str(name or "primary").lower()
    if key not in ("primary", "alternate", "minute", "minute_weighted"):
        raise ValueError(
            "scoring must be 'primary', 'alternate', 'minute' or "
            "'minute_weighted'")
    return dict(mr.canonical_league_for_scoring_label(key)["weights"])


def scoring_label_for_weights(weights):
    """Return the canonical league label matching ``weights`` if any."""
    candidate = dict(weights or {})
    for label in ("primary", "alternate", "minute"):
        if candidate == dict(mr.canonical_league_for_scoring_label(label)["weights"]):
            return label
    return "primary"


def split_cases(cases, split):
    return [case for case in cases if case.get("split") == split]


def _training_slice(cases, outcomes, training_split):
    if training_split in (None, "", "all"):
        training_cases = list(cases)
    else:
        training_cases = [case for case in cases
                          if case.get("split") == training_split]
    if not training_cases:
        raise ValueError(
            f"no cases found for training split {training_split!r}")
    outcome_ids = {case.get("outcomeId") for case in training_cases}
    training_outcomes = {key: value for key, value in outcomes.items()
                         if key in outcome_ids}
    dates = [str(case.get("targetDate", ""))[:10] for case in training_cases
             if case.get("targetDate")]
    cutoff = max(dates) if dates else None
    return training_cases, training_outcomes, cutoff


# ---------------------------------------------------------------------------
# Evaluation
def _played_evaluation_rows(eval_cases, outcomes):
    """Select played non-override evaluation cases with per-stat actuals."""
    outcomes = _outcome_map(outcomes)
    selected = []
    counts = Counter()
    sorted_cases = sorted(
        eval_cases,
        key=lambda case: (str(case.get("targetDate", "")),
                          str(case.get("origin", "")),
                          str(case.get("gameId", "")),
                          str(case.get("playerId", ""))))
    for case in sorted_cases:
        counts["splitCases"] += 1
        coverage = case.get("coverage") or {}
        counts[f"coverageStatus:{coverage.get('status', 'unknown')}"] += 1
        if coverage.get("usableForPlayedModeling") is False:
            counts["notUsableForPlayedModeling"] += 1
        outcome = outcomes.get(case.get("outcomeId"))
        if coverage.get("statusOverride"):
            counts["statusOverrideExcludedFromPlayedMetrics"] += 1
            continue
        if outcome is None:
            counts["missingOutcomeExcluded"] += 1
            continue
        if outcome.get("playedVerified") is not True:
            counts["nonPlayedOutcomeExcluded"] += 1
            continue
        minutes = _minutes(outcome)
        weeks = _week_block(case["targetDate"])
        weight = _case_weight(case)
        if minutes is None or _canonical_box(outcome) is None or weight is None:
            counts["invalidPlayedOutcomeExcluded"] += 1
            continue
        actuals = {stat: outcome_count(outcome, stat) for stat in COUNT_STATS}
        if any(value is None for value in actuals.values()):
            counts["incompleteBoxScoreIncludedWithPerStatMask"] += 1
        selected.append({
            "case": case, "outcome": outcome, "minutes": float(minutes),
            "weight": float(weight), "actuals": actuals,
            "seed": case_seed_for(case, None),
            "targetDate": str(case["targetDate"])[:10],
            "weekBlock": weeks,
        })
    counts["playedRowsSelected"] = len(selected)
    return selected, counts


def _eval_group_labels(case):
    strata = case.get("strata") or {}
    coverage = case.get("coverage") or {}
    return {
        "role": str(strata.get("roleBucket") or role_group(case)),
        "history": str(strata.get("historyBucket") or history_bucket(case)),
        "lead": str(strata.get("leadBucket") or case.get("leadBucket")
                    or "unknown"),
        "coverageStatus": str(coverage.get("status") or "unknown"),
        "usableForPlayedModeling": str(
            bool(coverage.get("usableForPlayedModeling", False))).lower(),
    }


def fit_comparison_baselines(training_cases, training_outcomes, *,
                             cutoff=None):
    """Fit both comparator baselines on the declared training slice only."""
    outcomes = _outcome_map(training_outcomes)
    rows = _extract_played_rows(training_cases, outcomes)
    if not rows:
        raise ValueError("no played training rows available for baselines")
    minutes = np.asarray([row["minutes"] for row in rows], dtype=float)
    weights = np.asarray([row["caseWeight"] for row in rows], dtype=float)
    counts = np.stack([row["counts"] for row in rows], axis=0)
    roles = [row["role"] for row in rows]
    role_model = RolePooledGammaPoisson.from_arrays(
        roles, minutes, weights, counts, cutoff=cutoff)
    historical_model = HistoricalCountBaseline.fit(
        training_cases, outcomes, cutoff=cutoff)
    return {
        "rolePooledGammaPoisson": role_model,
        "historicalCountBaseline": historical_model,
        "roleTrainingRows": len(rows),
        "roleTrainingOutcomes": len({row["outcomeId"] for row in rows}),
        "historicalDonorOutcomes": historical_model.donor_outcomes,
    }


def _batch_model_arrays(stat, actuals, weights, candidate, role_model, hist_model):
    cand_crps = _empirical_crps_matrix(candidate["draws"], actuals)
    cand_log = mixture_logscore_array(
        actuals, candidate["meanDraws"], candidate["shapes"])
    role_crps = _empirical_crps_matrix(role_model["draws"], actuals)
    role_log = mixture_logscore_array(
        actuals, role_model["meanDraws"], role_model["shapes"])
    hist_crps = _empirical_crps_matrix(hist_model["draws"], actuals)
    hist_log = hist_model["logScore"]
    return {
        "candidate": {
            "predictedMean": candidate["predictedMean"],
            "p1Plus": candidate["p1Plus"], "p2Plus": candidate["p2Plus"],
            "crps": cand_crps, "logScore": cand_log,
        },
        "rolePooledGammaPoisson": {
            "predictedMean": role_model["predictedMean"],
            "p1Plus": role_model["p1Plus"], "p2Plus": role_model["p2Plus"],
            "crps": role_crps, "logScore": role_log,
        },
        "historicalCountBaseline": {
            "predictedMean": hist_model["predictedMean"],
            "p1Plus": hist_model["p1Plus"], "p2Plus": hist_model["p2Plus"],
            "crps": hist_crps, "logScore": hist_log,
        },
    }


MODEL_LABELS = {
    "candidate": "boostedCountHeadsCandidate",
    "rolePooledGammaPoisson": "rolePooledGammaPoissonBaseline",
    "historicalCountBaseline": "historicalCountBaseline",
}


def evaluate_count_heads(model, cases, outcomes, *, split_name,
                         training_cases=None, training_outcomes=None,
                         role_baseline=None, historical_baseline=None,
                         baseline_cutoff=None, role_training_rows=None,
                         draw_count=320, scoring_weights=None,
                         bootstrap_replicates=1000,
                         bootstrap_seed=mr.BOOTSTRAP_SEED,
                         exposure_source=None, allow_generated_fallback=False,
                         include_subgroups=True, progress=None):
    """Evaluate candidate and both baselines on identical generated exposures.

    Candidate draws are produced by the vectorized batch path that mirrors
    ``CountHeadModel._predict_stat`` exactly (same stat streams, same
    Gamma-Poisson draw call).  Exposure mixtures are scored by their exact
    predictive log score; CRPS is empirical from the same draw count for all
    three models.  Baselines must be fitted on the training split only.
    """
    if not model.fitted:
        raise ValueError("count head model must be fitted before evaluation")
    draw_count = int(draw_count)
    if draw_count <= 0:
        raise ValueError("draw_count must be positive")
    if int(bootstrap_replicates) <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    scoring_weights = dict(scoring_weights or model.scoring_weights
                           or mr.PRIMARY_WEIGHTS)
    scoring_version = model_module.scoring_version(scoring_weights)
    outcomes_map = _outcome_map(outcomes)
    if role_baseline is None or historical_baseline is None:
        if training_cases is None or training_outcomes is None:
            raise ValueError(
                "role/historical baselines or training_cases/training_outcomes "
                "are required")
        if role_baseline is None or historical_baseline is None:
            fitted_baselines = fit_comparison_baselines(
                training_cases, training_outcomes,
                cutoff=baseline_cutoff or model.training_cutoff)
            if role_baseline is None:
                role_baseline = fitted_baselines["rolePooledGammaPoisson"]
            if historical_baseline is None:
                historical_baseline = fitted_baselines[
                    "historicalCountBaseline"]
    selected, selection_counts = _played_evaluation_rows(cases, outcomes_map)
    if not selected:
        raise ValueError("no played evaluation rows selected")
    all_eval_outcome_ids = sorted({
        str(row["case"].get("outcomeId")) for row in selected
        if row["case"].get("outcomeId") not in (None, "")})
    accepted = []
    evidence_excluded_reasons = Counter()
    for row in selected:
        case = row["case"]
        try:
            mr.validate_candidate_fit_evidence(
                model, origin=case.get("origin"),
                evaluated_outcome_ids=all_eval_outcome_ids,
                target_date=case.get("targetDate"),
                fold=case.get("foldInfo", case.get("fold")),
                evaluation_start=case.get("evaluationStart"),
                context="count evaluation fit evidence")
            for baseline_label, baseline in (
                    ("rolePooledGammaPoisson", role_baseline),
                    ("historicalCountBaseline", historical_baseline)):
                cutoff = getattr(baseline, "training_cutoff", None)
                if cutoff in (None, ""):
                    raise mr.ConsumerEvidenceError(
                        "missing_cutoff",
                        f"{baseline_label} baseline missing training cutoff")
                if replay.is_placeholder_cutoff(cutoff):
                    raise mr.ConsumerEvidenceError(
                        "placeholder_cutoff",
                        f"{baseline_label} baseline placeholder cutoff")
                replay.validate_information_cutoff(
                    cutoff, origin=case.get("origin"),
                    target_date=case.get("targetDate"),
                    fold=case.get("foldInfo", case.get("fold")),
                    evaluation_start=case.get("evaluationStart"),
                    context=f"{baseline_label} evaluation baseline")
            accepted.append(row)
        except (mr.ConsumerEvidenceError, ValueError) as error:
            reason = (error.reason if isinstance(error, mr.ConsumerEvidenceError)
                      else mr.classify_consumer_evidence_error(error))
            evidence_excluded_reasons[str(reason)] += 1
            selection_counts["fitCutoffExcludedFromPlayedMetrics"] = int(
                selection_counts.get("fitCutoffExcludedFromPlayedMetrics", 0)) + 1
    if not accepted:
        raise ValueError(
            "no accepted evaluation rows after point-in-time evidence validation")
    selected = accepted
    if progress:
        progress(f"preparing {len(selected)} played evaluation rows")
    eval_cases = [row["case"] for row in selected]
    seeds = [case_seed_for(case, scoring_weights) for case in eval_cases]
    weights = np.asarray([row["weight"] for row in selected], dtype=float)
    dates = [row["targetDate"] for row in selected]
    week_blocks = [row["weekBlock"] for row in selected]
    features, features_available = _case_feature_matrix_with_mask(
        eval_cases, model.feature_columns)
    # Exposure minutes matrix shared across all stat heads and baselines.
    minutes = np.empty((len(selected), draw_count), dtype=float)
    exposure_sources = Counter()
    for index, row in enumerate(selected):
        minutes_i, source_i = _evaluation_exposure_minutes(
            row["case"], exposure_source, draw_count=draw_count,
            seed=seeds[index],
            allow_generated_fallback=allow_generated_fallback)
        if minutes_i.shape != (draw_count,) or not np.all(np.isfinite(minutes_i)) \
                or np.any(minutes_i <= 0):
            raise ValueError("resolved exposure has invalid gameMinutes")
        minutes[index] = minutes_i
        exposure_sources[source_i] += 1
    labels = [_eval_group_labels(case) for case in eval_cases]
    stats_output = {}
    per_stat_arrays = {}
    for stat in COUNT_STATS:
        if progress:
            progress(f"evaluating stat {stat}")
        actual_vector = np.asarray([
            (row["actuals"][stat] if row["actuals"][stat] is not None else np.nan)
            for row in selected], dtype=float)
        valid = np.isfinite(actual_vector) & (actual_vector >= 0)
        if not valid.any():
            stats_output[stat] = {
                "cases": 0, "note": "no valid observed counts for stat",
            }
            continue
        idx = np.flatnonzero(valid)
        stat_cases = [eval_cases[i] for i in idx]
        stat_seeds = [seeds[i] for i in idx]
        stat_minutes = minutes[idx]
        stat_features = features[idx]
        stat_available = features_available[idx]
        actuals = actual_vector[idx]
        stat_weights = weights[idx]
        stat_dates = [dates[i] for i in idx]
        stat_labels = [labels[i] for i in idx]
        candidate = _batch_predict_stat(
            model, stat, stat_cases, stat_minutes, stat_seeds,
            stat_features, stat_available)
        role_model = _batch_role_baseline_stat(
            role_baseline, stat, stat_cases, stat_minutes, stat_seeds)
        hist_model = _batch_historical_stat(
            historical_baseline, stat, stat_cases, stat_minutes,
            stat_seeds, actuals)
        arrays = _batch_model_arrays(
            stat, actuals, stat_weights, candidate, role_model, hist_model)
        arrays["_actuals"] = actuals
        arrays["_weights"] = stat_weights
        per_stat_arrays[stat] = arrays
        model_summaries = {}
        for model_key in ("candidate", "rolePooledGammaPoisson",
                          "historicalCountBaseline"):
            entry = arrays[model_key]
            summary = _summarize_stat_metrics(
                actuals, stat_weights, entry["predictedMean"],
                entry["p1Plus"], entry["p2Plus"], entry["logScore"],
                entry["crps"], include_detail=True)
            summary["stat"] = stat
            model_summaries[MODEL_LABELS[model_key]] = summary
        cand_summary = model_summaries[MODEL_LABELS["candidate"]]
        cand_summary["fallbackCaseCount"] = int(
            candidate["metadata"]["fallbackStatCount"])
        cand_summary["fallbackRate"] = float(
            candidate["metadata"]["fallbackStatCount"] / len(idx))
        cand_summary["denominatorCounts"] = candidate["metadata"][
            "denominatorCounts"]
        cand_summary["opportunityUsedCount"] = candidate["metadata"][
            "opportunityUsedCount"]
        cand_summary["dispersionShapeCounts"] = dict(Counter(
            candidate["shapeLabels"]))
        cand_summary["modeCounts"] = candidate["metadata"]["modeCounts"]
        role_summary = model_summaries[
            MODEL_LABELS["rolePooledGammaPoisson"]]
        role_summary["baselineTrainingRows"] = (
            int(role_baseline.fitted_rows))
        role_summary["baselineTrainingCutoff"] = (
            role_baseline.training_cutoff)
        hist_summary = model_summaries[
            MODEL_LABELS["historicalCountBaseline"]]
        hist_summary["donorOutcomes"] = int(
            historical_baseline.donor_outcomes)
        hist_summary["logScoreFloor"] = 1e-6
        hist_summary["baselineTrainingCutoff"] = (
            historical_baseline.training_cutoff)
        diffs = {
            "crpsCandidateMinusRolePooled": (
                arrays["candidate"]["crps"]
                - arrays["rolePooledGammaPoisson"]["crps"]),
            "logScoreCandidateMinusRolePooled": (
                arrays["candidate"]["logScore"]
                - arrays["rolePooledGammaPoisson"]["logScore"]),
            "crpsCandidateMinusHistorical": (
                arrays["candidate"]["crps"]
                - arrays["historicalCountBaseline"]["crps"]),
            "logScoreCandidateMinusHistorical": (
                arrays["candidate"]["logScore"]
                - arrays["historicalCountBaseline"]["logScore"]),
        }
        bootstrap = _paired_bootstrap(
            diffs, stat_weights, stat_dates,
            replicates=bootstrap_replicates, seed=bootstrap_seed)
        subgroup_output = {}
        if include_subgroups:
            for dimension in ("role", "history", "lead", "coverageStatus",
                              "usableForPlayedModeling"):
                dimension_values = [label[dimension] for label in stat_labels]
                dimension_output = {}
                for value in sorted(set(dimension_values)):
                    mask = np.asarray(
                        [item == value for item in dimension_values], dtype=bool)
                    if not mask.any():
                        continue
                    group_models = {}
                    for model_key in ("candidate", "rolePooledGammaPoisson",
                                      "historicalCountBaseline"):
                        entry = arrays[model_key]
                        group_summary = _summarize_stat_metrics(
                            actuals[mask], stat_weights[mask],
                            entry["predictedMean"][mask],
                            entry["p1Plus"][mask], entry["p2Plus"][mask],
                            entry["logScore"][mask], entry["crps"][mask],
                            include_detail=False)
                        group_models[MODEL_LABELS[model_key]] = (
                            _compact_core_summary(group_summary))
                    dimension_output[str(value)] = group_models
                subgroup_output[dimension] = dimension_output
        stats_output[stat] = {
            "stat": stat,
            "cases": int(len(idx)),
            "weightSum": float(stat_weights.sum()),
            "zeroObservedRate": float(np.mean(actuals == 0)),
            "meanObservedCount": float(
                np.sum(actuals * stat_weights) / np.sum(stat_weights)),
            "models": model_summaries,
            "pairedBootstrap": bootstrap,
            "subgroups": subgroup_output,
            "candidateRuntimeMetadata": candidate["metadata"],
        }
    evaluated_stats = [stat for stat in COUNT_STATS
                       if stat in per_stat_arrays]
    aggregate = {"statCount": len(evaluated_stats)}
    for model_key in ("candidate", "rolePooledGammaPoisson",
                      "historicalCountBaseline"):
        crps_values = [
            per_stat_arrays[stat][model_key]["crps"].mean()
            for stat in evaluated_stats]
        log_values = [
            per_stat_arrays[stat][model_key]["logScore"].mean()
            for stat in evaluated_stats]
        bias_values = []
        for stat in evaluated_stats:
            arr = per_stat_arrays[stat][model_key]
            stat_actuals = per_stat_arrays[stat]["_actuals"]
            stat_weights = per_stat_arrays[stat]["_weights"]
            bias_values.append(float(np.sum(
                (arr["predictedMean"] - stat_actuals) * stat_weights)
                / np.sum(stat_weights)))
        bias_values = [value for value in bias_values if value is not None]
        aggregate[MODEL_LABELS[model_key]] = {
            "meanCrps": float(np.mean(crps_values)) if crps_values else None,
            "meanLogScore": float(np.mean(log_values)) if log_values else None,
        }
    for baseline_key in ("rolePooledGammaPoisson", "historicalCountBaseline"):
        crps_diffs = []
        log_diffs = []
        lower_crps = higher_log = 0
        for stat in evaluated_stats:
            c = per_stat_arrays[stat]["candidate"]
            b = per_stat_arrays[stat][baseline_key]
            crps_diff = float(np.mean(c["crps"] - b["crps"]))
            log_diff = float(np.mean(c["logScore"] - b["logScore"]))
            crps_diffs.append(crps_diff)
            log_diffs.append(log_diff)
            lower_crps += int(crps_diff < 0)
            higher_log += int(log_diff > 0)
        aggregate[f"candidateMinus{MODEL_LABELS[baseline_key][0].upper()}"
                  f"{MODEL_LABELS[baseline_key][1:]}"] = {
            "meanCrpsDiff": (float(np.mean(crps_diffs))
                             if crps_diffs else None),
            "meanLogScoreDiff": (float(np.mean(log_diffs))
                                 if log_diffs else None),
            "statsWithLowerCrpsThanBaseline": int(lower_crps),
            "statsWithHigherLogScoreThanBaseline": int(higher_log),
            "signConvention": ("candidate minus baseline; lower CRPS is "
                               "better and higher log score is better"),
        }
    coverage = {
        "selectionCounts": dict(selection_counts),
        "splitCaseCount": int(len(cases)),
        "playedCasesEvaluated": int(len(selected)),
        "distinctEvaluatedOutcomes": int(len({
            row["case"]["outcomeId"] for row in selected})),
        "coverageStatusCounts": dict(Counter(
            label["coverageStatus"] for label in labels)),
        "usableForPlayedModelingCounts": dict(Counter(
            label["usableForPlayedModeling"] for label in labels)),
        "exposureSourceCounts": dict(exposure_sources),
        "statusOverrideCasesExcluded": int(selection_counts.get(
            "statusOverrideExcludedFromPlayedMetrics", 0)),
        "nonPlayedCasesExcluded": int(selection_counts.get(
            "nonPlayedOutcomeExcluded", 0)),
        "missingOutcomeCasesExcluded": int(selection_counts.get(
            "missingOutcomeExcluded", 0)),
        "fitEvidenceExcludedCases": int(selection_counts.get(
            "fitCutoffExcludedFromPlayedMetrics", 0)),
        "fitEvidenceExcludedReasons": {
            str(k): int(v) for k, v in sorted(evidence_excluded_reasons.items())},
    }
    interpretation = (
        "reserved_diagnostic_is_diagnostic_only_not_untouched_holdout_no_claim"
        if split_name == "reserved_diagnostic" else
        "development_split_used_for_tuning_and_selection_not_confirmatory")
    result = {
        "evaluationVersion": "part2-task6-count-evaluation-2",
        "generatedAtUtc": _utc_now(),
        "moduleVersion": MODULE_VERSION,
        "candidateId": model.candidateId,
        "candidateVersion": model.candidateVersion,
        "split": split_name,
        "claimStatus": interpretation,
        "protocol": {
            "drawCount": draw_count,
            "scoring": scoring_label_for_weights(scoring_weights),
            "scoringVersion": scoring_version,
            "bootstrapReplicates": int(bootstrap_replicates),
            "bootstrapSeed": int(bootstrap_seed),
            "bootstrapBlocks": ["weekBlock", "date"],
            "bootstrapSignConvention": (
                "candidate minus baseline per-case diff; lower CRPS and "
                "higher log score favor candidate"),
            "exposure": ("explicit shared exposure fixtures where supplied; "
                         "otherwise task 6 deterministic pregame exposure "
                         "fallback stand-in (not task 4 output)"),
            "generatedMinutesUse": ("every candidate and baseline forecast "
                                    "uses the same sampled exposure minutes "
                                    "per case; realized target minutes are "
                                    "never predictors"),
            "mixtureLogScore": (
                "exact log of equal-weight mixture predictive Gamma-Poisson "
                "pmf over sampled exposure draws for candidate/role baseline; "
                "exact empirical pmf for historical baseline with 1e-6 floor"),
            "crps": ("empirical CRPS from the same draw count for all three "
                     "models"),
            "probabilityCalibration": (
                "analytic exposure-mixture P(1+)/P(2+) for candidate and role "
                "baseline, empirical mixture pmf for historical baseline"),
            "baselineTraining": {
                "trainingSplit": "training",
                "baselineCutoff": baseline_cutoff,
                "roleTrainingRows": role_training_rows,
                "roleBaselineFittedRows": int(role_baseline.fitted_rows),
                "historicalDonorOutcomes": int(
                    historical_baseline.donor_outcomes),
            },
            "notes": [
                "reserved_diagnostic is diagnostic only, not an untouched "
                "holdout; no promotion claim may use it",
                "development was used for HGB/dispersion/fallback selection; "
                "development metrics are not confirmatory",
                "real dataset has no optional opportunity denominators "
                "(opportunity_available=0); per-minute heads are used and "
                "opportunity availability is recorded per stat",
                "2025-26 training rows carry coverage.status=fallback but "
                "usableForPlayedModeling=true; they were retained for training",
            ],
        },
        "coverage": coverage,
        "stats": stats_output,
        "aggregateAcrossStats": aggregate,
    }
    return _json_clean(result)


# ---------------------------------------------------------------------------
# Fit / tune / fixture drivers
def fit_count_model(training_cases, training_outcomes, *, feature_level="full",
                    feature_columns=None, hgb_params=None,
                    dispersion_config=None, fallback_by_stat=None,
                    tuning_metadata=None, seed=MODEL_SEED,
                    scoring_weights=None, training_cutoff=None,
                    opportunity_min_rows=MIN_OPPORTUNITY_ROWS,
                    opportunity_evidence=None,
                    opportunity_source_verifier=None,
                    metadata=None):
    if scoring_weights is None:
        scoring_weights = dict(mr.PRIMARY_WEIGHTS)
    model = CountHeadModel(
        feature_level=feature_level, feature_columns=feature_columns,
        hgb_params=hgb_params, dispersion_config=dispersion_config,
        seed=seed, tuning_metadata=tuning_metadata,
        opportunity_min_rows=opportunity_min_rows)
    fit_metadata = dict(metadata or {})
    if hgb_params is not None:
        fit_metadata["hgbParams"] = hgb_params
    if dispersion_config is not None:
        fit_metadata["dispersionConfig"] = dispersion_config
    if tuning_metadata is not None:
        fit_metadata["tuningMetadata"] = tuning_metadata
    if fallback_by_stat:
        fit_metadata["fallbackByStat"] = fallback_by_stat
    model.fit(training_cases, training_outcomes,
              scoring_weights=scoring_weights,
              training_cutoff=training_cutoff,
              metadata=fit_metadata or None,
              opportunity_evidence=opportunity_evidence,
              opportunity_source_verifier=opportunity_source_verifier)
    return model


def fit_counts_from_dataset(dataset, *, training_split="training",
                            feature_level="full", tuning=None,
                            hgb_params=None, dispersion_config=None,
                            fallback_by_stat=None, seed=MODEL_SEED,
                            scoring_weights=None, hgb_overrides=None):
    dataset = load_counts_dataset(dataset)
    cases = dataset["cases"]
    outcomes = _outcome_map(dataset["outcomes"])
    training_cases, training_outcomes, cutoff = _training_slice(
        cases, outcomes, training_split)
    if tuning:
        selected_hgb = dict(tuning.get("selectedHgbParams")
                            or DEFAULT_HGB_PARAMS)
        if hgb_params:
            selected_hgb.update(hgb_params)
        if hgb_overrides:
            selected_hgb.update({
                key: value for key, value in hgb_overrides.items()
                if value is not None})
        hgb_params = selected_hgb
        dispersion_config = (dispersion_config
                             or tuning.get("dispersionConfig"))
        fallback_by_stat = fallback_by_stat or tuning.get("fallbackByStat")
        tuning_metadata = tuning
    else:
        if hgb_params is None:
            hgb_params = dict(DEFAULT_HGB_PARAMS)
        if hgb_overrides:
            hgb_params = dict(hgb_params)
            hgb_params.update({
                key: value for key, value in hgb_overrides.items()
                if value is not None})
        tuning_metadata = None
    model = fit_count_model(
        training_cases, training_outcomes, feature_level=feature_level,
        hgb_params=hgb_params, dispersion_config=dispersion_config,
        fallback_by_stat=fallback_by_stat, tuning_metadata=tuning_metadata,
        seed=seed, scoring_weights=scoring_weights, training_cutoff=cutoff)
    fit_info = {
        "trainingSplit": training_split,
        "trainingCases": len(training_cases),
        "trainingOutcomes": len(training_outcomes),
        "trainingCutoff": cutoff,
        "playedTrainingRows": model.trained_rows,
        "scoringWeights": scoring_label_for_weights(scoring_weights),
    }
    return model, fit_info


def tune_counts_from_dataset(dataset, *, feature_level="full",
                             tuning_folds=(1, 2, 3, 4), dev_folds=(5, 6),
                             hgb_grid=HGB_TUNING_GRID, shape_grid=SHAPE_GRID,
                             seed=MODEL_SEED, dev_exposure_samples=32,
                             scoring_weights=None, hgb_base_params=None,
                             progress=None):
    dataset = load_counts_dataset(dataset)
    return tune_count_heads(
        dataset["cases"], dataset["outcomes"],
        feature_level=feature_level, tuning_folds=tuning_folds,
        dev_folds=dev_folds, hgb_grid=hgb_grid, shape_grid=shape_grid,
        seed=seed, dev_exposure_samples=dev_exposure_samples,
        scoring_weights=scoring_weights, hgb_base_params=hgb_base_params,
        progress=progress)


def build_fit_summary(model, fit_info, *, artifact_manifest=None,
                      artifact_dir=None, input_path=None):
    summary = {
        "fitSummaryVersion": "part2-task6-fit-summary-2",
        "generatedAtUtc": _utc_now(),
        "moduleVersion": MODULE_VERSION,
        "candidateId": model.candidateId,
        "candidateVersion": model.candidateVersion,
        "input": str(input_path) if input_path is not None else None,
        "training": fit_info,
        "model": model.model_summary(),
        "statTraining": _json_clean(model.stat_metadata),
        "zeroTargetStats": [stat for stat, mode in model.modes.items()
                            if mode == "role_pooled_prior"],
        "dispersionSummary": {
            stat: {
                "pooledShape": entry.get("pooledShape"),
                "groupShapeCount": len(entry.get("groupShapes") or {}),
                "selectionMethod": entry.get("selectionMethod"),
            } for stat, entry in model.dispersion["stats"].items()
        },
        "artifact": {
            "artifactDir": str(artifact_dir) if artifact_dir else None,
            "manifest": artifact_manifest,
        },
    }
    return _json_clean(summary)


def run_fixture_predictions(model, cases, outcomes=None, *, exposure_source=None,
                            draw_count=320, scoring_weights=None,
                            artifact_info=None, validate_outputs=True,
                            progress=None):
    if not model.fitted:
        raise ValueError("count head model must be fitted before fixture prediction")
    draw_count = int(draw_count)
    if draw_count <= 0:
        raise ValueError("draw_count must be positive")
    scoring_weights = dict(scoring_weights or model.scoring_weights
                           or mr.PRIMARY_WEIGHTS)
    scoring_version = model_module.scoring_version(scoring_weights)
    outcomes_map = _outcome_map(outcomes) if outcomes is not None else {}
    sorted_cases = list(cases)
    all_eval_outcome_ids = sorted({
        str(case.get("outcomeId")) for case in sorted_cases
        if case.get("outcomeId") not in (None, "")})
    candidate_evidence = mr.candidate_fit_evidence(model)
    cases_payload = []
    case_summaries = []
    shared_cases = []
    generated_cases = []
    override_cases = []
    validation_failures = []
    for index, case in enumerate(sorted_cases):
        if progress:
            progress(f"fixture prediction {index + 1}/{len(sorted_cases)}")
        seed = case_seed_for(case, scoring_weights)
        exposure, resolution = _fixture_for_prediction(
            case, exposure_source, draw_count=draw_count, seed=seed)
        if resolution == "explicit_shared_exposure_fixture":
            shared_cases.append(case["caseId"])
        else:
            generated_cases.append(case["caseId"])
        evidence_error = None
        try:
            if candidate_evidence.get("present"):
                mr.validate_candidate_fit_evidence(
                    candidate_evidence, origin=case.get("origin"),
                    evaluated_outcome_ids=all_eval_outcome_ids,
                    target_date=case.get("targetDate"),
                    fold=case.get("foldInfo", case.get("fold")),
                    evaluation_start=case.get("evaluationStart"),
                    context="count fixture prediction fit evidence")
            result = model.predict_counts(
                case, exposure, seed=seed, scoring_weights=scoring_weights)
        except mr.ConsumerEvidenceError as error:
            evidence_error = error
            result = model._excluded_prediction_result(
                case, error, int(seed), int(draw_count),
                scoring_weights=scoring_weights)
        component = result["componentOutput"]
        excluded_output = bool(result.get("excluded"))
        output_validation = None
        if validate_outputs:
            try:
                validated = mr.validate_candidate_output(
                    component, case, draw_count=draw_count,
                    scoring_weights=scoring_weights, expected_seed=seed,
                    allow_rescore=True)
                output_validation = {
                    "valid": True,
                    "excluded": bool(validated.get("excluded")),
                    "hasBoxScoreDraws": validated["hasBoxScoreDraws"],
                    "rescored": validated["rescored"],
                    "effectiveScoringVersion": validated[
                        "effectiveScoringVersion"],
                }
            except Exception as error:  # pragma: no cover - audit record
                output_validation = {
                    "valid": False,
                    "error": f"{type(error).__name__}: {error}",
                }
                validation_failures.append({
                    "caseId": case["caseId"],
                    "error": output_validation["error"],
                })
        override = bool((case.get("coverage") or {}).get("statusOverride"))
        if override:
            override_cases.append(case["caseId"])
        outcome = outcomes_map.get(case.get("outcomeId"))
        if excluded_output or result.get("counts", {}).get("oreb") is None:
            count_summary = {stat: None for stat in COUNT_STATS}
            count_summary["reb"] = None
        else:
            count_summary = {
                stat: {
                    "mean": float(result["counts"][stat].mean()),
                    "min": int(result["counts"][stat].min()),
                    "max": int(result["counts"][stat].max()),
                    "p1Plus": float((result["counts"][stat] >= 1).mean()),
                    "p2Plus": float((result["counts"][stat] >= 2).mean()),
                } for stat in COUNT_STATS
            }
            count_summary["reb"] = {
                "mean": float(np.asarray(result["counts"]["oreb"]).mean()
                              + np.asarray(result["counts"]["dreb"]).mean()),
                "identity": "oreb+dreb",
            }
        case_entry = {
            "caseId": case["caseId"],
            "outcomeId": case["outcomeId"],
            "playerId": case["playerId"],
            "gameId": case["gameId"],
            "origin": case["origin"],
            "targetDate": case["targetDate"],
            "seed": int(seed),
            "exposureResolution": resolution,
            "exposureSourceFlags": sorted(set(
                str(x) for x in exposure.get("sourceFlags", []))),
            "exposureFallbackFlagsAny": bool(any(
                bool(x) for x in exposure.get("fallbackFlags", []))),
            "statusOverrideHandledBySharedReplayAdapter": override,
            "scenarioIds": list(exposure["scenarioIds"]),
            "minutesDraws": [float(x) for x in exposure["gameMinutes"]],
            "componentOutput": component,
            "outputValidation": output_validation,
            "forecastBasis": component["forecastBasis"],
            "coverage": component["coverage"],
            "denominatorByStat": (component.get("coverage") or {}).get(
                "denominatorByStat"),
            "dispersionByStat": (component.get("coverage") or {}).get(
                "dispersionByStat"),
            "forecastSummary": (component.get("countMetadata") or {}).get(
                "forecasts"),
            "countSummary": count_summary,
            "excluded": excluded_output,
            "evidenceError": (evidence_error.to_dict()
                              if evidence_error is not None else None),
            "outcomePlayedVerified": (bool(outcome.get("playedVerified"))
                                      if isinstance(outcome, dict) else None),
            "outcomeStatus": (outcome.get("status")
                              if isinstance(outcome, dict) else None),
        }
        cases_payload.append(case_entry)
        case_summaries.append({
            key: value for key, value in case_entry.items()
            if key not in ("componentOutput", "scenarioIds")
        })
    cases_payload_clean = _json_clean(cases_payload)
    output_sha = mr.canonical_sha256(cases_payload_clean)
    summary = {
        "fixturePredictionVersion": "part2-task6-fixture-predictions-2",
        "deterministicOutput": True,
        "generatedAtUtcOmittedForReproducibility": True,
        "moduleVersion": MODULE_VERSION,
        "candidateId": model.candidateId,
        "candidateVersion": model.candidateVersion,
        "outputKind": model.outputKind,
        "drawCount": draw_count,
        "scoring": scoring_label_for_weights(scoring_weights),
        "scoringVersion": scoring_version,
        "caseCount": len(cases_payload),
        "casesUsingSharedExposureFixture": shared_cases,
        "casesUsingGeneratedPregameExposureFallback": generated_cases,
        "generatedExposureNote": (
            "shared exposure fixture is applied only to its identity-matching "
            "case; other fixture cases use the deterministic task 6 pregame "
            "exposure stand-in (not task 4 output) with explicit flags"),
        "statusOverrideCasesHandledBySharedReplayAdapter": override_cases,
        "statusOverrideRule": (
            "Doubtful/Out official status-zero override remains in the shared "
            "replay adapter; the count component itself predicts conditional "
            "played counts and does not apply the override"),
        "componentValidation": {
            "validated": bool(validate_outputs),
            "allValid": len(validation_failures) == 0,
            "failureCount": len(validation_failures),
            "failures": validation_failures,
        },
        "boxScoreDrawsIdentity": {
            "reb": "oreb+dreb",
            "nonCountFields": ("zeros placeholders for standalone component "
                               "contract validation; task 7 supplies shooting/"
                               "discipline fields"),
            "ownedCountFields": list(COUNT_STATS),
        },
        "model": {
            "trainingCutoff": model.training_cutoff,
            "trainedRows": model.trained_rows,
            "modes": dict(model.modes),
            "artifact": artifact_info,
        },
        "exposureInput": (
            {"fixtureCount": exposure_source.get("fixtureCount"),
             "kind": exposure_source.get("kind"),
             "caseIds": (sorted(exposure_source.get("exposures", {}).keys())
                         if exposure_source.get("kind") == "byCaseId"
                         else [exposure_source.get("caseId")])}
            if exposure_source else None),
        "casesPayloadSha256": output_sha,
        "cases": case_summaries,
    }
    return {
        "summary": _json_clean(summary),
        "cases": cases_payload_clean,
    }


def evaluate_counts_from_dataset(dataset, model, *, split="development",
                                 training_split="training",
                                 role_baseline=None, historical_baseline=None,
                                 draw_count=320, scoring_weights=None,
                                 bootstrap_replicates=1000,
                                 bootstrap_seed=mr.BOOTSTRAP_SEED,
                                 exposure_source=None,
                                 allow_generated_fallback=False,
                                 progress=None):
    dataset = load_counts_dataset(dataset)
    cases = dataset["cases"]
    outcomes = _outcome_map(dataset["outcomes"])
    eval_cases = [case for case in cases if case.get("split") == split]
    if not eval_cases:
        raise ValueError(f"no cases found for evaluation split {split!r}")
    training_cases = training_outcomes = cutoff = None
    role_rows = None
    if role_baseline is None or historical_baseline is None:
        training_cases, training_outcomes, cutoff = _training_slice(
            cases, outcomes, training_split)
        if cutoff and split == training_split:
            raise ValueError("evaluation split must differ from training split")
        fitted = fit_comparison_baselines(
            training_cases, training_outcomes, cutoff=cutoff)
        if role_baseline is None:
            role_baseline = fitted["rolePooledGammaPoisson"]
        if historical_baseline is None:
            historical_baseline = fitted["historicalCountBaseline"]
        role_rows = fitted["roleTrainingRows"]
    return evaluate_count_heads(
        model, eval_cases, outcomes, split_name=split,
        training_cases=training_cases, training_outcomes=training_outcomes,
        role_baseline=role_baseline, historical_baseline=historical_baseline,
        baseline_cutoff=cutoff or model.training_cutoff,
        role_training_rows=role_rows, draw_count=draw_count,
        scoring_weights=scoring_weights,
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed, exposure_source=exposure_source,
        allow_generated_fallback=allow_generated_fallback,
        progress=progress)


# ---------------------------------------------------------------------------
# CLI handlers
def _write_json(path, payload, *, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(_json_clean(payload), ensure_ascii=False,
                          allow_nan=False, sort_keys=True,
                          separators=(",", ":")) + "\n"
    else:
        text = json.dumps(_json_clean(payload), ensure_ascii=False,
                          allow_nan=False, sort_keys=True, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _parse_int_tuple(value, default):
    if value is None:
        return tuple(default)
    if isinstance(value, (tuple, list)):
        return tuple(int(item) for item in value)
    text = str(value).strip()
    if not text:
        return tuple(default)
    return tuple(int(part.strip()) for part in text.split(",") if part.strip())


def _parse_hgb_grid(text):
    if not text:
        return HGB_TUNING_GRID
    grid = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        leaves, leaf = item.split(":")
        grid.append({"max_leaf_nodes": int(leaves),
                     "min_samples_leaf": int(leaf)})
    if not grid:
        raise ValueError("empty HGB tuning grid")
    return tuple(grid)


def _load_tuning_file(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "selectedHgbParams" not in payload:
        raise ValueError("tuning file does not look like task 6 tuning output")
    return payload


def cli_command(options):
    action = getattr(options, "ml_action", None)
    progress_enabled = bool(getattr(options, "progress", False) or
                            getattr(options, "verbose", False))
    progress = (lambda message: print(f"[counts] {message}", file=sys.stderr)) \
        if progress_enabled else None
    if action == "tune-counts":
        dataset = load_counts_dataset(options.input)
        scoring_weights = scoring_weights_for_name(
            getattr(options, "scoring", "primary"))
        hgb_base = dict(DEFAULT_HGB_PARAMS)
        if getattr(options, "max_iter", None) is not None:
            hgb_base["max_iter"] = int(options.max_iter)
        if getattr(options, "max_leaf_nodes", None) is not None:
            hgb_base["max_leaf_nodes"] = int(options.max_leaf_nodes)
        if getattr(options, "min_samples_leaf", None) is not None:
            hgb_base["min_samples_leaf"] = int(options.min_samples_leaf)
        tuning = tune_counts_from_dataset(
            dataset, feature_level=getattr(options, "feature_level", "full"),
            tuning_folds=_parse_int_tuple(
                getattr(options, "tuning_folds", None), (1, 2, 3, 4)),
            dev_folds=_parse_int_tuple(
                getattr(options, "dev_folds", None), (5, 6)),
            hgb_grid=_parse_hgb_grid(getattr(options, "hgb_grid", None)),
            seed=int(getattr(options, "seed", MODEL_SEED)),
            dev_exposure_samples=int(
                getattr(options, "dev_exposure_samples", None) or 32),
            scoring_weights=scoring_weights, hgb_base_params=hgb_base,
            progress=progress)
        tuning = _json_clean(tuning)
        tuning["input"] = str(options.input)
        if getattr(options, "output", None):
            written = _write_json(options.output, tuning)
            tuning["outputFile"] = written
        return tuning
    if action == "fit-counts":
        dataset = load_counts_dataset(options.input)
        scoring_weights = scoring_weights_for_name(
            getattr(options, "scoring", "primary"))
        tuning = None
        if getattr(options, "tuning", None):
            tuning = _load_tuning_file(options.tuning)
        overrides = {}
        if getattr(options, "max_iter", None) is not None:
            overrides["max_iter"] = int(options.max_iter)
        if getattr(options, "max_leaf_nodes", None) is not None:
            overrides["max_leaf_nodes"] = int(options.max_leaf_nodes)
        if getattr(options, "min_samples_leaf", None) is not None:
            overrides["min_samples_leaf"] = int(options.min_samples_leaf)
        model, fit_info = fit_counts_from_dataset(
            dataset, training_split=getattr(options, "training_split",
                                            "training"),
            feature_level=getattr(options, "feature_level", "full"),
            tuning=tuning, seed=int(getattr(options, "seed", MODEL_SEED)),
            scoring_weights=scoring_weights, hgb_overrides=overrides)
        artifact_dir = Path(options.artifact_dir)
        manifest = model.save_artifact(artifact_dir)
        summary = build_fit_summary(
            model, fit_info, artifact_manifest=manifest,
            artifact_dir=str(artifact_dir), input_path=str(options.input))
        if getattr(options, "output", None):
            written = _write_json(options.output, summary)
            summary["outputFile"] = written
        return _json_clean(summary)
    if action == "evaluate-counts":
        dataset = load_counts_dataset(options.input)
        model, artifact_manifest = CountHeadModel.load_artifact(
            options.model_artifact, read_only=True)
        scoring_weights = scoring_weights_for_name(
            getattr(options, "scoring", "primary"))
        exposure_source = None
        exposure_file_info = None
        if getattr(options, "exposure", None):
            exposure_source = load_exposure_source(options.exposure)
            exposure_file_info = {
                "path": str(options.exposure),
                "sha256": hashlib.sha256(
                    Path(options.exposure).read_bytes()).hexdigest(),
                "kind": exposure_source.get("kind"),
                "fixtureCount": exposure_source.get("fixtureCount"),
            }
        evaluation = evaluate_counts_from_dataset(
            dataset, model, split=getattr(options, "split", "development"),
            training_split=getattr(options, "training_split", "training"),
            draw_count=int(getattr(options, "draw_count", None) or 320),
            scoring_weights=scoring_weights,
            bootstrap_replicates=int(
                getattr(options, "bootstrap_replicates", None) or 1000),
            exposure_source=exposure_source,
            allow_generated_fallback=False, progress=progress)
        evaluation = _json_clean(evaluation)
        evaluation["modelArtifact"] = {
            "artifactDir": str(options.model_artifact),
            "manifestSha256": artifact_manifest.get("manifestSha256"),
            "files": artifact_manifest.get("files"),
        }
        evaluation["exposureInput"] = exposure_file_info
        if getattr(options, "output", None):
            written = _write_json(options.output, evaluation)
            evaluation["outputFile"] = written
        return evaluation
    if action == "predict-counts-fixture":
        dataset = load_counts_dataset(options.input)
        model, artifact_manifest = CountHeadModel.load_artifact(
            options.model_artifact, read_only=True)
        scoring_weights = scoring_weights_for_name(
            getattr(options, "scoring", "primary"))
        exposure_source = None
        exposure_file_info = None
        if getattr(options, "exposure", None):
            exposure_source = load_exposure_source(options.exposure)
            exposure_file_info = {
                "path": str(options.exposure),
                "sha256": hashlib.sha256(
                    Path(options.exposure).read_bytes()).hexdigest(),
                "kind": exposure_source.get("kind"),
                "fixtureCount": exposure_source.get("fixtureCount"),
            }
        result = run_fixture_predictions(
            model, dataset["cases"], dataset["outcomes"],
            exposure_source=exposure_source,
            draw_count=int(getattr(options, "draw_count", None) or 320),
            scoring_weights=scoring_weights,
            artifact_info={
                "artifactDir": str(options.model_artifact),
                "manifestSha256": artifact_manifest.get("manifestSha256"),
                "files": artifact_manifest.get("files"),
            },
            validate_outputs=True, progress=progress)
        output = _json_clean(result)
        summary = dict(output["summary"])
        summary["exposureInput"] = exposure_file_info
        if getattr(options, "output", None):
            written = _write_json(options.output, output, compact=True)
            summary["outputFile"] = written
        if getattr(options, "summary_output", None):
            summary_written = _write_json(
                options.summary_output, summary, compact=False)
            summary["summaryOutputFile"] = summary_written
        return _json_clean(summary)
    raise ValueError(f"unknown count-head ml subcommand: {action!r}")
