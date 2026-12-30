"""Part II task 5: boosted shooting volume and conversion heads.

Owned experimental component head for two-point attempts, three-point attempts,
free-throw attempts and their conversion probabilities.  Attempt heads use an
exposure-offset Poisson gradient-boosting objective (target attempts / actual
minutes, sample weight actual minutes * common case weight); conversion heads
use an aggregated weighted binary logistic objective with at most two rows per
observation (class 1 weight makes * case weight, class 0 weight
(attempts - makes) * case weight).  Predictive Gamma-Poisson and Beta-Binomial
overdispersion is tuned on development predictions only.  Predictions consume
sampled exposure from the shared exposure contract and never actual target
minutes; points are recomputed exactly from two/three/free makes.

The module is intentionally experimental and inactive by default.  It does not
modify the production forecast path, service, database, Lock-In, Sleeper scoring
or pruning behavior.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import math
import pickle
import time
from collections import Counter, defaultdict
from datetime import date as _date_type
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.special import betaln, gammaln
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from . import grading_evidence
from . import ml_features as mf
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as sl

# A16a compatibility bump: candidate outputs now carry aligned minutesDraws
# and centrally validated, minute-aware scoreDraws.  Existing fitted artifacts
# from part2-task5-shooting-artifact-1 remain readable read-only and retain
# their legacy payload/source versions for A16b integration.
SHOOTING_VERSION = "part2-task5-shooting-2"
CANDIDATE_ID = "boosted_shooting_heads"
CANDIDATE_VERSION = SHOOTING_VERSION
ARTIFACT_VERSION = "part2-task5-shooting-artifact-2"
LEGACY_SHOOTING_VERSIONS = ("part2-task5-shooting-1",)
LEGACY_ARTIFACT_VERSIONS = ("part2-task5-shooting-artifact-1",)
COMPONENT_SCOPE = "shooting_only"

# A09b corrective fold-specific OOF artifacts.  The legacy/current Part II
# task 5 final-artifact versions above stay unchanged for existing consumers;
# fold-specific artifacts use a separate kind/version so their fold cutoffs,
# earlier-only dispersion calibration and provenance can never be confused
# with the development-folds-5/6 tuned Part II task 5 interpretation.
FOLD_OOF_VERSION = "a09b-shooting-oof-1"
FOLD_ARTIFACT_KIND = "shooting_fold_oof"
FOLD_ARTIFACT_VERSION = "a09b-shooting-fold-artifact-1"
FOLD_MODEL_VERSION = "a09b-shooting-fold-model-1"
FOLD_CALIBRATION_VERSION = "a09b-shooting-earlier-oof-dispersion-1"
FOLD_PREPROCESSING_VERSION = "a09b-shooting-fold-preprocessing-1"
FOLD_TUNING_VERSION = "a09b-shooting-fold-tuning-1"
FOLD_MANIFEST_VERSION = "a09b-shooting-oof-manifest-1"
FOLD_PREDICTIONS_VERSION = "a09b-shooting-fold-predictions-1"
COMPACT_DISTRIBUTION_VERSION = "a09b-shooting-compact-distribution-1"
A09A_EXPOSURE_SEAM_VERSION = "a09b-a09a-exposure-seam-1"
DEFAULT_EVIDENCE_KIND = "unspecified_not_claimed_real"
SYNTHETIC_FIXTURE_EVIDENCE_KIND = "synthetic_fixture_only_not_real_evidence"
DEFAULT_COMPACT_THRESHOLDS = (10.6, 16.5, 19.95, 22.35)

SHOT_TYPES = ("fg2", "fg3", "ft")
ATTEMPT_STATS = {"fg2": "fga2", "fg3": "fga3", "ft": "fta"}
ATTEMPT_FEATURE_PREFIX = {"fg2": "fga2", "fg3": "fga3", "ft": "fta"}
CONVERSION_FEATURE_PREFIX = {"fg2": "fg2", "fg3": "fg3", "ft": "ft"}

GAMMA_SHAPES = (2.0, 5.0, 10.0, 25.0, 100.0, math.inf)
BETA_CONCENTRATIONS = (20.0, 50.0, 100.0, math.inf)
DEFAULT_GAMMA_SHAPE = math.inf   # untuned default: Poisson comparator
DEFAULT_BETA_CONCENTRATION = math.inf  # untuned default: Binomial comparator

DEFAULT_HGB_PARAMS = {
    "learning_rate": 0.05,
    "max_iter": 200,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 20261220,
}
DEFAULT_TUNING_GRID = (
    {"max_leaf_nodes": 15, "min_samples_leaf": 40},
    {"max_leaf_nodes": 31, "min_samples_leaf": 40},
    {"max_leaf_nodes": 15, "min_samples_leaf": 80},
    {"max_leaf_nodes": 31, "min_samples_leaf": 80},
)
DEFAULT_BOOTSTRAP_SEED = mr.BOOTSTRAP_SEED
DEFAULT_BOOTSTRAP_REPLICATES = 1000

# Pooled Beta prior matching the existing simulator's conversion pool prior
# (makes pseudo-counts [5, 3.5, 7.5] out of 10 pseudo-attempts).
BETA_PRIOR_ALPHA = {"fg2": 5.0, "fg3": 3.5, "ft": 7.5}
BETA_PRIOR_TOTAL = 10.0
BETA_PRIOR_BETA = {shot: BETA_PRIOR_TOTAL - BETA_PRIOR_ALPHA[shot] for shot in SHOT_TYPES}

# Positive finite bounds for numerical stability.
MIN_RATE = 1e-9
MAX_RATE = 20.0
MIN_PROB = 1e-6
MAX_PROB = 1.0 - 1e-6
MIN_MEAN = 1e-12
MAX_MEAN_ATTEMPTS = 1.0e6
MAX_GAMMA_MULTIPLIER = 1.0e4
MIN_GAMMA_MULTIPLIER = 1e-9
MAX_SIMULATED_ATTEMPTS = 1_000_000
MIN_DISPERSION_PARAM = 1e-9
EXISTING_RATE_PRIOR_MINUTES = 30.0
EXISTING_CONVERSION_PRIOR_ATTEMPTS = 10.0
STATIC_ATTEMPT_FALLBACK_RATE = {"fg2": 0.15, "fg3": 0.08, "ft": 0.07}

MIN_ATTEMPT_OBSERVATIONS = 5
MIN_CONVERSION_OBSERVATIONS = 5
MIN_CONVERSION_WEIGHTED_ATTEMPTS = 10.0
MIN_GROUP_ESS = 100.0
MIN_GROUP_LOGSCORE_GAIN = 0.005
UNDERDISPERSION_THRESHOLD = 1.0

BASELINE_KINDS = ("full_game_ew", "full_game_recent_l8", "quarter_q4_usage", "pooled_prior")

# Keep the stochastic draw stream version fixed: A16a corrects scoring and
# minute alignment without altering the fitted head sampling streams.
STREAM_VERSION = "part2-task5-shooting-1"


# ---------------------------------------------------------------------------
# Numeric and serialization helpers
def _finite_float(value, default=None):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _clip_rate(values):
    arr = np.asarray(values, dtype=float)
    arr = np.nan_to_num(arr, nan=MIN_RATE, posinf=MAX_RATE, neginf=MIN_RATE)
    return np.clip(arr, MIN_RATE, MAX_RATE)


def _clip_prob(values):
    arr = np.asarray(values, dtype=float)
    arr = np.nan_to_num(arr, nan=0.5, posinf=MAX_PROB, neginf=MIN_PROB)
    return np.clip(arr, MIN_PROB, MAX_PROB)


def _encode_dispersion_value(value):
    if value is None:
        return "inf"
    number = float(value)
    if math.isinf(number):
        return "inf"
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"dispersion parameter must be positive finite or inf: {value!r}")
    return float(number)


def _decode_dispersion_value(value):
    if value is None or (isinstance(value, str) and value.strip().lower() == "inf"):
        return math.inf
    number = float(value)
    if math.isinf(number) and number > 0:
        return math.inf
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"dispersion parameter must be positive finite or inf: {value!r}")
    return float(number)


def _encode_map(mapping):
    return {str(key): _encode_dispersion_value(value)
            for key, value in mapping.items()}


def _decode_map(mapping):
    return {str(key): _decode_dispersion_value(value)
            for key, value in (mapping or {}).items()}


def _encode_role_map(mapping):
    return {str(shot): _encode_map(role_map)
            for shot, role_map in (mapping or {}).items()}


def _decode_role_map(mapping):
    return {str(shot): _decode_map(role_map)
            for shot, role_map in (mapping or {}).items()}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number):
            return None
        if math.isinf(number):
            return "inf" if number > 0 else "-inf"
        return number
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _round_floats(value, digits=8):
    if isinstance(value, dict):
        return {key: _round_floats(item, digits) for key, item in value.items()}
    if isinstance(value, list):
        return [_round_floats(item, digits) for item in value]
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return _json_safe(value)
        return round(value, digits)
    return value


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Feature matrix helpers
def _validate_feature_columns(feature_columns):
    columns = tuple(feature_columns or mf.FEATURE_COLUMNS)
    if not columns:
        raise ValueError("feature_columns must be nonempty")
    unknown = [column for column in columns if column not in mf.FEATURE_INDEX]
    if unknown:
        raise ValueError(f"unknown feature columns: {unknown[:5]}")
    if len(set(columns)) != len(columns):
        raise ValueError("feature_columns contains duplicates")
    return columns


def _feature_indices(feature_columns):
    return [mf.FEATURE_INDEX[column] for column in feature_columns]


def case_feature_matrix(cases, feature_columns=None, *, feature_matrix=None,
                        feature_row_indices=None):
    """Build the ordered float32 feature matrix for cases.

    ``feature_matrix`` (canonical 283-column dataset array) may be supplied to
    avoid materializing per-case feature lists; ``feature_row_indices`` aligns
    it with ``cases``.  Missing JSON values become NaN for native HGB handling.
    """
    columns = _validate_feature_columns(feature_columns)
    indices = _feature_indices(columns)
    if feature_matrix is not None:
        rows = np.asarray(feature_matrix)
        if rows.ndim != 2 or rows.shape[1] != len(mf.FEATURE_COLUMNS):
            raise ValueError("feature_matrix must have 283 ordered feature columns")
        if feature_row_indices is not None:
            positions = np.asarray(feature_row_indices, dtype=int)
            rows = rows[positions]
        else:
            if rows.shape[0] < len(cases):
                raise ValueError("feature_matrix has fewer rows than cases")
            rows = rows[:len(cases)]
        if len(rows) != len(cases):
            raise ValueError("feature_row_indices must align with cases")
        return np.asarray(rows[:, indices], dtype=np.float32)
    if not cases:
        return np.zeros((0, len(columns)), dtype=np.float32)
    vectors = []
    expected = len(mf.FEATURE_COLUMNS)
    for position, case in enumerate(cases):
        vector = case.get("features")
        if vector is None or len(vector) != expected:
            raise ValueError(
                f"case {position} feature vector must have length {expected}")
        vectors.append(vector)
    matrix = np.asarray(vectors, dtype=np.float32)
    return np.ascontiguousarray(matrix[:, indices], dtype=np.float32)


def _column_index(feature_columns, name):
    try:
        return tuple(feature_columns).index(name)
    except ValueError:
        return None


def _column_values(X, feature_columns, name):
    index = _column_index(feature_columns, name)
    if index is None or index >= X.shape[1]:
        return np.full(X.shape[0], np.nan, dtype=float)
    return np.asarray(X[:, index], dtype=float)


def case_feature_value(case, column):
    index = mf.FEATURE_INDEX.get(column)
    if index is None:
        return None
    vector = case.get("features")
    if vector is None or index >= len(vector):
        return None
    value = vector[index]
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


# ---------------------------------------------------------------------------
# Source box-score validation and shooting count extraction
def validate_source_box_score(box):
    """Validate a source box score through the central A16a contract.

    Rejects missing/null/non-integer/negative shooting fields, unsupported or
    conflicting alias fields, three-point makes/attempts exceeding totals,
    two-point makes exceeding two-point attempts (FGM-3PM <= FGA-3PA), makes
    exceeding attempts, invalid derived fields and (when present) points/box
    identity mismatches.  Raises ``ValueError`` with an
    ``invalid_box_score:`` prefix so callers can reject or explicitly flag the
    row while preserving the existing diagnostic contract.
    """
    if not isinstance(box, dict):
        raise ValueError("invalid_box_score: boxScore must be a mapping")
    fields = ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta")
    for field in fields:
        if field not in box or box[field] is None:
            raise ValueError(f"invalid_box_score: missing shooting field {field}")
    try:
        canonical = sl.validate_scoring_line(
            box, require_complete=False, context="source boxScore")
    except sl.ScoringLineError as error:
        raise ValueError(f"invalid_box_score: {error}") from error
    values = {field: int(canonical[field]) for field in fields}
    fga2 = values["fga"] - values["fg3a"]
    fg2m = values["fgm"] - values["fg3m"]
    return {
        "fga2": fga2, "fga3": values["fg3a"], "fta": values["fta"],
        "fg2m": fg2m, "fg3m": values["fg3m"], "ftm": values["ftm"],
    }


def _shot_attempts_vector(counts):
    return np.asarray([counts["fga2"], counts["fga3"], counts["fta"]], dtype=np.int64)


def _shot_makes_vector(counts):
    return np.asarray([counts["fg2m"], counts["fg3m"], counts["ftm"]], dtype=np.int64)


# ---------------------------------------------------------------------------
# Dispersion / predictive log-score math
def gamma_poisson_logpmf(observed, mean, shape):
    """Log pmf of Poisson (shape=inf) or Gamma-Poisson/NB with mean ``mean``."""
    y = np.asarray(observed, dtype=float)
    mu = np.clip(np.asarray(mean, dtype=float), MIN_MEAN, MAX_MEAN_ATTEMPTS)
    if np.isscalar(shape) and math.isinf(float(shape)):
        log_p = y * np.log(mu) - mu - gammaln(y + 1.0)
        return np.where(y > 0, log_p, -mu)
    shape_arr = np.asarray(shape, dtype=float)
    if np.any(np.isinf(shape_arr)):
        raise ValueError("use per-row logpmf helper for mixed finite/infinite shapes")
    k = np.maximum(shape_arr, MIN_DISPERSION_PARAM)
    log_poisson_term = np.where(
        y > 0, y * (np.log(mu) - np.log(k + mu)), 0.0)
    return (gammaln(y + k) - gammaln(k) - gammaln(y + 1.0)
            - k * np.log1p(mu / k) + log_poisson_term)


def beta_binomial_logpmf(makes, attempts, prob, concentration):
    """Log pmf of Binomial (concentration=inf) or Beta-Binomial."""
    y = np.asarray(makes, dtype=float)
    n = np.asarray(attempts, dtype=float)
    p = _clip_prob(prob)
    comb = gammaln(n + 1.0) - gammaln(y + 1.0) - gammaln(n - y + 1.0)
    if np.isscalar(concentration) and math.isinf(float(concentration)):
        return comb + y * np.log(p) + (n - y) * np.log1p(-p)
    conc = np.asarray(concentration, dtype=float)
    if np.any(np.isinf(conc)):
        raise ValueError("use per-row logpmf helper for mixed finite/infinite concentration")
    k = np.maximum(conc, MIN_DISPERSION_PARAM)
    alpha = np.maximum(p * k, MIN_DISPERSION_PARAM)
    beta = np.maximum((1.0 - p) * k, MIN_DISPERSION_PARAM)
    return comb + betaln(y + alpha, n - y + beta) - betaln(alpha, beta)


def _gamma_logpmf_per_row(observed, mean, shapes):
    y = np.asarray(observed, dtype=float)
    mu = np.clip(np.asarray(mean, dtype=float), MIN_MEAN, MAX_MEAN_ATTEMPTS)
    shape_arr = np.asarray(shapes, dtype=float)
    out = np.empty(len(y), dtype=float)
    inf_mask = np.isinf(shape_arr)
    if np.any(inf_mask):
        out[inf_mask] = gamma_poisson_logpmf(y[inf_mask], mu[inf_mask], math.inf)
    finite = ~inf_mask
    if np.any(finite):
        out[finite] = gamma_poisson_logpmf(y[finite], mu[finite], shape_arr[finite])
    return out


def _beta_binomial_logpmf_per_row(makes, attempts, probs, concentrations):
    y = np.asarray(makes, dtype=float)
    n = np.asarray(attempts, dtype=float)
    p = _clip_prob(probs)
    conc = np.asarray(concentrations, dtype=float)
    out = np.empty(len(y), dtype=float)
    inf_mask = np.isinf(conc)
    if np.any(inf_mask):
        out[inf_mask] = beta_binomial_logpmf(
            y[inf_mask], n[inf_mask], p[inf_mask], math.inf)
    finite = ~inf_mask
    if np.any(finite):
        out[finite] = beta_binomial_logpmf(
            y[finite], n[finite], p[finite], conc[finite])
    return out


def _weighted_mean(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        return None
    total = float(weights[mask].sum())
    return float(np.dot(values[mask], weights[mask]) / total) if total > 0 else None


def _outcome_effective_sample_size(weights, outcome_ids=None, mask=None):
    weights = np.asarray(weights, dtype=float)
    if mask is None:
        mask = weights > 0
    else:
        mask = np.asarray(mask, dtype=bool) & (weights > 0)
    if not np.any(mask):
        return 0.0, 0.0
    if outcome_ids is None:
        w = weights[mask]
        total = float(w.sum())
        ess = total * total / float(np.dot(w, w)) if total > 0 else 0.0
        return total, ess
    grouped = defaultdict(float)
    ids = np.asarray(outcome_ids, dtype=object)[mask]
    w = weights[mask]
    for outcome_id, weight in zip(ids, w):
        grouped[str(outcome_id)] += float(weight)
    values = np.asarray(list(grouped.values()), dtype=float)
    total = float(values.sum())
    ess = total * total / float(np.dot(values, values)) if total > 0 else 0.0
    return total, ess


def choose_gamma_shape(observed, mean, weights, *, shapes=GAMMA_SHAPES,
                       outcome_ids=None):
    """Choose a Gamma shape from the frozen grid by held-out count log score.

    ``inf`` is the Poisson comparator.  Weighted Pearson dispersion <= 1.0
    indicates underdispersion and selects Poisson without forcing excess
    dispersion.  Ties also prefer Poisson.
    """
    y = np.asarray(observed, dtype=float)
    mu = np.clip(np.asarray(mean, dtype=float), MIN_MEAN, MAX_MEAN_ATTEMPTS)
    w = np.asarray(weights, dtype=float)
    mask = np.isfinite(y) & np.isfinite(mu) & np.isfinite(w) & (w > 0)
    scores = {}
    if not np.any(mask):
        for shape in shapes:
            scores[_encode_dispersion_value(shape)] = None
        return {
            "shape": math.inf, "underdispersed": None,
            "pearsonDispersion": None, "scores": scores,
            "reason": "no_eligible_observations",
            "effectiveSampleSize": 0.0,
        }
    yv, muv, wv = y[mask], mu[mask], w[mask]
    pearson = float(np.dot(wv, (yv - muv) ** 2 / np.maximum(muv, MIN_MEAN))
                    / float(wv.sum()))
    for shape in shapes:
        logpmf = gamma_poisson_logpmf(yv, muv, shape)
        scores[_encode_dispersion_value(shape)] = float(
            np.dot(logpmf, wv) / float(wv.sum()))
    under = pearson <= UNDERDISPERSION_THRESHOLD
    if under:
        selected = math.inf
        reason = "underdispersed_prefer_poisson"
    else:
        best = max(value for value in scores.values() if value is not None)
        inf_score = scores[_encode_dispersion_value(math.inf)]
        if inf_score is not None and inf_score >= best - 1e-12:
            selected = math.inf
            reason = "heldout_count_log_score_poisson_tie_or_best"
        else:
            selected = max(
                (shape for shape in shapes if not math.isinf(float(shape))),
                key=lambda shape: scores[_encode_dispersion_value(shape)])
            reason = "heldout_count_log_score"
    total, ess = _outcome_effective_sample_size(w, outcome_ids, mask)
    return {
        "shape": float(selected) if math.isfinite(selected) else math.inf,
        "underdispersed": bool(under),
        "pearsonDispersion": pearson,
        "scores": scores,
        "reason": reason,
        "effectiveSampleSize": ess,
    }


def choose_beta_concentration(makes, attempts, prob, weights, *,
                              concentrations=BETA_CONCENTRATIONS,
                              outcome_ids=None):
    """Choose a Beta concentration by held-out Beta-Binomial log score.

    ``inf`` is the Binomial comparator; weighted Pearson dispersion <= 1.0
    (underdispersed relative to Binomial) or a tie selects Binomial.
    """
    y = np.asarray(makes, dtype=float)
    n = np.asarray(attempts, dtype=float)
    p = _clip_prob(prob)
    w = np.asarray(weights, dtype=float)
    mask = (np.isfinite(y) & np.isfinite(n) & (n > 0) & (y >= 0) & (y <= n)
            & np.isfinite(w) & (w > 0))
    scores = {}
    if not np.any(mask):
        for conc in concentrations:
            scores[_encode_dispersion_value(conc)] = None
        return {
            "concentration": math.inf, "underdispersed": None,
            "pearsonDispersion": None, "scores": scores,
            "reason": "no_eligible_attempts_binomial_default",
            "effectiveSampleSize": 0.0,
        }
    yv, nv, pv, wv = y[mask], n[mask], p[mask], w[mask]
    variance = np.maximum(nv * pv * (1.0 - pv), 1e-12)
    pearson = float(np.dot(wv, (yv - nv * pv) ** 2 / variance)
                    / float(wv.sum()))
    for conc in concentrations:
        logpmf = beta_binomial_logpmf(yv, nv, pv, conc)
        scores[_encode_dispersion_value(conc)] = float(
            np.dot(logpmf, wv) / float(wv.sum()))
    under = pearson <= UNDERDISPERSION_THRESHOLD
    if under:
        selected = math.inf
        reason = "underdispersed_prefer_binomial"
    else:
        best = max(value for value in scores.values() if value is not None)
        inf_score = scores[_encode_dispersion_value(math.inf)]
        if inf_score is not None and inf_score >= best - 1e-12:
            selected = math.inf
            reason = "heldout_conversion_log_score_binomial_tie_or_best"
        else:
            selected = max(
                (conc for conc in concentrations if not math.isinf(float(conc))),
                key=lambda conc: scores[_encode_dispersion_value(conc)])
            reason = "heldout_conversion_log_score"
    total, ess = _outcome_effective_sample_size(w, outcome_ids, mask)
    return {
        "concentration": float(selected) if math.isfinite(selected) else math.inf,
        "underdispersed": bool(under),
        "pearsonDispersion": pearson,
        "scores": scores,
        "reason": reason,
        "effectiveSampleSize": ess,
    }


def _select_role_groups(pooled_selection, group_masks, weights, outcome_ids,
                        selection_fn, *, min_group_ess=MIN_GROUP_ESS,
                        min_group_gain=MIN_GROUP_LOGSCORE_GAIN):
    """Role-group selection shrunk to pooled shape for sparse/uncertain groups."""
    pooled_value = pooled_selection["shape"] if "shape" in pooled_selection \
        else pooled_selection["concentration"]
    pooled_score = pooled_selection["scores"].get(
        _encode_dispersion_value(pooled_value))
    final = {}
    diagnostics = {}
    for role, mask in sorted(group_masks.items()):
        if not np.any(mask):
            continue
        total, ess = _outcome_effective_sample_size(weights, outcome_ids, mask)
        if total <= 0:
            continue
        if ess < min_group_ess:
            final[role] = pooled_value
            diagnostics[role] = {
                "effectiveSampleSize": ess, "selectedValue": pooled_value,
                "finalValue": pooled_value, "gainOverPooled": None,
                "reason": "shrunk_to_pooled_sparse_role",
            }
            continue
        group_selection = selection_fn(mask, outcome_ids)
        group_value = group_selection["shape"] if "shape" in group_selection \
            else group_selection["concentration"]
        group_score = group_selection["scores"].get(
            _encode_dispersion_value(group_value))
        pooled_group_score = group_selection["scores"].get(
            _encode_dispersion_value(pooled_value))
        gain = None
        if group_score is not None and pooled_group_score is not None:
            gain = float(group_score - pooled_group_score)
        if group_value == pooled_value:
            final[role] = pooled_value
            reason = "role_group_retained_pooled"
        elif gain is None or gain < min_group_gain:
            final[role] = pooled_value
            reason = "shrunk_to_pooled_small_gain"
        else:
            final[role] = group_value
            reason = "role_group_selection"
        diagnostics[role] = {
            "effectiveSampleSize": ess,
            "selectedValue": group_value,
            "finalValue": final[role],
            "gainOverPooled": gain,
            "underdispersed": group_selection.get("underdispersed"),
            "reason": reason,
        }
    return final, diagnostics


def _role_group_masks(roles):
    roles = np.asarray(roles, dtype=object)
    names = sorted({str(role) for role in roles.tolist()
                    if str(role) not in ("", "None", "nan")})
    return {name: np.asarray([str(role) == name for role in roles.tolist()],
                             dtype=bool) for name in names}


def _picked_dispersion_value(scores, grid, key_name):
    """Choose a grid value by score; ties and inf ties prefer the comparator."""
    finite_keys = []
    for value in grid:
        key = _encode_dispersion_value(value)
        if scores.get(key) is not None:
            finite_keys.append((value, key))
    if not finite_keys:
        return math.inf, "no_scores_default_inf"
    inf_key = _encode_dispersion_value(math.inf)
    finite_best = max(finite_keys, key=lambda item: scores[item[1]])
    best_value, best_key = finite_best
    if inf_key in scores and scores[inf_key] is not None and \
            scores[inf_key] >= scores[best_key] - 1e-12:
        return math.inf, "poisson_tie_or_best" if key_name == "count" else "binomial_tie_or_best"
    return float(best_value), "heldout_log_score"


def tune_gamma_dispersion(attempts, rates, minutes, weights, roles, *,
                          outcome_ids=None, shapes=GAMMA_SHAPES,
                          min_group_ess=MIN_GROUP_ESS,
                          min_group_gain=MIN_GROUP_LOGSCORE_GAIN):
    """Tune per-shot and role-shrunk Gamma shapes on development predictions.

    Shapes are selected from the frozen grid by weighted held-out count log
    score conditional on realized development minutes (grading only).  A
    weighted Pearson dispersion <= 1 selects Poisson.  Sparse role groups
    (effective sample size below ``min_group_ess``) and groups whose held-out
    log-score gain over the pooled shape is below ``min_group_gain`` retain the
    pooled shape.  Sparse shot stats shrink to the cross-stat pooled shape.
    """
    attempts = np.asarray(attempts, dtype=float)
    rates = np.asarray(rates, dtype=float)
    minutes = np.asarray(minutes, dtype=float)
    weights = np.asarray(weights, dtype=float)
    roles = np.asarray(roles, dtype=object)
    shapes = tuple(float(shape) for shape in shapes)
    if attempts.ndim != 2 or attempts.shape[1] != len(SHOT_TYPES):
        raise ValueError("attempts must have shape (n, 3)")
    if rates.shape != attempts.shape or minutes.shape != (attempts.shape[0],):
        raise ValueError("rates/minutes shapes must align with attempts")
    if weights.shape != (attempts.shape[0],) or roles.shape != (attempts.shape[0],):
        raise ValueError("weights/roles shapes must align with attempts")
    means = _clip_rate(rates) * np.maximum(minutes, 0.0)[:, None]
    group_masks = _role_group_masks(roles)
    per_shot = {}
    diagnostics = {}
    for index, shot in enumerate(SHOT_TYPES):
        y = attempts[:, index]
        mu = np.maximum(means[:, index], MIN_MEAN)
        pooled = choose_gamma_shape(y, mu, weights, shapes=shapes,
                                    outcome_ids=outcome_ids)
        stat_mask = np.isfinite(minutes) & (minutes > 0) & (weights > 0) & np.isfinite(y)
        _, stat_ess = _outcome_effective_sample_size(
            weights, outcome_ids, stat_mask)
        sparse_stat = stat_ess < min_group_ess

        def group_selector(mask, ids):
            selected_ids = (np.asarray(ids, dtype=object)[mask]
                            if ids is not None else None)
            return choose_gamma_shape(
                y[mask], mu[mask], weights[mask], shapes=shapes,
                outcome_ids=selected_ids)

        role_map = {}
        role_diag = {}
        if not sparse_stat:
            role_map, role_diag = _select_role_groups(
                pooled, group_masks, weights, outcome_ids, group_selector,
                min_group_ess=min_group_ess, min_group_gain=min_group_gain)
        per_shot[shot] = {
            "shape": None if sparse_stat else pooled["shape"],
            "sparseStat": bool(sparse_stat),
            "pooledSelection": pooled,
            "byRole": role_map,
            "roleDiagnostics": role_diag,
            "effectiveSampleSize": stat_ess,
        }
        diagnostics[shot] = {
            "effectiveSampleSize": stat_ess,
            "sparseStat": bool(sparse_stat),
            "pooled": pooled,
            "byRole": role_diag,
            "roleShrinkageRule": {
                "minGroupEss": min_group_ess,
                "minGroupLogScoreGain": min_group_gain,
                "belowThreshold": "retain pooled shape",
            },
        }
    # Cross-stat pooled fallback for any sparse shot stat.  Only non-sparse
    # stats contribute shape scores.
    global_scores = {}
    for shape in shapes:
        key = _encode_dispersion_value(shape)
        values = []
        for shot in SHOT_TYPES:
            if per_shot[shot]["sparseStat"]:
                continue
            score = per_shot[shot]["pooledSelection"]["scores"].get(key)
            if score is not None:
                values.append(score)
        if values:
            global_scores[key] = float(np.mean(values))
    if global_scores:
        global_shape, global_reason = _picked_dispersion_value(
            global_scores, shapes, "count")
    else:
        global_shape, global_reason = DEFAULT_GAMMA_SHAPE, "no_non_sparse_stats_default_inf"
    for shot in SHOT_TYPES:
        if per_shot[shot]["sparseStat"]:
            per_shot[shot]["shape"] = global_shape
            per_shot[shot]["pooledSelection"]["shape"] = global_shape
            per_shot[shot]["pooledSelection"]["reason"] = (
                "stat_sparse_shrunk_to_global_pooled_cross_stat")
            per_shot[shot]["globalPooledShape"] = global_shape
            per_shot[shot]["globalPooledReason"] = global_reason
            diagnostics[shot]["globalPooled"] = {
                "shape": global_shape, "reason": global_reason,
                "score": global_scores.get(_encode_dispersion_value(global_shape)),
            }
    gamma_shapes = {shot: per_shot[shot]["shape"] for shot in SHOT_TYPES}
    gamma_by_role = {shot: dict(per_shot[shot]["byRole"]) for shot in SHOT_TYPES}
    return {
        "gammaShapes": gamma_shapes,
        "gammaShapeByRole": gamma_by_role,
        "globalPooledShape": global_shape,
        "globalPooledScores": global_scores,
        "globalPooledReason": global_reason,
        "diagnostics": diagnostics,
        "rolesObserved": sorted(group_masks),
    }


def tune_beta_concentration(makes, attempts, probs, weights, roles, *,
                            outcome_ids=None, concentrations=BETA_CONCENTRATIONS,
                            min_group_ess=MIN_GROUP_ESS,
                            min_group_gain=MIN_GROUP_LOGSCORE_GAIN):
    """Tune per-shot and role-shrunk Beta concentrations on development predictions.

    Concentrations are selected from the frozen grid by weighted held-out
    Beta-Binomial log score conditional on realized attempts (grading only).
    Weighted Pearson dispersion <= 1 selects Binomial.  Sparse role groups and
    groups with insufficient log-score gain retain the pooled concentration;
    sparse shot stats shrink to the cross-stat pooled concentration.
    """
    makes = np.asarray(makes, dtype=float)
    attempts = np.asarray(attempts, dtype=float)
    probs = _clip_prob(probs)
    weights = np.asarray(weights, dtype=float)
    roles = np.asarray(roles, dtype=object)
    concentrations = tuple(float(conc) for conc in concentrations)
    if attempts.ndim != 2 or attempts.shape[1] != len(SHOT_TYPES):
        raise ValueError("attempts must have shape (n, 3)")
    if makes.shape != attempts.shape or probs.shape != attempts.shape:
        raise ValueError("makes/probs shapes must align with attempts")
    if weights.shape != (attempts.shape[0],) or roles.shape != (attempts.shape[0],):
        raise ValueError("weights/roles shapes must align with attempts")
    group_masks = _role_group_masks(roles)
    per_shot = {}
    diagnostics = {}
    for index, shot in enumerate(SHOT_TYPES):
        y = makes[:, index]
        n = attempts[:, index]
        p = probs[:, index]
        pooled = choose_beta_concentration(
            y, n, p, weights, concentrations=concentrations,
            outcome_ids=outcome_ids)
        stat_mask = (np.isfinite(y) & np.isfinite(n) & (n > 0)
                     & (y >= 0) & (y <= n) & np.isfinite(weights) & (weights > 0))
        _, stat_ess = _outcome_effective_sample_size(
            weights, outcome_ids, stat_mask)
        sparse_stat = stat_ess < min_group_ess

        def group_selector(mask, ids):
            selected_ids = (np.asarray(ids, dtype=object)[mask]
                            if ids is not None else None)
            return choose_beta_concentration(
                y[mask], n[mask], p[mask], weights[mask],
                concentrations=concentrations,
                outcome_ids=selected_ids)

        role_map = {}
        role_diag = {}
        if not sparse_stat:
            role_map, role_diag = _select_role_groups(
                pooled, group_masks, weights, outcome_ids, group_selector,
                min_group_ess=min_group_ess, min_group_gain=min_group_gain)
        per_shot[shot] = {
            "concentration": None if sparse_stat else pooled["concentration"],
            "sparseStat": bool(sparse_stat),
            "pooledSelection": pooled,
            "byRole": role_map,
            "roleDiagnostics": role_diag,
            "effectiveSampleSize": stat_ess,
        }
        diagnostics[shot] = {
            "effectiveSampleSize": stat_ess,
            "sparseStat": bool(sparse_stat),
            "pooled": pooled,
            "byRole": role_diag,
            "roleShrinkageRule": {
                "minGroupEss": min_group_ess,
                "minGroupLogScoreGain": min_group_gain,
                "belowThreshold": "retain pooled concentration",
            },
        }
    global_scores = {}
    for conc in concentrations:
        key = _encode_dispersion_value(conc)
        values = []
        for shot in SHOT_TYPES:
            if per_shot[shot]["sparseStat"]:
                continue
            score = per_shot[shot]["pooledSelection"]["scores"].get(key)
            if score is not None:
                values.append(score)
        if values:
            global_scores[key] = float(np.mean(values))
    if global_scores:
        global_conc, global_reason = _picked_dispersion_value(
            global_scores, concentrations, "conversion")
    else:
        global_conc, global_reason = (
            DEFAULT_BETA_CONCENTRATION, "no_non_sparse_stats_default_inf")
    for shot in SHOT_TYPES:
        if per_shot[shot]["sparseStat"]:
            per_shot[shot]["concentration"] = global_conc
            per_shot[shot]["pooledSelection"]["concentration"] = global_conc
            per_shot[shot]["pooledSelection"]["reason"] = (
                "stat_sparse_shrunk_to_global_pooled_cross_stat")
            per_shot[shot]["globalPooledConcentration"] = global_conc
            per_shot[shot]["globalPooledReason"] = global_reason
            diagnostics[shot]["globalPooled"] = {
                "concentration": global_conc, "reason": global_reason,
                "score": global_scores.get(_encode_dispersion_value(global_conc)),
            }
    beta_concs = {shot: per_shot[shot]["concentration"] for shot in SHOT_TYPES}
    beta_by_role = {shot: dict(per_shot[shot]["byRole"]) for shot in SHOT_TYPES}
    return {
        "betaConcentrations": beta_concs,
        "betaConcentrationByRole": beta_by_role,
        "globalPooledConcentration": global_conc,
        "globalPooledScores": global_scores,
        "globalPooledReason": global_reason,
        "diagnostics": diagnostics,
        "rolesObserved": sorted(group_masks),
    }


# ---------------------------------------------------------------------------
# Existing-rate / conversion feature helpers and frozen baselines
def _blend_rate_with_prior(raw_rate, weight_minutes, pooled_rate,
                           prior_minutes=EXISTING_RATE_PRIOR_MINUTES):
    """Shrink a raw per-minute rate toward the pooled rate with prior minutes."""
    raw = np.asarray(raw_rate, dtype=float)
    weight = np.asarray(weight_minutes, dtype=float)
    pooled = float(pooled_rate)
    if not math.isfinite(pooled) or pooled <= 0:
        pooled = MIN_RATE
    pooled = float(np.clip(pooled, MIN_RATE, MAX_RATE))
    result = np.full(raw.shape, pooled, dtype=float)
    valid = (np.isfinite(raw) & (raw >= 0) & np.isfinite(weight)
             & (weight > 0))
    if np.any(valid):
        result[valid] = ((raw[valid] * weight[valid] + pooled * prior_minutes)
                         / (weight[valid] + prior_minutes))
    result = np.nan_to_num(result, nan=pooled, posinf=MAX_RATE, neginf=pooled)
    return np.clip(result, MIN_RATE, MAX_RATE)


def existing_rate_components(X, feature_columns, shot_type):
    """Return (raw EW per-minute rate, exposure minutes) from pregame features."""
    prefix = ATTEMPT_FEATURE_PREFIX[shot_type]
    minutes = _column_values(X, feature_columns, "ew_minutes")
    total = _column_values(X, feature_columns, f"ew_{prefix}_total")
    rate36 = _column_values(X, feature_columns, f"ew_{prefix}_rate36")
    recent = _column_values(X, feature_columns, f"hist_{prefix}_rate36_l8")
    count = X.shape[0]
    raw = np.full(count, np.nan, dtype=float)
    weight = np.zeros(count, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ew = np.where(
            np.isfinite(minutes) & (minutes > 0) & np.isfinite(total)
            & (total >= 0), total / minutes, np.nan)
    mask = np.isfinite(ew)
    raw[mask] = ew[mask]
    weight[mask] = minutes[mask]
    fallback = (~mask) & np.isfinite(rate36) & (rate36 >= 0)
    raw[fallback] = rate36[fallback] / 36.0
    weight[fallback] = 30.0
    fallback = (~mask) & (~fallback) & np.isfinite(recent) & (recent >= 0)
    raw[fallback] = recent[fallback] / 36.0
    weight[fallback] = 30.0
    return raw, weight


def recent_rate_components(X, feature_columns, shot_type):
    """Return (raw recent L8 per-minute rate, exposure minutes) from features."""
    prefix = ATTEMPT_FEATURE_PREFIX[shot_type]
    minutes = _column_values(X, feature_columns, "hist_minutes_total_l8")
    total = _column_values(X, feature_columns, f"hist_attempts_{prefix}_l8")
    rate36 = _column_values(X, feature_columns, f"hist_{prefix}_rate36_l8")
    count = X.shape[0]
    raw = np.full(count, np.nan, dtype=float)
    weight = np.zeros(count, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        recent = np.where(
            np.isfinite(minutes) & (minutes > 0) & np.isfinite(total)
            & (total >= 0), total / minutes, np.nan)
    mask = np.isfinite(recent)
    raw[mask] = recent[mask]
    weight[mask] = minutes[mask]
    fallback = (~mask) & np.isfinite(rate36) & (rate36 >= 0)
    raw[fallback] = rate36[fallback] / 36.0
    weight[fallback] = 30.0
    return raw, weight


def conversion_feature_components(X, feature_columns, shot_type, kind):
    """Return (raw conversion feature, attempts weight) for a conversion baseline."""
    conv = CONVERSION_FEATURE_PREFIX[shot_type]
    stat = ATTEMPT_FEATURE_PREFIX[shot_type]
    count = X.shape[0]
    if kind == "recent":
        raw = _column_values(X, feature_columns, f"hist_{conv}_pct_l8")
        attempts = _column_values(X, feature_columns, f"hist_attempts_{stat}_l8")
        fallback_raw = _column_values(X, feature_columns, f"ew_{conv}_pct")
        fallback_attempts = _column_values(X, feature_columns, f"ew_{stat}_total")
    else:
        raw = _column_values(X, feature_columns, f"ew_{conv}_pct")
        attempts = _column_values(X, feature_columns, f"ew_{stat}_total")
        fallback_raw = _column_values(X, feature_columns, f"hist_{conv}_pct_l8")
        fallback_attempts = _column_values(X, feature_columns, f"hist_attempts_{stat}_l8")
    valid = np.isfinite(raw) & (raw >= 0) & (raw <= 1)
    att = np.where(np.isfinite(attempts) & (attempts >= 0), attempts, 0.0)
    fallback = (~valid) & np.isfinite(fallback_raw) & (fallback_raw >= 0) \
        & (fallback_raw <= 1)
    result = np.where(valid, raw, np.nan)
    result[fallback] = fallback_raw[fallback]
    att[fallback] = np.where(
        np.isfinite(fallback_attempts[fallback]) & (fallback_attempts[fallback] >= 0),
        fallback_attempts[fallback], 0.0)
    if count == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    return result, att


def _blend_conversion_with_prior(raw_prob, attempts, pooled_prob,
                                 prior_attempts=EXISTING_CONVERSION_PRIOR_ATTEMPTS):
    pooled = float(np.clip(
        pooled_prob if math.isfinite(pooled_prob) else 0.5, MIN_PROB, MAX_PROB))
    raw = np.asarray(raw_prob, dtype=float)
    att = np.asarray(attempts, dtype=float)
    result = np.full(raw.shape, pooled, dtype=float)
    valid = np.isfinite(raw) & (raw >= 0) & (raw <= 1)
    if np.any(valid):
        a = np.where(np.isfinite(att[valid]) & (att[valid] >= 0), att[valid], 0.0)
        clipped = np.clip(raw[valid], MIN_PROB, MAX_PROB)
        result[valid] = (clipped * a + pooled * prior_attempts) / (a + prior_attempts)
    return _clip_prob(result)


def _pooled_feature_rate_from_obs(obs, shot_type):
    """Weighted pooled existing-rate feature estimate for a fallback head."""
    X = obs["X"]
    columns = obs["feature_columns"]
    raw, _ = existing_rate_components(X, columns, shot_type)
    weights = np.asarray(obs["weights"], dtype=float)
    mask = np.isfinite(raw) & (raw >= 0) & (weights > 0)
    if not np.any(mask):
        return float(STATIC_ATTEMPT_FALLBACK_RATE[shot_type]), "static_positive_prior"
    value = float(np.dot(raw[mask], weights[mask]) / float(weights[mask].sum()))
    if not math.isfinite(value) or value <= 0:
        return float(STATIC_ATTEMPT_FALLBACK_RATE[shot_type]), "static_positive_prior"
    return float(np.clip(value, MIN_RATE, MAX_RATE)), "pooled_training_existing_rate"


def _pooled_stats_from_obs(obs):
    """Training pooled attempt rates and Beta-smoothed conversion basics."""
    weights = np.asarray(obs["weights"], dtype=float)
    minutes = np.asarray(obs["minutes"], dtype=float)
    attempts = np.asarray(obs["attempts"], dtype=float)
    makes = np.asarray(obs["makes"], dtype=float)
    pooled_rates = {}
    pooled_conversions = {}
    pooled_conversion_prior = {}
    for index, shot in enumerate(SHOT_TYPES):
        wm = weights * minutes
        total_minutes = float(wm.sum())
        weighted_attempts = float(np.dot(attempts[:, index], weights))
        if total_minutes > 0 and weighted_attempts > 0:
            pooled_rates[shot] = float(np.clip(weighted_attempts / total_minutes,
                                               MIN_RATE, MAX_RATE))
        else:
            pooled_rates[shot] = float(STATIC_ATTEMPT_FALLBACK_RATE[shot])
        weighted_makes = float(np.dot(makes[:, index], weights))
        pooled_p = float((weighted_makes + BETA_PRIOR_ALPHA[shot])
                         / (weighted_attempts + BETA_PRIOR_TOTAL))
        pooled_p = float(np.clip(pooled_p, MIN_PROB, MAX_PROB))
        pooled_conversion_prior[shot] = pooled_p
        pooled_conversions[shot] = pooled_p
    return {
        "pooledRates": pooled_rates,
        "pooledConversions": pooled_conversions,
        "pooledConversionPrior": pooled_conversion_prior,
    }


def baseline_rate_matrix(X, feature_columns, pooled_rates, kind):
    """Matrix (n, 3) of per-minute attempt rates from a frozen baseline."""
    if kind not in BASELINE_KINDS:
        raise ValueError(f"unknown baseline kind: {kind!r}")
    n = X.shape[0]
    if kind == "pooled_prior":
        return np.column_stack([
            np.full(n, float(np.clip(pooled_rates[shot], MIN_RATE, MAX_RATE)))
            for shot in SHOT_TYPES]).astype(float)
    if kind == "full_game_ew":
        columns = []
        for shot in SHOT_TYPES:
            raw, weight = existing_rate_components(X, feature_columns, shot)
            columns.append(_blend_rate_with_prior(raw, weight, pooled_rates[shot]))
        return np.column_stack(columns)
    if kind == "full_game_recent_l8":
        columns = []
        for shot in SHOT_TYPES:
            raw, weight = recent_rate_components(X, feature_columns, shot)
            if np.any(~np.isfinite(raw)):
                ew_raw, ew_weight = existing_rate_components(X, feature_columns, shot)
                fill = ~np.isfinite(raw)
                raw[fill] = ew_raw[fill]
                weight[fill] = ew_weight[fill]
            columns.append(_blend_rate_with_prior(raw, weight, pooled_rates[shot]))
        return np.column_stack(columns)
    # quarter_q4_usage: EW full-game shot rates scaled by the shrunk ratio of
    # Q4 FGA/min to full-game EW FGA/min.  The frozen feature schema has no
    # per-shot quarter conversion columns, so conversion baselines use EW.
    base = baseline_rate_matrix(X, feature_columns, pooled_rates, "full_game_ew")
    q4 = _column_values(X, feature_columns, "quarter_q4_fga_per_min")
    q_games = _column_values(X, feature_columns, "quarter_games_available")
    ew_minutes = _column_values(X, feature_columns, "ew_minutes")
    ew_fga2_total = _column_values(X, feature_columns, "ew_fga2_total")
    ew_fga3_total = _column_values(X, feature_columns, "ew_fga3_total")
    fga_rate36 = (_column_values(X, feature_columns, "ew_fga2_rate36")
                  + _column_values(X, feature_columns, "ew_fga3_rate36"))
    with np.errstate(divide="ignore", invalid="ignore"):
        fga_ew = np.where(
            np.isfinite(ew_minutes) & (ew_minutes > 0)
            & np.isfinite(ew_fga2_total) & (ew_fga2_total >= 0)
            & np.isfinite(ew_fga3_total) & (ew_fga3_total >= 0),
            (ew_fga2_total + ew_fga3_total) / ew_minutes, np.nan)
    fallback_fga = (~np.isfinite(fga_ew)) & np.isfinite(fga_rate36) & (fga_rate36 >= 0)
    fga_ew[fallback_fga] = fga_rate36[fallback_fga] / 36.0
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_ratio = np.where(
            np.isfinite(q4) & (q4 >= 0) & np.isfinite(fga_ew) & (fga_ew > 0),
            q4 / fga_ew, 1.0)
    raw_ratio = np.where(np.isfinite(raw_ratio) & (raw_ratio > 0), raw_ratio, 1.0)
    confidence = np.where(
        np.isfinite(q_games) & (q_games >= 0), q_games / (q_games + 4.0), 0.0)
    confidence = np.clip(np.nan_to_num(confidence, nan=0.0), 0.0, 1.0)
    ratio = np.clip(1.0 + confidence * (raw_ratio - 1.0), 0.1, 10.0)
    return np.clip(base * ratio[:, None], MIN_RATE, MAX_RATE)


def baseline_conversion_matrix(X, feature_columns, pooled_conversions, kind):
    """Matrix (n, 3) of conversion probabilities from a frozen baseline."""
    if kind not in BASELINE_KINDS:
        raise ValueError(f"unknown baseline kind: {kind!r}")
    n = X.shape[0]
    if kind == "pooled_prior":
        return np.column_stack([
            np.full(n, float(np.clip(pooled_conversions[shot], MIN_PROB, MAX_PROB)))
            for shot in SHOT_TYPES]).astype(float)
    if kind in ("full_game_ew", "quarter_q4_usage"):
        columns = []
        for shot in SHOT_TYPES:
            raw, attempts = conversion_feature_components(
                X, feature_columns, shot, "ew")
            columns.append(_blend_conversion_with_prior(
                raw, attempts, pooled_conversions[shot]))
        return np.column_stack(columns)
    columns = []
    for shot in SHOT_TYPES:
        raw, attempts = conversion_feature_components(
            X, feature_columns, shot, "recent")
        columns.append(_blend_conversion_with_prior(
            raw, attempts, pooled_conversions[shot]))
    return np.column_stack(columns)


# ---------------------------------------------------------------------------
# Observation extraction and status handling
def _case_status_category(case):
    """Extract the known-status category from the shared case representation."""
    known = case.get("knownStatus")
    if isinstance(known, dict):
        category = known.get("category") or known.get("raw") or ""
        return str(category).strip().casefold()
    return str(known or "").strip().casefold()


def _is_status_override_case(case):
    coverage = case.get("coverage") or {}
    if coverage.get("statusOverride"):
        return True
    known = case.get("knownStatus")
    if isinstance(known, dict) and known.get("override"):
        return True
    return _case_status_category(case) in mf.OVERRIDE_STATUSES


def _default_role(case):
    strata = case.get("strata") or {}
    role = strata.get("roleBucket") or case.get("roleBucket") or "unknown"
    return str(role)


def build_shooting_observations(cases, outcomes, *, feature_columns=None,
                                feature_matrix=None, feature_row_indices=None,
                                case_weights=None):
    """Extract valid played shooting observations and exclusion diagnostics.

    Rows are excluded when the outcome is missing, not verified played, a
    status-override case, has nonpositive/zero exposure minutes, has a zero
    common case weight, or contains an invalid/impossible source box score
    (for example makes greater than attempts).  Zero attempts are retained.
    All exclusion reasons are counted and the first invalid box-score errors
    are recorded explicitly.
    """
    columns = _validate_feature_columns(feature_columns)
    indices = _feature_indices(columns)
    if case_weights is not None:
        if len(case_weights) != len(cases):
            raise ValueError("case_weights must align with cases")
        weights_input = list(case_weights)
    else:
        weights_input = [float(case.get("caseWeight", 1.0)) for case in cases]
    diagnostics = {
        "inputCases": len(cases),
        "eligibleObservations": 0,
        "missingOutcome": 0,
        "outcomeNotPlayedVerified": 0,
        "statusOverrideExcluded": 0,
        "zeroExposure": 0,
        "invalidMinutes": 0,
        "zeroCaseWeight": 0,
        "invalidBoxScore": 0,
        "invalidBoxScoreExamples": [],
        "zeroAttemptsByShot": {shot: 0 for shot in SHOT_TYPES},
        "weightedZeroAttemptsByShot": {shot: 0.0 for shot in SHOT_TYPES},
        "playedPositiveExposureValidBox": 0,
    }
    selected_positions = []
    selected_fields = []
    selected_weights = []
    for position, case in enumerate(cases):
        if position >= len(weights_input):
            raise ValueError("weights/cases alignment lost")
        weight = _finite_float(weights_input[position], None)
        outcome_id = case.get("outcomeId")
        outcome = outcomes.get(outcome_id) if outcome_id is not None else None
        if outcome is None:
            diagnostics["missingOutcome"] += 1
            continue
        if _is_status_override_case(case):
            diagnostics["statusOverrideExcluded"] += 1
            continue
        if not outcome.get("playedVerified"):
            diagnostics["outcomeNotPlayedVerified"] += 1
            continue
        raw_minutes = outcome.get("minutes")
        if isinstance(raw_minutes, bool) or raw_minutes is None:
            diagnostics["invalidMinutes"] += 1
            continue
        try:
            minutes = sl.validate_minutes_value(
                raw_minutes, label="outcome minutes", allow_zero=True)
        except (TypeError, ValueError, sl.ScoringLineError):
            diagnostics["invalidMinutes"] += 1
            continue
        if minutes <= 0:
            diagnostics["zeroExposure"] += 1
            continue
        if weight is None or weight <= 0:
            diagnostics["zeroCaseWeight"] += 1
            continue
        try:
            counts = validate_source_box_score(outcome.get("boxScore"))
        except ValueError as error:
            diagnostics["invalidBoxScore"] += 1
            if len(diagnostics["invalidBoxScoreExamples"]) < 8:
                diagnostics["invalidBoxScoreExamples"].append({
                    "caseId": case.get("caseId"), "outcomeId": outcome_id,
                    "error": str(error)[:200],
                })
            continue
        diagnostics["playedPositiveExposureValidBox"] += 1
        selected_positions.append(position)
        selected_fields.append({
            "weight": float(weight), "minutes": float(minutes),
            "attempts": _shot_attempts_vector(counts),
            "makes": _shot_makes_vector(counts),
            "role": _default_role(case),
            "outcomeId": outcome_id,
            "caseId": case.get("caseId"),
            "targetDate": str(case.get("targetDate", ""))[:10],
            "seed": int(case.get("seed", 0) or 0),
            "historyBucket": str((case.get("strata") or {}).get(
                "historyBucket", "unknown")),
            "leadBucket": str(case.get("leadBucket") or "unknown"),
        })
        selected_weights.append(float(weight))
    diagnostics["eligibleObservations"] = len(selected_positions)
    if not selected_positions:
        empty_X = np.zeros((0, len(columns)), dtype=np.float32)
        diagnostics["weightedObservations"] = 0.0
        diagnostics["weightedExposureMinutes"] = 0.0
        diagnostics["weightedAttemptsByShot"] = {shot: 0.0 for shot in SHOT_TYPES}
        diagnostics["weightedMakesByShot"] = {shot: 0.0 for shot in SHOT_TYPES}
        return {
            "X": empty_X, "feature_columns": columns,
            "weights": np.zeros(0, dtype=float),
            "minutes": np.zeros(0, dtype=float),
            "attempts": np.zeros((0, len(SHOT_TYPES)), dtype=np.int64),
            "makes": np.zeros((0, len(SHOT_TYPES)), dtype=np.int64),
            "roles": np.asarray([], dtype=object),
            "outcome_ids": [], "case_ids": [], "dates": [],
            "seeds": np.zeros(0, dtype=np.uint64),
            "history_buckets": [], "lead_buckets": [],
            "case_indices": [], "diagnostics": diagnostics,
        }
    if feature_matrix is not None:
        full = np.asarray(feature_matrix)
        if full.ndim != 2 or full.shape[1] != len(mf.FEATURE_COLUMNS):
            raise ValueError("feature_matrix must have 283 ordered feature columns")
        if feature_row_indices is not None:
            row_indices = np.asarray(feature_row_indices, dtype=int)
            if len(row_indices) != len(cases):
                raise ValueError("feature_row_indices must align with cases")
            rows = full[row_indices[np.asarray(selected_positions, dtype=int)]]
        else:
            rows = full[np.asarray(selected_positions, dtype=int)]
        X = np.ascontiguousarray(rows[:, indices], dtype=np.float32)
    else:
        expected = len(mf.FEATURE_COLUMNS)
        vectors = []
        for position in selected_positions:
            vector = cases[position].get("features")
            if vector is None or len(vector) != expected:
                raise ValueError(
                    f"case {position} feature vector must have length {expected}")
            vectors.append(vector)
        matrix = np.asarray(vectors, dtype=np.float32)
        X = np.ascontiguousarray(matrix[:, indices], dtype=np.float32)
    weights = np.asarray(selected_weights, dtype=float)
    minutes = np.asarray([field["minutes"] for field in selected_fields], dtype=float)
    attempts = np.asarray([field["attempts"] for field in selected_fields], dtype=np.int64)
    makes = np.asarray([field["makes"] for field in selected_fields], dtype=np.int64)
    for index, shot in enumerate(SHOT_TYPES):
        zero = attempts[:, index] == 0
        diagnostics["zeroAttemptsByShot"][shot] = int(zero.sum())
        diagnostics["weightedZeroAttemptsByShot"][shot] = float(weights[zero].sum())
    diagnostics["weightedObservations"] = float(weights.sum())
    diagnostics["weightedExposureMinutes"] = float(np.dot(weights, minutes))
    diagnostics["weightedAttemptsByShot"] = {
        shot: float(np.dot(attempts[:, index], weights))
        for index, shot in enumerate(SHOT_TYPES)
    }
    diagnostics["weightedMakesByShot"] = {
        shot: float(np.dot(makes[:, index], weights))
        for index, shot in enumerate(SHOT_TYPES)
    }
    return {
        "X": X, "feature_columns": columns,
        "weights": weights, "minutes": minutes,
        "attempts": attempts, "makes": makes,
        "roles": np.asarray([field["role"] for field in selected_fields], dtype=object),
        "outcome_ids": [field["outcomeId"] for field in selected_fields],
        "case_ids": [field["caseId"] for field in selected_fields],
        "dates": [field["targetDate"] for field in selected_fields],
        "seeds": np.asarray([field["seed"] for field in selected_fields], dtype=np.uint64),
        "history_buckets": [field["historyBucket"] for field in selected_fields],
        "lead_buckets": [field["leadBucket"] for field in selected_fields],
        "case_indices": selected_positions,
        "diagnostics": diagnostics,
    }


def filter_observations_by_dates(obs, start=None, end=None):
    """Return a view of an observation dict restricted to inclusive dates."""
    dates = np.asarray(obs["dates"], dtype=object)
    mask = np.ones(len(dates), dtype=bool)
    if start is not None:
        mask &= np.asarray([str(day)[:10] >= str(start)[:10] for day in dates])
    if end is not None:
        mask &= np.asarray([str(day)[:10] <= str(end)[:10] for day in dates])
    selected = np.flatnonzero(mask)
    diagnostics = dict(obs.get("diagnostics") or {})
    return {
        "X": obs["X"][selected],
        "feature_columns": tuple(obs["feature_columns"]),
        "weights": np.asarray(obs["weights"], dtype=float)[selected],
        "minutes": np.asarray(obs["minutes"], dtype=float)[selected],
        "attempts": np.asarray(obs["attempts"], dtype=np.int64)[selected],
        "makes": np.asarray(obs["makes"], dtype=np.int64)[selected],
        "roles": np.asarray(obs["roles"], dtype=object)[selected],
        "outcome_ids": [obs["outcome_ids"][int(i)] for i in selected],
        "case_ids": [obs["case_ids"][int(i)] for i in selected],
        "dates": [obs["dates"][int(i)] for i in selected],
        "seeds": np.asarray(obs["seeds"], dtype=np.uint64)[selected],
        "history_buckets": [obs["history_buckets"][int(i)] for i in selected],
        "lead_buckets": [obs["lead_buckets"][int(i)] for i in selected],
        "case_indices": [obs["case_indices"][int(i)] for i in selected],
        "diagnostics": diagnostics,
    }


# ---------------------------------------------------------------------------
# Head fitting
def _complete_hgb_params(params=None):
    merged = dict(DEFAULT_HGB_PARAMS)
    if params:
        merged.update(dict(params))
    merged.pop("loss", None)
    merged["early_stopping"] = bool(merged.get("early_stopping", False))
    merged["random_state"] = int(merged.get("random_state", 20261220))
    return merged


def fit_attempt_head(X, attempts, minutes, weights, shot_type, *,
                     feature_columns=None, params=None):
    """Fit one exposure-offset Poisson attempt head with explicit fallback.

    ``attempts`` are per-observation shot attempts, ``minutes`` actual exposure
    (zero exposure excluded), and ``weights`` the common case weight.  Target is
    ``attempts / minutes`` with sample weight ``minutes * case weight``.  Zero
    attempts are retained.  A whole-zero target or thin eligible sample uses a
    smoothed existing-rate feature fallback and never fits a degenerate model.
    """
    if shot_type not in SHOT_TYPES:
        raise ValueError(f"unknown shot type: {shot_type!r}")
    columns = tuple(feature_columns) if feature_columns is not None else tuple(mf.FEATURE_COLUMNS)
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional feature matrix")
    attempts = np.asarray(attempts, dtype=float)
    minutes = np.asarray(minutes, dtype=float)
    weights = np.asarray(weights, dtype=float)
    n = X.shape[0]
    if attempts.shape != (n,) or minutes.shape != (n,) or weights.shape != (n,):
        raise ValueError("attempts/minutes/weights must align with X rows")
    for label, values in (("attempts", attempts), ("minutes", minutes), ("weights", weights)):
        if np.any(np.isfinite(values) & (values < 0)):
            raise ValueError(f"invalid_observation: {label} cannot be negative")
    eligible = (np.isfinite(attempts) & (attempts >= 0) & np.isfinite(minutes)
                & (minutes > 0) & np.isfinite(weights) & (weights > 0))
    zero_exposure_count = int(np.sum(~(np.isfinite(minutes) & (minutes > 0))))
    eligible_count = int(eligible.sum())
    if eligible_count:
        raw_attempts = attempts[eligible]
        elig_minutes = minutes[eligible]
        elig_weights = weights[eligible]
        target_zero = bool(np.all(raw_attempts == 0))
        weighted_attempts = float(np.dot(raw_attempts, elig_weights))
        weighted_minutes = float(np.dot(elig_minutes, elig_weights))
        zero_attempts = int(np.sum(raw_attempts == 0))
    else:
        raw_attempts = elig_minutes = elig_weights = np.zeros(0, dtype=float)
        target_zero = True
        weighted_attempts = 0.0
        weighted_minutes = 0.0
        zero_attempts = 0
    # Smoothed existing-rate fallback estimate from training features.
    if eligible_count and X.shape[1]:
        raw_feature, _ = existing_rate_components(X[eligible], columns, shot_type)
        mask = np.isfinite(raw_feature) & (raw_feature >= 0) & (elig_weights > 0)
        if np.any(mask):
            feature_rate = float(np.dot(raw_feature[mask], elig_weights[mask])
                                 / float(elig_weights[mask].sum()))
            feature_rate_reason = "pooled_training_existing_rate"
            if not math.isfinite(feature_rate) or feature_rate <= 0:
                feature_rate = float(STATIC_ATTEMPT_FALLBACK_RATE[shot_type])
                feature_rate_reason = "static_positive_prior"
        else:
            feature_rate = float(STATIC_ATTEMPT_FALLBACK_RATE[shot_type])
            feature_rate_reason = "static_positive_prior"
    else:
        feature_rate = float(STATIC_ATTEMPT_FALLBACK_RATE[shot_type])
        feature_rate_reason = "static_positive_prior"
    feature_rate = float(np.clip(feature_rate, MIN_RATE, MAX_RATE))
    hgb_params = _complete_hgb_params(params)
    fallback = False
    reason = "fitted_poisson_hgb"
    model = None
    if eligible_count < MIN_ATTEMPT_OBSERVATIONS:
        fallback = True
        reason = "thin_eligible_sample_fallback"
    elif target_zero or weighted_attempts <= 0:
        fallback = True
        reason = "whole_training_target_zero_existing_rate_fallback"
    if fallback:
        model = None
    else:
        target = raw_attempts / elig_minutes
        sample_weight = elig_minutes * elig_weights
        model = HistGradientBoostingRegressor(loss="poisson", **hgb_params)
        model.fit(X[eligible], target, sample_weight=sample_weight)
    return {
        "shotType": shot_type,
        "model": model,
        "fallback": bool(fallback),
        "reason": reason,
        "params": hgb_params,
        "eligibleObservations": eligible_count,
        "eligibleZeroAttemptObservations": zero_attempts,
        "excludedZeroExposure": zero_exposure_count,
        "targetZero": bool(target_zero),
        "weightedAttempts": weighted_attempts,
        "weightedExposureMinutes": weighted_minutes,
        "featureFallbackRate": feature_rate,
        "featureFallbackReason": feature_rate_reason,
        "featureFallbackPriorMinutes": EXISTING_RATE_PRIOR_MINUTES,
        "targetFormula": "attempts / actual_minutes",
        "sampleWeightFormula": "actual_minutes * caseWeight",
    }


def fit_conversion_head(X, makes, attempts, weights, shot_type, *,
                        feature_columns=None, params=None):
    """Fit one weighted binary conversion classifier from aggregated counts.

    At most two rows are produced per observation: class 1 with weight
    ``makes * caseWeight`` and class 0 with weight ``(attempts - makes) *
    caseWeight``.  Zero-weight rows and zero attempts are skipped.  One class or
    a thin sample uses a pooled Beta-prior conversion fallback.  Impossible
    makes > attempts observations are rejected explicitly.
    """
    if shot_type not in SHOT_TYPES:
        raise ValueError(f"unknown shot type: {shot_type!r}")
    columns = tuple(feature_columns) if feature_columns is not None else tuple(mf.FEATURE_COLUMNS)
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional feature matrix")
    makes = np.asarray(makes, dtype=float)
    attempts = np.asarray(attempts, dtype=float)
    weights = np.asarray(weights, dtype=float)
    n = X.shape[0]
    if makes.shape != (n,) or attempts.shape != (n,) or weights.shape != (n,):
        raise ValueError("makes/attempts/weights must align with X rows")
    for label, values in (("makes", makes), ("attempts", attempts), ("weights", weights)):
        if np.any(np.isfinite(values) & (values < 0)):
            raise ValueError(f"invalid_conversion_observation: {label} cannot be negative")
    finite = np.isfinite(makes) & np.isfinite(attempts) & np.isfinite(weights)
    if np.any(finite & (makes > attempts)):
        bad = np.flatnonzero(finite & (makes > attempts))[:5].tolist()
        raise ValueError(
            f"invalid_conversion_observation: makes exceed attempts at rows {bad}")
    if np.any(finite & ((makes != np.floor(makes)) | (attempts != np.floor(attempts)))):
        raise ValueError("invalid_conversion_observation: makes and attempts must be counts")
    eligible = (finite & (attempts > 0) & (makes >= 0) & (makes <= attempts)
                & (weights > 0))
    eligible_count = int(eligible.sum())
    zero_attempt_excluded = int(np.sum(finite & (attempts <= 0)))
    eligible_makes = makes[eligible].astype(np.int64)
    eligible_attempts = attempts[eligible].astype(np.int64)
    eligible_weights = weights[eligible]
    weighted_attempts = float(np.dot(eligible_attempts, eligible_weights))
    weighted_makes = float(np.dot(eligible_makes, eligible_weights))
    pooled_probability = float(np.clip(
        (weighted_makes + BETA_PRIOR_ALPHA[shot_type])
        / (weighted_attempts + BETA_PRIOR_TOTAL), MIN_PROB, MAX_PROB))
    pos_weights = eligible_makes.astype(float) * eligible_weights
    neg_weights = (eligible_attempts - eligible_makes).astype(float) * eligible_weights
    has_pos = bool(np.any(pos_weights > 0))
    has_neg = bool(np.any(neg_weights > 0))
    hgb_params = _complete_hgb_params(params)
    fallback = False
    reason = "fitted_weighted_log_loss_hgb"
    model = None
    class1_rows = 0
    class0_rows = 0
    if eligible_count < MIN_CONVERSION_OBSERVATIONS:
        fallback = True
        reason = "thin_eligible_sample_beta_prior_fallback"
    elif weighted_attempts < MIN_CONVERSION_WEIGHTED_ATTEMPTS:
        fallback = True
        reason = "thin_weighted_attempts_beta_prior_fallback"
    elif not has_pos or not has_neg:
        fallback = True
        reason = ("all_zero_conversion_beta_prior_fallback" if not has_pos
                  else "all_one_conversion_beta_prior_fallback")
    if fallback:
        model = None
    else:
        pos_mask = pos_weights > 0
        neg_mask = neg_weights > 0
        class1_rows = int(pos_mask.sum())
        class0_rows = int(neg_mask.sum())
        X_rows = np.vstack([X[eligible][pos_mask], X[eligible][neg_mask]])
        y_rows = np.concatenate([
            np.ones(class1_rows, dtype=np.int64),
            np.zeros(class0_rows, dtype=np.int64)])
        sw_rows = np.concatenate([pos_weights[pos_mask], neg_weights[neg_mask]])
        model = HistGradientBoostingClassifier(loss="log_loss", **hgb_params)
        model.fit(X_rows, y_rows, sample_weight=sw_rows)
    return {
        "shotType": shot_type,
        "model": model,
        "fallback": bool(fallback),
        "reason": reason,
        "params": hgb_params,
        "pooledProbability": pooled_probability,
        "betaPriorAlpha": BETA_PRIOR_ALPHA[shot_type],
        "betaPriorBeta": BETA_PRIOR_BETA[shot_type],
        "betaPriorTotal": BETA_PRIOR_TOTAL,
        "eligibleObservations": eligible_count,
        "excludedZeroAttemptObservations": zero_attempt_excluded,
        "weightedAttempts": weighted_attempts,
        "weightedMakes": weighted_makes,
        "class1Rows": class1_rows,
        "class0Rows": class0_rows,
        "oneClass": (not has_pos or not has_neg),
        "rowRule": "at most two rows per observation; class1 weight=makes*caseWeight, class0 weight=(attempts-makes)*caseWeight; skip zero-weight rows and zero attempts",
    }


def predict_head_rates(attempt_heads, conversion_heads, X, feature_columns):
    """Predict per-minute attempt rates and conversion probabilities for rows."""
    X = np.asarray(X, dtype=np.float32)
    n = X.shape[0]
    rates = np.zeros((n, len(SHOT_TYPES)), dtype=float)
    probabilities = np.zeros((n, len(SHOT_TYPES)), dtype=float)
    fallbacks = {}
    for index, shot in enumerate(SHOT_TYPES):
        attempt_head = attempt_heads[shot]
        if attempt_head.get("model") is None:
            raw, weight = existing_rate_components(X, feature_columns, shot)
            rates[:, index] = _blend_rate_with_prior(
                raw, weight, attempt_head.get("featureFallbackRate",
                                            STATIC_ATTEMPT_FALLBACK_RATE[shot]))
        else:
            prediction = np.asarray(attempt_head["model"].predict(X), dtype=float)
            if prediction.shape != (n,):
                prediction = prediction.reshape(n)
            rates[:, index] = _clip_rate(prediction)
        conversion_head = conversion_heads[shot]
        if conversion_head.get("model") is None:
            probabilities[:, index] = float(np.clip(
                conversion_head.get("pooledProbability",
                                    BETA_PRIOR_ALPHA[shot] / BETA_PRIOR_TOTAL),
                MIN_PROB, MAX_PROB))
        else:
            prediction = np.asarray(conversion_head["model"].predict_proba(X),
                                    dtype=float)
            if prediction.ndim != 2 or prediction.shape[1] < 2:
                raise ValueError(f"conversion head for {shot} did not return two classes")
            probabilities[:, index] = _clip_prob(prediction[:, 1])
        fallbacks[shot] = {
            "attemptFallback": bool(attempt_head.get("fallback", False)),
            "attemptReason": attempt_head.get("reason"),
            "conversionFallback": bool(conversion_head.get("fallback", False)),
            "conversionReason": conversion_head.get("reason"),
        }
    return {"rates": rates, "probabilities": probabilities, "fallbacks": fallbacks}


# ---------------------------------------------------------------------------
# Deterministic simulation
def _derive_seed(seed, shot_type, stage, version=STREAM_VERSION):
    payload = f"{version}|{int(seed)}|{shot_type}|{stage}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _decode_dispersion_for_shot(mapping, shot, default):
    if not mapping or shot not in mapping:
        return _decode_dispersion_value(default)
    return _decode_dispersion_value(mapping[shot])


def simulate_shooting_draws(rates, probs, exposure, *, seed,
                            gamma_shapes=None, beta_concentrations=None,
                            validate_exposure=True):
    """Simulate deterministic coherent shooting box lines from shared exposure.

    ``rates`` and ``probs`` may be length-three vectors (same per-minute rates
    and conversion probabilities for every exposure draw) or ``(N, 3)`` arrays
    aligned with exposure draws.  Attempts are drawn from Poisson with optional
    mean-one Gamma multiplier; conversion probabilities are drawn from Beta
    with optional finite concentration, then makes are Binomial conditional on
    attempts.  Points are recomputed exactly as ``2*fg2m + 3*fg3m + ftm``.
    Non-shooting fields are explicit zero placeholders so the returned mapping
    satisfies the shared component contract.
    """
    if validate_exposure:
        mr.validate_exposure_fixture(exposure)
    n = int(exposure["drawCount"])
    minutes = np.asarray(exposure["gameMinutes"], dtype=float)
    if minutes.shape != (n,):
        raise ValueError("exposure gameMinutes must align with drawCount")
    rates_arr = np.asarray(rates, dtype=float)
    probs_arr = np.asarray(probs, dtype=float)
    if rates_arr.shape == (len(SHOT_TYPES),):
        rates_arr = np.tile(rates_arr, (n, 1))
    if probs_arr.shape == (len(SHOT_TYPES),):
        probs_arr = np.tile(probs_arr, (n, 1))
    if rates_arr.shape != (n, len(SHOT_TYPES)) or probs_arr.shape != (n, len(SHOT_TYPES)):
        raise ValueError("rates/probs must be length-3 vectors or (N, 3) arrays aligned with exposure")
    seed = int(seed)
    attempts = {}
    makes = {}
    selected_gamma = {}
    selected_beta = {}
    for index, shot in enumerate(SHOT_TYPES):
        shape = _decode_dispersion_for_shot(gamma_shapes, shot, DEFAULT_GAMMA_SHAPE)
        concentration = _decode_dispersion_for_shot(
            beta_concentrations, shot, DEFAULT_BETA_CONCENTRATION)
        selected_gamma[shot] = shape
        selected_beta[shot] = concentration
        shot_rates = _clip_rate(rates_arr[:, index])
        mean = np.clip(shot_rates * np.maximum(minutes, 0.0), 0.0, MAX_MEAN_ATTEMPTS)
        if math.isinf(shape):
            multiplier = np.ones(n, dtype=float)
        else:
            bounded_shape = float(np.clip(shape, MIN_DISPERSION_PARAM, 1.0e9))
            gamma_rng = np.random.default_rng(_derive_seed(seed, shot, "gamma"))
            multiplier = gamma_rng.gamma(bounded_shape, 1.0 / bounded_shape, size=n)
            multiplier = np.nan_to_num(multiplier, nan=1.0, posinf=MAX_GAMMA_MULTIPLIER,
                                       neginf=MIN_GAMMA_MULTIPLIER)
            multiplier = np.clip(multiplier, MIN_GAMMA_MULTIPLIER, MAX_GAMMA_MULTIPLIER)
        lam = np.clip(mean * multiplier, 0.0, MAX_MEAN_ATTEMPTS)
        attempts_rng = np.random.default_rng(_derive_seed(seed, shot, "attempts"))
        attempt_draws = attempts_rng.poisson(lam).astype(np.int64)
        attempt_draws = np.clip(attempt_draws, 0, MAX_SIMULATED_ATTEMPTS)
        shot_probs = _clip_prob(probs_arr[:, index])
        if math.isinf(concentration):
            conversion_probability = shot_probs
        else:
            bounded_conc = float(np.clip(concentration, MIN_DISPERSION_PARAM, 1.0e9))
            beta_rng = np.random.default_rng(
                _derive_seed(seed, shot, "conversion_probability"))
            alpha = np.maximum(shot_probs * bounded_conc, MIN_DISPERSION_PARAM)
            beta = np.maximum((1.0 - shot_probs) * bounded_conc, MIN_DISPERSION_PARAM)
            conversion_probability = beta_rng.beta(alpha, beta, size=n)
            conversion_probability = np.clip(conversion_probability, MIN_PROB, MAX_PROB)
        makes_rng = np.random.default_rng(_derive_seed(seed, shot, "makes"))
        make_draws = makes_rng.binomial(attempt_draws, conversion_probability)
        make_draws = np.clip(make_draws.astype(np.int64), 0, attempt_draws)
        attempts[shot] = attempt_draws
        makes[shot] = make_draws
    fg2a = attempts["fg2"]
    fg3a = attempts["fg3"]
    fta = attempts["ft"]
    fg2m = makes["fg2"]
    fg3m = makes["fg3"]
    ftm = makes["ft"]
    fgm = fg2m + fg3m
    fga = fg2a + fg3a
    pts = 2 * fg2m + 3 * fg3m + ftm
    zeros = np.zeros(n, dtype=np.int64)
    fields = {
        "pts": pts.astype(np.int64),
        "fgm": fgm.astype(np.int64),
        "fga": fga.astype(np.int64),
        "fg3m": fg3m.astype(np.int64),
        "fg3a": fg3a.astype(np.int64),
        "ftm": ftm.astype(np.int64),
        "fta": fta.astype(np.int64),
        "oreb": zeros.copy(), "dreb": zeros.copy(), "ast": zeros.copy(),
        "stl": zeros.copy(), "blk": zeros.copy(), "tov": zeros.copy(),
        "pf": zeros.copy(), "tf": zeros.copy(), "ff": zeros.copy(),
    }
    # Guarantee the exact arithmetic identities before returning.
    resolved = mr.resolve_component_fields(fields)
    return {
        "fields": resolved["fields"],
        "drawCount": n,
        "minutes": minutes.copy(),
        "shotTypes": {
            shot: {
                "attempts": attempts[shot].copy(),
                "makes": makes[shot].copy(),
                "gammaShape": selected_gamma[shot],
                "betaConcentration": selected_beta[shot],
            }
            for shot in SHOT_TYPES
        },
    }


def score_box_fields(fields, scoring_weights, *, minutes=None):
    """Score coherent box arrays through the central minute-aware contract.

    Integer-cent non-minute rules keep the exact vectorized fast path and
    minute-weighted or non-cent rules score each draw with its own aligned
    floating-point minutes.  Missing minutes for a minute rule raise a typed
    ``ScoringLineError``; fractional minutes never enter integer counts.
    """
    values = sl.score_box_arrays(
        fields, dict(scoring_weights), minutes=minutes,
        context="shooting box fields")
    return [float(value) for value in np.asarray(values, dtype=float)]


# ---------------------------------------------------------------------------
# A09a exposure seam (shared sampled minutes only; never samples minutes)
_EXPOSURE_IDENTITY_FIELDS = ("caseId", "outcomeId", "playerId", "gameId", "origin")


def _exposure_identity_matches(payload, case):
    """Strict case-scoped exposure identity matching (repeated lead origins).

    ``outcomeId`` is shared by repeated lead origins, so a payload carrying a
    nonempty ``caseId`` must match the case's ``caseId``; an outcome-only
    payload is accepted only when it carries no conflicting ``caseId``.
    """
    if not isinstance(payload, dict):
        return False
    payload_case = payload.get("caseId")
    payload_outcome = payload.get("outcomeId")
    case_case = case.get("caseId")
    case_outcome = case.get("outcomeId")
    if payload_case not in (None, ""):
        if case_case not in (None, "") and str(payload_case) != str(case_case):
            return False
        return True
    if payload_outcome not in (None, "") and case_outcome not in (None, ""):
        return str(payload_outcome) == str(case_outcome)
    return True


def _exposure_candidate_for_case(candidate, case):
    """Pick the exposure fixture/draw payload matching ``case`` from metadata."""
    if callable(candidate):
        candidate = candidate(case)
    if isinstance(candidate, (list, tuple)):
        for item in candidate:
            found = _exposure_candidate_for_case(item, case)
            if found is not None:
                return found
        return None
    if not isinstance(candidate, dict):
        return None
    container_keys = ("byCaseId", "cases", "exposures", "scenarios",
                      "a09aExposures", "exposuresByCaseId")
    has_container = any(isinstance(candidate.get(key), (dict, list, tuple))
                        for key in container_keys)
    if candidate.get("contractVersion") == mr.EXPOSURE_CONTRACT_VERSION \
            and not has_container \
            and ("gameMinutes" in candidate or "minutesDraws" in candidate):
        return candidate if _exposure_identity_matches(candidate, case) else None
    case_id = case.get("caseId")
    outcome_id = case.get("outcomeId")
    # Single fixture wrapper (not an A09a package).
    if isinstance(candidate.get("exposure"), dict) and not has_container:
        inner = candidate["exposure"]
        if (inner.get("contractVersion") == mr.EXPOSURE_CONTRACT_VERSION
                or "gameMinutes" in inner or "minutesDraws" in inner):
            return inner if _exposure_identity_matches(inner, case) else None
    # A09b/A09a exposure draw payload for one case.
    if any(key in candidate for key in ("minutesDraws", "gameMinutes")):
        return candidate if _exposure_identity_matches(candidate, case) else None
    for key in ("byCaseId", "cases", "exposures", "scenarios",
                "a09aExposures", "exposuresByCaseId"):
        nested = candidate.get(key)
        if isinstance(nested, dict):
            if case_id is not None and nested.get(case_id) is not None:
                found = _exposure_candidate_for_case(nested.get(case_id), case)
                if found is not None:
                    return found
            if outcome_id is not None and nested.get(outcome_id) is not None:
                found = _exposure_candidate_for_case(nested.get(outcome_id), case)
                if found is not None:
                    return found
            if not has_container or key not in container_keys[:5]:
                for value in nested.values():
                    found = _exposure_candidate_for_case(value, case)
                    if found is not None:
                        return found
        elif isinstance(nested, (list, tuple)):
            for item in nested:
                if not isinstance(item, dict):
                    continue
                identity = (item.get("caseIdentity")
                            if isinstance(item.get("caseIdentity"), dict) else {})
                if identity:
                    if not _exposure_identity_matches(identity, case):
                        continue
                inner = item.get("exposure") if isinstance(
                    item.get("exposure"), dict) else item
                if not _exposure_identity_matches(inner, case):
                    continue
                found = _exposure_candidate_for_case(inner, case)
                if found is not None:
                    return found
    for ident in (case_id, outcome_id):
        if ident is not None and isinstance(candidate.get(ident), dict):
            found = _exposure_candidate_for_case(candidate.get(ident), case)
            if found is not None:
                return found
    return None


def load_a09a_exposure_package(path):
    """Load an A09a shared exposure fixture/package from JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("A09a exposure package must be a JSON object")
    return payload


def _physical_exposure_report(exposure, *, expected_identity=None,
                              expected_draw_count=None):
    # Import lazily: ordinary/default forecasting paths never import this
    # module, and the shooting head keeps its dependency footprint small.
    from . import ml_minutes as mm
    return mm.validate_minutes_exposure(
        exposure, expected_identity=expected_identity,
        expected_draw_count=expected_draw_count)


def normalize_a09a_exposure(case, exposure, *, expected_draw_count=None,
                            seed=None, require_physical=True,
                            context="A09a exposure"):
    """Normalize and validate an A09a exposure fixture/draw payload.

    Accepts the shared ``shared-exposure-1`` fixture produced by A09a (or a
    wrapper/envelope carrying it) and a compact A09a draw payload with
    ``minutesDraws``/``gameMinutes`` plus regulation/overtime arrays.  Never
    generates, resamples or replaces minute values.  Missing physical split
    fields are only derived deterministically when every draw is at or below
    the 48-minute regulation limit; above-48 draws without explicit overtime
    support are rejected rather than invented.
    """
    if not isinstance(case, dict):
        raise ValueError(f"{context}: case must be a mapping")
    if isinstance(exposure, dict) and "exposure" in exposure \
            and "contractVersion" not in exposure \
            and not any(key in exposure for key in
                        ("byCaseId", "cases", "exposures", "scenarios")):
        exposure = exposure["exposure"]
    if not isinstance(exposure, dict):
        raise ValueError(f"{context}: exposure payload must be a mapping")
    identity = {
        field: case.get(field) for field in _EXPOSURE_IDENTITY_FIELDS
        if case.get(field) not in (None, "")
    }
    derived_split = False
    derivation_note = None
    if exposure.get("contractVersion") == mr.EXPOSURE_CONTRACT_VERSION:
        fixture = copy.deepcopy(exposure)
        if seed is not None and fixture.get("seed") not in (None, "") \
                and int(fixture.get("seed")) != int(seed):
            # A prediction seed may differ from the exposure seed (existing
            # candidate contract); only a supplied expected exposure seed is
            # checked by direct callers.
            pass
        source_kind = "shared_exposure_fixture"
    else:
        raw_minutes = exposure.get("minutesDraws")
        if raw_minutes is None:
            raw_minutes = exposure.get("gameMinutes")
        if raw_minutes is None:
            raise ValueError(
                f"{context}: draw payload requires minutesDraws or gameMinutes")
        if not isinstance(raw_minutes, (list, tuple)):
            try:
                raw_minutes = np.asarray(raw_minutes, dtype=float).tolist()
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{context}: minutesDraws must be an array") from error
        n = len(raw_minutes)
        if n <= 0:
            raise ValueError(f"{context}: minutesDraws must be nonempty")
        if exposure.get("drawCount") not in (None, ""):
            if bool(isinstance(exposure.get("drawCount"), bool)) or \
                    int(exposure.get("drawCount")) != n:
                raise ValueError(
                    f"{context}: drawCount disagrees with minutesDraws length")
        fixture_identity = {}
        for field in _EXPOSURE_IDENTITY_FIELDS:
            supplied = exposure.get(field)
            case_value = case.get(field)
            if supplied not in (None, ""):
                if case_value not in (None, "") and str(supplied) != str(case_value):
                    raise ValueError(
                        f"{context}: exposure identity mismatch for {field}")
                fixture_identity[field] = str(supplied)
            elif case_value not in (None, ""):
                fixture_identity[field] = str(case_value)
            else:
                raise ValueError(
                    f"{context}: exposure payload missing identity field {field}")
        regulation = exposure.get("regulationMinutes")
        overtime = exposure.get("overtimeMinutes")
        if regulation is None and overtime is None:
            game_values = np.asarray(raw_minutes, dtype=float)
            if not np.all(np.isfinite(game_values)) or np.any(game_values <= 0):
                raise ValueError(
                    f"{context}: minutesDraws must be positive finite minutes")
            if np.any(game_values > sl.REGULATION_MAX_MINUTES + 1e-6):
                raise ValueError(
                    f"{context}: minutesDraws exceed 48 without explicit "
                    "regulation/overtime support; refusing to invent overtime")
            regulation = [float(value) for value in raw_minutes]
            overtime = [0.0] * n
            derived_split = True
            derivation_note = (
                "minutesDraws within 48-minute regulation bound; "
                "regulationMinutes=minutesDraws, overtimeMinutes=0")
        elif regulation is None or overtime is None:
            raise ValueError(
                f"{context}: both regulationMinutes and overtimeMinutes are "
                "required when either is supplied")
        else:
            if not isinstance(regulation, (list, tuple)):
                regulation = np.asarray(regulation, dtype=float).tolist()
            if not isinstance(overtime, (list, tuple)):
                overtime = np.asarray(overtime, dtype=float).tolist()
            if len(regulation) != n or len(overtime) != n:
                raise ValueError(
                    f"{context}: regulationMinutes/overtimeMinutes must align "
                    "with minutesDraws")
        scenario_ids = exposure.get("scenarioIds")
        if scenario_ids is None:
            scenario_ids = [
                f"{fixture_identity['caseId']}::draw::{index:04d}"
                for index in range(n)]
            scenario_source = "deterministic_case_draw_pattern"
        else:
            scenario_source = "supplied"
        fallback_flags = exposure.get("fallbackFlags")
        if fallback_flags is None:
            fallback_flags = [False] * n
        source_flags = exposure.get("sourceFlags")
        if source_flags is None:
            source_flags = ["a09a_shared_exposure_draws"] * n
        exposure_seed = exposure.get("seed")
        if exposure_seed in (None, ""):
            exposure_seed = case.get("seed", 0)
        rng_info = exposure.get("rng")
        if not isinstance(rng_info, dict):
            rng_info = {
                "algorithm": "provided_by_a09a_exposure",
                "seed": int(exposure_seed),
                "stream": "a09a-exposure-draws",
                "deterministic": True,
            }
        provenance = exposure.get("provenance")
        if not isinstance(provenance, dict):
            provenance = {}
        provenance = dict(provenance)
        provenance.setdefault("source", "a09a_exposure_draws")
        provenance["a09aSeamVersion"] = A09A_EXPOSURE_SEAM_VERSION
        provenance["derivedPhysicalSplit"] = bool(derived_split)
        if derivation_note:
            provenance["physicalSplitDerivation"] = derivation_note
        provenance.setdefault("scenarioIdSource", scenario_source)
        fixture = {
            "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
            "fixtureVersion": str(
                exposure.get("fixtureVersion") or "a09a-exposure-draws-1"),
            **fixture_identity,
            "seed": int(exposure_seed),
            "drawCount": int(n),
            "gameMinutes": [float(value) for value in raw_minutes],
            "regulationMinutes": [float(value) for value in regulation],
            "overtimeMinutes": [float(value) for value in overtime],
            "scenarioIds": list(scenario_ids),
            "fallbackFlags": list(fallback_flags),
            "sourceFlags": list(source_flags),
            "periodProfiles": exposure.get("periodProfiles"),
            "rng": rng_info,
            "provenance": provenance,
        }
        source_kind = "a09a_exposure_draws"
    if require_physical:
        report = _physical_exposure_report(
            fixture, expected_identity=identity or None,
            expected_draw_count=expected_draw_count)
    else:
        report = mr.validate_exposure_fixture(
            fixture, expected_identity=identity or None,
            expected_draw_count=expected_draw_count)
    if expected_draw_count is not None and \
            int(fixture.get("drawCount", 0)) != int(expected_draw_count):
        raise ValueError(f"{context}: drawCount mismatch")
    report = dict(report)
    report.update({
        "seamVersion": A09A_EXPOSURE_SEAM_VERSION,
        "sourceKind": source_kind,
        "derivedPhysicalSplit": bool(derived_split),
        "fixtureVersion": fixture.get("fixtureVersion"),
        "scenarioIdsSha256": mr.canonical_sha256(list(fixture["scenarioIds"])),
        "minutesDrawsSha256": mr.canonical_sha256(
            [float(value) for value in fixture["gameMinutes"]]),
        "fallbackDrawCount": int(sum(bool(item) for item in
                                     fixture.get("fallbackFlags", []))),
    })
    return fixture, report


def resolve_a09a_exposure(case, *, exposure=None, exposure_package=None,
                          draw_count=None, seed=None, require_physical=True,
                          context="A09a exposure"):
    """Resolve one case's A09a exposure fixture/draws and validate it."""
    candidates = [exposure_package, exposure]
    resolved = None
    for candidate in candidates:
        if candidate is None:
            continue
        resolved = _exposure_candidate_for_case(candidate, case)
        if resolved is not None:
            break
    if resolved is None:
        raise ValueError(
            f"{context}: no A09a exposure fixture/draws supplied for case "
            f"{case.get('caseId')}")
    fixture, report = normalize_a09a_exposure(
        case, resolved, expected_draw_count=draw_count, seed=seed,
        require_physical=require_physical, context=context)
    return {"exposure": fixture, "report": report}


# ---------------------------------------------------------------------------
# Candidate interface and artifact persistence
class ShootingHeads:
    """Experimental boosted shooting volume/conversion candidate."""

    candidateId = CANDIDATE_ID
    candidateVersion = CANDIDATE_VERSION
    shootingVersion = SHOOTING_VERSION
    outputKind = "rescoreable_box"

    def __init__(self, *, feature_columns=None, hgb_params=None,
                 attempt_hgb_params=None, conversion_hgb_params=None,
                 gamma_shapes=None, beta_concentrations=None,
                 gamma_by_role=None, beta_by_role=None,
                 exposure_resolver=None, default_exposure=None,
                 source_versions=None, training_cutoff=None,
                 scoring_weights=None, dispersion_tuning=None,
                 fold=None, fold_window=None, fold_artifact=None,
                 oof_calibration=None, tuning_metadata=None,
                 evidence_kind=None, synthetic_only=False,
                 not_real_evidence=False, training_metadata=None):
        self.feature_columns = _validate_feature_columns(
            feature_columns or mf.FEATURE_COLUMNS)
        base_attempt = hgb_params
        base_conversion = hgb_params
        if isinstance(hgb_params, dict) and (
                "attempt" in hgb_params or "conversion" in hgb_params):
            base_attempt = hgb_params.get("attempt")
            base_conversion = hgb_params.get("conversion")
        self.attempt_hgb_params = _complete_hgb_params(
            attempt_hgb_params if attempt_hgb_params is not None else base_attempt)
        self.conversion_hgb_params = _complete_hgb_params(
            conversion_hgb_params if conversion_hgb_params is not None
            else base_conversion)
        self.hgb_params = dict(self.attempt_hgb_params)
        self.gamma_shapes = {
            shot: _decode_dispersion_value(
                (gamma_shapes or {}).get(shot, DEFAULT_GAMMA_SHAPE))
            for shot in SHOT_TYPES
        }
        self.beta_concentrations = {
            shot: _decode_dispersion_value(
                (beta_concentrations or {}).get(shot, DEFAULT_BETA_CONCENTRATION))
            for shot in SHOT_TYPES
        }
        self.gamma_by_role = _decode_role_map(gamma_by_role or {})
        self.beta_by_role = _decode_role_map(beta_by_role or {})
        self.exposure_resolver = exposure_resolver
        self.default_exposure = default_exposure
        self.source_versions = dict(source_versions or {})
        self.candidateVersion = CANDIDATE_VERSION
        self.shootingVersion = SHOOTING_VERSION
        self.training_cutoff = training_cutoff
        self.fit_manifest = None
        self._fit_execution_timestamp = None
        self._artifact_available_at = None
        self.scoring_weights = dict(scoring_weights) if scoring_weights else None
        self.dispersion_tuning = dict(dispersion_tuning or {})
        self.attempt_heads = {
            shot: {
                "shotType": shot, "model": None, "fallback": True,
                "reason": "not_fitted",
                "featureFallbackRate": float(STATIC_ATTEMPT_FALLBACK_RATE[shot]),
            }
            for shot in SHOT_TYPES
        }
        self.conversion_heads = {
            shot: {
                "shotType": shot, "model": None, "fallback": True,
                "reason": "not_fitted",
                "pooledProbability": float(BETA_PRIOR_ALPHA[shot] / BETA_PRIOR_TOTAL),
            }
            for shot in SHOT_TYPES
        }
        self.pooled_rates = {shot: float(STATIC_ATTEMPT_FALLBACK_RATE[shot])
                             for shot in SHOT_TYPES}
        self.pooled_conversions = {
            shot: float(BETA_PRIOR_ALPHA[shot] / BETA_PRIOR_TOTAL)
            for shot in SHOT_TYPES
        }
        self.pooled_conversion_prior = dict(self.pooled_conversions)
        self.training_diagnostics = {}
        self.fitted = False
        self.fold = int(fold) if fold is not None else None
        self.fold_window = dict(fold_window) if isinstance(fold_window, dict) else None
        if self.fold is not None:
            if self.fold_window is None:
                spec = next((dict(item) for item in mf.ROLLING_FOLDS
                             if int(item.get("fold", -1)) == self.fold), None)
                if spec is not None:
                    self.fold_window = {
                        key: str(spec[key])[:10]
                        for key in ("trainEnd", "validationStart", "validationEnd")}
            self.fold_window.setdefault("fold", self.fold)
        self.fold_spec = None
        if self.fold_window and all(self.fold_window.get(key)
                                    for key in ("trainEnd", "validationStart",
                                                "validationEnd")):
            self.fold_spec = {
                "fold": int(self.fold if self.fold is not None
                            else self.fold_window.get("fold", 0)),
                "trainEnd": str(self.fold_window["trainEnd"])[:10],
                "validationStart": str(self.fold_window["validationStart"])[:10],
                "validationEnd": str(self.fold_window["validationEnd"])[:10],
            }
        self.fold_artifact = bool(fold_artifact) if fold_artifact is not None \
            else bool(self.fold is not None)
        self.oof_calibration = dict(oof_calibration or {})
        self.tuning_metadata = dict(tuning_metadata or {})
        self.evidence_kind = str(evidence_kind or DEFAULT_EVIDENCE_KIND)
        self.synthetic_only = bool(synthetic_only)
        self.not_real_evidence = bool(not_real_evidence)
        self.training_metadata = dict(training_metadata or {})

    def _fit_observations(self, obs, *, scoring_weights=None,
                          training_cutoff=None, fit_manifest=None,
                          model_version=None, calibration_version=None,
                          preprocessing_version=None,
                          execution_timestamp=None):
        columns = _validate_feature_columns(obs.get("feature_columns")
                                            or self.feature_columns)
        self.feature_columns = columns
        pooled = _pooled_stats_from_obs(obs)
        self.pooled_rates = pooled["pooledRates"]
        self.pooled_conversions = pooled["pooledConversions"]
        self.pooled_conversion_prior = pooled["pooledConversionPrior"]
        attempt_heads = {}
        conversion_heads = {}
        for index, shot in enumerate(SHOT_TYPES):
            attempt_heads[shot] = fit_attempt_head(
                obs["X"], obs["attempts"][:, index], obs["minutes"],
                obs["weights"], shot, feature_columns=columns,
                params=self.attempt_hgb_params)
            conversion_heads[shot] = fit_conversion_head(
                obs["X"], obs["makes"][:, index], obs["attempts"][:, index],
                obs["weights"], shot, feature_columns=columns,
                params=self.conversion_hgb_params)
        self.attempt_heads = attempt_heads
        self.conversion_heads = conversion_heads
        self.training_diagnostics = _json_safe(obs.get("diagnostics") or {})
        if scoring_weights is not None:
            self.scoring_weights = dict(scoring_weights)
        if training_cutoff in (None, "") or replay.is_placeholder_cutoff(training_cutoff):
            raise ValueError(
                "shooting fit requires a resolvable non-placeholder training_cutoff")
        try:
            cutoff_res = replay.resolve_cutoff(
                training_cutoff, label="shooting training_cutoff")
        except ValueError as error:
            raise ValueError(str(error)) from error
        latest_included = cutoff_res["latestIncludedDate"]
        for day in obs.get("dates") or []:
            day_iso = str(day)[:10]
            if day_iso and day_iso > latest_included:
                raise ValueError(
                    f"training observation targetDate {day_iso} exceeds "
                    f"training_cutoff {cutoff_res['value']}")
        self.training_cutoff = cutoff_res["value"]
        self._fit_execution_timestamp = (
            execution_timestamp or datetime.now(timezone.utc).isoformat())
        self._artifact_available_at = None
        outcome_ids = sorted({str(item) for item in (obs.get("outcome_ids") or [])})
        dates = sorted({str(item)[:10] for item in (obs.get("dates") or [])
                        if str(item)[:10]})
        if fit_manifest is not None:
            validated = replay.validate_fit_manifest(
                fit_manifest, context="shooting fold fit manifest")
            if validated["fitInformationCutoff"] != cutoff_res["value"]:
                raise ValueError(
                    "shooting fold fit manifest cutoff disagrees with "
                    "training_cutoff")
            self.fit_manifest = copy.deepcopy(validated)
            self._fit_execution_timestamp = validated["executionTimestamp"]
            self.training_cutoff = validated["fitInformationCutoff"]
        else:
            try:
                self.fit_manifest = mr.make_consumer_fit_manifest(
                    model_version=model_version or self.candidateVersion,
                    training_cutoff=cutoff_res["value"],
                    training_outcome_ids=outcome_ids,
                    training_outcome_date_range=(
                        {"from": dates[0], "to": dates[-1]} if dates else None),
                    feature_version=mf.FEATURE_VERSION,
                    preprocessing_version=(
                        preprocessing_version
                        or "shooting_heads_preprocessing_1"),
                    calibration_version=calibration_version or "none",
                    execution_timestamp=self._fit_execution_timestamp,
                    context="shooting fit")
            except mr.ConsumerEvidenceError as error:
                raise ValueError(str(error)) from error
        versions = dict(self.source_versions)
        versions.setdefault("featureVersion", mf.FEATURE_VERSION)
        versions["shootingVersion"] = self.shootingVersion
        versions["candidateVersion"] = self.candidateVersion
        versions["featureColumnsSha256"] = mr.canonical_sha256(list(columns))
        self.source_versions = versions
        self.fitted = True
        return self

    def fit(self, training_cases, training_outcomes, *, case_weights=None,
            feature_columns=None, scoring_weights=None, training_cutoff=None,
            feature_matrix=None, feature_row_indices=None):
        if training_cutoff in (None, "") or replay.is_placeholder_cutoff(training_cutoff):
            raise ValueError(
                "shooting fit requires a resolvable non-placeholder training_cutoff")
        cutoff_res = replay.resolve_cutoff(
            training_cutoff, label="shooting training_cutoff")
        latest_included = cutoff_res["latestIncludedDate"]
        for case in training_cases or ():
            day = str(case.get("targetDate", ""))[:10]
            if day and day > latest_included:
                raise ValueError(
                    f"training case targetDate {day} exceeds training_cutoff "
                    f"{cutoff_res['value']}")
        training_ids = {str(case.get("outcomeId")) for case in training_cases or ()}
        if isinstance(training_outcomes, dict):
            matched_outcomes = [training_outcomes[key]
                                for key in training_ids
                                if key in training_outcomes]
        else:
            matched_outcomes = list(training_outcomes or ())
        for outcome in matched_outcomes:
            day = str(outcome.get("targetDate", ""))[:10]
            if day and day > latest_included:
                raise ValueError(
                    f"training outcome targetDate {day} exceeds training_cutoff "
                    f"{cutoff_res['value']}")
        columns = _validate_feature_columns(feature_columns or self.feature_columns)
        obs = build_shooting_observations(
            training_cases, training_outcomes, feature_columns=columns,
            feature_matrix=feature_matrix, feature_row_indices=feature_row_indices,
            case_weights=case_weights)
        return self._fit_observations(
            obs, scoring_weights=scoring_weights, training_cutoff=training_cutoff)

    def predict_rates(self, X, *, roles=None):
        if not self.fitted:
            raise RuntimeError("ShootingHeads must be fitted or loaded before predict_rates")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError("X must be two-dimensional")
        if X.shape[1] != len(self.feature_columns):
            raise ValueError("X feature width does not match candidate feature_columns")
        prediction = predict_head_rates(
            self.attempt_heads, self.conversion_heads, X, self.feature_columns)
        if roles is not None:
            role_array = list(roles)
            if len(role_array) != X.shape[0]:
                raise ValueError("roles must align with X rows")
            prediction["roleSelectedGammaShapes"] = []
            prediction["roleSelectedBetaConcentrations"] = []
            for role in role_array:
                role_name = str(role)
                prediction["roleSelectedGammaShapes"].append({
                    shot: self.gamma_by_role.get(shot, {}).get(
                        role_name, self.gamma_shapes[shot])
                    for shot in SHOT_TYPES})
                prediction["roleSelectedBetaConcentrations"].append({
                    shot: self.beta_by_role.get(shot, {}).get(
                        role_name, self.beta_concentrations[shot])
                    for shot in SHOT_TYPES})
        return prediction

    def _single_case_matrix(self, case):
        expected = len(mf.FEATURE_COLUMNS)
        vector = case.get("features")
        if vector is None or len(vector) != expected:
            raise ValueError("case must contain a complete 283-value pregame feature vector")
        matrix = np.asarray([vector], dtype=np.float32)
        indices = _feature_indices(self.feature_columns)
        return np.ascontiguousarray(matrix[:, indices], dtype=np.float32)

    def _resolve_exposure(self, case, draw_count, metadata):
        candidates = []
        if isinstance(metadata, dict):
            for key in ("exposure", "exposures", "caseExposures",
                        "a09aExposure", "a09aExposures",
                        "a09aExposurePackage", "exposureFixture",
                        "exposurePackage", "exposureDraws"):
                if metadata.get(key) is not None:
                    candidates.append(metadata[key])
            for key in ("exposureProvider", "exposureResolver"):
                provider = metadata.get(key)
                if provider is not None:
                    candidates.append(provider(case) if callable(provider) else provider)
        if self.exposure_resolver is not None:
            candidates.append(self.exposure_resolver(case)
                              if callable(self.exposure_resolver)
                              else self.exposure_resolver)
        if self.default_exposure is not None:
            candidates.append(self.default_exposure)
        resolved = None
        for candidate in candidates:
            resolved = _exposure_candidate_for_case(candidate, case)
            if resolved is not None:
                break
        if resolved is None:
            raise ValueError(
                "shooting heads require a shared exposure fixture for case "
                f"{case.get('caseId')}; none was supplied")
        exposure, report = normalize_a09a_exposure(
            case, resolved, expected_draw_count=draw_count,
            context="shooting prediction exposure")
        return exposure, report

    def _validate_prediction_evidence(self, case):
        if not self.fitted or not isinstance(self.fit_manifest, dict):
            raise mr.ConsumerEvidenceError(
                "missing_fit_evidence",
                f"{self.candidateId}: shooting prediction requires fitted "
                "point-in-time fit evidence")
        if self.training_cutoff in (None, ""):
            raise mr.ConsumerEvidenceError(
                "missing_cutoff",
                f"{self.candidateId}: shooting prediction requires trainingCutoff")
        evaluated_ids = ([str(case["outcomeId"])]
                         if case.get("outcomeId") not in (None, "") else None)
        fold = case.get("foldInfo", case.get("fold"))
        if self.fold_spec is not None:
            if isinstance(fold, dict):
                case_fold = fold.get("fold")
                if case_fold not in (None, "") and \
                        int(case_fold) != int(self.fold_spec["fold"]):
                    raise mr.ConsumerEvidenceError(
                        "fold_violation",
                        f"{self.candidateId}: case fold {case_fold!r} disagrees "
                        f"with fold artifact fold {self.fold_spec['fold']}")
            elif fold not in (None, ""):
                try:
                    if int(fold) != int(self.fold_spec["fold"]):
                        raise mr.ConsumerEvidenceError(
                            "fold_violation",
                            f"{self.candidateId}: case fold {fold!r} disagrees "
                            f"with fold artifact fold {self.fold_spec['fold']}")
                except (TypeError, ValueError) as error:
                    if isinstance(error, mr.ConsumerEvidenceError):
                        raise
                    raise mr.ConsumerEvidenceError(
                        "fold_violation",
                        f"{self.candidateId}: invalid case fold {fold!r}") from error
            if fold in (None, ""):
                fold = self.fold_spec
        return mr.validate_consumer_evidence(
            origin=case.get("origin"),
            training_cutoff=self.training_cutoff,
            fit_manifest=self.fit_manifest,
            evaluated_outcome_ids=evaluated_ids,
            artifact_available_at=self._artifact_available_at,
            target_date=case.get("targetDate"),
            fold=fold,
            evaluation_start=case.get("evaluationStart"),
            context=f"{self.candidateId} prediction")

    def _excluded_output(self, case, draw_count, seed, error, scoring_weights):
        if not isinstance(error, mr.ConsumerEvidenceError):
            error = mr.ConsumerEvidenceError(
                mr.classify_consumer_evidence_error(error), str(error))
        extra = {
            "outputKind": self.outputKind,
            "diagnostics": {
                "reason": error.reason, "excluded": True,
                "noDrawsEmitted": True, "trainingCutoff": self.training_cutoff,
            },
        }
        if isinstance(self.fit_manifest, dict):
            extra["fitManifest"] = copy.deepcopy(self.fit_manifest)
        if self._artifact_available_at not in (None, ""):
            extra["artifactAvailableAt"] = self._artifact_available_at
        return mr.make_model_excluded_output(
            self, case, error=error, scoring_weights=scoring_weights,
            seed=seed, training_cutoff=self.training_cutoff,
            source_versions=dict(self.source_versions or {
                "shootingVersion": SHOOTING_VERSION,
                "featureVersion": mf.FEATURE_VERSION,
            }), extra=extra)

    def _override_output(self, case, draw_count, seed, scoring_weights):
        n = int(draw_count)
        zeros = [0] * n
        fields = {field: list(zeros) for field in model_module.COUNTS}
        scoring_version = model_module.scoring_version(scoring_weights)
        reason = "official_status_override"
        provenance = {
            "source": "shooting_candidate_status_override",
            "version": self.candidateVersion,
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "rule": "existing_out_or_doubtful_zero",
            "overrideRule": "existing_out_or_doubtful_zero_rule",
            "reason": reason,
            "usableDrawCount": n,
            "scoringIdentity": mpc.scoring_identity(scoring_version, scoring_weights),
            "boxLinePolicy": "coherent_all_zero_official_override_box_lines",
            "note": "official Doubtful/Out zero line outside played-game simulator",
        }
        output = {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "league": case.get("league") or "unknown",
            "scoringVersion": scoring_version,
            "featureVersion": case["featureVersion"],
            "caseId": case.get("caseId"),
            "outcomeId": case.get("outcomeId"),
            "targetDate": case.get("targetDate"),
            "origin": case["origin"], "gameId": case["gameId"],
            "playerId": case["playerId"],
            "outputKind": self.outputKind,
            "forecastBasis": "official_status_zero",
            "coverage": {
                "status": "usable", "reason": reason,
                "overrideApplied": True,
                "normalizedStatus": mpc.STATUS_OFFICIAL_ZERO,
                "usableDrawCount": n,
                "rule": "existing_out_or_doubtful_zero",
            },
            "trainingCutoff": self.training_cutoff or "unspecified",
            "sourceVersions": dict(self.source_versions or {
                "shootingVersion": self.shootingVersion,
                "featureVersion": case["featureVersion"],
            }),
            "seed": int(seed),
            "scenarioIds": [f"{case['caseId']}::override::{i:04d}" for i in range(n)],
            "minutesDraws": [0.0] * n,
            "boxScoreDraws": fields,
            "scoreDraws": [0.0] * n,
            "fallback": False,
            "overrideApplied": True,
            "provenance": provenance,
        }
        output.update(mpc.official_zero_outcome_fields(
            scoring_version=scoring_version, scoring_weights=scoring_weights,
            draw_count=n, reason=reason, provenance=provenance))
        return output

    def predict(self, case, draw_count=320, seed=None, scoring_weights=None,
                metadata=None):
        n = int(draw_count)
        if n <= 0:
            raise ValueError("draw_count must be positive")
        if seed is None:
            seed = int(case.get("seed", 0) or 0)
        seed = int(seed)
        if scoring_weights is None:
            workspace = case.get("scoringWeights") or self.scoring_weights \
                or mr.PRIMARY_WEIGHTS
            scoring_weights = dict(workspace)
        else:
            scoring_weights = dict(scoring_weights)
        if _is_status_override_case(case):
            return self._override_output(case, n, seed, scoring_weights)
        try:
            evidence = self._validate_prediction_evidence(case)
        except mr.ConsumerEvidenceError as error:
            return self._excluded_output(case, n, seed, error, scoring_weights)
        if not self.fitted:
            raise RuntimeError("ShootingHeads must be fitted or loaded before predict")
        exposure, exposure_seam_report = self._resolve_exposure(case, n, metadata)
        exposure_minutes = sl.validate_minutes_array(
            exposure["gameMinutes"], label="exposure gameMinutes",
            length=n, allow_zero=True)
        X = self._single_case_matrix(case)
        role = _default_role(case)
        prediction = predict_head_rates(
            self.attempt_heads, self.conversion_heads, X, self.feature_columns)
        rates = prediction["rates"][0]
        probabilities = prediction["probabilities"][0]
        fallbacks = prediction["fallbacks"]
        gamma_shapes = {
            shot: self.gamma_by_role.get(shot, {}).get(role, self.gamma_shapes[shot])
            for shot in SHOT_TYPES
        }
        beta_concentrations = {
            shot: self.beta_by_role.get(shot, {}).get(role,
                                                       self.beta_concentrations[shot])
            for shot in SHOT_TYPES
        }
        simulation = simulate_shooting_draws(
            rates, probabilities, exposure, seed=seed,
            gamma_shapes=gamma_shapes, beta_concentrations=beta_concentrations,
            validate_exposure=False)
        fields = simulation["fields"]
        box_lists = {
            field: [int(value) for value in fields[field]]
            for field in model_module.COUNTS
        }
        mr.resolve_component_fields(box_lists)
        score_draws = score_box_fields(
            fields, scoring_weights, minutes=exposure_minutes)
        fallback_heads = []
        for shot in SHOT_TYPES:
            if fallbacks[shot]["attemptFallback"]:
                fallback_heads.append(f"{shot}_attempt:{fallbacks[shot]['attemptReason']}")
            if fallbacks[shot]["conversionFallback"]:
                fallback_heads.append(f"{shot}_conversion:{fallbacks[shot]['conversionReason']}")
        exposure_fallback = bool(any(
            bool(item) for item in (exposure.get("fallbackFlags") or ())))
        has_fallback = bool(fallback_heads or exposure_fallback)
        fallback_reason = ("head_fallback" if fallback_heads
                           else "exposure_fallback" if exposure_fallback
                           else "fitted_boosted_shooting_heads")
        scoring_version = model_module.scoring_version(scoring_weights)
        scoring_identity = mpc.scoring_identity(scoring_version, scoring_weights)
        coverage = {
            "status": "fallback" if has_fallback else "usable",
            "reason": fallback_reason,
            "fallbackHeads": fallback_heads,
            "headFallbacks": fallbacks,
            "exposureFallback": bool(exposure_fallback),
            "usableDrawCount": n,
            "scoringVersion": scoring_version,
            "scoringIdentity": scoring_identity,
            "boxLinePolicy": "coherent_whole_shooting_box_lines_with_aligned_minutes",
            "nonShootingFields": "explicit_zero_placeholders_owned_by_task_7",
            "exposureSeamVersion": A09A_EXPOSURE_SEAM_VERSION,
        }
        exposure_provenance = exposure.get("provenance")
        if not isinstance(exposure_provenance, dict):
            exposure_provenance = {}
        provenance = {
            "source": "boosted_shooting_heads",
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "shootingVersion": self.shootingVersion,
            "trainingCutoff": self.training_cutoff,
            "featureVersion": case.get("featureVersion"),
            "exposure": {
                "contractVersion": exposure.get("contractVersion"),
                "seed": int(exposure.get("seed", 0)),
                "drawCount": n,
                "scenarioIdsSha256": mr.canonical_sha256(list(exposure["scenarioIds"])),
                "provenance": exposure_provenance,
                "sourceFlags": sorted(set(str(x) for x in exposure.get("sourceFlags", [])))[:8],
                "fallbackDrawCount": int(sum(bool(x) for x in exposure.get("fallbackFlags", []))),
                "seamVersion": A09A_EXPOSURE_SEAM_VERSION,
                "sourceKind": exposure_seam_report.get("sourceKind"),
                "derivedPhysicalSplit": bool(
                    exposure_seam_report.get("derivedPhysicalSplit")),
                "physicalBoundsValid": bool(
                    exposure_seam_report.get("physicalBoundsValid", True)),
            },
            "minutesSource": "shared_exposure_gameMinutes_preserved_without_regeneration",
            "fold": _json_safe({
                "fold": self.fold,
                "window": self.fold_window,
                "foldArtifact": bool(self.fold_artifact),
                "foldArtifactVersion": (
                    FOLD_ARTIFACT_VERSION if self.fold_artifact else None),
                "oofCalibrationBasis": (
                    self.oof_calibration.get("basis")
                    if isinstance(self.oof_calibration, dict) else None),
            }) if self.fold_artifact else None,
            "headFallbacks": fallbacks,
            "fallbackHeads": fallback_heads,
            "role": role,
            "ratesPerMinute": {shot: float(rates[i])
                               for i, shot in enumerate(SHOT_TYPES)},
            "conversionProbabilities": {shot: float(probabilities[i])
                                        for i, shot in enumerate(SHOT_TYPES)},
            "gammaShapes": _encode_map(gamma_shapes),
            "betaConcentrations": _encode_map(beta_concentrations),
            "pooledRates": {shot: float(self.pooled_rates.get(shot, 0.0))
                            for shot in SHOT_TYPES},
            "pooledConversions": {shot: float(self.pooled_conversions.get(shot, 0.5))
                                  for shot in SHOT_TYPES},
            "nonShootingFieldsNote": (
                "shooting fields coherent; non-shooting fields are explicit zero "
                "placeholders for the shared component contract and are owned by "
                "the coherent box composer in task 7"),
            "deterministicStreams": {
                "version": STREAM_VERSION,
                "rule": "sha256(version|seed|shotType|stage) per shot/stage",
                "pointsIdentity": "pts = 2*fg2m + 3*fg3m + ftm = 2*fgm + fg3m + ftm",
            },
            "scoringIdentity": scoring_identity,
            "usableDrawCount": n,
            "boxLinePolicy": "coherent_whole_shooting_box_lines_with_aligned_minutes",
            "independentEvidence": True,
            "delegatedToReleased": False,
        }
        output = {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "league": case.get("league") or "unknown",
            "scoringVersion": scoring_version,
            "featureVersion": case["featureVersion"],
            "caseId": case.get("caseId"),
            "outcomeId": case.get("outcomeId"),
            "targetDate": case.get("targetDate"),
            "origin": case["origin"],
            "gameId": case["gameId"],
            "playerId": case["playerId"],
            "outputKind": self.outputKind,
            "forecastBasis": ("boosted_shooting_heads_fallback" if has_fallback
                              else "boosted_shooting_heads_distribution"),
            "coverage": coverage,
            "trainingCutoff": self.training_cutoff or "unspecified",
            "fitManifest": copy.deepcopy(evidence.get("fitManifest")),
            "sourceVersions": dict(self.source_versions),
            "seed": seed,
            "scenarioIds": list(exposure["scenarioIds"]),
            "minutesDraws": [float(value) for value in exposure["gameMinutes"]],
            "boxScoreDraws": box_lists,
            "scoreDraws": score_draws,
            "fallback": bool(has_fallback),
            "delegatedToReleased": False,
            "provenance": provenance,
        }
        fallback_meta = None
        if has_fallback:
            fallback_meta = mpc.build_fallback_metadata(
                source=self.candidateId, version=self.candidateVersion,
                reason=fallback_reason, usable_draw_count=n,
                scoring_version=scoring_version, scoring_weights=scoring_weights,
                delegated_to_released=False,
                extra={
                    "shootingVersion": self.shootingVersion,
                    "fallbackHeads": list(fallback_heads),
                    "headFallbacks": copy.deepcopy(fallbacks),
                    "exposureFallback": bool(exposure_fallback),
                    "boxLinePolicy": coverage["boxLinePolicy"],
                    "scoringIdentity": scoring_identity,
                })
            coverage["fallback"] = copy.deepcopy(fallback_meta)
            coverage["fallbackReason"] = fallback_reason
            coverage["fallbackSource"] = self.candidateId
            coverage["fallbackVersion"] = self.candidateVersion
            provenance["fallback"] = copy.deepcopy(fallback_meta)
            provenance["fallbackMetadata"] = copy.deepcopy(fallback_meta)
            provenance["fallbackReason"] = fallback_reason
            output["fallbackMetadata"] = copy.deepcopy(fallback_meta)
        output["predictionOutcome"] = mpc.build_prediction_outcome(
            output,
            status=mpc.STATUS_FALLBACK if has_fallback else mpc.STATUS_USABLE,
            reason=fallback_reason, fallback_metadata=fallback_meta,
            usable_draw_count=n, scoring_version=scoring_version,
            scoring_weights=scoring_weights, provenance=provenance)
        mpc.validate_prediction_outcome(
            output["predictionOutcome"], output=output, expected_draw_count=n)
        return output

    def save(self, path):
        return save_shooting_artifact(self, path)

    @classmethod
    def load(cls, path, **kwargs):
        return load_shooting_artifact(path, **kwargs)


def _public_head_metadata(head, shot, kind):
    public = {}
    for key, value in head.items():
        if key == "model":
            continue
        if key in ("params",):
            public[key] = _json_safe(value)
        elif key == "shotType":
            public[key] = shot
        else:
            public[key] = _json_safe(value)
    public["modelKey"] = f"{kind}_{shot}" if head.get("model") is not None else None
    return public


def _rolling_fold_spec(fold):
    try:
        number = int(fold)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid rolling fold: {fold!r}") from error
    spec = next((dict(item) for item in mf.ROLLING_FOLDS
                 if int(item.get("fold", -1)) == number), None)
    if spec is None:
        raise ValueError(f"unknown rolling fold: {fold!r}")
    return {
        "fold": number,
        "trainEnd": str(spec["trainEnd"])[:10],
        "validationStart": str(spec["validationStart"])[:10],
        "validationEnd": str(spec["validationEnd"])[:10],
    }


def _canonical_fold_window(fold, window=None):
    spec = _rolling_fold_spec(fold)
    if isinstance(window, dict):
        normalized = {
            "fold": int(fold),
            "trainEnd": str(window.get("trainEnd", spec["trainEnd"]))[:10],
            "validationStart": str(
                window.get("validationStart", spec["validationStart"]))[:10],
            "validationEnd": str(
                window.get("validationEnd", spec["validationEnd"]))[:10],
        }
    else:
        normalized = dict(spec)
    if normalized != spec:
        raise ValueError(
            f"fold {fold} window {normalized} disagrees with frozen rolling "
            f"fold specification {spec}")
    return normalized


def save_shooting_artifact(candidate, path):
    """Save fitted shooting heads through the shared hashed artifact contract.

    Legacy/current Part II task 5 artifacts keep their existing payload and
    model schema versions.  A09b fold-specific candidates write the separate
    ``a09b-shooting-fold-artifact-1`` payload with fold window, fit cutoff,
    training-label snapshot, earlier-OOF dispersion calibration, tuning and
    provenance metadata.  The shared manifest/payload files are produced by
    ``ml_replay.save_artifact``; the fitted estimator blob ``models.pkl`` is
    written and its SHA-256 is recorded in the payload and added to the
    manifest's hash-listed files so ``ml_replay.load_artifact`` verifies every
    byte on read.
    """
    if not isinstance(candidate, ShootingHeads):
        raise TypeError("candidate must be a ShootingHeads instance")
    if not candidate.fitted:
        raise ValueError("cannot save an unfitted ShootingHeads candidate")
    if not isinstance(candidate.fit_manifest, dict):
        raise mr.ConsumerEvidenceError(
            "missing_fit_evidence",
            "cannot save shooting artifact without point-in-time fit manifest")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    models = {}
    attempt_heads_public = {}
    conversion_heads_public = {}
    for shot in SHOT_TYPES:
        attempt_model = candidate.attempt_heads[shot].get("model")
        conversion_model = candidate.conversion_heads[shot].get("model")
        if attempt_model is not None:
            models[f"attempt_{shot}"] = attempt_model
        if conversion_model is not None:
            models[f"conversion_{shot}"] = conversion_model
        attempt_heads_public[shot] = _public_head_metadata(
            candidate.attempt_heads[shot], shot, "attempt")
        conversion_heads_public[shot] = _public_head_metadata(
            candidate.conversion_heads[shot], shot, "conversion")
    is_fold_artifact = bool(
        getattr(candidate, "fold_artifact", False)
        or getattr(candidate, "fold", None) is not None)
    fold_window = None
    artifact_version = ARTIFACT_VERSION
    if is_fold_artifact:
        if candidate.fold is None:
            raise ValueError("fold artifact requires a fold number")
        fold_window = _canonical_fold_window(candidate.fold, candidate.fold_window)
        artifact_version = FOLD_ARTIFACT_VERSION
    model_state = {
        "schemaVersion": artifact_version,
        "candidateId": CANDIDATE_ID,
        "candidateVersion": CANDIDATE_VERSION,
        "shootingVersion": SHOOTING_VERSION,
        "models": models,
    }
    if is_fold_artifact:
        model_state.update({
            "foldArtifactKind": FOLD_ARTIFACT_KIND,
            "foldArtifactVersion": FOLD_ARTIFACT_VERSION,
            "fold": int(candidate.fold),
        })
    models_bytes = pickle.dumps(model_state, protocol=4)
    models_digest = _sha256_bytes(models_bytes)
    (path / "models.pkl").write_bytes(models_bytes)
    scoring_version = (model_module.scoring_version(candidate.scoring_weights)
                       if candidate.scoring_weights else None)
    payload = {
        "payloadVersion": artifact_version,
        "candidateId": CANDIDATE_ID,
        "candidateVersion": CANDIDATE_VERSION,
        "shootingVersion": SHOOTING_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "featureColumns": list(candidate.feature_columns),
        "featureColumnsSha256": mr.canonical_sha256(list(candidate.feature_columns)),
        "trainingCutoff": candidate.training_cutoff or "unspecified",
        "fitManifest": copy.deepcopy(candidate.fit_manifest),
        "fitManifestSha256": mr.canonical_sha256(candidate.fit_manifest),
        "scoringVersion": scoring_version,
        "scoringWeights": candidate.scoring_weights,
        "sourceVersions": candidate.source_versions,
        "hgbParams": candidate.hgb_params,
        "attemptHgbParams": candidate.attempt_hgb_params,
        "conversionHgbParams": candidate.conversion_hgb_params,
        "attemptHeads": attempt_heads_public,
        "conversionHeads": conversion_heads_public,
        "gammaShapes": _encode_map(candidate.gamma_shapes),
        "gammaShapeByRole": _encode_role_map(candidate.gamma_by_role),
        "betaConcentrations": _encode_map(candidate.beta_concentrations),
        "betaConcentrationByRole": _encode_role_map(candidate.beta_by_role),
        "pooledRates": {shot: float(candidate.pooled_rates[shot])
                        for shot in SHOT_TYPES},
        "pooledConversions": {shot: float(candidate.pooled_conversions[shot])
                              for shot in SHOT_TYPES},
        "pooledConversionPrior": {
            shot: float(candidate.pooled_conversion_prior.get(
                shot, candidate.pooled_conversions[shot]))
            for shot in SHOT_TYPES},
        "trainingDiagnostics": candidate.training_diagnostics,
        "dispersionTuning": candidate.dispersion_tuning,
        "dispersionBasis": (
            "earlier_out_of_fold_predictions_known_at_fit_cutoff"
            if is_fold_artifact else "development_predictions_only"),
        "modelsFile": "models.pkl",
        "modelsSha256": models_digest,
        "notes": (
            "Experimental A09b fold-specific shooting head artifact. "
            "Non-shooting box fields are explicit zero placeholders for the "
            "real-head composer." if is_fold_artifact else
            "Experimental Part II task 5 shooting-only artifact. Non-shooting "
            "box fields are explicit zero placeholders for tasks 6/7 composition."),
    }
    if is_fold_artifact:
        payload.update({
            "artifactKind": FOLD_ARTIFACT_KIND,
            "foldArtifact": True,
            "foldArtifactVersion": FOLD_ARTIFACT_VERSION,
            "fold": int(candidate.fold),
            "foldWindow": fold_window,
            "fitCutoff": candidate.training_cutoff,
            "oofVersion": FOLD_OOF_VERSION,
            "oofCalibration": _json_safe(candidate.oof_calibration or {}),
            "tuningMetadata": _json_safe(candidate.tuning_metadata or {}),
            "trainingMetadata": _json_safe(candidate.training_metadata or {}),
            "evidenceKind": str(
                candidate.evidence_kind or DEFAULT_EVIDENCE_KIND),
            "syntheticOnly": bool(candidate.synthetic_only),
            "notRealEvidence": bool(candidate.not_real_evidence),
            "deterministicOutputContract": {
                "streamVersion": STREAM_VERSION,
                "seedRule": "sha256(version|seed|shotType|stage) per shot/stage",
                "scenarioIds": "exact aligned copy from shared exposure",
                "minutes": "exact aligned copy from shared exposure gameMinutes",
                "pointsIdentity": "pts = 2*fg2m + 3*fg3m + ftm",
            },
        })
    payload = _json_safe(payload)
    source_versions = dict(payload["sourceVersions"] or {})
    if is_fold_artifact:
        source_versions.update({
            "shootingOofVersion": FOLD_OOF_VERSION,
            "foldArtifactKind": FOLD_ARTIFACT_KIND,
            "foldArtifactVersion": FOLD_ARTIFACT_VERSION,
            "fold": int(candidate.fold),
            "evidenceKind": payload["evidenceKind"],
            "syntheticOnly": payload["syntheticOnly"],
            "notRealEvidence": payload["notRealEvidence"],
        })
    manifest = mr.save_artifact(
        path, payload,
        candidate_id=CANDIDATE_ID, candidate_version=CANDIDATE_VERSION,
        training_cutoff=payload["trainingCutoff"],
        fit_manifest=copy.deepcopy(candidate.fit_manifest),
        source_versions=source_versions,
        scoring_version=scoring_version)
    # Extend the shared manifest with the hashed pickled estimator blob and
    # recompute the manifest hash exactly as the shared contract expects.
    manifest_path = path / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["models.pkl"] = models_digest
    if is_fold_artifact:
        manifest["foldArtifactKind"] = FOLD_ARTIFACT_KIND
        manifest["foldArtifactVersion"] = FOLD_ARTIFACT_VERSION
        manifest["fold"] = int(candidate.fold)
        manifest["foldWindow"] = fold_window
    unsigned = {key: value for key, value in manifest.items()
                if key != "manifestSha256"}
    manifest["manifestSha256"] = mr.canonical_sha256(unsigned)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # Read-only verification through the shared loader.
    loaded = mr.load_artifact(path, read_only=True)
    if loaded["payload"].get("modelsSha256") != models_digest:
        raise ValueError("models.pkl digest mismatch after save")
    return manifest


def load_shooting_artifact(path, *, origin=None, target_date=None, fold=None,
                           evaluation_start=None, evaluated_outcome_ids=None,
                           require_authoritative=False):
    """Load and verify a shooting artifact without writing to the path."""
    path = Path(path)
    loaded = mr.load_artifact(
        path, read_only=True, origin=origin, target_date=target_date,
        fold=fold, evaluation_start=evaluation_start,
        evaluated_outcome_ids=evaluated_outcome_ids,
        require_authoritative=require_authoritative)
    payload = loaded["payload"]
    manifest = loaded["manifest"]
    mr.reject_legacy_artifact_contract(
        manifest, context="shooting artifact")
    fit_manifest = manifest.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        fit_manifest = payload.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        raise mr.ConsumerEvidenceError(
            "missing_fit_evidence", "shooting artifact missing required fitManifest")
    if (fit_manifest.get("fitManifestStatus")
            == replay.FIT_MANIFEST_PLACEHOLDER_STATUS
            or replay.is_placeholder_cutoff(fit_manifest.get("fitInformationCutoff"))):
        raise mr.ConsumerEvidenceError(
            "placeholder_artifact",
            "placeholder shooting artifact is rejected for prediction")
    try:
        validated_fit = replay.validate_fit_manifest(
            fit_manifest, require_authoritative=require_authoritative,
            context="shooting artifact fitManifest")
    except ValueError as error:
        raise mr.ConsumerEvidenceError(
            mr.classify_consumer_evidence_error(error), str(error),
            validatorError=str(error)) from error
    if payload.get("fitManifest") is not None and \
            mr.canonical_sha256(payload["fitManifest"]) != \
            mr.canonical_sha256(validated_fit):
        raise mr.ConsumerEvidenceError(
            "invalid_fit_manifest",
            "shooting payload fitManifest disagrees with manifest fitManifest")
    recorded_cutoff = payload.get("trainingCutoff") or manifest.get("trainingCutoff")
    if replay.is_placeholder_cutoff(recorded_cutoff):
        raise mr.ConsumerEvidenceError(
            "placeholder_cutoff", "shooting artifact trainingCutoff is a placeholder")
    try:
        resolved_cutoff = replay.resolve_cutoff(
            recorded_cutoff, label="shooting artifact trainingCutoff")
    except ValueError as error:
        raise mr.ConsumerEvidenceError(
            "unresolvable_cutoff", str(error)) from error
    if resolved_cutoff["value"] != validated_fit["fitInformationCutoff"]:
        raise mr.ConsumerEvidenceError(
            "invalid_fit_manifest",
            "shooting artifact trainingCutoff disagrees with fitManifest")
    mf.validate_feature_artifact_contract(
        manifest, payload, allow_subset_columns=True,
        context="shooting artifact")
    payload_version = payload.get("payloadVersion")
    if payload_version not in (
            ARTIFACT_VERSION, FOLD_ARTIFACT_VERSION,
            *LEGACY_ARTIFACT_VERSIONS):
        raise ValueError("unsupported shooting artifact payload version")
    is_fold_artifact = payload_version == FOLD_ARTIFACT_VERSION
    fold_number = None
    fold_window = None
    fold_spec = None
    if is_fold_artifact:
        if payload.get("artifactKind") != FOLD_ARTIFACT_KIND or \
                payload.get("foldArtifact") is not True or \
                payload.get("foldArtifactVersion") != FOLD_ARTIFACT_VERSION:
            raise ValueError("fold shooting artifact kind/version mismatch")
        if manifest.get("foldArtifactKind") != FOLD_ARTIFACT_KIND or \
                manifest.get("foldArtifactVersion") != FOLD_ARTIFACT_VERSION:
            raise ValueError("fold metadata missing from artifact manifest")
        try:
            fold_number = int(payload.get("fold"))
        except (TypeError, ValueError) as error:
            raise ValueError("fold shooting artifact missing fold number") from error
        if manifest.get("fold") in (None, "") or int(manifest.get("fold")) != fold_number:
            raise ValueError("fold shooting artifact manifest/payload fold mismatch")
        fold_spec = _rolling_fold_spec(fold_number)
        fold_window = _canonical_fold_window(fold_number, payload.get("foldWindow"))
        manifest_window = manifest.get("foldWindow")
        if isinstance(manifest_window, dict):
            _canonical_fold_window(fold_number, manifest_window)
        if str(payload.get("fitCutoff") or payload.get("trainingCutoff")) != \
                resolved_cutoff["value"]:
            raise ValueError("fold shooting artifact fitCutoff disagrees with cutoff")
        if resolved_cutoff["latestIncludedDate"] > fold_spec["trainEnd"] or \
                resolved_cutoff["latestIncludedDate"] >= fold_spec["validationStart"]:
            raise ValueError(
                f"fold {fold_number} fit cutoff leaks fold validation window")
        if fold not in (None, ""):
            try:
                requested = int(fold if not isinstance(fold, dict)
                                else fold.get("fold"))
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid requested fold: {fold!r}") from error
            if requested != fold_number:
                raise ValueError(
                    f"requested fold {requested} disagrees with fold artifact "
                    f"fold {fold_number}")
    payload_shooting_version = str(
        payload.get("shootingVersion") or SHOOTING_VERSION)
    payload_candidate_version = str(
        payload.get("candidateVersion") or payload_shooting_version)
    if payload.get("candidateId") != CANDIDATE_ID or \
            payload_shooting_version not in (
                SHOOTING_VERSION, *LEGACY_SHOOTING_VERSIONS) or \
            payload_candidate_version not in (
                CANDIDATE_VERSION, *LEGACY_SHOOTING_VERSIONS):
        raise ValueError("shooting artifact candidate/version mismatch")
    models_file = payload.get("modelsFile") or "models.pkl"
    if Path(models_file).name != models_file:
        raise ValueError("modelsFile must be a basename")
    if models_file not in manifest.get("files", {}):
        raise ValueError("models file is not hash-listed in artifact manifest")
    models_path = path / models_file
    models_bytes = models_path.read_bytes()
    models_digest = _sha256_bytes(models_bytes)
    if models_digest != payload.get("modelsSha256"):
        raise ValueError("models.pkl hash mismatch")
    if _sha256_bytes(models_bytes) != manifest["files"][models_file]:
        raise ValueError("models.pkl manifest hash mismatch")
    state = pickle.loads(models_bytes)
    allowed_schema_versions = (
        ARTIFACT_VERSION, FOLD_ARTIFACT_VERSION, *LEGACY_ARTIFACT_VERSIONS)
    if not isinstance(state, dict) or \
            state.get("schemaVersion") not in allowed_schema_versions:
        raise ValueError("unsupported pickled model schema")
    if is_fold_artifact:
        if state.get("schemaVersion") != FOLD_ARTIFACT_VERSION or \
                state.get("fold") not in (None, "") and int(state.get("fold")) != fold_number or \
                state.get("foldArtifactKind") not in (None, FOLD_ARTIFACT_KIND):
            raise ValueError("fold pickled model metadata mismatch")
    elif state.get("schemaVersion") == FOLD_ARTIFACT_VERSION:
        raise ValueError("fold pickled model schema requires fold payload")
    if state.get("candidateId") != CANDIDATE_ID:
        raise ValueError("pickled model candidate mismatch")
    models = state.get("models")
    if not isinstance(models, dict):
        raise ValueError("pickled model state missing models mapping")
    candidate = ShootingHeads(
        feature_columns=payload.get("featureColumns") or mf.FEATURE_COLUMNS,
        hgb_params=payload.get("hgbParams"),
        attempt_hgb_params=(payload.get("attemptHgbParams")
                            or payload.get("hgbParams")),
        conversion_hgb_params=(payload.get("conversionHgbParams")
                               or payload.get("hgbParams")),
        gamma_shapes=_decode_map(payload.get("gammaShapes")),
        beta_concentrations=_decode_map(payload.get("betaConcentrations")),
        gamma_by_role=_decode_role_map(payload.get("gammaShapeByRole")),
        beta_by_role=_decode_role_map(payload.get("betaConcentrationByRole")),
        source_versions=payload.get("sourceVersions"),
        training_cutoff=resolved_cutoff["value"],
        scoring_weights=payload.get("scoringWeights"),
        dispersion_tuning=payload.get("dispersionTuning"),
        fold=fold_number if is_fold_artifact else None,
        fold_window=fold_window if is_fold_artifact else None,
        fold_artifact=is_fold_artifact,
        oof_calibration=(payload.get("oofCalibration")
                         if is_fold_artifact else None),
        tuning_metadata=(payload.get("tuningMetadata")
                         if is_fold_artifact else None),
        evidence_kind=(payload.get("evidenceKind")
                       if is_fold_artifact else None),
        synthetic_only=bool(payload.get("syntheticOnly")) if is_fold_artifact else False,
        not_real_evidence=(bool(payload.get("notRealEvidence"))
                           if is_fold_artifact else False),
        training_metadata=(payload.get("trainingMetadata")
                           if is_fold_artifact else None))
    candidate.fit_manifest = copy.deepcopy(validated_fit)
    candidate._fit_execution_timestamp = validated_fit.get("executionTimestamp")
    if manifest.get("availableAt") not in (None, ""):
        try:
            candidate._artifact_available_at = replay.canonical_timestamp(
                manifest["availableAt"], label="availableAt")
        except ValueError as error:
            raise mr.ConsumerEvidenceError("invalid_evidence", str(error)) from error
    attempt_heads = {}
    conversion_heads = {}
    for shot in SHOT_TYPES:
        attempt_meta = dict(payload.get("attemptHeads", {}).get(shot) or {})
        conversion_meta = dict(payload.get("conversionHeads", {}).get(shot) or {})
        attempt_key = attempt_meta.pop("modelKey", None)
        conversion_key = conversion_meta.pop("modelKey", None)
        attempt_model = models.get(attempt_key) if attempt_key else None
        conversion_model = models.get(conversion_key) if conversion_key else None
        if attempt_key and attempt_model is None:
            raise ValueError(f"missing pickled attempt model for {shot}")
        if conversion_key and conversion_model is None:
            raise ValueError(f"missing pickled conversion model for {shot}")
        attempt_meta["model"] = attempt_model
        conversion_meta["model"] = conversion_model
        attempt_heads[shot] = attempt_meta
        conversion_heads[shot] = conversion_meta
    candidate.attempt_heads = attempt_heads
    candidate.conversion_heads = conversion_heads
    candidate.pooled_rates = {
        shot: float((payload.get("pooledRates") or {}).get(
            shot, STATIC_ATTEMPT_FALLBACK_RATE[shot]))
        for shot in SHOT_TYPES}
    candidate.pooled_conversions = {
        shot: float((payload.get("pooledConversions") or {}).get(
            shot, BETA_PRIOR_ALPHA[shot] / BETA_PRIOR_TOTAL))
        for shot in SHOT_TYPES}
    candidate.pooled_conversion_prior = {
        shot: float((payload.get("pooledConversionPrior") or {}).get(
            shot, candidate.pooled_conversions[shot]))
        for shot in SHOT_TYPES}
    candidate.training_diagnostics = payload.get("trainingDiagnostics") or {}
    if is_fold_artifact:
        source_versions_payload = payload.get("sourceVersions") or {}
        if source_versions_payload.get("evidenceKind") not in (None, "") and \
                str(source_versions_payload.get("evidenceKind")) != str(
                    payload.get("evidenceKind")):
            raise ValueError(
                "fold shooting artifact evidenceKind disagrees with "
                "sourceVersions")
        if origin is not None:
            mr.validate_artifact_origin(
                manifest, origin=origin, target_date=target_date,
                fold=(fold if fold not in (None, "") else fold_spec),
                evaluation_start=evaluation_start,
                evaluated_outcome_ids=evaluated_outcome_ids,
                require_authoritative=require_authoritative)
    # Preserve the fitted artifact's own version identity read-only so legacy
    # real-head integration continues to report its original source version.
    candidate.candidateVersion = payload_candidate_version
    candidate.shootingVersion = payload_shooting_version
    candidate.fitted = True
    return candidate


def load_fold_shooting_artifact(path, **kwargs):
    """Load a shorthand fold-specific A09b shooting artifact."""
    candidate = load_shooting_artifact(path, **kwargs)
    if not candidate.fold_artifact or candidate.fold is None:
        raise ValueError("artifact is not an A09b fold-specific shooting artifact")
    return candidate


def load_fold_shooting_artifacts(artifact_root, *, folds=None, origin=None,
                                 target_date=None, fold=None,
                                 evaluation_start=None,
                                 evaluated_outcome_ids=None,
                                 require_authoritative=False):
    """Load a root of fold-specific artifacts and verify ``oof_manifest.json``."""
    root = Path(artifact_root)
    manifest_path = root / "oof_manifest.json"
    manifest = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("oofManifestVersion") != FOLD_MANIFEST_VERSION:
            raise ValueError("unsupported shooting fold OOF manifest version")
    if folds is not None:
        fold_numbers = [int(item) for item in folds]
    elif manifest is not None and (
            manifest.get("fitFolds") is not None
            or manifest.get("blockedFolds") is not None):
        fold_numbers = sorted({
            int(item) for item in list(manifest.get("fitFolds") or [])
            + list(manifest.get("blockedFolds") or [])})
    else:
        fold_numbers = [int(item["fold"]) for item in mf.ROLLING_FOLDS]
    heads = {}
    artifact_records = {}
    for number in fold_numbers:
        fold_dir = root / f"fold_{int(number)}"
        if not fold_dir.exists():
            if manifest is not None:
                blocked = {
                    item.get("fold"): item for item in
                    (manifest.get("folds") or []) if isinstance(item, dict)}
                if blocked.get(int(number), {}).get("status") == "blocked":
                    continue
            raise FileNotFoundError(f"fold artifact directory missing: {fold_dir}")
        heads[number] = load_fold_shooting_artifact(
            fold_dir, origin=origin, target_date=target_date, fold=fold,
            evaluation_start=evaluation_start,
            evaluated_outcome_ids=evaluated_outcome_ids,
            require_authoritative=require_authoritative)
        artifact_manifest = json.loads(
            (fold_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
        artifact_records[number] = {
            "path": str(fold_dir),
            "manifestSha256": artifact_manifest.get("manifestSha256"),
            "artifactManifestFileSha256": _sha256_bytes(
                (fold_dir / "artifact_manifest.json").read_bytes()),
        }
    if manifest is not None:
        declared = (manifest.get("artifacts") or {})
        for number, record in artifact_records.items():
            entry = declared.get(f"fold_{number}") or declared.get(str(number))
            if isinstance(entry, dict):
                declared_hash = entry.get("manifestSha256") or \
                    entry.get("artifactManifestSelfSha256") or \
                    entry.get("artifactManifestSha256")
                if declared_hash and declared_hash != record["manifestSha256"]:
                    raise ValueError(
                        f"fold {number} artifact manifest hash disagrees with "
                        "oof_manifest.json")
                declared_file_hash = ((entry.get("files") or {}).get(
                    "artifact_manifest.json"))
                if declared_file_hash and declared_file_hash != \
                        record["artifactManifestFileSha256"]:
                    raise ValueError(
                        f"fold {number} artifact_manifest.json file hash "
                        "disagrees with oof_manifest.json")
    return {
        "heads": heads,
        "manifest": manifest,
        "artifacts": artifact_records,
        "artifactRoot": str(root),
    }


# ---------------------------------------------------------------------------
# Head metrics, baselines and paired bootstrap
def _week_block(day):
    from datetime import date as _date
    parsed = _date.fromisoformat(str(day)[:10])
    iso = parsed.isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"


def _weighted_mean_safe(values, weights, mask=None):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if mask is None:
        mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    else:
        mask = np.asarray(mask, dtype=bool) & np.isfinite(values) \
            & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        return None, 0.0
    weight_sum = float(weights[mask].sum())
    if weight_sum <= 0:
        return None, 0.0
    return float(np.dot(values[mask], weights[mask]) / weight_sum), weight_sum


def _role_dispersion_vector(roles, mask, base_value, role_map):
    base = _decode_dispersion_value(base_value)
    if not role_map:
        return np.full(int(np.sum(mask)), base, dtype=float)
    decoded = {str(role): _decode_dispersion_value(value)
               for role, value in role_map.items()}
    selected = np.asarray(mask, dtype=bool)
    role_values = np.asarray([str(x) for x in np.asarray(roles, dtype=object)[selected]],
                             dtype=object)
    return np.asarray([decoded.get(str(role), base) for role in role_values], dtype=float)


def count_head_metrics(obs, rates, *, gamma_shapes=None, gamma_by_role=None):
    """Conditional held-out count log score and calibration diagnostics."""
    attempts = np.asarray(obs["attempts"], dtype=float)
    minutes = np.asarray(obs["minutes"], dtype=float)
    weights = np.asarray(obs["weights"], dtype=float)
    roles_raw = obs.get("roles")
    roles = np.asarray(["unknown"] * len(weights) if roles_raw is None else roles_raw,
                       dtype=object)
    outcome_ids = obs.get("outcome_ids")
    rates_arr = np.clip(np.asarray(rates, dtype=float), MIN_RATE, MAX_RATE)
    if rates_arr.shape != attempts.shape:
        raise ValueError("rates must align with attempts observations")
    means = np.clip(rates_arr * np.maximum(minutes, 0.0)[:, None],
                    MIN_MEAN, MAX_MEAN_ATTEMPTS)
    gamma_shapes = gamma_shapes or {}
    gamma_by_role = gamma_by_role or {}
    by_shot = {}
    for index, shot in enumerate(SHOT_TYPES):
        y = attempts[:, index]
        mu = means[:, index]
        mask = np.isfinite(y) & np.isfinite(mu) & np.isfinite(weights) & (weights > 0)
        weight_sum = float(weights[mask].sum())
        _, ess = _outcome_effective_sample_size(weights, outcome_ids, mask)
        base_shape = _decode_dispersion_for_shot(gamma_shapes, shot, math.inf)
        if weight_sum > 0:
            yv, muv, wv = y[mask], mu[mask], weights[mask]
            poisson_scores = gamma_poisson_logpmf(yv, muv, math.inf)
            shaperow = _role_dispersion_vector(
                roles, mask, base_shape, gamma_by_role.get(shot))
            gamma_scores = _gamma_logpmf_per_row(yv, muv, shaperow)
            poisson_ls = float(np.dot(poisson_scores, wv) / weight_sum)
            gamma_ls = float(np.dot(gamma_scores, wv) / weight_sum)
            pearson = float(np.dot(wv, (yv - muv) ** 2 / np.maximum(muv, MIN_MEAN))
                            / weight_sum)
            bias = float(np.dot(wv, muv - yv) / weight_sum)
            mae = float(np.dot(wv, np.abs(muv - yv)) / weight_sum)
            observed_mean = float(np.dot(wv, yv) / weight_sum)
            predicted_mean = float(np.dot(wv, muv) / weight_sum)
        else:
            poisson_ls = gamma_ls = pearson = bias = mae = None
            observed_mean = predicted_mean = None
        by_shot[shot] = {
            "eligibleObservations": int(mask.sum()),
            "weightSum": weight_sum,
            "effectiveSampleSize": ess,
            "poissonLogScore": poisson_ls,
            "gammaPoissonLogScore": gamma_ls,
            "pearsonDispersion": pearson,
            "biasPredictedMinusActual": bias,
            "mae": mae,
            "weightedObservedAttempts": observed_mean,
            "weightedPredictedAttempts": predicted_mean,
            "selectedGammaShape": _encode_dispersion_value(base_shape),
            "roleGammaShapes": _encode_map(gamma_by_role.get(shot, {})),
        }
    pooled = {"eligibleObservations": 0, "weightSum": 0.0,
              "poissonLogScore": None, "gammaPoissonLogScore": None,
              "pearsonDispersion": None, "biasPredictedMinusActual": None,
              "mae": None, "weightedObservedAttempts": None,
              "weightedPredictedAttempts": None}
    total_weight = 0.0
    for metric in ("poissonLogScore", "gammaPoissonLogScore", "pearsonDispersion",
                   "biasPredictedMinusActual", "mae",
                   "weightedObservedAttempts", "weightedPredictedAttempts"):
        weighted_sum = 0.0
        weight_accum = 0.0
        for shot in SHOT_TYPES:
            value = by_shot[shot][metric]
            weight = by_shot[shot]["weightSum"]
            if value is not None and weight > 0:
                weighted_sum += value * weight
                weight_accum += weight
        pooled[metric] = (weighted_sum / weight_accum) if weight_accum > 0 else None
    for shot in SHOT_TYPES:
        pooled["eligibleObservations"] += by_shot[shot]["eligibleObservations"]
        pooled["weightSum"] += by_shot[shot]["weightSum"]
        total_weight += by_shot[shot]["weightSum"]
    pooled["effectiveSampleSize"] = (lambda pair: pair[1])(
        _outcome_effective_sample_size(weights, outcome_ids, weights > 0))
    return {
        "kind": "count",
        "byShot": by_shot,
        "pooled": pooled,
        "weightSumAcrossShots": total_weight,
        "dispersionEvaluation": "gammaPoissonLogScore uses candidate-selected Gamma shape grid; Poisson log score is the dispersion-free comparator",
        "conditionalExposure": "grading uses realized outcome minutes only; candidate prediction never consumes target minutes",
    }


def conversion_head_metrics(obs, probs, *, beta_concentrations=None,
                            beta_by_role=None):
    """Conditional conversion log score and calibration diagnostics."""
    makes = np.asarray(obs["makes"], dtype=float)
    attempts = np.asarray(obs["attempts"], dtype=float)
    weights = np.asarray(obs["weights"], dtype=float)
    roles_raw = obs.get("roles")
    roles = np.asarray(["unknown"] * len(weights) if roles_raw is None else roles_raw,
                       dtype=object)
    outcome_ids = obs.get("outcome_ids")
    probs_arr = _clip_prob(probs)
    if probs_arr.shape != attempts.shape:
        raise ValueError("probs must align with attempts observations")
    beta_concentrations = beta_concentrations or {}
    beta_by_role = beta_by_role or {}
    by_shot = {}
    for index, shot in enumerate(SHOT_TYPES):
        y = makes[:, index]
        n = attempts[:, index]
        p = probs_arr[:, index]
        mask = (np.isfinite(y) & np.isfinite(n) & (n > 0) & (y >= 0) & (y <= n)
                & np.isfinite(weights) & (weights > 0))
        weight_sum = float(weights[mask].sum())
        attempt_weight_sum = float(np.dot(weights[mask], n[mask])) if np.any(mask) else 0.0
        _, ess = _outcome_effective_sample_size(weights, outcome_ids, mask)
        base_conc = _decode_dispersion_for_shot(
            beta_concentrations, shot, math.inf)
        if weight_sum > 0:
            yv, nv, pv, wv = y[mask], n[mask], p[mask], weights[mask]
            binomial_scores = beta_binomial_logpmf(yv, nv, pv, math.inf)
            concrow = _role_dispersion_vector(
                roles, mask, base_conc, beta_by_role.get(shot))
            beta_scores = _beta_binomial_logpmf_per_row(yv, nv, pv, concrow)
            binomial_ls = float(np.dot(binomial_scores, wv) / weight_sum)
            beta_ls = float(np.dot(beta_scores, wv) / weight_sum)
            variance = np.maximum(nv * pv * (1.0 - pv), 1e-12)
            pearson = float(np.dot(wv, (yv - nv * pv) ** 2 / variance) / weight_sum)
            bias_case = float(np.dot(wv, pv - yv / nv) / weight_sum)
            bias_attempt = (float(np.dot(wv, pv * nv - yv)) / attempt_weight_sum
                            if attempt_weight_sum > 0 else None)
            predicted_probability = float(np.dot(wv, pv) / weight_sum)
            actual_conversion = (float(np.dot(wv, yv)) / attempt_weight_sum
                                 if attempt_weight_sum > 0 else None)
        else:
            binomial_ls = beta_ls = pearson = bias_case = bias_attempt = None
            predicted_probability = actual_conversion = None
        by_shot[shot] = {
            "eligibleObservations": int(mask.sum()),
            "weightSum": weight_sum,
            "attemptWeightSum": attempt_weight_sum,
            "effectiveSampleSize": ess,
            "binomialLogScore": binomial_ls,
            "betaBinomialLogScore": beta_ls,
            "pearsonDispersion": pearson,
            "probabilityBiasCaseWeighted": bias_case,
            "probabilityBiasAttemptWeighted": bias_attempt,
            "weightedPredictedProbability": predicted_probability,
            "weightedActualConversion": actual_conversion,
            "selectedBetaConcentration": _encode_dispersion_value(base_conc),
            "roleBetaConcentrations": _encode_map(beta_by_role.get(shot, {})),
        }
    pooled = {
        "eligibleObservations": 0, "weightSum": 0.0, "attemptWeightSum": 0.0,
        "binomialLogScore": None, "betaBinomialLogScore": None,
        "pearsonDispersion": None, "probabilityBiasCaseWeighted": None,
        "probabilityBiasAttemptWeighted": None,
        "weightedPredictedProbability": None, "weightedActualConversion": None,
    }
    for metric in ("binomialLogScore", "betaBinomialLogScore", "pearsonDispersion",
                   "probabilityBiasCaseWeighted", "weightedPredictedProbability"):
        weighted_sum = 0.0
        weight_accum = 0.0
        for shot in SHOT_TYPES:
            value = by_shot[shot][metric]
            weight = by_shot[shot]["weightSum"]
            if value is not None and weight > 0:
                weighted_sum += value * weight
                weight_accum += weight
        pooled[metric] = weighted_sum / weight_accum if weight_accum > 0 else None
    for metric in ("probabilityBiasAttemptWeighted", "weightedActualConversion"):
        weighted_sum = 0.0
        weight_accum = 0.0
        for shot in SHOT_TYPES:
            value = by_shot[shot][metric]
            weight = by_shot[shot]["attemptWeightSum"]
            if value is not None and weight > 0:
                weighted_sum += value * weight
                weight_accum += weight
        pooled[metric] = weighted_sum / weight_accum if weight_accum > 0 else None
    for shot in SHOT_TYPES:
        pooled["eligibleObservations"] += by_shot[shot]["eligibleObservations"]
        pooled["weightSum"] += by_shot[shot]["weightSum"]
        pooled["attemptWeightSum"] += by_shot[shot]["attemptWeightSum"]
    weight_mask = (np.isfinite(weights) & (weights > 0))[:, None]
    any_mask = (np.isfinite(attempts) & (attempts > 0)
                & weight_mask).any(axis=1)
    pooled["effectiveSampleSize"] = _outcome_effective_sample_size(
        weights, outcome_ids, any_mask)[1]
    return {
        "kind": "conversion",
        "byShot": by_shot,
        "pooled": pooled,
        "dispersionEvaluation": "betaBinomialLogScore uses candidate-selected Beta concentration grid; Binomial log score is the dispersion-free comparator",
        "conditionalAttempts": "grading conditions on realized outcome attempts; zero-attempt observations are skipped; candidate prediction never consumes target attempts",
    }


def evaluate_candidate_and_baselines(obs, rates, probs, *, pooled_rates,
                                     pooled_conversions, feature_columns,
                                     gamma_shapes=None, gamma_by_role=None,
                                     beta_concentrations=None, beta_by_role=None,
                                     baseline_kinds=BASELINE_KINDS,
                                     bootstrap_replicates=1000):
    """Evaluate candidate and each frozen baseline on matched observations."""
    if isinstance(rates, dict):
        rates = rates["rates"]
    if isinstance(probs, dict):
        probs = probs["probabilities"]
    candidate_count = count_head_metrics(
        obs, rates, gamma_shapes=gamma_shapes, gamma_by_role=gamma_by_role)
    candidate_conversion = conversion_head_metrics(
        obs, probs, beta_concentrations=beta_concentrations,
        beta_by_role=beta_by_role)
    output = {
        "candidate": {
            "count": candidate_count,
            "conversion": candidate_conversion,
        },
        "baselines": {},
        "baselineComparison": {},
        "dispersionNote": (
            "Each baseline uses the candidate-selected Gamma shapes/Beta "
            "concentrations when reporting gammaPoissonLogScore/"
            "betaBinomialLogScore; poissonLogScore/binomialLogScore are "
            "dispersion-free head comparisons."),
    }
    for kind in baseline_kinds:
        baseline_rates = baseline_rate_matrix(
            obs["X"], feature_columns, pooled_rates, kind)
        baseline_probs = baseline_conversion_matrix(
            obs["X"], feature_columns, pooled_conversions, kind)
        baseline_count = count_head_metrics(
            obs, baseline_rates, gamma_shapes=gamma_shapes,
            gamma_by_role=gamma_by_role)
        baseline_conversion = conversion_head_metrics(
            obs, baseline_probs, beta_concentrations=beta_concentrations,
            beta_by_role=beta_by_role)
        output["baselines"][kind] = {
            "count": baseline_count,
            "conversion": baseline_conversion,
        }
        point_comparison = {}
        for shot in SHOT_TYPES:
            point_comparison[shot] = {
                "countPoissonLogScoreDiff": _diff_values(
                    candidate_count["byShot"][shot]["poissonLogScore"],
                    baseline_count["byShot"][shot]["poissonLogScore"]),
                "countGammaPoissonLogScoreDiff": _diff_values(
                    candidate_count["byShot"][shot]["gammaPoissonLogScore"],
                    baseline_count["byShot"][shot]["gammaPoissonLogScore"]),
                "countBiasDiff": _diff_values(
                    candidate_count["byShot"][shot]["biasPredictedMinusActual"],
                    baseline_count["byShot"][shot]["biasPredictedMinusActual"]),
                "countMaeDiff": _diff_values(
                    candidate_count["byShot"][shot]["mae"],
                    baseline_count["byShot"][shot]["mae"]),
                "conversionBinomialLogScoreDiff": _diff_values(
                    candidate_conversion["byShot"][shot]["binomialLogScore"],
                    baseline_conversion["byShot"][shot]["binomialLogScore"]),
                "conversionBetaBinomialLogScoreDiff": _diff_values(
                    candidate_conversion["byShot"][shot]["betaBinomialLogScore"],
                    baseline_conversion["byShot"][shot]["betaBinomialLogScore"]),
            }
        point_comparison["pooled"] = {
            "countPoissonLogScoreDiff": _diff_values(
                candidate_count["pooled"]["poissonLogScore"],
                baseline_count["pooled"]["poissonLogScore"]),
            "countGammaPoissonLogScoreDiff": _diff_values(
                candidate_count["pooled"]["gammaPoissonLogScore"],
                baseline_count["pooled"]["gammaPoissonLogScore"]),
            "conversionBinomialLogScoreDiff": _diff_values(
                candidate_conversion["pooled"]["binomialLogScore"],
                baseline_conversion["pooled"]["binomialLogScore"]),
            "conversionBetaBinomialLogScoreDiff": _diff_values(
                candidate_conversion["pooled"]["betaBinomialLogScore"],
                baseline_conversion["pooled"]["betaBinomialLogScore"]),
        }
        boot = paired_head_bootstrap(
            obs, rates, probs, baseline_rates, baseline_probs,
            gamma_shapes=gamma_shapes, gamma_by_role=gamma_by_role,
            beta_concentrations=beta_concentrations,
            beta_by_role=beta_by_role,
            replicates=bootstrap_replicates)
        output["baselineComparison"][kind] = {
            "pointDifferencesCandidateMinusBaseline": point_comparison,
            "pairedBlockBootstrap": boot,
        }
    return output


def _diff_values(candidate_value, baseline_value):
    if candidate_value is None or baseline_value is None:
        return None
    return float(candidate_value) - float(baseline_value)


def paired_head_bootstrap(obs, candidate_rates, candidate_probs,
                          baseline_rates, baseline_probs, *,
                          gamma_shapes=None, gamma_by_role=None,
                          beta_concentrations=None, beta_by_role=None,
                          replicates=1000, seed=mr.BOOTSTRAP_SEED):
    """Paired block bootstrap of candidate-minus-baseline head log scores."""
    attempts = np.asarray(obs["attempts"], dtype=float)
    makes = np.asarray(obs["makes"], dtype=float)
    minutes = np.asarray(obs["minutes"], dtype=float)
    weights = np.asarray(obs["weights"], dtype=float)
    roles_raw = obs.get("roles")
    roles = np.asarray(["unknown"] * len(weights) if roles_raw is None else roles_raw,
                       dtype=object)
    candidate_rates = np.clip(np.asarray(candidate_rates, dtype=float), MIN_RATE, MAX_RATE)
    baseline_rates = np.clip(np.asarray(baseline_rates, dtype=float), MIN_RATE, MAX_RATE)
    candidate_probs = _clip_prob(candidate_probs)
    baseline_probs = _clip_prob(baseline_probs)
    gamma_shapes = gamma_shapes or {}
    gamma_by_role = gamma_by_role or {}
    beta_concentrations = beta_concentrations or {}
    beta_by_role = beta_by_role or {}
    n = len(weights)
    diffs_by_case = [dict() for _ in range(n)]
    conv_valid = {}
    for index, shot in enumerate(SHOT_TYPES):
        y = attempts[:, index]
        cand_mu = np.clip(candidate_rates[:, index] * minutes, MIN_MEAN, MAX_MEAN_ATTEMPTS)
        base_mu = np.clip(baseline_rates[:, index] * minutes, MIN_MEAN, MAX_MEAN_ATTEMPTS)
        cand_poisson = gamma_poisson_logpmf(y, cand_mu, math.inf)
        base_poisson = gamma_poisson_logpmf(y, base_mu, math.inf)
        shape_row = _role_dispersion_vector(roles, np.ones(n, dtype=bool),
                                            _decode_dispersion_for_shot(
                                                gamma_shapes, shot, math.inf),
                                            gamma_by_role.get(shot))
        cand_gamma = _gamma_logpmf_per_row(y, cand_mu, shape_row)
        base_gamma = _gamma_logpmf_per_row(y, base_mu, shape_row)
        cand_conv = np.full(n, np.nan)
        base_conv = np.full(n, np.nan)
        cand_beta = np.full(n, np.nan)
        base_beta = np.full(n, np.nan)
        valid_conv = ((attempts[:, index] > 0) & (makes[:, index] >= 0)
                      & (makes[:, index] <= attempts[:, index])
                      & np.isfinite(weights) & (weights > 0))
        conv_valid[shot] = valid_conv.copy()
        if np.any(valid_conv):
            yv = makes[valid_conv, index]
            nv = attempts[valid_conv, index]
            pc = candidate_probs[valid_conv, index]
            pb = baseline_probs[valid_conv, index]
            cand_conv[valid_conv] = beta_binomial_logpmf(yv, nv, pc, math.inf)
            base_conv[valid_conv] = beta_binomial_logpmf(yv, nv, pb, math.inf)
            conc_row = _role_dispersion_vector(
                roles, valid_conv, _decode_dispersion_for_shot(
                    beta_concentrations, shot, math.inf),
                beta_by_role.get(shot))
            cand_beta[valid_conv] = _beta_binomial_logpmf_per_row(yv, nv, pc, conc_row)
            base_beta[valid_conv] = _beta_binomial_logpmf_per_row(yv, nv, pb, conc_row)
        for row in range(n):
            item = diffs_by_case[row]
            item[f"{shot}_count_poissonLogScore"] = float(cand_poisson[row] - base_poisson[row])
            item[f"{shot}_count_gammaPoissonLogScore"] = float(cand_gamma[row] - base_gamma[row])
            if valid_conv[row]:
                item[f"{shot}_conversion_binomialLogScore"] = float(cand_conv[row] - base_conv[row])
                item[f"{shot}_conversion_betaBinomialLogScore"] = float(cand_beta[row] - base_beta[row])
    # Pooled count bootstrap differences: mean across the three shot heads.
    # Shared paired_block_bootstrap uses one item per observation with the
    # observation's case weight as denominator.  Conversion log scores are
    # defined only for positive-attempt observations, so rescale conversion
    # differences by total case weight / metric weight to keep the observed
    # bootstrap differences equal to the weighted point differences.
    positive_weights = np.where(np.isfinite(weights) & (weights > 0),
                               weights, 0.0)
    total_weight = float(positive_weights.sum())
    conv_weight_by_shot = {
        shot: float(positive_weights[conv_valid[shot]].sum())
        for shot in SHOT_TYPES}
    conv_weight_total = float(sum(conv_weight_by_shot.values()))
    pooled_binomial_raw = [None] * n
    pooled_beta_raw = [None] * n
    for row in range(n):
        item = diffs_by_case[row]
        item["pooled_count_poissonLogScore"] = float(np.mean([
            item[f"{shot}_count_poissonLogScore"] for shot in SHOT_TYPES]))
        item["pooled_count_gammaPoissonLogScore"] = float(np.mean([
            item[f"{shot}_count_gammaPoissonLogScore"] for shot in SHOT_TYPES]))
        conv_binomial = [item[f"{shot}_conversion_binomialLogScore"]
                         for shot in SHOT_TYPES
                         if f"{shot}_conversion_binomialLogScore" in item]
        conv_beta = [item[f"{shot}_conversion_betaBinomialLogScore"]
                     for shot in SHOT_TYPES
                     if f"{shot}_conversion_betaBinomialLogScore" in item]
        if conv_binomial:
            pooled_binomial_raw[row] = float(np.sum(conv_binomial))
        if conv_beta:
            pooled_beta_raw[row] = float(np.sum(conv_beta))
    if total_weight > 0:
        for shot in SHOT_TYPES:
            shot_weight = conv_weight_by_shot[shot]
            if shot_weight <= 0:
                continue
            scale = total_weight / shot_weight
            for row in np.flatnonzero(conv_valid[shot]):
                item = diffs_by_case[row]
                item[f"{shot}_conversion_binomialLogScore"] *= scale
                item[f"{shot}_conversion_betaBinomialLogScore"] *= scale
        if conv_weight_total > 0:
            pooled_scale = total_weight / conv_weight_total
            for row in range(n):
                item = diffs_by_case[row]
                if pooled_binomial_raw[row] is not None:
                    item["pooled_conversion_binomialLogScore"] = (
                        pooled_binomial_raw[row] * pooled_scale)
                if pooled_beta_raw[row] is not None:
                    item["pooled_conversion_betaBinomialLogScore"] = (
                        pooled_beta_raw[row] * pooled_scale)
    dates_raw = obs.get("dates")
    dates = [""] * n if dates_raw is None else dates_raw
    items = []
    for row in range(n):
        if not diffs_by_case[row] or weights[row] <= 0:
            continue
        day = str(dates[row])[:10]
        items.append({
            "date": day, "weekBlock": _week_block(day),
            "weight": float(weights[row]), "diffs": diffs_by_case[row],
        })
    result = mr.paired_block_bootstrap(
        items, replicates=int(replicates), seed=int(seed))
    result["note"] = (
        "per-shot keys are exact weighted log-score differences; conversion "
        "differences are rescaled by total case weight / positive-attempt "
        "case weight so block-weighted bootstrap means equal weighted point "
        "differences (zero-attempt observations contribute no conversion "
        "score); pooled conversion is weight-sum-weighted across shots")
    return result


# ---------------------------------------------------------------------------
# Development tuning, final fitting, fixture output and CLI
def _dataset_feature_columns(dataset):
    columns = dataset.get("featureColumns")
    if columns is None:
        return tuple(mf.FEATURE_COLUMNS)
    columns = tuple(str(column) for column in columns)
    if columns != tuple(mf.FEATURE_COLUMNS):
        raise ValueError(
            "dataset featureColumns must equal the canonical ordered "
            "mf.FEATURE_COLUMNS list")
    return columns


def _dataset_feature_matrix(dataset):
    features = dataset.get("features")
    if features is None:
        return None
    matrix = np.asarray(features)
    if matrix.ndim != 2 or matrix.shape[1] != len(mf.FEATURE_COLUMNS):
        raise ValueError("dataset features must be a 283-column matrix")
    return matrix


def _scoring_weights(name):
    key = "primary" if name is None else str(name).lower()
    if key not in ("primary", "alternate", "minute", "minute_weighted"):
        raise ValueError(
            "scoring must be primary, alternate, minute or minute_weighted")
    return dict(mr.canonical_league_for_scoring_label(key)["weights"])


def _concat_validation_observations(obs_list):
    if not obs_list:
        return {
            "X": np.zeros((0, len(mf.FEATURE_COLUMNS)), dtype=np.float32),
            "feature_columns": tuple(mf.FEATURE_COLUMNS),
            "weights": np.zeros(0, dtype=float),
            "minutes": np.zeros(0, dtype=float),
            "attempts": np.zeros((0, len(SHOT_TYPES)), dtype=np.int64),
            "makes": np.zeros((0, len(SHOT_TYPES)), dtype=np.int64),
            "roles": np.asarray([], dtype=object),
            "outcome_ids": [], "case_ids": [], "dates": [],
            "seeds": np.zeros(0, dtype=np.uint64),
        }
    return {
        "X": np.vstack([o["X"] for o in obs_list]),
        "feature_columns": tuple(obs_list[0]["feature_columns"]),
        "weights": np.concatenate([o["weights"] for o in obs_list]),
        "minutes": np.concatenate([o["minutes"] for o in obs_list]),
        "attempts": np.vstack([o["attempts"] for o in obs_list]),
        "makes": np.vstack([o["makes"] for o in obs_list]),
        "roles": np.concatenate([o["roles"] for o in obs_list]),
        "outcome_ids": [x for o in obs_list for x in o["outcome_ids"]],
        "case_ids": [x for o in obs_list for x in o["case_ids"]],
        "dates": [x for o in obs_list for x in o["dates"]],
        "seeds": np.concatenate([o["seeds"] for o in obs_list]),
    }


def _pooled_attempt_score_from_metrics(metrics):
    """Pooled weighted log score sum and denominator across three shots."""
    score_sum = 0.0
    weight_sum = 0.0
    for shot in SHOT_TYPES:
        entry = metrics["byShot"][shot]
        value = entry.get("poissonLogScore")
        weight = float(entry.get("weightSum") or 0.0)
        if value is not None and weight > 0:
            score_sum += float(value) * weight
            weight_sum += weight
    return score_sum, weight_sum


def _pooled_conversion_score_from_metrics(metrics):
    score_sum = 0.0
    weight_sum = 0.0
    for shot in SHOT_TYPES:
        entry = metrics["byShot"][shot]
        value = entry.get("binomialLogScore")
        weight = float(entry.get("weightSum") or 0.0)
        if value is not None and weight > 0:
            score_sum += float(value) * weight
            weight_sum += weight
    return score_sum, weight_sum


def tune_heads_on_folds(dataset, *, folds=(5, 6), grid=DEFAULT_TUNING_GRID,
                        feature_columns=None, scoring_weights=None,
                        progress=None):
    """Tune attempt/conversion HGB grids and dispersion on shared dev folds.

    Only held-out validation rows from the requested shared rolling folds are
    used for selection; reserved diagnostic outcomes are never touched.
    Attempt and conversion hyperparameters are selected independently by
    pooled weighted held-out Poisson count log score and Binomial conversion
    log score.  Dispersion Gamma shapes and Beta concentrations (including
    role shrinkage) are then tuned on the selected held-out predictions pooled
    across those folds.
    """
    columns = _validate_feature_columns(feature_columns
                                        or _dataset_feature_columns(dataset))
    _dataset_feature_columns(dataset)
    matrix = _dataset_feature_matrix(dataset)
    cases = dataset["cases"]
    outcomes = dataset["outcomes"]
    fold_specs = []
    for fold in folds:
        spec = next((dict(item) for item in mf.ROLLING_FOLDS
                     if int(item.get("fold", -1)) == int(fold)), None)
        if spec is None:
            raise ValueError(f"unknown rolling fold: {fold!r}")
        fold_specs.append(spec)
    grid_list = []
    for combo in grid:
        merged = _complete_hgb_params(combo)
        grid_list.append({
            "comboIndex": len(grid_list),
            "overrides": {key: combo[key] for key in
                          ("max_leaf_nodes", "min_samples_leaf") if key in combo},
            "params": merged,
        })
    grid_results = []
    fold_diagnostics = []
    rate_cache = {}
    prob_cache = {}
    fold_obs_cache = {}
    for spec in fold_specs:
        fold_number = int(spec["fold"])
        train_start = mf.SPLIT_TRAINING[0]
        train_end = str(spec["trainEnd"])[:10]
        val_start = str(spec["validationStart"])[:10]
        val_end = str(spec["validationEnd"])[:10]
        train_indices = [
            i for i, case in enumerate(cases)
            if train_start <= str(case.get("targetDate", ""))[:10] <= train_end]
        val_indices = [
            i for i, case in enumerate(cases)
            if val_start <= str(case.get("targetDate", ""))[:10] <= val_end]
        train_obs = build_shooting_observations(
            [cases[i] for i in train_indices], outcomes,
            feature_columns=columns, feature_matrix=matrix,
            feature_row_indices=train_indices)
        val_obs = build_shooting_observations(
            [cases[i] for i in val_indices], outcomes,
            feature_columns=columns, feature_matrix=matrix,
            feature_row_indices=val_indices)
        if val_obs["X"].shape[0] == 0:
            raise ValueError(
                f"fold {fold_number} has no eligible validation observations")
        fold_obs_cache[fold_number] = val_obs
        fold_diagnostics.append({
            "fold": fold_number,
            "trainStart": train_start, "trainEnd": train_end,
            "validationStart": val_start, "validationEnd": val_end,
            "trainInputCases": len(train_indices),
            "validationInputCases": len(val_indices),
            "trainDiagnostics": train_obs["diagnostics"],
            "validationDiagnostics": val_obs["diagnostics"],
        })
        if progress is not None:
            progress({"phase": "fold_loaded", "fold": fold_number,
                      "trainEligible": train_obs["X"].shape[0],
                      "validationEligible": val_obs["X"].shape[0]})
        for combo_info in grid_list:
            combo_index = combo_info["comboIndex"]
            params = combo_info["params"]
            import time
            started = time.time()
            attempt_heads = {}
            for index, shot in enumerate(SHOT_TYPES):
                attempt_heads[shot] = fit_attempt_head(
                    train_obs["X"], train_obs["attempts"][:, index],
                    train_obs["minutes"], train_obs["weights"], shot,
                    feature_columns=columns, params=params)
            attempt_seconds = time.time() - started
            started = time.time()
            conversion_heads = {}
            for index, shot in enumerate(SHOT_TYPES):
                conversion_heads[shot] = fit_conversion_head(
                    train_obs["X"], train_obs["makes"][:, index],
                    train_obs["attempts"][:, index], train_obs["weights"],
                    shot, feature_columns=columns, params=params)
            conversion_seconds = time.time() - started
            prediction = predict_head_rates(
                attempt_heads, conversion_heads, val_obs["X"], columns)
            rates = prediction["rates"]
            probs = prediction["probabilities"]
            rate_cache[(combo_index, fold_number)] = rates
            prob_cache[(combo_index, fold_number)] = probs
            count_metrics = count_head_metrics(
                val_obs, rates, gamma_shapes={shot: math.inf for shot in SHOT_TYPES})
            conv_metrics = conversion_head_metrics(
                val_obs, probs,
                beta_concentrations={shot: math.inf for shot in SHOT_TYPES})
            grid_results.append({
                "comboIndex": combo_index,
                "fold": fold_number,
                "overrides": combo_info["overrides"],
                "params": params,
                "attemptFitSeconds": round(attempt_seconds, 3),
                "conversionFitSeconds": round(conversion_seconds, 3),
                "attemptValidation": {
                    "poissonLogScorePooled": count_metrics["pooled"]["poissonLogScore"],
                    "byShot": {
                        shot: {
                            "poissonLogScore": count_metrics["byShot"][shot]["poissonLogScore"],
                            "weightSum": count_metrics["byShot"][shot]["weightSum"],
                            "biasPredictedMinusActual": count_metrics["byShot"][shot]["biasPredictedMinusActual"],
                            "mae": count_metrics["byShot"][shot]["mae"],
                        } for shot in SHOT_TYPES},
                },
                "conversionValidation": {
                    "binomialLogScorePooled": conv_metrics["pooled"]["binomialLogScore"],
                    "byShot": {
                        shot: {
                            "binomialLogScore": conv_metrics["byShot"][shot]["binomialLogScore"],
                            "weightSum": conv_metrics["byShot"][shot]["weightSum"],
                            "attemptWeightSum": conv_metrics["byShot"][shot]["attemptWeightSum"],
                            "probabilityBiasAttemptWeighted": conv_metrics["byShot"][shot]["probabilityBiasAttemptWeighted"],
                            "weightedPredictedProbability": conv_metrics["byShot"][shot]["weightedPredictedProbability"],
                            "weightedActualConversion": conv_metrics["byShot"][shot]["weightedActualConversion"],
                        } for shot in SHOT_TYPES},
                },
                "attemptHeadFallbacks": {
                    shot: attempt_heads[shot]["fallback"] for shot in SHOT_TYPES},
                "conversionHeadFallbacks": {
                    shot: conversion_heads[shot]["fallback"] for shot in SHOT_TYPES},
            })
            if progress is not None:
                progress({"phase": "combo_fold_fitted", "fold": fold_number,
                          "comboIndex": combo_index,
                          "attemptLogScore": count_metrics["pooled"]["poissonLogScore"],
                          "conversionLogScore": conv_metrics["pooled"]["binomialLogScore"]})
            del attempt_heads, conversion_heads, prediction
    combo_summary = []
    for combo_info in grid_list:
        combo_index = combo_info["comboIndex"]
        attempt_num = attempt_den = 0.0
        conv_num = conv_den = 0.0
        for entry in grid_results:
            if entry["comboIndex"] != combo_index:
                continue
            num, den = _pooled_attempt_score_from_metrics(
                {"byShot": entry["attemptValidation"]["byShot"]})
            attempt_num += num
            attempt_den += den
            num, den = _pooled_conversion_score_from_metrics(
                {"byShot": entry["conversionValidation"]["byShot"]})
            conv_num += num
            conv_den += den
        attempt_score = attempt_num / attempt_den if attempt_den > 0 else None
        conv_score = conv_num / conv_den if conv_den > 0 else None
        combo_summary.append({
            "comboIndex": combo_index,
            "overrides": combo_info["overrides"],
            "params": combo_info["params"],
            "pooledAttemptPoissonLogScore": attempt_score,
            "pooledConversionBinomialLogScore": conv_score,
        })
    if not combo_summary:
        raise ValueError("empty tuning grid")
    best_attempt = max(
        combo_summary, key=lambda item: (
            item["pooledAttemptPoissonLogScore"] if item["pooledAttemptPoissonLogScore"]
            is not None else -math.inf, -item["comboIndex"]))
    best_conversion = max(
        combo_summary, key=lambda item: (
            item["pooledConversionBinomialLogScore"] if item[
                "pooledConversionBinomialLogScore"] is not None else -math.inf,
            -item["comboIndex"]))
    attempt_ci = int(best_attempt["comboIndex"])
    conversion_ci = int(best_conversion["comboIndex"])
    # Pool held-out validation predictions for dispersion tuning.
    val_obs_list = [fold_obs_cache[int(spec["fold"])] for spec in fold_specs]
    combined = _concat_validation_observations(val_obs_list)
    combined_rates = np.vstack([
        rate_cache[(attempt_ci, int(spec["fold"]))] for spec in fold_specs])
    combined_probs = np.vstack([
        prob_cache[(conversion_ci, int(spec["fold"]))] for spec in fold_specs])
    gamma_tuning = tune_gamma_dispersion(
        combined["attempts"], combined_rates, combined["minutes"],
        combined["weights"], combined["roles"],
        outcome_ids=combined["outcome_ids"])
    beta_tuning = tune_beta_concentration(
        combined["makes"], combined["attempts"], combined_probs,
        combined["weights"], combined["roles"],
        outcome_ids=combined["outcome_ids"])
    dispersion_tuning = {
        "basis": "held-out shared development rolling folds 5 and 6 predictions only",
        "folds": [int(spec["fold"]) for spec in fold_specs],
        "validationCases": int(combined["attempts"].shape[0]),
        "gammaShapes": _encode_map(gamma_tuning["gammaShapes"]),
        "gammaShapeByRole": _encode_role_map(gamma_tuning["gammaShapeByRole"]),
        "globalPooledShape": _encode_dispersion_value(
            gamma_tuning["globalPooledShape"]),
        "gamma": _json_safe(gamma_tuning),
        "betaConcentrations": _encode_map(beta_tuning["betaConcentrations"]),
        "betaConcentrationByRole": _encode_role_map(
            beta_tuning["betaConcentrationByRole"]),
        "globalPooledConcentration": _encode_dispersion_value(
            beta_tuning["globalPooledConcentration"]),
        "beta": _json_safe(beta_tuning),
        "roleShrinkage": {
            "minGroupEss": MIN_GROUP_ESS,
            "minGroupLogScoreGain": MIN_GROUP_LOGSCORE_GAIN,
            "underdispersionRule": "Poisson/Binomial preferred when weighted Pearson dispersion <= 1.0 or tie",
        },
    }
    summary = {
        "tuningVersion": "part2-task5-shooting-tuning-1",
        "candidateId": CANDIDATE_ID,
        "shootingVersion": SHOOTING_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "datasetVersion": mf.DATASET_VERSION,
        "featureColumnsSha256": mr.canonical_sha256(list(columns)),
        "folds": [int(spec["fold"]) for spec in fold_specs],
        "foldRules": [
            {key: spec[key] for key in
             ("fold", "trainEnd", "validationStart", "validationEnd")}
            for spec in fold_specs],
        "defaultHgbParams": _complete_hgb_params(),
        "initialHgbSettings": dict(DEFAULT_HGB_PARAMS),
        "grid": [info["overrides"] for info in grid_list],
        "scoringVersion": model_module.scoring_version(
            scoring_weights or mr.PRIMARY_WEIGHTS),
        "selectionRule": (
            "attempt heads maximize pooled case-weight-weighted held-out Poisson "
            "count log score across folds 5-6 and three shot types; conversion "
            "heads maximize pooled case-weight-weighted held-out Binomial log "
            "score across folds 5-6 and three shot types; dispersion tuned on "
            "selected held-out predictions; reserved diagnostic never used"),
        "foldDiagnostics": fold_diagnostics,
        "gridSummary": combo_summary,
        "gridResults": grid_results,
        "selectedAttemptCombo": attempt_ci,
        "selectedAttemptParams": best_attempt["params"],
        "selectedAttemptOverrides": best_attempt["overrides"],
        "selectedAttemptPooledPoissonLogScore": best_attempt[
            "pooledAttemptPoissonLogScore"],
        "selectedConversionCombo": conversion_ci,
        "selectedConversionParams": best_conversion["params"],
        "selectedConversionOverrides": best_conversion["overrides"],
        "selectedConversionPooledBinomialLogScore": best_conversion[
            "pooledConversionBinomialLogScore"],
        "dispersionTuning": dispersion_tuning,
        "reservedDiagnosticUsedForTuning": False,
    }
    return _json_safe(summary)


def _compact_tuning_selection(tuning):
    if not tuning:
        return None
    dispersion = tuning.get("dispersionTuning") or {}
    selection = {
        "tuningVersion": tuning.get("tuningVersion"),
        "folds": tuning.get("folds"),
        "selectionRule": tuning.get("selectionRule"),
        "selectedAttemptCombo": tuning.get("selectedAttemptCombo"),
        "selectedAttemptParams": tuning.get("selectedAttemptParams"),
        "selectedAttemptPooledPoissonLogScore": tuning.get(
            "selectedAttemptPooledPoissonLogScore"),
        "selectedConversionCombo": tuning.get("selectedConversionCombo"),
        "selectedConversionParams": tuning.get("selectedConversionParams"),
        "selectedConversionPooledBinomialLogScore": tuning.get(
            "selectedConversionPooledBinomialLogScore"),
        "reservedDiagnosticUsedForTuning": tuning.get(
            "reservedDiagnosticUsedForTuning", False),
        "dispersionTuning": {
            "basis": dispersion.get("basis"),
            "folds": dispersion.get("folds"),
            "validationCases": dispersion.get("validationCases"),
            "gammaShapes": dispersion.get("gammaShapes"),
            "gammaShapeByRole": dispersion.get("gammaShapeByRole"),
            "globalPooledShape": dispersion.get("globalPooledShape"),
            "betaConcentrations": dispersion.get("betaConcentrations"),
            "betaConcentrationByRole": dispersion.get(
                "betaConcentrationByRole"),
            "globalPooledConcentration": dispersion.get(
                "globalPooledConcentration"),
            "roleShrinkage": dispersion.get("roleShrinkage"),
        },
    }
    return _json_safe(selection)


def fit_final_candidate(dataset, *, tuning=None, scoring_weights=None,
                        training_cutoff=None, progress=None):
    """Fit final shooting heads on the shared training split only."""
    columns = _dataset_feature_columns(dataset)
    matrix = _dataset_feature_matrix(dataset)
    cases = dataset["cases"]
    outcomes = dataset["outcomes"]
    training_indices = [
        i for i, case in enumerate(cases)
        if case.get("split") == "training"]
    if not training_indices:
        raise ValueError("dataset contains no training-split cases")
    obs = build_shooting_observations(
        [cases[i] for i in training_indices], outcomes,
        feature_columns=columns, feature_matrix=matrix,
        feature_row_indices=training_indices)
    if obs["X"].shape[0] == 0:
        raise ValueError("no eligible training observations")
    tuning = tuning or {}
    dispersion = tuning.get("dispersionTuning") or {}
    attempt_params = tuning.get("selectedAttemptParams")
    conversion_params = tuning.get("selectedConversionParams")
    gamma_shapes = dispersion.get("gammaShapes")
    gamma_by_role = dispersion.get("gammaShapeByRole")
    beta_concentrations = dispersion.get("betaConcentrations")
    beta_by_role = dispersion.get("betaConcentrationByRole")
    cutoff = training_cutoff
    if cutoff is None or not str(cutoff):
        # Use the latest eligible training observation date as explicit cutoff.
        cutoff = max(obs["dates"]) if obs["dates"] else "unspecified"
    cutoff = str(cutoff)
    candidate = ShootingHeads(
        feature_columns=columns,
        attempt_hgb_params=attempt_params or DEFAULT_HGB_PARAMS,
        conversion_hgb_params=conversion_params or DEFAULT_HGB_PARAMS,
        gamma_shapes=gamma_shapes,
        beta_concentrations=beta_concentrations,
        gamma_by_role=gamma_by_role,
        beta_by_role=beta_by_role,
        source_versions={
            "featureVersion": mf.FEATURE_VERSION,
            "datasetVersion": mf.DATASET_VERSION,
            "trainingSplit": "training",
            "tuningVersion": tuning.get("tuningVersion") if tuning else None,
            "dispersionBasis": "development_folds_5_6" if tuning else "untuned_defaults",
        },
        training_cutoff=cutoff,
        scoring_weights=scoring_weights,
        dispersion_tuning=_compact_tuning_selection(tuning))
    candidate.fit(
        [cases[i] for i in training_indices], outcomes,
        feature_columns=columns, scoring_weights=scoring_weights,
        training_cutoff=cutoff, feature_matrix=matrix,
        feature_row_indices=training_indices)
    if progress is not None:
        progress({"phase": "final_fitted",
                  "trainingEligible": obs["X"].shape[0],
                  "trainingCutoff": cutoff})
    return candidate


def evaluate_shooting_candidate(candidate, dataset,
                                splits=("development", "reserved_diagnostic"),
                                *, bootstrap_replicates=1000,
                                scoring_weights=None):
    """Evaluate each head separately against frozen baselines on matched rows."""
    _dataset_feature_columns(dataset)
    matrix = _dataset_feature_matrix(dataset)
    cases = dataset["cases"]
    outcomes = dataset["outcomes"]
    columns = tuple(candidate.feature_columns)
    output = {
        "evaluationVersion": "part2-task5-shooting-evaluation-1",
        "candidateId": candidate.candidateId,
        "candidateVersion": candidate.candidateVersion,
        "shootingVersion": getattr(candidate, "shootingVersion", SHOOTING_VERSION),
        "trainingCutoff": candidate.training_cutoff,
        "featureVersion": mf.FEATURE_VERSION,
        "scoringVersion": model_module.scoring_version(
            scoring_weights or candidate.scoring_weights or mr.PRIMARY_WEIGHTS),
        "bootstrapSeed": int(mr.BOOTSTRAP_SEED),
        "bootstrapReplicates": int(bootstrap_replicates),
        "protocol": (
            "head-level conditional diagnostics on matched played positive-exposure "
            "cases; realized minutes/attempts grade counts/conversion only and "
            "never enter candidate.predict; candidate prediction uses shared "
            "sampled exposure in replay/fixture output"),
        "gammaShapes": _encode_map(candidate.gamma_shapes),
        "gammaShapeByRole": _encode_role_map(candidate.gamma_by_role),
        "betaConcentrations": _encode_map(candidate.beta_concentrations),
        "betaConcentrationByRole": _encode_role_map(candidate.beta_by_role),
        "headFallbackFlags": {
            shot: {
                "attempt": bool(candidate.attempt_heads[shot].get("fallback")),
                "conversion": bool(candidate.conversion_heads[shot].get("fallback")),
            } for shot in SHOT_TYPES},
        "splits": {},
    }
    for split in splits:
        split_indices = [
            i for i, case in enumerate(cases) if case.get("split") == split]
        if not split_indices:
            raise ValueError(f"no cases found for split: {split!r}")
        obs = build_shooting_observations(
            [cases[i] for i in split_indices], outcomes,
            feature_columns=columns, feature_matrix=matrix,
            feature_row_indices=split_indices)
        split_entry = {
            "split": split,
            "diagnostics": obs["diagnostics"],
            "dateMin": min((o for o in obs["dates"]), default=None),
            "dateMax": max((o for o in obs["dates"]), default=None),
        }
        if obs["X"].shape[0] == 0 or not obs["dates"]:
            split_entry["error"] = "no_eligible_observations"
            output["splits"][split] = split_entry
            continue
        prediction = candidate.predict_rates(obs["X"], roles=obs["roles"])
        rates = prediction["rates"]
        probs = prediction["probabilities"]
        evaluation = evaluate_candidate_and_baselines(
            obs, rates, probs,
            pooled_rates=candidate.pooled_rates,
            pooled_conversions=candidate.pooled_conversions,
            feature_columns=columns,
            gamma_shapes=candidate.gamma_shapes,
            gamma_by_role=candidate.gamma_by_role,
            beta_concentrations=candidate.beta_concentrations,
            beta_by_role=candidate.beta_by_role,
            bootstrap_replicates=bootstrap_replicates)
        split_entry.update({
            "eligibleObservations": int(obs["X"].shape[0]),
            "distinctOutcomes": len(set(obs["outcome_ids"])),
            "roleCounts": dict(Counter(str(role) for role in obs["roles"])),
            "evaluation": evaluation,
        })
        output["splits"][split] = split_entry
    return _json_safe(output)


def generate_fixture_output(candidate, dataset, case_id, exposure, *,
                            scoring_weights=None):
    """Generate and validate deterministic fixture output from shared exposure."""
    mr.validate_exposure_fixture(exposure)
    matches = [case for case in dataset["cases"] if case.get("caseId") == case_id]
    if len(matches) != 1:
        raise ValueError(f"fixture case not found or not unique: {case_id!r}")
    case = matches[0]
    weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    draw_count = int(exposure["drawCount"])
    seed = int(case.get("seed", exposure.get("seed", 0)))
    output = candidate.predict(
        case, draw_count=draw_count, seed=seed, scoring_weights=weights,
        metadata={"exposure": exposure})
    component = {
        "contractVersion": mr.COMPONENT_CONTRACT_VERSION,
        "caseId": case["caseId"], "outcomeId": case["outcomeId"],
        "playerId": case["playerId"], "gameId": case["gameId"],
        "origin": case["origin"], "scoringVersion": output["scoringVersion"],
        "scenarioIds": output["scenarioIds"],
        "boxScoreDraws": output["boxScoreDraws"],
        "minutesDraws": output["minutesDraws"],
        "provenance": output["provenance"],
        "seed": output["seed"],
    }
    mr.validate_component_output(
        component,
        expected_identity={
            "caseId": case["caseId"], "outcomeId": case["outcomeId"],
            "playerId": case["playerId"], "gameId": case["gameId"],
            "origin": case["origin"]},
        expected_draw_count=draw_count,
        scenario_ids=exposure["scenarioIds"],
        expected_seed=seed)
    mr.validate_candidate_output(
        output, case, draw_count=draw_count, scoring_weights=weights,
        expected_seed=seed, allow_rescore=False)
    return _json_safe(output)


def _write_json_file(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")


# ---------------------------------------------------------------------------
# A09b fold-specific OOF runner, earlier-OOF dispersion calibration, exports
def _resolve_fold_specs(folds=None):
    raw = list(mf.ROLLING_FOLDS) if folds is None else list(folds)
    specs = []
    seen = set()
    for item in raw:
        if isinstance(item, dict):
            if item.get("fold") in (None, ""):
                raise ValueError("fold specification requires fold number")
            spec = _rolling_fold_spec(item.get("fold"))
            supplied = {
                "fold": int(item.get("fold")),
                "trainEnd": str(item.get("trainEnd", spec["trainEnd"]))[:10],
                "validationStart": str(
                    item.get("validationStart", spec["validationStart"]))[:10],
                "validationEnd": str(
                    item.get("validationEnd", spec["validationEnd"]))[:10],
            }
            if supplied != spec:
                raise ValueError(
                    f"fold {spec['fold']} specification disagrees with frozen "
                    f"rolling folds: {supplied} != {spec}")
        else:
            spec = _rolling_fold_spec(item)
        if spec["fold"] in seen:
            raise ValueError(f"duplicate fold requested: {spec['fold']}")
        seen.add(spec["fold"])
        specs.append(spec)
    specs.sort(key=lambda item: (item["validationStart"], item["fold"]))
    return specs


def _dataset_inputs(dataset_or_cases, outcomes=None):
    feature_matrix = None
    if isinstance(dataset_or_cases, dict) and "cases" in dataset_or_cases:
        dataset = dataset_or_cases
        cases = list(dataset.get("cases") or [])
        outcomes_map = dataset.get("outcomes") if outcomes is None else outcomes
        raw_matrix = dataset.get("features")
        if isinstance(raw_matrix, np.ndarray) and raw_matrix.ndim == 2 \
                and raw_matrix.shape[0] == len(cases):
            feature_matrix = raw_matrix
    else:
        cases = list(dataset_or_cases or [])
        outcomes_map = outcomes
    if isinstance(outcomes_map, dict):
        outcomes_dict = {str(key): value for key, value in outcomes_map.items()}
    elif outcomes_map is None:
        outcomes_dict = {}
    else:
        outcomes_dict = {}
        for item in outcomes_map:
            if isinstance(item, dict) and item.get("outcomeId") is not None:
                outcomes_dict[str(item["outcomeId"])] = item
    return cases, outcomes_dict, feature_matrix


def _case_input_category(case):
    """Delegate to the shared canonical provenance + origin-universe classifier."""
    classification = mr._classify_case_input(case)
    return classification.get("category"), classification.get("validation")


def _per_outcome_weights(outcome_ids):
    ids = [str(oid) for oid in outcome_ids]
    counts = Counter(ids)
    return np.asarray([1.0 / float(counts[oid]) for oid in ids], dtype=float)


def _apply_obs_weights(obs, weights):
    weights = np.asarray(weights, dtype=float)
    if weights.shape != np.asarray(obs["weights"]).shape:
        raise ValueError("observation weights shape mismatch")
    obs["weights"] = weights
    diag = obs.setdefault("diagnostics", {})
    attempts = np.asarray(obs["attempts"], dtype=np.int64)
    makes = np.asarray(obs["makes"], dtype=np.int64)
    minutes = np.asarray(obs["minutes"], dtype=float)
    diag["weightedObservations"] = float(weights.sum())
    diag["weightedExposureMinutes"] = float(np.dot(weights, minutes))
    diag["weightedAttemptsByShot"] = {
        shot: float(np.dot(attempts[:, index], weights))
        for index, shot in enumerate(SHOT_TYPES)}
    diag["weightedMakesByShot"] = {
        shot: float(np.dot(makes[:, index], weights))
        for index, shot in enumerate(SHOT_TYPES)}
    diag["weightedZeroAttemptsByShot"] = {
        shot: float(weights[attempts[:, index] == 0].sum())
        for index, shot in enumerate(SHOT_TYPES)}
    diag["weightRule"] = (
        "per-outcome included origins sum to 1 after eligible filter")
    grouped = defaultdict(float)
    for oid, weight in zip(obs.get("outcome_ids") or [], weights):
        grouped[str(oid)] += float(weight)
    diag["allOutcomeWeightSumsOne"] = bool(
        grouped and all(abs(value - 1.0) <= 1e-9 for value in grouped.values()))
    diag["weightedOutcomeCount"] = int(len(grouped))
    if len(grouped) <= 200:
        diag["perOutcomeWeightSums"] = {
            oid: round(value, 12) for oid, value in sorted(grouped.items())}
    return obs


def _build_obs_from_items(items, outcomes, columns, feature_matrix):
    if not items:
        return build_shooting_observations(
            [], outcomes, feature_columns=columns,
            feature_matrix=feature_matrix,
            feature_row_indices=[]) if feature_matrix is not None else \
            build_shooting_observations([], outcomes, feature_columns=columns)
    sub_cases = [item[1] for item in items]
    row_indices = [int(item[0]) for item in items]
    return build_shooting_observations(
        sub_cases, outcomes, feature_columns=columns,
        feature_matrix=feature_matrix,
        feature_row_indices=row_indices if feature_matrix is not None else None)


def _concat_obs(obs_list):
    if not obs_list:
        return {
            "X": np.zeros((0, len(mf.FEATURE_COLUMNS)), dtype=np.float32),
            "feature_columns": tuple(mf.FEATURE_COLUMNS),
            "weights": np.zeros(0, dtype=float),
            "minutes": np.zeros(0, dtype=float),
            "attempts": np.zeros((0, len(SHOT_TYPES)), dtype=np.int64),
            "makes": np.zeros((0, len(SHOT_TYPES)), dtype=np.int64),
            "roles": np.asarray([], dtype=object),
            "outcome_ids": [], "case_ids": [], "dates": [],
            "seeds": np.zeros(0, dtype=np.uint64),
        }
    return {
        "X": np.vstack([item["X"] for item in obs_list]),
        "feature_columns": tuple(obs_list[0]["feature_columns"]),
        "weights": np.concatenate([item["weights"] for item in obs_list]),
        "minutes": np.concatenate([item["minutes"] for item in obs_list]),
        "attempts": np.vstack([item["attempts"] for item in obs_list]),
        "makes": np.vstack([item["makes"] for item in obs_list]),
        "roles": np.concatenate([item["roles"] for item in obs_list]),
        "outcome_ids": [value for item in obs_list for value in item["outcome_ids"]],
        "case_ids": [value for item in obs_list for value in item["case_ids"]],
        "dates": [value for item in obs_list for value in item["dates"]],
        "seeds": np.concatenate([item["seeds"] for item in obs_list]),
    }


def _compact_fit_manifest_summary(fit_manifest):
    if not isinstance(fit_manifest, dict):
        return None
    ids = list(fit_manifest.get("trainingOutcomeIds") or [])
    return {
        "fitManifestVersion": fit_manifest.get("fitManifestVersion"),
        "fitInformationCutoff": fit_manifest.get("fitInformationCutoff"),
        "fitInformationCutoffBoundary": fit_manifest.get(
            "fitInformationCutoffBoundary"),
        "fitInformationCutoffLatestIncludedDate": fit_manifest.get(
            "fitInformationCutoffLatestIncludedDate"),
        "calibrationInformationCutoff": fit_manifest.get(
            "calibrationInformationCutoff"),
        "maxInputAvailability": fit_manifest.get("maxInputAvailability"),
        "maxInputAvailabilityEvidenceQuality": fit_manifest.get(
            "maxInputAvailabilityEvidenceQuality"),
        "trainingOutcomeCount": len(ids),
        "trainingOutcomeIdsSha256": mr.canonical_sha256(sorted(ids)),
        "trainingOutcomeDateRange": fit_manifest.get("trainingOutcomeDateRange"),
        "modelVersion": fit_manifest.get("modelVersion"),
        "calibrationVersion": fit_manifest.get("calibrationVersion"),
        "preprocessingVersion": fit_manifest.get("preprocessingVersion"),
        "fitType": fit_manifest.get("fitType"),
        "executionTimestamp": fit_manifest.get("executionTimestamp"),
        "authoritative": bool(fit_manifest.get("authoritative")),
        "artifactCutoffs": fit_manifest.get("artifactCutoffs"),
        "fitManifestSha256": mr.canonical_sha256(fit_manifest),
    }


def _build_evidence_summary(snapshot, fit_manifest, scoring_weights,
                            evidence_kind, synthetic_only, not_real_evidence):
    snapshot_counts = (snapshot or {}).get("counts") or {}
    provisional = (snapshot or {}).get("provisionalScoringCohort") or {}
    diagnostic = (snapshot or {}).get("diagnosticCohort") or {}
    return {
        "evidenceKind": evidence_kind,
        "syntheticOnly": bool(synthetic_only),
        "notRealEvidence": bool(not_real_evidence),
        "authoritativePointInTime": bool(
            (fit_manifest or {}).get("authoritative")),
        "authoritativeLabels": bool((snapshot or {}).get("authoritative")),
        "trainingLabelSnapshotSha256": (snapshot or {}).get("snapshotSha256"),
        "trainingLabelSnapshotVersion": (snapshot or {}).get(
            "snapshotVersion"),
        "labelSource": ((snapshot or {}).get("source")
                        or ((snapshot or {}).get("selectionPolicy") or {}).get(
                            "asOf")
                        or "appearance_revisions_as_of_fit_cutoff"),
        "snapshotCounts": _json_safe(snapshot_counts),
        "provisionalScoringOutcomeCount": int(
            len(provisional.get("outcomeIds") or [])),
        "provisionalScoringExcludedFromTraining": True,
        "diagnosticCohortOutcomeCount": int(
            len(diagnostic.get("outcomeIds") or [])),
        "scoringVersion": model_module.scoring_version(scoring_weights),
        "disciplineRequired": grading_evidence.is_discipline_required(
            scoring_weights),
        "provisionalPolicy": (
            "verified played outcomes with unverified required discipline "
            "are excluded from authoritative training labels and reported in "
            "the separate provisional cohort"),
    }


def _default_oof_calibration(cutoff_value, cutoff_res, reason,
                             extra=None):
    shapes = {shot: math.inf for shot in SHOT_TYPES}
    concentrations = {shot: math.inf for shot in SHOT_TYPES}
    result = {
        "version": FOLD_CALIBRATION_VERSION,
        "basis": "earlier_out_of_fold_predictions_known_at_fit_cutoff",
        "earlierFoldOnly": True,
        "currentOrLaterFoldUsed": False,
        "fitCutoff": cutoff_value,
        "fitCutoffBoundary": cutoff_res["boundary"],
        "latestAllowedInputAvailability": cutoff_res[
            "latestAllowedInputAvailability"],
        "sourceFolds": [],
        "foldContributions": [],
        "validationObservations": 0,
        "validationOutcomes": 0,
        "maxLabelAvailability": None,
        "allLabelsKnownAtFoldCutoff": True,
        "defaultsApplied": True,
        "reason": reason,
        "gammaShapes": _encode_map(shapes),
        "gammaShapeByRole": _encode_role_map({shot: {} for shot in SHOT_TYPES}),
        "betaConcentrations": _encode_map(concentrations),
        "betaConcentrationByRole": _encode_role_map(
            {shot: {} for shot in SHOT_TYPES}),
        "globalPooledShape": _encode_dispersion_value(math.inf),
        "globalPooledConcentration": _encode_dispersion_value(math.inf),
        "roleShrinkage": {
            "minGroupEss": MIN_GROUP_ESS,
            "minGroupLogScoreGain": MIN_GROUP_LOGSCORE_GAIN,
            "underdispersionRule": (
                "Poisson/Binomial preferred when weighted Pearson dispersion "
                "<= 1.0 or tie"),
        },
        "usesOutcomeTargetsForDispersionOnly": True,
        "weightingRule": (
            "per earlier fold, per-outcome accepted origins sum to 1"),
        "note": (
            "No earlier out-of-fold predictions with outcome labels known at "
            "this fold cutoff were available; frozen Poisson/Binomial defaults "
            "used explicitly. No current/later fold outcome was consulted."),
    }
    if extra:
        result.update(extra)
    return result


def _collect_earlier_oof_calibration(*, current_fold, prior_folds, work_cases,
                                     snapshot, columns, feature_matrix,
                                     scoring_weights, require_authoritative,
                                     cutoff_value, cutoff_res,
                                     cutoff_boundary_dt):
    snapshot_outcomes = snapshot.get("outcomes") or {}
    contributions = []
    obs_parts = []
    rate_parts = []
    prob_parts = []
    max_label_availability = None
    skipped = Counter()
    for prior in prior_folds:
        prior_fold = int(prior["fold"])
        prior_block = prior["block"]
        prior_candidate = prior["candidate"]
        validation_start = str(prior_block.get("validationStart"))[:10]
        validation_end = str(prior_block.get("validationEnd"))[:10]
        entries = ((prior_block.get("validation") or {}).get("entries") or [])
        entry_weights = {}
        if entries:
            for entry in entries:
                if isinstance(entry, dict) and entry.get("caseId"):
                    try:
                        entry_weights[str(entry["caseId"])] = float(
                            entry.get("weight"))
                    except (TypeError, ValueError):
                        entry_weights[str(entry["caseId"])] = None
            selected_items = [
                (index, case) for index, case in enumerate(work_cases)
                if str(case.get("caseId")) in entry_weights]
        else:
            selected_items = [
                (index, case) for index, case in enumerate(work_cases)
                if validation_start <= str(case.get("targetDate", ""))[:10]
                <= validation_end]
        filtered_items = []
        for index, case in selected_items:
            oid = str(case.get("outcomeId"))
            if oid not in snapshot_outcomes:
                skipped["outcome_not_known_at_fold_cutoff"] += 1
                continue
            try:
                origin_iso = replay.canonical_origin(case.get("origin"))
            except ValueError:
                skipped["invalid_origin"] += 1
                continue
            origin_dt = replay.parse_timestamp(origin_iso)
            if origin_dt >= cutoff_boundary_dt:
                skipped["case_origin_not_before_fold_cutoff"] += 1
                continue
            prior_cutoff = prior.get("fitCutoffBoundary")
            if prior_cutoff and origin_dt <= replay.parse_timestamp(prior_cutoff):
                raise ValueError(
                    f"fold {current_fold}: earlier fold {prior_fold} validation "
                    f"case origin {origin_iso} is not after the earlier fold fit "
                    "cutoff; refusing non-OOF calibration evidence")
            category, _validation = _case_input_category(case)
            if category == "authoritative":
                pass
            elif category == "diagnostic_non_authoritative" \
                    and not require_authoritative:
                pass
            else:
                skipped[f"input_{category}"] += 1
                continue
            filtered_items.append((index, case))
        if not filtered_items:
            continue
        obs = _build_obs_from_items(
            filtered_items, snapshot_outcomes, columns, feature_matrix)
        if obs["X"].shape[0] == 0:
            continue
        obs = _apply_obs_weights(
            obs, _per_outcome_weights(obs["outcome_ids"]))
        prediction = prior_candidate.predict_rates(
            obs["X"], roles=obs["roles"])
        rates = np.asarray(prediction["rates"], dtype=float)
        probs = np.asarray(prediction["probabilities"], dtype=float)
        if rates.shape != obs["attempts"].shape or probs.shape != obs["attempts"].shape:
            raise ValueError(
                "earlier fold OOF prediction shapes disagree with observations")
        availabilities = []
        for outcome_id in obs["outcome_ids"]:
            outcome = snapshot_outcomes.get(str(outcome_id)) or {}
            provenance = outcome.get("revisionProvenance") or {}
            raw_available = provenance.get("availableAt") \
                or outcome.get("revisionKnownFrom")
            if raw_available not in (None, ""):
                availabilities.append(replay.canonical_timestamp(
                    raw_available, label="calibration label availability"))
        contribution_max = (
            max(availabilities, key=replay.parse_timestamp)
            if availabilities else None)
        if contribution_max is not None:
            if replay.parse_timestamp(contribution_max) > replay.parse_timestamp(
                    cutoff_res["latestAllowedInputAvailability"]):
                raise ValueError(
                    f"fold {current_fold}: earlier OOF calibration label "
                    f"availability {contribution_max} exceeds fold cutoff "
                    f"{cutoff_value}")
            if max_label_availability is None or replay.parse_timestamp(
                    contribution_max) > replay.parse_timestamp(
                        max_label_availability):
                max_label_availability = contribution_max
        contributions.append({
            "fold": prior_fold,
            "validationCaseCount": len(filtered_items),
            "eligibleObservations": int(obs["X"].shape[0]),
            "distinctOutcomes": len(set(obs["outcome_ids"])),
            "targetDateMin": min(obs["dates"]) if obs["dates"] else None,
            "targetDateMax": max(obs["dates"]) if obs["dates"] else None,
            "outcomeIdsSha256": mr.canonical_sha256(
                sorted(set(str(item) for item in obs["outcome_ids"]))),
            "caseIdsSha256": mr.canonical_sha256(
                sorted(set(str(item) for item in obs["case_ids"]))),
            "maxLabelAvailability": contribution_max,
            "weightSum": float(obs["weights"].sum()),
            "earlierModelFitCutoff": prior.get("fitCutoff"),
            "earlierModelFitManifestSha256": prior.get(
                "fitManifestSha256"),
        })
        obs_parts.append(obs)
        rate_parts.append(rates)
        prob_parts.append(probs)
    if not obs_parts:
        calibration = _default_oof_calibration(
            cutoff_value, cutoff_res,
            "no_earlier_out_of_fold_observations_known_at_fit_cutoff",
            extra={
                "sourceFolds": [int(item["fold"]) for item in prior_folds],
                "foldContributions": contributions,
                "skippedObservationCounts": dict(skipped),
            })
        return {
            "oofCalibration": calibration,
            "gammaShapes": {shot: math.inf for shot in SHOT_TYPES},
            "betaConcentrations": {shot: math.inf for shot in SHOT_TYPES},
            "gammaByRole": {},
            "betaByRole": {},
            "gammaTuning": None,
            "betaTuning": None,
            "maxLabelAvailability": None,
        }
    combined = _concat_obs(obs_parts)
    combined_rates = np.vstack(rate_parts)
    combined_probs = np.vstack(prob_parts)
    gamma_tuning = tune_gamma_dispersion(
        combined["attempts"], combined_rates, combined["minutes"],
        combined["weights"], combined["roles"],
        outcome_ids=combined["outcome_ids"])
    beta_tuning = tune_beta_concentration(
        combined["makes"], combined["attempts"], combined_probs,
        combined["weights"], combined["roles"],
        outcome_ids=combined["outcome_ids"])
    oof_calibration = {
        "version": FOLD_CALIBRATION_VERSION,
        "basis": "earlier_out_of_fold_predictions_known_at_fit_cutoff",
        "earlierFoldOnly": True,
        "currentOrLaterFoldUsed": False,
        "fitCutoff": cutoff_value,
        "fitCutoffBoundary": cutoff_res["boundary"],
        "latestAllowedInputAvailability": cutoff_res[
            "latestAllowedInputAvailability"],
        "sourceFolds": [int(item["fold"]) for item in prior_folds],
        "foldContributions": contributions,
        "validationObservations": int(combined["attempts"].shape[0]),
        "validationOutcomes": int(len(set(combined["outcome_ids"]))),
        "maxLabelAvailability": max_label_availability,
        "allLabelsKnownAtFoldCutoff": True,
        "defaultsApplied": False,
        "reason": "earlier_out_of_fold_heldout_log_score",
        "gammaShapes": _encode_map(gamma_tuning["gammaShapes"]),
        "gammaShapeByRole": _encode_role_map(
            gamma_tuning["gammaShapeByRole"]),
        "globalPooledShape": _encode_dispersion_value(
            gamma_tuning["globalPooledShape"]),
        "gammaDiagnostics": _json_safe(gamma_tuning),
        "betaConcentrations": _encode_map(beta_tuning["betaConcentrations"]),
        "betaConcentrationByRole": _encode_role_map(
            beta_tuning["betaConcentrationByRole"]),
        "globalPooledConcentration": _encode_dispersion_value(
            beta_tuning["globalPooledConcentration"]),
        "betaDiagnostics": _json_safe(beta_tuning),
        "roleShrinkage": {
            "minGroupEss": MIN_GROUP_ESS,
            "minGroupLogScoreGain": MIN_GROUP_LOGSCORE_GAIN,
            "underdispersionRule": (
                "Poisson/Binomial preferred when weighted Pearson dispersion "
                "<= 1.0 or tie"),
        },
        "usesOutcomeTargetsForDispersionOnly": True,
        "weightingRule": (
            "per earlier fold, per-outcome accepted origins sum to 1"),
        "skippedObservationCounts": dict(skipped),
        "notes": (
            "Gamma shapes and Beta concentrations are selected only from "
            "earlier rolling-fold out-of-fold predictions whose outcome labels "
            "were known at this fold's fit cutoff and whose models were fitted "
            "strictly before those earlier validation origins. Current/later "
            "fold outcomes are never inspected."),
    }
    return {
        "oofCalibration": oof_calibration,
        "gammaShapes": dict(gamma_tuning["gammaShapes"]),
        "betaConcentrations": dict(beta_tuning["betaConcentrations"]),
        "gammaByRole": dict(gamma_tuning["gammaShapeByRole"]),
        "betaByRole": dict(beta_tuning["betaConcentrationByRole"]),
        "gammaTuning": gamma_tuning,
        "betaTuning": beta_tuning,
        "maxLabelAvailability": max_label_availability,
    }


def _fold_validation_case_items(work_cases, block):
    validation_start = str(block.get("validationStart"))[:10]
    validation_end = str(block.get("validationEnd"))[:10]
    entries = ((block.get("validation") or {}).get("entries") or [])
    if entries:
        wanted = {str(entry.get("caseId")) for entry in entries
                  if isinstance(entry, dict) and entry.get("caseId")}
        items = [(index, case) for index, case in enumerate(work_cases)
                 if str(case.get("caseId")) in wanted]
    else:
        items = [(index, case) for index, case in enumerate(work_cases)
                 if validation_start <= str(case.get("targetDate", ""))[:10]
                 <= validation_end]
    return items


def _public_fold_entry(entry):
    """Return a JSON-safe fold summary without live estimator objects."""
    public = {}
    for key, value in entry.items():
        if key in ("candidate",):
            continue
        if key == "validation":
            validation = dict(value)
            case_ids = list(validation.get("caseIds") or [])
            if len(case_ids) > 2000:
                validation.pop("caseIds", None)
                validation["caseIdsOmittedForCompactness"] = len(case_ids)
            public[key] = validation
            continue
        public[key] = value
    return _json_safe(public)


def fit_shooting_folds_dataset(dataset, **kwargs):
    return fit_shooting_folds(dataset, **kwargs)


def fit_shooting_folds(dataset_or_cases, outcomes=None, *, folds=None,
                       store=None, split_manifest=None, scoring_weights=None,
                       feature_columns=None, attempt_hgb_params=None,
                       conversion_hgb_params=None, require_authoritative=True,
                       evidence_kind=DEFAULT_EVIDENCE_KIND,
                       synthetic_only=None, not_real_evidence=None,
                       execution_timestamp=None, progress=None,
                       training_label_snapshots=None):
    """Fit boosted shooting heads independently for strictly earlier folds.

    For each rolling fold the fit uses only the corrected A01b training label
    snapshot known at that fold's static fit cutoff and training cases whose
    origins/input provenance strictly precede the cutoff.  Gamma/Beta
    dispersion calibration for fold ``f`` uses only earlier folds' out-of-fold
    predictions whose outcome labels were known at ``f``'s fit cutoff; when no
    such earlier observations exist, explicit Poisson/Binomial defaults are
    recorded.  No later/current fold outcome enters fitting or calibration.
    """
    cases_raw, outcomes_map, feature_matrix = _dataset_inputs(
        dataset_or_cases, outcomes)
    if isinstance(dataset_or_cases, dict):
        dataset_manifest = dataset_or_cases.get("manifest")
        if isinstance(dataset_manifest, dict):
            declared_feature = dataset_manifest.get("featureVersion")
            if declared_feature not in (None, "") and \
                    str(declared_feature) != mf.FEATURE_VERSION:
                raise ValueError(
                    f"dataset manifest featureVersion {declared_feature!r} "
                    f"disagrees with current {mf.FEATURE_VERSION!r}")
            declared_sha = dataset_manifest.get("featureColumnsSha256")
            if declared_sha not in (None, "") and str(declared_sha) != \
                    mr.canonical_sha256(list(mf.FEATURE_COLUMNS)):
                raise ValueError(
                    "dataset manifest featureColumnsSha256 disagrees with "
                    "current feature contract")
        declared_columns = dataset_or_cases.get("featureColumns")
        if declared_columns is not None and tuple(
                declared_columns) != tuple(mf.FEATURE_COLUMNS):
            raise ValueError(
                "dataset featureColumns disagree with current feature contract")
    work_cases = []
    for case in cases_raw:
        if not isinstance(case, dict):
            raise ValueError("shooting fold runner requires case mappings")
        item = dict(case)
        if isinstance(case.get("membershipWeights"), dict):
            item["membershipWeights"] = dict(case["membershipWeights"])
        work_cases.append(item)
    if not work_cases:
        raise ValueError("fit_shooting_folds requires cases")
    if not outcomes_map:
        raise ValueError("fit_shooting_folds requires outcomes")
    columns = _validate_feature_columns(feature_columns or mf.FEATURE_COLUMNS)
    if tuple(columns) != tuple(mf.FEATURE_COLUMNS):
        raise ValueError(
            "shooting fold runner requires the canonical 283 ordered feature "
            "columns")
    weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    scoring_version = model_module.scoring_version(weights)
    fold_specs = _resolve_fold_specs(folds)
    evidence_kind = str(evidence_kind or DEFAULT_EVIDENCE_KIND).strip() or \
        DEFAULT_EVIDENCE_KIND
    if synthetic_only is None:
        lowered = evidence_kind.casefold()
        synthetic_only = ("synthetic" in lowered or "fixture" in lowered)
    synthetic_only = bool(synthetic_only)
    if not_real_evidence is None:
        lowered = evidence_kind.casefold()
        not_real_evidence = bool(
            synthetic_only or "not_real" in lowered or "fixture" in lowered)
    not_real_evidence = bool(not_real_evidence)
    if synthetic_only and evidence_kind == DEFAULT_EVIDENCE_KIND:
        evidence_kind = SYNTHETIC_FIXTURE_EVIDENCE_KIND
    execution = replay.canonical_timestamp(
        execution_timestamp or datetime.now(timezone.utc).isoformat(),
        label="execution_timestamp")
    # C25 fixture/diagnostic compatibility: a no-store synthetic fixture whose
    # outcomes carry claimed revision times may run the non-promoting
    # diagnostic path, but never claims authoritative training labels/OOF.
    claimed_source_outcomes = [
        outcome for outcome in outcomes_map.values()
        if isinstance(outcome, dict) and outcome.get("playedVerified")]
    diagnostic_fixture_fallback = bool(
        synthetic_only and store is None and claimed_source_outcomes
        and all(
            outcome.get("revisionKnownFrom") not in (None, "")
            for outcome in claimed_source_outcomes))
    snapshot_require_authoritative = bool(
        require_authoritative and not diagnostic_fixture_fallback)
    attempt_params = _complete_hgb_params(attempt_hgb_params)
    conversion_params = _complete_hgb_params(conversion_hgb_params)
    params_source = (
        "caller_supplied"
        if (attempt_hgb_params is not None or conversion_hgb_params is not None)
        else "predeclared_frozen_default")
    tuning_metadata = {
        "version": FOLD_TUNING_VERSION,
        "source": params_source,
        "attemptHgbParams": attempt_params,
        "conversionHgbParams": conversion_params,
        "selectionUsesOutcomes": False,
        "selectionUsesLaterFolds": False,
        "gridEvaluated": False,
        "note": (
            "Frozen/predeclared HGB settings are used for every fold; no "
            "fold-specific hyperparameter search on validation outcomes is "
            "performed. Dispersion parameters are calibrated earlier-OOF only."),
    }
    if split_manifest is None:
        manifest_cases = [dict(case) for case in work_cases]
        for case in manifest_cases:
            if isinstance(case.get("membershipWeights"), dict):
                case["membershipWeights"] = dict(case["membershipWeights"])
        try:
            split_manifest = mr.build_corrected_split_manifest(
                manifest_cases, outcomes_map, splits={}, folds=fold_specs,
                store=store, scoring_weights=weights,
                scoring_version=scoring_version,
                include_outcome_ids=True,
                include_membership_entries=True,
                require_authoritative=snapshot_require_authoritative,
                include_diagnostic_cohort=False,
                model_version=FOLD_MODEL_VERSION,
                calibration_version=FOLD_CALIBRATION_VERSION,
                preprocessing_version=FOLD_PREPROCESSING_VERSION,
                execution_timestamp=execution,
                generated_at_utc=execution,
                refit_periods=[],
                extraction_command=(
                    "python -m fantasy_projections ml shooting-fold-oof "
                    "--input <corrected_dataset_dir> --scoring <label> "
                    "--artifact-root <artifact_root> --output <manifest.json>"),
                source_metadata={
                    "source": "a09b_shooting_fold_runner",
                    "evidenceKind": evidence_kind,
                    "syntheticOnly": synthetic_only,
                    "notRealEvidence": not_real_evidence,
                },
                validate_each_case=None)
        except ValueError as error:
            raise ValueError(
                f"failed to build corrected fold membership manifest: {error}"
            ) from error
    else:
        if not isinstance(split_manifest, dict):
            raise ValueError("split_manifest must be a mapping")
        if split_manifest.get("splitManifestVersion") != \
                mr.CORRECTED_SPLIT_MANIFEST_VERSION:
            raise ValueError(
                "split_manifest must use corrected version "
                f"{mr.CORRECTED_SPLIT_MANIFEST_VERSION!r}; old corrected/"
                "legacy artifacts rejected (historical Oct 1-Nov 30 "
                "declaration preserved for old reports only)")
        mr.validate_corrected_split_manifest(
            split_manifest, require_membership=True,
            context="shooting fold split manifest")
        if split_manifest.get("featureVersion") not in (None, "") and \
                str(split_manifest["featureVersion"]) != mf.FEATURE_VERSION:
            raise ValueError("split_manifest featureVersion mismatch")
        if split_manifest.get("featureColumnsSha256") not in (None, "") and \
                str(split_manifest["featureColumnsSha256"]) != \
                mr.canonical_sha256(list(mf.FEATURE_COLUMNS)):
            raise ValueError("split_manifest featureColumnsSha256 mismatch")
        if split_manifest.get("scoringVersion") not in (None, "") and \
                str(split_manifest["scoringVersion"]) != scoring_version:
            raise ValueError("split_manifest scoringVersion mismatch")
    split_manifest_sha = (
        ((split_manifest.get("immutability") or {}).get(
            "generatedManifestSha256"))
        or mr.canonical_sha256(split_manifest))
    blocks_by_fold = {}
    for block in split_manifest.get("rollingFolds") or []:
        if isinstance(block, dict) and block.get("fold") is not None:
            blocks_by_fold[int(block["fold"])] = block
    missing_blocks = [
        spec["fold"] for spec in fold_specs
        if spec["fold"] not in blocks_by_fold]
    if missing_blocks:
        raise ValueError(
            f"corrected split manifest missing rolling fold blocks: "
            f"{missing_blocks}")
    snapshots = dict(training_label_snapshots or {})
    folds_output = []
    prior_folds = []
    for spec in fold_specs:
        fold_number = int(spec["fold"])
        block = blocks_by_fold[fold_number]
        if str(block.get("validationStart"))[:10] != spec["validationStart"] or \
                str(block.get("validationEnd"))[:10] != spec["validationEnd"]:
            raise ValueError(
                f"fold {fold_number} split manifest validation window disagrees "
                "with frozen rolling folds")
        raw_validation_items = [
            (index, case) for index, case in enumerate(work_cases)
            if spec["validationStart"] <= str(case.get("targetDate", ""))[:10]
            <= spec["validationEnd"]]
        raw_validation_outcome_ids = sorted({
            str(case.get("outcomeId")) for _index, case in raw_validation_items})
        validation_items = _fold_validation_case_items(work_cases, block)
        validation_case_ids = sorted({
            str(case.get("caseId")) for _index, case in validation_items})
        validation_membership_outcome_ids = sorted({
            str(case.get("outcomeId")) for _index, case in validation_items})
        earliest_origin = block.get("earliestValidationOrigin")
        if earliest_origin in (None, "") and raw_validation_items:
            earliest_origin = min(
                (replay.canonical_origin(case.get("origin"))
                 for _index, case in raw_validation_items),
                key=replay.parse_timestamp)
        if earliest_origin in (None, ""):
            raise ValueError(
                f"fold {fold_number}: cannot determine earliest validation origin")
        earliest_origin = replay.canonical_origin(
            earliest_origin, context=f"fold {fold_number} validation origin")
        cutoff_raw = block.get("staticFitCutoff")
        if cutoff_raw in (None, ""):
            raise ValueError(
                f"fold {fold_number}: split manifest missing staticFitCutoff")
        cutoff_res = replay.resolve_cutoff(
            cutoff_raw, label=f"fold {fold_number} staticFitCutoff")
        if block.get("staticFitCutoffBoundary") not in (None, "") and \
                replay.parse_timestamp(block["staticFitCutoffBoundary"]) != \
                replay.parse_timestamp(cutoff_res["boundary"]):
            raise ValueError(
                f"fold {fold_number}: staticFitCutoffBoundary disagrees with "
                "staticFitCutoff")
        try:
            replay.validate_information_cutoff(
                cutoff_res["value"], origin=earliest_origin,
                label=f"fold {fold_number} staticFitCutoff",
                fold=spec, context="a09b shooting fold")
        except ValueError as error:
            raise ValueError(
                f"fold {fold_number}: fit cutoff violates fold/origin "
                f"constraints: {error}") from error
        cutoff_boundary_dt = replay.parse_timestamp(cutoff_res["boundary"])
        fit_manifest = block.get("fitManifest")
        if not isinstance(fit_manifest, dict):
            raise ValueError(
                f"fold {fold_number}: split manifest missing fitManifest")
        try:
            manifest_fit = replay.validate_fit_manifest(
                fit_manifest, origin=earliest_origin, target_date=None,
                fold=spec, evaluated_outcome_ids=raw_validation_outcome_ids,
                require_authoritative=False,
                context=f"fold {fold_number} fitManifest")
        except ValueError as error:
            raise ValueError(
                f"fold {fold_number}: invalid fit manifest: {error}") from error
        if cutoff_res["value"] != manifest_fit["fitInformationCutoff"]:
            raise ValueError(
                f"fold {fold_number}: block staticFitCutoff disagrees with "
                "fitManifest fitInformationCutoff")
        # As-of-fit training label snapshot.
        snapshot = snapshots.get(fold_number)
        if not isinstance(snapshot, dict):
            date_range = (mf.SPLIT_TRAINING[0],
                          cutoff_res["latestIncludedDate"])
            if store is not None:
                snapshot = mf.build_training_label_snapshot(
                    store=store, fit_cutoff=cutoff_res["value"],
                    date_range=date_range,
                    include_diagnostic_cohort=False,
                    require_authoritative=snapshot_require_authoritative,
                    scoring_weights=weights)
                snapshot["snapshotSource"] = (
                    "appearance_revisions_as_of_fit_cutoff")
            else:
                snapshot = mr._fallback_training_label_snapshot(
                    outcomes_map, fit_cutoff=cutoff_res["value"],
                    training_start=date_range[0], training_end=date_range[1],
                    require_authoritative=snapshot_require_authoritative,
                    scoring_weights=weights,
                    evidence_kind=evidence_kind)
            snapshot["trainingDateBounds"] = {
                "from": date_range[0], "to": date_range[1]}
        snapshot_training_ids = sorted(
            str(item) for item in (snapshot.get("trainingOutcomeIds")
                                   or snapshot.get("outcomeIds") or []))
        manifest_training_ids = sorted(
            str(item) for item in (manifest_fit.get("trainingOutcomeIds") or []))
        if snapshot_training_ids != manifest_training_ids:
            raise ValueError(
                f"fold {fold_number}: as-of-cutoff training label snapshot "
                "outcome IDs disagree with fit manifest trainingOutcomeIds")
        block_training_ids = sorted(
            str(item) for item in (((block.get("training") or {}).get(
                "outcomeIds")) or manifest_training_ids))
        if block_training_ids != manifest_training_ids:
            raise ValueError(
                f"fold {fold_number}: split manifest training outcomes disagree "
                "with fit manifest")
        if set(manifest_training_ids) & set(raw_validation_outcome_ids):
            raise ValueError(
                f"fold {fold_number}: training outcomes overlap validation "
                "outcomes")
        snapshot_outcomes = snapshot.get("outcomes") or {}
        evidence = _build_evidence_summary(
            snapshot, manifest_fit, weights, evidence_kind, synthetic_only,
            not_real_evidence)
        base_entry = {
            "fold": fold_number,
            "status": "pending",
            "foldSpec": dict(spec),
            "foldWindow": dict(spec),
            "staticFitCutoff": cutoff_res["value"],
            "staticFitCutoffBoundary": cutoff_res["boundary"],
            "staticFitCutoffSemantics": cutoff_res["semantics"],
            "staticFitCutoffDateOnly": cutoff_res["dateOnly"],
            "staticFitCutoffLatestIncludedDate": cutoff_res[
                "latestIncludedDate"],
            "earliestValidationOrigin": earliest_origin,
            "fitCutoffStrictlyBeforeEarliestValidationOrigin": True,
            "validation": {
                "caseIds": validation_case_ids,
                "caseIdsSha256": mr.canonical_sha256(validation_case_ids),
                "outcomeIds": sorted(set(validation_membership_outcome_ids)
                                     or set(raw_validation_outcome_ids)),
                "rawOutcomeIds": raw_validation_outcome_ids,
                "caseCount": len(validation_items),
                "rawCaseCount": len(raw_validation_items),
                "validationStart": spec["validationStart"],
                "validationEnd": spec["validationEnd"],
                "earliestValidationOrigin": earliest_origin,
            },
            "training": {
                "outcomeIds": manifest_training_ids,
                "outcomeCount": len(manifest_training_ids),
                "outcomeIdsSha256": mr.canonical_sha256(
                    manifest_training_ids),
                "dateRange": snapshot.get("dateRange"),
                "trainingLabelSnapshotSha256": snapshot.get("snapshotSha256"),
                "trainingLabelSnapshotVersion": snapshot.get(
                    "snapshotVersion"),
                "authoritative": bool(snapshot.get("authoritative")),
                "maxInputAvailability": snapshot.get(
                    "maxInputAvailability"),
                "snapshotCounts": _json_safe(snapshot.get("counts") or {}),
                "trainingCaseCount": None,
            },
            "fitManifest": manifest_fit,
            "fitManifestSha256": mr.canonical_sha256(manifest_fit),
            "fitManifestSummary": _compact_fit_manifest_summary(
                manifest_fit),
            "fitManifestAuthoritative": bool(
                manifest_fit.get("authoritative")),
            "evidence": evidence,
            "tuningMetadata": _json_safe(tuning_metadata),
            "oofCalibration": None,
            "blockers": [],
            "blockerDetails": {},
            "observations": {},
            "candidate": None,
        }
        blockers = []
        if (require_authoritative and not snapshot.get("authoritative")
                and not diagnostic_fixture_fallback):
            blockers.append("non_authoritative_training_labels")
            base_entry["blockerDetails"]["non_authoritative_training_labels"] = {
                "snapshotAuthoritative": False,
                "authoritativeLabelCount": int(
                    snapshot.get("counts", {}).get(
                        "includedOutcomeCount", 0)),
                "provisionalScoringOutcomeCount": evidence[
                    "provisionalScoringOutcomeCount"],
                "diagnosticCohortOutcomeCount": evidence[
                    "diagnosticCohortOutcomeCount"],
                "missingInputs": [
                    "recorded authoritative appearance_revision known_from "
                    "timestamps before the fold fit cutoff",
                    "complete verified-played regular-season box lines with "
                    "verified required discipline under the active scoring "
                    "configuration",
                    "origin-valid authoritative pregame input provenance for "
                    "each training case",
                ],
            }
        training_case_items = []
        training_case_exclusions = Counter()
        if not blockers:
            training_id_set = set(manifest_training_ids)
            for index, case in enumerate(work_cases):
                if str(case.get("outcomeId")) not in training_id_set:
                    continue
                try:
                    origin_iso = replay.canonical_origin(case.get("origin"))
                except ValueError:
                    training_case_exclusions["invalid_origin"] += 1
                    continue
                if replay.parse_timestamp(origin_iso) >= cutoff_boundary_dt:
                    training_case_exclusions[
                        "origin_not_before_fit_cutoff"] += 1
                    continue
                category, _validation = _case_input_category(case)
                if category == "authoritative":
                    pass
                elif category == "diagnostic_non_authoritative" \
                        and not require_authoritative:
                    pass
                elif category == "input_leakage":
                    training_case_exclusions["input_leakage"] += 1
                    continue
                elif category == "missing_input_provenance":
                    training_case_exclusions[
                        "missing_input_provenance"] += 1
                    continue
                else:
                    training_case_exclusions[
                        "non_authoritative_input"] += 1
                    continue
                training_case_items.append((index, case))
            base_entry["training"]["trainingCaseCount"] = len(
                training_case_items)
            base_entry["training"]["excludedTrainingCaseCounts"] = dict(
                training_case_exclusions)
            if not training_case_items:
                blockers.append("no_authoritative_training_cases_at_fit_cutoff")
                base_entry["blockerDetails"][
                    "no_authoritative_training_cases_at_fit_cutoff"] = {
                        "excludedTrainingCaseCounts": dict(
                            training_case_exclusions),
                    }
        if not blockers:
            try:
                obs = _build_obs_from_items(
                    training_case_items, snapshot_outcomes, columns,
                    feature_matrix)
            except ValueError as error:
                blockers.append("training_observation_extraction_failed")
                base_entry["blockerDetails"][
                    "training_observation_extraction_failed"] = {
                        "error": str(error)[:500]}
                obs = None
            if obs is not None:
                if obs["X"].shape[0] == 0:
                    blockers.append("no_eligible_positive_minutes_observations")
                    base_entry["blockerDetails"][
                        "no_eligible_positive_minutes_observations"] = {
                            "diagnostics": _json_safe(obs["diagnostics"]),
                        }
                else:
                    obs = _apply_obs_weights(
                        obs, _per_outcome_weights(obs["outcome_ids"]))
                    base_entry["observations"] = _json_safe(
                        obs["diagnostics"])
        if not blockers:
            oof = _collect_earlier_oof_calibration(
                current_fold=fold_number, prior_folds=prior_folds,
                work_cases=work_cases, snapshot=snapshot, columns=columns,
                feature_matrix=feature_matrix,
                scoring_weights=weights,
                require_authoritative=snapshot_require_authoritative,
                cutoff_value=cutoff_res["value"],
                cutoff_res=cutoff_res,
                cutoff_boundary_dt=cutoff_boundary_dt)
            base_entry["oofCalibration"] = _json_safe(oof["oofCalibration"])
            gamma_shapes = oof["gammaShapes"]
            beta_concentrations = oof["betaConcentrations"]
            gamma_by_role = oof["gammaByRole"]
            beta_by_role = oof["betaByRole"]
            calibration_cutoff = (
                oof["maxLabelAvailability"] or cutoff_res["value"])
            artifact_cutoffs = {
                role: cutoff_res["value"]
                for role in replay.FIT_ARTIFACT_ROLES}
            artifact_cutoffs["calibration_transform"] = calibration_cutoff
            artifact_cutoffs["dispersion_reference"] = calibration_cutoff
            try:
                corrected_fit_manifest = mr.build_corrected_fit_manifest(
                    fit_cutoff=cutoff_res["value"],
                    training_label_snapshot=snapshot,
                    label_source=store,
                    training_cases=[case for _index, case in training_case_items],
                    model_version=FOLD_MODEL_VERSION,
                    calibration_version=FOLD_CALIBRATION_VERSION,
                    preprocessing_version=FOLD_PREPROCESSING_VERSION,
                    fit_type="retrospective_reconstruction",
                    execution_timestamp=execution,
                    artifact_cutoffs=artifact_cutoffs,
                    calibration_information_cutoff=calibration_cutoff,
                    feature_version=mf.FEATURE_VERSION,
                    validate_origin=earliest_origin,
                    evaluated_outcome_ids=raw_validation_outcome_ids,
                    fold=spec,
                    require_authoritative=snapshot_require_authoritative,
                    scoring_weights=weights)
            except ValueError as error:
                message = str(error)
                if "non-authoritative" in message.casefold():
                    blockers.append("non_authoritative_fit_manifest")
                    base_entry["blockerDetails"][
                        "non_authoritative_fit_manifest"] = {
                            "error": message[:500]}
                else:
                    raise
            if not blockers:
                fit_manifest_sha = mr.canonical_sha256(corrected_fit_manifest)
                source_versions = {
                    "featureVersion": mf.FEATURE_VERSION,
                    "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
                    "contractVersion": mf.CONTRACT_VERSION,
                    "datasetVersion": mf.DATASET_VERSION,
                    "shootingVersion": SHOOTING_VERSION,
                    "candidateVersion": CANDIDATE_VERSION,
                    "shootingOofVersion": FOLD_OOF_VERSION,
                    "foldArtifactKind": FOLD_ARTIFACT_KIND,
                    "foldArtifactVersion": FOLD_ARTIFACT_VERSION,
                    "foldModelVersion": FOLD_MODEL_VERSION,
                    "foldCalibrationVersion": FOLD_CALIBRATION_VERSION,
                    "fold": fold_number,
                    "foldWindow": dict(spec),
                    "fitCutoff": cutoff_res["value"],
                    "fitManifestSha256": fit_manifest_sha,
                    "trainingLabelSnapshotSha256": snapshot.get(
                        "snapshotSha256"),
                    "trainingLabelSnapshotVersion": snapshot.get(
                        "snapshotVersion"),
                    "tuningVersion": FOLD_TUNING_VERSION,
                    "dispersionBasis": (
                        "earlier_out_of_fold_predictions_known_at_fit_cutoff"),
                    "scoringVersion": scoring_version,
                    "scoringWeightsSha256": mr.canonical_sha256(weights),
                    "featureColumnsSha256": mr.canonical_sha256(
                        list(columns)),
                    "splitManifestVersion": split_manifest.get(
                        "splitManifestVersion"),
                    "splitManifestSha256": split_manifest_sha,
                    "exposureContractVersion": mr.EXPOSURE_CONTRACT_VERSION,
                    "a09aExposureSeamVersion": A09A_EXPOSURE_SEAM_VERSION,
                    "minutesPolicy": (
                        "consume A09a shared sampled exposure without an "
                        "independent minutes sampler"),
                    "evidenceKind": evidence_kind,
                    "syntheticOnly": synthetic_only,
                    "notRealEvidence": not_real_evidence,
                }
                candidate = ShootingHeads(
                    feature_columns=columns,
                    attempt_hgb_params=attempt_params,
                    conversion_hgb_params=conversion_params,
                    gamma_shapes=gamma_shapes,
                    beta_concentrations=beta_concentrations,
                    gamma_by_role=gamma_by_role,
                    beta_by_role=beta_by_role,
                    source_versions=source_versions,
                    training_cutoff=cutoff_res["value"],
                    scoring_weights=weights,
                    dispersion_tuning=_compact_tuning_selection(None),
                    fold=fold_number,
                    fold_window=dict(spec),
                    fold_artifact=True,
                    oof_calibration=oof["oofCalibration"],
                    tuning_metadata=tuning_metadata,
                    evidence_kind=evidence_kind,
                    synthetic_only=synthetic_only,
                    not_real_evidence=not_real_evidence,
                    training_metadata={
                        "fold": fold_number,
                        "fitManifestSha256": fit_manifest_sha,
                        "trainingLabelSnapshotSha256": snapshot.get(
                            "snapshotSha256"),
                        "trainingOutcomeCount": len(manifest_training_ids),
                        "trainingCaseCount": len(training_case_items),
                        "observationCount": int(obs["X"].shape[0]),
                        "rawValidationOutcomeIdsSha256": mr.canonical_sha256(
                            raw_validation_outcome_ids),
                        "validationCaseIdsSha256": mr.canonical_sha256(
                            validation_case_ids),
                        "evidence": evidence,
                    })
                started = time.time()
                candidate._fit_observations(
                    obs, scoring_weights=weights,
                    training_cutoff=cutoff_res["value"],
                    fit_manifest=corrected_fit_manifest,
                    execution_timestamp=execution)
                fit_seconds = time.time() - started
                base_entry["fitManifest"] = copy.deepcopy(
                    candidate.fit_manifest)
                base_entry["fitManifestSha256"] = mr.canonical_sha256(
                    candidate.fit_manifest)
                candidate.source_versions["fitManifestSha256"] = (
                    base_entry["fitManifestSha256"])
                candidate.source_versions["fitCutoff"] = candidate.training_cutoff
                base_entry["fitManifestSummary"] = \
                    _compact_fit_manifest_summary(candidate.fit_manifest)
                base_entry["fitManifestAuthoritative"] = bool(
                    candidate.fit_manifest.get("authoritative"))
                base_entry["evidence"]["authoritativePointInTime"] = bool(
                    candidate.fit_manifest.get("authoritative"))
                base_entry["candidate"] = candidate
                base_entry["status"] = "fitted"
                base_entry["fitSeconds"] = round(fit_seconds, 3)
                base_entry["attemptHeadFallbacks"] = {
                    shot: bool(candidate.attempt_heads[shot].get("fallback"))
                    for shot in SHOT_TYPES}
                base_entry["conversionHeadFallbacks"] = {
                    shot: bool(candidate.conversion_heads[shot].get("fallback"))
                    for shot in SHOT_TYPES}
                base_entry["headReasons"] = {
                    shot: {
                        "attempt": candidate.attempt_heads[shot].get("reason"),
                        "conversion": candidate.conversion_heads[shot].get(
                            "reason"),
                    } for shot in SHOT_TYPES}
                base_entry["selectedGammaShapes"] = _encode_map(
                    candidate.gamma_shapes)
                base_entry["selectedGammaShapeByRole"] = _encode_role_map(
                    candidate.gamma_by_role)
                base_entry["selectedBetaConcentrations"] = _encode_map(
                    candidate.beta_concentrations)
                base_entry["selectedBetaConcentrationByRole"] = _encode_role_map(
                    candidate.beta_by_role)
                prior_folds.append({
                    "fold": fold_number,
                    "block": block,
                    "candidate": candidate,
                    "fitCutoff": cutoff_res["value"],
                    "fitCutoffBoundary": cutoff_res["boundary"],
                    "fitManifestSha256": base_entry["fitManifestSha256"],
                })
        if blockers:
            base_entry["status"] = "blocked"
            base_entry["blockers"] = sorted(set(blockers))
            if base_entry["oofCalibration"] is None:
                base_entry["oofCalibration"] = _json_safe(
                    _default_oof_calibration(
                        cutoff_res["value"], cutoff_res,
                        "fold_blocked_before_calibration"))
        folds_output.append(base_entry)
        if progress is not None:
            progress({
                "phase": "fold_complete",
                "fold": fold_number,
                "status": base_entry["status"],
                "fitCutoff": cutoff_res["value"],
                "trainingOutcomes": len(manifest_training_ids),
                "blockers": list(base_entry["blockers"]),
            })
    result = {
        "oofVersion": FOLD_OOF_VERSION,
        "oofManifestVersion": FOLD_MANIFEST_VERSION,
        "candidateId": CANDIDATE_ID,
        "candidateVersion": CANDIDATE_VERSION,
        "shootingVersion": SHOOTING_VERSION,
        "contracts": {
            "contractVersion": mf.CONTRACT_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
            "datasetVersion": mf.DATASET_VERSION,
            "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
            "fitManifestVersion": replay.FIT_MANIFEST_VERSION,
            "cutoffContractVersion": replay.CUTOFF_CONTRACT_VERSION,
            "splitManifestVersion": split_manifest.get(
                "splitManifestVersion"),
            "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
            "exposureContractVersion": mr.EXPOSURE_CONTRACT_VERSION,
            "a09aExposureSeamVersion": A09A_EXPOSURE_SEAM_VERSION,
        },
        "featureVersion": mf.FEATURE_VERSION,
        "featureColumnsSha256": mr.canonical_sha256(list(columns)),
        "scoringVersion": scoring_version,
        "scoringWeights": dict(weights),
        "evidenceKind": evidence_kind,
        "syntheticOnly": synthetic_only,
        "notRealEvidence": not_real_evidence,
        "splitManifestVersion": split_manifest.get("splitManifestVersion"),
        "splitManifestSha256": split_manifest_sha,
        "executionTimestamp": execution,
        "folds": folds_output,
        "fitFolds": [entry["fold"] for entry in folds_output
                     if entry["status"] == "fitted"],
        "blockedFolds": [entry["fold"] for entry in folds_output
                         if entry["status"] == "blocked"],
        "blockerSummary": {
            reason: [entry["fold"] for entry in folds_output
                     if entry["status"] == "blocked"
                     and reason in (entry.get("blockers") or [])]
            for reason in sorted({
                reason for entry in folds_output
                for reason in (entry.get("blockers") or [])})},
        "runner": {
            "assignment": "A09b",
            "implementation": "fantasy_projections.ml_shooting",
            "oofVersion": FOLD_OOF_VERSION,
            "foldArtifactVersion": FOLD_ARTIFACT_VERSION,
            "foldModelVersion": FOLD_MODEL_VERSION,
            "foldCalibrationVersion": FOLD_CALIBRATION_VERSION,
            "tuningVersion": FOLD_TUNING_VERSION,
            "requireAuthoritative": bool(require_authoritative),
            "authorizations": {
                "fitsFinalCandidatesOnUnfrozenData": False,
                "claimsAuthoritativeOofWhenLabelsNonAuthoritative": False,
                "syntheticFixturesNeverRealEvidence": bool(
                    synthetic_only or not_real_evidence),
            },
        },
        "expectedInputsForRealExport": [
            "Frozen authoritative corrected feature dataset (pit-ml-features-2, "
            "part2-task1-feature-dataset-2) with origin-valid case "
            "inputProvenance strictly before every origin",
            "Revision-store appearance_revisions/appearances rows with "
            "recorded authoritative known_from timestamps before each fold fit "
            "cutoff, verified played regular-season complete box lines, and "
            "verified required discipline under the active scoring weights",
            "Corrected split manifest pit-ml-split-manifest-2 (or inputs to "
            "rebuild it) with per-fold static fit cutoffs strictly before "
            "earliest validation origins",
            "A09a shared-exposure-1 exposure fixture/draw artifacts per fold "
            "case for inference (never an independent minutes sampler)",
        ],
        "reproductionCommands": {
            "foldFitExport": (
                "python -m fantasy_projections ml shooting-fold-oof "
                "--input <corrected_dataset_dir> --db <restored_read_only_db_copy> "
                "--scoring primary --artifact-root <artifact_root> "
                "--output <oof_manifest.json> --evidence-kind <real_evidence_kind>"),
            "foldPredictions": (
                "python -m fantasy_projections ml shooting-fold-predict "
                "--input <corrected_dataset_dir> --artifact-root <artifact_root> "
                "--exposure-package <a09a_exposure_package.json> "
                "--scoring primary --output <predictions_compact.json>"),
        },
    }
    return result


def _compact_distribution(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {
            "count": 0, "mean": None, "std": None, "min": None, "max": None,
            "zeroProbability": None, "quantiles": None,
            "allInteger": None, "nonnegative": None,
        }
    quantiles = np.quantile(
        arr, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    rounded = [round(float(value), 8) for value in quantiles]
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 8),
        "std": round(float(arr.std()), 8),
        "min": round(float(arr.min()), 8),
        "max": round(float(arr.max()), 8),
        "zeroProbability": round(float(np.mean(arr == 0)), 8),
        "quantiles": {
            label: value for label, value in zip(
                ("q05", "q10", "q25", "q50", "q75", "q90", "q95"), rounded)},
        "allInteger": bool(np.all(arr == np.floor(arr))),
        "nonnegative": bool(np.all(arr >= 0)),
    }


def compact_shooting_distribution(output, *, thresholds=None):
    """Return compact JSON-safe distribution evidence for one shooting output."""
    if not isinstance(output, dict):
        raise ValueError("compact_shooting_distribution requires an output mapping")
    box = output.get("boxScoreDraws")
    if not isinstance(box, dict):
        if output.get("excluded") or (
                (output.get("coverage") or {}).get("status") == "excluded"):
            return {
                "distributionVersion": COMPACT_DISTRIBUTION_VERSION,
                "status": "excluded",
                "reason": (output.get("coverage") or {}).get("reason"),
                "drawCount": 0,
                "seed": output.get("seed"),
                "identity": {
                    key: output.get(key) for key in
                    ("caseId", "outcomeId", "origin", "targetDate",
                     "gameId", "playerId")},
                "provenance": {
                    "candidateId": output.get("candidateId"),
                    "candidateVersion": output.get("candidateVersion"),
                    "scoringVersion": output.get("scoringVersion"),
                    "trainingCutoff": output.get("trainingCutoff"),
                    "fitManifestSha256": (
                        mr.canonical_sha256(output["fitManifest"])
                        if isinstance(output.get("fitManifest"), dict) else None),
                },
            }
        raise ValueError("shooting output missing boxScoreDraws")
    fields = {str(key): np.asarray(values, dtype=float)
              for key, values in box.items()
              if isinstance(values, (list, tuple, np.ndarray))}
    lengths = {len(values) for values in fields.values()}
    scores = np.asarray(output.get("scoreDraws") or [], dtype=float)
    minutes = np.asarray(output.get("minutesDraws") or [], dtype=float)
    if len(scores):
        lengths.add(len(scores))
    if len(minutes):
        lengths.add(len(minutes))
    if len(lengths) != 1:
        raise ValueError("shooting output draw arrays are not aligned")
    n = next(iter(lengths)) if lengths else 0
    threshold_values = (DEFAULT_COMPACT_THRESHOLDS if thresholds is None
                        else tuple(float(value) for value in thresholds))
    threshold_summary = {}
    if n and len(scores) == n:
        for threshold in threshold_values:
            threshold_summary[str(threshold)] = {
                "strictBeatProbability": round(
                    float(np.mean(scores > threshold)), 8),
                "tieProbability": round(
                    float(np.mean(scores == threshold)), 8),
                "rule": "strict > (ties do not beat)",
            }
    shooting_fields = ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta")
    field_summaries = {
        field: _compact_distribution(fields[field])
        for field in fields}
    shot_attempts = {}
    shot_makes = {}
    if all(name in fields for name in ("fga", "fg3a", "fta")):
        shot_attempts = {
            "fg2": fields["fga"] - fields["fg3a"],
            "fg3": fields["fg3a"],
            "ft": fields["fta"],
        }
    if all(name in fields for name in ("fgm", "fg3m", "ftm")):
        shot_makes = {
            "fg2": fields["fgm"] - fields["fg3m"],
            "fg3": fields["fg3m"],
            "ft": fields["ftm"],
        }
    provenance = output.get("provenance") or {}
    coverage = output.get("coverage") or {}
    prediction_outcome = output.get("predictionOutcome") or {}
    return {
        "distributionVersion": COMPACT_DISTRIBUTION_VERSION,
        "status": mpc.classify_output(output),
        "reason": coverage.get("reason"),
        "drawCount": int(n),
        "seed": output.get("seed"),
        "identity": {
            key: output.get(key) for key in
            ("caseId", "outcomeId", "origin", "targetDate", "gameId", "playerId")},
        "scoringVersion": output.get("scoringVersion"),
        "featureVersion": output.get("featureVersion"),
        "trainingCutoff": output.get("trainingCutoff"),
        "fitManifestSha256": (
            mr.canonical_sha256(output["fitManifest"])
            if isinstance(output.get("fitManifest"), dict) else None),
        "scenarioIdsSha256": provenance.get("exposure", {}).get(
            "scenarioIdsSha256"),
        "minutes": _compact_distribution(minutes),
        "scores": _compact_distribution(scores),
        "fields": field_summaries,
        "shootingFields": list(shooting_fields),
        "shotAttempts": {
            shot: _compact_distribution(values)
            for shot, values in shot_attempts.items()},
        "shotMakes": {
            shot: _compact_distribution(values)
            for shot, values in shot_makes.items()},
        "identities": {
            "pointsIdentity": "pts = 2*fgm + fg3m + ftm",
            "pointsIdentityExact": bool(
                n and len(scores) == n and np.array_equal(
                    fields["pts"], 2 * fields["fgm"] + fields["fg3m"] + fields["ftm"])),
            "twoPointMakesIdentityExact": bool(
                n and np.array_equal(
                    fields["fgm"] - fields["fg3m"],
                    shot_makes.get("fg2", fields["fgm"] - fields["fg3m"]))),
            "allCountsNonnegativeIntegers": bool(
                n and all(
                    np.all(fields[field] >= 0)
                    and np.all(fields[field] == np.floor(fields[field]))
                    for field in fields)),
            "zeroAttemptDrawsByShot": {
                shot: int(np.sum(values == 0))
                for shot, values in shot_attempts.items()},
        },
        "thresholds": threshold_summary,
        "thresholdRule": "FPTS > threshold (ties do not beat)",
        "ratesPerMinute": provenance.get("ratesPerMinute"),
        "conversionProbabilities": provenance.get("conversionProbabilities"),
        "gammaShapes": provenance.get("gammaShapes"),
        "betaConcentrations": provenance.get("betaConcentrations"),
        "fallback": {
            "isFallback": bool(mpc.classify_output(output) == mpc.STATUS_FALLBACK),
            "headFallbacks": provenance.get("headFallbacks"),
            "fallbackHeads": provenance.get("fallbackHeads"),
            "fallbackMetadata": output.get("fallbackMetadata"),
        },
        "predictionOutcome": {
            "status": prediction_outcome.get("status"),
            "reason": prediction_outcome.get("reason"),
            "usableDrawCount": prediction_outcome.get("usableDrawCount"),
            "scoringIdentity": prediction_outcome.get("scoringIdentity"),
        },
        "fold": provenance.get("fold"),
    }


def export_shooting_oof_artifacts(result, output_root, *, write_sha256sums=True,
                                  progress=None):
    """Write per-fold artifacts, compact OOF manifest and raw checksums."""
    if not isinstance(result, dict) or not isinstance(result.get("folds"), list):
        raise ValueError("export_shooting_oof_artifacts requires a fold result")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    public_folds = []
    for entry in result["folds"]:
        if not isinstance(entry, dict):
            continue
        fold_number = int(entry["fold"])
        public_entry = _public_fold_entry(entry)
        candidate = entry.get("candidate")
        if entry.get("status") == "fitted" and candidate is not None:
            fold_dir = root / f"fold_{fold_number}"
            manifest = save_shooting_artifact(candidate, fold_dir)
            payload_path = fold_dir / "payload.json"
            models_path = fold_dir / "models.pkl"
            manifest_path = fold_dir / "artifact_manifest.json"
            artifacts[f"fold_{fold_number}"] = {
                "fold": fold_number,
                "dir": f"fold_{fold_number}",
                "manifestSha256": manifest["manifestSha256"],
                "artifactManifestSelfSha256": manifest["manifestSha256"],
                "files": {
                    "artifact_manifest.json": _sha256_bytes(
                        manifest_path.read_bytes()),
                    "payload.json": _sha256_bytes(payload_path.read_bytes()),
                    "models.pkl": _sha256_bytes(models_path.read_bytes()),
                },
                "payloadSha256": manifest["files"].get("payload.json"),
                "modelsSha256": manifest["files"].get("models.pkl"),
                "fitManifestSha256": public_entry.get("fitManifestSha256"),
            }
            public_entry["artifactDir"] = f"fold_{fold_number}"
            public_entry["artifactManifestSha256"] = manifest["manifestSha256"]
            if progress is not None:
                progress({"phase": "fold_artifact_saved",
                          "fold": fold_number,
                          "artifactDir": str(fold_dir)})
        public_folds.append(public_entry)
    manifest = {
        "oofManifestVersion": FOLD_MANIFEST_VERSION,
        "schemaVersion": FOLD_MANIFEST_VERSION,
        "oofVersion": result.get("oofVersion"),
        "candidateId": result.get("candidateId"),
        "candidateVersion": result.get("candidateVersion"),
        "shootingVersion": result.get("shootingVersion"),
        "contracts": result.get("contracts"),
        "featureVersion": result.get("featureVersion"),
        "featureColumnsSha256": result.get("featureColumnsSha256"),
        "scoringVersion": result.get("scoringVersion"),
        "scoringWeights": result.get("scoringWeights"),
        "evidenceKind": result.get("evidenceKind"),
        "syntheticOnly": bool(result.get("syntheticOnly")),
        "notRealEvidence": bool(result.get("notRealEvidence")),
        "splitManifestVersion": result.get("splitManifestVersion"),
        "splitManifestSha256": result.get("splitManifestSha256"),
        "executionTimestamp": result.get("executionTimestamp"),
        "folds": public_folds,
        "fitFolds": [int(item["fold"]) for item in public_folds
                     if item.get("status") == "fitted"],
        "blockedFolds": [int(item["fold"]) for item in public_folds
                         if item.get("status") == "blocked"],
        "blockerSummary": result.get("blockerSummary") or {},
        "artifacts": artifacts,
        "runner": result.get("runner"),
        "expectedInputsForRealExport": result.get(
            "expectedInputsForRealExport"),
        "reproductionCommands": result.get("reproductionCommands"),
        "deterministicOutputContract": {
            "streamVersion": STREAM_VERSION,
            "seedRule": "sha256(version|seed|shotType|stage) per shot/stage",
            "pointsIdentity": "pts = 2*fg2m + 3*fg3m + ftm",
            "exposure": (
                "shared A09a sampled exposure minutes only; no independent "
                "minutes sampler"),
        },
    }
    body = json.loads(json.dumps(_json_safe(manifest), sort_keys=True,
                                 allow_nan=False))
    self_hash = mr.canonical_sha256(body)
    manifest["deterministicManifestSha256"] = self_hash
    _write_json_file(root / "oof_manifest.json", manifest)
    if write_sha256sums:
        lines = []
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.name == "SHA256SUMS":
                continue
            relative = path.relative_to(root).as_posix()
            lines.append(
                f"{_sha256_bytes(path.read_bytes())}  {relative}\n")
        (root / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
    return manifest


def _fold_validation_export_items(work_cases, fold_entry):
    validation = fold_entry.get("validation") or {}
    case_ids = set(str(item) for item in (validation.get("caseIds") or []))
    if case_ids:
        return [
            (index, case) for index, case in enumerate(work_cases)
            if str(case.get("caseId")) in case_ids]
    spec = fold_entry.get("foldWindow") or fold_entry.get("foldSpec") or {}
    start = str(spec.get("validationStart", ""))[:10]
    end = str(spec.get("validationEnd", ""))[:10]
    outcome_ids = set(str(item) for item in (validation.get("outcomeIds") or []))
    items = []
    for index, case in enumerate(work_cases):
        day = str(case.get("targetDate", ""))[:10]
        if start and end and start <= day <= end:
            if not outcome_ids or str(case.get("outcomeId")) in outcome_ids:
                items.append((index, case))
    return items


def export_fold_predictions_package(result_or_root, dataset_or_cases,
                                    *, outcomes=None, exposure_package,
                                    folds=None, draw_count=None,
                                    scoring_weights=None,
                                    thresholds=DEFAULT_COMPACT_THRESHOLDS,
                                    include_draws_path=None, seed_offset=0,
                                    generated_at_utc=None,
                                    progress=None):
    """Predict fold validation cases using A09a shared exposure artifacts.

    Writes compact per-case distribution records (and optionally deterministic
    draw lines) for A09d composition and A10 ensemble evidence.  No minutes are
    sampled or regenerated; every prediction consumes the matching A09a
    shared-exposure fixture/draw payload.
    """
    cases_raw, outcomes_map, feature_matrix = _dataset_inputs(
        dataset_or_cases, outcomes)
    work_cases = []
    for case in cases_raw:
        item = dict(case)
        if isinstance(case.get("features"), list):
            item["features"] = list(case["features"])
        work_cases.append(item)
    if not work_cases:
        raise ValueError("export_fold_predictions_package requires cases")
    weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    scoring_version = model_module.scoring_version(weights)
    heads_by_fold = {}
    entries_by_fold = {}
    artifacts = {}
    manifest = None
    result = result_or_root if isinstance(result_or_root, dict) else None
    if result is not None:
        for entry in result.get("folds") or []:
            if entry.get("status") == "fitted" and entry.get("candidate") is not None:
                entries_by_fold[int(entry["fold"])] = entry
                heads_by_fold[int(entry["fold"])] = entry["candidate"]
        artifact_root = None
    else:
        artifact_root = Path(result_or_root)
        loaded = load_fold_shooting_artifacts(
            artifact_root, folds=folds, require_authoritative=False)
        heads_by_fold = loaded["heads"]
        manifest = loaded["manifest"]
        artifacts = loaded["artifacts"]
        if manifest is not None:
            for entry in manifest.get("folds") or []:
                if entry.get("status") == "fitted":
                    entries_by_fold[int(entry["fold"])] = entry
            if draw_count is None and manifest.get("drawCount"):
                draw_count = manifest.get("drawCount")
    if folds is None:
        fold_numbers = sorted(heads_by_fold)
    else:
        fold_numbers = [int(item) for item in folds]
        missing = [item for item in fold_numbers if item not in heads_by_fold]
        if missing:
            raise ValueError(
                f"fold(s) not fitted/available in artifact root: {missing}")
    if not fold_numbers:
        raise ValueError("no fitted fold artifacts available for predictions")
    package_cases = []
    coverage = Counter()
    by_fold = {}
    missing_exposure = Counter()
    draws_handle = None
    draws_raw_handle = None
    try:
        if include_draws_path:
            draws_path = Path(include_draws_path)
            draws_path.parent.mkdir(parents=True, exist_ok=True)
            draws_raw_handle = open(draws_path, "wb")
            draws_gzip = gzip.GzipFile(
                filename="", mode="wb", fileobj=draws_raw_handle, mtime=0)
            draws_handle = io.TextIOWrapper(draws_gzip, encoding="utf-8")
        for fold_number in fold_numbers:
            candidate = heads_by_fold[fold_number]
            entry = entries_by_fold.get(fold_number)
            if entry is None:
                entry = {
                    "fold": fold_number,
                    "foldWindow": candidate.fold_window,
                    "staticFitCutoff": candidate.training_cutoff,
                    "fitManifestSha256": (
                        mr.canonical_sha256(candidate.fit_manifest)
                        if isinstance(candidate.fit_manifest, dict) else None),
                    "validation": {"caseIds": []},
                }
            items = _fold_validation_export_items(work_cases, entry)
            fold_counts = Counter()
            fold_missing_exposure = 0
            fold_predicted = 0
            for _index, case in items:
                if _exposure_candidate_for_case(exposure_package, case) is None:
                    missing_exposure[str(fold_number)] += 1
                    fold_missing_exposure += 1
                    continue
                fold_predicted += 1
                resolved = resolve_a09a_exposure(
                    case, exposure_package=exposure_package,
                    draw_count=draw_count, require_physical=True,
                    context=f"fold {fold_number} prediction")
                exposure = resolved["exposure"]
                exposure_report = resolved["report"]
                n = int(draw_count) if draw_count is not None else int(
                    exposure["drawCount"])
                case_seed = case.get("seed")
                if case_seed in (None, ""):
                    seed = int(exposure.get("seed", 0))
                    seed_source = "exposure.seed"
                else:
                    seed = int(case_seed)
                    seed_source = "case.seed"
                seed = int(seed) + int(seed_offset)
                if seed_offset:
                    seed_source += "+seed_offset"
                prediction = candidate.predict(
                    case, draw_count=n, seed=seed,
                    scoring_weights=weights,
                    metadata={"exposure": exposure})
                mr.validate_candidate_output(
                    prediction, case, draw_count=n,
                    scoring_weights=weights, expected_seed=seed,
                    allow_rescore=False)
                status = mpc.classify_output(prediction)
                coverage[status] += 1
                fold_counts[status] += 1
                distribution = compact_shooting_distribution(
                    prediction, thresholds=thresholds)
                record = {
                    "caseId": case.get("caseId"),
                    "outcomeId": case.get("outcomeId"),
                    "gameId": case.get("gameId"),
                    "playerId": case.get("playerId"),
                    "origin": case.get("origin"),
                    "targetDate": case.get("targetDate"),
                    "fold": fold_number,
                    "foldInfo": {
                        "fold": fold_number,
                        **(entry.get("foldWindow")
                           or candidate.fold_window or {})},
                    "foldWindow": entry.get("foldWindow", candidate.fold_window),
                    "outOfFold": True,
                    "leagueId": case.get("league"),
                    "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
                    "caseWeight": case.get("caseWeight"),
                    "leadBucket": case.get("leadBucket"),
                    "trainingCutoff": entry.get(
                        "staticFitCutoff", candidate.training_cutoff),
                    "fitCutoff": entry.get("staticFitCutoff",
                                           candidate.training_cutoff),
                    "fitManifestSha256": entry.get(
                        "fitManifestSha256",
                        mr.canonical_sha256(candidate.fit_manifest)
                        if isinstance(candidate.fit_manifest, dict) else None),
                    "artifactManifestSha256": (
                        (artifacts.get(fold_number) or {}).get("manifestSha256")
                        if artifact_root is not None else None),
                    "artifactCutoffs": (
                        (candidate.fit_manifest or {}).get("artifactCutoffs")
                        if isinstance(candidate.fit_manifest, dict) else None),
                    "scoringVersion": scoring_version,
                    "scoringWeightsSha256": mr.canonical_sha256(weights),
                    "seed": seed,
                    "seedOffset": int(seed_offset),
                    "seedRule": seed_source,
                    "status": status,
                    "coverage": {
                        "status": (prediction.get("coverage") or {}).get("status"),
                        "reason": (prediction.get("coverage") or {}).get("reason"),
                        "fallbackHeads": (prediction.get("coverage") or {}).get(
                            "fallbackHeads"),
                        "exposureFallback": (prediction.get("coverage") or {}).get(
                            "exposureFallback"),
                        "usableDrawCount": (prediction.get("coverage") or {}).get(
                            "usableDrawCount"),
                        "exposureSeamVersion": (prediction.get(
                            "coverage") or {}).get("exposureSeamVersion"),
                    },
                    "fallbackMetadata": copy.deepcopy(
                        prediction.get("fallbackMetadata")),
                    "predictionOutcome": copy.deepcopy(
                        prediction.get("predictionOutcome")),
                    "exposure": {
                        "contractVersion": exposure.get("contractVersion"),
                        "fixtureVersion": exposure.get("fixtureVersion"),
                        "seamVersion": exposure_report.get("seamVersion"),
                        "sourceKind": exposure_report.get("sourceKind"),
                        "derivedPhysicalSplit": bool(
                            exposure_report.get("derivedPhysicalSplit")),
                        "seed": int(exposure.get("seed", 0)),
                        "drawCount": int(exposure["drawCount"]),
                        "scenarioIdsSha256": exposure_report.get(
                            "scenarioIdsSha256"),
                        "minutesDrawsSha256": exposure_report.get(
                            "minutesDrawsSha256"),
                        "fallbackDrawCount": exposure_report.get(
                            "fallbackDrawCount"),
                        "physicalBoundsValid": bool(
                            exposure_report.get("physicalBoundsValid", True)),
                        "minutes": _compact_distribution(
                            exposure["gameMinutes"]),
                        "regulationMinutes": _compact_distribution(
                            exposure["regulationMinutes"]),
                        "overtimeMinutes": _compact_distribution(
                            exposure["overtimeMinutes"]),
                    },
                    "distribution": distribution,
                    "deterministicOutputContract": {
                        "streamVersion": STREAM_VERSION,
                        "seedRule": (
                            "case.seed if present else exposure.seed, plus "
                            "optional seed_offset; stream sha256(version|seed|"
                            "shotType|stage)"),
                        "scenarioIds": "exact copy from shared exposure",
                        "minutes": "exact copy from shared exposure gameMinutes",
                    },
                }
                package_cases.append(_json_safe(record))
                if draws_handle is not None:
                    if status == mpc.STATUS_EXCLUDED:
                        draw_record = {
                            "caseId": case.get("caseId"),
                            "outcomeId": case.get("outcomeId"),
                            "fold": fold_number, "seed": seed,
                            "status": status, "excluded": True,
                            "reason": (prediction.get("coverage") or {}).get(
                                "reason"),
                            "fitManifestSha256": record["fitManifestSha256"],
                        }
                    else:
                        box = prediction.get("boxScoreDraws") or {}
                        draw_record = {
                            "caseId": case.get("caseId"),
                            "outcomeId": case.get("outcomeId"),
                            "fold": fold_number, "seed": seed,
                            "status": status,
                            "scenarioIds": list(prediction.get("scenarioIds") or []),
                            "shootingFields": [
                                "pts", "fgm", "fga", "fg3m", "fg3a",
                                "ftm", "fta"],
                            "boxScoreDraws": {
                                field: [int(value) for value in box[field]]
                                for field in ("pts", "fgm", "fga", "fg3m",
                                              "fg3a", "ftm", "fta")},
                            "minutesDraws": [
                                float(value) for value in
                                (prediction.get("minutesDraws") or [])],
                            "scoreDraws": [
                                float(value) for value in
                                (prediction.get("scoreDraws") or [])],
                            "scoringVersion": scoring_version,
                            "fitManifestSha256": record["fitManifestSha256"],
                            "fallbackMetadata": record["fallbackMetadata"],
                        }
                    draws_handle.write(
                        json.dumps(_json_safe(draw_record), sort_keys=True,
                                   allow_nan=False) + "\n")
                if progress is not None:
                    progress({"phase": "case_predicted", "fold": fold_number,
                              "caseId": case.get("caseId"),
                              "status": status})
            by_fold[str(fold_number)] = {
                "validationCaseCount": len(items),
                "caseCount": fold_predicted,
                "missingExposureCaseCount": fold_missing_exposure,
                "statusCounts": dict(fold_counts),
                "drawCount": int(draw_count) if draw_count is not None else None,
            }
    finally:
        if draws_handle is not None:
            draws_handle.close()
        if draws_raw_handle is not None:
            draws_raw_handle.close()
    first_fold = entries_by_fold.get(fold_numbers[0]) or {}
    package = {
        "packageVersion": FOLD_PREDICTIONS_VERSION,
        "oofVersion": FOLD_OOF_VERSION,
        "candidateId": CANDIDATE_ID,
        "candidateVersion": CANDIDATE_VERSION,
        "shootingVersion": SHOOTING_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "featureColumnsSha256": mr.canonical_sha256(list(mf.FEATURE_COLUMNS)),
        "scoringVersion": scoring_version,
        "scoringWeights": dict(weights),
        "evidenceKind": (first_fold.get("evidence")
                         if isinstance(first_fold.get("evidence"), str)
                         else (first_fold.get("evidence") or {}).get(
                             "evidenceKind", DEFAULT_EVIDENCE_KIND)),
        "syntheticOnly": bool(
            (first_fold.get("evidence") or {}).get("syntheticOnly", False)
            if isinstance(first_fold.get("evidence"), dict) else False),
        "notRealEvidence": bool(
            (first_fold.get("evidence") or {}).get("notRealEvidence", False)
            if isinstance(first_fold.get("evidence"), dict) else False),
        "exposureContractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "a09aExposureSeamVersion": A09A_EXPOSURE_SEAM_VERSION,
        "drawCount": int(draw_count) if draw_count is not None else None,
        "thresholds": [float(value) for value in thresholds],
        "thresholdRule": "FPTS > threshold (ties do not beat)",
        "foldArtifacts": {
            str(fold): {
                "manifestSha256": (artifacts.get(fold) or {}).get(
                    "manifestSha256"),
                "fitManifestSha256": (
                    (entries_by_fold.get(fold) or {}).get(
                        "fitManifestSha256")
                    or mr.canonical_sha256(entries_by_fold[fold]["candidate"].fit_manifest)),
            } for fold in fold_numbers},
        "cases": package_cases,
        "coverage": {
            "caseCount": len(package_cases),
            "statusCounts": dict(coverage),
            "usableCases": int(coverage.get(mpc.STATUS_USABLE, 0)),
            "fallbackCases": int(coverage.get(mpc.STATUS_FALLBACK, 0)),
            "officialStatusZeroCases": int(
                coverage.get(mpc.STATUS_OFFICIAL_ZERO, 0)),
            "excludedCases": int(coverage.get(mpc.STATUS_EXCLUDED, 0)),
            "missingExposureCaseCount": int(sum(missing_exposure.values())),
            "missingExposureByFold": dict(missing_exposure),
            "byFold": by_fold,
        },
        "generatedAtUtc": (replay.canonical_timestamp(
            generated_at_utc, label="generated_at_utc")
            if generated_at_utc else None),
        "deterministicOutputContract": {
            "streamVersion": STREAM_VERSION,
            "pointsIdentity": "pts = 2*fg2m + 3*fg3m + ftm",
            "scenarioIds": "exact copy from shared exposure",
            "minutes": "exact copy from shared exposure gameMinutes",
            "noIndependentMinutesSampler": True,
        },
    }
    package_body = json.loads(json.dumps(_json_safe(package), sort_keys=True,
                                         allow_nan=False))
    package["deterministicPackageSha256"] = mr.canonical_sha256(package_body)
    return package


def cli_command(options):
    action = getattr(options, "ml_action", None)
    scoring_name = getattr(options, "scoring", "primary")
    scoring_weights = _scoring_weights(scoring_name)
    if action == "shooting-tune":
        dataset = mf.read_feature_dataset(options.input)
        def progress(event):
            import sys
            print(json.dumps(_json_safe(event), sort_keys=True), file=sys.stderr,
                  flush=True)
        summary = tune_heads_on_folds(
            dataset, folds=tuple(getattr(options, "folds", None) or (5, 6)),
            scoring_weights=scoring_weights, progress=progress)
        if getattr(options, "output", None):
            _write_json_file(options.output, summary)
        return {
            "mlAction": action,
            "output": str(options.output) if getattr(options, "output", None) else None,
            "tuningVersion": summary["tuningVersion"],
            "folds": summary["folds"],
            "selectedAttemptCombo": summary["selectedAttemptCombo"],
            "selectedAttemptParams": summary["selectedAttemptParams"],
            "selectedAttemptPooledPoissonLogScore": summary[
                "selectedAttemptPooledPoissonLogScore"],
            "selectedConversionCombo": summary["selectedConversionCombo"],
            "selectedConversionParams": summary["selectedConversionParams"],
            "selectedConversionPooledBinomialLogScore": summary[
                "selectedConversionPooledBinomialLogScore"],
            "gammaShapes": summary["dispersionTuning"]["gammaShapes"],
            "gammaShapeByRole": summary["dispersionTuning"]["gammaShapeByRole"],
            "betaConcentrations": summary["dispersionTuning"]["betaConcentrations"],
            "betaConcentrationByRole": summary["dispersionTuning"][
                "betaConcentrationByRole"],
            "reservedDiagnosticUsedForTuning": summary[
                "reservedDiagnosticUsedForTuning"],
        }
    if action == "shooting-fit":
        dataset = mf.read_feature_dataset(options.input)
        tuning = None
        if getattr(options, "tuning", None):
            tuning = json.loads(Path(options.tuning).read_text(encoding="utf-8"))
        candidate = fit_final_candidate(
            dataset, tuning=tuning, scoring_weights=scoring_weights)
        manifest = save_shooting_artifact(candidate, options.artifact)
        summary = {
            "mlAction": action,
            "artifact": str(options.artifact),
            "manifestSha256": manifest["manifestSha256"],
            "files": manifest["files"],
            "candidateId": candidate.candidateId,
            "candidateVersion": candidate.candidateVersion,
            "shootingVersion": getattr(
                candidate, "shootingVersion", SHOOTING_VERSION),
            "trainingCutoff": candidate.training_cutoff,
            "trainingDiagnostics": candidate.training_diagnostics,
            "attemptHgbParams": candidate.attempt_hgb_params,
            "conversionHgbParams": candidate.conversion_hgb_params,
            "gammaShapes": _encode_map(candidate.gamma_shapes),
            "gammaShapeByRole": _encode_role_map(candidate.gamma_by_role),
            "betaConcentrations": _encode_map(candidate.beta_concentrations),
            "betaConcentrationByRole": _encode_role_map(candidate.beta_by_role),
            "attemptHeadFallbacks": {
                shot: bool(candidate.attempt_heads[shot].get("fallback"))
                for shot in SHOT_TYPES},
            "conversionHeadFallbacks": {
                shot: bool(candidate.conversion_heads[shot].get("fallback"))
                for shot in SHOT_TYPES},
            "headReasons": {
                shot: {
                    "attempt": candidate.attempt_heads[shot].get("reason"),
                    "conversion": candidate.conversion_heads[shot].get("reason"),
                } for shot in SHOT_TYPES},
            "pooledRates": candidate.pooled_rates,
            "pooledConversions": candidate.pooled_conversions,
            "modelsBytes": (Path(options.artifact) / "models.pkl").stat().st_size,
            "modelsSha256": manifest["files"].get("models.pkl"),
        }
        if getattr(options, "output", None):
            _write_json_file(options.output, summary)
        return _json_safe(summary)
    if action == "shooting-evaluate":
        dataset = mf.read_feature_dataset(options.input)
        candidate = load_shooting_artifact(options.artifact)
        evaluation = evaluate_shooting_candidate(
            candidate, dataset,
            splits=tuple(getattr(options, "splits", None)
                         or ("development", "reserved_diagnostic")),
            bootstrap_replicates=int(getattr(options, "bootstrap_replicates", 1000)
                                     or 1000),
            scoring_weights=scoring_weights)
        evaluation["artifact"] = str(options.artifact)
        if getattr(options, "output", None):
            _write_json_file(options.output, evaluation)
        if getattr(options, "output", None):
            return {
                "mlAction": action,
                "output": str(options.output),
                "artifact": str(options.artifact),
                "splits": {
                    split: {
                        "eligibleObservations": entry.get("eligibleObservations"),
                        "candidateCountPoissonLogScore": (
                            ((entry.get("evaluation") or {}).get("candidate") or {})
                            .get("count") or {}).get("pooled", {}).get("poissonLogScore"),
                        "candidateConversionBinomialLogScore": (
                            ((entry.get("evaluation") or {}).get("candidate") or {})
                            .get("conversion") or {}).get("pooled", {}).get("binomialLogScore"),
                    } for split, entry in evaluation["splits"].items()},
            }
        return _json_safe(evaluation)
    if action == "shooting-fixture":
        dataset = mf.read_feature_dataset(options.input)
        candidate = load_shooting_artifact(options.artifact)
        exposure = json.loads(Path(options.exposure).read_text(encoding="utf-8"))
        output = generate_fixture_output(
            candidate, dataset, options.case_id, exposure,
            scoring_weights=scoring_weights)
        _write_json_file(options.output, output)
        summary = {
            "mlAction": action,
            "output": str(options.output),
            "artifact": str(options.artifact),
            "caseId": options.case_id,
            "scenarioCount": len(output["scenarioIds"]),
            "drawCount": len(output["scoreDraws"]),
            "scenarioIdsSha256": mr.canonical_sha256(output["scenarioIds"]),
            "outputCanonicalSha256": mr.canonical_sha256(output),
            "forecastBasis": output["forecastBasis"],
            "coverageStatus": output["coverage"].get("status"),
            "minutesEqualsExposureGameMinutes": output["minutesDraws"] == [
                float(x) for x in exposure["gameMinutes"]],
            "shootingFields": ["pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta"],
            "nonShootingPlaceholderFields": ["oreb", "dreb", "ast", "stl", "blk",
                                             "tov", "pf", "tf", "ff"],
            "scoringVersion": output["scoringVersion"],
            "validation": "shared exposure/component/candidate validators passed",
        }
        if getattr(options, "summary_output", None):
            _write_json_file(options.summary_output, summary)
        return _json_safe(summary)
    if action == "shooting-fold-oof":
        dataset = mf.read_feature_dataset(options.input)
        store = None
        db_path = getattr(options, "a09b_db", None)
        if db_path:
            import sqlite3
            resolved = Path(db_path).resolve()
            if not resolved.exists():
                raise FileNotFoundError(f"SQLite DB copy not found: {resolved}")
            conn = sqlite3.connect(
                "file:" + str(resolved) + "?mode=ro", uri=True)
            try:
                # D02: the store keeps the read-only connection open so
                # external verification can re-resolve retained rows.
                store = mf.OutcomeRevisionStore(conn)
            except Exception:
                conn.close()
                raise
        split_manifest = None
        if getattr(options, "split_manifest", None):
            split_manifest = json.loads(
                Path(options.split_manifest).read_text(encoding="utf-8"))
        elif isinstance(dataset.get("manifest"), dict) and \
                dataset["manifest"].get("splitManifestVersion") == \
                mr.CORRECTED_SPLIT_MANIFEST_VERSION:
            split_manifest = dataset["manifest"]
        folds = getattr(options, "folds", None) or None
        evidence_kind = str(
            getattr(options, "evidence_kind", None) or DEFAULT_EVIDENCE_KIND)
        synthetic_only = bool(
            getattr(options, "synthetic_only", False)
            or "synthetic" in evidence_kind.casefold()
            or "fixture" in evidence_kind.casefold())
        not_real_evidence = bool(
            synthetic_only or "not_real" in evidence_kind.casefold()
            or "fixture" in evidence_kind.casefold())
        progress_fn = None
        if getattr(options, "progress", False):
            import sys
            def progress_fn(event):
                print(json.dumps(_json_safe(event), sort_keys=True),
                      file=sys.stderr, flush=True)
        result = fit_shooting_folds(
            dataset, folds=folds, store=store,
            split_manifest=split_manifest,
            scoring_weights=scoring_weights,
            require_authoritative=not bool(
                getattr(options, "allow_non_authoritative", False)),
            evidence_kind=evidence_kind,
            synthetic_only=synthetic_only,
            not_real_evidence=not_real_evidence,
            execution_timestamp=getattr(options, "execution_timestamp", None),
            progress=progress_fn)
        manifest = export_shooting_oof_artifacts(
            result, options.artifact_root, write_sha256sums=True)
        manifest_file = Path(options.artifact_root) / "oof_manifest.json"
        summary = {
            "mlAction": action,
            "artifactRoot": str(options.artifact_root),
            "manifest": str(manifest_file),
            "manifestFileSha256": _sha256_bytes(manifest_file.read_bytes()),
            "deterministicManifestSha256": manifest.get(
                "deterministicManifestSha256"),
            "oofVersion": result.get("oofVersion"),
            "candidateId": result.get("candidateId"),
            "shootingVersion": result.get("shootingVersion"),
            "evidenceKind": evidence_kind,
            "syntheticOnly": synthetic_only,
            "notRealEvidence": not_real_evidence,
            "scoringVersion": result.get("scoringVersion"),
            "folds": [
                {
                    "fold": entry.get("fold"),
                    "status": entry.get("status"),
                    "fitCutoff": entry.get("staticFitCutoff"),
                    "fitManifestAuthoritative": entry.get(
                        "fitManifestAuthoritative"),
                    "trainingOutcomeCount": (
                        (entry.get("training") or {}).get("outcomeCount")),
                    "trainingCaseCount": (
                        (entry.get("training") or {}).get("trainingCaseCount")),
                    "eligibleObservations": (
                        (entry.get("observations") or {}).get(
                            "eligibleObservations")),
                    "calibrationSourceFolds": (
                        (entry.get("oofCalibration") or {}).get("sourceFolds")),
                    "calibrationValidationObservations": (
                        (entry.get("oofCalibration") or {}).get(
                            "validationObservations")),
                    "calibrationDefaultsApplied": (
                        (entry.get("oofCalibration") or {}).get(
                            "defaultsApplied")),
                    "blockers": entry.get("blockers"),
                    "artifactDir": entry.get("artifactDir"),
                    "artifactManifestSha256": entry.get(
                        "artifactManifestSha256"),
                } for entry in result.get("folds") or []],
            "fitFolds": result.get("fitFolds"),
            "blockedFolds": result.get("blockedFolds"),
            "blockerSummary": result.get("blockerSummary"),
        }
        if getattr(options, "output", None):
            _write_json_file(options.output, manifest)
        return _json_safe(summary)
    if action == "shooting-fold-predict":
        dataset = mf.read_feature_dataset(options.input)
        exposure_package = load_a09a_exposure_package(
            options.exposure_package)
        thresholds = (tuple(float(value) for value in options.thresholds)
                      if getattr(options, "thresholds", None)
                      else DEFAULT_COMPACT_THRESHOLDS)
        package = export_fold_predictions_package(
            options.artifact_root, dataset,
            exposure_package=exposure_package,
            folds=(getattr(options, "folds", None) or None),
            draw_count=getattr(options, "draw_count", None),
            scoring_weights=scoring_weights,
            thresholds=thresholds,
            include_draws_path=getattr(options, "draws_output", None),
            seed_offset=int(getattr(options, "seed_offset", 0) or 0),
            generated_at_utc=getattr(options, "generated_at_utc", None))
        _write_json_file(options.output, package)
        summary = {
            "mlAction": action,
            "output": str(options.output),
            "drawsOutput": (str(options.draws_output)
                            if getattr(options, "draws_output", None) else None),
            "packageVersion": package.get("packageVersion"),
            "deterministicPackageSha256": package.get(
                "deterministicPackageSha256"),
            "artifactRoot": str(options.artifact_root),
            "caseCount": package["coverage"]["caseCount"],
            "statusCounts": package["coverage"]["statusCounts"],
            "byFold": package["coverage"]["byFold"],
            "exposureContractVersion": package.get(
                "exposureContractVersion"),
            "a09aExposureSeamVersion": package.get(
                "a09aExposureSeamVersion"),
            "scoringVersion": package.get("scoringVersion"),
        }
        if getattr(options, "summary_output", None):
            _write_json_file(options.summary_output, summary)
        return _json_safe(summary)
    raise ValueError(f"unknown shooting CLI action: {action!r}")


