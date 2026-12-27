"""Experimental Part II task 2 direct score quantile model.

Fits one scikit-learn ``HistGradientBoostingRegressor`` per conditional FPTS
quantile on verified played-game outcomes using Part II task 1 features only.
The candidate emits score-only ``scoreDraws``; it never emits a raw box score
or invented minutes and rejects rescoring under different scoring weights.

Imports of scikit-learn are lazy (inside fitting helpers), so ordinary lookup
and the default forecast path never import scikit-learn or this module.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import ml_features as mf
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as sl

CANDIDATE_ID = "direct_gbdt_score_quantile"
# A16a compatibility bump: direct training targets and outcome availability
# now use canonical minute-aware scoring lines; stale count-only artifacts and
# OOF/export caches are invalidated.
CANDIDATE_VERSION = "part2-task2-direct-quantile-2"
SCHEMA_VERSION = "part2-task2-direct-quantile-artifact-2"
TUNING_VERSION = "part2-task2-direct-tuning-2"

FEATURE_LEVEL = "core_plus_matchup_role_quarter"
FEATURE_COLUMNS = tuple(mf.feature_columns(FEATURE_LEVEL))
FEATURE_INDICES = tuple(mf.FEATURE_INDEX[name] for name in FEATURE_COLUMNS)
# Case feature vectors always carry the full frozen task 1 schema (283
# columns). The selected level is a prefix subset (indices 0..261), but
# schema validation still requires the complete task 1 vector so truncated
# or missing columns are rejected explicitly.
REQUIRED_FEATURE_VECTOR_LENGTH = len(mf.FEATURE_COLUMNS)
EXPECTED_FEATURE_COLUMNS_SHA256 = mr.canonical_sha256(list(mf.FEATURE_COLUMNS))

QUANTILE_GRID = (
    0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975,
    0.99,
)
TUNING_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
TUNING_GRID = ((15, 40), (15, 80), (31, 40), (31, 80))

DEFAULT_MAX_LEAF_NODES = 15
DEFAULT_MIN_SAMPLES_LEAF = 40
DEFAULT_MAX_ITER = 200
DEFAULT_LEARNING_RATE = 0.05
DEFAULT_L2_REGULARIZATION = 1.0
FIT_RANDOM_SEED = 20261220

CALIBRATION_MODE_NONE = "none"
CALIBRATION_MODE_PIT = "earlier_block_pit"
CALIBRATION_VERSION = "direct-pit-calibration-2"
LEGACY_CALIBRATION_VERSION = "direct-pit-calibration-1"
CALIBRATION_EVIDENCE_CONTRACT_VERSION = "c21a-earlier-label-cutoff-1"
CALIBRATION_PREDICTION_BASIS = (
    "reconstructed_earlier_fold_oof_predictions_not_issued_historical_forecasts")
CALIBRATION_LABEL_EVIDENCE_VERSION = "c21a-calibration-label-evidence-1"
CALIBRATION_PREDICTION_EVIDENCE_VERSION = "c21a-calibration-prediction-evidence-1"
CALIBRATION_KNOT_COUNT = 1001
CALIBRATION_PROB_GRID = np.linspace(0.0, 1.0, CALIBRATION_KNOT_COUNT)
# D19 producing-fit evidence contract shared by direct tuning cache and
# earlier-fold quantile calibration prediction sets.
PRODUCING_FIT_EVIDENCE_VERSION = "d19-producing-fit-evidence-1"
PRODUCING_FIT_REQUIRED_FIELDS = (
    "fitManifestVersion", "fitInformationCutoff",
    "fitInformationCutoffBoundary", "fitInformationCutoffSemantics",
    "fitInformationCutoffDateOnly", "fitInformationCutoffLatestIncludedDate",
    "maxInputAvailability", "maxInputAvailabilitySource",
    "maxInputAvailabilityEvidenceQuality", "trainingOutcomeIdsSha256",
    "trainingOutcomeCount", "trainingOutcomeDateRange", "inputsSha256",
    "executionTimestamp", "fitType", "retrospective", "authoritative",
    "candidateId", "candidateVersion", "modelVersion",
    "preprocessingVersion", "featureVersion", "featureContractVersion",
    "featureColumnsSha256", "scoringVersion", "scoringWeightsSha256",
    "modelConfigSha256",
)
PRODUCING_FIT_CALIBRATION_EVIDENCE_FIELDS = (
    "predictionArtifactIdentity", "predictionArtifactIdentitySha256",
    "producerFitEvidenceVersion", "producerFitId", "producerFitSha256",
    "producerFitManifestSha256", "producerFitAuthoritative",
    "producerFitEvidenceStatus", "producingFitInformationCutoff",
    "producingFitMaxInputAvailability",
)

EARLIER_TUNING_FOLDS = (1, 2, 3, 4)
DEVELOPMENT_FOLDS = (5, 6)


def _finite_float(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def quantize_scores(values):
    """Round scores to two decimals with ROUND_HALF_UP (away from zero).

    This matches the existing scorer's ``Decimal.quantize(0.01, ROUND_HALF_UP)``
    convention and its cents fast path, while remaining vectorized.
    """
    arr = np.asarray(values, dtype=np.float64)
    scaled = arr * 100.0
    nearest = np.where(
        scaled >= 0.0,
        np.floor(scaled + 0.5 + 1e-9),
        np.ceil(scaled - 0.5 - 1e-9),
    )
    result = nearest / 100.0
    result = np.where(result == 0.0, 0.0, result)
    return result


def inverse_cdf_from_quantiles(probabilities, quantile_grid, sorted_values):
    """Linear inverse CDF with flat q_min/q_max tails outside the grid."""
    probs = np.asarray(probabilities, dtype=np.float64)
    grid = np.asarray(quantile_grid, dtype=np.float64)
    values = np.asarray(sorted_values, dtype=np.float64)
    if values.ndim != 1 or len(values) != len(grid):
        raise ValueError("quantile values and grid lengths differ")
    if np.any(np.diff(grid) <= 0):
        raise ValueError("quantile grid must be strictly increasing")
    if np.any(np.diff(values) < 0):
        raise ValueError("sorted quantile values must be nondecreasing")
    return np.interp(probs, grid, values, left=float(values[0]),
                     right=float(values[-1]))


def quantile_draws(raw_quantiles, draw_count, *, quantile_grid=QUANTILE_GRID,
                   calibration_block=None):
    """Deterministic inverse-CDF draw grid from raw quantile predictions.

    Returns ``(draws, diagnostics)`` where draws are two-decimal
    ROUND_HALF_UP scores on the deterministic midpoint probability grid
    ``u_i = (i + 0.5) / N``.  If ``calibration_block`` is provided, the
    consistent inverse map ``Q_cal(u) = Q_raw(H^{-1}(u))`` is applied.
    """
    n = int(draw_count)
    if n <= 0:
        raise ValueError("draw_count must be positive")
    raw = np.asarray(raw_quantiles, dtype=np.float64)
    grid = np.asarray(quantile_grid, dtype=np.float64)
    if raw.ndim != 1 or len(raw) != len(grid):
        raise ValueError("raw quantiles must match quantile grid length")
    if not np.all(np.isfinite(raw)):
        raise ValueError("raw quantiles must be finite")
    diffs = raw[1:] - raw[:-1]
    crossing_count = int(np.sum(diffs < 0.0))
    max_violation = float(-np.min(diffs)) if crossing_count else 0.0
    equal_pairs = int(np.sum(diffs == 0.0))
    sorted_values = np.sort(raw)
    diagnostics = {
        "rawQuantiles": [float(v) for v in raw],
        "monotoneQuantiles": [float(v) for v in sorted_values],
        "crossingCount": crossing_count,
        "maxAdjacentViolation": max_violation,
        "hadCrossing": bool(crossing_count > 0),
        "equalAdjacentPairs": equal_pairs,
        "monotoneRearrangement": "sort_ascending",
    }
    u = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    calibration_mode = CALIBRATION_MODE_NONE
    if calibration_block is not None and calibration_block.get("mode") != CALIBRATION_MODE_NONE:
        if calibration_block.get("mode") != CALIBRATION_MODE_PIT:
            raise ValueError("unknown calibration mode")
        knots = calibration_block.get("inversePitKnots")
        if not isinstance(knots, (list, tuple, np.ndarray)) or \
                len(knots) != CALIBRATION_KNOT_COUNT:
            raise ValueError("calibration block missing inverse PIT knots")
        knot_values = np.asarray(knots, dtype=np.float64)
        if not np.all(np.isfinite(knot_values)) or np.any(knot_values < 0.0) or \
                np.any(knot_values > 1.0) or np.any(np.diff(knot_values) < 0.0):
            raise ValueError("calibration knots must be finite monotone in [0,1]")
        if knot_values.shape != CALIBRATION_PROB_GRID.shape:
            raise ValueError("calibration probability grid length mismatch")
        # Consistent inverse-map procedure:
        # H^{-1}(u) is the weighted empirical PIT quantile map, then
        # Q_cal(u) = Q_raw(H^{-1}(u)).
        u = np.interp(u, CALIBRATION_PROB_GRID, knot_values)
        calibration_mode = CALIBRATION_MODE_PIT
    draws = inverse_cdf_from_quantiles(u, grid, sorted_values)
    draws = quantize_scores(draws)
    diagnostics["calibrationMode"] = calibration_mode
    return draws, diagnostics


def cdf_from_sorted_quantiles(actual, sorted_values, quantile_grid=QUANTILE_GRID):
    """Deterministic midpoint PIT ``F_raw(actual)`` for an inverse CDF.

    The inverse CDF is piecewise linear between grid quantiles and flat at the
    .01/.99 endpoints.  Exact quantile-value ties use the midpoint of the
    probability plateau interval so point masses are handled deterministically.
    """
    y = float(actual)
    v = np.asarray(sorted_values, dtype=np.float64)
    q = np.asarray(quantile_grid, dtype=np.float64)
    if v.ndim != 1 or len(v) != len(q) or np.any(np.diff(v) < 0.0):
        raise ValueError("sorted quantile values do not match grid")
    if not math.isfinite(y):
        raise ValueError("actual value must be finite")
    if y < v[0]:
        return 0.0
    if y > v[-1]:
        return 1.0
    a = int(np.searchsorted(v, y, side="left"))
    b = int(np.searchsorted(v, y, side="right")) - 1
    if a > b:
        # b == a - 1; strictly between v[b] and v[a].
        span = float(v[a] - v[b])
        if span <= 0.0:
            return float(q[b])
        frac = (y - float(v[b])) / span
        return float(q[b] + (q[a] - q[b]) * frac)
    # y equals a quantile plateau spanning indices a..b.
    lower = 0.0 if a == 0 else float(q[a])
    upper = 1.0 if b == len(v) - 1 else float(q[b])
    return float(0.5 * (lower + upper))


def _weighted_empirical_quantile(values, weights, probabilities):
    order = np.argsort(values, kind="stable")
    sorted_values = np.asarray(values, dtype=np.float64)[order]
    sorted_weights = np.asarray(weights, dtype=np.float64)[order]
    total = float(sorted_weights.sum())
    if total <= 0.0:
        raise ValueError("calibration weights must sum to a positive value")
    cumulative = np.cumsum(sorted_weights) / total
    midpoints = cumulative - 0.5 * sorted_weights / total
    knots = np.interp(np.asarray(probabilities, dtype=np.float64), midpoints,
                      sorted_values, left=float(sorted_values[0]),
                      right=float(sorted_values[-1]))
    return knots


def _is_sha256_hex(value):
    return (isinstance(value, str) and len(value) == 64
            and all(ch in "0123456789abcdef" for ch in value))


def prediction_content_sha256(*, case_id, outcome_id, origin, raw_quantiles,
                              fold=None, quantile_grid=None, config=None):
    """Canonical content hash binding a prediction vector to its case identity."""
    payload = {
        "caseId": str(case_id),
        "outcomeId": str(outcome_id),
        "origin": replay.canonical_origin(origin),
        "rawQuantiles": [float(v) for v in np.asarray(
            raw_quantiles, dtype=np.float64)],
    }
    if fold is not None:
        payload["fold"] = int(fold)
    if quantile_grid is not None:
        payload["quantileGrid"] = [float(q) for q in quantile_grid]
    if config is not None:
        payload["config"] = copy.deepcopy(config)
    return mr.canonical_sha256(payload)


def _calibration_artifact_hash(block):
    if not isinstance(block, dict):
        raise ValueError("calibration block must be a dict")
    payload = {
        key: copy.deepcopy(value) for key, value in block.items()
        if key != "calibrationArtifactSha256"}
    return mr.canonical_sha256(payload)


def canonical_scoring_weights_sha256(weights):
    """Canonical hash of exact scoring weights (alternate-score identity)."""
    if not isinstance(weights, dict) or not weights:
        raise ValueError("scoring weights must be a nonempty mapping")
    normalized = {}
    for key, value in weights.items():
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("scoring weights must be finite")
        normalized[str(key)] = number
    return mr.canonical_sha256(normalized)


def prediction_records_sha256(records):
    """Canonical hash of prediction record identity and evaluation weights."""
    rows = []
    for record in records or ():
        rows.append({
            "caseId": str(record["caseId"]),
            "outcomeId": str(record["outcomeId"]),
            "fold": int(record.get("fold", -1) or -1),
            "origin": replay.canonical_origin(record["origin"]),
            "weight": float(record.get("weight", 1.0)),
        })
    rows.sort(key=lambda item: (
        item["outcomeId"], item["caseId"], item["fold"], item["origin"]))
    return mr.canonical_sha256(rows)


def validate_producing_fit_identity(
        identity, *, context="producing fit",
        expected_identity_sha=None, expected_fold=None,
        expected_block_id=None, expected_config=None,
        expected_tuning_quantiles=None, expected_scoring_version=None,
        expected_scoring_weights=None, expected_prediction_digest=None,
        expected_prediction_set_id=None, expected_prediction_count=None,
        expected_case_ids_sha256=None, expected_outcome_ids_sha256=None,
        expected_prediction_records_sha256=None,
        expected_training_membership=None,
        expected_producer_fit_manifest_sha=None,
        prediction_origins=None, selecting_origin=None,
        selecting_cutoff=None, require_authoritative=False,
        require_exact_origins=True):
    """Validate a D19 producing-fit prediction-set identity.

    Raises ``ValueError`` for malformed/missing proof, chronology leakage,
    changed fit/prediction identities, mismatched scoring/config/quantiles,
    or changed training membership.  Returns a compact validated summary.
    """
    if not isinstance(identity, dict):
        raise ValueError(f"{context}: producing fit identity must be a mapping")
    if expected_identity_sha is not None:
        if not _is_sha256_hex(expected_identity_sha) or \
                mr.canonical_sha256(identity) != expected_identity_sha:
            raise ValueError(
                f"{context}: predictionArtifactIdentity hash mismatch or invalid")
    if identity.get("producerFitEvidenceVersion") != \
            PRODUCING_FIT_EVIDENCE_VERSION:
        raise ValueError(
            f"{context}: unsupported/missing producingFitEvidenceVersion")
    if identity.get("issuedHistoricalForecast") is not False:
        raise ValueError(
            f"{context}: reconstructed predictions cannot claim issued "
            "historical forecast status")
    if str(identity.get("predictionBasis") or "").strip() == "":
        raise ValueError(f"{context}: missing predictionBasis")
    producer = identity.get("producerFit")
    if not isinstance(producer, dict):
        raise ValueError(f"{context}: missing producerFit evidence")
    producer_sha = identity.get("producerFitSha256")
    if not _is_sha256_hex(producer_sha) or \
            mr.canonical_sha256(producer) != producer_sha:
        raise ValueError(f"{context}: producerFit evidence hash mismatch")
    for field in PRODUCING_FIT_REQUIRED_FIELDS:
        if field not in producer or producer.get(field) in (None, ""):
            raise ValueError(f"{context}: producerFit missing {field}")
    manifest_sha = identity.get("producerFitManifestSha256")
    if not _is_sha256_hex(manifest_sha):
        raise ValueError(
            f"{context}: missing/invalid producerFitManifestSha256")
    if identity.get("fitManifestSha256") != manifest_sha:
        raise ValueError(
            f"{context}: fitManifestSha256 disagrees with producerFitManifestSha256")
    if expected_producer_fit_manifest_sha is not None and \
            str(manifest_sha) != str(expected_producer_fit_manifest_sha):
        raise ValueError(
            f"{context}: producerFitManifestSha256 disagrees with expected fit")
    fit_id = str(identity.get("producerFitId") or identity.get("fitId") or "")
    if not fit_id:
        raise ValueError(f"{context}: missing producerFitId")
    if identity.get("fitId") not in (None, "") and \
            str(identity.get("fitId")) != fit_id:
        raise ValueError(f"{context}: fitId disagrees with producerFitId")
    producer_authoritative = bool(producer.get("authoritative"))
    if identity.get("fitManifestAuthoritative") is not None:
        if bool(identity.get("fitManifestAuthoritative")) != producer_authoritative:
            raise ValueError(
                f"{context}: fitManifestAuthoritative disagrees with producerFit")
    if "fitAuthoritative" in identity and \
            bool(identity.get("fitAuthoritative")) != producer_authoritative:
        raise ValueError(
            f"{context}: fitAuthoritative disagrees with producerFit")
    cutoff_raw = producer["fitInformationCutoff"]
    if replay.is_placeholder_cutoff(cutoff_raw):
        raise ValueError(f"{context}: placeholder producing fit cutoff")
    cutoff_res = replay.resolve_cutoff(
        cutoff_raw, label=f"{context}: producerFit fitInformationCutoff")
    if str(cutoff_res["value"]) != str(cutoff_raw):
        raise ValueError(f"{context}: producer fit cutoff normalization mismatch")
    if producer.get("fitInformationCutoffDateOnly") is not cutoff_res["dateOnly"]:
        raise ValueError(
            f"{context}: producer fit cutoff dateOnly flag disagrees with cutoff")
    if replay.parse_timestamp(producer["fitInformationCutoffBoundary"]) != \
            replay.parse_timestamp(cutoff_res["boundary"]):
        raise ValueError(
            f"{context}: producer fit cutoff boundary disagrees with cutoff")
    if producer.get("fitInformationCutoffSemantics") != cutoff_res["semantics"]:
        raise ValueError(
            f"{context}: producer fit cutoff semantics disagree with cutoff")
    if str(producer.get("fitInformationCutoffLatestIncludedDate")) != \
            str(cutoff_res["latestIncludedDate"]):
        raise ValueError(
            f"{context}: producer fit latest included date disagrees with cutoff")
    if cutoff_res["dateOnly"] and require_authoritative:
        raise ValueError(
            f"{context}: date-only producing fit cutoff cannot qualify as "
            "authoritative evidence")
    max_input_raw = producer["maxInputAvailability"]
    if replay._is_date_only_cutoff(max_input_raw):
        if require_authoritative:
            raise ValueError(
                f"{context}: date-only maxInputAvailability cannot qualify as "
                "authoritative evidence")
        max_input = replay.resolve_cutoff(
            max_input_raw, label=f"{context}: maxInputAvailability"
        )["latestAllowedInputAvailability"]
    else:
        max_input = replay.canonical_timestamp(
            max_input_raw, label=f"{context}: maxInputAvailability")
    if replay.parse_timestamp(max_input) > replay.parse_timestamp(
            cutoff_res["latestAllowedInputAvailability"]):
        raise ValueError(
            f"{context}: producer maxInputAvailability exceeds fit cutoff "
            "allowed availability")
    max_quality = producer.get("maxInputAvailabilityEvidenceQuality")
    if max_quality not in replay.INPUT_EVIDENCE_QUALITIES:
        raise ValueError(
            f"{context}: invalid maxInputAvailabilityEvidenceQuality {max_quality!r}")
    if require_authoritative:
        if not producer_authoritative:
            raise ValueError(
                f"{context}: non-authoritative producing fit cannot qualify as "
                "authoritative evidence")
        if max_quality not in replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES:
            raise ValueError(
                f"{context}: non-authoritative maxInputAvailability cannot "
                "qualify as authoritative evidence")
    execution_iso = replay.canonical_timestamp(
        producer["executionTimestamp"], label=f"{context}: executionTimestamp")
    if str(identity.get("fitExecutionTimestamp") or "") not in ("", execution_iso):
        if replay.parse_timestamp(identity["fitExecutionTimestamp"]) != \
                replay.parse_timestamp(execution_iso):
            raise ValueError(
                f"{context}: fitExecutionTimestamp disagrees with producerFit")
    training_range = producer.get("trainingOutcomeDateRange")
    if not isinstance(training_range, dict) or "from" not in training_range \
            or "to" not in training_range:
        raise ValueError(
            f"{context}: producerFit trainingOutcomeDateRange invalid")
    if training_range.get("to") not in (None, "") and \
            str(training_range["to"])[:10] > cutoff_res["latestIncludedDate"]:
        raise ValueError(
            f"{context}: producerFit training outcomes exceed fit cutoff")
    if not _is_sha256_hex(producer.get("trainingOutcomeIdsSha256")) or \
            not _is_sha256_hex(producer.get("inputsSha256")) or \
            not _is_sha256_hex(producer.get("modelConfigSha256")):
        raise ValueError(f"{context}: producerFit hashes invalid")
    count = producer.get("trainingOutcomeCount")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError(f"{context}: producerFit trainingOutcomeCount invalid")
    if identity.get("trainingOutcomeIdsSha256") not in (None, "") and \
            identity["trainingOutcomeIdsSha256"] != \
            producer["trainingOutcomeIdsSha256"]:
        raise ValueError(
            f"{context}: trainingOutcomeIdsSha256 disagrees with producerFit")
    if identity.get("trainingCutoff") not in (None, "") and \
            str(identity["trainingCutoff"]) != str(producer["fitInformationCutoff"]):
        raise ValueError(
            f"{context}: trainingCutoff disagrees with producerFit fitInformationCutoff")
    if identity.get("fitMaxInputAvailability") not in (None, "") and \
            replay.parse_timestamp(identity["fitMaxInputAvailability"]) != \
            replay.parse_timestamp(max_input):
        raise ValueError(
            f"{context}: fitMaxInputAvailability disagrees with producerFit")
    # Feature / scoring identity.
    if producer.get("featureVersion") != mf.FEATURE_VERSION:
        raise ValueError(f"{context}: producer featureVersion mismatch")
    if producer.get("featureContractVersion") != mf.FEATURE_CONTRACT_VERSION:
        raise ValueError(f"{context}: producer featureContractVersion mismatch")
    if producer.get("featureColumnsSha256") != EXPECTED_FEATURE_COLUMNS_SHA256:
        raise ValueError(f"{context}: producer featureColumnsSha256 mismatch")
    for source in (identity, producer):
        if source.get("featureVersion") not in (None, "", mf.FEATURE_VERSION):
            raise ValueError(f"{context}: featureVersion mismatch")
    expected_weights_sha = None
    if expected_scoring_weights is not None:
        expected_weights_sha = canonical_scoring_weights_sha256(
            dict(expected_scoring_weights))
    if expected_scoring_version is not None:
        if str(producer.get("scoringVersion")) != str(expected_scoring_version):
            raise ValueError(f"{context}: producer scoringVersion mismatch")
        if identity.get("scoringVersion") not in (
                None, "", str(expected_scoring_version)):
            raise ValueError(f"{context}: scoringVersion mismatch")
    if expected_weights_sha is not None:
        if str(producer.get("scoringWeightsSha256")) != expected_weights_sha:
            raise ValueError(
                f"{context}: alternate scoring identity (scoringWeightsSha256) mismatch")
        if identity.get("scoringWeightsSha256") not in (
                None, "", expected_weights_sha):
            raise ValueError(
                f"{context}: scoringWeightsSha256 mismatch")
    declared_weights_sha = identity.get("scoringWeightsSha256")
    if declared_weights_sha not in (None, "") and \
            str(declared_weights_sha) != str(producer.get("scoringWeightsSha256")):
        raise ValueError(
            f"{context}: scoringWeightsSha256 disagrees with producerFit")
    # Configuration identity.
    config = identity.get("modelConfig")
    if config is None:
        config = identity.get("config")
    if config is not None:
        if not isinstance(config, dict):
            raise ValueError(f"{context}: identity modelConfig must be mapping")
        if mr.canonical_sha256(config) != producer["modelConfigSha256"]:
            raise ValueError(
                f"{context}: modelConfigSha256 disagrees with modelConfig")
        if identity.get("modelConfigSha256") not in (
                None, "", producer["modelConfigSha256"]):
            raise ValueError(
                f"{context}: modelConfigSha256 disagrees with producerFit")
    if expected_config is not None:
        expected_cfg_sha = mr.canonical_sha256(dict(expected_config))
        if producer["modelConfigSha256"] != expected_cfg_sha:
            raise ValueError(
                f"{context}: producing fit configuration hash mismatch")
        if config is not None and mr.canonical_sha256(config) != expected_cfg_sha:
            raise ValueError(
                f"{context}: identity configuration disagrees with cached config")
        if "configKey" in identity and identity.get("configKey") not in (None, ""):
            expected_key = [int(expected_config["max_leaf_nodes"]),
                            int(expected_config["min_samples_leaf"])]
            if [int(v) for v in identity["configKey"]] != expected_key:
                raise ValueError(f"{context}: configKey disagrees with config")
    # Fold / block identity.
    if expected_fold is not None:
        for field in ("fold",):
            if int(identity.get(field, -999999)) != int(expected_fold):
                raise ValueError(f"{context}: {field} mismatch")
        if int(producer.get("fold", expected_fold)) != int(expected_fold):
            raise ValueError(f"{context}: producer fit fold mismatch")
    if expected_block_id is not None and \
            str(identity.get("blockId")) != str(expected_block_id):
        raise ValueError(f"{context}: blockId mismatch")
    if expected_tuning_quantiles is not None:
        expected_q = [float(q) for q in expected_tuning_quantiles]
        declared_q = identity.get("tuningQuantiles")
        if not isinstance(declared_q, list) or \
                [float(q) for q in declared_q] != expected_q:
            raise ValueError(
                f"{context}: tuningQuantiles order/list mismatch")
        labels = identity.get("quantileLabels")
        if labels is not None and \
                list(labels) != [str(float(q)) for q in expected_q]:
            raise ValueError(
                f"{context}: quantileLabels order disagrees with tuningQuantiles")
    # Prediction identity.
    digest = identity.get("predictionsContentSha256")
    if not _is_sha256_hex(digest):
        raise ValueError(
            f"{context}: missing/invalid predictionsContentSha256")
    if identity.get("predictionDigest") not in (None, "", digest):
        raise ValueError(
            f"{context}: predictionDigest disagrees with predictionsContentSha256")
    if expected_prediction_digest is not None and \
            str(expected_prediction_digest) != str(digest):
        raise ValueError(
            f"{context}: predictionsContentSha256 disagrees with prediction set")
    if expected_prediction_set_id is not None and \
            str(identity.get("predictionSetId")) != str(expected_prediction_set_id):
        raise ValueError(f"{context}: predictionSetId mismatch")
    if expected_prediction_count is not None and \
            int(identity.get("predictionCount", -1)) != int(expected_prediction_count):
        raise ValueError(f"{context}: predictionCount mismatch")
    if expected_case_ids_sha256 is not None and \
            str(identity.get("caseIdsSha256")) != str(expected_case_ids_sha256):
        raise ValueError(f"{context}: caseIdsSha256 mismatch")
    if expected_outcome_ids_sha256 is not None and \
            str(identity.get("outcomeIdsSha256")) != str(expected_outcome_ids_sha256):
        raise ValueError(f"{context}: outcomeIdsSha256 mismatch")
    if expected_prediction_records_sha256 is not None:
        declared_records_sha = identity.get("predictionRecordsSha256")
        if not _is_sha256_hex(declared_records_sha) or \
                str(declared_records_sha) != str(expected_prediction_records_sha256):
            raise ValueError(
                f"{context}: predictionRecordsSha256 disagrees with cached "
                "prediction records/weights")
    for field in ("fold", "blockId"):
        if identity.get(field) in (None, ""):
            raise ValueError(f"{context}: identity missing {field}")
    # Training membership consistency checks.
    if expected_training_membership:
        for key in ("trainingCaseIdsSha256", "trainingOutcomeIdsSha256",
                    "snapshotSha256", "trainingCaseCount",
                    "snapshotOutcomeIdsSha256", "snapshotOutcomeCount"):
            if key in producer and key in expected_training_membership:
                left = producer.get(key)
                right = expected_training_membership.get(key)
                if left != right:
                    raise ValueError(
                        f"{context}: training membership {key} disagrees with "
                        "producing fit snapshot")
            top_key = key if key in identity else None
            if top_key is not None and key in expected_training_membership and \
                    identity.get(top_key) != expected_training_membership[key]:
                raise ValueError(
                    f"{context}: identity {top_key} disagrees with producing fit")
    # Chronology: producing fit must predate its own prediction origin(s) and,
    # when supplied, the selection cutoff/origin.
    origins = [replay.canonical_origin(item) for item in (prediction_origins or [])]
    if origins:
        earliest_origin = min(origins, key=replay.parse_timestamp)
        try:
            replay.validate_information_cutoff(
                producer["fitInformationCutoff"], origin=earliest_origin,
                label="producingFitInformationCutoff", context=context)
        except ValueError as error:
            raise ValueError(f"{context}: producing fit leakage: {error}") from error
        if replay.parse_timestamp(max_input) >= replay.parse_timestamp(earliest_origin):
            raise ValueError(
                f"{context}: producer maxInputAvailability {max_input} is not "
                f"strictly before prediction origin {earliest_origin}")
        if require_exact_origins:
            for origin_iso in origins:
                if replay.parse_timestamp(max_input) >= \
                        replay.parse_timestamp(origin_iso):
                    raise ValueError(
                        f"{context}: producer maxInputAvailability {max_input} is "
                        f"not strictly before prediction origin {origin_iso}")
    if selecting_origin not in (None, ""):
        select_origin_iso = replay.canonical_origin(selecting_origin)
        try:
            replay.validate_information_cutoff(
                producer["fitInformationCutoff"], origin=select_origin_iso,
                label="producingFitInformationCutoff", context=context)
        except ValueError as error:
            raise ValueError(f"{context}: producing fit leakage: {error}") from error
        if replay.parse_timestamp(max_input) >= \
                replay.parse_timestamp(select_origin_iso):
            raise ValueError(
                f"{context}: producer maxInputAvailability {max_input} is not "
                f"strictly before selection origin {select_origin_iso}")
    if selecting_cutoff not in (None, ""):
        select_cut_res = replay.resolve_cutoff(
            selecting_cutoff, label=f"{context}: selecting cutoff")
        if replay.parse_timestamp(cutoff_res["boundary"]) >= \
                replay.parse_timestamp(select_cut_res["boundary"]):
            raise ValueError(
                f"{context}: producing fit cutoff {cutoff_res['value']} is not "
                f"strictly before selection cutoff {select_cut_res['value']}")
        if replay.parse_timestamp(max_input) > replay.parse_timestamp(
                select_cut_res["latestAllowedInputAvailability"]):
            raise ValueError(
                f"{context}: producer maxInputAvailability {max_input} exceeds "
                "selection cutoff allowed availability")
    return {
        "valid": True,
        "producerFitEvidenceVersion": PRODUCING_FIT_EVIDENCE_VERSION,
        "producerFitId": fit_id,
        "producerFitSha256": producer_sha,
        "producerFitManifestSha256": manifest_sha,
        "producerFitAuthoritative": producer_authoritative,
        "fitInformationCutoff": cutoff_res["value"],
        "maxInputAvailability": max_input,
        "executionTimestamp": execution_iso,
        "fold": identity.get("fold"),
        "blockId": identity.get("blockId"),
        "predictionSetId": identity.get("predictionSetId"),
        "predictionsContentSha256": digest,
        "scoringVersion": producer.get("scoringVersion"),
        "scoringWeightsSha256": producer.get("scoringWeightsSha256"),
    }


def _canonical_label_revision_entries(entries):
    normalized = [copy.deepcopy(entry) for entry in (entries or ())]
    normalized.sort(key=lambda item: (
        str(item.get("outcomeId", "")), str(item.get("caseId", "")),
        int(item.get("fold", -1) or -1),
        str(item.get("targetDate", "")), str(item.get("origin", "")),
        str(item.get("predictionSetId", "")),
        str(item.get("predictionContentSha256", "")),
        str(item.get("labelRevisionId", ""))))
    return normalized


def calibration_label_evidence_sha256(entries):
    return mr.canonical_sha256(_canonical_label_revision_entries(entries))


def _prediction_membership_entries(entries):
    return sorted(
        [{
            "caseId": str(item.get("caseId", "")),
            "outcomeId": str(item.get("outcomeId", "")),
            "fold": int(item.get("fold", -1) or -1),
            "origin": str(item.get("origin", "")),
            "targetDate": str(item.get("targetDate", "")),
            "predictionSetId": str(item.get("predictionSetId", "")),
            "predictionContentSha256": str(
                item.get("predictionContentSha256", "")),
            "rawFitManifestSha256": str(
                item.get("rawFitManifestSha256", "")),
            "modelStateSha256": str(item.get("modelStateSha256", "")),
        } for item in (entries or ())],
        key=lambda item: (
            item["outcomeId"], item["caseId"], item["fold"], item["origin"],
            item["predictionSetId"], item["predictionContentSha256"],
            item["rawFitManifestSha256"], item["modelStateSha256"]))


def calibration_prediction_membership_sha256(entries):
    return mr.canonical_sha256(_prediction_membership_entries(entries))


def _validate_strict_calibration_record(record, *, cutoff_res, quantile_grid,
                                        scoring_version_seen,
                                        require_producing_fit_evidence=False):
    """Validate one caller-supplied calibration record with label evidence.

    Returns ``(record_with_evidence, label_entry, scoring_version)``.
    """
    if not isinstance(record, dict):
        raise ValueError("calibration record must be a dict")
    case_id = str(record.get("caseId") or "").strip()
    outcome_id = str(record.get("outcomeId") or "").strip()
    target_day = str(record.get("targetDate", ""))[:10]
    game_id = str(record.get("gameId") or "").strip()
    player_id = str(record.get("playerId") or "").strip()
    if "|" in outcome_id and (not game_id or not player_id or not target_day):
        parts = outcome_id.split("|")
        if len(parts) == 3:
            target_day = target_day or parts[0][:10]
            game_id = game_id or parts[1]
            player_id = player_id or parts[2]
    if not case_id:
        raise ValueError("calibration record missing canonical caseId")
    if not outcome_id or not target_day or not game_id or not player_id:
        raise ValueError("calibration record missing canonical outcome identity")
    if mf.outcome_id(target_day, game_id, player_id) != outcome_id:
        raise ValueError(
            "calibration record outcomeId disagrees with target/game/player identity")
    origin_raw = record.get("origin")
    if origin_raw in (None, ""):
        raise ValueError("calibration record missing prediction origin")
    origin_iso = replay.canonical_origin(origin_raw)
    identity = replay.canonical_identity(
        origin=origin_iso, target_date=target_day, game_id=game_id,
        player_id=player_id)
    if identity["caseId"] != case_id:
        raise ValueError(
            "calibration record caseId disagrees with canonical case identity")
    fold_raw = record.get("fold")
    if fold_raw in (None, ""):
        raise ValueError("calibration record missing fold identity")
    fold = int(fold_raw)
    if fold <= 0:
        raise ValueError("calibration record fold must be a positive fold number")
    rec_scoring = str(record.get("scoringVersion") or "").strip()
    if not rec_scoring:
        raise ValueError("calibration record missing scoringVersion")
    if scoring_version_seen is None:
        scoring_version_seen = rec_scoring
    elif rec_scoring != scoring_version_seen:
        raise ValueError(
            "calibration records mix incompatible scoringVersion values")
    weight = float(record.get("weight", 1.0))
    if not math.isfinite(weight) or weight <= 0.0:
        raise ValueError("calibration record actual/weight invalid")
    # Strict earlier-label evidence.
    revision_id = str(
        record.get("labelRevisionId")
        or record.get("outcomeRevisionId") or "").strip()
    if not revision_id:
        raise ValueError("calibration record missing labelRevisionId")
    revision_hash = str(
        record.get("labelRevisionHash")
        or record.get("outcomeRevisionHash") or "").strip()
    if not _is_sha256_hex(revision_hash):
        raise ValueError(
            "calibration record missing or invalid labelRevisionHash")
    revision_source = str(
        record.get("labelRevisionSource")
        or record.get("outcomeRevisionSource") or "").strip()
    if not revision_source:
        raise ValueError("calibration record missing labelRevisionSource")
    available_raw = (record.get("labelAvailableAt")
                     or record.get("outcomeRevisionKnownFrom"))
    if available_raw in (None, "") or replay._is_date_only_cutoff(available_raw):
        raise ValueError(
            "calibration record missing observed label timestamp; blank or "
            "date-only availability cannot claim authoritative labels")
    available_iso = replay.canonical_timestamp(
        available_raw, label="labelAvailableAt")
    allowed = cutoff_res["latestAllowedInputAvailability"]
    if replay.parse_timestamp(available_iso) > replay.parse_timestamp(allowed):
        raise ValueError(
            f"calibration record labelAvailableAt {available_iso} exceeds "
            f"information cutoff allowed availability {allowed}")
    known_until_raw = record.get("labelKnownUntil")
    known_until_iso = None
    if known_until_raw not in (None, ""):
        known_until_iso = replay.canonical_timestamp(
            known_until_raw, label="labelKnownUntil")
        if replay.parse_timestamp(known_until_iso) <= replay.parse_timestamp(allowed):
            raise ValueError(
                "calibration record label revision was superseded at information cutoff")
    if str(record.get("labelStatus") or "") != "authoritative":
        raise ValueError("calibration record labelStatus is not authoritative")
    if str(record.get("labelEligibility") or "") != "authoritative":
        raise ValueError("calibration record labelEligibility is not authoritative")
    if str(record.get("labelAuthority") or "") != "authoritative":
        raise ValueError("calibration record labelAuthority is not authoritative")
    if record.get("authoritative") is not True or record.get(
            "diagnosticOnly") is not False:
        raise ValueError(
            "calibration record must explicitly declare authoritative=true and "
            "diagnosticOnly=false")
    actual = float(record["actual"])
    if not math.isfinite(actual):
        raise ValueError("calibration record actual invalid")
    if record.get("labelValue") is None:
        raise ValueError("calibration record missing labelValue")
    label_value = float(record["labelValue"])
    if not math.isfinite(label_value) or abs(label_value - actual) > 1e-9:
        raise ValueError(
            "calibration record actual disagrees with resolved labelValue")
    resolution_cutoff_raw = (record.get("labelResolutionCutoff")
                             or record.get("informationCutoff"))
    if resolution_cutoff_raw in (None, ""):
        raise ValueError("calibration record missing labelResolutionCutoff")
    resolution_cutoff = replay.resolve_cutoff(
        resolution_cutoff_raw, label="labelResolutionCutoff")
    if resolution_cutoff["value"] != cutoff_res["value"]:
        raise ValueError(
            "calibration record was resolved at a different information cutoff")
    revision_resolution = record.get("revisionResolution")
    if not isinstance(revision_resolution, dict):
        raise ValueError("calibration record missing revisionResolution")
    if revision_resolution.get("status") != "resolved":
        raise ValueError("calibration record revisionResolution status is not resolved")
    if str(revision_resolution.get("selectedRevisionId") or "") != revision_id:
        raise ValueError(
            "calibration record revisionResolution selectedRevisionId mismatch")
    if str(revision_resolution.get("selectedRevisionHash") or "") != revision_hash:
        raise ValueError(
            "calibration record revisionResolution selectedRevisionHash mismatch")
    excluded_future = {
        str(item) for item in (
            revision_resolution.get("excludedFutureRevisionIds") or [])}
    if revision_id in excluded_future:
        raise ValueError(
            "calibration record selected a revision excluded as future/unknown")
    later_correction_excluded = bool(
        record.get("laterCorrectionExcluded")
        or revision_resolution.get("laterCorrectionExcluded"))
    preserves_earlier = bool(
        record.get("preservesEarlierRevision")
        or revision_resolution.get("preservesEarlierRevision"))
    if later_correction_excluded and not preserves_earlier:
        raise ValueError(
            "calibration record excludes a later correction without proof of a "
            "retained earlier revision")
    # Prediction evidence binding.
    prediction_set_id = str(record.get("predictionSetId") or "").strip()
    if not prediction_set_id:
        raise ValueError("calibration record missing predictionSetId")
    prediction_hash = str(
        record.get("predictionContentSha256") or "").strip()
    if not _is_sha256_hex(prediction_hash):
        raise ValueError(
            "calibration record missing or invalid predictionContentSha256")
    raw = np.asarray(record.get("rawQuantiles"), dtype=np.float64)
    if raw.ndim != 1 or len(raw) != len(quantile_grid):
        raise ValueError("calibration record rawQuantiles length mismatch")
    if not np.all(np.isfinite(raw)):
        raise ValueError("calibration rawQuantiles must be finite")
    expected_prediction_hash = prediction_content_sha256(
        case_id=case_id, outcome_id=outcome_id, origin=origin_iso,
        raw_quantiles=raw, fold=fold, quantile_grid=quantile_grid)
    if prediction_hash != expected_prediction_hash:
        raise ValueError(
            "calibration record predictionContentSha256 disagrees with prediction content")
    fit_manifest_sha = str(
        record.get("rawFitManifestSha256")
        or record.get("sourceFitManifestSha256")
        or record.get("fitManifestSha256") or "").strip()
    if not _is_sha256_hex(fit_manifest_sha):
        raise ValueError(
            "calibration record missing or invalid source fit manifest hash")
    model_state_sha = str(
        record.get("modelStateSha256")
        or record.get("predictionModelStateSha256") or "").strip()
    if not _is_sha256_hex(model_state_sha):
        raise ValueError(
            "calibration record missing or invalid prediction modelStateSha256")
    prediction_basis = str(record.get("predictionBasis") or "").strip()
    if not prediction_basis:
        raise ValueError("calibration record missing predictionBasis")
    if record.get("issuedHistoricalForecast") is True and record.get(
            "savedForecastArtifactAvailableAt") in (None, ""):
        raise ValueError(
            "calibration record cannot claim an issued historical forecast "
            "without saved forecast availability")
    # D19 producing-fit evidence binding.  Legacy callers without the new
    # evidence fields keep old behaviour unless the producer requires it.
    producer_evidence = {}
    identity = record.get("predictionArtifactIdentity")
    has_new_evidence = bool(
        identity is not None
        or record.get("producerFitEvidenceVersion") not in (None, "")
        or record.get("producerFitId") not in (None, ""))
    if identity is not None:
        identity_sha = record.get("predictionArtifactIdentitySha256")
        if not _is_sha256_hex(identity_sha) or \
                mr.canonical_sha256(identity) != identity_sha:
            raise ValueError(
                "calibration record missing/invalid predictionArtifactIdentitySha256")
        try:
            producer_evidence = validate_producing_fit_identity(
                identity, context="calibration prediction producing fit",
                expected_identity_sha=record.get(
                    "predictionArtifactIdentitySha256"),
                expected_fold=fold, expected_block_id=record.get("blockId"),
                expected_scoring_version=scoring_version_seen,
                expected_prediction_digest=record.get("predictionSetSha256")
                or record.get("predictionsContentSha256"),
                expected_prediction_set_id=prediction_set_id,
                expected_producer_fit_manifest_sha=fit_manifest_sha,
                prediction_origins=[origin_iso],
                selecting_cutoff=cutoff_res["value"],
                require_authoritative=False)
        except ValueError as error:
            raise ValueError(f"calibration producing fit rejected: {error}") from error
        if producer_evidence.get("producerFitAuthoritative") is not True and \
                str(record.get("producerFitAuthoritative")).casefold() == "true":
            raise ValueError(
                "calibration producing fit authority claim disagrees with evidence")
        if record.get("producerFitEvidenceVersion") not in (
                None, "", PRODUCING_FIT_EVIDENCE_VERSION):
            raise ValueError(
                "calibration record producerFitEvidenceVersion mismatch")
        for key in ("producerFitId", "producerFitSha256",
                    "producerFitManifestSha256", "producingFitInformationCutoff",
                    "producingFitMaxInputAvailability"):
            expected = {
                "producerFitId": producer_evidence.get("producerFitId"),
                "producerFitSha256": producer_evidence.get("producerFitSha256"),
                "producerFitManifestSha256": producer_evidence.get(
                    "producerFitManifestSha256"),
                "producingFitInformationCutoff": producer_evidence.get(
                    "fitInformationCutoff"),
                "producingFitMaxInputAvailability": producer_evidence.get(
                    "maxInputAvailability"),
            }[key]
            if record.get(key) not in (None, "") and \
                    str(record.get(key)) != str(expected):
                raise ValueError(
                    f"calibration record {key} disagrees with producing fit identity")
            producer_evidence[key] = expected
        producer_evidence["producerFitAuthoritative"] = bool(
            producer_evidence.get("producerFitAuthoritative"))
        producer_evidence["producerFitEvidenceStatus"] = "validated"
    elif has_new_evidence:
        raise ValueError(
            "calibration record carries partial producing fit evidence without "
            "predictionArtifactIdentity")
    elif require_producing_fit_evidence:
        raise ValueError(
            "calibration record missing producing fit evidence")
    else:
        producer_evidence["producerFitEvidenceStatus"] = (
            "legacy_diagnostic_missing_fit_evidence")
    entry = {
        "caseId": case_id,
        "outcomeId": outcome_id,
        "gameId": game_id,
        "playerId": player_id,
        "targetDate": target_day,
        "origin": origin_iso,
        "fold": fold,
        "scoringVersion": rec_scoring,
        "weight": weight,
        "predictionSetId": prediction_set_id,
        "predictionContentSha256": prediction_hash,
        "rawFitManifestSha256": fit_manifest_sha,
        "modelStateSha256": model_state_sha,
        "predictionBasis": prediction_basis,
        "issuedHistoricalForecast": bool(
            record.get("issuedHistoricalForecast", False)),
        "labelRevisionId": revision_id,
        "labelRevisionHash": revision_hash,
        "labelRevisionSource": revision_source,
        "labelAvailableAt": available_iso,
        "labelKnownUntil": known_until_iso,
        "labelStatus": "authoritative",
        "labelEligibility": "authoritative",
        "labelAuthority": "authoritative",
        "labelValue": label_value,
        "labelResolutionCutoff": cutoff_res["value"],
        "revisionResolutionStatus": str(
            revision_resolution.get("status")),
        "selectionBasis": revision_resolution.get("selectionBasis"),
        "laterCorrectionExcluded": later_correction_excluded,
        "preservesEarlierRevision": preserves_earlier,
        "excludedFutureRevisionIds": sorted(excluded_future),
        "excludedSupersededRevisionIds": sorted({
            str(item) for item in (
                revision_resolution.get("excludedSupersededRevisionIds") or [])}),
        "laterCorrectionExclusionProof": (
            "retained_earlier_revision_selected_at_cutoff"
            if later_correction_excluded and preserves_earlier else None),
        "producerFitEvidenceVersion": producer_evidence.get(
            "producerFitEvidenceVersion"),
        "producerFitId": producer_evidence.get("producerFitId"),
        "producerFitSha256": producer_evidence.get("producerFitSha256"),
        "producerFitManifestSha256": producer_evidence.get(
            "producerFitManifestSha256"),
        "producerFitAuthoritative": producer_evidence.get(
            "producerFitAuthoritative"),
        "producerFitEvidenceStatus": producer_evidence.get(
            "producerFitEvidenceStatus"),
        "producingFitInformationCutoff": producer_evidence.get(
            "producingFitInformationCutoff",
            producer_evidence.get("fitInformationCutoff")),
        "producingFitMaxInputAvailability": producer_evidence.get(
            "producingFitMaxInputAvailability",
            producer_evidence.get("maxInputAvailability")),
        "predictionSetSha256": record.get("predictionSetSha256"),
        "predictionArtifactIdentity": (
            copy.deepcopy(identity) if identity is not None else None),
        "predictionArtifactIdentitySha256": (
            identity_sha if identity is not None else None),
    }
    clean = dict(record)
    clean.update({
        "caseId": case_id,
        "outcomeId": outcome_id,
        "gameId": game_id,
        "playerId": player_id,
        "targetDate": target_day,
        "origin": origin_iso,
        "fold": fold,
        "scoringVersion": rec_scoring,
        "weight": weight,
        "actual": actual,
        "labelRevisionId": revision_id,
        "labelRevisionHash": revision_hash,
        "labelRevisionSource": revision_source,
        "labelAvailableAt": available_iso,
        "labelKnownUntil": known_until_iso,
        "labelStatus": "authoritative",
        "labelEligibility": "authoritative",
        "labelAuthority": "authoritative",
        "authoritative": True,
        "diagnosticOnly": False,
        "labelValue": label_value,
        "labelResolutionCutoff": cutoff_res["value"],
        "revisionResolution": copy.deepcopy(revision_resolution),
        "laterCorrectionExcluded": later_correction_excluded,
        "preservesEarlierRevision": preserves_earlier,
        "predictionSetId": prediction_set_id,
        "predictionContentSha256": prediction_hash,
        "rawFitManifestSha256": fit_manifest_sha,
        "modelStateSha256": model_state_sha,
        "predictionBasis": prediction_basis,
        "issuedHistoricalForecast": bool(
            record.get("issuedHistoricalForecast", False)),
        "rawQuantiles": [float(v) for v in raw],
        "producerFitEvidenceVersion": producer_evidence.get(
            "producerFitEvidenceVersion"),
        "producerFitId": producer_evidence.get("producerFitId"),
        "producerFitSha256": producer_evidence.get("producerFitSha256"),
        "producerFitManifestSha256": producer_evidence.get(
            "producerFitManifestSha256"),
        "producerFitAuthoritative": producer_evidence.get(
            "producerFitAuthoritative"),
        "producerFitEvidenceStatus": producer_evidence.get(
            "producerFitEvidenceStatus"),
        "producingFitInformationCutoff": producer_evidence.get(
            "producingFitInformationCutoff",
            producer_evidence.get("fitInformationCutoff")),
        "producingFitMaxInputAvailability": producer_evidence.get(
            "producingFitMaxInputAvailability",
            producer_evidence.get("maxInputAvailability")),
        "predictionSetSha256": record.get("predictionSetSha256"),
    })
    return clean, entry, scoring_version_seen


def fit_pit_calibration(records, *, through_date=None,
                        quantile_grid=QUANTILE_GRID,
                        fit_metadata=None,
                        information_cutoff=None,
                        prediction_evidence=None,
                        allow_legacy_diagnostic=False):
    """Fit earlier-block PIT calibration from raw predictions and resolved labels.

    ``records`` contain canonical case identity, fold, scoring version,
    prediction origin, raw predictive quantiles, and (for strict records)
    binding to the exact earlier label revision resolved as known at the
    supplied information cutoff.  ``information_cutoff`` is required for new
    records; the legacy ``through_date`` alias is retained only for explicitly
    diagnostic callers and never defines an authoritative cutoff from the
    maximum target date.
    """
    if not isinstance(records, (list, tuple)):
        raise ValueError("calibration records must be a list")
    meta = copy.deepcopy(fit_metadata or {})
    if information_cutoff not in (None, ""):
        cutoff_raw = information_cutoff
        cutoff_source = str(meta.get("informationCutoffSource")
                            or "explicit_information_cutoff")
        explicit_cutoff = True
    elif through_date not in (None, ""):
        cutoff_raw = through_date
        cutoff_source = str(meta.get("informationCutoffSource")
                            or "legacy_through_date_alias")
        explicit_cutoff = False
    else:
        raise ValueError(
            "calibration requires an explicit information_cutoff or through_date; "
            "the maximum target date cannot define an information cutoff")
    if replay.is_placeholder_cutoff(cutoff_raw):
        raise ValueError(
            "placeholder calibration cutoff is not valid point-in-time evidence")
    cutoff_res = replay.resolve_cutoff(
        cutoff_raw, label="calibrationInformationCutoff")
    if cutoff_source.casefold() in {
            "max_fit_target_date", "max_target_date", "target_date_max"}:
        raise ValueError(
            "maximum target date cannot define calibrationInformationCutoff")
    legacy_through_day = (str(through_date)[:10]
                          if through_date not in (None, "") else None)
    evidence_kind = str(meta.get("evidenceKind") or "real")
    synthetic_only = bool(
        meta.get("syntheticOnly") or meta.get("notRealEvidence")
        or meta.get("contractFixtureOnly") or meta.get("fixtureOnly")
        or evidence_kind.casefold() in {
            "synthetic_fixture", "synthetic", "contract_fixture"})
    diagnostic_requested = bool(
        meta.get("diagnosticOnly") or synthetic_only
        or allow_legacy_diagnostic)
    require_producing_fit_evidence = bool(
        meta.get("requireProducingFitEvidence"))
    values, weights, dates, outcome_ids, cases = [], [], [], set(), []
    label_entries = []
    legacy_missing_producing_fit_count = 0
    producing_fit_evidence_entries = 0
    scoring_version_seen = meta.get("scoringVersion")
    if scoring_version_seen not in (None, ""):
        scoring_version_seen = str(scoring_version_seen)
    ignored = 0
    ignored_target_after_cutoff = 0
    legacy_record_count = 0
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("calibration record must be a dict")
        day = str(record.get("targetDate", ""))[:10]
        if legacy_through_day is not None and day > legacy_through_day:
            ignored += 1
            continue
        if day > cutoff_res["latestIncludedDate"]:
            ignored_target_after_cutoff += 1
            continue
        raw = np.asarray(record.get("rawQuantiles"), dtype=np.float64)
        if raw.ndim != 1 or len(raw) != len(quantile_grid):
            raise ValueError("calibration record rawQuantiles length mismatch")
        if not np.all(np.isfinite(raw)):
            raise ValueError("calibration rawQuantiles must be finite")
        actual = float(record["actual"])
        weight = float(record.get("weight", 1.0))
        if not math.isfinite(actual) or not math.isfinite(weight) or weight <= 0.0:
            raise ValueError("calibration record actual/weight invalid")
        if allow_legacy_diagnostic:
            legacy_record_count += 1
        else:
            record, entry, scoring_version_seen = (
                _validate_strict_calibration_record(
                    record, cutoff_res=cutoff_res,
                    quantile_grid=quantile_grid,
                    scoring_version_seen=scoring_version_seen,
                    require_producing_fit_evidence=bool(
                        require_producing_fit_evidence)))
            actual = float(record["actual"])
            weight = float(record["weight"])
            status = entry.get("producerFitEvidenceStatus")
            if status == "legacy_diagnostic_missing_fit_evidence":
                legacy_missing_producing_fit_count += 1
            elif status == "validated":
                producing_fit_evidence_entries += 1
            label_entries.append(entry)
        pit = cdf_from_sorted_quantiles(actual, np.sort(raw), quantile_grid)
        values.append(pit)
        weights.append(weight)
        dates.append(day)
        cases.append(str(record.get("caseId", "")))
        if record.get("outcomeId") is not None:
            outcome_ids.add(str(record["outcomeId"]))
    if not values:
        raise ValueError("no earlier-block calibration records accepted")
    values_arr = np.asarray(values, dtype=np.float64)
    weights_arr = np.asarray(weights, dtype=np.float64)
    knots = _weighted_empirical_quantile(values_arr, weights_arr,
                                         CALIBRATION_PROB_GRID)
    knots = np.clip(knots, 0.0, 1.0)
    knots = np.maximum.accumulate(knots)
    knots[0] = float(knots[0])
    knots[-1] = float(knots[-1])
    if not np.all(np.isfinite(knots)):
        raise ValueError("calibration knots contain non-finite values")
    pit_order = np.argsort(values_arr, kind="stable")
    pit_sorted = values_arr[pit_order]
    pit_weights = weights_arr[pit_order]
    pit_cum = np.cumsum(pit_weights) / float(pit_weights.sum())
    pit_quantiles = {}
    for label, prob in (("p05", 0.05), ("p25", 0.25), ("p50", 0.50),
                        ("p75", 0.75), ("p95", 0.95)):
        pit_quantiles[label] = float(np.interp(prob, pit_cum, pit_sorted,
                                               left=float(pit_sorted[0])))
    fit_dates = sorted(set(dates))
    canonical_entries = _canonical_label_revision_entries(label_entries)
    all_labels_authoritative = bool(
        not allow_legacy_diagnostic and canonical_entries
        and len(canonical_entries) == len(values)
        and all(entry.get("labelStatus") == "authoritative"
                and entry.get("labelEligibility") == "authoritative"
                and entry.get("labelAuthority") == "authoritative"
                for entry in canonical_entries))
    max_consumed_label_available_at = (
        max((entry["labelAvailableAt"] for entry in canonical_entries),
            key=replay.parse_timestamp)
        if canonical_entries else None)
    policy_authoritative_cutoff = bool(
        explicit_cutoff and not cutoff_res["dateOnly"]
        and cutoff_source.casefold() not in {
            "max_fit_target_date", "max_target_date", "target_date_max",
            "legacy_through_date_alias", "through_date"})
    # The calibration artifact's information cutoff is the actual maximum
    # consumed label availability (not the maximum target date).  The policy
    # cutoff used to resolve revisions strictly before the earliest evaluated
    # origin is recorded separately as labelResolutionInformationCutoff.
    if max_consumed_label_available_at is not None:
        artifact_cutoff_raw = max_consumed_label_available_at
        artifact_cutoff_source = "actual_max_consumed_label_availability"
    else:
        artifact_cutoff_raw = cutoff_raw
        artifact_cutoff_source = cutoff_source
    artifact_cutoff_res = replay.resolve_cutoff(
        artifact_cutoff_raw, label="calibrationInformationCutoff")
    authoritative_cutoff = bool(
        policy_authoritative_cutoff
        and not artifact_cutoff_res["dateOnly"])
    membership_entries = _prediction_membership_entries(canonical_entries)
    prediction_set_ids = sorted({
        entry["predictionSetId"] for entry in canonical_entries
        if entry.get("predictionSetId")})
    source_fit_manifest_shas = sorted({
        entry["rawFitManifestSha256"] for entry in canonical_entries
        if entry.get("rawFitManifestSha256")})
    model_state_shas = sorted({
        entry["modelStateSha256"] for entry in canonical_entries
        if entry.get("modelStateSha256")})
    reconstruction_execution_timestamp = replay.canonical_timestamp(
        meta.get("executionTimestamp")
        or (prediction_evidence or {}).get("reconstructionExecutionTimestamp")
        or datetime.now(timezone.utc).isoformat(),
        label="reconstructionExecutionTimestamp")
    pred_evidence = {
        "predictionEvidenceVersion":
            CALIBRATION_PREDICTION_EVIDENCE_VERSION,
        "evidenceContractVersion": CALIBRATION_EVIDENCE_CONTRACT_VERSION,
        "predictionBasis": CALIBRATION_PREDICTION_BASIS,
        "issuedHistoricalForecast": False,
        "reconstructionExecutionTimestamp": reconstruction_execution_timestamp,
        "reconstructionTimeSemantics": (
            "replay reconstruction execution instant; never source information "
            "availability and never backdated"),
        "predictionSetIds": prediction_set_ids,
        "sourceFitManifestSha256s": source_fit_manifest_shas,
        "sourceModelStateSha256s": model_state_shas,
        "predictionCount": len(values),
        "predictionMembershipSha256":
            calibration_prediction_membership_sha256(canonical_entries),
        "perCasePredictionContentSha256s": sorted({
            entry["predictionContentSha256"] for entry in canonical_entries
            if entry.get("predictionContentSha256")}),
        "legacyDiagnosticRecords": bool(allow_legacy_diagnostic),
        "producingFitEvidenceVersion": (
            PRODUCING_FIT_EVIDENCE_VERSION
            if producing_fit_evidence_entries else None),
        "producingFitEvidenceEntryCount": producing_fit_evidence_entries,
        "legacyMissingProducingFitEvidenceCount":
            legacy_missing_producing_fit_count,
    }
    if isinstance(prediction_evidence, dict):
        for key, value in prediction_evidence.items():
            if key not in pred_evidence:
                pred_evidence[key] = copy.deepcopy(value)
    pred_evidence_sha = mr.canonical_sha256(pred_evidence)
    label_evidence = {
        "labelEvidenceVersion": CALIBRATION_LABEL_EVIDENCE_VERSION,
        "evidenceContractVersion": CALIBRATION_EVIDENCE_CONTRACT_VERSION,
        "informationCutoff": cutoff_res["value"],
        "informationCutoffBoundary": cutoff_res["boundary"],
        "informationCutoffSemantics": cutoff_res["semantics"],
        "informationCutoffDateOnly": bool(cutoff_res["dateOnly"]),
        "latestAllowedInputAvailability":
            cutoff_res["latestAllowedInputAvailability"],
        "maxConsumedLabelAvailableAt": max_consumed_label_available_at,
        "labelRevisions": canonical_entries,
        "labelRevisionsSha256":
            calibration_label_evidence_sha256(canonical_entries),
        "labelRevisionIds": sorted({
            entry["labelRevisionId"] for entry in canonical_entries
            if entry.get("labelRevisionId")}),
        "outcomeRevisionIdsByOutcome": {
            oid: next(entry["labelRevisionId"] for entry in canonical_entries
                      if entry["outcomeId"] == oid)
            for oid in sorted({entry["outcomeId"]
                               for entry in canonical_entries})},
        "allLabelsAuthoritative": all_labels_authoritative,
        "legacyDiagnosticRecords": bool(allow_legacy_diagnostic),
        "legacyDiagnosticRecordCount": int(legacy_record_count),
        "laterCorrectionExcludedCount": int(sum(
            1 for entry in canonical_entries
            if entry.get("laterCorrectionExcluded"))),
        "preservedEarlierRevisionCount": int(sum(
            1 for entry in canonical_entries
            if entry.get("preservesEarlierRevision"))),
        "producingFitEvidenceVersion": (
            PRODUCING_FIT_EVIDENCE_VERSION
            if producing_fit_evidence_entries else None),
        "producingFitEvidenceEntryCount": producing_fit_evidence_entries,
        "legacyMissingProducingFitEvidenceCount":
            legacy_missing_producing_fit_count,
        "legacyDiagnosticProducingFitEvidence": bool(
            legacy_missing_producing_fit_count),
        "allProducingFitsAuthoritative": bool(
            canonical_entries and producing_fit_evidence_entries ==
            len(canonical_entries)
            and all(entry.get("producerFitAuthoritative") is True
                    for entry in canonical_entries)),
    }
    label_evidence_sha = calibration_label_evidence_sha256(canonical_entries)
    evidence_contract_used = bool(
        require_producing_fit_evidence or producing_fit_evidence_entries)
    producing_fit_evidence_ok = bool(
        not legacy_missing_producing_fit_count
        and (not evidence_contract_used or (
            producing_fit_evidence_entries == len(canonical_entries)
            and all(entry.get("producerFitAuthoritative") is True
                    for entry in canonical_entries))))
    authoritative_fit_eligible = bool(
        all_labels_authoritative and policy_authoritative_cutoff
        and authoritative_cutoff
        and max_consumed_label_available_at is not None
        and artifact_cutoff_res["value"] == max_consumed_label_available_at
        and prediction_set_ids and membership_entries
        and producing_fit_evidence_ok
        and not diagnostic_requested and not synthetic_only
        and not allow_legacy_diagnostic)
    diagnostic_only = not authoritative_fit_eligible
    sorted_outcome_ids = sorted(str(item) for item in outcome_ids)
    meta.update({
        "calibrationVersion": CALIBRATION_VERSION,
        "evidenceContractVersion": CALIBRATION_EVIDENCE_CONTRACT_VERSION,
        "informationCutoff": cutoff_res["value"],
        "informationCutoffBoundary": cutoff_res["boundary"],
        "informationCutoffSemantics": cutoff_res["semantics"],
        "informationCutoffDateOnly": bool(cutoff_res["dateOnly"]),
        "informationCutoffSource": cutoff_source,
        "labelResolutionInformationCutoff": cutoff_res["value"],
        "labelResolutionInformationCutoffBoundary": cutoff_res["boundary"],
        "labelResolutionInformationCutoffSemantics": cutoff_res["semantics"],
        "labelResolutionInformationCutoffDateOnly": bool(cutoff_res["dateOnly"]),
        "calibrationInformationCutoff": artifact_cutoff_res["value"],
        "calibrationInformationCutoffBoundary": artifact_cutoff_res["boundary"],
        "calibrationInformationCutoffSemantics": artifact_cutoff_res["semantics"],
        "calibrationInformationCutoffDateOnly": bool(artifact_cutoff_res["dateOnly"]),
        "calibrationInformationCutoffSource": artifact_cutoff_source,
        "maxConsumedLabelAvailableAt": max_consumed_label_available_at,
        "labelEvidenceSha256": label_evidence_sha,
        "predictionEvidenceSha256": pred_evidence_sha,
        "authoritativeFitEligible": authoritative_fit_eligible,
        "diagnosticOnly": diagnostic_only,
        "syntheticOnly": bool(synthetic_only),
        "notRealEvidence": bool(synthetic_only),
        "evidenceKind": evidence_kind,
        "scoringVersion": scoring_version_seen,
        "sampleCaseCount": len(values),
        "distinctOutcomeCount": len(outcome_ids),
        "weightSum": float(weights_arr.sum()),
        "ignoredAfterThroughDate": int(ignored),
        "ignoredTargetDateAfterInformationCutoff":
            int(ignored_target_after_cutoff),
        "legacyDiagnosticRecords": bool(allow_legacy_diagnostic),
        "requireProducingFitEvidence": bool(require_producing_fit_evidence),
        "producingFitEvidenceVersion": (
            PRODUCING_FIT_EVIDENCE_VERSION
            if evidence_contract_used else None),
        "producingFitEvidenceEntries": producing_fit_evidence_entries,
        "legacyMissingProducingFitEvidenceCount":
            legacy_missing_producing_fit_count,
        "legacyDiagnosticProducingFitEvidence": bool(
            legacy_missing_producing_fit_count),
    })
    block = {
        "mode": CALIBRATION_MODE_PIT,
        "calibrationVersion": CALIBRATION_VERSION,
        "evidenceContractVersion": CALIBRATION_EVIDENCE_CONTRACT_VERSION,
        "calibrationOutcomeIds": sorted_outcome_ids,
        "calibrationOutcomeIdsSha256": mr.canonical_sha256(sorted_outcome_ids),
        "calibrationOutcomeDateRange": (
            [fit_dates[0], fit_dates[-1]] if fit_dates else None),
        "calibrationInformationCutoff": artifact_cutoff_res["value"],
        "calibrationInformationCutoffBoundary": artifact_cutoff_res["boundary"],
        "calibrationInformationCutoffSemantics": artifact_cutoff_res["semantics"],
        "calibrationInformationCutoffDateOnly": bool(artifact_cutoff_res["dateOnly"]),
        "calibrationInformationCutoffLatestIncludedDate":
            artifact_cutoff_res["latestIncludedDate"],
        "calibrationInformationCutoffSource": artifact_cutoff_source,
        "calibrationInformationCutoffAuthoritative": authoritative_cutoff,
        "labelResolutionInformationCutoff": cutoff_res["value"],
        "labelResolutionInformationCutoffBoundary": cutoff_res["boundary"],
        "labelResolutionInformationCutoffSemantics": cutoff_res["semantics"],
        "labelResolutionInformationCutoffDateOnly": bool(cutoff_res["dateOnly"]),
        "labelResolutionInformationCutoffLatestIncludedDate":
            cutoff_res["latestIncludedDate"],
        "labelResolutionInformationCutoffSource": cutoff_source,
        "labelResolutionInformationCutoffAuthoritative":
            policy_authoritative_cutoff,
        "maxConsumedLabelAvailableAt": max_consumed_label_available_at,
        "maxConsumedLabelAvailableAtSource": (
            "max_observed_label_revision_availability"
            if max_consumed_label_available_at is not None
            else "unavailable_legacy_diagnostic_records"),
        "labelEvidence": label_evidence,
        "labelEvidenceSha256": label_evidence_sha,
        "predictionEvidence": pred_evidence,
        "predictionEvidenceSha256": pred_evidence_sha,
        "method": "weighted_empirical_pit_inverse_map",
        "procedure": (
            "Q_cal(u)=Q_raw(H^{-1}(u)); U=F_raw(Y) on earlier-block "
            "out-of-fold predictions; H empirical weighted CDF of U; "
            "H^{-1} linear interpolation of weighted empirical PIT quantiles"
        ),
        "tails": "H^{-1} clamps at observed PIT minimum/maximum; Q_raw clamps at p01/p99",
        "probabilityGrid": {
            "start": 0.0, "stop": 1.0, "count": CALIBRATION_KNOT_COUNT,
            "spacing": 1.0 / (CALIBRATION_KNOT_COUNT - 1),
        },
        "inversePitKnots": [float(v) for v in knots],
        "knotsSha256": mr.canonical_sha256([float(v) for v in knots]),
        "probabilityGridSha256": mr.canonical_sha256([
            float(v) for v in CALIBRATION_PROB_GRID]),
        "sampleCaseCount": len(values),
        "distinctOutcomeCount": len(outcome_ids),
        "weightSum": float(weights_arr.sum()),
        "ignoredAfterThroughDate": int(ignored),
        "ignoredTargetDateAfterInformationCutoff":
            int(ignored_target_after_cutoff),
        "throughDate": legacy_through_day,
        "targetDateRange": [fit_dates[0], fit_dates[-1]] if fit_dates else None,
        "pitSummary": {
            "min": float(values_arr.min()),
            "max": float(values_arr.max()),
            "mean": float(np.average(values_arr, weights=weights_arr)),
            "std": float(np.sqrt(np.average(
                (values_arr - np.average(values_arr, weights=weights_arr)) ** 2,
                weights=weights_arr))),
            "quantiles": pit_quantiles,
        },
        "evaluationOutcomesUsed": False,
        "authoritativeFitEligible": authoritative_fit_eligible,
        "diagnosticOnly": diagnostic_only,
        "syntheticOnly": bool(synthetic_only),
        "notRealEvidence": bool(synthetic_only),
        "legacyDiagnosticRecords": bool(allow_legacy_diagnostic),
        "producerFitEvidenceContractVersion": (
            PRODUCING_FIT_EVIDENCE_VERSION
            if evidence_contract_used else None),
        "producingFitEvidenceEntryCount": producing_fit_evidence_entries,
        "legacyMissingProducingFitEvidenceCount":
            legacy_missing_producing_fit_count,
        "allProducingFitsAuthoritative": bool(
            evidence_contract_used and canonical_entries and
            producing_fit_evidence_entries == len(canonical_entries)
            and all(entry.get("producerFitAuthoritative") is True
                    for entry in canonical_entries)),
        "fitMetadata": meta,
    }
    block["calibrationArtifactSha256"] = _calibration_artifact_hash(block)
    return block


def calibration_summary(block):
    if not isinstance(block, dict) or block.get("mode") == CALIBRATION_MODE_NONE:
        return {"mode": CALIBRATION_MODE_NONE}
    return {
        "mode": block.get("mode"),
        "method": block.get("method"),
        "procedure": block.get("procedure"),
        "tails": block.get("tails"),
        "sampleCaseCount": block.get("sampleCaseCount"),
        "distinctOutcomeCount": block.get("distinctOutcomeCount"),
        "weightSum": block.get("weightSum"),
        "ignoredAfterThroughDate": block.get("ignoredAfterThroughDate"),
        "ignoredTargetDateAfterInformationCutoff": block.get(
            "ignoredTargetDateAfterInformationCutoff"),
        "throughDate": block.get("throughDate"),
        "targetDateRange": block.get("targetDateRange"),
        "calibrationVersion": block.get("calibrationVersion"),
        "evidenceContractVersion": block.get("evidenceContractVersion"),
        "calibrationInformationCutoff": block.get("calibrationInformationCutoff"),
        "calibrationInformationCutoffBoundary": block.get(
            "calibrationInformationCutoffBoundary"),
        "calibrationInformationCutoffSemantics": block.get(
            "calibrationInformationCutoffSemantics"),
        "calibrationInformationCutoffSource": block.get(
            "calibrationInformationCutoffSource"),
        "calibrationInformationCutoffAuthoritative": block.get(
            "calibrationInformationCutoffAuthoritative"),
        "labelResolutionInformationCutoff": block.get(
            "labelResolutionInformationCutoff"),
        "labelResolutionInformationCutoffBoundary": block.get(
            "labelResolutionInformationCutoffBoundary"),
        "labelResolutionInformationCutoffSemantics": block.get(
            "labelResolutionInformationCutoffSemantics"),
        "labelResolutionInformationCutoffDateOnly": block.get(
            "labelResolutionInformationCutoffDateOnly"),
        "labelResolutionInformationCutoffSource": block.get(
            "labelResolutionInformationCutoffSource"),
        "labelResolutionInformationCutoffAuthoritative": block.get(
            "labelResolutionInformationCutoffAuthoritative"),
        "calibrationOutcomeIds": block.get("calibrationOutcomeIds"),
        "calibrationOutcomeIdsSha256": block.get("calibrationOutcomeIdsSha256"),
        "calibrationOutcomeDateRange": block.get("calibrationOutcomeDateRange"),
        "maxConsumedLabelAvailableAt": block.get(
            "maxConsumedLabelAvailableAt"),
        "labelEvidenceSha256": block.get("labelEvidenceSha256"),
        "predictionEvidenceSha256": block.get("predictionEvidenceSha256"),
        "calibrationArtifactSha256": block.get("calibrationArtifactSha256"),
        "authoritativeFitEligible": block.get("authoritativeFitEligible"),
        "diagnosticOnly": block.get("diagnosticOnly"),
        "syntheticOnly": block.get("syntheticOnly"),
        "notRealEvidence": block.get("notRealEvidence"),
        "legacyDiagnosticRecords": block.get("legacyDiagnosticRecords"),
        "pitSummary": block.get("pitSummary"),
        "knotsSha256": block.get("knotsSha256"),
        "probabilityGridSha256": block.get("probabilityGridSha256"),
        "evaluationOutcomesUsed": block.get("evaluationOutcomesUsed"),
        "fitMetadata": block.get("fitMetadata"),
    }


def _validate_calibration_v2_block(block, *, require_authoritative):
    if block.get("calibrationVersion") != CALIBRATION_VERSION:
        raise ValueError(
            f"unsupported calibrationVersion {block.get('calibrationVersion')!r}")
    if block.get("evaluationOutcomesUsed") is not False:
        raise ValueError("calibration block must declare evaluationOutcomesUsed=false")
    cutoff = block.get("calibrationInformationCutoff")
    if cutoff in (None, "") or replay.is_placeholder_cutoff(cutoff):
        raise ValueError(
            "calibrated prediction requires a non-placeholder "
            "calibrationInformationCutoff on the calibration artifact")
    resolved = replay.resolve_cutoff(cutoff, label="calibrationInformationCutoff")
    for key, expected in (
            ("calibrationInformationCutoffBoundary", resolved["boundary"]),
            ("calibrationInformationCutoffSemantics", resolved["semantics"]),
            ("calibrationInformationCutoffLatestIncludedDate",
             resolved["latestIncludedDate"])):
        if block.get(key) in (None, ""):
            raise ValueError(f"calibration {key} is required")
        if key.endswith("Boundary"):
            if replay.parse_timestamp(block[key]) != replay.parse_timestamp(expected):
                raise ValueError(f"calibration {key} disagrees with cutoff")
        elif block[key] != expected:
            raise ValueError(f"calibration {key} disagrees with cutoff")
    recorded_date_only = block.get("calibrationInformationCutoffDateOnly")
    if not isinstance(recorded_date_only, bool) or             recorded_date_only != resolved["dateOnly"]:
        raise ValueError(
            "calibrationInformationCutoffDateOnly disagrees with cutoff")
    source = block.get("calibrationInformationCutoffSource")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("calibrationInformationCutoffSource is required")
    if source.casefold() in {
            "max_fit_target_date", "max_target_date", "target_date_max"}:
        raise ValueError(
            "maximum target date cannot define calibrationInformationCutoff")
    policy_cutoff = block.get("labelResolutionInformationCutoff")
    if policy_cutoff in (None, "") or replay.is_placeholder_cutoff(policy_cutoff):
        raise ValueError(
            "calibration artifact requires non-placeholder "
            "labelResolutionInformationCutoff")
    policy_resolved = replay.resolve_cutoff(
        policy_cutoff, label="labelResolutionInformationCutoff")
    for key, expected in (
            ("labelResolutionInformationCutoffBoundary",
             policy_resolved["boundary"]),
            ("labelResolutionInformationCutoffSemantics",
             policy_resolved["semantics"]),
            ("labelResolutionInformationCutoffLatestIncludedDate",
             policy_resolved["latestIncludedDate"])):
        if block.get(key) in (None, ""):
            raise ValueError(f"calibration {key} is required")
        if key.endswith("Boundary"):
            if replay.parse_timestamp(block[key]) != replay.parse_timestamp(expected):
                raise ValueError(f"calibration {key} disagrees with cutoff")
        elif block[key] != expected:
            raise ValueError(f"calibration {key} disagrees with cutoff")
    policy_date_only = block.get("labelResolutionInformationCutoffDateOnly")
    if not isinstance(policy_date_only, bool) or             policy_date_only != policy_resolved["dateOnly"]:
        raise ValueError(
            "labelResolutionInformationCutoffDateOnly disagrees with cutoff")
    policy_source = block.get("labelResolutionInformationCutoffSource")
    if not isinstance(policy_source, str) or not policy_source.strip():
        raise ValueError("labelResolutionInformationCutoffSource is required")
    if policy_source.casefold() in {
            "max_fit_target_date", "max_target_date", "target_date_max"}:
        raise ValueError(
            "maximum target date cannot define calibration label resolution cutoff")
    policy_authoritative = block.get(
        "labelResolutionInformationCutoffAuthoritative")
    if not isinstance(policy_authoritative, bool):
        raise ValueError(
            "labelResolutionInformationCutoffAuthoritative is required")
    expected_policy_authoritative = bool(
        not policy_resolved["dateOnly"]
        and policy_source.casefold() not in {
            "legacy_through_date_alias", "through_date"})
    if policy_authoritative != expected_policy_authoritative:
        raise ValueError(
            "labelResolutionInformationCutoffAuthoritative disagrees with cutoff source")
    cutoff_authoritative = block.get("calibrationInformationCutoffAuthoritative")
    if not isinstance(cutoff_authoritative, bool):
        raise ValueError("calibrationInformationCutoffAuthoritative is required")
    expected_authoritative_cutoff = bool(
        policy_authoritative and not resolved["dateOnly"])
    if cutoff_authoritative != expected_authoritative_cutoff:
        raise ValueError(
            "calibrationInformationCutoffAuthoritative disagrees with cutoff source")
    if replay.parse_timestamp(cutoff) > replay.parse_timestamp(policy_cutoff):
        raise ValueError(
            "calibrationInformationCutoff exceeds label resolution information cutoff")
    artifact_hash = block.get("calibrationArtifactSha256")
    if not _is_sha256_hex(artifact_hash):
        raise ValueError(
            "calibration artifact missing frozen calibrationArtifactSha256")
    if artifact_hash != _calibration_artifact_hash(block):
        raise ValueError("calibration artifact hash mismatch")
    label_evidence = block.get("labelEvidence")
    if not isinstance(label_evidence, dict):
        raise ValueError("calibration artifact missing labelEvidence")
    if label_evidence.get("evidenceContractVersion") !=             CALIBRATION_EVIDENCE_CONTRACT_VERSION:
        raise ValueError("calibration labelEvidence contract version mismatch")
    if label_evidence.get("informationCutoff") != policy_resolved["value"]:
        raise ValueError("calibration labelEvidence cutoff mismatch")
    revisions = label_evidence.get("labelRevisions")
    if not isinstance(revisions, list):
        raise ValueError("calibration labelEvidence.labelRevisions must be a list")
    legacy_diagnostic = bool(block.get("legacyDiagnosticRecords")
                             or label_evidence.get("legacyDiagnosticRecords"))
    entry_errors = []
    if legacy_diagnostic:
        if revisions:
            raise ValueError(
                "legacy diagnostic calibration records cannot carry authoritative labels")
    else:
        if not revisions:
            raise ValueError(
                "calibration labelEvidence requires at least one resolved "
                "earlier label revision")
        if block.get("labelEvidenceSha256") !=                 calibration_label_evidence_sha256(revisions):
            raise ValueError("calibration labelEvidenceSha256 mismatch")
        if label_evidence.get("labelRevisionsSha256") !=                 calibration_label_evidence_sha256(revisions):
            raise ValueError("calibration labelRevisionsSha256 mismatch")
        allowed = replay.parse_timestamp(
            policy_resolved["latestAllowedInputAvailability"])
        for entry in revisions:
            if not isinstance(entry, dict):
                raise ValueError("calibration label revision entry must be a dict")
            for field in ("caseId", "outcomeId", "gameId", "playerId",
                          "targetDate", "origin", "predictionSetId",
                          "rawFitManifestSha256", "modelStateSha256",
                          "predictionBasis", "labelRevisionId",
                          "labelRevisionSource", "labelStatus",
                          "labelEligibility", "labelAuthority"):
                if entry.get(field) in (None, ""):
                    raise ValueError(
                        f"calibration label revision missing {field}")
            for field in ("predictionContentSha256", "labelRevisionHash"):
                if not _is_sha256_hex(entry.get(field)):
                    raise ValueError(
                        f"calibration label revision invalid {field}")
            if not _is_sha256_hex(entry.get("rawFitManifestSha256")) or                     not _is_sha256_hex(entry.get("modelStateSha256")):
                raise ValueError(
                    "calibration label revision fit/prediction hash invalid")
            available_raw = entry.get("labelAvailableAt")
            if available_raw in (None, "") or                     replay._is_date_only_cutoff(available_raw):
                raise ValueError(
                    "calibration label revision requires an exact observed "
                    "labelAvailableAt timestamp")
            available_iso = replay.canonical_timestamp(
                available_raw, label="labelAvailableAt")
            if replay.parse_timestamp(available_iso) > allowed:
                raise ValueError(
                    "calibration label revision availability exceeds "
                    "calibrationInformationCutoff")
            if entry.get("labelStatus") != "authoritative" or                     entry.get("labelEligibility") != "authoritative" or                     entry.get("labelAuthority") != "authoritative":
                raise ValueError(
                    "calibration label revision is not structurally authoritative")
            if entry.get("labelResolutionCutoff") != policy_resolved["value"]:
                raise ValueError(
                    "calibration label revision resolved at a different cutoff")
            if entry.get("revisionResolutionStatus") != "resolved":
                raise ValueError(
                    "calibration label revision resolution is not resolved")
            producer_status = entry.get("producerFitEvidenceStatus")
            has_new_producer_fields = bool(
                producer_status is not None
                or entry.get("producerFitEvidenceVersion") not in (None, "")
                or entry.get("producerFitId") not in (None, ""))
            if has_new_producer_fields:
                if producer_status == "validated":
                    if entry.get("producerFitEvidenceVersion") != \
                            PRODUCING_FIT_EVIDENCE_VERSION:
                        raise ValueError(
                            "calibration label revision producing fit evidence "
                            "version mismatch")
                    for field in ("producerFitId", "producerFitSha256",
                                  "producerFitManifestSha256",
                                  "producingFitInformationCutoff",
                                  "producingFitMaxInputAvailability"):
                        if entry.get(field) in (None, ""):
                            raise ValueError(
                                "calibration label revision missing " + field)
                    if not _is_sha256_hex(entry.get("producerFitSha256")) or \
                            not _is_sha256_hex(
                                entry.get("producerFitManifestSha256")):
                        raise ValueError(
                            "calibration label revision producing fit hash invalid")
                    fit_cutoff = entry["producingFitInformationCutoff"]
                    try:
                        replay.validate_information_cutoff(
                            fit_cutoff, origin=entry["origin"],
                            label="producingFitInformationCutoff",
                            context="calibration label revision")
                    except ValueError as error:
                        raise ValueError(str(error)) from error
                    max_input = entry["producingFitMaxInputAvailability"]
                    if not replay._is_date_only_cutoff(max_input) and \
                            replay.parse_timestamp(
                                replay.canonical_timestamp(
                                    max_input, label="producingFitMaxInputAvailability")
                            ) >= replay.parse_timestamp(
                                replay.canonical_origin(entry["origin"])):
                        raise ValueError(
                            "calibration label revision producing fit "
                            "maxInputAvailability is not strictly before origin")
                    if not isinstance(entry.get("producerFitAuthoritative"), bool):
                        raise ValueError(
                            "calibration label revision producerFitAuthoritative "
                            "must be boolean")
                    if entry.get("producerFitAuthoritative") is True:
                        if entry.get("producingFitMaxInputAvailability") in (
                                None, "") or replay._is_date_only_cutoff(
                                    entry["producingFitMaxInputAvailability"]):
                            raise ValueError(
                                "calibration label revision authoritative producing "
                                "fit requires exact maxInputAvailability")
                    identity = entry.get("predictionArtifactIdentity")
                    identity_sha = entry.get("predictionArtifactIdentitySha256")
                    if not isinstance(identity, dict):
                        raise ValueError(
                            "calibration label revision missing "
                            "predictionArtifactIdentity")
                    if not _is_sha256_hex(identity_sha) or \
                            mr.canonical_sha256(identity) != identity_sha:
                        raise ValueError(
                            "calibration label revision predictionArtifactIdentity "
                            "hash mismatch")
                    try:
                        identity_summary = validate_producing_fit_identity(
                            identity,
                            context="calibration label revision producing fit",
                            expected_identity_sha=identity_sha,
                            expected_fold=int(entry["fold"]),
                            expected_block_id=identity.get("blockId"),
                            expected_scoring_version=entry.get("scoringVersion"),
                            expected_prediction_digest=entry.get(
                                "predictionSetSha256"),
                            expected_prediction_set_id=entry.get(
                                "predictionSetId"),
                            expected_producer_fit_manifest_sha=entry.get(
                                "rawFitManifestSha256"),
                            prediction_origins=[entry["origin"]],
                            selecting_cutoff=policy_resolved["value"],
                            require_authoritative=bool(
                                block.get("authoritativeFitEligible") is True))
                    except ValueError as error:
                        raise ValueError(
                            "calibration label revision producing fit rejected: "
                            f"{error}") from error
                    if str(identity_summary.get("producerFitId")) != str(
                            entry.get("producerFitId")) or \
                            str(identity_summary.get("producerFitSha256")) != str(
                                entry.get("producerFitSha256")) or \
                            str(identity_summary.get(
                                "producerFitManifestSha256")) != str(
                                entry.get("producerFitManifestSha256")):
                        raise ValueError(
                            "calibration label revision producing fit fields "
                            "disagree with predictionArtifactIdentity")
                    if bool(identity_summary.get(
                            "producerFitAuthoritative")) != bool(
                                entry.get("producerFitAuthoritative")):
                        raise ValueError(
                            "calibration label revision producerFitAuthoritative "
                            "disagrees with predictionArtifactIdentity")
                elif producer_status == "legacy_diagnostic_missing_fit_evidence":
                    if block.get("authoritativeFitEligible") is True:
                        raise ValueError(
                            "calibration block cannot claim authoritative fit "
                            "eligibility with legacy diagnostic producing fit evidence")
                else:
                    raise ValueError(
                        "calibration label revision producerFitEvidenceStatus invalid")
            elif block.get("fitMetadata", {}).get("requireProducingFitEvidence"):
                raise ValueError(
                    "calibration label revision missing producing fit evidence")
            if entry.get("laterCorrectionExcluded") and not                     entry.get("preservesEarlierRevision"):
                raise ValueError(
                    "calibration label revision excludes later correction "
                    "without retained earlier revision")
            if str(entry.get("labelRevisionId")) in {
                    str(item) for item in (
                        entry.get("excludedFutureRevisionIds") or [])}:
                raise ValueError(
                    "calibration label revision selected a future-excluded revision")
            weight = entry.get("weight")
            if weight is None or not math.isfinite(float(weight)) or                     float(weight) <= 0.0:
                raise ValueError("calibration label revision weight invalid")
            value = entry.get("labelValue")
            if value is None or not math.isfinite(float(value)):
                raise ValueError("calibration label revision labelValue invalid")
        max_consumed = block.get("maxConsumedLabelAvailableAt")
        expected_max = max(
            (replay.canonical_timestamp(entry["labelAvailableAt"], label="labelAvailableAt")
             for entry in revisions),
            key=replay.parse_timestamp)
        if max_consumed != expected_max:
            raise ValueError(
                "calibration maxConsumedLabelAvailableAt disagrees with label revisions")
        if label_evidence.get("maxConsumedLabelAvailableAt") != expected_max:
            raise ValueError(
                "calibration labelEvidence maxConsumedLabelAvailableAt mismatch")
        if block.get("calibrationInformationCutoff") != expected_max:
            raise ValueError(
                "calibrationInformationCutoff must equal actual maximum "
                "consumed label availability")
        if source != "actual_max_consumed_label_availability":
            raise ValueError(
                "calibrationInformationCutoffSource must record actual "
                "maximum consumed label availability")
        outcome_ids = block.get("calibrationOutcomeIds")
        if not isinstance(outcome_ids, list) or any(
                not isinstance(item, str) or not item for item in outcome_ids):
            raise ValueError("calibrationOutcomeIds must be a list of strings")
        expected_outcome_ids = sorted({str(entry["outcomeId"]) for entry in revisions})
        if outcome_ids != expected_outcome_ids:
            raise ValueError(
                "calibrationOutcomeIds disagree with resolved label revisions")
        if block.get("calibrationOutcomeIdsSha256") !=                 mr.canonical_sha256(outcome_ids):
            raise ValueError("calibrationOutcomeIds hash mismatch")
        if int(block.get("sampleCaseCount", -1)) != len(revisions):
            raise ValueError(
                "calibration sampleCaseCount disagrees with label revisions")
        if int(block.get("distinctOutcomeCount", -1)) != len(expected_outcome_ids):
            raise ValueError(
                "calibration distinctOutcomeCount disagrees with label revisions")
        weights_sum = float(sum(float(entry["weight"]) for entry in revisions))
        if not math.isclose(weights_sum, float(block.get("weightSum", weights_sum)),
                            rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError(
                "calibration weightSum disagrees with label revisions")
        date_range = [min(entry["targetDate"] for entry in revisions),
                      max(entry["targetDate"] for entry in revisions)]
        if block.get("targetDateRange") != date_range:
            raise ValueError(
                "calibration targetDateRange disagrees with label revisions")
    pred_evidence = block.get("predictionEvidence")
    if not isinstance(pred_evidence, dict):
        raise ValueError("calibration artifact missing predictionEvidence")
    if pred_evidence.get("evidenceContractVersion") !=             CALIBRATION_EVIDENCE_CONTRACT_VERSION:
        raise ValueError("calibration predictionEvidence contract version mismatch")
    if pred_evidence.get("issuedHistoricalForecast") is not False:
        raise ValueError(
            "calibration predictions must not claim issued historical forecast "
            "status unless separately saved at issue")
    if pred_evidence.get("predictionBasis") != CALIBRATION_PREDICTION_BASIS:
        raise ValueError("calibration predictionBasis mismatch")
    replay.canonical_timestamp(
        pred_evidence.get("reconstructionExecutionTimestamp"),
        label="reconstructionExecutionTimestamp")
    if block.get("predictionEvidenceSha256") !=             mr.canonical_sha256(pred_evidence):
        raise ValueError("calibration predictionEvidenceSha256 mismatch")
    if not legacy_diagnostic:
        if pred_evidence.get("predictionCount") != len(revisions):
            raise ValueError(
                "calibration predictionCount disagrees with label revisions")
        expected_membership = calibration_prediction_membership_sha256(revisions)
        if pred_evidence.get("predictionMembershipSha256") != expected_membership:
            raise ValueError(
                "calibration predictionMembershipSha256 disagrees with label revisions")
        expected_sets = sorted({
            str(entry["predictionSetId"]) for entry in revisions})
        if pred_evidence.get("predictionSetIds") != expected_sets:
            raise ValueError(
                "calibration predictionSetIds disagree with label revisions")
        expected_fit_shas = sorted({
            str(entry["rawFitManifestSha256"]) for entry in revisions})
        if pred_evidence.get("sourceFitManifestSha256s") != expected_fit_shas:
            raise ValueError(
                "calibration sourceFitManifestSha256s disagree with label revisions")
        expected_model_shas = sorted({
            str(entry["modelStateSha256"]) for entry in revisions})
        if pred_evidence.get("sourceModelStateSha256s") != expected_model_shas:
            raise ValueError(
                "calibration sourceModelStateSha256s disagree with label revisions")
    # Authority flags must agree with actual consumed evidence.
    authoritative_claim = block.get("authoritativeFitEligible")
    diagnostic_only = block.get("diagnosticOnly")
    synthetic_only = bool(block.get("syntheticOnly")
                          or block.get("notRealEvidence"))
    if not isinstance(authoritative_claim, bool) or             not isinstance(diagnostic_only, bool):
        raise ValueError(
            "calibration block requires boolean authoritativeFitEligible and "
            "diagnosticOnly flags")
    if synthetic_only and (authoritative_claim or not diagnostic_only):
        raise ValueError(
            "synthetic calibration artifact cannot claim authoritative fit eligibility")
    if not cutoff_authoritative and authoritative_claim:
        raise ValueError(
            "date-only or legacy calibration cutoff cannot claim authoritative fit eligibility")
    if not policy_authoritative and authoritative_claim:
        raise ValueError(
            "date-only or legacy label resolution cutoff cannot claim "
            "authoritative fit eligibility")
    if legacy_diagnostic and authoritative_claim:
        raise ValueError(
            "legacy diagnostic calibration records cannot claim authoritative fit eligibility")
    if authoritative_claim:
        for entry in revisions:
            if entry.get("producerFitEvidenceStatus") != "validated":
                raise ValueError(
                    "calibration block cannot claim authoritative fit eligibility "
                    "without validated producing fit evidence for every label revision")
            if entry.get("producerFitAuthoritative") is not True:
                raise ValueError(
                    "calibration block cannot claim authoritative fit eligibility "
                    "with non-authoritative producing fit evidence")
    if diagnostic_only == authoritative_claim:
        raise ValueError(
            "calibration authoritativeFitEligible and diagnosticOnly disagree")
    if require_authoritative and (
            not authoritative_claim or diagnostic_only or synthetic_only):
        raise ValueError(
            "non-authoritative calibration artifact cannot qualify for an "
            "authoritative real fit")
    return copy.deepcopy(block)


def _validate_calibration_block(block, *, require_authoritative=False):
    if not isinstance(block, dict):
        raise ValueError("calibration block must be a dict")
    mode = block.get("mode")
    if mode == CALIBRATION_MODE_NONE:
        return {"mode": CALIBRATION_MODE_NONE}
    if mode != CALIBRATION_MODE_PIT:
        raise ValueError("unsupported calibration mode")
    version = block.get("calibrationVersion")
    if version == CALIBRATION_VERSION:
        return _validate_calibration_v2_block(
            block, require_authoritative=require_authoritative)
    if version not in (None, "", LEGACY_CALIBRATION_VERSION):
        raise ValueError(f"unsupported calibrationVersion {version!r}")
    # Legacy date-only / missing-label-evidence calibration artifacts remain
    # usable only as explicitly diagnostic maps; they can never claim
    # authoritative real fit eligibility.
    if block.get("authoritativeFitEligible") is True:
        raise ValueError(
            "legacy calibration artifact cannot claim authoritativeFitEligible=true")
    knots = block.get("inversePitKnots")
    if not isinstance(knots, (list, tuple, np.ndarray)) or \
            len(knots) != CALIBRATION_KNOT_COUNT:
        raise ValueError("calibration block missing inversePitKnots length 1001")
    values = np.asarray(knots, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values < 0.0) or \
            np.any(values > 1.0) or np.any(np.diff(values) < 0.0):
        raise ValueError("calibration knots invalid")
    if block.get("knotsSha256") is not None and \
            block.get("knotsSha256") != mr.canonical_sha256([float(v) for v in values]):
        raise ValueError("calibration knots hash mismatch")
    if block.get("evaluationOutcomesUsed") is not False:
        raise ValueError("calibration block must declare evaluationOutcomesUsed=false")
    cutoff = block.get("calibrationInformationCutoff")
    if cutoff in (None, "") or replay.is_placeholder_cutoff(cutoff):
        raise ValueError(
            "calibrated prediction requires a non-placeholder "
            "calibrationInformationCutoff on the calibration artifact")
    resolved = replay.resolve_cutoff(cutoff, label="calibrationInformationCutoff")
    for key, expected in (
            ("calibrationInformationCutoffBoundary", resolved["boundary"]),
            ("calibrationInformationCutoffSemantics", resolved["semantics"]),
            ("calibrationInformationCutoffLatestIncludedDate",
             resolved["latestIncludedDate"])):
        if block.get(key) not in (None, "") and key.endswith("Boundary"):
            if replay.parse_timestamp(block[key]) != replay.parse_timestamp(expected):
                raise ValueError(f"calibration {key} disagrees with cutoff")
        elif block.get(key) not in (None, "") and block[key] != expected:
            raise ValueError(f"calibration {key} disagrees with cutoff")
    outcome_ids = block.get("calibrationOutcomeIds")
    if outcome_ids is not None:
        if not isinstance(outcome_ids, list) or any(
                not isinstance(item, str) or not item for item in outcome_ids):
            raise ValueError("calibrationOutcomeIds must be a list of strings")
        if len(set(outcome_ids)) != len(outcome_ids):
            raise ValueError("calibrationOutcomeIds contains duplicates")
        if block.get("calibrationOutcomeIdsSha256") not in (None, "") and \
                block["calibrationOutcomeIdsSha256"] != mr.canonical_sha256(list(outcome_ids)):
            raise ValueError("calibrationOutcomeIds hash mismatch")
    if require_authoritative:
        raise ValueError(
            "legacy date-only calibration artifact cannot qualify for an "
            "authoritative real fit")
    result = copy.deepcopy(block)
    result.setdefault("diagnosticOnly", True)
    result["authoritativeFitEligible"] = False
    result["diagnosticOnly"] = True
    result["legacyCalibrationArtifact"] = True
    result["calibrationEvidenceVersion"] = "legacy-direct-pit-calibration-1"
    result["evidenceBlocker"] = (
        "legacy_date_only_or_missing_earlier_label_evidence")
    return result

# ---------------------------------------------------------------------------
# Feature and training helpers
def _is_status_override(case):
    """True when the official pre-tip Out/Doubtful zero rule applies."""
    if not isinstance(case, dict):
        return False
    coverage = case.get("coverage")
    return bool((isinstance(coverage, dict) and
                 coverage.get("statusOverride") is True) or
                case.get("statusOverride") is True)


def extract_feature_row(case):
    """Extract the ordered task-1 feature row or return ``(None, reason)``."""
    if not isinstance(case, dict):
        return None, "invalid_case"
    coverage = case.get("coverage")
    if isinstance(coverage, dict) and coverage.get("usableForPlayedModeling") is False:
        return None, "coverage_unusable_for_played_modeling"
    features = case.get("features")
    if features is None:
        return None, "missing_features"
    if not isinstance(features, (list, tuple, np.ndarray)):
        return None, "invalid_features"
    declared = case.get("featureVectorLength")
    if declared is not None:
        try:
            declared_int = int(declared)
        except (TypeError, ValueError):
            return None, "invalid_feature_vector_length"
        if declared_int != len(features):
            return None, "feature_vector_length_mismatch"
    if len(features) < REQUIRED_FEATURE_VECTOR_LENGTH:
        return None, "missing_feature_columns"
    sha = case.get("featureColumnsSha256")
    if sha is not None and str(sha) != EXPECTED_FEATURE_COLUMNS_SHA256:
        return None, "feature_schema_mismatch"
    row = np.empty(len(FEATURE_INDICES), dtype=np.float32)
    finite = 0
    for out_index, source_index in enumerate(FEATURE_INDICES):
        value = _finite_float(features[source_index])
        if value is None:
            row[out_index] = np.nan
        else:
            row[out_index] = value
            finite += 1
    if finite == 0:
        return None, "no_valid_features"
    info = {
        "finiteFeatureCount": finite,
        "missingFeatureCount": len(FEATURE_INDICES) - finite,
        "expectedFeatureCount": len(FEATURE_INDICES),
        "featureVectorLength": len(features),
    }
    return row, info


def _extract_matrix_from_feature_array(feature_matrix, case_indices):
    matrix = np.asarray(feature_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] < REQUIRED_FEATURE_VECTOR_LENGTH:
        raise ValueError("feature matrix missing required task-1 columns")
    rows = np.asarray(case_indices, dtype=np.int64)
    selected = matrix[np.ix_(rows, np.asarray(FEATURE_INDICES, dtype=np.int64))]
    selected = np.where(np.isfinite(selected), selected, np.nan)
    return selected.astype(np.float32)


def _collect_training_arrays(training_cases, training_outcomes, *,
                             scoring_weights, feature_version=mf.FEATURE_VERSION,
                             case_weights=None, feature_matrix=None):
    """Select eligible played verified rows and build X/y/weight arrays."""
    scoring_version = model_module.scoring_version(scoring_weights)
    if case_weights is not None and len(case_weights) != len(training_cases):
        raise ValueError("case_weights must align with training_cases")
    for index, case in enumerate(training_cases):
        if not isinstance(case, dict):
            raise ValueError("training case must be a dict")
        case_version = case.get("scoringVersion")
        if case_version not in (None, "") and str(case_version) != scoring_version:
            raise ValueError("training case scoringVersion does not match scoring_weights")
        case_weights_map = case.get("scoringWeights")
        if case_weights_map is not None and \
                model_module.scoring_version(dict(case_weights_map)) != scoring_version:
            raise ValueError("training case scoringWeights do not match scoring_weights")
        if case.get("featureVersion") not in (None, "") and \
                str(case.get("featureVersion")) != feature_version:
            raise ValueError("training case featureVersion mismatch")
    if not isinstance(training_outcomes, dict):
        raise ValueError("training_outcomes must be a dict keyed by outcomeId")
    counts = Counter()
    feature_rows = []
    targets = []
    weights = []
    outcome_targets = {}
    outcome_weight_sums = defaultdict(float)
    outcome_origin_counts = Counter()
    eligible_dates = []
    all_dates = []
    league_labels = set()
    matrix_selected = False
    if feature_matrix is not None:
        matrix_view = np.asarray(feature_matrix)
        if matrix_view.ndim != 2:
            raise ValueError("feature_matrix must be two-dimensional")
        if matrix_view.shape[0] != len(training_cases):
            raise ValueError("feature_matrix rows must align with training_cases")
        if matrix_view.shape[1] == len(FEATURE_INDICES):
            matrix_selected = True
        elif matrix_view.shape[1] < REQUIRED_FEATURE_VECTOR_LENGTH:
            raise ValueError("feature matrix missing required task-1 columns")
    else:
        matrix_view = None
    for index, case in enumerate(training_cases):
        day = str(case.get("targetDate", ""))[:10]
        if day:
            all_dates.append(day)
        if case.get("league") is not None:
            league_labels.add(str(case["league"]))
        outcome = training_outcomes.get(case.get("outcomeId"))
        if outcome is None:
            counts["missing_outcome"] += 1
            continue
        if not outcome.get("playedVerified"):
            counts["outcome_not_played"] += 1
            continue
        try:
            line = mf.outcome_line_for_scoring(outcome)
        except sl.ScoringLineError:
            counts["invalid_box_score"] += 1
            continue
        if line is None:
            counts["incomplete_box_score"] += 1
            continue
        if sl.requires_minutes(scoring_weights) and outcome.get("minutes") is None:
            counts["missing_minutes"] += 1
            continue
        outcome_evidence = mf.outcome_evidence_summary(
            outcome, scoring_weights)[0]
        if outcome_evidence.get("gradeAvailability") == "provisional_summary_only":
            counts["provisional_unverified_discipline"] += 1
            continue
        if not mf.outcome_authoritative(outcome, scoring_weights):
            reason = str(outcome_evidence.get("scoringReason")
                         or outcome_evidence.get("resultState") or "unavailable")
            if reason == "MISSING_MINUTES_FOR_PLAYED_STATUS":
                counts["missing_minutes"] += 1
            else:
                counts["outcome_evidence_" + reason] += 1
            continue
        try:
            actual = mf.score_outcome(outcome, scoring_weights)
        except sl.ScoringLineError:
            counts["invalid_box_score"] += 1
            continue
        if actual is None or not math.isfinite(float(actual)):
            counts[("missing_minutes" if sl.requires_minutes(scoring_weights)
                    else "invalid_target")] += 1
            continue
        coverage = case.get("coverage")
        if _is_status_override(case):
            counts["status_override"] += 1
            continue
        if isinstance(coverage, dict) and \
                coverage.get("usableForPlayedModeling") is False:
            counts["coverage_unusable_for_played_modeling"] += 1
            continue
        if matrix_view is not None:
            raw_features = matrix_view[index]
            features_list = case.get("features")
            if case.get("featureVectorLength") is not None:
                try:
                    declared = int(case["featureVectorLength"])
                except (TypeError, ValueError):
                    counts["invalid_feature_vector_length"] += 1
                    continue
                if isinstance(features_list, (list, tuple, np.ndarray)):
                    if declared != len(features_list):
                        counts["feature_vector_length_mismatch"] += 1
                        continue
                    if len(features_list) < REQUIRED_FEATURE_VECTOR_LENGTH:
                        counts["missing_feature_columns"] += 1
                        continue
                elif matrix_selected:
                    if declared not in (len(FEATURE_INDICES),
                                        REQUIRED_FEATURE_VECTOR_LENGTH):
                        counts["feature_vector_length_mismatch"] += 1
                        continue
                elif declared != matrix_view.shape[1] and \
                        declared != REQUIRED_FEATURE_VECTOR_LENGTH:
                    counts["feature_vector_length_mismatch"] += 1
                    continue
            elif isinstance(features_list, (list, tuple, np.ndarray)) and \
                    len(features_list) < REQUIRED_FEATURE_VECTOR_LENGTH:
                counts["missing_feature_columns"] += 1
                continue
            sha = case.get("featureColumnsSha256")
            if sha is not None and str(sha) != EXPECTED_FEATURE_COLUMNS_SHA256:
                counts["feature_schema_mismatch"] += 1
                continue
            if matrix_selected:
                row = np.asarray(raw_features, dtype=np.float64)
            else:
                row = np.asarray(raw_features, dtype=np.float64)[
                    np.asarray(FEATURE_INDICES, dtype=np.int64)]
            if len(row) != len(FEATURE_INDICES):
                counts["missing_feature_columns"] += 1
                continue
            row = np.where(np.isfinite(row), row, np.nan).astype(np.float32)
            finite = int(np.isfinite(row).sum())
            if finite == 0:
                counts["no_valid_features"] += 1
                continue
        else:
            row, info = extract_feature_row(case)
            if row is None:
                counts[info] += 1
                continue
        if case_weights is not None:
            weight = _finite_float(case_weights[index])
        else:
            weight = _finite_float(case.get("caseWeight", 1.0))
        if weight is None or weight < 0.0:
            raise ValueError("case weight must be finite and nonnegative")
        if weight == 0.0:
            counts["zero_case_weight"] += 1
            continue
        feature_rows.append(row)
        targets.append(float(actual))
        weights.append(weight)
        eligible_dates.append(day)
        outcome_key = str(case.get("outcomeId"))
        outcome_targets[outcome_key] = float(actual)
        outcome_weight_sums[outcome_key] += weight
        outcome_origin_counts[outcome_key] += 1
    if feature_rows:
        x = np.asarray(feature_rows, dtype=np.float32)
        y = np.asarray(targets, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
    else:
        x = np.empty((0, len(FEATURE_INDICES)), dtype=np.float32)
        y = np.empty(0, dtype=np.float64)
        w = np.empty(0, dtype=np.float64)
    unique_targets = np.asarray(list(outcome_targets.values()), dtype=np.float64)
    weight_totals = np.asarray(list(outcome_weight_sums.values()), dtype=np.float64)
    summary = {
        "inputCaseCount": len(training_cases),
        "inputOutcomeCount": len(training_outcomes),
        "eligibleCaseCount": int(len(y)),
        "eligibleDistinctOutcomeCount": int(len(outcome_targets)),
        "weightSum": float(w.sum()) if len(w) else 0.0,
        "outcomeWeightSummary": {
            "outcomes": int(len(weight_totals)),
            "min": float(weight_totals.min()) if len(weight_totals) else None,
            "max": float(weight_totals.max()) if len(weight_totals) else None,
            "mean": float(weight_totals.mean()) if len(weight_totals) else None,
            "maxAbsMinusOne": (float(np.max(np.abs(weight_totals - 1.0)))
                               if len(weight_totals) else None),
            "nearOneCount": int(np.sum(np.abs(weight_totals - 1.0) < 1e-9))
            if len(weight_totals) else 0,
            "originCountDistribution": dict(sorted(Counter(
                outcome_origin_counts.values()).items())),
        },
        "excludedCounts": dict(sorted(counts.items())),
        "eligibleOutcomeIds": sorted(str(key) for key in outcome_targets),
        "eligibleDateRange": ([min(eligible_dates), max(eligible_dates)]
                              if eligible_dates else None),
        "inputDateRange": ([min(all_dates), max(all_dates)] if all_dates else None),
        "leagueLabels": sorted(league_labels),
        "targetSummary": {
            "min": float(y.min()) if len(y) else None,
            "max": float(y.max()) if len(y) else None,
            "mean": float(np.average(y, weights=w)) if len(y) else None,
            "negativeCaseCount": int(np.sum(y < 0.0)) if len(y) else 0,
            "fractionalCaseCount": int(np.sum(
                np.abs(y - np.round(y)) > 1e-9)) if len(y) else 0,
            "distinctOutcomeMin": float(unique_targets.min()) if len(unique_targets) else None,
            "distinctOutcomeMax": float(unique_targets.max()) if len(unique_targets) else None,
            "distinctOutcomeNegativeCount": int(np.sum(unique_targets < 0.0))
            if len(unique_targets) else 0,
            "distinctOutcomeFractionalCount": int(np.sum(
                np.abs(unique_targets - np.round(unique_targets)) > 1e-9))
            if len(unique_targets) else 0,
        },
    }
    return x, y, w, summary


def _fit_one_quantile(x, y, w, *, quantile, learning_rate, max_iter,
                      max_leaf_nodes, min_samples_leaf, l2_regularization,
                      random_state):
    from sklearn.ensemble import HistGradientBoostingRegressor
    regressor = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=float(quantile),
        learning_rate=float(learning_rate),
        max_iter=int(max_iter),
        max_leaf_nodes=int(max_leaf_nodes),
        min_samples_leaf=int(min_samples_leaf),
        l2_regularization=float(l2_regularization),
        early_stopping=False,
        random_state=int(random_state),
    )
    regressor.fit(x, y, sample_weight=w)
    return regressor


def _serialize_forest(models, x_check):
    """Flatten sklearn HGB trees into compact numpy arrays (numeric only)."""
    left, right, feature, threshold, missing_left, is_leaf, value = (
        [], [], [], [], [], [], [])
    roots_rows = []
    baselines = []
    offset = 0
    tree_count = None
    for model in models:
        baseline = float(np.ravel(model._baseline_prediction)[0])
        baselines.append(baseline)
        roots = []
        iterative = list(model._predictors)
        if tree_count is None:
            tree_count = len(iterative)
        elif len(iterative) != tree_count:
            raise ValueError("quantile models have differing tree counts")
        for iteration in iterative:
            if len(iteration) != 1:
                raise ValueError("expected one regression tree per iteration")
            nodes = iteration[0].nodes
            if len(nodes) == 0:
                raise ValueError("empty regression tree")
            if np.any(nodes["is_categorical"] != 0):
                raise ValueError("categorical splits are not supported")
            n_nodes = len(nodes)
            roots.append(offset)
            for node_index in range(n_nodes):
                leaf_flag = int(nodes["is_leaf"][node_index])
                if leaf_flag:
                    left.append(-1)
                    right.append(-1)
                    feature.append(0)
                    threshold.append(0.0)
                    missing_left.append(0)
                else:
                    local_left = int(nodes["left"][node_index])
                    local_right = int(nodes["right"][node_index])
                    if local_left < 0 or local_right < 0:
                        raise ValueError("internal node missing child")
                    left.append(offset + local_left)
                    right.append(offset + local_right)
                    feature.append(int(nodes["feature_idx"][node_index]))
                    threshold.append(float(nodes["num_threshold"][node_index]))
                    missing_left.append(int(nodes["missing_go_to_left"][node_index]))
                is_leaf.append(leaf_flag)
                value.append(float(nodes["value"][node_index]))
            offset += n_nodes
        roots_rows.append(roots)
    if tree_count is None or tree_count == 0:
        raise ValueError("no trees fitted")
    lengths = {len(row) for row in roots_rows}
    if len(lengths) != 1:
        raise ValueError("quantile models have ragged tree counts")
    arrays = {
        "roots": np.asarray(roots_rows, dtype=np.int32),
        "baselines": np.asarray(baselines, dtype=np.float64),
        "left": np.asarray(left, dtype=np.int32),
        "right": np.asarray(right, dtype=np.int32),
        "feature": np.asarray(feature, dtype=np.int32),
        "threshold": np.asarray(threshold, dtype=np.float64),
        "missingLeft": np.asarray(missing_left, dtype=np.uint8),
        "isLeaf": np.asarray(is_leaf, dtype=np.uint8),
        "value": np.asarray(value, dtype=np.float64),
    }
    n_nodes = len(left)
    layout_problem = _forest_layout_problem(arrays, x_check.shape[1], n_nodes)
    if layout_problem is not None:
        raise ValueError(
            f"serialized forest failed structural validation: {layout_problem}")
    max_diff = 0.0
    sample_count = min(12, x_check.shape[0])
    sample_indices = (
        sorted({int(round(i * (x_check.shape[0] - 1) / max(1, sample_count - 1)))
                for i in range(sample_count)})
        if x_check.shape[0] else [])
    for row_index in sample_indices:
        row = np.asarray(x_check[row_index], dtype=np.float64)
        flat = _flat_predict_raw(arrays, row)
        reference = np.asarray(
            [float(model.predict(np.asarray(row, dtype=np.float64).reshape(1, -1))[0])
             for model in models], dtype=np.float64)
        max_diff = max(max_diff, float(np.max(np.abs(flat - reference))))
    if max_diff > 1e-6:
        raise ValueError(f"flat tree serialization disagreement: {max_diff}")
    check = {
        "sampleCount": len(sample_indices),
        "sampleIndices": [int(i) for i in sample_indices],
        "maxAbsDifference": float(max_diff),
        "tolerance": 1e-6,
        "passed": True,
        "reference": "sklearn HistGradientBoostingRegressor.predict",
    }
    return arrays, check


# ---------------------------------------------------------------------------
# Flat forest validation / traversal
def _forest_layout_problem(arrays, feature_count, n_nodes):
    if not isinstance(arrays, dict):
        return "arrays must be a dict"
    required = ("roots", "baselines", "left", "right", "feature",
                "threshold", "missingLeft", "isLeaf", "value")
    if any(key not in arrays for key in required):
        return "missing required array key"
    roots = np.asarray(arrays["roots"])
    baselines = np.asarray(arrays["baselines"])
    if roots.ndim != 2 or roots.shape[0] == 0 or roots.shape[1] == 0:
        return "invalid roots shape"
    if int(n_nodes) <= 0:
        return "non-positive node count"
    if baselines.shape != (roots.shape[0],):
        return "baseline shape mismatch"
    for key in ("left", "right", "feature", "threshold", "missingLeft",
                "isLeaf", "value"):
        arr = np.asarray(arrays[key])
        if arr.ndim != 1 or len(arr) != int(n_nodes):
            return f"array {key} is not length n_nodes"
    if np.any(roots < 0) or np.any(roots >= int(n_nodes)):
        return "root index out of range"
    leaf = np.asarray(arrays["isLeaf"])
    if np.any((leaf != 0) & (leaf != 1)):
        return "isLeaf is not binary"
    internal = leaf == 0
    left = np.asarray(arrays["left"])
    right = np.asarray(arrays["right"])
    feature = np.asarray(arrays["feature"])
    threshold = np.asarray(arrays["threshold"])
    missing_left = np.asarray(arrays["missingLeft"])
    if np.any(internal):
        for label, child in (("left", left), ("right", right)):
            if np.any(child[internal] < 0) or np.any(child[internal] >= int(n_nodes)):
                return f"{label} child index out of range"
        if np.any(feature[internal] < 0) or \
                np.any(feature[internal] >= int(feature_count)):
            bad = feature[internal]
            bad_values = bad[(bad < 0) | (bad >= int(feature_count))]
            return (f"internal feature index out of range "
                    f"(feature_count={int(feature_count)}, "
                    f"bad={bad_values[:5].tolist()})")
        if np.any(np.isnan(threshold[internal])):
            return "NaN internal threshold"
        if np.any(missing_left[internal] > 1):
            return "missingLeft is not binary"
    if not np.all(np.isfinite(np.asarray(arrays["value"], dtype=np.float64))):
        return "non-finite leaf value"
    if not np.all(np.isfinite(np.asarray(baselines, dtype=np.float64))):
        return "non-finite baseline"
    return None


def _forest_layout_invalid(arrays, feature_count, n_nodes):
    return _forest_layout_problem(arrays, feature_count, n_nodes) is not None


def _flat_predict_raw(arrays, x_row):
    roots = np.asarray(arrays["roots"], dtype=np.int64)
    q_count, tree_count = roots.shape
    x = np.asarray(x_row, dtype=np.float64)
    indices = roots.ravel().copy()
    left = np.asarray(arrays["left"], dtype=np.int64)
    right = np.asarray(arrays["right"], dtype=np.int64)
    feature = np.asarray(arrays["feature"], dtype=np.int64)
    threshold = np.asarray(arrays["threshold"], dtype=np.float64)
    missing_left = np.asarray(arrays["missingLeft"]).astype(bool)
    is_leaf = np.asarray(arrays["isLeaf"], dtype=np.int64)
    value = np.asarray(arrays["value"], dtype=np.float64)
    active = is_leaf[indices] == 0
    guard = 0
    while bool(active.any()):
        guard += 1
        if guard > 1024:
            raise ValueError("flat tree traversal exceeded depth guard")
        current = indices[active]
        feat = feature[current]
        values = x[feat]
        missing = np.isnan(values)
        go_left = np.where(missing, missing_left[current],
                           values <= threshold[current])
        indices[active] = np.where(go_left, left[current], right[current])
        active = is_leaf[indices] == 0
    leaf_values = value[indices].reshape(q_count, tree_count)
    baselines = np.asarray(arrays["baselines"], dtype=np.float64)
    return baselines + leaf_values.sum(axis=1)


def _flat_predict_batch(arrays, x_matrix, chunk_size=4096):
    matrix = np.asarray(x_matrix, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("x_matrix must be two-dimensional")
    q_count = int(np.asarray(arrays["roots"]).shape[0])
    output = np.empty((matrix.shape[0], q_count), dtype=np.float64)
    for start in range(0, matrix.shape[0], int(chunk_size)):
        stop = min(matrix.shape[0], start + int(chunk_size))
        for index in range(start, stop):
            output[index] = _flat_predict_raw(arrays, matrix[index])
    return output


# ---------------------------------------------------------------------------
# Model configuration and candidate
DEFAULT_MODEL_CONFIG = {
    "loss": "quantile",
    "learning_rate": DEFAULT_LEARNING_RATE,
    "max_iter": DEFAULT_MAX_ITER,
    "max_leaf_nodes": DEFAULT_MAX_LEAF_NODES,
    "min_samples_leaf": DEFAULT_MIN_SAMPLES_LEAF,
    "l2_regularization": DEFAULT_L2_REGULARIZATION,
    "early_stopping": False,
    "random_state": FIT_RANDOM_SEED,
}


def normalize_model_config(overrides=None):
    config = dict(DEFAULT_MODEL_CONFIG)
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ValueError("model_config must be a dict")
        for key, value in overrides.items():
            if key not in config:
                raise ValueError(f"unsupported model config key: {key!r}")
            config[key] = value
    if config.get("loss") != "quantile":
        raise ValueError("only quantile loss is supported")
    if config.get("early_stopping") is not False:
        raise ValueError("early_stopping must be False")
    for key in ("learning_rate", "l2_regularization"):
        value = config.get(key)
        if isinstance(value, bool):
            raise ValueError(f"model config {key} must be numeric")
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"model config {key} must be numeric") from error
        if not math.isfinite(number) or number < 0.0 or \
                (key == "learning_rate" and number <= 0.0):
            raise ValueError(f"model config {key} out of range")
        config[key] = number
    for key, minimum in (("max_iter", 1), ("max_leaf_nodes", 2),
                         ("min_samples_leaf", 1)):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"model config {key} must be an integer")
        if int(value) < minimum:
            raise ValueError(f"model config {key} must be >= {minimum}")
        config[key] = int(value)
    random_state = config.get("random_state")
    if isinstance(random_state, bool) or not isinstance(random_state, (int, np.integer)):
        raise ValueError("model config random_state must be an integer")
    config["random_state"] = int(random_state)
    config["loss"] = "quantile"
    config["early_stopping"] = False
    return config


def _merged_float_dict(weights):
    if not isinstance(weights, dict) or not weights:
        raise ValueError("scoring_weights must be a nonempty dict")
    result = {}
    for key, value in weights.items():
        if isinstance(value, bool):
            raise ValueError(f"invalid scoring weight for {key!r}")
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid scoring weight for {key!r}") from error
        if not math.isfinite(number):
            raise ValueError(f"non-finite scoring weight for {key!r}")
        result[str(key)] = value
    return result


def _source_versions_for(scoring_version, config, calibration):
    try:
        from importlib import metadata as importlib_metadata
        sklearn_version = importlib_metadata.version("scikit-learn")
    except Exception:
        sklearn_version = None
    versions = {
        "candidateId": CANDIDATE_ID,
        "candidateVersion": CANDIDATE_VERSION,
        "schemaVersion": SCHEMA_VERSION,
        "tuningVersion": TUNING_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "featureDatasetVersion": mf.DATASET_VERSION,
        "featureLevel": FEATURE_LEVEL,
        "featureColumnsSha256": EXPECTED_FEATURE_COLUMNS_SHA256,
        "scoringVersion": scoring_version,
        "modelConfigSha256": mr.canonical_sha256(config),
        "calibrationMode": calibration.get("mode", CALIBRATION_MODE_NONE),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scikitLearn": sklearn_version,
    }
    if calibration.get("mode") == CALIBRATION_MODE_PIT:
        versions["calibrationKnotsSha256"] = calibration.get("knotsSha256")
    return versions


def _candidate_case_features_from_case(case):
    return extract_feature_row(case)


class DirectQuantileCandidate:
    """Experimental score-only direct HGB quantile candidate."""

    candidateId = CANDIDATE_ID
    candidateVersion = CANDIDATE_VERSION
    outputKind = "score_only"

    def __init__(self, *, model_config=None, calibration=None):
        self.model_config = normalize_model_config(model_config)
        self.calibration = (_validate_calibration_block(calibration)
                            if calibration is not None
                            else {"mode": CALIBRATION_MODE_NONE})
        self.arrays = None
        self.training_cutoff = None
        self.training_league = None
        self.training_leagues = []
        self.training_summary = None
        self.training_league_counts = {}
        self.scoring_weights = None
        self.scoring_version = None
        self.source_versions = {}
        self.tuning_selection = None
        self.serialization_check = None
        self.fit_manifest = None
        self._fit_execution_timestamp = None
        self._artifact_available_at = None
        self._fit_training_outcome_ids = []
        self._fit_training_date_range = None
        self._empty_fit = False

    # -- fitting --------------------------------------------------------
    def fit(self, training_cases, training_outcomes, *, scoring_weights=None,
            feature_columns=None, training_cutoff=None, case_weights=None,
            feature_matrix=None, model_config=None, calibration=None,
            tuning_selection=None, source_versions=None,
            allow_empty_fit=True):
        if not isinstance(training_cases, (list, tuple)):
            raise ValueError("training_cases must be a list")
        if scoring_weights is None:
            weights = dict(mr.PRIMARY_WEIGHTS)
        else:
            weights = _merged_float_dict(scoring_weights)
        scoring_version = model_module.scoring_version(weights)
        if feature_columns is not None:
            columns = [str(item) for item in feature_columns]
            if columns != list(mf.FEATURE_COLUMNS):
                raise ValueError("feature_columns must match the frozen task 1 schema")
        if not isinstance(training_outcomes, dict):
            raise ValueError("training_outcomes must be a dict")
        if calibration is not None:
            self.calibration = _validate_calibration_block(calibration)
        dated_cases = []
        league_counts = Counter()
        for case in training_cases:
            if not isinstance(case, dict):
                raise ValueError("training case must be a dict")
            day = str(case.get("targetDate", ""))[:10]
            if day:
                dated_cases.append(day)
            if case.get("league") is not None:
                league_counts[str(case["league"])] += 1
        max_day = max(dated_cases) if dated_cases else None
        if training_cutoff in (None, "") or replay.is_placeholder_cutoff(training_cutoff):
            raise ValueError(
                "direct fit requires a resolvable non-placeholder training_cutoff")
        try:
            cutoff_res = replay.resolve_cutoff(
                training_cutoff, label="training_cutoff")
        except ValueError as error:
            raise ValueError(str(error)) from error
        cutoff = cutoff_res["value"]
        latest_included = cutoff_res["latestIncludedDate"]
        if any(day > latest_included for day in dated_cases):
            raise ValueError("training case targetDate exceeds training_cutoff")
        for outcome in training_outcomes.values():
            if not isinstance(outcome, dict):
                raise ValueError("training outcome must be a dict")
            day = str(outcome.get("targetDate", ""))[:10]
            if day and day > latest_included:
                raise ValueError(
                    f"training outcome targetDate {day} exceeds training_cutoff")
        x, y, case_weight_array, training_summary = _collect_training_arrays(
            training_cases, training_outcomes, scoring_weights=weights,
            feature_version=mf.FEATURE_VERSION, case_weights=case_weights,
            feature_matrix=feature_matrix)
        training_summary["leagueCounts"] = dict(sorted(league_counts.items()))
        training_summary["trainingCutoff"] = cutoff
        training_summary["trainingStart"] = (
            min(dated_cases) if dated_cases else None)
        config = normalize_model_config(model_config
                                        if model_config is not None
                                        else self.model_config)
        self.training_cutoff = cutoff
        self._fit_training_outcome_ids = list(
            training_summary.get("eligibleOutcomeIds") or [])
        date_range = training_summary.get("eligibleDateRange")
        self._fit_training_date_range = (
            {"from": date_range[0], "to": date_range[1]}
            if isinstance(date_range, (list, tuple)) and len(date_range) == 2
            else None)
        self._fit_execution_timestamp = datetime.now(timezone.utc).isoformat()
        self._artifact_available_at = None
        self.fit_manifest = self._build_fit_manifest()
        self.training_leagues = sorted(league_counts)
        if league_counts:
            self.training_league = sorted(
                league_counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
        else:
            self.training_league = mr.PRIMARY_LEAGUE["leagueId"]
        self.training_league_counts = dict(sorted(league_counts.items()))
        self.training_summary = copy.deepcopy(training_summary)
        self.scoring_weights = copy.deepcopy(weights)
        self.scoring_version = scoring_version
        self.model_config = config
        self.tuning_selection = copy.deepcopy(tuning_selection)
        self.arrays = None
        self.serialization_check = None
        self._empty_fit = False
        if len(y) == 0:
            if not allow_empty_fit:
                raise ValueError(
                    "no eligible training rows: "
                    + json.dumps(training_summary.get("excludedCounts", {}),
                                 sort_keys=True))
            self._empty_fit = True
            self.fit_manifest = None
            self.source_versions = self._compose_source_versions(
                scoring_version, config, source_versions)
            return self.fit_summary()
        models = []
        for quantile in QUANTILE_GRID:
            models.append(_fit_one_quantile(
                x, y, case_weight_array,
                quantile=float(quantile),
                learning_rate=config["learning_rate"],
                max_iter=config["max_iter"],
                max_leaf_nodes=config["max_leaf_nodes"],
                min_samples_leaf=config["min_samples_leaf"],
                l2_regularization=config["l2_regularization"],
                random_state=config["random_state"]))
        arrays, check = _serialize_forest(models, x)
        if arrays["roots"].shape != (len(QUANTILE_GRID), config["max_iter"]):
            raise ValueError("fitted forest tree count does not match max_iter")
        self.arrays = arrays
        self.serialization_check = copy.deepcopy(check)
        self.source_versions = self._compose_source_versions(
            scoring_version, config, source_versions)
        return self.fit_summary()

    def _calibration_cutoff(self):
        if self.calibration.get("mode") != CALIBRATION_MODE_PIT:
            return None
        return self.calibration.get("calibrationInformationCutoff")

    def _build_fit_manifest(self):
        if self.training_cutoff in (None, ""):
            return None
        calibration_cutoff = self._calibration_cutoff()
        calibration_version = ("direct-pit-calibration-1"
                               if self.calibration.get("mode") == CALIBRATION_MODE_PIT
                               else "none")
        try:
            return mr.make_consumer_fit_manifest(
                model_version=self.candidateVersion,
                training_cutoff=self.training_cutoff,
                training_outcome_ids=list(self._fit_training_outcome_ids or []),
                training_outcome_date_range=copy.deepcopy(
                    self._fit_training_date_range),
                feature_version=mf.FEATURE_VERSION,
                preprocessing_version="direct_gbdt_quantile_preprocessing_1",
                calibration_version=calibration_version,
                calibration_information_cutoff=calibration_cutoff,
                artifact_cutoffs=None,
                execution_timestamp=self._fit_execution_timestamp,
                context="direct candidate fit")
        except mr.ConsumerEvidenceError as error:
            raise ValueError(str(error)) from error

    def _compose_source_versions(self, scoring_version, config, source_versions):
        versions = _source_versions_for(scoring_version, config, self.calibration)
        if source_versions is not None:
            if not isinstance(source_versions, dict):
                raise ValueError("source_versions must be a dict")
            versions.update(copy.deepcopy(dict(source_versions)))
        try:
            json.dumps(versions, allow_nan=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise ValueError("source_versions must be JSON-serializable") from error
        return versions

    def set_calibration(self, block):
        if block is None:
            self.calibration = {"mode": CALIBRATION_MODE_NONE}
        else:
            self.calibration = _validate_calibration_block(block)
        if self.scoring_weights is not None:
            if not isinstance(self.source_versions, dict):
                self.source_versions = {}
            self.source_versions["calibrationMode"] = self.calibration.get("mode")
            if self.calibration.get("mode") == CALIBRATION_MODE_PIT:
                self.source_versions["calibrationKnotsSha256"] = \
                    self.calibration.get("knotsSha256")
            else:
                self.source_versions.pop("calibrationKnotsSha256", None)
        if self.training_cutoff not in (None, ""):
            self.fit_manifest = self._build_fit_manifest()
        return self

    def with_calibration(self, block):
        clone = copy.deepcopy(self)
        clone.set_calibration(block)
        return clone

    def fit_summary(self):
        return {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "schemaVersion": SCHEMA_VERSION,
            "tuningVersion": TUNING_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "featureLevel": FEATURE_LEVEL,
            "featureColumnCount": len(FEATURE_COLUMNS),
            "scoringVersion": self.scoring_version,
            "trainingCutoff": self.training_cutoff,
            "quantileGrid": [float(q) for q in QUANTILE_GRID],
            "quantileCount": len(QUANTILE_GRID),
            "modelConfig": copy.deepcopy(self.model_config),
            "training": copy.deepcopy(self.training_summary),
            "calibrationMode": self.calibration.get("mode"),
            "fitManifestSha256": (mr.canonical_sha256(self.fit_manifest)
                                  if isinstance(self.fit_manifest, dict) else None),
            "emptyFit": bool(self._empty_fit),
            "serializationCheck": copy.deepcopy(self.serialization_check),
            "sourceVersions": copy.deepcopy(self.source_versions),
        }

    # -- artifact payload / persistence ---------------------------------
    def artifact_payload(self):
        if self.arrays is None or self._empty_fit:
            raise ValueError("cannot build payload for an unfitted candidate")
        roots = np.asarray(self.arrays["roots"])
        payload = {
            "schemaVersion": SCHEMA_VERSION,
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "tuningVersion": TUNING_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "featureLevel": FEATURE_LEVEL,
            "featureColumns": list(FEATURE_COLUMNS),
            "featureColumnIndices": [int(i) for i in FEATURE_INDICES],
            "featureColumnsSha256": EXPECTED_FEATURE_COLUMNS_SHA256,
            "requiredFeatureVectorLength": int(REQUIRED_FEATURE_VECTOR_LENGTH),
            "quantileGrid": [float(q) for q in QUANTILE_GRID],
            "quantileCount": len(QUANTILE_GRID),
            "modelConfig": copy.deepcopy(self.model_config),
            "seed": int(self.model_config["random_state"]),
            "scoringVersion": self.scoring_version,
            "scoringWeights": copy.deepcopy(self.scoring_weights),
            "trainingLeague": self.training_league,
            "trainingLeagues": list(self.training_leagues),
            "trainingLeagueCounts": copy.deepcopy(self.training_league_counts),
            "trainingCutoff": self.training_cutoff,
            "fitManifest": (copy.deepcopy(self.fit_manifest)
                            if isinstance(self.fit_manifest, dict) else None),
            "fitManifestSha256": (mr.canonical_sha256(self.fit_manifest)
                                  if isinstance(self.fit_manifest, dict) else None),
            "training": copy.deepcopy(self.training_summary),
            "tuningSelection": copy.deepcopy(self.tuning_selection),
            "calibration": copy.deepcopy(self.calibration),
            "sourceVersions": copy.deepcopy(self.source_versions),
            "artifactLayout": {
                "arrayFile": "arrays.npz",
                "quantileCount": int(roots.shape[0]),
                "treeCount": int(roots.shape[1]),
                "nodeCount": int(len(self.arrays["value"])),
                "rootsShape": [int(v) for v in roots.shape],
                "baselinePerQuantile": [float(v) for v in self.arrays["baselines"]],
                "nodeArrays": ["left", "right", "feature", "threshold",
                               "missingLeft", "isLeaf", "value"],
                "rootsArray": "roots",
                "traversalRule": (
                    "missing x[feature] follows missingLeft; otherwise "
                    "x[feature] <= threshold goes left; leaf sum + baseline"),
                "thresholdRule": (
                    "internal thresholds must be non-NaN; +/-inf thresholds "
                    "from sklearn missingness-only splits are preserved and "
                    "evaluated literally (finite x <= +inf goes left; missing "
                    "follows missingLeft)"),
                "verification": copy.deepcopy(self.serialization_check),
            },
            "interpolation": {
                "method": "monotone_rearrangement_then_linear_inverse_cdf",
                "monotoneRearrangement": "sort predicted quantiles ascending",
                "probabilityGrid": "u_i=(i+0.5)/N for deterministic draws i=0..N-1",
                "betweenQuantiles": "linear interpolation between grid quantiles",
                "tailHandling": "flat clamp at fitted .01/.99 quantile values",
                "tailApproximation": (
                    "Outside the .01-.99 grid the inverse CDF is held flat; "
                    "extreme tail probabilities are not extrapolated"),
                "negativeScores": "kept; negative FPTS are never truncated",
                "rounding": {
                    "decimals": 2, "mode": "ROUND_HALF_UP",
                    "scorerConvention": "matches model.score two-decimal rounding",
                    "halfAwayFromZero": True,
                },
                "tieConvention": (
                    "strict greater-than: FPTS > threshold wins; an exact tie "
                    "(e.g. 22.00 vs threshold 22) does not beat"),
                "drawDeterminism": (
                    "deterministic probability grid; seed is recorded and "
                    "validated but does not perturb the numerical grid"),
                "calibrationInverseMap": (
                    "Q_cal(u)=Q_raw(H^{-1}(u)) using the stored monotone PIT "
                    "knots when calibration.mode=earlier_block_pit"),
            },
            "fallbackPolicy": {
                "kind": "shared_prediction_outcome_contract",
                "contractVersion": mpc.CONTRACT_VERSION,
                "policy": mpc.policy_for("direct"),
                "unavailableBehavior": (
                    "emit predictionOutcome.status=excluded/rawStatus="
                    "unavailable with forecastBasis="
                    "direct_gbdt_quantile_unavailable and NO scoreDraws, "
                    "boxScoreDraws or minutesDraws; the shared replay policy "
                    "may delegate to an origin-valid released comparator or "
                    "explicitly exclude the case"),
                "conditions": [
                    "not_fitted_or_no_eligible_training_rows",
                    "missing_or_invalid_features_or_feature_columns",
                    "coverage.usableForPlayedModeling_false",
                    "feature_version_or_schema_mismatch",
                    "targetDate_not_strictly_after_trainingCutoff",
                ],
                "officialOverride": (
                    "official Out/Doubtful status override emits "
                    "status=official_status_zero with explicit zero "
                    "scoreDraws and official provenance"),
                "scoringRule": (
                    "score-only candidate; rescoring under different scoring "
                    "weights or scoringVersion is rejected with ValueError; "
                    "boxScoreDraws and minutesDraws are never emitted"),
            },
        }
        try:
            json.dumps(payload, allow_nan=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise ValueError("artifact payload contains non-finite JSON values") from error
        return payload

    def save(self, path):
        if not isinstance(self.fit_manifest, dict):
            raise mr.ConsumerEvidenceError(
                "missing_fit_evidence",
                "cannot save direct artifact without a point-in-time fit manifest")
        if self.calibration.get("mode") == CALIBRATION_MODE_PIT and \
                self.calibration.get("calibrationInformationCutoff") in (None, ""):
            raise mr.ConsumerEvidenceError(
                "missing_cutoff",
                "calibrated direct artifact requires calibrationInformationCutoff")
        payload = self.artifact_payload()
        return mr.save_artifact(
            path, payload, candidate_id=self.candidateId,
            candidate_version=self.candidateVersion,
            training_cutoff=str(self.training_cutoff),
            fit_manifest=copy.deepcopy(self.fit_manifest),
            source_versions=copy.deepcopy(self.source_versions),
            scoring_version=self.scoring_version,
            arrays={key: np.asarray(value)
                    for key, value in self.arrays.items()})

    @classmethod
    def from_artifact(cls, path, *, origin=None, target_date=None, fold=None,
                      evaluation_start=None, evaluated_outcome_ids=None,
                      require_authoritative=False):
        loaded = mr.load_artifact(
            path, read_only=True, origin=origin, target_date=target_date,
            fold=fold, evaluation_start=evaluation_start,
            evaluated_outcome_ids=evaluated_outcome_ids,
            require_authoritative=require_authoritative)
        payload = loaded["payload"]
        manifest = loaded["manifest"]
        mr.reject_legacy_artifact_contract(
            manifest, context="direct artifact")
        arrays = loaded["arrays"]
        fit_manifest = manifest.get("fitManifest")
        if not isinstance(fit_manifest, dict):
            raise mr.ConsumerEvidenceError(
                "missing_fit_evidence",
                "direct artifact missing required fitManifest")
        if (fit_manifest.get("fitManifestStatus")
                == replay.FIT_MANIFEST_PLACEHOLDER_STATUS
                or replay.is_placeholder_cutoff(fit_manifest.get("fitInformationCutoff"))):
            raise mr.ConsumerEvidenceError(
                "placeholder_artifact",
                "placeholder direct artifact is rejected for prediction")
        try:
            validated_fit = replay.validate_fit_manifest(
                fit_manifest, require_authoritative=require_authoritative,
                context="direct artifact fitManifest")
        except ValueError as error:
            raise mr.ConsumerEvidenceError(
                mr.classify_consumer_evidence_error(error), str(error),
                validatorError=str(error)) from error
        if payload.get("fitManifest") is not None and \
                mr.canonical_sha256(payload["fitManifest"]) != \
                mr.canonical_sha256(validated_fit):
            raise mr.ConsumerEvidenceError(
                "invalid_fit_manifest",
                "direct payload fitManifest disagrees with artifact manifest")
        if not isinstance(payload, dict) or arrays is None:
            raise ValueError("direct artifact missing payload or arrays")
        if payload.get("schemaVersion") != SCHEMA_VERSION:
            raise ValueError("unsupported direct artifact schemaVersion")
        if manifest.get("candidateId") != CANDIDATE_ID or \
                payload.get("candidateId") != CANDIDATE_ID:
            raise ValueError("direct artifact candidateId mismatch")
        if manifest.get("candidateVersion") != CANDIDATE_VERSION or \
                payload.get("candidateVersion") != CANDIDATE_VERSION:
            raise ValueError("direct artifact candidateVersion mismatch")
        if manifest.get("featureVersion") != mf.FEATURE_VERSION or \
                payload.get("featureVersion") != mf.FEATURE_VERSION:
            raise ValueError("direct artifact featureVersion mismatch")
        if payload.get("featureLevel") != FEATURE_LEVEL:
            raise ValueError("direct artifact featureLevel mismatch")
        if payload.get("featureColumns") != list(FEATURE_COLUMNS):
            raise ValueError("direct artifact featureColumns mismatch")
        if payload.get("featureColumnIndices") != [int(i) for i in FEATURE_INDICES]:
            raise ValueError("direct artifact feature indices mismatch")
        if payload.get("featureColumnsSha256") != EXPECTED_FEATURE_COLUMNS_SHA256:
            raise ValueError("direct artifact feature schema hash mismatch")
        if payload.get("quantileGrid") != [float(q) for q in QUANTILE_GRID] or \
                int(payload.get("quantileCount", -1)) != len(QUANTILE_GRID):
            raise ValueError("direct artifact quantile grid mismatch")
        config = normalize_model_config(payload.get("modelConfig"))
        scoring_weights = _merged_float_dict(payload.get("scoringWeights"))
        scoring_version = model_module.scoring_version(scoring_weights)
        if payload.get("scoringVersion") != scoring_version or \
                manifest.get("scoringVersion") != scoring_version:
            raise ValueError("direct artifact scoringVersion mismatch")
        cutoff = payload.get("trainingCutoff")
        if not cutoff or str(cutoff) != str(manifest.get("trainingCutoff")):
            raise ValueError("direct artifact trainingCutoff mismatch")
        calibration = _validate_calibration_block(
            payload.get("calibration"),
            require_authoritative=bool(
                require_authoritative
                or validated_fit.get("authoritative") is True))
        manifest_cal = (validated_fit.get("calibrationInformationCutoff")
                        or mr._extract_manifest_calibration_cutoff(validated_fit))
        if calibration.get("mode") == CALIBRATION_MODE_PIT:
            cal_cutoff = calibration.get("calibrationInformationCutoff")
            if cal_cutoff in (None, ""):
                raise mr.ConsumerEvidenceError(
                    "missing_cutoff",
                    "calibrated direct artifact missing calibration cutoff")
            if manifest_cal in (None, ""):
                raise mr.ConsumerEvidenceError(
                    "missing_cutoff",
                    "direct artifact fitManifest missing calibration cutoff")
            if replay.normalize_cutoff(cal_cutoff, label="calibrationInformationCutoff") != \
                    replay.normalize_cutoff(manifest_cal,
                                            label="fitManifest calibration cutoff"):
                raise mr.ConsumerEvidenceError(
                    "invalid_fit_manifest",
                    "direct artifact calibration cutoff disagrees with fitManifest")
        if manifest.get("sourceVersions") != payload.get("sourceVersions"):
            raise ValueError("direct artifact sourceVersions mismatch")
        roots = np.asarray(arrays.get("roots"))
        if roots.ndim != 2 or roots.shape != (len(QUANTILE_GRID), config["max_iter"]):
            raise ValueError("direct artifact forest shape mismatch")
        node_count = len(np.asarray(arrays.get("value", ())))
        if _forest_layout_invalid(arrays, len(FEATURE_INDICES), node_count):
            raise ValueError("direct artifact forest layout invalid")
        layout = payload.get("artifactLayout")
        if not isinstance(layout, dict):
            raise ValueError("direct artifact missing artifactLayout")
        if int(layout.get("quantileCount", -1)) != int(roots.shape[0]) or \
                int(layout.get("treeCount", -1)) != int(roots.shape[1]) or \
                int(layout.get("nodeCount", -1)) != int(node_count) or \
                layout.get("rootsShape") != [int(v) for v in roots.shape]:
            raise ValueError("direct artifact layout metadata mismatch")
        baselines = np.asarray(arrays["baselines"], dtype=np.float64)
        recorded_baselines = layout.get("baselinePerQuantile")
        if not isinstance(recorded_baselines, list) or \
                len(recorded_baselines) != len(baselines) or \
                not np.allclose(baselines, np.asarray(recorded_baselines, dtype=np.float64),
                                rtol=0.0, atol=1e-12):
            raise ValueError("direct artifact baseline metadata mismatch")
        training_summary = payload.get("training")
        if not isinstance(training_summary, dict):
            raise ValueError("direct artifact training summary missing")
        candidate = cls(model_config=config, calibration=calibration)
        candidate.arrays = {key: np.asarray(value) for key, value in arrays.items()}
        candidate.training_cutoff = validated_fit["fitInformationCutoff"]
        candidate.fit_manifest = copy.deepcopy(validated_fit)
        candidate._fit_execution_timestamp = validated_fit.get("executionTimestamp")
        candidate._fit_training_outcome_ids = list(
            validated_fit.get("trainingOutcomeIds") or [])
        date_range = validated_fit.get("trainingOutcomeDateRange") or {}
        candidate._fit_training_date_range = {
            "from": date_range.get("from"), "to": date_range.get("to")}
        if manifest.get("availableAt") not in (None, ""):
            try:
                candidate._artifact_available_at = replay.canonical_timestamp(
                    manifest["availableAt"], label="availableAt")
            except ValueError as error:
                raise mr.ConsumerEvidenceError(
                    "invalid_evidence", str(error)) from error
        candidate.training_league = payload.get("trainingLeague")
        candidate.training_leagues = list(payload.get("trainingLeagues") or [])
        candidate.training_summary = copy.deepcopy(training_summary)
        candidate.training_league_counts = copy.deepcopy(
            payload.get("trainingLeagueCounts") or {})
        candidate.scoring_weights = copy.deepcopy(scoring_weights)
        candidate.scoring_version = scoring_version
        candidate.source_versions = copy.deepcopy(payload.get("sourceVersions") or {})
        candidate.tuning_selection = copy.deepcopy(payload.get("tuningSelection"))
        candidate.serialization_check = copy.deepcopy(layout.get("verification"))
        candidate._empty_fit = False
        return candidate

    # -- prediction -----------------------------------------------------
    def _base_output_identity(self, case, seed):
        fv = case.get("featureVersion")
        if fv in (None, ""):
            fv = mf.FEATURE_VERSION
        league = case.get("league")
        if league in (None, ""):
            league = self.training_league or mr.PRIMARY_LEAGUE["leagueId"]
        weights = self.scoring_weights or dict(mr.PRIMARY_WEIGHTS)
        sv = self.scoring_version
        if not sv:
            sv = model_module.scoring_version(weights)
        return {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "league": str(league),
            "scoringVersion": str(sv),
            "featureVersion": str(fv),
            "origin": case.get("origin"),
            "gameId": case.get("gameId"),
            "playerId": case.get("playerId"),
            "outputKind": self.outputKind,
            "seed": int(seed),
        }, weights, str(sv)

    def _unavailable_output(self, case, draw_count, seed, reason):
        """Structured unavailable outcome with NO fabricated/zero draws.

        A deterministic zero is never substituted for missing data, stale
        artifacts or failed fits.  The shared replay policy may delegate to an
        origin-valid released comparator or explicitly exclude the case.
        """
        del draw_count  # unavailable outcomes carry no draw payload
        identity, weights, scoring_version = self._base_output_identity(case, seed)
        source_versions = copy.deepcopy(self.source_versions) if self.source_versions \
            else {"candidateVersion": CANDIDATE_VERSION}
        source_versions["unavailableReason"] = str(reason)
        training_summary = self.training_summary or {}
        provenance = {
            "source": "direct_gbdt_quantile",
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "reason": str(reason),
            "trainingCutoff": self.training_cutoff,
            "usableDrawCount": 0,
            "scoringIdentity": mpc.scoring_identity(scoring_version, weights),
            "noFabricatedZeroDraws": True,
        }
        output = dict(identity)
        output.update({
            "forecastBasis": "direct_gbdt_quantile_unavailable",
            "coverage": {
                "status": mpc.STATUS_UNAVAILABLE,
                "reason": str(reason),
                "usableDrawCount": 0,
                "trainingCutoff": self.training_cutoff,
                "trainingEligibleCaseCount": training_summary.get("eligibleCaseCount"),
                "calibrationMode": self.calibration.get("mode", CALIBRATION_MODE_NONE),
                "normalizedStatus": mpc.STATUS_EXCLUDED,
            },
            "trainingCutoff": self.training_cutoff or "unspecified",
            "fitManifest": (copy.deepcopy(self.fit_manifest)
                            if isinstance(self.fit_manifest, dict) else None),
            "sourceVersions": source_versions,
            "provenance": provenance,
            "fallback": False,
            "diagnostics": {
                "reason": str(reason),
                "unavailable": True,
                "noFabricatedZeroDraws": True,
                "calibrationMode": self.calibration.get("mode", CALIBRATION_MODE_NONE),
                "trainingCutoff": self.training_cutoff,
                "scoreOnly": True,
                "noBoxScoreDraws": True,
                "noMinutesDraws": True,
            },
        })
        output.update(mpc.unavailable_output_fields(
            reason, provenance=provenance,
            scoring_version=scoring_version, scoring_weights=weights))
        return output

    # Backward-compatible alias: the old fallback path now returns a
    # structured unavailable outcome rather than zero draws.
    _fallback_output = _unavailable_output

    def _official_zero_output(self, case, draw_count, seed, reason):
        n = int(draw_count)
        identity, weights, scoring_version = self._base_output_identity(case, seed)
        source_versions = copy.deepcopy(self.source_versions) if self.source_versions \
            else {"candidateVersion": CANDIDATE_VERSION}
        source_versions["overrideRule"] = "existing_out_or_doubtful_zero_rule"
        provenance = {
            "source": "direct_gbdt_official_status_override",
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "overrideRule": "existing_out_or_doubtful_zero_rule",
            "reason": str(reason),
            "usableDrawCount": n,
            "scoringIdentity": mpc.scoring_identity(scoring_version, weights),
        }
        output = dict(identity)
        output.update({
            "forecastBasis": "official_status_zero",
            "coverage": {
                "status": "usable",
                "reason": str(reason),
                "overrideApplied": True,
                "normalizedStatus": mpc.STATUS_OFFICIAL_ZERO,
                "usableDrawCount": n,
                "trainingCutoff": self.training_cutoff,
                "calibrationMode": self.calibration.get("mode", CALIBRATION_MODE_NONE),
            },
            "trainingCutoff": self.training_cutoff or "unspecified",
            "sourceVersions": source_versions,
            "provenance": provenance,
            "fallback": False,
            "scoreDraws": [0.0] * n,
            "diagnostics": {
                "reason": str(reason),
                "officialStatusZero": True,
                "overrideApplied": True,
                "drawCount": n,
                "scoreOnly": True,
                "noBoxScoreDraws": True,
                "noMinutesDraws": True,
            },
        })
        output.update(mpc.official_zero_outcome_fields(
            scoring_version=scoring_version, scoring_weights=weights,
            draw_count=n, reason=str(reason), provenance=provenance))
        return output

    def _excluded_output(self, case, draw_count, seed, error, *, scoring_weights=None):
        if not isinstance(error, mr.ConsumerEvidenceError):
            error = mr.ConsumerEvidenceError(
                mr.classify_consumer_evidence_error(error), str(error))
        weights = dict(scoring_weights or self.scoring_weights or mr.PRIMARY_WEIGHTS)
        extra = {
            "diagnostics": {
                "reason": error.reason,
                "excluded": True,
                "scoreOnly": True,
                "trainingCutoff": self.training_cutoff,
                "calibrationMode": self.calibration.get(
                    "mode", CALIBRATION_MODE_NONE),
                "noDrawsEmitted": True,
            },
        }
        if isinstance(self.fit_manifest, dict):
            extra["fitManifest"] = copy.deepcopy(self.fit_manifest)
        if self._artifact_available_at not in (None, ""):
            extra["artifactAvailableAt"] = self._artifact_available_at
        return mr.make_model_excluded_output(
            self, case, error=error, scoring_weights=weights, seed=seed,
            training_cutoff=self.training_cutoff,
            source_versions=copy.deepcopy(self.source_versions),
            feature_version=mf.FEATURE_VERSION,
            extra=extra)

    def _validate_prediction_evidence(self, case):
        if self.arrays is None or not isinstance(self.fit_manifest, dict):
            raise mr.ConsumerEvidenceError(
                "missing_fit_evidence",
                "direct candidate prediction requires fitted point-in-time "
                "fit evidence")
        if self.training_cutoff in (None, ""):
            raise mr.ConsumerEvidenceError(
                "missing_cutoff", "direct candidate prediction requires trainingCutoff")
        calibration_cutoff = None
        if self.calibration.get("mode") == CALIBRATION_MODE_PIT:
            calibration_cutoff = self.calibration.get(
                "calibrationInformationCutoff")
            if calibration_cutoff in (None, ""):
                raise mr.ConsumerEvidenceError(
                    "missing_cutoff",
                    "calibrated direct prediction requires calibration cutoff",
                    label="calibrationInformationCutoff")
        evaluated_ids = ([str(case["outcomeId"])]
                         if case.get("outcomeId") not in (None, "") else None)
        return mr.validate_consumer_evidence(
            origin=case.get("origin"),
            training_cutoff=self.training_cutoff,
            fit_manifest=self.fit_manifest,
            calibration_cutoff=calibration_cutoff,
            evaluated_outcome_ids=evaluated_ids,
            artifact_available_at=self._artifact_available_at,
            target_date=case.get("targetDate"),
            fold=case.get("foldInfo", case.get("fold")),
            evaluation_start=case.get("evaluationStart"),
            context=f"{self.candidateId} prediction")

    def predict(self, case, draw_count=320, seed=None, scoring_weights=None,
                metadata=None, drawCount=None):
        if not isinstance(case, dict):
            raise ValueError("case must be a dict")
        n = int(drawCount if drawCount is not None else draw_count)
        if n <= 0:
            raise ValueError("draw_count must be positive")
        seed_value = int(seed if seed is not None else case.get("seed", 0))
        if _is_status_override(case):
            if scoring_weights is not None:
                if not isinstance(scoring_weights, dict):
                    raise ValueError("scoring_weights must be a dict")
                requested_version = model_module.scoring_version(
                    dict(scoring_weights))
                effective_version = self.scoring_version or \
                    model_module.scoring_version(
                        dict(self.scoring_weights or mr.PRIMARY_WEIGHTS))
                if requested_version != effective_version:
                    raise ValueError(
                        "direct score-only candidate cannot be rescored under "
                        "different weights")
            return self._official_zero_output(
                case, n, seed_value, "official_status_override_outside_candidate")
        if self.arrays is None:
            reason = "no_eligible_training_rows" if self._empty_fit else "not_fitted"
            return self._unavailable_output(case, n, seed_value, reason)
        if scoring_weights is not None:
            if not isinstance(scoring_weights, dict):
                raise ValueError("scoring_weights must be a dict")
            try:
                requested_version = model_module.scoring_version(dict(scoring_weights))
            except Exception as error:
                raise ValueError("invalid scoring_weights") from error
            if requested_version != self.scoring_version:
                raise ValueError(
                    "direct score-only candidate cannot be rescored under different weights")
        case_scoring_version = case.get("scoringVersion")
        if case_scoring_version not in (None, "") and \
                str(case_scoring_version) != self.scoring_version:
            raise ValueError("case scoringVersion does not match candidate scoringVersion")
        case_scoring_weights = case.get("scoringWeights")
        if case_scoring_weights is not None:
            if not isinstance(case_scoring_weights, dict):
                raise ValueError("case scoringWeights must be a dict")
            if model_module.scoring_version(dict(case_scoring_weights)) != \
                    self.scoring_version:
                raise ValueError("case scoringWeights do not match candidate scoringVersion")
        case_feature_version = case.get("featureVersion")
        if case_feature_version not in (None, "") and \
                str(case_feature_version) != mf.FEATURE_VERSION:
            return self._unavailable_output(case, n, seed_value, "feature_version_mismatch")
        target_day = str(case.get("targetDate", ""))[:10]
        if not target_day:
            return self._unavailable_output(case, n, seed_value, "missing_target_date")
        if target_day <= str(self.training_cutoff)[:10]:
            return self._unavailable_output(
                case, n, seed_value, "target_date_not_after_training_cutoff")
        try:
            evidence = self._validate_prediction_evidence(case)
        except mr.ConsumerEvidenceError as error:
            return self._excluded_output(
                case, n, seed_value, error, scoring_weights=scoring_weights)
        row, info = _candidate_case_features_from_case(case)
        if row is None:
            return self._unavailable_output(case, n, seed_value, str(info))
        raw_quantiles = _flat_predict_raw(self.arrays, row)
        if raw_quantiles.shape != (len(QUANTILE_GRID),) or \
                not np.all(np.isfinite(raw_quantiles)):
            return self._unavailable_output(case, n, seed_value, "nonfinite_model_output")
        draws, diagnostics = quantile_draws(
            raw_quantiles, n, quantile_grid=QUANTILE_GRID,
            calibration_block=self.calibration)
        league = case.get("league")
        if league in (None, ""):
            league = self.training_league or mr.PRIMARY_LEAGUE["leagueId"]
        training_summary = self.training_summary or {}
        cal_mode = self.calibration.get("mode", CALIBRATION_MODE_NONE)
        coverage_out = {
            "status": "usable",
            "reason": "valid_features_after_training_cutoff",
            "trainingCutoff": self.training_cutoff,
            "trainingEligibleCaseCount": training_summary.get("eligibleCaseCount"),
            "trainingEligibleDistinctOutcomeCount":
                training_summary.get("eligibleDistinctOutcomeCount"),
            "trainingDateRange": training_summary.get("eligibleDateRange"),
            "calibrationMode": cal_mode,
            "finiteFeatureCount": info.get("finiteFeatureCount"),
            "missingFeatureCount": info.get("missingFeatureCount"),
            "expectedFeatureCount": len(FEATURE_INDICES),
        }
        artifact_available = self._artifact_available_at
        try:
            issued_historical = bool(
                artifact_available not in (None, "")
                and case.get("origin") not in (None, "")
                and replay.parse_timestamp(artifact_available)
                <= replay.parse_timestamp(replay.canonical_origin(case.get("origin"))))
        except (TypeError, ValueError):
            issued_historical = False
        diagnostics.update({
            "interpolationMethod": "monotone_rearrangement_then_linear_inverse_cdf",
            "betweenQuantiles": "linear interpolation between grid quantiles",
            "probabilityGrid": "u_i=(i+0.5)/N",
            "tailMethod": "flat_clamp_p01_p99",
            "tailApproximation": "outside .01-.99 grid inverse CDF held flat",
            "negativeScores": "kept_not_truncated",
            "rounding": {"decimals": 2, "mode": "ROUND_HALF_UP"},
            "tieConvention": "strict_greater_than",
            "drawCount": n,
            "seedRecorded": seed_value,
            "drawDeterministic": True,
            "calibrationMode": cal_mode,
            "trainingCutoff": self.training_cutoff,
            "finiteFeatureCount": info.get("finiteFeatureCount"),
            "missingFeatureCount": info.get("missingFeatureCount"),
            "quantileGrid": [float(q) for q in QUANTILE_GRID],
            "scoreOnly": True,
            "noBoxScoreDraws": True,
            "noMinutesDraws": True,
            "predictionBasis": (
                "saved_artifact_available_before_origin"
                if issued_historical
                else "retrospective_model_fit_reconstruction_not_issued_historical_forecast"),
            "issuedHistoricalForecast": issued_historical,
            "reconstructionExecutionTimestamp": self._fit_execution_timestamp,
        })
        if cal_mode == CALIBRATION_MODE_PIT:
            diagnostics["calibrationKnotsSha256"] = self.calibration.get("knotsSha256")
            diagnostics["calibrationProcedure"] = self.calibration.get("procedure")
            diagnostics["calibrationArtifactSha256"] = self.calibration.get(
                "calibrationArtifactSha256")
            diagnostics["calibrationAuthoritativeFitEligible"] = self.calibration.get(
                "authoritativeFitEligible")
            diagnostics["calibrationMaxConsumedLabelAvailableAt"] = (
                self.calibration.get("maxConsumedLabelAvailableAt"))
        weights = self.scoring_weights or dict(mr.PRIMARY_WEIGHTS)
        provenance = {
            "source": "direct_gbdt_quantile",
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "scoringVersion": self.scoring_version,
            "usableDrawCount": n,
            "scoringIdentity": mpc.scoring_identity(self.scoring_version, weights),
            "predictionBasis": diagnostics["predictionBasis"],
            "issuedHistoricalForecast": issued_historical,
        }
        coverage_out["usableDrawCount"] = n
        coverage_out["scoringVersion"] = self.scoring_version
        coverage_out["scoringIdentity"] = provenance["scoringIdentity"]
        output = {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "league": str(league),
            "scoringVersion": self.scoring_version,
            "featureVersion": mf.FEATURE_VERSION,
            "origin": case.get("origin"),
            "gameId": case.get("gameId"),
            "playerId": case.get("playerId"),
            "outputKind": self.outputKind,
            "forecastBasis": (
                "direct_gbdt_quantile_calibrated_inverse_cdf"
                if cal_mode == CALIBRATION_MODE_PIT
                else "direct_gbdt_quantile_inverse_cdf"),
            "coverage": coverage_out,
            "trainingCutoff": self.training_cutoff,
            "fitManifest": copy.deepcopy(evidence.get("fitManifest")),
            "sourceVersions": copy.deepcopy(self.source_versions),
            "seed": int(seed_value),
            "fallback": False,
            "scoreDraws": [float(value) for value in draws],
            "diagnostics": diagnostics,
            "provenance": provenance,
        }
        if cal_mode == CALIBRATION_MODE_PIT:
            result_cal = self.calibration.get("calibrationInformationCutoff")
            if result_cal is not None:
                output["calibrationInformationCutoff"] = result_cal
        if self._artifact_available_at not in (None, ""):
            output["artifactAvailableAt"] = self._artifact_available_at
        output["predictionOutcome"] = mpc.build_prediction_outcome(
            output, status=mpc.STATUS_USABLE, usable_draw_count=n,
            scoring_version=self.scoring_version, scoring_weights=weights,
            provenance=provenance)
        return output


def load_candidate(path, **kwargs):
    return DirectQuantileCandidate.from_artifact(path, **kwargs)


# ---------------------------------------------------------------------------
# Tuning, OOF predictions and earlier-block PIT calibration helpers
def _assert_json_finite(value, label="payload"):
    try:
        json.dumps(value, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} contains non-finite or non-JSON values") from error
    return value


def _select_feature_matrix(cases, feature_matrix=None):
    if feature_matrix is None:
        matrix = np.full((len(cases), len(FEATURE_INDICES)), np.nan,
                         dtype=np.float32)
        for index, case in enumerate(cases):
            features = case.get("features") if isinstance(case, dict) else None
            if not isinstance(features, (list, tuple, np.ndarray)) or \
                    len(features) < REQUIRED_FEATURE_VECTOR_LENGTH:
                continue
            try:
                raw = np.asarray(features, dtype=np.float64)
            except (TypeError, ValueError):
                continue
            selected = raw[np.asarray(FEATURE_INDICES, dtype=np.int64)]
            selected = np.where(np.isfinite(selected), selected, np.nan)
            matrix[index] = selected.astype(np.float32)
        return matrix
    raw = np.asarray(feature_matrix)
    if raw.ndim != 2 or raw.shape[0] != len(cases):
        raise ValueError("feature_matrix must align with cases")
    if raw.shape[1] == len(FEATURE_INDICES):
        return np.asarray(raw, dtype=np.float32)
    if raw.shape[1] < REQUIRED_FEATURE_VECTOR_LENGTH:
        raise ValueError("feature_matrix missing required task-1 columns")
    selected = raw[:, np.asarray(FEATURE_INDICES, dtype=np.int64)]
    selected = np.where(np.isfinite(selected), selected, np.nan)
    return selected.astype(np.float32)


def _row_from_selected_matrix(case, selected_row):
    if not isinstance(case, dict):
        return None, "invalid_case"
    coverage = case.get("coverage")
    if isinstance(coverage, dict) and coverage.get("usableForPlayedModeling") is False:
        return None, "coverage_unusable_for_played_modeling"
    declared = case.get("featureVectorLength")
    features = case.get("features")
    if declared is not None:
        try:
            declared_int = int(declared)
        except (TypeError, ValueError):
            return None, "invalid_feature_vector_length"
        if isinstance(features, (list, tuple, np.ndarray)):
            if declared_int != len(features):
                return None, "feature_vector_length_mismatch"
            if len(features) < REQUIRED_FEATURE_VECTOR_LENGTH:
                return None, "missing_feature_columns"
        elif declared_int not in (REQUIRED_FEATURE_VECTOR_LENGTH, len(FEATURE_INDICES)):
            return None, "feature_vector_length_mismatch"
    sha = case.get("featureColumnsSha256")
    if sha is not None and str(sha) != EXPECTED_FEATURE_COLUMNS_SHA256:
        return None, "feature_schema_mismatch"
    values = np.asarray(selected_row, dtype=np.float64)
    if values.shape != (len(FEATURE_INDICES),):
        return None, "missing_feature_columns"
    values = np.where(np.isfinite(values), values, np.nan).astype(np.float32)
    finite = int(np.isfinite(values).sum())
    if finite == 0:
        return None, "no_valid_features"
    return values, {
        "finiteFeatureCount": finite,
        "missingFeatureCount": len(FEATURE_INDICES) - finite,
        "expectedFeatureCount": len(FEATURE_INDICES),
    }


def _fold_spec(fold_number):
    for spec in mf.ROLLING_FOLDS:
        if int(spec.get("fold", -1)) == int(fold_number):
            return dict(spec)
    raise ValueError(f"unknown rolling fold: {fold_number!r}")


def _prepare_fold_training(cases, outcomes, fold_spec, x_selected, weights,
                           *, training_start=mf.SPLIT_TRAINING[0]):
    train_start = str(training_start)[:10]
    train_end = str(fold_spec["trainEnd"])[:10]
    indices = [index for index, case in enumerate(cases)
               if train_start <= str(case.get("targetDate", ""))[:10] <= train_end]
    train_cases = [cases[index] for index in indices]
    train_outcomes = {}
    for case in train_cases:
        outcome_id = case.get("outcomeId")
        if outcome_id in outcomes:
            train_outcomes[outcome_id] = outcomes[outcome_id]
    matrix_slice = x_selected[indices]
    x, y, w, summary = _collect_training_arrays(
        train_cases, train_outcomes, scoring_weights=weights,
        feature_version=mf.FEATURE_VERSION, case_weights=None,
        feature_matrix=matrix_slice)
    if len(y) == 0:
        raise ValueError(f"no eligible training rows for fold {fold_spec.get('fold')}")
    league_counts = Counter(str(case["league"]) for case in train_cases
                            if case.get("league") is not None)
    summary["leagueCounts"] = dict(sorted(league_counts.items()))
    summary["trainingStart"] = train_start
    summary["trainingCutoff"] = train_end
    return {
        "fold": int(fold_spec["fold"]),
        "trainStart": train_start,
        "trainEnd": train_end,
        "trainingCaseCount": len(train_cases),
        "inputCaseIndices": indices,
        "trainingOutcomes": train_outcomes,
        "x": x, "y": y, "w": w,
        "training": summary,
        "leagueCounts": dict(sorted(league_counts.items())),
    }


def _validation_dataset(cases, outcomes, indices, x_selected, weights,
                        scoring_version):
    counts = Counter()
    selected_cases = []
    rows = []
    actuals = []
    case_weights = []
    selected_indices = []
    for index in indices:
        case = cases[index]
        counts["inputCases"] += 1
        outcome = outcomes.get(case.get("outcomeId"))
        if outcome is None:
            counts["missing_outcome"] += 1
            continue
        if not outcome.get("playedVerified"):
            counts["outcome_not_played"] += 1
            continue
        if _is_status_override(case):
            counts["status_override"] += 1
            continue
        try:
            line = mf.outcome_line_for_scoring(outcome)
        except sl.ScoringLineError:
            counts["invalid_box_score"] += 1
            continue
        if line is None:
            counts["incomplete_box_score"] += 1
            continue
        if sl.requires_minutes(weights) and outcome.get("minutes") is None:
            counts["missing_minutes"] += 1
            continue
        outcome_evidence = mf.outcome_evidence_summary(outcome, weights)[0]
        if outcome_evidence.get("gradeAvailability") == "provisional_summary_only":
            counts["provisional_unverified_discipline"] += 1
            continue
        if not mf.outcome_authoritative(outcome, weights):
            reason = str(outcome_evidence.get("scoringReason")
                         or outcome_evidence.get("resultState") or "unavailable")
            if reason == "MISSING_MINUTES_FOR_PLAYED_STATUS":
                counts["missing_minutes"] += 1
            else:
                counts["outcome_evidence_" + reason] += 1
            continue
        try:
            actual = mf.score_outcome(outcome, weights)
        except sl.ScoringLineError:
            counts["invalid_box_score"] += 1
            continue
        if actual is None or not math.isfinite(float(actual)):
            counts[("missing_minutes" if sl.requires_minutes(weights)
                    else "invalid_target")] += 1
            continue
        case_scoring_version = case.get("scoringVersion")
        if case_scoring_version not in (None, "") and \
                str(case_scoring_version) != scoring_version:
            counts["scoring_version_mismatch"] += 1
            continue
        case_feature_version = case.get("featureVersion")
        if case_feature_version not in (None, "") and \
                str(case_feature_version) != mf.FEATURE_VERSION:
            counts["feature_version_mismatch"] += 1
            continue
        row, info = _row_from_selected_matrix(case, x_selected[index])
        if row is None:
            counts[str(info)] += 1
            continue
        weight = _finite_float(case.get("caseWeight", 1.0))
        if weight is None or weight < 0.0:
            raise ValueError("validation caseWeight must be finite and nonnegative")
        if weight == 0.0:
            counts["zero_case_weight"] += 1
            continue
        selected_indices.append(index)
        selected_cases.append(case)
        rows.append(row)
        actuals.append(float(actual))
        case_weights.append(float(weight))
    if rows:
        x_matrix = np.asarray(rows, dtype=np.float32)
        y_actual = np.asarray(actuals, dtype=np.float64)
        w_case = np.asarray(case_weights, dtype=np.float64)
    else:
        x_matrix = np.empty((0, len(FEATURE_INDICES)), dtype=np.float32)
        y_actual = np.empty(0, dtype=np.float64)
        w_case = np.empty(0, dtype=np.float64)
    dates = sorted({str(case.get("targetDate", ""))[:10] for case in selected_cases})
    return {
        "caseIndices": selected_indices,
        "cases": selected_cases,
        "x": x_matrix,
        "actual": y_actual,
        "weights": w_case,
        "counts": {
            **dict(sorted(counts.items())),
            "eligibleCases": len(selected_cases),
            "distinctOutcomes": len({case.get("outcomeId") for case in selected_cases}),
            "weightSum": float(w_case.sum()) if len(w_case) else 0.0,
            "dateRange": [dates[0], dates[-1]] if dates else None,
        },
    }


def _fold_eval_indices(cases, fold_spec):
    start = str(fold_spec["validationStart"])[:10]
    end = str(fold_spec["validationEnd"])[:10]
    return [index for index, case in enumerate(cases)
            if start <= str(case.get("targetDate", ""))[:10] <= end]


def tune_configurations(cases, outcomes, *, feature_matrix=None,
                        folds=EARLIER_TUNING_FOLDS, configs=TUNING_GRID,
                        tuning_quantiles=TUNING_QUANTILES, scoring_weights=None,
                        training_start=mf.SPLIT_TRAINING[0],
                        model_config_overrides=None, progress_callback=None):
    """Tune shared leaf-size settings on earlier rolling folds.

    The development 2x2 grid compares max_leaf_nodes 15/31 and
    min_samples_leaf 40/80 at max_iter=200 with the other initial settings
    fixed.  Mean pinball on .10/.25/.50/.75/.90 validation quantiles is
    averaged equally over folds and quantiles; ties favor smaller leaves then
    smaller min_samples_leaf.
    """
    weights = (_merged_float_dict(scoring_weights) if scoring_weights is not None
               else dict(mr.PRIMARY_WEIGHTS))
    scoring_version = model_module.scoring_version(weights)
    x_all = _select_feature_matrix(cases, feature_matrix)
    base_overrides = dict(model_config_overrides or {})
    base_overrides.setdefault("max_iter", DEFAULT_MAX_ITER)
    base_overrides.setdefault("learning_rate", DEFAULT_LEARNING_RATE)
    base_overrides.setdefault("l2_regularization", DEFAULT_L2_REGULARIZATION)
    base_overrides.setdefault("early_stopping", False)
    base_overrides.setdefault("random_state", FIT_RANDOM_SEED)
    normalized_configs = []
    seen = set()
    for item in configs:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("each tuning config must be (max_leaf_nodes, min_samples_leaf)")
        leaves, min_leaf = int(item[0]), int(item[1])
        if (leaves, min_leaf) in seen:
            raise ValueError("duplicate tuning config")
        seen.add((leaves, min_leaf))
        config = normalize_model_config({**base_overrides,
                                         "max_leaf_nodes": leaves,
                                         "min_samples_leaf": min_leaf})
        normalized_configs.append(config)
    fold_data = []
    for fold_number in folds:
        spec = _fold_spec(fold_number)
        prepared = _prepare_fold_training(
            cases, outcomes, spec, x_all, weights, training_start=training_start)
        validation = _validation_dataset(
            cases, outcomes, _fold_eval_indices(cases, spec), x_all, weights,
            scoring_version)
        if len(validation["actual"]) == 0:
            raise ValueError(f"no eligible validation rows in fold {fold_number}")
        fold_data.append({
            "spec": spec,
            "prepared": prepared,
            "validation": validation,
        })
    config_entries = []
    for config in normalized_configs:
        started_config = time.perf_counter()
        fold_entries = []
        for fold_item in fold_data:
            spec = fold_item["spec"]
            prepared = fold_item["prepared"]
            validation = fold_item["validation"]
            x_val = validation["x"]
            y_val = validation["actual"]
            w_val = validation["weights"]
            weight_sum = float(w_val.sum())
            quantile_entries = {}
            for quantile in tuning_quantiles:
                started = time.perf_counter()
                model = _fit_one_quantile(
                    prepared["x"], prepared["y"], prepared["w"],
                    quantile=float(quantile),
                    learning_rate=config["learning_rate"],
                    max_iter=config["max_iter"],
                    max_leaf_nodes=config["max_leaf_nodes"],
                    min_samples_leaf=config["min_samples_leaf"],
                    l2_regularization=config["l2_regularization"],
                    random_state=config["random_state"])
                prediction = np.asarray(model.predict(x_val), dtype=np.float64)
                if not np.all(np.isfinite(prediction)):
                    raise ValueError("non-finite validation prediction during tuning")
                error = y_val - prediction
                losses = np.maximum(float(quantile) * error,
                                    (float(quantile) - 1.0) * error)
                weighted_pinball = float(np.dot(w_val, losses) / weight_sum)
                unweighted_pinball = float(np.mean(losses))
                quantile_entries[str(float(quantile))] = {
                    "weightedPinball": weighted_pinball,
                    "unweightedPinball": unweighted_pinball,
                    "weightSum": weight_sum,
                    "fitAndPredictSeconds": round(time.perf_counter() - started, 6),
                }
                if progress_callback is not None:
                    progress_callback({
                        "phase": "tuning",
                        "maxLeafNodes": config["max_leaf_nodes"],
                        "minSamplesLeaf": config["min_samples_leaf"],
                        "fold": int(spec["fold"]),
                        "quantile": float(quantile),
                        "weightedPinball": weighted_pinball,
                    })
            fold_mean = float(np.mean(
                [entry["weightedPinball"] for entry in quantile_entries.values()]))
            fold_entries.append({
                "fold": int(spec["fold"]),
                "trainEnd": str(spec["trainEnd"])[:10],
                "validationStart": str(spec["validationStart"])[:10],
                "validationEnd": str(spec["validationEnd"])[:10],
                "training": prepared["training"],
                "validation": validation["counts"],
                "quantiles": quantile_entries,
                "meanPinballAcrossTuningQuantiles": fold_mean,
                "weightSum": weight_sum,
            })
        overall_mean = float(np.mean(
            [entry["meanPinballAcrossTuningQuantiles"] for entry in fold_entries]))
        total_val_weight = sum(entry["weightSum"] for entry in fold_entries)
        pooled_quantile = {}
        for quantile in tuning_quantiles:
            label = str(float(quantile))
            pooled_quantile[label] = float(sum(
                entry["weightSum"] * entry["quantiles"][label]["weightedPinball"]
                for entry in fold_entries) / total_val_weight)
        pooled_mean = float(np.mean(list(pooled_quantile.values())))
        config_entries.append({
            "maxLeafNodes": int(config["max_leaf_nodes"]),
            "minSamplesLeaf": int(config["min_samples_leaf"]),
            "modelConfig": copy.deepcopy(config),
            "folds": fold_entries,
            "overallMeanPinball": overall_mean,
            "pooledWeightedMeanPinball": pooled_mean,
            "pooledWeightedPinballByQuantile": pooled_quantile,
            "fitSeconds": round(time.perf_counter() - started_config, 6),
        })
    ranked = sorted(config_entries, key=lambda entry: (
        entry["overallMeanPinball"], entry["maxLeafNodes"], entry["minSamplesLeaf"]))
    for rank, entry in enumerate(ranked, start=1):
        entry["rank"] = rank
    selected = ranked[0]
    summary = {
        "tuningVersion": TUNING_VERSION,
        "candidateId": CANDIDATE_ID,
        "candidateVersion": CANDIDATE_VERSION,
        "schemaVersion": SCHEMA_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "featureLevel": FEATURE_LEVEL,
        "featureColumnCount": len(FEATURE_COLUMNS),
        "featureColumnsSha256": EXPECTED_FEATURE_COLUMNS_SHA256,
        "scoringVersion": scoring_version,
        "scoringWeights": copy.deepcopy(weights),
        "tuningProtocol": {
            "folds": [int(item["spec"]["fold"]) for item in fold_data],
            "foldRanges": {
                str(int(item["spec"]["fold"])): {
                    "trainEnd": str(item["spec"]["trainEnd"])[:10],
                    "validationStart": str(item["spec"]["validationStart"])[:10],
                    "validationEnd": str(item["spec"]["validationEnd"])[:10],
                } for item in fold_data},
            "quantiles": [float(q) for q in tuning_quantiles],
            "configs": [{"maxLeafNodes": int(c["max_leaf_nodes"]),
                         "minSamplesLeaf": int(c["min_samples_leaf"])}
                        for c in normalized_configs],
            "fixedSettings": {key: value for key, value in normalized_configs[0].items()
                              if key not in ("max_leaf_nodes", "min_samples_leaf")},
            "loss": "quantile",
            "sampleWeightRule": "shared caseWeight (outcome total weight 1 across origins)",
            "metric": "case-weight-weighted mean pinball loss",
            "aggregation": "equal mean over folds and over tuning quantiles",
            "tieBreak": "smaller max_leaf_nodes then smaller min_samples_leaf",
            "selectionUsesEarlierFoldsOnly": True,
            "developmentFoldOutcomesUsed": False,
        },
        "folds": [
            {
                "fold": int(item["spec"]["fold"]),
                "trainStart": str(item["prepared"]["trainStart"])[:10],
                "trainEnd": str(item["prepared"]["trainEnd"])[:10],
                "validationStart": str(item["spec"]["validationStart"])[:10],
                "validationEnd": str(item["spec"]["validationEnd"])[:10],
                "training": item["prepared"]["training"],
                "validation": item["validation"]["counts"],
            } for item in fold_data
        ],
        "configs": config_entries,
        "ranking": [{
            "rank": entry["rank"],
            "maxLeafNodes": entry["maxLeafNodes"],
            "minSamplesLeaf": entry["minSamplesLeaf"],
            "overallMeanPinball": entry["overallMeanPinball"],
            "pooledWeightedMeanPinball": entry["pooledWeightedMeanPinball"],
        } for entry in ranked],
        "selectedConfig": {
            "maxLeafNodes": selected["maxLeafNodes"],
            "minSamplesLeaf": selected["minSamplesLeaf"],
            "overallMeanPinball": selected["overallMeanPinball"],
            "pooledWeightedMeanPinball": selected["pooledWeightedMeanPinball"],
            "rank": selected["rank"],
            "selectionRule": "lowest overallMeanPinball; ties smaller leaves then smaller min_samples_leaf",
        },
    }
    return _assert_json_finite(summary, "tuning summary")


def build_oof_records(cases, outcomes, *, feature_matrix=None,
                      folds=EARLIER_TUNING_FOLDS, config=None,
                      scoring_weights=None, training_start=mf.SPLIT_TRAINING[0],
                      progress_callback=None):
    """Build raw out-of-fold quantile predictions for earlier rolling folds."""
    weights = (_merged_float_dict(scoring_weights) if scoring_weights is not None
               else dict(mr.PRIMARY_WEIGHTS))
    scoring_version = model_module.scoring_version(weights)
    model_config = normalize_model_config(config)
    x_all = _select_feature_matrix(cases, feature_matrix)
    fold_summaries = []
    records = []
    started = time.perf_counter()
    for fold_number in folds:
        spec = _fold_spec(fold_number)
        prepared = _prepare_fold_training(
            cases, outcomes, spec, x_all, weights, training_start=training_start)
        validation = _validation_dataset(
            cases, outcomes, _fold_eval_indices(cases, spec), x_all, weights,
            scoring_version)
        if len(validation["actual"]) == 0:
            raise ValueError(f"no eligible validation rows in fold {fold_number}")
        fold_started = time.perf_counter()
        predictions = np.empty((len(validation["actual"]), len(QUANTILE_GRID)),
                               dtype=np.float64)
        for quantile_index, quantile in enumerate(QUANTILE_GRID):
            model = _fit_one_quantile(
                prepared["x"], prepared["y"], prepared["w"],
                quantile=float(quantile),
                learning_rate=model_config["learning_rate"],
                max_iter=model_config["max_iter"],
                max_leaf_nodes=model_config["max_leaf_nodes"],
                min_samples_leaf=model_config["min_samples_leaf"],
                l2_regularization=model_config["l2_regularization"],
                random_state=model_config["random_state"])
            prediction = np.asarray(model.predict(validation["x"]), dtype=np.float64)
            if not np.all(np.isfinite(prediction)):
                raise ValueError("non-finite OOF prediction")
            predictions[:, quantile_index] = prediction
            if progress_callback is not None:
                progress_callback({
                    "phase": "oof", "fold": int(spec["fold"]),
                    "quantile": float(quantile),
                })
        for row_index, case in enumerate(validation["cases"]):
            date_value = str(case.get("targetDate", ""))[:10]
            record = {
                "fold": int(spec["fold"]),
                "caseId": case["caseId"],
                "outcomeId": case["outcomeId"],
                "targetDate": date_value,
                "origin": case.get("origin"),
                "playerId": str(case.get("playerId")),
                "gameId": str(case.get("gameId")),
                "actual": float(validation["actual"][row_index]),
                "weight": float(validation["weights"][row_index]),
                "rawQuantiles": [float(v) for v in predictions[row_index]],
            }
            records.append(record)
        fold_summaries.append({
            "fold": int(spec["fold"]),
            "trainEnd": str(spec["trainEnd"])[:10],
            "validationStart": str(spec["validationStart"])[:10],
            "validationEnd": str(spec["validationEnd"])[:10],
            "training": prepared["training"],
            "validation": validation["counts"],
            "recordCount": int(len(validation["cases"])),
            "fitAndPredictSeconds": round(time.perf_counter() - fold_started, 6),
        })
    records.sort(key=lambda item: (
        item["targetDate"], str(item["origin"]), item["gameId"],
        item["playerId"], item["caseId"]))
    dates = sorted({record["targetDate"] for record in records})
    summary = {
        "oofVersion": "part2-task2-oof-2",
        "candidateId": CANDIDATE_ID,
        "candidateVersion": CANDIDATE_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "featureLevel": FEATURE_LEVEL,
        "scoringVersion": scoring_version,
        "scoringWeights": copy.deepcopy(weights),
        "quantileGrid": [float(q) for q in QUANTILE_GRID],
        "modelConfig": copy.deepcopy(model_config),
        "folds": fold_summaries,
        "recordCount": len(records),
        "distinctOutcomeCount": len({record["outcomeId"] for record in records}),
        "distinctCaseCount": len({record["caseId"] for record in records}),
        "weightSum": float(sum(record["weight"] for record in records)),
        "targetDateRange": [dates[0], dates[-1]] if dates else None,
        "records": records,
        "seconds": round(time.perf_counter() - started, 6),
    }
    return summary


def oof_summary_without_records(oof_result):
    return {key: copy.deepcopy(value) for key, value in oof_result.items()
            if key != "records"}


def fit_earlier_block_calibration(oof_records, *, through_date,
                                  evaluation_start_date=None,
                                  source_folds=EARLIER_TUNING_FOLDS,
                                  fit_metadata=None):
    """Fit weighted earlier-block PIT calibration without evaluation outcomes."""
    if isinstance(oof_records, dict) and "records" in oof_records:
        oof_records = oof_records["records"]
    if not isinstance(oof_records, (list, tuple)):
        raise ValueError("oof_records must be a list or OOF summary with records")
    allowed = {int(item) for item in source_folds}
    evaluation_start = (str(evaluation_start_date)[:10]
                        if evaluation_start_date not in (None, "") else None)
    through = str(through_date)[:10] if through_date not in (None, "") else None
    filtered = []
    excluded_fold = 0
    excluded_eval = 0
    excluded_after = 0
    for record in oof_records:
        day = str(record.get("targetDate", ""))[:10]
        fold = record.get("fold")
        if fold is not None and int(fold) not in allowed:
            excluded_fold += 1
            continue
        if evaluation_start is not None and day >= evaluation_start:
            excluded_eval += 1
            continue
        if through is not None and day > through:
            excluded_after += 1
            continue
        filtered.append(record)
    if not filtered:
        raise ValueError("no earlier-block calibration records accepted")
    metadata = copy.deepcopy(fit_metadata or {})
    metadata.update({
        "sourceFolds": sorted(allowed),
        "sourceCaseCount": len(filtered),
        "sourceDistinctOutcomeCount": len({str(r.get("outcomeId")) for r in filtered}),
        "sourceTargetDateRange": [
            min(str(r.get("targetDate", ""))[:10] for r in filtered),
            max(str(r.get("targetDate", ""))[:10] for r in filtered)],
        "evaluationStartDate": evaluation_start,
        "throughDate": through,
        "excludedOtherFoldRecords": int(excluded_fold),
        "excludedEvaluationDateRecords": int(excluded_eval),
        "excludedAfterThroughDateRecords": int(excluded_after),
        "evaluationOutcomesUsed": False,
    })
    has_strict_evidence = bool(
        filtered and all(
            str(record.get("labelRevisionId") or "").strip()
            and str(record.get("predictionSetId") or "").strip()
            for record in filtered))
    block = fit_pit_calibration(
        filtered, through_date=through, quantile_grid=QUANTILE_GRID,
        fit_metadata=metadata,
        allow_legacy_diagnostic=not has_strict_evidence)
    block["evaluationOutcomesUsed"] = False
    return _assert_json_finite(block, "calibration block")


def calibrated_quantile_values(raw_quantiles, calibration_block=None,
                               quantile_grid=QUANTILE_GRID):
    """Evaluate Q_cal(q) on the grid for a raw quantile vector."""
    raw = np.asarray(raw_quantiles, dtype=np.float64)
    grid = np.asarray(quantile_grid, dtype=np.float64)
    if raw.shape != grid.shape:
        raise ValueError("raw quantiles must match grid")
    sorted_raw = np.sort(raw)
    if calibration_block is None or \
            calibration_block.get("mode") == CALIBRATION_MODE_NONE:
        return sorted_raw
    if calibration_block.get("mode") != CALIBRATION_MODE_PIT:
        raise ValueError("unknown calibration mode")
    knots = np.asarray(calibration_block.get("inversePitKnots"), dtype=np.float64)
    if knots.shape != CALIBRATION_PROB_GRID.shape:
        raise ValueError("calibration knots shape mismatch")
    transformed = np.interp(grid, CALIBRATION_PROB_GRID, knots)
    values = inverse_cdf_from_quantiles(transformed, grid, sorted_raw)
    return values


def fit_fold_candidate(cases, outcomes, *, fold, feature_matrix=None,
                       config=None, calibration=None, scoring_weights=None,
                       training_cutoff=None, source_versions=None,
                       training_start=mf.SPLIT_TRAINING[0]):
    weights = (_merged_float_dict(scoring_weights) if scoring_weights is not None
               else dict(mr.PRIMARY_WEIGHTS))
    spec = _fold_spec(fold)
    x_all = _select_feature_matrix(cases, feature_matrix)
    prepared = _prepare_fold_training(
        cases, outcomes, spec, x_all, weights, training_start=training_start)
    cutoff_raw = (training_cutoff if training_cutoff not in (None, "")
                  else str(spec["trainEnd"])[:10])
    cutoff_res = replay.resolve_cutoff(cutoff_raw, label="fold training cutoff")
    cutoff = cutoff_res["value"]
    candidate = DirectQuantileCandidate(model_config=config, calibration=calibration)
    matrix_slice = x_all[prepared["inputCaseIndices"]]
    candidate.fit(
        [cases[index] for index in prepared["inputCaseIndices"]],
        prepared["trainingOutcomes"], scoring_weights=weights,
        training_cutoff=cutoff, feature_matrix=matrix_slice,
        source_versions=source_versions)
    metadata = {
        "fold": int(spec["fold"]),
        "trainStart": str(prepared["trainStart"]),
        "trainEnd": str(prepared["trainEnd"]),
        "trainingCutoff": cutoff,
        "trainingCaseCount": int(prepared["trainingCaseCount"]),
        "trainingSummary": copy.deepcopy(candidate.training_summary),
        "artifactManifestSha256": None,
    }
    return candidate, metadata


# ---------------------------------------------------------------------------
# Shared-ready development score-draw export for task 8
DEVELOPMENT_EXPORT_VERSION = "part2-task2-development-score-draws-2"
DEVELOPMENT_EXPORT_SCHEMA = "part2-task2-development-score-draws-2"
ACTUAL_SCORE_SENTINEL = -2147483648
UNAVAILABLE_DRAW_SENTINEL = ACTUAL_SCORE_SENTINEL
PREDICTION_STATUS_CODES = {
    "usable": 1, "fallback": 2, "excluded": 3, "unavailable": 3,
    "official_status_zero": 4,
}


def _predict_public_case(candidate, case, draw_count, seed, scoring_weights):
    forbidden = ("outcome", "outcomes", "actual", "actualFpts",
                 "targetOutcome", "boxScore")
    public = {key: value for key, value in case.items() if key not in forbidden}
    return candidate.predict(public, draw_count=int(draw_count), seed=int(seed),
                             scoring_weights=dict(scoring_weights))


def _score_cents(values):
    quantized = quantize_scores(values)
    return np.rint(quantized * 100.0).astype(np.int64)


def export_development_score_draws(cases, outcomes, *, fold_candidates,
                                   output_dir, draw_count=320,
                                   scoring_weights=None, calibration_block=None,
                                   source_versions=None,
                                   fold_model_metadata=None):
    """Write compact canonical-case-ID development draws for task 8.

    ``fold_candidates`` maps fold number (5 and 6) to an object containing
    ``raw`` and ``calibrated`` candidates.  Draws are stored as quantized
    score cents (int16 when in range, otherwise int32) alongside case IDs,
    outcome IDs, dates, weights and status codes.  Non-usable rows carry the
    ``UNAVAILABLE_DRAW_SENTINEL`` draw value (forcing int32) and NaN quantile
    rows; official-status-zero rows carry real zero draws and status code 4.
    No box lines or minutes are ever included.
    """
    n = int(draw_count)
    if n <= 0:
        raise ValueError("draw_count must be positive")
    weights = (_merged_float_dict(scoring_weights) if scoring_weights is not None
               else dict(mr.PRIMARY_WEIGHTS))
    scoring_version = model_module.scoring_version(weights)
    fold_order = sorted(int(fold) for fold in fold_candidates)
    if not fold_order:
        raise ValueError("fold_candidates must not be empty")
    case_ids = []
    outcome_ids = []
    player_ids = []
    game_ids = []
    origins = []
    target_dates = []
    folds = []
    case_weights = []
    seeds = []
    played_flags = []
    actual_cents = []
    raw_draws = []
    calibrated_draws = []
    raw_quantile_rows = []
    calibrated_quantile_rows = []
    raw_quantile_crossing_counts = []
    raw_status_codes = []
    calibrated_status_codes = []
    raw_reason_codes = []
    calibrated_reason_codes = []
    reason_labels = []
    reason_to_code = {}
    raw_status_counts = Counter()
    calibrated_status_counts = Counter()
    fold_summaries = []
    expected_dev_ids = {
        case["caseId"] for case in cases
        if case.get("split") == "development"}

    def reason_code(reason):
        if reason not in reason_to_code:
            reason_to_code[reason] = len(reason_labels) + 1
            reason_labels.append(str(reason))
        return reason_to_code[reason]

    for fold_number in fold_order:
        spec = _fold_spec(fold_number)
        entry = fold_candidates[fold_number]
        raw_candidate = entry["raw"] if isinstance(entry, dict) else entry[0]
        calibrated_candidate = entry["calibrated"] if isinstance(entry, dict) else entry[1]
        if raw_candidate is None or calibrated_candidate is None:
            raise ValueError(f"missing raw or calibrated candidate for fold {fold_number}")
        if raw_candidate.scoring_version != scoring_version or \
                calibrated_candidate.scoring_version != scoring_version:
            raise ValueError("candidate scoringVersion does not match export scoring_weights")
        eval_start = str(spec["validationStart"])[:10]
        for candidate in (raw_candidate, calibrated_candidate):
            if not isinstance(getattr(candidate, "fit_manifest", None), dict):
                raise mr.ConsumerEvidenceError(
                    "missing_fit_evidence",
                    f"candidate for fold {fold_number} missing fit manifest")
            cutoff_res = replay.resolve_cutoff(
                candidate.training_cutoff, label="candidate training cutoff")
            if cutoff_res["latestIncludedDate"] >= eval_start:
                raise ValueError(
                    f"candidate training cutoff {candidate.training_cutoff} "
                    f"is not strictly before fold {fold_number} validation start")
            calibration_cutoff = mr.calibration_evidence_cutoff(
                getattr(candidate, "calibration", None))
            if candidate.calibration.get("mode") == CALIBRATION_MODE_PIT:
                if calibration_cutoff in (None, ""):
                    raise mr.ConsumerEvidenceError(
                        "missing_cutoff",
                        f"candidate for fold {fold_number} calibrated without cutoff")
        fold_cases = [case for case in cases
                      if str(spec["validationStart"])[:10]
                      <= str(case.get("targetDate", ""))[:10]
                      <= str(spec["validationEnd"])[:10]]
        fold_cases.sort(key=lambda item: (
            item["targetDate"], item["origin"], item["gameId"], item["playerId"]))
        fold_played = 0
        fold_usable = 0
        fold_calibrated_usable = 0
        fold_raw_status_counts = Counter()
        fold_calibrated_status_counts = Counter()
        for case in fold_cases:
            seed = int(case.get("seed", mf.case_seed(
                case["origin"], case["targetDate"], case["gameId"],
                case["playerId"], scoring_version, case["featureVersion"])))
            raw_output = _predict_public_case(
                raw_candidate, case, n, seed, weights)
            calibrated_output = _predict_public_case(
                calibrated_candidate, case, n, seed, weights)
            raw_validation = mr.validate_candidate_output(
                raw_output, case, draw_count=n, scoring_weights=weights,
                expected_seed=seed, allow_rescore=False)
            calibrated_validation = mr.validate_candidate_output(
                calibrated_output, case, draw_count=n, scoring_weights=weights,
                expected_seed=seed, allow_rescore=False)
            raw_draw_values = raw_validation["scoreDraws"]
            calibrated_draw_values = calibrated_validation["scoreDraws"]
            raw_status = raw_validation.get(
                "contractStatus", mpc.classify_output(raw_output))
            calibrated_status = calibrated_validation.get(
                "contractStatus", mpc.classify_output(calibrated_output))
            raw_reason = (raw_output.get("coverage", {}).get("reason")
                          if isinstance(raw_output.get("coverage"), dict) else None)
            calibrated_reason = (
                calibrated_output.get("coverage", {}).get("reason")
                if isinstance(calibrated_output.get("coverage"), dict) else None)
            if raw_status in ("usable", mpc.STATUS_OFFICIAL_ZERO):
                raw_reason = None
            else:
                raw_reason = raw_reason or raw_status
            if calibrated_status in ("usable", mpc.STATUS_OFFICIAL_ZERO):
                calibrated_reason = None
            else:
                calibrated_reason = calibrated_reason or calibrated_status
            if raw_draw_values is None:
                raw_codes = np.full(n, UNAVAILABLE_DRAW_SENTINEL, dtype=np.int64)
            else:
                raw_codes = _score_cents(raw_draw_values)
            if calibrated_draw_values is None:
                calibrated_codes = np.full(
                    n, UNAVAILABLE_DRAW_SENTINEL, dtype=np.int64)
            else:
                calibrated_codes = _score_cents(calibrated_draw_values)
            if raw_status == "usable":
                raw_quantiles_unsorted = np.asarray(
                    raw_output["diagnostics"]["rawQuantiles"], dtype=np.float64)
                if raw_quantiles_unsorted.shape != (len(QUANTILE_GRID),):
                    raise ValueError("raw diagnostic quantile length mismatch")
                crossing_count = int(sum(
                    raw_quantiles_unsorted[i + 1] < raw_quantiles_unsorted[i]
                    for i in range(len(raw_quantiles_unsorted) - 1)))
                # Shared-ready quantiles are monotone (sorted ascending), the
                # same rearrangement used by inverse-CDF draws and calibration.
                raw_quantiles = np.sort(raw_quantiles_unsorted)
                calibrated_quantiles = calibrated_quantile_values(
                    raw_quantiles,
                    calibration_block or calibrated_candidate.calibration)
            elif raw_status == mpc.STATUS_OFFICIAL_ZERO:
                crossing_count = 0
                raw_quantiles = np.zeros(len(QUANTILE_GRID), dtype=np.float64)
                calibrated_quantiles = np.zeros(
                    len(QUANTILE_GRID), dtype=np.float64)
            else:
                crossing_count = 0
                raw_quantiles = np.full(
                    len(QUANTILE_GRID), np.nan, dtype=np.float64)
                calibrated_quantiles = np.full(
                    len(QUANTILE_GRID), np.nan, dtype=np.float64)
            outcome = outcomes.get(case.get("outcomeId"))
            actual = None
            if outcome and outcome.get("playedVerified"):
                try:
                    actual = mf.score_outcome(outcome, weights)
                except sl.ScoringLineError:
                    actual = None
            is_played = actual is not None
            if actual is not None and math.isfinite(float(actual)):
                actual_code = int(_score_cents([actual])[0])
            else:
                actual_code = ACTUAL_SCORE_SENTINEL
                is_played = False
            case_ids.append(str(case["caseId"]))
            outcome_ids.append(str(case.get("outcomeId")))
            player_ids.append(str(case.get("playerId")))
            game_ids.append(str(case.get("gameId")))
            origins.append(str(case.get("origin")))
            target_dates.append(str(case.get("targetDate"))[:10])
            folds.append(int(fold_number))
            case_weights.append(float(case.get("caseWeight", 1.0)))
            seeds.append(seed)
            played_flags.append(1 if is_played else 0)
            actual_cents.append(actual_code)
            raw_draws.append(raw_codes)
            calibrated_draws.append(calibrated_codes)
            raw_quantile_rows.append(raw_quantiles.astype(np.float32))
            calibrated_quantile_rows.append(calibrated_quantiles.astype(np.float32))
            raw_quantile_crossing_counts.append(crossing_count)
            raw_status_codes.append(PREDICTION_STATUS_CODES.get(raw_status, 3))
            calibrated_status_codes.append(
                PREDICTION_STATUS_CODES.get(calibrated_status, 3))
            raw_reason_codes.append(reason_code(raw_reason) if raw_reason else 0)
            calibrated_reason_codes.append(
                reason_code(calibrated_reason) if calibrated_reason else 0)
            raw_status_counts[raw_status] += 1
            calibrated_status_counts[calibrated_status] += 1
            fold_raw_status_counts[raw_status] += 1
            fold_calibrated_status_counts[calibrated_status] += 1
            if is_played:
                fold_played += 1
            if raw_status == "usable":
                fold_usable += 1
            if calibrated_status == "usable":
                fold_calibrated_usable += 1
        fold_summaries.append({
            "fold": int(fold_number),
            "validationStart": str(spec["validationStart"])[:10],
            "validationEnd": str(spec["validationEnd"])[:10],
            "trainingCutoff": str(spec["trainEnd"])[:10],
            "rawCandidateTrainingCutoff": str(raw_candidate.training_cutoff),
            "calibratedCandidateTrainingCutoff": str(calibrated_candidate.training_cutoff),
            "caseCount": len(fold_cases),
            "playedVerifiedOutcomeCases": fold_played,
            "rawUsableCases": fold_usable,
            "calibratedUsableCases": fold_calibrated_usable,
            "rawCandidateStatusCounts": dict(fold_raw_status_counts),
            "calibratedCandidateStatusCounts": dict(fold_calibrated_status_counts),
        })
    if not case_ids:
        raise ValueError("no development cases exported")
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("duplicate canonical case IDs in development export")
    missing_dev = sorted(expected_dev_ids - set(case_ids))
    if missing_dev:
        raise ValueError(
            f"development export missing {len(missing_dev)} development cases")
    raw_matrix = np.asarray(raw_draws, dtype=np.int64)
    calibrated_matrix = np.asarray(calibrated_draws, dtype=np.int64)
    lowest = int(min(raw_matrix.min(), calibrated_matrix.min()))
    highest = int(max(raw_matrix.max(), calibrated_matrix.max()))
    if lowest >= -32768 and highest <= 32767:
        draw_dtype = np.int16
    else:
        draw_dtype = np.int32
    raw_reason_codes = np.asarray(raw_reason_codes, dtype=np.int16)
    calibrated_reason_codes = np.asarray(calibrated_reason_codes, dtype=np.int16)
    seeds_array = np.asarray(seeds, dtype=np.uint64)
    arrays = {
        "caseIds": np.asarray(case_ids, dtype=str),
        "outcomeIds": np.asarray(outcome_ids, dtype=str),
        "playerIds": np.asarray(player_ids, dtype=str),
        "gameIds": np.asarray(game_ids, dtype=str),
        "origins": np.asarray(origins, dtype=str),
        "targetDates": np.asarray(target_dates, dtype=str),
        "folds": np.asarray(folds, dtype=np.uint8),
        "caseWeights": np.asarray(case_weights, dtype=np.float64),
        "seeds": seeds_array,
        "playedVerified": np.asarray(played_flags, dtype=np.uint8),
        "actualScoreCents": np.asarray(actual_cents, dtype=np.int32),
        "rawDrawsCents": raw_matrix.astype(draw_dtype),
        "calibratedDrawsCents": calibrated_matrix.astype(draw_dtype),
        "rawQuantiles": np.asarray(raw_quantile_rows, dtype=np.float32),
        "calibratedQuantiles": np.asarray(calibrated_quantile_rows, dtype=np.float32),
        "rawQuantileCrossingCount": np.asarray(
            raw_quantile_crossing_counts, dtype=np.uint8),
        "rawPredictionStatusCode": np.asarray(raw_status_codes, dtype=np.uint8),
        "calibratedPredictionStatusCode":
            np.asarray(calibrated_status_codes, dtype=np.uint8),
        "rawFallbackReasonCode": raw_reason_codes,
        "calibratedFallbackReasonCode": calibrated_reason_codes,
    }
    played_mask = arrays["playedVerified"].astype(bool)
    payload = {
        "schemaVersion": DEVELOPMENT_EXPORT_SCHEMA,
        "exportVersion": DEVELOPMENT_EXPORT_VERSION,
        "candidateId": CANDIDATE_ID,
        "candidateVersion": CANDIDATE_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "featureLevel": FEATURE_LEVEL,
        "featureColumnsSha256": EXPECTED_FEATURE_COLUMNS_SHA256,
        "scoringVersion": scoring_version,
        "scoringWeights": copy.deepcopy(weights),
        "league": (str(cases[0].get("league")) if cases and
                   cases[0].get("league") is not None else None),
        "quantileGrid": [float(q) for q in QUANTILE_GRID],
        "modelConfig": {
            "raw": copy.deepcopy(
                fold_candidates[fold_order[0]]["raw"].model_config
                if isinstance(fold_candidates[fold_order[0]], dict)
                else fold_candidates[fold_order[0]][0].model_config),
        },
        "calibration": _validate_calibration_block(
            calibration_block
            if calibration_block is not None
            else (fold_candidates[fold_order[0]]["calibrated"].calibration
                  if isinstance(fold_candidates[fold_order[0]], dict)
                  else fold_candidates[fold_order[0]][1].calibration)),
        "drawCount": n,
        "drawProbabilityGrid": "u_i=(i+0.5)/N; deterministic inverse-CDF midpoint grid",
        "drawDtype": np.dtype(draw_dtype).name,
        "scoreEncoding": {
            "unit": "cents",
            "scale": 100,
            "decode": "score = cents / 100.0",
            "rounding": "ROUND_HALF_UP to 0.01 applied before encoding",
            "shortRange": "int16 when all values fit; otherwise int32",
            "actualScoreSentinel": ACTUAL_SCORE_SENTINEL,
            "actualScoreSentinelMeaning": "unplayed or missing verified box score",
            "unavailableDrawSentinel": UNAVAILABLE_DRAW_SENTINEL,
            "unavailableDrawSentinelMeaning": (
                "candidate prediction unavailable/excluded; no fabricated zero "
                "draws; forces int32 encoding"),
            "noFabricatedZeroDraws": True,
            "noRawBoxLines": True,
            "noMinutes": True,
        },
        "interpolation": {
            "tailHandling": "flat clamp at .01/.99 quantiles",
            "negativeScores": "never truncated",
            "tieConvention": "strict greater-than; exact tie loses",
            "calibrationInverseMap": "Q_cal(u)=Q_raw(H^{-1}(u))",
        },
        "predictionOutcomeContractVersion": mpc.CONTRACT_VERSION,
        "predictionStatusCodes": dict(PREDICTION_STATUS_CODES),
        "predictionStatusNames": {
            str(code): name for name, code in PREDICTION_STATUS_CODES.items()
        },
        "fallbackReasonLabels": list(reason_labels),
        "fallbackReasonCodeConvention": (
            "0 means no fallback/unavailable reason; code N>=1 indexes "
            "fallbackReasonLabels[N-1]; status code 3 identifies unavailable/"
            "excluded rows (sentinel draws, NaN quantiles) and code 4 identifies "
            "official_status_zero rows (valid zero draws)"),
        "foldModelMetadata": copy.deepcopy(fold_model_metadata or {}),
        "folds": fold_summaries,
        "caseCount": len(case_ids),
        "playedVerifiedCaseCount": int(played_mask.sum()),
        "distinctOutcomeCount": len(set(outcome_ids)),
        "distinctPlayedOutcomeCount": len({
            outcome for outcome, played in zip(outcome_ids, played_flags) if played}),
        "caseIdsSha256": mr.canonical_sha256(case_ids),
        "outcomeIdsSha256": mr.canonical_sha256(sorted(set(outcome_ids))),
        "rawStatusCounts": dict(raw_status_counts),
        "calibratedStatusCounts": dict(calibrated_status_counts),
        "rawDraws": {
            "array": "rawDrawsCents",
            "quantilesArray": "rawQuantiles",
            "shape": [int(raw_matrix.shape[0]), int(raw_matrix.shape[1])],
        },
        "calibratedDraws": {
            "array": "calibratedDrawsCents",
            "quantilesArray": "calibratedQuantiles",
            "shape": [int(calibrated_matrix.shape[0]), int(calibrated_matrix.shape[1])],
        },
        "quantileArrays": {
            "raw": "rawQuantiles",
            "calibrated": "calibratedQuantiles",
            "rawSemantics": (
                "per-case sorted ascending (monotone rearrangement) raw forest "
                "quantile predictions over quantileGrid; unavailable rows are "
                "NaN and official-status-zero rows are zero"),
            "calibratedSemantics": (
                "per-case sorted ascending Q_cal evaluated on quantileGrid "
                "using Q_cal(u)=Q_raw(H^{-1}(u)); unavailable rows are NaN and "
                "official-status-zero rows are zero"),
            "crossingDiagnosticArray": "rawQuantileCrossingCount",
            "crossingDiagnosticMeaning": (
                "count of descending adjacent pairs in the unsorted raw forest "
                "quantile outputs before monotone rearrangement; 0 for "
                "unavailable/official-status-zero rows"),
        },
        "statusArrays": {
            "raw": "rawPredictionStatusCode",
            "calibrated": "calibratedPredictionStatusCode",
            "rawReason": "rawFallbackReasonCode",
            "calibratedReason": "calibratedFallbackReasonCode",
        },
        "sourceVersions": copy.deepcopy(source_versions or {}),
        "notes": [
            "Development folds 5 and 6 use fold-specific fitted forests; "
            "fold 5 training cutoff 2026-09-30, fold 6 training cutoff 2026-10-28.",
            "Calibration map is fitted on earlier rolling-fold OOF records "
            "(folds 1-4) only and never uses development fold outcomes.",
            "Case IDs are canonical task 1 caseIds; playedVerified uses "
            "verified played outcomes only and never substitutes zero for DNP.",
        ],
    }
    if not payload["sourceVersions"]:
        payload["sourceVersions"] = {
            "candidateVersion": CANDIDATE_VERSION,
            "exportVersion": DEVELOPMENT_EXPORT_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "scoringVersion": scoring_version,
        }
    _assert_json_finite(payload, "development export payload")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    export_calibration_cutoff = None
    if payload["calibration"].get("mode") == CALIBRATION_MODE_PIT:
        export_calibration_cutoff = payload["calibration"].get(
            "calibrationInformationCutoff")
    manifest = mr.save_artifact(
        output_path, payload, candidate_id=CANDIDATE_ID,
        candidate_version=DEVELOPMENT_EXPORT_VERSION,
        training_cutoff="2026-10-28",
        feature_version=mf.FEATURE_VERSION,
        calibration_information_cutoff=export_calibration_cutoff,
        source_versions=copy.deepcopy(payload["sourceVersions"]),
        scoring_version=scoring_version, arrays=arrays)
    readback = mr.load_artifact(output_path, read_only=True)
    summary = {
        "exportVersion": DEVELOPMENT_EXPORT_VERSION,
        "schemaVersion": DEVELOPMENT_EXPORT_SCHEMA,
        "candidateId": CANDIDATE_ID,
        "candidateVersion": CANDIDATE_VERSION,
        "outputPath": str(output_path),
        "manifestSha256": manifest["manifestSha256"],
        "files": copy.deepcopy(manifest["files"]),
        "caseCount": payload["caseCount"],
        "playedVerifiedCaseCount": payload["playedVerifiedCaseCount"],
        "distinctOutcomeCount": payload["distinctOutcomeCount"],
        "distinctPlayedOutcomeCount": payload["distinctPlayedOutcomeCount"],
        "drawCount": n,
        "drawDtype": payload["drawDtype"],
        "caseIdsSha256": payload["caseIdsSha256"],
        "outcomeIdsSha256": payload["outcomeIdsSha256"],
        "rawStatusCounts": payload["rawStatusCounts"],
        "calibratedStatusCounts": payload["calibratedStatusCounts"],
        "folds": fold_summaries,
        "arrayShapes": {key: [int(v) for v in np.asarray(value).shape]
                        for key, value in readback["arrays"].items()},
        "readBackVerified": True,
    }
    return _assert_json_finite(summary, "development export summary")


# ---------------------------------------------------------------------------
# Experimental CLI command helper (called lazily by __main__)
DIRECT_CLI_ACTIONS = frozenset({
    "tune-direct", "calibrate-direct", "fit-direct", "replay-direct",
    "export-dev-draws",
})


def _load_prepared_dataset(path):
    dataset = mf.read_feature_dataset(path)
    return dataset["cases"], dataset["outcomes"], dataset["features"], dataset.get("manifest")


def _write_json_file(path, value):
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _scoring_weights_from_option(value):
    label = "primary" if value is None else str(value)
    if label not in ("primary", "alternate", "minute", "minute_weighted"):
        raise ValueError(
            "--scoring must be primary, alternate, minute or minute_weighted")
    return dict(mr.canonical_league_for_scoring_label(label)["weights"])


def _read_config_json(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("config JSON must be an object")
    config = {}
    if isinstance(payload.get("modelConfig"), dict):
        config.update(payload["modelConfig"])
    if isinstance(payload.get("selectedConfig"), dict):
        selected = payload["selectedConfig"]
        if "maxLeafNodes" in selected:
            config["max_leaf_nodes"] = int(selected["maxLeafNodes"])
        if "minSamplesLeaf" in selected:
            config["min_samples_leaf"] = int(selected["minSamplesLeaf"])
    for key in ("max_leaf_nodes", "min_samples_leaf", "max_iter",
                "learning_rate", "l2_regularization", "random_state"):
        if key in payload:
            config[key] = payload[key]
    return config


def _read_calibration_json(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "calibration" in payload:
        block = payload["calibration"]
    else:
        block = payload
    return _validate_calibration_block(block)


def _artifact_manifest_info(path):
    manifest_path = Path(path) / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "manifestSha256": manifest.get("manifestSha256"),
        "files": manifest.get("files"),
    }


def cli_command(options):
    action = getattr(options, "ml_action", None)
    if action == "tune-direct":
        cases, outcomes, features, _ = _load_prepared_dataset(options.input)
        weights = _scoring_weights_from_option(getattr(options, "scoring", "primary"))
        summary = tune_configurations(
            cases, outcomes, feature_matrix=features,
            scoring_weights=weights)
        if getattr(options, "output", None):
            _write_json_file(options.output, summary)
        return summary
    if action == "calibrate-direct":
        cases, outcomes, features, _ = _load_prepared_dataset(options.input)
        weights = _scoring_weights_from_option(getattr(options, "scoring", "primary"))
        config = (_read_config_json(options.config_json)
                  if getattr(options, "config_json", None) else None)
        oof = build_oof_records(
            cases, outcomes, feature_matrix=features, config=config,
            scoring_weights=weights)
        dates = [record["targetDate"] for record in oof["records"]]
        evaluation_start = str(mf.ROLLING_FOLDS[4]["validationStart"])[:10]
        block = fit_earlier_block_calibration(
            oof["records"], through_date=max(dates),
            evaluation_start_date=evaluation_start,
            fit_metadata={
                "oofVersion": oof["oofVersion"],
                "oofRecordCount": oof["recordCount"],
                "oofDistinctOutcomeCount": oof["distinctOutcomeCount"],
                "oofTargetDateRange": oof["targetDateRange"],
                "oofFolds": [entry["fold"] for entry in oof["folds"]],
                "modelConfig": copy.deepcopy(oof["modelConfig"]),
                "quantileGrid": oof["quantileGrid"],
                "evaluationFolds": list(DEVELOPMENT_FOLDS),
                "evaluationStartDate": evaluation_start,
            })
        payload = {
            "calibration": block,
            "calibrationSummary": calibration_summary(block),
            "oofSummary": oof_summary_without_records(oof),
            "candidateId": CANDIDATE_ID,
            "candidateVersion": CANDIDATE_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "scoringVersion": model_module.scoring_version(weights),
            "scoringWeights": copy.deepcopy(weights),
        }
        _assert_json_finite(payload, "calibration output")
        if getattr(options, "output", None):
            _write_json_file(options.output, payload)
        result = copy.deepcopy(payload)
        result["calibration"] = {
            key: value for key, value in block.items()
            if key != "inversePitKnots"
        }
        result["calibration"]["inversePitKnotsCount"] = len(
            block.get("inversePitKnots") or [])
        return result
    if action == "fit-direct":
        cases, outcomes, features, manifest = _load_prepared_dataset(options.input)
        weights = _scoring_weights_from_option(getattr(options, "scoring", "primary"))
        config = {}
        if getattr(options, "config_json", None):
            config.update(_read_config_json(options.config_json))
        if getattr(options, "max_leaf_nodes", None) is not None:
            config["max_leaf_nodes"] = int(options.max_leaf_nodes)
        if getattr(options, "min_samples_leaf", None) is not None:
            config["min_samples_leaf"] = int(options.min_samples_leaf)
        if getattr(options, "max_iter", None) is not None:
            config["max_iter"] = int(options.max_iter)
        calibration = (_read_calibration_json(options.calibration_json)
                       if getattr(options, "calibration_json", None) else None)
        x_all = _select_feature_matrix(cases, features)
        fold_number = getattr(options, "fold", None)
        if fold_number is not None:
            spec = _fold_spec(fold_number)
            prepared = _prepare_fold_training(
                cases, outcomes, spec, x_all, weights)
            train_indices = prepared["inputCaseIndices"]
            training_cases = [cases[index] for index in train_indices]
            training_outcomes = prepared["trainingOutcomes"]
            default_cutoff = str(spec["trainEnd"])[:10]
        else:
            start, end = mf.SPLIT_TRAINING
            train_indices = [
                index for index, case in enumerate(cases)
                if start <= str(case.get("targetDate", ""))[:10] <= end]
            training_cases = [cases[index] for index in train_indices]
            training_outcomes = {
                case["outcomeId"]: outcomes[case["outcomeId"]]
                for case in training_cases if case.get("outcomeId") in outcomes}
            default_cutoff = end
        cutoff_raw = (options.training_cutoff
                      if getattr(options, "training_cutoff", None)
                      else default_cutoff)
        cutoff = replay.resolve_cutoff(
            cutoff_raw, label="training cutoff")["value"]
        if fold_number is not None:
            training_split = [mf.SPLIT_TRAINING[0], cutoff]
        else:
            training_split = [mf.SPLIT_TRAINING[0], mf.SPLIT_TRAINING[1]]
        source_versions = {
            "datasetVersion": mf.DATASET_VERSION,
            "datasetManifestSha256": (mr.canonical_sha256(manifest)
                                      if manifest is not None else None),
            "fold": int(fold_number) if fold_number is not None else None,
            "trainingSplit": training_split,
            "cliAction": "fit-direct",
        }
        candidate = DirectQuantileCandidate(model_config=config or None,
                                           calibration=calibration)
        fit_summary = candidate.fit(
            training_cases, training_outcomes, scoring_weights=weights,
            feature_columns=mf.FEATURE_COLUMNS, training_cutoff=cutoff,
            feature_matrix=x_all[train_indices],
            source_versions=source_versions)
        if fit_summary.get("emptyFit"):
            raise ValueError(
                "no eligible training rows for direct quantile artifact: "
                + json.dumps(fit_summary["training"].get("excludedCounts", {}),
                             sort_keys=True))
        manifest_written = candidate.save(options.output)
        summary = {
            "artifactPath": str(options.output),
            "manifestSha256": manifest_written["manifestSha256"],
            "files": manifest_written["files"],
            "fit": fit_summary,
        }
        if getattr(options, "output_json", None):
            _write_json_file(options.output_json, summary)
        return summary
    if action == "replay-direct":
        cases, outcomes, _features, _manifest = _load_prepared_dataset(options.input)
        weights = _scoring_weights_from_option(getattr(options, "scoring", "primary"))
        scoring_version = model_module.scoring_version(weights)
        candidate = load_candidate(options.artifact)
        if candidate.scoring_version != scoring_version:
            raise ValueError("artifact scoringVersion does not match --scoring")
        applied_calibration = None
        if getattr(options, "calibration_json", None):
            calibration_block = _read_calibration_json(options.calibration_json)
            candidate = candidate.with_calibration(calibration_block)
            applied_calibration = {
                "mode": calibration_block.get("mode"),
                "method": calibration_block.get("method"),
                "knotsSha256": calibration_block.get("knotsSha256"),
                "evaluationOutcomesUsed": calibration_block.get("evaluationOutcomesUsed"),
                "source": str(options.calibration_json),
            }
        fold_number = getattr(options, "fold", None)
        if fold_number is not None:
            spec = _fold_spec(fold_number)
            eval_start = str(spec["validationStart"])[:10]
            cutoff_res = replay.resolve_cutoff(
                candidate.training_cutoff, label="artifact trainingCutoff")
            if cutoff_res["latestIncludedDate"] >= eval_start:
                raise ValueError(
                    "artifact trainingCutoff is not strictly before fold validation start")
            fold_start = str(spec["validationStart"])[:10]
            fold_end = str(spec["validationEnd"])[:10]
            fold_leagues = {
                str(case.get("league")) for case in cases
                if case.get("league") is not None
                and fold_start <= str(case.get("targetDate", ""))[:10] <= fold_end}
            league = next(iter(fold_leagues)) if len(fold_leagues) == 1 else None
            result = mr.run_replay(
                candidate, cases=cases, outcomes=outcomes, fold=int(fold_number),
                draw_count=int(getattr(options, "draw_count", 320) or 320),
                scoring_weights=weights, fit=False, league=league,
                bootstrap_replicates=int(getattr(options, "bootstrap_replicates", 1000)
                                         or 1000),
                raw_store_dir=None, include_case_lists=False)
        else:
            split = getattr(options, "split", "development") or "development"
            eval_cases = [case for case in cases if case.get("split") == split]
            if eval_cases:
                eval_start = min(str(case["targetDate"])[:10] for case in eval_cases)
                cutoff_res = replay.resolve_cutoff(
                    candidate.training_cutoff, label="artifact trainingCutoff")
                if cutoff_res["latestIncludedDate"] >= eval_start:
                    raise ValueError(
                        "artifact trainingCutoff is not strictly before evaluation start")
                earliest_origin = min(str(case.get("origin"))
                                      for case in eval_cases if case.get("origin"))
                replay.validate_information_cutoff(
                    candidate.training_cutoff, origin=earliest_origin,
                    label="trainingCutoff", context="replay-direct artifact")
            leagues = {str(case.get("league")) for case in eval_cases
                       if case.get("league") is not None}
            league = next(iter(leagues)) if len(leagues) == 1 else None
            result = mr.run_replay(
                candidate, cases=cases, outcomes=outcomes,
                evaluation_split=split, training_split="training",
                draw_count=int(getattr(options, "draw_count", 320) or 320),
                scoring_weights=weights, fit=False, league=league,
                bootstrap_replicates=int(getattr(options, "bootstrap_replicates", 1000)
                                         or 1000),
                raw_store_dir=None, include_case_lists=False)
        if applied_calibration is not None:
            result["appliedCalibration"] = applied_calibration
        _assert_json_finite(result, "replay summary")
        if getattr(options, "output", None):
            _write_json_file(options.output, result)
        return result
    if action == "export-dev-draws":
        cases, outcomes, features, _manifest = _load_prepared_dataset(options.input)
        weights = _scoring_weights_from_option(getattr(options, "scoring", "primary"))
        scoring_version = model_module.scoring_version(weights)
        calibration = _read_calibration_json(options.calibration_json)
        raw5 = load_candidate(options.fold5_raw)
        raw6 = load_candidate(options.fold6_raw)
        for candidate in (raw5, raw6):
            if candidate.scoring_version != scoring_version:
                raise ValueError("artifact scoringVersion does not match --scoring")
        calibrated5 = raw5.with_calibration(calibration)
        calibrated6 = raw6.with_calibration(calibration)
        source_versions = {
            "cliAction": "export-dev-draws",
            "fold5RawArtifact": _artifact_manifest_info(options.fold5_raw),
            "fold6RawArtifact": _artifact_manifest_info(options.fold6_raw),
            "calibrationJsonSha256": mr.canonical_sha256(calibration),
            "featureVersion": mf.FEATURE_VERSION,
            "scoringVersion": scoring_version,
        }
        summary = export_development_score_draws(
            cases, outcomes,
            fold_candidates={
                5: {"raw": raw5, "calibrated": calibrated5},
                6: {"raw": raw6, "calibrated": calibrated6},
            },
            output_dir=options.output,
            draw_count=int(getattr(options, "draw_count", 320) or 320),
            scoring_weights=weights, calibration_block=calibration,
            source_versions=source_versions,
            fold_model_metadata={
                "fold5": {"trainingCutoff": raw5.training_cutoff,
                          "modelConfig": raw5.model_config},
                "fold6": {"trainingCutoff": raw6.training_cutoff,
                          "modelConfig": raw6.model_config},
            })
        if getattr(options, "output_json", None):
            _write_json_file(options.output_json, summary)
        return summary
    raise ValueError(f"unknown ml direct subcommand: {action!r}")
