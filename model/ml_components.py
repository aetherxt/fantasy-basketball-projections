"""Experimental Part II task 7 coherent box-score composer.

This module composes the independent minutes/exposure, shooting and
non-shooting count heads of Part II tasks 4-6 into one coherent played-game
box-score line per shared exposure draw.  It is intentionally *inactive* and
experimental: importing it never changes the default forecast path and every
fixture/mock result produced by the helpers below is labelled
``evidenceKind="fixture_mock"`` until the real task 4-6 heads are integrated.

Contracts owned here
--------------------
* Head adapter contract ``part2-task7-head-adapter-1``:
  - minutes head: method ``expose`` (aliases ``sample_exposure``,
    ``predict_exposure``, ``predict``, ``draw``) receiving ``case``,
    ``draw_count``, ``seed``, ``feature_context`` and optional ``metadata``;
    returns a validated ``shared-exposure-1`` fixture.
  - shooting head: method ``predict_fragment`` (aliases
    ``predict_shooting``, ``draw``, ``predict``) receiving ``case`` and the
    same ``exposure`` plus ``feature_context``; returns aligned arrays for
    ``fgm,fga,fg3m,fg3a,ftm,fta`` (``pts`` is always recomputed from makes).
  - counts head: same calling convention; returns aligned arrays for
    ``oreb,dreb,ast,stl,blk,tov`` (an optional ``reb`` must equal
    ``oreb+dreb`` and is never used to derive either component).
  - current simulator head: method ``predict`` (aliases ``simulate``,
    ``draw_boxes``) receiving ``case`` without exposure; returns coherent
    complete 16-field box lines and optional aligned ``minutesDraws``.
  All heads receive deep copies of the same fixed pregame feature context and
  the exact same shared exposure object.  Missing heads or explicit
  ``ComponentUnavailableError`` are never replaced with fabricated draws:
  ``fallback_mode="exclude"`` raises, ``fallback_mode="empirical_donor"``
  draws complete strictly-earlier donor lines and marks every draw as
  fallback.
* Dependence contract ``part2-task7-dependence-1``: optional Gaussian-copula
  rank reordering of complete shooting blocks, rebound pairs and scalar
  ``ast/stl/blk/tov`` blocks within equal-count sampled-minute strata, using
  either a shrunken PSD correlation matrix from strictly earlier out-of-fold
  residual ranks or donor ranks within role/minutes strata.  Marginals are
  preserved exactly, minutes and discipline are untouched, and insufficient
  coverage reports unavailability and retains the independent-head reference.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from . import ml_composer_evidence as mce
from . import ml_features as mf
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as sl
from . import thresholds as thresholds_module

COMPOSER_VERSION = "part2-task7-components-2"
CANDIDATE_ID = "boosted_components_composer"
CANDIDATE_VERSION = "part2-task7-mock-fixture-2"
HEAD_ADAPTER_CONTRACT = "part2-task7-head-adapter-1"
DEPENDENCE_CONTRACT = "part2-task7-dependence-1"
PREDICTIONS_EXPORT_VERSION = "part2-task7-fixture-predictions-2"

ARMS = ("current_simulator", "independent_heads", "residual_dependence")
ABLATIONS = ("minutes_only", "shooting_only", "non_shooting_only", "combined")
FALLBACK_MODES = ("exclude", "empirical_donor")
DEPENDENCE_MODES = ("oof_residual_rank", "donor_rank")
SHOOTING_FIELDS = ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta")
SHOOTING_REQUIRED = ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta")
COUNT_FIELDS = ("oreb", "dreb", "ast", "stl", "blk", "tov")
DISCIPLINE_FIELDS = ("pf", "tf", "ff")
CORE_ZERO_FIELDS = ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                    "oreb", "dreb", "ast", "stl", "blk", "tov")
BOX_FIELDS = tuple(model_module.COUNTS)
DEPENDENCE_CHANNELS = ("pts", "reb", "ast", "stl", "blk", "tov")
META_KEYS = frozenset({
    "contractVersion", "caseId", "outcomeId", "playerId", "gameId", "origin",
    "scoringVersion", "featureVersion", "scenarioIds", "provenance", "seed",
    "headVersion", "sourceVersion", "metadata", "fallbackFlags", "sourceFlags",
    "coverage", "fallbackMetadata", "predictionOutcome", "delegatedToReleased",
    "forecastBasis", "status", "reason", "outputKind", "modelVersion",
    "sourceVersions", "candidateId", "candidateVersion",
})
EXPERIMENT_NOTE = ("experimental/inactive task 7 composer; fixture/mock evidence "
                   "only until real task 4-6 heads are integrated")


class ComponentUnavailableError(ValueError):
    """A required component or strictly-earlier donor is unavailable."""

    def __init__(self, message, *, code=None):
        super().__init__(message)
        self.code = str(code or message).split(":", 1)[0]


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


def _head_contract_info(result, *, label, draw_count=None):
    """Inspect one head result for unavailable/fallback/delegation evidence.

    Returns a normalized dict ``status`` (``usable``/``fallback``/``excluded``),
    ``reason``, ``delegatedToReleased``, ``fallbackMetadata`` and source/version.
    Heads that return no metadata remain native usable evidence.
    """
    info = {
        "label": str(label),
        "status": mpc.STATUS_USABLE,
        "reason": None,
        "delegatedToReleased": False,
        "fallbackMetadata": None,
        "source": None,
        "version": None,
        "fallbackFlags": None,
    }
    if not isinstance(result, dict):
        return info
    outcome = result.get("predictionOutcome")
    coverage = result.get("coverage")
    fallback_meta = None
    for candidate in (
            result.get("fallbackMetadata"),
            outcome.get("fallbackMetadata") if isinstance(outcome, dict) else None,
            coverage.get("fallback") if isinstance(coverage, dict) else None,
            (result.get("provenance") or {}).get("fallback")
            if isinstance(result.get("provenance"), dict) else None):
        if isinstance(candidate, dict):
            fallback_meta = copy.deepcopy(candidate)
            break
    info["fallbackMetadata"] = fallback_meta
    declared_status = None
    if isinstance(outcome, dict) and outcome.get("status"):
        declared_status = mpc.normalize_status(outcome.get("status"))
        if declared_status is None and str(outcome.get("status")).casefold() == \
                mpc.STATUS_UNAVAILABLE:
            declared_status = mpc.STATUS_EXCLUDED
    if declared_status is None and isinstance(coverage, dict) and coverage.get("status"):
        raw = str(coverage["status"]).strip().casefold()
        declared_status = mpc.normalize_status(raw)
        if declared_status is None and raw in ("unavailable", "not_available"):
            declared_status = mpc.STATUS_EXCLUDED
    if declared_status is None and result.get("status") not in (None, ""):
        raw = str(result["status"]).strip().casefold()
        declared_status = mpc.normalize_status(raw)
        if declared_status is None and raw in ("unavailable", "not_available", "missing"):
            declared_status = mpc.STATUS_EXCLUDED
    if result.get("available") is False or result.get("unavailable") is True:
        declared_status = mpc.STATUS_EXCLUDED
    reason = None
    if isinstance(coverage, dict) and coverage.get("reason") not in (None, ""):
        reason = str(coverage["reason"])
    elif isinstance(outcome, dict) and outcome.get("reason") not in (None, ""):
        reason = str(outcome["reason"])
    elif result.get("reason") not in (None, ""):
        reason = str(result["reason"])
    elif isinstance(fallback_meta, dict) and fallback_meta.get("reason") not in (None, ""):
        reason = str(fallback_meta["reason"])
    elif result.get("forecastBasis") not in (None, ""):
        reason = str(result["forecastBasis"])
    info["reason"] = reason
    delegated = bool(
        result.get("delegatedToReleased") is True
        or (isinstance(coverage, dict) and coverage.get("delegatedToReleased") is True)
        or (isinstance(coverage, dict) and isinstance(coverage.get("fallback"), dict)
            and coverage["fallback"].get("delegatedToReleased") is True)
        or (isinstance(outcome, dict) and outcome.get("delegatedToReleased") is True)
        or (isinstance(fallback_meta, dict)
            and fallback_meta.get("delegatedToReleased") is True))
    info["delegatedToReleased"] = delegated
    flags = result.get("fallbackFlags")
    if isinstance(flags, (list, tuple, np.ndarray)) and (
            draw_count is None or len(flags) == int(draw_count)):
        info["fallbackFlags"] = [bool(item) for item in flags]
    fallback = bool(
        declared_status == mpc.STATUS_FALLBACK
        or result.get("fallback") is True
        or isinstance(fallback_meta, dict)
        or (isinstance(outcome, dict) and outcome.get("fallbackMetadata") is not None)
        or "fallback" in str(result.get("forecastBasis") or "").casefold()
        or delegated
        or (info["fallbackFlags"] is not None and any(info["fallbackFlags"])))
    if declared_status == mpc.STATUS_EXCLUDED:
        info["status"] = mpc.STATUS_EXCLUDED
    elif fallback:
        info["status"] = mpc.STATUS_FALLBACK
        if reason is None:
            info["reason"] = f"{label}_head_fallback"
    if isinstance(fallback_meta, dict):
        info["source"] = fallback_meta.get("source")
        info["version"] = fallback_meta.get("version")
    provenance = result.get("provenance") if isinstance(result.get("provenance"), dict) else {}
    if isinstance(provenance.get("documentedCap"), dict):
        info["documentedCap"] = copy.deepcopy(provenance["documentedCap"])
    if isinstance(provenance.get("capEvidence"), dict):
        info["capEvidence"] = copy.deepcopy(provenance["capEvidence"])
    if provenance.get("capAuthorityStatus") not in (None, ""):
        info["capAuthorityStatus"] = provenance.get("capAuthorityStatus")
    if provenance.get("capEvidenceContractVersion") not in (None, ""):
        info["capEvidenceContractVersion"] = provenance.get(
            "capEvidenceContractVersion")
    info["source"] = (info["source"] or result.get("source")
                      or provenance.get("source") or result.get("candidateId"))
    info["version"] = (info["version"] or result.get("version")
                       or provenance.get("version") or result.get("candidateVersion"))
    return info


# ---------------------------------------------------------------------------
# Deterministic helpers
def _stream_rng(seed, *labels):
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be non-negative")
    text = "|".join([str(seed), *[str(label) for label in labels]])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    ints = [int.from_bytes(digest[i:i + 8], "little") for i in range(0, 32, 8)]
    return np.random.default_rng(np.random.SeedSequence(ints))


def _parse_time(value):
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _day(value):
    return str(value or "")[:10]


def _rng_seed_from(value):
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    return int(hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:15], 16)


# ---------------------------------------------------------------------------
# Pregame feature context (fixed across all heads and never includes outcomes)
CONTEXT_FIELDS = (
    "caseId", "outcomeId", "playerId", "gameId", "origin", "targetDate",
    "league", "featureVersion", "season", "features", "missingness",
    "missingnessFlags", "featureVectorLength", "strata", "knownStatus",
    "coverage", "sourceVersions", "caseWeight",
)


def build_feature_context(case):
    """Return the sanitized fixed pregame context passed to every head."""
    if not isinstance(case, dict):
        raise ValueError("case must be a dict")
    for field in ("caseId", "outcomeId", "playerId", "gameId", "origin",
                  "targetDate", "featureVersion"):
        if case.get(field) in (None, ""):
            raise ValueError(f"case missing required pregame field: {field}")
    mf.validate_feature_case(case, context="feature context")
    features = case.get("features")
    if not isinstance(features, (list, tuple, np.ndarray)):
        raise ValueError("case missing pregame features list")
    features_list = []
    for value in features:
        if value is None:
            features_list.append(None)
            continue
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("case features must be numeric or null") from None
        if not math.isfinite(number):
            raise ValueError("case features must be finite or null")
        features_list.append(number)
    if len(features_list) != len(mf.FEATURE_COLUMNS):
        raise ValueError("case features length does not match featureVersion columns")
    context = {
        "contextVersion": HEAD_ADAPTER_CONTRACT,
        "caseId": str(case["caseId"]),
        "outcomeId": str(case["outcomeId"]),
        "playerId": str(case["playerId"]),
        "gameId": str(case["gameId"]),
        "origin": case["origin"],
        "targetDate": _day(case["targetDate"]),
        "league": case.get("league"),
        "featureVersion": case["featureVersion"],
        "season": case.get("season"),
        "features": features_list,
        "missingness": list(case.get("missingness") or []),
        "missingnessFlags": copy.deepcopy(case.get("missingnessFlags") or {}),
        "featureVectorLength": int(case.get("featureVectorLength") or len(features_list)),
        "strata": copy.deepcopy(case.get("strata") or {}),
        "knownStatus": copy.deepcopy(case.get("knownStatus") or {}),
        "coverage": copy.deepcopy(case.get("coverage") or {}),
        "sourceVersions": copy.deepcopy(case.get("sourceVersions") or {}),
        "caseWeight": float(case.get("caseWeight", 1.0)),
    }
    return context


def feature_context_sha256(context):
    return mr.canonical_sha256(context)


def _sanitize_case(case):
    clean = copy.deepcopy(case)
    for forbidden in ("outcome", "outcomes", "actual", "actualFpts",
                      "targetOutcome", "boxScore", "grading",
                      "gradingByCase", "actualTeam", "actualOpponent",
                      "outcomeTeam", "finalTeam", "teamChanged",
                      "teamMismatch", "opponentMismatch"):
        clean.pop(forbidden, None)
    coverage = clean.get("coverage")
    known_status = clean.get("knownStatus")
    override = bool(isinstance(coverage, dict) and coverage.get("statusOverride"))
    if isinstance(known_status, dict) and known_status.get("override") is True:
        override = True
    if override:
        raise ComponentUnavailableError(
            "official status override is handled outside the played-game simulator",
            code="STATUS_OVERRIDE_OUTSIDE_SIMULATOR")
    return clean


# ---------------------------------------------------------------------------
# Head invocation adapter
_HEAD_PARAM_ALIASES = {
    "case": "case", "case_record": "case", "row": "case",
    "exposure": "exposure", "exposure_fixture": "exposure",
    "exposure_record": "exposure", "exposures": "exposure",
    "feature_context": "feature_context", "context": "feature_context",
    "featureContext": "feature_context", "pregame_context": "feature_context",
    "feature_context_sha256": "feature_context_sha256",
    "contextSha256": "feature_context_sha256",
    "context_sha256": "feature_context_sha256",
    "draw_count": "draw_count", "drawCount": "draw_count",
    "n": "draw_count", "n_draws": "draw_count",
    "seed": "seed", "rng_seed": "seed",
    "scoring_weights": "scoring_weights", "weights": "scoring_weights",
    "metadata": "metadata",
}
_HEAD_CANONICAL_KEYS = ("case", "exposure", "draw_count", "seed",
                        "scoring_weights", "feature_context",
                        "feature_context_sha256", "metadata")


def _resolve_head_method(head, names, *, label):
    if head is None:
        raise ComponentUnavailableError(f"{label} head unavailable", code=f"{label.upper()}_UNAVAILABLE")
    for name in names:
        method = getattr(head, name, None)
        if callable(method):
            return method
    if callable(head):
        return head
    raise ComponentUnavailableError(
        f"{label} head has no callable adapter method ({', '.join(names)})",
        code=f"{label.upper()}_METHOD_MISSING")


def _invoke_head(func, values, *, canonical_keys):
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return func(**{key: copy.deepcopy(values[key]) for key in canonical_keys
                       if key in values})
    kwargs = {}
    positional = []
    bound_keys = set()
    accepts_kwargs = False
    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            accepts_kwargs = True
            continue
        if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
            continue
        canonical = _HEAD_PARAM_ALIASES.get(parameter.name)
        if canonical is None and parameter.name in values:
            canonical = parameter.name
        if canonical is not None and canonical in values:
            value = copy.deepcopy(values[canonical])
            if parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
                positional.append(value)
            else:
                kwargs[parameter.name] = value
            bound_keys.add(canonical)
        elif parameter.default is inspect.Parameter.empty:
            raise ValueError(f"head requires unsupported argument: {parameter.name}")
    if accepts_kwargs:
        for key in canonical_keys:
            if key in values and key not in bound_keys:
                kwargs[key] = copy.deepcopy(values[key])
                bound_keys.add(key)
    return func(*positional, **kwargs)


def _head_source_version(head):
    if head is None:
        return "unavailable"
    for attribute in ("source_version", "sourceVersion", "version", "VERSION",
                      "artifact_version", "artifactVersion"):
        value = getattr(head, attribute, None)
        if value not in (None, ""):
            return str(value)
    return "unspecified"


def _extract_wrapped(result, keys, label):
    if result is None:
        raise ComponentUnavailableError(f"{label} returned no output",
                                        code=f"{label.upper()}_UNAVAILABLE")
    if isinstance(result, dict):
        for key in keys:
            if key in result:
                value = result[key]
                if value is None:
                    raise ComponentUnavailableError(
                        f"{label} returned null {key}",
                        code=f"{label.upper()}_UNAVAILABLE")
                return value
    return result


# ---------------------------------------------------------------------------
# Exposure and fragment validation
def _validate_exposure(exposure, case, draw_count, seed):
    if exposure is None:
        raise ComponentUnavailableError("minutes head returned no exposure",
                                        code="EXPOSURE_UNAVAILABLE")
    if isinstance(exposure, dict) and "exposure" in exposure and \
            "contractVersion" not in exposure:
        exposure = exposure["exposure"]
    expected_identity = {
        "caseId": case["caseId"], "outcomeId": case["outcomeId"],
        "playerId": case["playerId"], "gameId": case["gameId"],
        "origin": case["origin"],
    }
    report = mr.validate_exposure_fixture(
        exposure, expected_identity=expected_identity,
        expected_draw_count=int(draw_count))
    if int(exposure.get("seed", -1)) != int(seed):
        raise ValueError("exposure seed must equal the shared prediction seed")
    report = dict(report)
    report["scenarioIds"] = [str(item) for item in exposure["scenarioIds"]]
    report["gameMinutes"] = [float(x) for x in exposure["gameMinutes"]]
    report["regulationMinutes"] = [float(x) for x in exposure["regulationMinutes"]]
    report["overtimeMinutes"] = [float(x) for x in exposure["overtimeMinutes"]]
    return exposure, report


def _contains_bool(values):
    if isinstance(values, (bool, np.bool_)):
        return True
    if isinstance(values, np.ndarray):
        if values.dtype.kind == "b":
            return True
        if values.dtype.kind == "O":
            return any(isinstance(item, (bool, np.bool_))
                       for item in values.ravel())
        return False
    if isinstance(values, (str, bytes)):
        return False
    try:
        return any(isinstance(item, (bool, np.bool_)) for item in values)
    except TypeError:
        return False


def _integer_array(values, draw_count, label):
    if isinstance(values, (str, bytes)) or not hasattr(values, "__len__"):
        raise ValueError(f"{label} must be a one-dimensional length-N array")
    if _contains_bool(values):
        raise ValueError(f"{label} must contain integers, not booleans")
    arr = np.asarray(values)
    if arr.ndim != 1 or len(arr) != int(draw_count):
        raise ValueError(f"{label} must be a one-dimensional length-N array")
    if arr.dtype.kind == "b" or arr.dtype.kind == "O":
        raise ValueError(f"{label} must contain integers")
    if arr.dtype.kind in "iu":
        out = arr.astype(np.int64)
    elif arr.dtype.kind == "f" and np.all(np.isfinite(arr)) and \
            np.all(arr == np.floor(arr)):
        out = arr.astype(np.int64)
    else:
        raise ValueError(f"{label} must contain integers")
    if np.any(out < 0):
        raise ValueError(f"{label} must be nonnegative")
    return out


def validate_shooting_fragment(fragment, draw_count):
    fragment = _extract_wrapped(fragment, ("shootingDraws", "shooting", "fields"),
                                "shooting")
    if not isinstance(fragment, dict) or not fragment:
        raise ValueError("shooting fragment must be a nonempty mapping")
    payload = {str(key): value for key, value in fragment.items()
               if str(key) not in META_KEYS}
    try:
        resolved = sl.resolve_box_arrays(
            payload, context="shooting fragment", require_complete=False)
    except sl.ScoringLineError as exc:
        raise ValueError(str(exc)) from exc
    if resolved["drawCount"] != int(draw_count):
        raise ValueError("shooting fragment must be a one-dimensional length-N array")
    fields = resolved["fields"]
    for key in fields:
        if key not in SHOOTING_FIELDS:
            raise ValueError(f"unsupported shooting field: {key}")
    missing = [field for field in SHOOTING_REQUIRED if field not in fields]
    if missing:
        raise ValueError(f"shooting fragment missing fields: {missing}")
    if "pts" not in fields:
        points = 2 * fields["fgm"] + fields["fg3m"] + fields["ftm"]
        fields["pts"] = points.astype(np.int64)
    return {field: np.asarray(fields[field], dtype=np.int64)
            for field in SHOOTING_FIELDS}

def validate_counts_fragment(fragment, draw_count):
    fragment = _extract_wrapped(fragment, ("countDraws", "counts", "fields"),
                                "counts")
    if not isinstance(fragment, dict) or not fragment:
        raise ValueError("counts fragment must be a nonempty mapping")
    payload = {str(key): value for key, value in fragment.items()
               if str(key) not in META_KEYS}
    try:
        resolved = sl.resolve_box_arrays(
            payload, context="counts fragment", require_complete=False)
    except sl.ScoringLineError as exc:
        raise ValueError(str(exc)) from exc
    if resolved["drawCount"] != int(draw_count):
        raise ValueError("counts fragment must be a one-dimensional length-N array")
    fields = resolved["fields"]
    for key in fields:
        if key not in (*COUNT_FIELDS, "reb"):
            raise ValueError(f"unsupported counts field: {key}")
    missing = [field for field in COUNT_FIELDS if field not in fields]
    if missing:
        raise ValueError(f"counts fragment missing fields: {missing}")
    return {field: np.asarray(fields[field], dtype=np.int64)
            for field in COUNT_FIELDS}

def validate_current_box_fragment(fragment, draw_count):
    fragment = _extract_wrapped(fragment, ("boxScoreDraws", "draws", "fields"), "current")
    if not isinstance(fragment, dict) or not fragment:
        raise ValueError("current simulator box fragment must be a nonempty mapping")
    payload = {key: value for key, value in fragment.items()
               if str(key) not in META_KEYS}
    resolved = mr.resolve_component_fields(payload)
    if resolved["drawCount"] != int(draw_count):
        raise ValueError("current simulator box draw count mismatch")
    fields = resolved["fields"]
    missing = [field for field in BOX_FIELDS if field not in fields]
    if missing:
        raise ValueError(f"current simulator box missing fields: {missing}")
    return {field: np.asarray(fields[field], dtype=np.int64) for field in BOX_FIELDS}


# ---------------------------------------------------------------------------
# Strictly-earlier historical donor pool
def _donor_value(source, field):
    value = source.get(field)
    if value is None:
        for alias, canonical in model_module.ALIASES.items():
            if canonical == field and source.get(alias) is not None:
                value = source.get(alias)
                break
    return value


def _donor_integer(value):
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number < 0 or int(number) != number:
        return None
    return int(number)


def _build_donor_entry(source, *, target_date, minutes, revision_known_from,
                       starter, discipline_verified, player_id, game_id,
                       donor_id, source_label, league=None,
                       outcome_id=None, season=None, revision_id=None,
                       revision_hash=None, revision_source=None,
                       availability_kind=None, authoritative=None,
                       diagnostic_only=None, evidence_kind=None,
                       scoring_version=None, scoring_weights_sha256=None,
                       discipline_required=None, completion_verified=None,
                       evidence=None, scope=None, source_manifest_sha256=None):
    """Build one donor entry using the central A16a scoring-line validator.

    Core shooting/count fields and optional duplicated derived fields are
    validated through the shared whole-line contract; missing or invalid
    discipline fields stay explicit and are never zero-filled.  Revision
    identity/hash/availability metadata is attached explicitly and never
    fabricated from the current outcome row.
    """
    try:
        minutes_value = sl.validate_minutes_value(
            minutes, label="donor minutes", allow_zero=False)
    except sl.ScoringLineError:
        return None, "nonpositive_or_invalid_minutes"
    supplied = {}
    for field in CORE_ZERO_FIELDS:
        raw = _donor_value(source, field)
        if raw is None:
            return None, f"missing_or_invalid_core:{field}"
        supplied[field] = raw
    # Preserve optional duplicate/derived/alias fields so alias conflicts,
    # two-point inequalities, points/rebound identities and derived-field
    # consistency are all checked centrally instead of trusted.
    for raw_key, raw_value in source.items():
        key = str(raw_key)
        if key in ("min", "minutes") or raw_value is None:
            continue
        if key in DISCIPLINE_FIELDS or key in CORE_ZERO_FIELDS or key == "pts":
            continue
        if key in sl.ALLOWED_SCORING_FIELDS:
            supplied[key] = raw_value
    reported_points = _donor_value(source, "pts")
    if reported_points is not None:
        supplied["pts"] = reported_points
    missing_discipline = []
    for field in DISCIPLINE_FIELDS:
        raw = source.get(field)
        if raw is None:
            missing_discipline.append(field)
            continue
        value = _donor_integer(raw)
        if value is None:
            # Invalid discipline is treated as missing and never zero-filled.
            missing_discipline.append(field)
            continue
        supplied[field] = value
    try:
        validated = sl.validate_scoring_line(
            supplied, require_complete=False, context="donor box line")
        if reported_points is None:
            supplied["pts"] = (2 * int(validated["fgm"])
                               + int(validated["fg3m"])
                               + int(validated["ftm"]))
            validated = sl.validate_scoring_line(
                supplied, require_complete=False, context="donor box line")
    except sl.ScoringLineError as exc:
        code = exc.code or ""
        if code in ("makes_exceed_attempts", "three_point_fields_exceed_totals",
                    "two_point_makes_exceed_attempts"):
            return None, "invalid_shooting_identities"
        if code == "points_identity_failed":
            return None, "invalid_points_identity"
        if code in ("rebound_identity_failed", "fgmi_identity_failed",
                    "ftmi_identity_failed", "derived_field_mismatch",
                    "derived_field_dependency_missing"):
            return None, "invalid_rebound_identity"
        if code == "conflicting_alias_values":
            return None, "conflicting_alias_values"
        if code.startswith("invalid_count:"):
            return None, f"missing_or_invalid_core:{code.split(':', 1)[1]}"
        return None, f"invalid_scoring_line:{code}"
    line = {field: int(validated[field]) for field in BOX_FIELDS
            if field in validated}
    availability = mce.classify_availability(revision_known_from)
    resolved_availability_kind = (
        str(availability_kind) if availability_kind not in (None, "")
        else availability["availabilityKind"])
    entry = {
        "donorId": str(donor_id),
        "playerId": str(player_id) if player_id is not None else None,
        "gameId": str(game_id) if game_id is not None else None,
        "targetDate": _day(target_date),
        "revisionKnownFrom": revision_known_from,
        "revisionAvailableAt": (availability.get("availableAt")
                                if resolved_availability_kind ==
                                "exact_timestamp" else None),
        "availabilityKind": resolved_availability_kind,
        "strictEarlierEligible": bool(
            resolved_availability_kind == "exact_timestamp"),
        "minutes": minutes_value,
        "line": line,
        "lineSha256": mce.canonical_sha256(line),
        "starter": starter if isinstance(starter, bool) else None,
        "disciplineVerified": bool(discipline_verified),
        "disciplineMissingFields": sorted(missing_discipline),
        "coreComplete": True,
        "disciplineComplete": not missing_discipline,
        "source": str(source_label),
        "league": league,
        "outcomeId": (str(outcome_id) if outcome_id not in (None, "")
                      else None),
        "revisionId": (str(revision_id) if revision_id not in (None, "")
                       else None),
        "revisionHash": (str(revision_hash) if revision_hash not in (None, "")
                         else None),
        "revisionSource": (str(revision_source)
                           if revision_source not in (None, "") else None),
        "season": season,
        "scope": copy.deepcopy(scope) if isinstance(scope, dict) else None,
        "sourceManifestSha256": source_manifest_sha256,
        "disciplineRequired": discipline_required,
    }
    if authoritative is not None:
        entry["authoritative"] = bool(authoritative)
    if diagnostic_only is not None:
        entry["diagnosticOnly"] = bool(diagnostic_only)
    if evidence_kind is not None:
        entry["evidenceKind"] = str(evidence_kind)
    if scoring_version not in (None, ""):
        entry["scoringVersion"] = str(scoring_version)
    if scoring_weights_sha256 not in (None, ""):
        entry["scoringWeightsSha256"] = str(scoring_weights_sha256)
    if completion_verified is not None:
        entry["completionVerified"] = bool(completion_verified)
    if isinstance(evidence, dict):
        entry["evidence"] = copy.deepcopy(evidence)
    return entry, None

def donor_pool_from_outcomes(outcomes, *, league=None, scoring_weights=None,
                             require_authoritative=False, revision_store=None,
                             retained_source=None, cutoff=None, scope=None,
                             expected_scoring_version=None,
                             expected_model_version=None,
                             completion_check=None,
                             evidence_kind=None, report=None,
                             store=None, outcome_store=None,
                             source_verifier=None, donor_verifier=None,
                             verifier=None):
    """Build strictly-datable donors from played outcome records.

    Only played verified outcomes with positive minutes and complete core
    shooting/count fields are eligible.  Missing discipline fields are kept
    explicit (never zero-filled).  When ``scoring_weights`` is supplied, shared
    A17a evidence classification is attached to every donor and, with
    ``require_authoritative=True``, provisional unverified-discipline and
    unknown/corrupt outcomes are excluded from authoritative donor pools while
    remaining available to explicitly diagnostic callers.

    C23a authoritative mode additionally requires an exact observation
    timestamp (date-only/unknown availability is diagnostic only), explicit
    revision identity/hash, completion evidence, matching scoring/model/scope
    identity, and a real (non-fixture) source.  When ``revision_store`` /
    ``retained_source`` and ``cutoff`` are supplied, the actual earlier revision
    known at the cutoff is resolved instead of trusting the latest corrected
    body in ``outcomes``.  D23: strict authority additionally requires that the
    retained revision source is independently verified by a trusted
    ``source_verifier`` with a reviewable per-entry binding (or carries an
    external verification disposition); a caller-only raw outcomes map is
    diagnostic only and can never supply strict authority.
    """
    from . import grading_evidence
    from . import ml_features as mf
    if retained_source is not None and revision_store is None:
        revision_store = retained_source
    if revision_store is None:
        revision_store = store or outcome_store
    outcomes_is_source = bool(
        outcomes is not None and not isinstance(outcomes, (dict, list, tuple))
        and (hasattr(outcomes, "resolve_as_of")
             or hasattr(outcomes, "all_revisions")
             or hasattr(outcomes, "execute")))
    if outcomes_is_source:
        store, skeleton = mce.outcome_store_skeleton(outcomes)
        if store is not None:
            revision_store = revision_store or store
        raw_items = [(oid, row) for oid, row in skeleton.items()]
    elif isinstance(outcomes, dict):
        raw_items = [(str(key), value) for key, value in outcomes.items()]
    else:
        raw_items = [(None, value) for value in (outcomes or ())]
    source_input = retained_source if retained_source is not None else (
        revision_store if revision_store is not None else (
            outcomes if outcomes_is_source else None))
    donors = []
    exclusion_counts = Counter()
    fixture_markers = set()
    blockers = []
    scoring_info = None
    scoring_error = None
    if scoring_weights is not None:
        try:
            scoring_info = mce.scoring_config_metadata(scoring_weights)
        except mce.ComposerEvidenceError as error:
            scoring_error = error.code
            blockers.append(error.code)
    elif require_authoritative:
        scoring_error = "missing_scoring_config"
        blockers.append(scoring_error)
    cutoff_info = None
    cutoff_error = None
    if cutoff not in (None, ""):
        try:
            cutoff_info = mce.resolve_evidence_cutoff(
                cutoff, label="donor pool fit cutoff",
                require_exact=False)
        except mce.ComposerEvidenceError as error:
            cutoff_error = error.code
            blockers.append(cutoff_error)
    effective_cutoff_value = None
    if cutoff_info is not None:
        effective_cutoff_value = (
            cutoff_info.get("latestAllowedAvailability")
            if cutoff_info.get("dateOnly") else cutoff_info.get("value"))
    elif require_authoritative and revision_store is not None:
        cutoff_error = "missing_donor_fit_cutoff"
        blockers.append(cutoff_error)
    if require_authoritative and evidence_kind not in (None, "") and \
            mce.normalize_evidence_kind(evidence_kind) != "real":
        blockers.append("non_real_evidence_kind_requested")
        exclusion_counts["non_real_evidence_kind_requested"] += 1
        raw_items = []
    resolved_scope = copy.deepcopy(scope) if isinstance(scope, dict) else {}
    if league not in (None, "") and not (resolved_scope.get("leagueId")
                                         or resolved_scope.get("league")):
        resolved_scope["leagueId"] = str(league)
    source_verification_info = None
    independent_source_verified = False
    resolution_cache = {}
    if require_authoritative:
        verification_records = {}
        if source_input is not None and cutoff_error is None:
            pre_store, _pre_error = mce._resolve_retained_source_store(
                source_input)
            if pre_store is not None:
                for key, outcome in raw_items:
                    if not isinstance(outcome, dict):
                        continue
                    candidate_oid = outcome.get("outcomeId")
                    if candidate_oid in (None, "") and key is not None and \
                            not str(key).isdigit():
                        candidate_oid = str(key)
                    identity = mce._parse_canonical_outcome_identity(
                        candidate_oid, target_date=outcome.get("targetDate"),
                        game_id=outcome.get("gameId"),
                        player_id=outcome.get("playerId"))
                    if not (identity["targetDate"] and identity["gameId"]
                            and identity["playerId"]):
                        continue
                    cache_key = (identity["targetDate"], identity["gameId"],
                                 identity["playerId"])
                    if cache_key not in resolution_cache:
                        resolution_cache[cache_key] = (
                            mce.resolve_outcome_from_revision_store(
                                pre_store,
                                {"gameId": identity["gameId"],
                                 "playerId": identity["playerId"],
                                 "targetDate": identity["targetDate"]},
                                cutoff=effective_cutoff_value,
                                league=(resolved_scope.get("leagueId")
                                        or resolved_scope.get("league")
                                        or league),
                                season=resolved_scope.get("season"),
                                require_authoritative=True))
                    resolved_outcome, resolution = resolution_cache[cache_key]
                    record = mce.donor_source_record(
                        identity["canonicalOutcomeId"] or identity["outcomeId"],
                        resolved_outcome, identity=identity,
                        resolution=resolution)
                    if record is not None:
                        verification_records[str(record["outcomeId"])] = record
        source_verification_info = mce.verify_donor_revision_source(
            retained_source=source_input,
            verifier=verifier, source_verifier=source_verifier,
            donor_verifier=donor_verifier,
            entries=list(verification_records.values()),
            resolved_entries=verification_records,
            cutoff=effective_cutoff_value,
            scope=resolved_scope or None,
            scoring_info=scoring_info,
            require_authoritative=True)
        independent_source_verified = bool(
            source_verification_info["verified"] and cutoff_error is None)
        if not independent_source_verified:
            for blocker in list(
                    source_verification_info.get("blockers") or []):
                if blocker not in blockers:
                    blockers.append(blocker)
    for key, outcome in raw_items:
        if not isinstance(outcome, dict):
            exclusion_counts["outcome_not_a_mapping"] += 1
            continue
        outcome_id = None
        if outcome.get("outcomeId") not in (None, ""):
            outcome_id = str(outcome.get("outcomeId"))
        elif key is not None and not str(key).isdigit():
            outcome_id = str(key)
        elif outcome.get("targetDate") and outcome.get("gameId") and \
                outcome.get("playerId"):
            try:
                outcome_id = mf.outcome_id(
                    _day(outcome.get("targetDate")), outcome.get("gameId"),
                    outcome.get("playerId"))
            except Exception:
                outcome_id = None
        markers = mce.collect_fixture_markers(outcome, root_label="outcome")
        fixture_markers.update(markers)
        if require_authoritative:
            if markers:
                exclusion_counts["fixture_marker_rejected"] += 1
                continue
            if scoring_info is None:
                exclusion_counts["invalid_or_missing_scoring_config"] += 1
                continue
            if cutoff_error:
                exclusion_counts[cutoff_error] += 1
                continue
            candidate_oid = outcome.get("outcomeId")
            if candidate_oid in (None, "") and key is not None and \
                    not str(key).isdigit():
                candidate_oid = str(key)
            canonical_identity = mce._parse_canonical_outcome_identity(
                candidate_oid, target_date=outcome.get("targetDate"),
                game_id=outcome.get("gameId"),
                player_id=outcome.get("playerId"))
            if canonical_identity["outcomeId"] and \
                    canonical_identity["canonicalOutcomeId"] and \
                    canonical_identity["outcomeId"] != \
                    canonical_identity["canonicalOutcomeId"]:
                exclusion_counts["outcome_identity_mismatch"] += 1
                continue
            if not independent_source_verified:
                verification_blockers = list(
                    (source_verification_info or {}).get("blockers") or [])
                reason = (str(verification_blockers[0]).split(":", 1)[0]
                          if verification_blockers
                          else "independent_source_verification_failed")
                exclusion_counts[reason] += 1
                continue
            if source_input is None:
                exclusion_counts["missing_independent_donor_source"] += 1
                continue
            declared_scoring = outcome.get("scoringVersion")
            expected_version_value = (
                expected_scoring_version
                or (scoring_info or {}).get("scoringVersion"))
            if declared_scoring not in (None, "") and \
                    expected_version_value and \
                    str(declared_scoring) != str(expected_version_value):
                exclusion_counts["scoring_version_mismatch"] += 1
                continue
            declared_model = outcome.get("modelVersion")
            if declared_model not in (None, "") and \
                    expected_model_version not in (None, "") and \
                    str(declared_model) != str(expected_model_version):
                exclusion_counts["model_version_mismatch"] += 1
                continue
            scope_league = (resolved_scope.get("leagueId")
                            or resolved_scope.get("league"))
            if outcome.get("league") not in (None, "") and scope_league and \
                    str(outcome.get("league")) != str(scope_league):
                exclusion_counts["scope_league_mismatch"] += 1
                continue
            if outcome.get("season") not in (None, "") and \
                    resolved_scope.get("season") not in (None, "") and \
                    str(outcome.get("season")) != str(
                        resolved_scope.get("season")):
                exclusion_counts["scope_season_mismatch"] += 1
                continue
            resolved_outcome = None
            resolution_meta = {}
            cache_key = (str(canonical_identity["targetDate"] or ""),
                         str(canonical_identity["gameId"] or ""),
                         str(canonical_identity["playerId"] or ""))
            if all(cache_key) and cache_key in resolution_cache:
                resolved_outcome, resolution_meta = resolution_cache[cache_key]
            elif all(cache_key):
                resolved_outcome, resolution_meta = (
                    mce.resolve_outcome_from_revision_store(
                        source_input,
                        {"gameId": cache_key[1],
                         "playerId": cache_key[2],
                         "targetDate": cache_key[0]},
                        cutoff=effective_cutoff_value,
                        league=(resolved_scope.get("leagueId")
                                or resolved_scope.get("league") or league),
                        season=resolved_scope.get("season"),
                        require_authoritative=True))
                resolution_cache[cache_key] = (resolved_outcome,
                                               resolution_meta)
            if resolved_outcome is None:
                reason = "revision_store_" + str(
                    resolution_meta.get("reason") or "unavailable")
                exclusion_counts[reason] += 1
                continue
            resolved_oid = resolved_outcome.get("outcomeId")
            if resolved_oid not in (None, "") and \
                    canonical_identity["canonicalOutcomeId"] and \
                    str(resolved_oid) != str(
                        canonical_identity["canonicalOutcomeId"]):
                exclusion_counts["outcome_identity_mismatch"] += 1
                continue
            resolved_outcome = dict(resolved_outcome)
            if resolved_outcome.get("outcomeId") in (None, ""):
                canonical_outcome_id = (
                    canonical_identity["canonicalOutcomeId"] or outcome_id)
                if canonical_outcome_id is None:
                    exclusion_counts["missing_outcome_identity"] += 1
                    continue
                resolved_outcome["outcomeId"] = canonical_outcome_id
            valid, reasons, meta = mce.validate_authoritative_outcome(
                resolved_outcome, scoring_info=scoring_info,
                cutoff=effective_cutoff_value,
                expected_scoring_version=expected_scoring_version,
                expected_model_version=expected_model_version,
                expected_scope=resolved_scope or None,
                league=league, completion_check=completion_check)
            if not valid:
                exclusion_counts[
                    "authoritative_donor_rejected:"
                    + "|".join(reasons)] += 1
                continue
            revision = meta["revision"]
            availability = meta["availability"]
            known_canonical = availability["canonical"]
            if resolution_meta.get("revisionKnownFrom"):
                try:
                    known_canonical = replay.canonical_timestamp(
                        resolution_meta["revisionKnownFrom"],
                        label="resolved revision availability")
                except (TypeError, ValueError):
                    exclusion_counts["invalid_resolved_revision_availability"] += 1
                    continue
            target_day = _day(resolved_outcome.get("targetDate"))
            if not target_day:
                exclusion_counts["missing_target_date"] += 1
                continue
            minutes = resolved_outcome.get("minutes")
            box = resolved_outcome.get("boxScore")
            if not isinstance(box, dict) or minutes is None or \
                    not resolved_outcome.get("playedVerified"):
                exclusion_counts["missing_played_box_or_minutes"] += 1
                continue
            revision_id = (resolution_meta.get("revisionId")
                           or revision.get("revisionId"))
            revision_hash = (resolution_meta.get("revisionHash")
                             or revision.get("revisionHash"))
            revision_source = (resolution_meta.get("revisionSource")
                               or revision.get("revisionSource"))
            donor_outcome_id = (
                resolved_outcome.get("outcomeId")
                or canonical_identity["canonicalOutcomeId"] or outcome_id)
            entry, reason = _build_donor_entry(
                box, target_date=target_day, minutes=minutes,
                revision_known_from=known_canonical,
                starter=resolved_outcome.get("starter"),
                discipline_verified=(
                    resolved_outcome.get("disciplineVerified") is True),
                player_id=resolved_outcome.get("playerId"),
                game_id=resolved_outcome.get("gameId"),
                donor_id="outcome:" + str(donor_outcome_id),
                source_label="played_outcome_revision_store",
                league=(resolved_outcome.get("league")
                        or resolved_scope.get("leagueId")
                        or resolved_scope.get("league") or league),
                outcome_id=donor_outcome_id, season=(
                    resolved_outcome.get("season")
                    or resolved_scope.get("season")
                    or mf.season_for_date(target_day)),
                revision_id=revision_id, revision_hash=revision_hash,
                revision_source=revision_source,
                availability_kind="exact_timestamp",
                authoritative=True, diagnostic_only=False,
                evidence_kind="real",
                scoring_version=scoring_info["scoringVersion"],
                scoring_weights_sha256=scoring_info["scoringWeightsSha256"],
                discipline_required=scoring_info["disciplineRequired"],
                completion_verified=meta.get("completionVerified"),
                evidence=meta.get("evidenceSummary"),
                scope=resolved_scope or None)
            if entry is None:
                exclusion_counts[reason or "invalid_donor_line"] += 1
                continue
            entry["resolutionSource"] = str(
                resolution_meta.get("resolutionSource")
                or "frozen_outcome_revision_store_as_of_cutoff")
            if resolution_meta.get("selectedRevision"):
                entry["selectedRevision"] = copy.deepcopy(
                    resolution_meta["selectedRevision"])
            entry["laterCorrectionExcluded"] = bool(
                resolution_meta.get("laterCorrectionExcluded"))
            entry["sourceVerified"] = True
            entry["sourceVerificationContractVersion"] = (
                mce.DONOR_SOURCE_VERIFICATION_CONTRACT_VERSION)
            entry["sourceDigest"] = (
                (source_verification_info or {}).get("sourceDigest"))
            obs_id = resolved_outcome.get("sourceObservationId")
            if obs_id in (None, "") and isinstance(
                    resolved_outcome.get("revisionProvenance"), dict):
                obs_id = resolved_outcome["revisionProvenance"].get(
                    "sourceObservationId")
            if obs_id not in (None, ""):
                entry["sourceObservationId"] = str(obs_id)
            donors.append(entry)
            continue
        # Diagnostic/default path preserves legacy donor construction while
        # explicitly marking date-only/unknown/fixture observations.
        if not outcome.get("playedVerified"):
            continue
        minutes = outcome.get("minutes")
        box = outcome.get("boxScore")
        if not isinstance(box, dict) or minutes is None:
            continue
        if revision_store is not None:
            if cutoff_error or cutoff_info is None:
                exclusion_counts["missing_or_invalid_diagnostic_cutoff"] += 1
                continue
            resolved_outcome, resolution_meta = (
                mce.resolve_outcome_from_revision_store(
                    revision_store, outcome, cutoff=effective_cutoff_value,
                    league=(resolved_scope.get("leagueId")
                            or resolved_scope.get("league") or league),
                    season=resolved_scope.get("season"),
                    require_authoritative=False))
            if resolved_outcome is None:
                exclusion_counts["diagnostic_revision_store_unavailable"] += 1
                continue
            outcome = resolved_outcome
            minutes = outcome.get("minutes")
            box = outcome.get("boxScore")
            if not isinstance(box, dict) or minutes is None:
                continue
            markers = mce.collect_fixture_markers(outcome, root_label="outcome")
            fixture_markers.update(markers)
        evidence = None
        classification = None
        if scoring_weights is not None:
            try:
                classification = mf.outcome_evidence(
                    outcome, scoring_weights)
                evidence = grading_evidence.evidence_summary(classification)
            except Exception:
                evidence = None
        target_day = _day(outcome.get("targetDate"))
        if not target_day:
            continue
        revision = mce.extract_revision_metadata(outcome)
        known = revision.get("knownRaw")
        if known in (None, ""):
            known = (outcome.get("revisionKnownFrom")
                     or outcome.get("knownFrom")
                     or outcome.get("availableFrom"))
        availability = mce.classify_availability(known)
        grading_final = outcome.get("gradingFinal")
        grading_source = (grading_final.get("source")
                          if isinstance(grading_final, dict) else None)
        is_fixture = bool(markers or any(
            mce.is_fixture_or_diagnostic_kind(value)
            for value in (outcome.get("evidenceKind"), outcome.get("source"),
                          grading_source) if value not in (None, "")))
        entry, _reason = _build_donor_entry(
            box, target_date=target_day, minutes=minutes,
            revision_known_from=known, starter=outcome.get("starter"),
            discipline_verified=outcome.get("disciplineVerified") is True,
            player_id=outcome.get("playerId"), game_id=outcome.get("gameId"),
            donor_id=("outcome:" + str(outcome_id or outcome.get("outcomeId")
                                       or mf.outcome_id(
                                           target_day, outcome.get("gameId"),
                                           outcome.get("playerId")))),
            source_label="played_outcome",
            league=outcome.get("league", league),
            outcome_id=(outcome_id or outcome.get("outcomeId")),
            season=(outcome.get("season") or resolved_scope.get("season")
                    or mf.season_for_date(target_day)),
            revision_id=revision.get("revisionId"),
            revision_hash=revision.get("revisionHash"),
            revision_source=revision.get("revisionSource"),
            availability_kind=availability["availabilityKind"],
            evidence_kind=(evidence_kind
                           or ("diagnostic_fixture" if is_fixture
                               else (outcome.get("evidenceKind")
                                     or "unspecified"))),
            scoring_version=(scoring_info or {}).get("scoringVersion"),
            scoring_weights_sha256=(scoring_info or {}).get(
                "scoringWeightsSha256"),
            discipline_required=(scoring_info or {}).get(
                "disciplineRequired"),
            completion_verified=mce.completion_evidence_ok(
                outcome, completion_check=completion_check)[0],
            evidence=evidence, scope=resolved_scope or None)
        if entry is not None:
            if is_fixture or outcome.get("diagnosticOnly") is True or \
                    outcome.get("authoritative") is False:
                entry["authoritative"] = False
                entry["diagnosticOnly"] = True
            elif scoring_info is not None and classification is not None:
                authority = bool(
                    grading_evidence.is_authoritative_played(classification))
                if availability["availabilityKind"] != "exact_timestamp":
                    authority = False
                entry["authoritative"] = authority
                entry["diagnosticOnly"] = not authority
            elif availability["availabilityKind"] != "exact_timestamp":
                # Date-only/unknown availability can never claim strict
                # earlier authority even when no scoring config was supplied.
                entry["authoritative"] = False
                entry["diagnosticOnly"] = True
            if revision_store is not None and \
                    resolution_meta.get("resolutionSource") not in (None, ""):
                entry["resolutionSource"] = str(
                    resolution_meta["resolutionSource"])
            donors.append(entry)
    donors.sort(key=lambda item: (item["targetDate"], str(item["gameId"]),
                                  str(item["playerId"]), item["donorId"]))
    if isinstance(report, dict):
        authoritative = bool(
            require_authoritative and independent_source_verified and donors
            and all(bool(item.get("authoritative"))
                    and not bool(item.get("diagnosticOnly"))
                    and item.get("sourceVerified") is True
                    for item in donors))
        max_availability = None
        for donor in donors:
            known = donor.get("revisionKnownFrom")
            if donor.get("availabilityKind") == "exact_timestamp" and known:
                try:
                    canonical = replay.canonical_timestamp(
                        known, label="donor availability")
                except (TypeError, ValueError):
                    continue
                if max_availability is None or canonical > max_availability:
                    max_availability = canonical
        if require_authoritative and not authoritative:
            if not donors:
                blockers.append("no_authoritative_donor_rows")
            if exclusion_counts:
                blockers.extend(
                    f"donor_excluded:{reason}"
                    for reason in sorted(exclusion_counts)[:32])
            if source_verification_info:
                blockers.extend(
                    list(source_verification_info.get("blockers") or []))
        report.update({
            "contractVersion": mce.COMPOSER_EVIDENCE_CONTRACT_VERSION,
            "requireAuthoritativeRequested": bool(require_authoritative),
            "donorCount": len(donors),
            "authoritative": authoritative,
            "diagnosticOnly": not authoritative,
            "sourceVerification": mce.compact_source_verification(
                (source_verification_info or {}).get("verification")),
            "sourceVerificationContractVersion":
                mce.DONOR_SOURCE_VERIFICATION_CONTRACT_VERSION,
            "independentSourceVerified": bool(independent_source_verified),
            "retainedSourceDigest": (
                (source_verification_info or {}).get("sourceDigest")),
            "resolutionSource": (
                "independently_verified_retained_revision_source"
                if independent_source_verified
                else "unverified_outcomes_diagnostic_only"),
            "evidenceKind": (
                "real" if authoritative else (
                    str(evidence_kind) if evidence_kind not in (None, "")
                    else ("synthetic_fixture" if fixture_markers
                          else "unspecified"))),
            "syntheticOnly": bool(fixture_markers),
            "notRealEvidence": bool(fixture_markers),
            "fixtureMarkers": sorted(fixture_markers),
            "exclusionCounts": dict(sorted(exclusion_counts.items())),
            "blockers": sorted(set(blockers)),
            "scoringConfig": (
                {"scoringVersion": scoring_info["scoringVersion"],
                 "scoringWeightsSha256": scoring_info["scoringWeightsSha256"],
                 "disciplineRequired": scoring_info["disciplineRequired"]}
                if scoring_info else None),
            "fitInformationCutoff": effective_cutoff_value,
            "fitInformationCutoffBoundary": (
                cutoff_info["boundary"] if cutoff_info else None),
            "fitInformationCutoffDateOnly": False,
            "sourceFitCutoffDateOnly": bool(
                cutoff_info and cutoff_info.get("dateOnly")),
            "sourceFitCutoffRaw": (
                cutoff_info.get("value") if cutoff_info else None),
            "maxInputAvailability": max_availability,
            "scope": resolved_scope or None,
        })
    return donors


def donor_pool_from_fixture_package(package):
    """Build donors from the frozen shared fixture package appearances."""
    donors = []
    for row in package.get("appearances") or ():
        if str(row.get("status", "")).casefold() != "played":
            continue
        minutes = row.get("min")
        try:
            if minutes is None or float(minutes) <= 0:
                continue
        except (TypeError, ValueError):
            continue
        known = row.get("known_from") or row.get("knownFrom") or row.get("_known_from")
        availability = mce.classify_availability(known)
        entry, _reason = _build_donor_entry(
            row, target_date=row.get("date"), minutes=minutes,
            revision_known_from=known, starter=row.get("starter"),
            discipline_verified=row.get("disciplineVerified") is True,
            player_id=row.get("player"), game_id=row.get("game"),
            donor_id=("fixture:%s:%s:%s:%s" % (
                row.get("date"), row.get("game"), row.get("player"), known or "")),
            source_label="fixture_appearance",
            outcome_id=mf.outcome_id(
                _day(row.get("date")), row.get("game"), row.get("player")),
            availability_kind=availability["availabilityKind"],
            authoritative=False, diagnostic_only=True,
            evidence_kind="fixture")
        if entry is not None:
            donors.append(entry)
    donors.sort(key=lambda item: (item["targetDate"], str(item["gameId"]),
                                  str(item["playerId"]), item["donorId"]))
    return donors


def donor_available(donor, case, *, require_authoritative=False):
    """Strict availability guard: known strictly before origin and earlier target.

    Exact observation timestamps must be strictly before ``case.origin``
    (same-origin equality is rejected).  Missing/date-only availability is
    diagnostic-only and never satisfies ``require_authoritative=True``.
    """
    target_day = _day(case.get("targetDate"))
    donor_day = _day(donor.get("targetDate"))
    if not target_day or not donor_day or donor_day >= target_day:
        return False
    origin = case.get("origin")
    if not origin:
        return False
    known = donor.get("revisionKnownFrom")
    if known in (None, ""):
        known = donor.get("knownFrom")
    availability_kind = donor.get("availabilityKind")
    availability = mce.classify_availability(known)
    if availability_kind in (None, "") and donor.get("strictEarlierEligible") is not None:
        availability_kind = ("exact_timestamp"
                             if donor.get("strictEarlierEligible")
                             else availability["availabilityKind"])
    if availability["availabilityKind"] == "exact_timestamp" or \
            availability_kind == "exact_timestamp":
        canonical = availability.get("canonical")
        if not canonical and known not in (None, ""):
            try:
                canonical = replay.canonical_timestamp(known, label="donor availability")
            except (TypeError, ValueError):
                return False
        if not canonical:
            return False
        try:
            if not (_parse_time(canonical) < _parse_time(origin)):
                return False
        except (TypeError, ValueError):
            return False
    else:
        if require_authoritative:
            return False
        # Legacy diagnostic date fallback: donor target day strictly before
        # origin day.  Never represented as strict-earlier authority.
        origin_day = _day(origin)
        if not (origin_day and donor_day < origin_day):
            return False
    if require_authoritative:
        if donor.get("authoritative") is not True or \
                donor.get("diagnosticOnly") is True:
            return False
        if donor.get("sourceVerified") is not True:
            return False
        if donor.get("evidenceKind") not in (None, "") and \
                mce.normalize_evidence_kind(donor.get("evidenceKind")) != "real":
            return False
        if donor.get("strictEarlierEligible") is False:
            return False
        if not donor.get("revisionId") or not donor.get("revisionHash"):
            return False
    return True


def eligible_donors(donors, case, *, require_authoritative=None):
    # Integration fast path: large read-only donor pools may expose an
    # indexed eligibility provider returning a list-like donor view.  Plain
    # lists (and all fixture pools) retain the original scan exactly.
    provider = getattr(donors, "eligible_for", None)
    if callable(provider):
        return provider(case)
    strict = bool(
        getattr(donors, "require_authoritative", False)
        if require_authoritative is None else require_authoritative)
    selected = []
    for donor in donors or ():
        if donor.get("coreComplete") and donor_available(
                donor, case, require_authoritative=strict):
            selected.append(donor)
    return selected


def _case_role_target(case):
    bucket = str(((case.get("strata") or {}).get("roleBucket")) or "").casefold()
    if bucket in {"starter", "starters", "start", "starting"}:
        return True
    if bucket in {"bench", "backup", "reserve", "bench_mid"}:
        return False
    return None


def _donor_role_weight(donor, target_role):
    if target_role is None:
        return 1.0
    starter = donor.get("starter")
    if starter is None:
        return 0.5
    return 1.0 if starter is target_role else 0.2


def _donor_minutes_weight(donor, minutes):
    return max(1e-6, math.exp(-abs(float(donor["minutes"]) - float(minutes)) / 6.0))


def _donor_probabilities(donors, minutes, target_role):
    weights = np.asarray([
        _donor_role_weight(donor, target_role) * _donor_minutes_weight(donor, minutes)
        for donor in donors
    ], dtype=float)
    total = float(weights.sum())
    if not math.isfinite(total) or total <= 0:
        return np.full(len(donors), 1.0 / len(donors))
    return weights / total


def _sample_donors(donors, minutes_array, case, rng, *, subset_mask=None):
    # Integration fast path for large indexed real donor views; the original
    # per-donor probability scan below is used for every fixture/plain pool.
    if subset_mask is None:
        sampler = getattr(donors, "sample_donors", None)
        if callable(sampler):
            return sampler(minutes_array, case, rng)
    if subset_mask is None:
        pool = list(donors)
    else:
        pool = [donor for donor, keep in zip(donors, subset_mask) if keep]
    if not pool:
        raise ComponentUnavailableError("no eligible historical donors",
                                        code="NO_ELIGIBLE_DONORS")
    target_role = _case_role_target(case)
    selected = []
    for minutes in minutes_array:
        probabilities = _donor_probabilities(pool, minutes, target_role)
        index = int(np.searchsorted(np.cumsum(probabilities),
                                    float(rng.random()), side="right"))
        selected.append(pool[min(index, len(pool) - 1)])
    return selected


def _donor_discipline(eligible, primary, minutes_array, case, rng):
    """Select discipline fields from matched donors without zero-filling gaps."""
    complete_counter = getattr(eligible, "complete_discipline_count", None)
    if callable(complete_counter):
        # Indexed real donor view: avoid scanning the full pool unless a
        # primary donor truly lacks discipline fields and substitution is needed.
        complete_pool = None
        complete_count = int(complete_counter())
    else:
        complete_pool = [donor for donor in eligible if donor.get("disciplineComplete")]
        complete_count = len(complete_pool)
    reasons = []
    missing_skipped = sum(1 for donor in primary if donor.get("disciplineMissingFields"))
    if missing_skipped:
        reasons.extend(["DISCIPLINE_FIELDS_MISSING_SKIPPED",
                        "DISCIPLINE_SUBSTITUTE_DONOR_USED",
                        "DISCIPLINE_PARTIALLY_VERIFIED"])
    if any(not donor.get("disciplineVerified") for donor in primary):
        if "DISCIPLINE_PARTIALLY_VERIFIED" not in reasons:
            reasons.append("DISCIPLINE_PARTIALLY_VERIFIED")
    arrays = {field: np.zeros(len(minutes_array), dtype=np.int64)
              for field in DISCIPLINE_FIELDS}
    metadata = {
        "status": "verified" if not reasons else "partially_verified",
        "reasons": sorted(set(reasons)),
        "substitutedDraws": 0,
        "missingDisciplineDraws": 0,
        "unverifiedDraws": 0,
        "donorCount": len(eligible),
        "completeDisciplineDonorCount": complete_count,
    }
    fallback_mask = [False] * len(minutes_array)
    target_role = _case_role_target(case)
    for i, donor in enumerate(primary):
        has_all = all(field in donor["line"] for field in DISCIPLINE_FIELDS)
        if has_all:
            for field in DISCIPLINE_FIELDS:
                arrays[field][i] = int(donor["line"][field])
            if not donor.get("disciplineVerified"):
                metadata["unverifiedDraws"] += 1
            continue
        metadata["missingDisciplineDraws"] += 1
        if complete_pool is None:
            complete_pool = [donor for donor in eligible
                             if donor.get("disciplineComplete")]
        if not complete_pool:
            raise ComponentUnavailableError(
                "no eligible donor has complete discipline fields; missing "
                "discipline values are never zero-filled",
                code="NO_COMPLETE_DISCIPLINE_DONOR")
        probabilities = _donor_probabilities(complete_pool, minutes_array[i], target_role)
        index = int(np.searchsorted(np.cumsum(probabilities),
                                    float(rng.random()), side="right"))
        substitute = complete_pool[min(index, len(complete_pool) - 1)]
        for field in DISCIPLINE_FIELDS:
            arrays[field][i] = int(substitute["line"][field])
        metadata["substitutedDraws"] += 1
        fallback_mask[i] = True
        if not substitute.get("disciplineVerified") and \
                "DISCIPLINE_PARTIALLY_VERIFIED" not in reasons:
            reasons.append("DISCIPLINE_PARTIALLY_VERIFIED")
    metadata["reasons"] = sorted(set(reasons))
    metadata["status"] = "verified" if not metadata["reasons"] else "partially_verified"
    metadata["_fallbackMask"] = fallback_mask
    return arrays, metadata


# ---------------------------------------------------------------------------
# Dependence restoration (residual-rank Gaussian copula)
def _finite_float(value):
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _rank_values(values, tie_jitter=None):
    values = np.asarray(values, dtype=float)
    n = len(values)
    if tie_jitter is None:
        tie_jitter = np.zeros(n, dtype=float)
    order = np.lexsort((np.asarray(tie_jitter, dtype=float), values))
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(n, dtype=float)
    return ranks


def _shrink_psd_correlation(correlation, shrinkage, eigen_floor):
    shrinkage = float(shrinkage)
    if not math.isfinite(shrinkage) or not 0.0 <= shrinkage <= 1.0:
        raise ValueError("dependence shrinkage must be between 0 and 1")
    matrix = np.asarray(correlation, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("correlation matrix must be square")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("correlation matrix must be finite")
    matrix = (matrix + matrix.T) / 2.0
    original_eigen = np.linalg.eigvalsh(matrix)
    shrunk = (1.0 - shrinkage) * matrix + shrinkage * np.eye(matrix.shape[0])
    shrunk = (shrunk + shrunk.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(shrunk)
    clipped = np.clip(eigenvalues, float(eigen_floor), None)
    psd = eigenvectors @ np.diag(clipped) @ eigenvectors.T
    diagonal = np.sqrt(np.clip(np.diag(psd), 1e-12, None))
    psd = psd / diagonal[:, None] / diagonal[None, :]
    psd = (psd + psd.T) / 2.0
    final_eigen = np.linalg.eigvalsh(psd)
    if float(final_eigen.min()) <= 0:
        raise ValueError("correlation matrix could not be made positive definite")
    info = {
        "shrinkage": shrinkage,
        "eigenFloor": float(eigen_floor),
        "minEigenvalueBefore": round(float(original_eigen.min()), 8),
        "minEigenvalueAfterShrink": round(float(eigenvalues.min()), 8),
        "minEigenvalueFinal": round(float(final_eigen.min()), 8),
        "maxAbsOffDiagonal": round(float(np.max(np.abs(psd - np.eye(psd.shape[0])))), 8),
        "diagonalOnes": bool(np.allclose(np.diag(psd), 1.0, atol=1e-9)),
    }
    return psd, info


def _rank_correlation_matrix(vectors, *, seed, labels, shrinkage, eigen_floor,
                             min_rows, metadata, channel_labels):
    n = len(vectors)
    if n < int(min_rows):
        metadata.update({"available": False,
                         "reason": "INSUFFICIENT_RESIDUAL_RANK_COVERAGE",
                         "rowCount": n, "minRows": int(min_rows)})
        return None, metadata
    arr = np.asarray(vectors, dtype=float)
    rng = _stream_rng(seed, *labels)
    ranked = np.empty_like(arr)
    for column in range(arr.shape[1]):
        if float(np.std(arr[:, column])) <= 1e-12:
            metadata.update({"available": False,
                             "reason": f"ZERO_VARIANCE:{channel_labels[column]}",
                             "rowCount": n, "minRows": int(min_rows)})
            return None, metadata
        tie_jitter = rng.random(n)
        ranked[:, column] = _rank_values(arr[:, column], tie_jitter)
    correlation = np.corrcoef(ranked, rowvar=False)
    if correlation.ndim != 2 or not np.all(np.isfinite(correlation)):
        metadata.update({"available": False,
                         "reason": "DEGENERATE_RANK_CORRELATION",
                         "rowCount": n, "minRows": int(min_rows)})
        return None, metadata
    psd, info = _shrink_psd_correlation(correlation, shrinkage, eigen_floor)
    metadata.update({
        "available": True, "reason": None, "rowCount": n,
        "minRows": int(min_rows), "channels": list(channel_labels),
        "correlation": [[float(value) for value in row] for row in psd],
        "correlationSha256": mr.canonical_sha256(
            [[round(float(value), 12) for value in row] for row in psd]),
        "tieJitter": "deterministic seeded ranks with random tie jitter",
        "shrinkage": float(shrinkage),
        "eigenFloor": float(eigen_floor),
        "psd": info,
    })
    return psd, metadata


def _row_channel_value(mapping, channel):
    if not isinstance(mapping, dict):
        return None
    if channel in mapping:
        return _finite_float(mapping.get(channel))
    if channel == "reb":
        oreb = _finite_float(mapping.get("oreb"))
        dreb = _finite_float(mapping.get("dreb"))
        if oreb is not None and dreb is not None:
            return oreb + dreb
    return None


def _row_fixture_marker_present(row):
    if not isinstance(row, dict):
        return False
    if row.get("fixtureMarker") is True or row.get("syntheticOnly") is True \
            or row.get("notRealEvidence") is True \
            or row.get("diagnosticOnly") is True:
        return True
    kind = str(row.get("evidenceKind") or "").casefold()
    if kind and any(token in kind for token in (
            "synthetic", "fixture", "mock", "stub", "diagnostic")):
        return True
    markers = row.get("fixtureMarkers")
    return bool(markers)


def estimate_oof_residual_correlation(rows, *, as_of_origin, as_of_target_date,
                                      channels=DEPENDENCE_CHANNELS, min_rows=30,
                                      shrinkage=0.5, eig_floor=1e-6, seed=0,
                                      require_authoritative=False):
    """Fit a shrunken PSD rank correlation from strictly earlier OOF residuals.

    Every supplied row must explicitly declare ``outOfFold=True`` (a missing
    or false flag raises a leakage-guard error).  Rows whose target date is
    not strictly before ``as_of_target_date``/``as_of_origin`` are excluded as
    future rows and counted in the metadata.  C23b requires an exact recorded
    observation timestamp (date-only/missing timestamps never enter the fit),
    validates/clamps finite residual rates, and when
    ``require_authoritative=True`` excludes fixture/non-authoritative rows.
    Residuals are rates per minute (``residualRates`` mapping, or
    ``(actual - predicted) / minutes``).
    """
    channels = tuple(channels)
    metadata = {
        "mode": "oof_residual_rank", "available": False,
        "reason": "INSUFFICIENT_RESIDUAL_RANK_COVERAGE",
        "channels": list(channels), "minRows": int(min_rows),
        "rowCount": 0, "excludedFutureRows": 0, "invalidRows": 0,
        "missingTimestampRows": 0, "unauthorizedRows": 0,
        "clampedResidualValues": 0,
        "cutoffOrigin": as_of_origin, "cutoffTargetDate": _day(as_of_target_date),
        "shrinkage": float(shrinkage), "eigenFloor": float(eig_floor),
        "requireAuthoritative": bool(require_authoritative),
        "authoritativeRows": 0, "fixtureMarker": False,
        "evidenceKind": None, "authoritative": False,
        "leakageGuard": (
            "every row must declare outOfFold=True and an exact recorded "
            "revisionKnownFrom strictly before both current fit cutoff/origin "
            "and target cutoff; missing/date-only/future/unauthorized rows are "
            "excluded and never counted"),
    }
    origin_dt = _parse_time(as_of_origin)
    origin_day = _day(as_of_origin)
    cutoff_day = _day(as_of_target_date)
    vectors = []
    max_target = None
    max_known = None
    used_rows = []
    clamped_total = 0
    rate_limit = 1_000_000.0
    for row in rows or ():
        if not isinstance(row, dict) or row.get("outOfFold") is not True:
            raise ValueError("OOF residual rows must explicitly declare outOfFold=True")
        if row.get("strictlyEarlierThanCurrentFoldOrigin") is False \
                or row.get("excludedFromFit") is True:
            metadata["unauthorizedRows"] += 1
            continue
        if require_authoritative and (
                row.get("authoritative") is not True
                or _row_fixture_marker_present(row)):
            metadata["unauthorizedRows"] += 1
            continue
        row_target = _day(row.get("targetDate"))
        if not row_target:
            metadata["invalidRows"] += 1
            continue
        if row_target >= cutoff_day:
            metadata["excludedFutureRows"] += 1
            continue
        if row_target >= origin_day:
            metadata["excludedFutureRows"] += 1
            continue
        if row.get("origin"):
            try:
                if _parse_time(row["origin"]) >= origin_dt:
                    metadata["excludedFutureRows"] += 1
                    continue
            except (TypeError, ValueError):
                metadata["invalidRows"] += 1
                continue
        known = (row.get("revisionKnownFrom")
                 or row.get("outcomeRevisionKnownFrom")
                 or row.get("availableFrom"))
        if known in (None, "") or (
                isinstance(known, str) and replay._is_date_only_cutoff(known)):
            metadata["missingTimestampRows"] += 1
            metadata["invalidRows"] += 1
            continue
        try:
            known_dt = _parse_time(known)
            if known_dt >= origin_dt:
                metadata["excludedFutureRows"] += 1
                continue
        except (TypeError, ValueError):
            metadata["invalidRows"] += 1
            continue
        residual_rates = row.get("residualRates")
        vector = []
        row_clamped = 0
        if isinstance(residual_rates, dict):
            for channel in channels:
                value = _finite_float(residual_rates.get(channel))
                if value is None:
                    vector = None
                    break
                if abs(value) > rate_limit:
                    value = max(-rate_limit, min(rate_limit, value))
                    row_clamped += 1
                vector.append(value)
        else:
            minutes = _finite_float(row.get("minutes"))
            predicted = row.get("predicted")
            actual = row.get("actual")
            if minutes is None or minutes <= 0:
                vector = None
            else:
                for channel in channels:
                    predicted_value = _row_channel_value(predicted, channel)
                    actual_value = _row_channel_value(actual, channel)
                    if predicted_value is None or actual_value is None:
                        vector = None
                        break
                    rate = (actual_value - predicted_value) / minutes
                    if not math.isfinite(rate):
                        vector = None
                        break
                    if abs(rate) > rate_limit:
                        rate = max(-rate_limit, min(rate_limit, rate))
                        row_clamped += 1
                    vector.append(rate)
        if vector is None or len(vector) != len(channels) or \
                not all(math.isfinite(item) for item in vector):
            metadata["invalidRows"] += 1
            continue
        clamped_total += row_clamped
        vectors.append(vector)
        used_rows.append(row)
        if max_target is None or row_target > max_target:
            max_target = row_target
        if known_dt is not None and (
                max_known is None or known_dt > _parse_time(max_known)):
            max_known = known
    metadata["maxTargetDateUsed"] = max_target
    metadata["maxKnownTimestampUsed"] = max_known
    metadata["maxInputAvailability"] = max_known
    metadata["clampedResidualValues"] = int(clamped_total)
    metadata["sampleCount"] = len(used_rows)
    metadata["authoritativeRows"] = int(sum(
        1 for row in used_rows if row.get("authoritative") is True))
    metadata["fixtureMarker"] = bool(any(
        _row_fixture_marker_present(row) for row in used_rows))
    kinds = {str(row.get("evidenceKind")) for row in used_rows
             if row.get("evidenceKind") not in (None, "")}
    metadata["evidenceKind"] = (next(iter(kinds)) if len(kinds) == 1
                                else ("mixed_evidence_kinds" if kinds else None))
    metadata["authoritative"] = bool(
        used_rows and not metadata["fixtureMarker"]
        and all(row.get("authoritative") is True for row in used_rows))
    psd, metadata = _rank_correlation_matrix(
        vectors, seed=seed,
        labels=("oof-residual-ranks", cutoff_day, str(as_of_origin)),
        shrinkage=shrinkage, eigen_floor=eig_floor, min_rows=min_rows,
        metadata=metadata, channel_labels=channels)
    return psd, metadata


def estimate_donor_rank_correlation(donors, *, case, reference_minutes,
                                    min_rows=12, shrinkage=0.5,
                                    eig_floor=1e-6, seed=0,
                                    channels=DEPENDENCE_CHANNELS):
    """Fit residual/donor rank dependence from strictly earlier donor lines."""
    channels = tuple(channels)
    pool = [donor for donor in donors or ()
            if donor.get("coreComplete") and donor_available(donor, case)]
    target_role = _case_role_target(case)
    role_matched = [donor for donor in pool
                    if target_role is None or donor.get("starter") is target_role]
    metadata = {
        "mode": "donor_rank", "available": False,
        "reason": "INSUFFICIENT_DONOR_RANK_COVERAGE",
        "channels": list(channels), "minRows": int(min_rows),
        "donorPoolCount": len(pool), "roleMatchedCount": len(role_matched),
        "rowCount": 0, "referenceMinutes": float(reference_minutes),
        "roleStratum": None, "minutesWindow": None,
        "cutoffOrigin": case.get("origin"),
        "cutoffTargetDate": _day(case.get("targetDate")),
        "shrinkage": float(shrinkage), "eigenFloor": float(eig_floor),
    }
    chosen = None
    selected_stratum = (None, None)
    zero_variance_reason = None
    for stratum_name, base in (("role_match", role_matched), ("all_roles", pool)):
        if not base:
            continue
        for window in (4.0, 8.0, 16.0, None):
            subset = [donor for donor in base if window is None or
                      abs(float(donor["minutes"]) - float(reference_minutes)) <= window]
            if len(subset) < int(min_rows):
                continue
            # Continue widening if this stratum has a constant rank channel, so
            # a zero-variance window never masks an eligible wider stratum.
            constant_channel = None
            for channel in channels:
                values = []
                for donor in subset:
                    line = donor["line"]
                    if channel == "pts":
                        values.append(float(line["pts"]))
                    elif channel == "reb":
                        values.append(float(line["oreb"] + line["dreb"]))
                    else:
                        values.append(float(line[channel]))
                if float(np.std(values)) <= 1e-12:
                    constant_channel = channel
                    break
            if constant_channel is not None:
                zero_variance_reason = (
                    f"ZERO_VARIANCE_IN_STRATUM:{constant_channel}")
                continue
            chosen = subset
            selected_stratum = (stratum_name, window)
            break
        if chosen is not None:
            break
    if chosen is None:
        metadata["rowCount"] = len(pool)
        metadata["reason"] = zero_variance_reason or "INSUFFICIENT_DONOR_RANK_COVERAGE"
        return None, metadata
    vectors = []
    for donor in chosen:
        line = donor["line"]
        lookup = {
            "pts": float(line["pts"]),
            "reb": float(line["oreb"] + line["dreb"]),
            "ast": float(line["ast"]), "stl": float(line["stl"]),
            "blk": float(line["blk"]), "tov": float(line["tov"]),
        }
        vectors.append([lookup[channel] for channel in channels])
    metadata["roleStratum"], metadata["minutesWindow"] = selected_stratum
    psd, metadata = _rank_correlation_matrix(
        vectors, seed=seed,
        labels=("donor-ranks", _day(case.get("targetDate")),
                str(selected_stratum[0]), str(selected_stratum[1])),
        shrinkage=shrinkage, eigen_floor=eig_floor, min_rows=min_rows,
        metadata=metadata, channel_labels=channels)
    metadata["donorPoolCount"] = len(pool)
    metadata["roleMatchedCount"] = len(role_matched)
    return psd, metadata


def _validate_correlation(correlation, channels):
    matrix = np.asarray(correlation, dtype=float)
    if matrix.shape != (len(channels), len(channels)):
        raise ValueError("correlation matrix shape does not match dependence channels")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("correlation matrix must be finite")
    if not np.allclose(matrix, matrix.T, atol=1e-5):
        raise ValueError("correlation matrix must be symmetric")
    if np.any(np.diag(matrix) <= 0):
        raise ValueError("correlation matrix diagonal must be positive")
    eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) / 2.0)
    if float(eigenvalues.min()) < -1e-6:
        raise ValueError("correlation matrix must be positive semidefinite")
    diagonal = np.sqrt(np.clip(np.diag(matrix), 1e-12, None))
    normalized = matrix / diagonal[:, None] / diagonal[None, :]
    normalized = (normalized + normalized.T) / 2.0
    # Cholesky needs positive definiteness; clip tiny/zero eigenvalues.
    evals, evecs = np.linalg.eigh(normalized)
    fixed = evecs @ np.diag(np.clip(evals, 1e-8, None)) @ evecs.T
    scale = np.sqrt(np.clip(np.diag(fixed), 1e-12, None))
    fixed = fixed / scale[:, None] / scale[None, :]
    return (fixed + fixed.T) / 2.0


def _shooting_blocks(fields):
    return [(int(fields["fgm"][i]), int(fields["fga"][i]),
             int(fields["fg3m"][i]), int(fields["fg3a"][i]),
             int(fields["ftm"][i]), int(fields["fta"][i]),
             int(fields["pts"][i])) for i in range(len(fields["pts"]))]


def _block_multisets(fields):
    shooting = Counter(_shooting_blocks(fields))
    rebounds = Counter((int(fields["oreb"][i]), int(fields["dreb"][i]))
                       for i in range(len(fields["pts"])))
    scalars = {channel: Counter(int(fields[channel][i])
                                for i in range(len(fields["pts"])))
               for channel in ("ast", "stl", "blk", "tov")}
    return {"pts": shooting, "reb": rebounds, **scalars}


def apply_dependence_copula(fields, minutes, correlation, *,
                            channels=DEPENDENCE_CHANNELS, seed=0,
                            case_id="case", strata_count=None):
    """Reorder complete blocks with a Gaussian copula inside minute strata.

    Exact block marginals, minutes and discipline arrays are unchanged.  The
    shooting block moves intact, rebound pairs move intact, and scalar
    ``ast/stl/blk/tov`` values are permuted.  Reordering is stratified by
    equal-count sampled-minute strata so dependence is conditioned on minutes.
    """
    channels = tuple(channels)
    if channels != DEPENDENCE_CHANNELS:
        raise ValueError("unsupported dependence channel selection")
    n = len(fields["pts"])
    try:
        minutes_arr = sl.validate_minutes_array(
            minutes, label="dependence minutes", length=n, allow_zero=True)
    except sl.ScoringLineError as exc:
        raise ValueError(
            "minutes must align with box draws and be finite nonnegative") from exc
    minutes_arr = np.asarray(minutes_arr, dtype=float)
    matrix = _validate_correlation(correlation, channels)
    try:
        from scipy.special import ndtr  # lazy optional dependency
    except ImportError as exc:  # pragma: no cover - pinned env has scipy
        raise ComponentUnavailableError(
            "scipy is required for residual dependence restoration",
            code="SCIPY_UNAVAILABLE") from exc
    original = {key: np.asarray(value).copy() for key, value in fields.items()}
    original_multisets = _block_multisets(original)
    working = {key: np.asarray(value).astype(np.int64).copy()
               for key, value in fields.items()}
    if n == 0:
        return working, {
            "applied": True, "channels": list(channels), "strataCount": 0,
            "strataSizes": [], "marginalsPreserved": True, "minutesUntouched": True,
            "disciplineUntouched": True, "scenarioDraws": 0,
        }
    rng = _stream_rng(seed, case_id, "dependence-copula")
    try:
        cholesky = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("correlation matrix is not positive definite") from exc
    uniforms = ndtr(rng.standard_normal((n, len(channels))) @ cholesky.T)
    if strata_count is None:
        strata_count = max(1, min(4, n // 8))
    strata_count = int(max(1, min(int(strata_count), n)))
    sorted_indices = np.argsort(minutes_arr, kind="stable")
    strata = [np.asarray(part, dtype=int)
              for part in np.array_split(sorted_indices, strata_count)]
    tie_seed_rng = _stream_rng(seed, case_id, "dependence-ties")
    channel_tie = {channel: tie_seed_rng.random(n) for channel in channels}
    destination_tie = {channel: tie_seed_rng.random(n) for channel in channels}
    shooting_blocks = _shooting_blocks(working)
    for stratum in strata:
        if len(stratum) <= 1:
            continue
        for column, channel in enumerate(channels):
            src_keys = {}
            for index in stratum:
                if channel == "pts":
                    src_keys[int(index)] = float(shooting_blocks[int(index)][6])
                elif channel == "reb":
                    src_keys[int(index)] = float(working["oreb"][index] +
                                                  working["dreb"][index])
                else:
                    src_keys[int(index)] = float(working[channel][index])
            source_order = sorted(
                (int(index) for index in stratum),
                key=lambda idx: (src_keys[idx], channel_tie[channel][idx]))
            destination_order = sorted(
                (int(index) for index in stratum),
                key=lambda idx: (float(uniforms[idx, column]),
                                 destination_tie[channel][idx]))
            if channel == "pts":
                assigned = {}
                for rank, destination in enumerate(destination_order):
                    assigned[destination] = shooting_blocks[source_order[rank]]
                for destination, block in assigned.items():
                    fgm, fga, fg3m, fg3a, ftm, fta, points = block
                    working["fgm"][destination] = fgm
                    working["fga"][destination] = fga
                    working["fg3m"][destination] = fg3m
                    working["fg3a"][destination] = fg3a
                    working["ftm"][destination] = ftm
                    working["fta"][destination] = fta
                    working["pts"][destination] = 2 * fgm + fg3m + ftm
                    if working["pts"][destination] != points:
                        raise ValueError("shooting block points identity failed")
                shooting_blocks = _shooting_blocks(working)
            elif channel == "reb":
                pairs = {int(idx): (int(working["oreb"][idx]),
                                    int(working["dreb"][idx]))
                         for idx in stratum}
                for rank, destination in enumerate(destination_order):
                    oreb, dreb = pairs[source_order[rank]]
                    working["oreb"][destination] = oreb
                    working["dreb"][destination] = dreb
            else:
                values = {int(idx): int(working[channel][idx]) for idx in stratum}
                for rank, destination in enumerate(destination_order):
                    working[channel][destination] = values[source_order[rank]]
    working = {field: working[field] for field in BOX_FIELDS}
    mr.resolve_component_fields({field: working[field] for field in BOX_FIELDS})
    after_multisets = _block_multisets(working)
    if after_multisets != original_multisets:
        raise ValueError("dependence reordering changed block marginals")
    if not np.array_equal(working.get("pf", original.get("pf")),
                          original.get("pf")) or \
            not np.array_equal(working.get("tf", original.get("tf")),
                               original.get("tf")) or \
            not np.array_equal(working.get("ff", original.get("ff")),
                               original.get("ff")):
        raise ValueError("discipline fields were altered by dependence reordering")
    return working, {
        "applied": True,
        "channels": list(channels),
        "strataCount": len(strata),
        "strataSizes": [int(len(part)) for part in strata],
        "marginalsPreserved": True,
        "minutesUntouched": True,
        "disciplineUntouched": True,
        "scenarioDraws": int(n),
        "stratification": "equal-count sampled-minute strata",
        "correlationSha256": mr.canonical_sha256(
            [[round(float(value), 12) for value in row] for row in matrix]),
    }


# ---------------------------------------------------------------------------
# Deterministic fixture/mock heads (evidence kind fixture_mock only)
def _mock_seed(case, seed):
    return int(seed) if seed is not None else int(case.get("seed", 0))


def _coherent_shooting_from_minutes(minutes, rng, *, fga_rate=0.72,
                                    fg3_share=0.34, ft_rate=0.20):
    minutes = np.asarray(minutes, dtype=float)
    n = len(minutes)
    fga = rng.poisson(np.maximum(minutes, 0.0) * fga_rate).astype(np.int64)
    fg3a = rng.binomial(fga, fg3_share).astype(np.int64)
    fg2a = fga - fg3a
    fg3m = rng.binomial(fg3a, 0.35).astype(np.int64)
    fg2m = rng.binomial(fg2a, 0.49).astype(np.int64)
    fgm = fg2m + fg3m
    fta = rng.poisson(np.maximum(minutes, 0.0) * ft_rate).astype(np.int64)
    ftm = rng.binomial(fta, 0.77).astype(np.int64)
    pts = 2 * fgm + fg3m + ftm
    return {"pts": pts, "fgm": fgm, "fga": fga, "fg3m": fg3m,
            "fg3a": fg3a, "ftm": ftm, "fta": fta}


class FixtureMinutesHead:
    """Deterministic fixture exposure head following shared-exposure-1."""
    source_version = "fixture-minutes-mock-1"
    evidenceKind = "fixture_mock"

    def __init__(self, regulation_pool=(16.0, 22.0, 28.0, 34.0, 40.0),
                 overtime_values=(0.0, 0.0, 0.0, 0.0, 0.0, 5.0)):
        self.regulation_pool = tuple(float(x) for x in regulation_pool)
        self.overtime_values = tuple(float(x) for x in overtime_values)

    def expose(self, case, *, draw_count=320, seed=None, feature_context=None,
               metadata=None):
        seed = _mock_seed(case, seed)
        fixture = mr.build_deterministic_exposure_fixture(
            case, draw_count=int(draw_count), seed=seed,
            regulation_pool=self.regulation_pool,
            overtime_values=self.overtime_values)
        fixture["provenance"]["headSourceVersion"] = self.source_version
        fixture["provenance"]["evidenceKind"] = self.evidenceKind
        return fixture


class FixtureBaselineMinutesHead(FixtureMinutesHead):
    """Distinct baseline exposure provider for single-component ablations."""
    source_version = "fixture-baseline-exposure-mock-1"

    def __init__(self):
        super().__init__(regulation_pool=(18.0, 24.0, 30.0, 36.0),
                         overtime_values=(0.0, 0.0, 0.0, 0.0, 5.0))


class FixtureShootingHead:
    """Deterministic fixture shooting head aligned to shared exposure draws."""
    source_version = "fixture-shooting-mock-1"
    evidenceKind = "fixture_mock"

    def predict_fragment(self, case, exposure, *, seed=None, feature_context=None,
                         metadata=None, draw_count=None, scoring_weights=None):
        seed = _mock_seed(case, seed)
        minutes = np.asarray(exposure["gameMinutes"], dtype=float)
        rng = _stream_rng(seed, case["caseId"], "fixture-shooting")
        return _coherent_shooting_from_minutes(minutes, rng)


class FixtureCountsHead:
    """Deterministic fixture non-shooting counts head with stat-specific streams."""
    source_version = "fixture-counts-mock-1"
    evidenceKind = "fixture_mock"
    rates = {"oreb": 0.09, "dreb": 0.17, "ast": 0.15, "stl": 0.04,
             "blk": 0.03, "tov": 0.08}

    def predict_fragment(self, case, exposure, *, seed=None, feature_context=None,
                         metadata=None, draw_count=None, scoring_weights=None):
        seed = _mock_seed(case, seed)
        minutes = np.asarray(exposure["gameMinutes"], dtype=float)
        output = {}
        for stat in COUNT_FIELDS:
            rng = _stream_rng(seed, case["caseId"], "fixture-counts", stat)
            output[stat] = rng.poisson(np.maximum(minutes, 0.0) *
                                       self.rates[stat]).astype(np.int64)
        output["reb"] = output["oreb"] + output["dreb"]
        return output


class FixtureCurrentSimulatorHead:
    """Deterministic mock of the unchanged current simulator arm."""
    source_version = "fixture-current-simulator-mock-1"
    evidenceKind = "fixture_mock"

    def predict(self, case, *, draw_count=320, seed=None, scoring_weights=None,
                feature_context=None, metadata=None):
        seed = _mock_seed(case, seed)
        n = int(draw_count)
        exposure = mr.build_deterministic_exposure_fixture(
            case, draw_count=n, seed=seed,
            regulation_pool=(18.0, 24.0, 30.0, 36.0, 42.0),
            overtime_values=(0.0, 0.0, 0.0, 0.0, 5.0))
        minutes = np.asarray(exposure["gameMinutes"], dtype=float)
        rng = _stream_rng(seed, case["caseId"], "fixture-current-simulator")
        shooting = _coherent_shooting_from_minutes(
            minutes, rng, fga_rate=0.76, fg3_share=0.32, ft_rate=0.21)
        counts = {}
        for stat, rate in (("oreb", 0.10), ("dreb", 0.18), ("ast", 0.16),
                           ("stl", 0.045), ("blk", 0.035), ("tov", 0.085)):
            rng_stat = _stream_rng(seed, case["caseId"], "fixture-current-simulator", stat)
            counts[stat] = rng_stat.poisson(np.maximum(minutes, 0.0) * rate).astype(np.int64)
        discipline_rng = _stream_rng(seed, case["caseId"], "fixture-current-simulator",
                                     "discipline")
        counts["pf"] = discipline_rng.poisson(np.maximum(minutes, 0.0) * 0.11).astype(np.int64)
        counts["tf"] = discipline_rng.binomial(1, 0.004, size=n).astype(np.int64)
        counts["ff"] = discipline_rng.binomial(1, 0.001, size=n).astype(np.int64)
        fields = {**shooting, **counts}
        fields = {field: [int(value) for value in np.asarray(fields[field]).tolist()]
                  for field in BOX_FIELDS}
        return {
            "boxScoreDraws": fields,
            "minutesDraws": [float(value) for value in minutes],
            "scenarioIds": list(exposure["scenarioIds"]),
            "sourceVersion": self.source_version,
        }


# ---------------------------------------------------------------------------
# Candidate output helpers
def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite numeric value in JSON output")
        return number
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite numeric value in JSON output")
    return value


def _json_compact_text(value):
    try:
        return json.dumps(_json_safe(value), sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
    except Exception:
        return str(value)


def _validate_minutes(values, draw_count, label="minutesDraws"):
    try:
        validated = sl.validate_minutes_array(
            values, label=label, length=int(draw_count), allow_zero=True)
    except sl.ScoringLineError as exc:
        raise ValueError(str(exc)) from exc
    return np.asarray(validated, dtype=float)


def _standard_scenario_ids(case, draw_count):
    return [f"{case['caseId']}::draw::{i:04d}" for i in range(int(draw_count))]


def _validate_scenario_ids(values, draw_count):
    if not isinstance(values, (list, tuple, np.ndarray)) or len(values) != int(draw_count):
        raise ValueError("scenarioIds must align with draw count N")
    ids = [str(item) for item in values]
    if any(not item for item in ids) or len(set(ids)) != int(draw_count):
        raise ValueError("scenarioIds must be unique nonempty strings")
    return ids


def _invoke_head_fit(head, training_cases, training_outcomes, options):
    fit_method = getattr(head, "fit", None)
    if not callable(fit_method):
        return False
    try:
        signature = inspect.signature(fit_method)
    except (TypeError, ValueError):
        fit_method(copy.deepcopy(training_cases), copy.deepcopy(training_outcomes))
        return True
    kwargs = {}
    params = signature.parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD
                         for p in params.values())
    for name, value in options.items():
        if accepts_kwargs or name in params:
            kwargs[name] = copy.deepcopy(value)
    fit_method(copy.deepcopy(training_cases), copy.deepcopy(training_outcomes), **kwargs)
    return True


class ComponentsCandidate:
    """Rescoreable box-score candidate composing independent ML heads.

    Experimental/inactive only.  All head calls and donor selections are
    deterministic given the shared case seed, fixed pregame feature context
    and shared exposure.  The default project forecast path never imports or
    calls this class.
    """
    outputKind = "rescoreable_box"

    def __init__(self, *, minutes_head=None, shooting_head=None, counts_head=None,
                 current_simulator_head=None, baseline_exposure_provider=None,
                 donors=None, oof_residual_rows=None,
                 arm="independent_heads", ablation="combined",
                 dependence_mode="oof_residual_rank", fallback_mode="exclude",
                 candidate_id=CANDIDATE_ID, candidate_version=CANDIDATE_VERSION,
                 evidence_kind="fixture_mock", training_cutoff=None,
                 source_versions=None, shrinkage=0.5, eig_floor=1e-6,
                 min_oof_rows=30, min_donor_rows=12,
                 fit_components=False, allow_training_outcome_donors=False,
                 donor_identity=None,
                 dependence_require_authoritative=False,
                 require_authoritative=False):
        if arm not in ARMS:
            raise ValueError(f"unsupported component arm: {arm!r}")
        if ablation not in ABLATIONS:
            raise ValueError(f"unsupported component ablation: {ablation!r}")
        if dependence_mode not in DEPENDENCE_MODES:
            raise ValueError(f"unsupported dependence mode: {dependence_mode!r}")
        if fallback_mode not in FALLBACK_MODES:
            raise ValueError(f"unsupported fallback mode: {fallback_mode!r}")
        if ablation in ("shooting_only", "non_shooting_only") and \
                baseline_exposure_provider is None:
            raise ValueError(
                f"ablation {ablation!r} requires an explicit baseline_exposure_provider")
        if arm in ("current_simulator", "residual_dependence") and \
                ablation != "combined":
            raise ValueError(
                f"{arm} arm supports combined ablation only")
        if not math.isfinite(float(shrinkage)) or not 0.0 <= float(shrinkage) <= 1.0:
            raise ValueError("shrinkage must be between 0 and 1")
        if not math.isfinite(float(eig_floor)) or float(eig_floor) <= 0:
            raise ValueError("eig_floor must be positive")
        self.require_authoritative = bool(require_authoritative)
        if donor_identity is None and donors is not None:
            candidate_identity = getattr(donors, "identity", None)
            if isinstance(candidate_identity, dict):
                donor_identity = candidate_identity
        self.donor_identity = copy.deepcopy(donor_identity) \
            if isinstance(donor_identity, dict) else None
        if self.require_authoritative:
            if not isinstance(self.donor_identity, dict) or \
                    not self.donor_identity.get("authoritative") or \
                    self.donor_identity.get("diagnosticOnly") is True:
                raise ComponentUnavailableError(
                    "authoritative component arm cannot consume a missing or "
                    "diagnostic donor pool",
                    code="NON_AUTHORITATIVE_DONOR_POOL")
            if self.donor_identity.get("independentSourceVerified") is not True:
                raise ComponentUnavailableError(
                    "authoritative component arm requires an independently "
                    "verified retained donor source",
                    code="NON_AUTHORITATIVE_DONOR_POOL")
            if donors is not None and getattr(donors, "require_authoritative", None) is False:
                raise ComponentUnavailableError(
                    "authoritative component arm cannot consume a diagnostic "
                    "donor pool built with require_authoritative=False",
                    code="NON_AUTHORITATIVE_DONOR_POOL")
            if donors is not None and getattr(donors, "authoritative", True) is False:
                raise ComponentUnavailableError(
                    "authoritative component arm requires a verified "
                    "authoritative donor pool",
                    code="NON_AUTHORITATIVE_DONOR_POOL")
        self.candidateId = str(candidate_id)
        self.candidateVersion = str(candidate_version)
        self.minutes_head = minutes_head
        self.shooting_head = shooting_head
        self.counts_head = counts_head
        self.current_simulator_head = current_simulator_head
        self.baseline_exposure_provider = baseline_exposure_provider
        if donors is not None and callable(getattr(donors, "eligible_for", None)):
            self.donors = donors
        else:
            self.donors = list(donors) if donors is not None else []
        if self.require_authoritative:
            donor_entries = list(self.donors)
            if not donor_entries:
                raise ComponentUnavailableError(
                    "authoritative component arm requires non-empty verified "
                    "authoritative donors", code="NO_AUTHORITATIVE_DONOR_POOL")
            for donor in donor_entries:
                if not isinstance(donor, dict) or \
                        donor.get("authoritative") is not True or \
                        donor.get("diagnosticOnly") is True or \
                        donor.get("sourceVerified") is not True or \
                        donor.get("availabilityKind") != "exact_timestamp" or \
                        donor.get("strictEarlierEligible") is False or \
                        not donor.get("revisionId") or \
                        not donor.get("revisionHash") or \
                        mce.normalize_evidence_kind(
                            donor.get("evidenceKind")) != "real":
                    raise ComponentUnavailableError(
                        "authoritative component arm cannot consume a "
                        "diagnostic or unverified donor row",
                        code="NON_AUTHORITATIVE_DONOR_POOL")
        self.oof_residual_rows = list(oof_residual_rows or [])
        self.arm = arm
        self.ablation = ablation
        self.dependence_mode = dependence_mode
        self.fallback_mode = fallback_mode
        self.evidence_kind = str(evidence_kind)
        self.training_cutoff = training_cutoff
        self.fit_manifest = None
        self._fit_execution_timestamp = None
        self._artifact_available_at = None
        if (training_cutoff not in (None, "")
                and not replay.is_placeholder_cutoff(training_cutoff)):
            try:
                self.training_cutoff = replay.resolve_cutoff(
                    training_cutoff, label="components training_cutoff")["value"]
                self.fit_manifest = self._build_fit_manifest(
                    training_outcome_ids=[], outcome_date_range=None)
            except (ValueError, mr.ConsumerEvidenceError):
                self.fit_manifest = None
        self.source_versions = dict(source_versions or {})
        if isinstance(self.donor_identity, dict):
            ledger_sha = self.donor_identity.get("ledgerSha256")
            if ledger_sha:
                self.source_versions.setdefault("donorLedgerSha256", str(ledger_sha))
            if self.donor_identity.get("fitInformationCutoff") not in (None, ""):
                self.source_versions.setdefault(
                    "donorFitInformationCutoff",
                    str(self.donor_identity["fitInformationCutoff"]))
            if self.donor_identity.get("evidenceKind") not in (None, ""):
                self.source_versions.setdefault(
                    "donorEvidenceKind",
                    str(self.donor_identity["evidenceKind"]))
            self.source_versions.setdefault(
                "donorAuthoritative",
                "true" if self.donor_identity.get("authoritative") else "false")
            self.source_versions.setdefault(
                "donorIdentitySha256",
                mce.canonical_sha256(self.donor_identity))
            for key in ("scope", "scoreConfig", "representation"):
                if self.donor_identity.get(key) not in (None, ""):
                    self.source_versions.setdefault(
                        f"donor_{key}", _json_compact_text(
                            self.donor_identity[key]))
        self.shrinkage = float(shrinkage)
        self.eig_floor = float(eig_floor)
        self.min_oof_rows = int(min_oof_rows)
        self.min_donor_rows = int(min_donor_rows)
        self.fit_components = bool(fit_components)
        self.allow_training_outcome_donors = bool(allow_training_outcome_donors)
        self.dependence_require_authoritative = bool(
            dependence_require_authoritative)
        self._fit_training_cutoff = None
        self._residual_cache = {}
        self._fit_info = {
            "fitted": False, "fitCompletedForComposer": False,
            "trainingCaseCount": 0, "trainingOutcomeCount": 0,
            "trainingCutoff": None, "fittedHeads": [],
            "headSourceVersions": {
                "minutes": _head_source_version(self.minutes_head),
                "shooting": _head_source_version(self.shooting_head),
                "counts": _head_source_version(self.counts_head),
                "currentSimulator": _head_source_version(self.current_simulator_head),
                "baselineExposure": _head_source_version(
                    self.baseline_exposure_provider),
            },
            "donorCount": len(self.donors),
            "donorIdentity": mce.compact_donor_identity(self.donor_identity),
            "donorEvidence": copy.deepcopy(self.donor_identity)
            if isinstance(self.donor_identity, dict) else None,
            "oofResidualRowCount": len(self.oof_residual_rows),
            "dependenceRequireAuthoritative": self.dependence_require_authoritative,
            "dependenceMode": self.dependence_mode,
            "shrinkage": self.shrinkage,
            "eigFloor": self.eig_floor,
            "evidenceKind": self.evidence_kind,
            "experimentalNote": EXPERIMENT_NOTE,
        }

    # ------------------------------------------------------------------
    def _effective_training_cutoff(self):
        value = self.training_cutoff or self._fit_training_cutoff
        return str(value) if value not in (None, "") else "untrained_fixture_mock"

    def _build_fit_manifest(self, *, training_outcome_ids,
                            outcome_date_range, execution_timestamp=None):
        if self.training_cutoff in (None, "") or replay.is_placeholder_cutoff(
                self.training_cutoff):
            raise mr.ConsumerEvidenceError(
                "missing_cutoff" if self.training_cutoff in (None, "")
                else "placeholder_cutoff",
                "components candidate requires a resolvable non-placeholder "
                "trainingCutoff")
        if execution_timestamp is None:
            execution_timestamp = datetime.now(timezone.utc).isoformat()
        self._fit_execution_timestamp = execution_timestamp
        return mr.make_consumer_fit_manifest(
            model_version=COMPOSER_VERSION,
            training_cutoff=self.training_cutoff,
            training_outcome_ids=list(training_outcome_ids or []),
            training_outcome_date_range=outcome_date_range,
            feature_version=mf.FEATURE_VERSION,
            preprocessing_version="components_composer_preprocessing_1",
            calibration_version="none",
            execution_timestamp=execution_timestamp,
            context="components composer fit")

    def _validate_prediction_evidence(self, case):
        if not isinstance(self.fit_manifest, dict):
            if self.training_cutoff not in (None, "") and replay.is_placeholder_cutoff(
                    self.training_cutoff):
                raise mr.ConsumerEvidenceError(
                    "placeholder_cutoff",
                    f"{self.candidateId}: placeholder trainingCutoff "
                    f"{self.training_cutoff!r} is rejected for prediction")
            raise mr.ConsumerEvidenceError(
                "missing_fit_evidence",
                f"{self.candidateId}: component composition prediction "
                "requires point-in-time fit evidence")
        if self.training_cutoff in (None, ""):
            raise mr.ConsumerEvidenceError(
                "missing_cutoff",
                f"{self.candidateId}: prediction requires trainingCutoff")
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

    def _excluded_output(self, case, error, draw_count, seed, weights):
        if not isinstance(error, mr.ConsumerEvidenceError):
            error = mr.ConsumerEvidenceError(
                mr.classify_consumer_evidence_error(error), str(error))
        extra = {
            "experimental": True,
            "defaultForecastChanged": False,
            "evidenceKind": self.evidence_kind,
            "arm": self.arm,
            "ablation": self.ablation,
            "fallbackFlags": [],
            "sourceFlags": [],
            "featureContextSha256": None,
            "provenance": {
                "composerVersion": COMPOSER_VERSION,
                "evidenceKind": self.evidence_kind,
                "excluded": True,
                "reasonCode": error.reason,
                "noDrawsEmitted": True,
                "defaultForecastChanged": False,
                "activationStatus": "inactive_experimental",
            },
        }
        if isinstance(self.fit_manifest, dict):
            extra["fitManifest"] = copy.deepcopy(self.fit_manifest)
        if self._artifact_available_at not in (None, ""):
            extra["artifactAvailableAt"] = self._artifact_available_at
        return mr.make_model_excluded_output(
            self, case, error=error, scoring_weights=weights,
            seed=seed, training_cutoff=self.training_cutoff,
            source_versions=self._source_versions_for(case) if isinstance(case, dict)
            and case.get("featureVersion") else {},
            extra=extra)

    def fit(self, training_cases, training_outcomes, *, case_weights=None,
            feature_columns=None, scoring_weights=None, training_cutoff=None):
        training_cases = list(training_cases or [])
        outcomes_copy = copy.deepcopy(training_outcomes or {})
        effective_cutoff = (training_cutoff if training_cutoff not in (None, "")
                            else self.training_cutoff)
        if effective_cutoff in (None, "") or replay.is_placeholder_cutoff(
                effective_cutoff):
            raise ValueError(
                "components candidate fit requires a resolvable non-placeholder "
                "training_cutoff")
        try:
            cutoff_res = replay.resolve_cutoff(
                effective_cutoff, label="components training_cutoff")
        except ValueError as error:
            raise ValueError(str(error)) from error
        latest_included = cutoff_res["latestIncludedDate"]
        for case in training_cases:
            day = str(case.get("targetDate", ""))[:10]
            if day and day > latest_included:
                raise ValueError(
                    f"training case targetDate {day} exceeds training_cutoff "
                    f"{cutoff_res['value']}")
        outcome_values = (list(outcomes_copy.values()) if isinstance(
            outcomes_copy, dict) else list(outcomes_copy or []))
        for outcome in outcome_values:
            if not isinstance(outcome, dict):
                continue
            day = str(outcome.get("targetDate", ""))[:10]
            if day and day > latest_included:
                raise ValueError(
                    f"training outcome targetDate {day} exceeds training_cutoff "
                    f"{cutoff_res['value']}")
        self.training_cutoff = cutoff_res["value"]
        self._fit_training_cutoff = self.training_cutoff
        if isinstance(outcomes_copy, dict):
            outcome_ids = sorted(str(key) for key in outcomes_copy)
        else:
            outcome_ids = sorted({
                str(item.get("outcomeId")) for item in outcome_values
                if isinstance(item, dict) and item.get("outcomeId") not in (None, "")})
        outcome_dates = sorted({
            str(item.get("targetDate", ""))[:10] for item in outcome_values
            if isinstance(item, dict) and str(item.get("targetDate", ""))[:10]})
        if not outcome_dates:
            outcome_dates = sorted({
                str(case.get("targetDate", ""))[:10] for case in training_cases
                if str(case.get("targetDate", ""))[:10]})
        date_range = ({"from": outcome_dates[0], "to": outcome_dates[-1]}
                      if outcome_dates else None)
        try:
            self.fit_manifest = self._build_fit_manifest(
                training_outcome_ids=outcome_ids,
                outcome_date_range=date_range)
        except mr.ConsumerEvidenceError as error:
            raise ValueError(str(error)) from error
        fitted_heads = []
        if self.fit_components:
            for label, head in (("minutes", self.minutes_head),
                                ("shooting", self.shooting_head),
                                ("counts", self.counts_head),
                                ("currentSimulator", self.current_simulator_head),
                                ("baselineExposure", self.baseline_exposure_provider)):
                if head is None:
                    continue
                options = {
                    "case_weights": case_weights,
                    "feature_columns": list(feature_columns or mf.FEATURE_COLUMNS),
                    "scoring_weights": dict(scoring_weights or mr.PRIMARY_WEIGHTS),
                    "training_cutoff": training_cutoff,
                }
                if _invoke_head_fit(head, training_cases, outcomes_copy, options):
                    fitted_heads.append(label)
        if self.allow_training_outcome_donors and not self.donors:
            outcome_records = (outcomes_copy.values()
                               if isinstance(outcomes_copy, dict) else outcomes_copy)
            self.donors = donor_pool_from_outcomes(outcome_records)
        self._fit_info = {
            "fitted": True,
            "fitCompletedForComposer": True,
            "trainingCaseCount": len(training_cases),
            "trainingOutcomeCount": len(outcomes_copy),
            "trainingCutoff": self._effective_training_cutoff(),
            "fittedHeads": fitted_heads,
            "headSourceVersions": {
                "minutes": _head_source_version(self.minutes_head),
                "shooting": _head_source_version(self.shooting_head),
                "counts": _head_source_version(self.counts_head),
                "currentSimulator": _head_source_version(self.current_simulator_head),
                "baselineExposure": _head_source_version(self.baseline_exposure_provider),
            },
            "donorCount": len(self.donors),
            "donorIdentity": mce.compact_donor_identity(self.donor_identity),
            "donorEvidence": copy.deepcopy(self.donor_identity)
            if isinstance(self.donor_identity, dict) else None,
            "oofResidualRowCount": len(self.oof_residual_rows),
            "dependenceRequireAuthoritative": self.dependence_require_authoritative,
            "dependenceMode": self.dependence_mode,
            "shrinkage": self.shrinkage,
            "eigFloor": self.eig_floor,
            "evidenceKind": self.evidence_kind,
            "experimentalNote": EXPERIMENT_NOTE,
        }
        return self

    def fit_info(self):
        return copy.deepcopy(self._fit_info)

    # ------------------------------------------------------------------
    def _call_metadata(self, metadata, ctx_sha):
        base = copy.deepcopy(metadata or {})
        if not isinstance(base, dict):
            base = {"callerMetadata": base}
        base["featureContextSha256"] = ctx_sha
        base["composerVersion"] = COMPOSER_VERSION
        base["arm"] = self.arm
        base["ablation"] = self.ablation
        return base

    def _obtain_exposure(self, head, case, draw_count, seed, context, ctx_sha,
                         metadata, weights, *, label="minutes"):
        method = _resolve_head_method(
            head, ("expose", "sample_exposure", "predict_exposure", "predict",
                   "draw", "sample"), label=label)
        values = {
            "case": case, "draw_count": int(draw_count), "seed": int(seed),
            "scoring_weights": dict(weights), "feature_context": context,
            "feature_context_sha256": ctx_sha,
            "metadata": self._call_metadata(metadata, ctx_sha),
        }
        try:
            result = _invoke_head(
                method, values,
                canonical_keys=("case", "draw_count", "seed", "scoring_weights",
                                "feature_context", "feature_context_sha256", "metadata"))
        except ComponentUnavailableError:
            raise
        except Exception as error:
            raise ComponentUnavailableError(
                f"{label} head failed: {type(error).__name__}: {error}",
                code=f"{label.upper()}_HEAD_FAILED") from error
        info = _head_contract_info(
            result, label=f"{label}_exposure", draw_count=int(draw_count))
        if info["status"] == mpc.STATUS_EXCLUDED:
            detail = f": {info.get('reason')}" if info.get("reason") else ""
            raise ComponentUnavailableError(
                f"{label} head unavailable{detail}",
                code=f"{label.upper()}_UNAVAILABLE")
        try:
            exposure, report = _validate_exposure(result, case, draw_count, seed)
        except ComponentUnavailableError:
            raise
        except Exception as error:
            raise ComponentUnavailableError(
                str(error), code="INVALID_EXPOSURE") from error
        exposure_info = _head_contract_info(
            exposure, label=f"{label}_exposure", draw_count=int(draw_count))
        if info["status"] == mpc.STATUS_FALLBACK:
            exposure_info["status"] = mpc.STATUS_FALLBACK
            if exposure_info.get("reason") is None:
                exposure_info["reason"] = info.get("reason")
        if info.get("delegatedToReleased"):
            exposure_info["delegatedToReleased"] = True
            if exposure_info["status"] != mpc.STATUS_EXCLUDED:
                exposure_info["status"] = mpc.STATUS_FALLBACK
        flags = exposure.get("fallbackFlags")
        if isinstance(flags, (list, tuple, np.ndarray)) and len(flags) == int(draw_count):
            exposure_info["fallbackFlags"] = [bool(item) for item in flags]
            if any(exposure_info["fallbackFlags"]):
                exposure_info["status"] = mpc.STATUS_FALLBACK
                if not exposure_info.get("reason"):
                    provenance = exposure.get("provenance") or {}
                    source_flags = [str(item) for item in exposure.get("sourceFlags") or ()]
                    fallback_flag = next(
                        (item for item in source_flags if "fallback" in item.casefold()),
                        None)
                    exposure_info["reason"] = (
                        provenance.get("fallbackReason") or fallback_flag
                        or f"{label}_exposure_fallback")
        report = dict(report)
        report["headContract"] = copy.deepcopy(exposure_info)
        report["fallbackFlags"] = list(exposure_info.get("fallbackFlags") or [])
        return exposure, report

    def _obtain_fragment(self, head, case, exposure, draw_count, seed, context,
                         ctx_sha, metadata, weights, *, kind):
        if kind == "shooting":
            method = _resolve_head_method(
                head, ("predict_fragment", "predict_shooting", "draw", "predict"),
                label="shooting")
            validator = validate_shooting_fragment
        else:
            method = _resolve_head_method(
                head, ("predict_fragment", "predict_counts", "draw", "predict"),
                label="counts")
            validator = validate_counts_fragment
        values = {
            "case": case, "exposure": exposure, "draw_count": int(draw_count),
            "seed": int(seed), "scoring_weights": dict(weights),
            "feature_context": context, "feature_context_sha256": ctx_sha,
            "metadata": self._call_metadata(metadata, ctx_sha),
        }
        try:
            result = _invoke_head(
                method, values,
                canonical_keys=("case", "exposure", "draw_count", "seed",
                                "scoring_weights", "feature_context",
                                "feature_context_sha256", "metadata"))
        except ComponentUnavailableError:
            raise
        except Exception as error:
            raise ComponentUnavailableError(
                f"{kind} head failed: {type(error).__name__}: {error}",
                code=f"{kind.upper()}_HEAD_FAILED") from error
        if result is None:
            raise ComponentUnavailableError(f"{kind} head returned no output",
                                            code=f"{kind.upper()}_UNAVAILABLE")
        info = _head_contract_info(
            result, label=kind, draw_count=int(draw_count))
        if info["status"] == mpc.STATUS_EXCLUDED:
            detail = f": {info.get('reason')}" if info.get("reason") else ""
            raise ComponentUnavailableError(
                f"{kind} head unavailable{detail}",
                code=f"{kind.upper()}_UNAVAILABLE")
        try:
            fields = validator(result, draw_count)
        except ComponentUnavailableError:
            raise
        except Exception as error:
            raise ComponentUnavailableError(
                str(error), code=f"INVALID_{kind.upper()}_FRAGMENT") from error
        return fields, info

    def _predict_current(self, case, draw_count, seed, weights, context, ctx_sha,
                         metadata):
        method = _resolve_head_method(
            self.current_simulator_head, ("predict", "simulate", "draw_boxes"),
            label="current_simulator")
        values = {
            "case": case, "draw_count": int(draw_count), "seed": int(seed),
            "scoring_weights": dict(weights), "feature_context": context,
            "feature_context_sha256": ctx_sha,
            "metadata": self._call_metadata(metadata, ctx_sha),
        }
        try:
            result = _invoke_head(
                method, values,
                canonical_keys=("case", "draw_count", "seed", "scoring_weights",
                                "feature_context", "feature_context_sha256", "metadata"))
        except ComponentUnavailableError:
            raise
        except Exception as error:
            raise ComponentUnavailableError(
                f"current simulator head failed: {type(error).__name__}: {error}",
                code="CURRENT_SIMULATOR_HEAD_FAILED") from error
        if result is None:
            raise ComponentUnavailableError("current simulator head returned no output",
                                            code="CURRENT_SIMULATOR_UNAVAILABLE")
        info = _head_contract_info(
            result, label="current_simulator", draw_count=int(draw_count))
        if info["status"] == mpc.STATUS_EXCLUDED:
            detail = f": {info.get('reason')}" if info.get("reason") else ""
            raise ComponentUnavailableError(
                f"current simulator head unavailable{detail}",
                code="CURRENT_SIMULATOR_UNAVAILABLE")
        try:
            fields = validate_current_box_fragment(result, draw_count)
        except ComponentUnavailableError:
            raise
        except Exception as error:
            raise ComponentUnavailableError(
                str(error), code="INVALID_CURRENT_SIMULATOR_BOX") from error
        minutes_raw = None
        scenario_ids = None
        if isinstance(result, dict):
            minutes_raw = result.get("minutesDraws", result.get("minutes"))
            scenario_ids = result.get("scenarioIds")
        exposure_info = None
        exposure_head_info = None
        if minutes_raw is None:
            if self.minutes_head is None:
                raise ComponentUnavailableError(
                    "current simulator returned no minutes and no minutes head is "
                    "available for paired output",
                    code="CURRENT_SIMULATOR_MINUTES_UNAVAILABLE")
            exposure, report = self._obtain_exposure(
                self.minutes_head, case, draw_count, seed, context, ctx_sha,
                metadata, weights)
            minutes = np.asarray(exposure["gameMinutes"], dtype=float)
            if scenario_ids is None:
                scenario_ids = list(exposure["scenarioIds"])
            exposure_head_info = copy.deepcopy(report.get("headContract") or {})
            exposure_info = {
                "source": "minutes_head_for_current_simulator_minutes",
                "sha256": mr.canonical_sha256(exposure),
                "contractVersion": exposure.get("contractVersion"),
                "drawCount": int(exposure["drawCount"]),
                "hasPeriodProfiles": bool(report.get("hasPeriodProfiles")),
            }
            exposure_provenance = (exposure.get("provenance")
                                   if isinstance(exposure.get("provenance"), dict)
                                   else {})
            if isinstance(exposure_provenance.get("documentedCap"), dict):
                exposure_info["documentedCap"] = copy.deepcopy(
                    exposure_provenance["documentedCap"])
            if exposure_provenance.get("capAuthorityStatus") not in (None, ""):
                exposure_info["capAuthorityStatus"] = exposure_provenance.get(
                    "capAuthorityStatus")
        else:
            try:
                minutes = _validate_minutes(
                    minutes_raw, draw_count, "currentSimulator.minutesDraws")
            except Exception as error:
                raise ComponentUnavailableError(
                    str(error), code="INVALID_CURRENT_SIMULATOR_MINUTES") from error
        if scenario_ids is None:
            scenario_ids = _standard_scenario_ids(case, draw_count)
        scenario_ids = _validate_scenario_ids(scenario_ids, draw_count)
        head_fallbacks = []
        fallback_mask = np.zeros(int(draw_count), dtype=bool)
        delegated = False
        for head_info in (info, exposure_head_info):
            if not isinstance(head_info, dict) or not head_info:
                continue
            if head_info.get("delegatedToReleased"):
                delegated = True
            if head_info.get("status") == mpc.STATUS_FALLBACK:
                head_fallbacks.append({
                    "label": head_info.get("label"),
                    "reason": head_info.get("reason"),
                    "delegatedToReleased": bool(
                        head_info.get("delegatedToReleased")),
                    "source": head_info.get("source"),
                    "version": head_info.get("version"),
                })
                flags = head_info.get("fallbackFlags")
                if isinstance(flags, (list, tuple, np.ndarray)) and \
                        len(flags) == int(draw_count):
                    fallback_mask |= np.asarray([bool(x) for x in flags], dtype=bool)
                else:
                    fallback_mask[:] = True
        if delegated:
            fallback_mask[:] = True
        fallback_reasons = []
        for item in head_fallbacks:
            reason = str(item.get("reason") or "component_head_fallback")
            if reason not in fallback_reasons:
                fallback_reasons.append(reason)
        if delegated and not fallback_reasons:
            fallback_reasons.append("delegated_to_released_baseline")
        fallback_status = bool(head_fallbacks or delegated)
        reasons_for_provenance = list(fallback_reasons)
        provenance = {
            "arm": "current_simulator", "ablation": "combined",
            "headCalls": ["currentSimulator"],
            "simulator": "current_simulator_head_unchanged",
            "headSourceVersions": {
                "currentSimulator": _head_source_version(self.current_simulator_head),
            },
            "exposure": exposure_info,
            "donor": {"used": False},
            "discipline": {"status": "from_current_simulator_head", "reasons": []},
            "dependence": {"arm": "current_simulator", "available": False,
                           "applied": False,
                           "reason": "current simulator arm has no dependence restoration"},
            "scenarioCount": int(draw_count),
            "independentEvidence": not delegated,
            "delegatedToReleased": bool(delegated),
            "headFallbacks": copy.deepcopy(head_fallbacks),
        }
        coverage = {
            "status": mpc.STATUS_FALLBACK if fallback_status else mpc.STATUS_USABLE,
            "reason": (reasons_for_provenance[0] if fallback_status and
                       reasons_for_provenance else "current_simulator_arm"),
            "arm": "current_simulator", "ablation": "combined",
            "fallbackMode": self.fallback_mode,
            "fallbackDraws": int(fallback_mask.sum()),
            "dependenceAvailable": False,
        }
        if fallback_status:
            coverage["headFallbackReasons"] = reasons_for_provenance
            coverage["fallbackReason"] = coverage["reason"]
        return {
            "fields": fields, "minutes": minutes, "scenarioIds": scenario_ids,
            "forecastBasis": (
                "current_simulator_head_fallback" if fallback_status
                else "current_simulator_unchanged"),
            "coverage": coverage, "provenance": provenance,
            "sourceFlags": ["current_simulator_head"] * int(draw_count),
            "fallbackFlags": [bool(x) for x in fallback_mask],
            "delegatedToReleased": bool(delegated),
            "headFallbacks": copy.deepcopy(head_fallbacks),
        }

    def _predict_components(self, case, draw_count, seed, weights, context,
                            ctx_sha, metadata):
        ablation = self.ablation
        eligible = eligible_donors(self.donors, case)
        head_calls = []
        exposure_info = None
        n = int(draw_count)
        head_fallbacks = []
        fallback_mask = np.zeros(n, dtype=bool)
        delegated_state = {"delegated": False}

        def note_head(info, *, default_reason=None):
            if not isinstance(info, dict) or not info:
                return
            if info.get("delegatedToReleased"):
                delegated_state["delegated"] = True
            if info.get("status") != mpc.STATUS_FALLBACK and not \
                    info.get("delegatedToReleased"):
                return
            reason = (info.get("reason") or default_reason
                      or f"{info.get('label') or 'component'}_head_fallback")
            entry = {
                "label": info.get("label"),
                "reason": str(reason),
                "delegatedToReleased": bool(info.get("delegatedToReleased")),
                "source": info.get("source"),
                "version": info.get("version"),
                "fallbackMetadata": copy.deepcopy(info.get("fallbackMetadata")),
            }
            head_fallbacks.append(entry)
            flags = info.get("fallbackFlags")
            if isinstance(flags, (list, tuple, np.ndarray)) and len(flags) == n:
                flags = [bool(item) for item in flags]
                if any(flags):
                    fallback_mask[:] = fallback_mask | np.asarray(flags, dtype=bool)
                else:
                    fallback_mask[:] = True
            else:
                fallback_mask[:] = True

        def obtain_exposure(head, label):
            exposure, report = self._obtain_exposure(
                head, case, draw_count, seed, context, ctx_sha, metadata, weights,
                label=label)
            head_info = copy.deepcopy(report.get("headContract") or {})
            if head_info:
                head_info["fallbackFlags"] = list(
                    report.get("fallbackFlags") or head_info.get("fallbackFlags") or [])
                note_head(head_info)
            exposure_info = {
                "source": ("minutes_head" if label == "minutes"
                           else "explicit_baseline_exposure_provider"),
                "sha256": mr.canonical_sha256(exposure),
                "contractVersion": exposure.get("contractVersion"),
                "drawCount": int(exposure["drawCount"]),
                "scenarioCount": int(report["scenarioCount"]),
                "hasPeriodProfiles": bool(report.get("hasPeriodProfiles")),
                "hasFallbackDraws": bool(report.get("hasFallbackDraws")),
                "seed": int(exposure["seed"]),
                "meanGameMinutes": round(float(report["meanGameMinutes"]), 6),
                "headStatus": head_info.get("status"),
                "headFallbackReason": head_info.get("reason"),
            }
            exposure_provenance = (exposure.get("provenance")
                                   if isinstance(exposure.get("provenance"), dict)
                                   else {})
            if isinstance(exposure_provenance.get("documentedCap"), dict):
                exposure_info["documentedCap"] = copy.deepcopy(
                    exposure_provenance["documentedCap"])
            if exposure_provenance.get("capAuthorityStatus") not in (None, ""):
                exposure_info["capAuthorityStatus"] = exposure_provenance.get(
                    "capAuthorityStatus")
            return exposure, exposure_info

        def obtain_fragment(head, exposure, kind):
            fields, info = self._obtain_fragment(
                head, case, exposure, draw_count, seed, context,
                ctx_sha, metadata, weights, kind=kind)
            note_head(info)
            return fields

        def discipline_fields(primary, minutes, stream_label):
            discipline, discipline_meta = _donor_discipline(
                eligible, primary, minutes, case,
                _stream_rng(seed, case["caseId"], "donor", stream_label,
                            "discipline"))
            meta = copy.deepcopy(discipline_meta)
            mask = meta.pop("_fallbackMask", None)
            if meta.get("substitutedDraws", 0) > 0:
                if isinstance(mask, (list, tuple, np.ndarray)) and len(mask) == n:
                    fallback_mask[:] = fallback_mask | np.asarray(
                        [bool(item) for item in mask], dtype=bool)
                else:
                    fallback_mask[:] = True
                head_fallbacks.append({
                    "label": "discipline",
                    "reason": "discipline_missing_substituted",
                    "delegatedToReleased": False,
                    "source": "strictly_earlier_complete_discipline_donors",
                    "version": None,
                    "fallbackMetadata": None,
                })
            return discipline, meta

        def need_donors(purpose):
            if not eligible:
                raise ComponentUnavailableError(
                    f"no strictly-earlier eligible donors available for {purpose}",
                    code="NO_ELIGIBLE_DONORS")
            return eligible

        def donor_binding_fields():
            identity = self.donor_identity
            if not isinstance(identity, dict):
                return {
                    "donorIdentitySha256": None,
                    "donorSourceIdentity": None,
                    "donorAuthoritative": False,
                    "donorEvidenceKind": None,
                    "donorLedgerSha256": None,
                    "donorFitInformationCutoff": None,
                }
            return {
                "donorIdentitySha256": mce.canonical_sha256(identity),
                "donorSourceIdentity": mce.compact_donor_identity(identity),
                "donorAuthoritative": bool(identity.get("authoritative")),
                "donorEvidenceKind": identity.get("evidenceKind"),
                "donorLedgerSha256": identity.get("ledgerSha256"),
                "donorFitInformationCutoff": identity.get(
                    "fitInformationCutoff"),
            }

        def donors_strictly_earlier(selected):
            selected = list(selected or ())
            if not selected:
                return False
            for donor in selected:
                kind = donor.get("availabilityKind")
                if kind is None:
                    kind = mce.classify_availability(
                        donor.get("revisionKnownFrom")
                        or donor.get("knownFrom"))["availabilityKind"]
                if kind != "exact_timestamp":
                    return False
                if donor.get("strictEarlierEligible") is False:
                    return False
                if not donor_available(donor, case):
                    return False
            return True

        if ablation == "combined":
            exposure, exposure_info = obtain_exposure(self.minutes_head, "minutes")
            exposure_sha = exposure_info["sha256"]
            shooting = obtain_fragment(self.shooting_head, exposure, "shooting")
            counts = obtain_fragment(self.counts_head, exposure, "counts")
            head_calls = ["minutes", "shooting", "counts"]
            minutes = np.asarray(exposure["gameMinutes"], dtype=float)
            need_donors("discipline")
            rng = _stream_rng(seed, case["caseId"], "donor", "combined")
            primary = _sample_donors(eligible, minutes, case, rng)
            discipline, discipline_meta = discipline_fields(
                primary, minutes, "combined")
            fields = {**shooting, **counts, **discipline}
            fields["pts"] = 2 * fields["fgm"] + fields["fg3m"] + fields["ftm"]
            donor_info = {
                "used": True, "purpose": "discipline_and_other_terms",
                "eligibleDonorCount": len(eligible),
                "sampledDonorCount": len(primary),
                "selectedDonorCount": len({d["donorId"] for d in primary}),
                "strictlyEarlier": donors_strictly_earlier(primary),
                "strictEarlierAuthority": all(
                    bool(d.get("authoritative"))
                    and not bool(d.get("diagnosticOnly"))
                    for d in primary),
                **donor_binding_fields(),
            }
        elif ablation == "minutes_only":
            exposure, exposure_info = obtain_exposure(self.minutes_head, "minutes")
            exposure_sha = exposure_info["sha256"]
            head_calls = ["minutes"]
            minutes = np.asarray(exposure["gameMinutes"], dtype=float)
            need_donors("intact donor box lines")
            rng = _stream_rng(seed, case["caseId"], "donor", "minutes_only")
            primary = _sample_donors(eligible, minutes, case, rng)
            discipline, discipline_meta = discipline_fields(
                primary, minutes, "minutes_only")
            fields = {
                "pts": np.zeros(draw_count, dtype=np.int64),
                **{field: np.asarray([int(donor["line"][field]) for donor in primary],
                                     dtype=np.int64)
                   for field in CORE_ZERO_FIELDS},
                **discipline,
            }
            fields["pts"] = 2 * fields["fgm"] + fields["fg3m"] + fields["ftm"]
            donor_info = {
                "used": True, "purpose": "intact_box_stats_with_head_exposure",
                "eligibleDonorCount": len(eligible),
                "sampledDonorCount": len(primary),
                "selectedDonorCount": len({d["donorId"] for d in primary}),
                "strictlyEarlier": donors_strictly_earlier(primary),
                "strictEarlierAuthority": all(
                    bool(d.get("authoritative"))
                    and not bool(d.get("diagnosticOnly"))
                    for d in primary),
                **donor_binding_fields(),
            }
        elif ablation == "shooting_only":
            exposure, exposure_info = obtain_exposure(
                self.baseline_exposure_provider, "baseline_exposure")
            exposure_sha = exposure_info["sha256"]
            shooting = obtain_fragment(self.shooting_head, exposure, "shooting")
            head_calls = ["baselineExposure", "shooting"]
            minutes = np.asarray(exposure["gameMinutes"], dtype=float)
            need_donors("donor counts and discipline")
            rng = _stream_rng(seed, case["caseId"], "donor", "shooting_only")
            primary = _sample_donors(eligible, minutes, case, rng)
            discipline, discipline_meta = discipline_fields(
                primary, minutes, "shooting_only")
            donor_counts = {
                field: np.asarray([int(donor["line"][field]) for donor in primary],
                                  dtype=np.int64)
                for field in COUNT_FIELDS
            }
            fields = {**shooting, **donor_counts, **discipline}
            fields["pts"] = 2 * fields["fgm"] + fields["fg3m"] + fields["ftm"]
            donor_info = {
                "used": True, "purpose": "donor_counts_with_shooting_head",
                "eligibleDonorCount": len(eligible),
                "sampledDonorCount": len(primary),
                "selectedDonorCount": len({d["donorId"] for d in primary}),
                "strictlyEarlier": donors_strictly_earlier(primary),
                "strictEarlierAuthority": all(
                    bool(d.get("authoritative"))
                    and not bool(d.get("diagnosticOnly"))
                    for d in primary),
                **donor_binding_fields(),
            }
        elif ablation == "non_shooting_only":
            exposure, exposure_info = obtain_exposure(
                self.baseline_exposure_provider, "baseline_exposure")
            exposure_sha = exposure_info["sha256"]
            counts = obtain_fragment(self.counts_head, exposure, "counts")
            head_calls = ["baselineExposure", "counts"]
            minutes = np.asarray(exposure["gameMinutes"], dtype=float)
            need_donors("donor shooting and discipline")
            rng = _stream_rng(seed, case["caseId"], "donor", "non_shooting_only")
            primary = _sample_donors(eligible, minutes, case, rng)
            discipline, discipline_meta = discipline_fields(
                primary, minutes, "non_shooting_only")
            donor_shooting = {
                field: np.asarray([int(donor["line"][field]) for donor in primary],
                                  dtype=np.int64)
                for field in ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta")
            }
            fields = {**donor_shooting, **counts, **discipline}
            fields["pts"] = 2 * fields["fgm"] + fields["fg3m"] + fields["ftm"]
            donor_info = {
                "used": True, "purpose": "donor_shooting_with_counts_head",
                "eligibleDonorCount": len(eligible),
                "sampledDonorCount": len(primary),
                "selectedDonorCount": len({d["donorId"] for d in primary}),
                "strictlyEarlier": donors_strictly_earlier(primary),
                "strictEarlierAuthority": all(
                    bool(d.get("authoritative"))
                    and not bool(d.get("diagnosticOnly"))
                    for d in primary),
                **donor_binding_fields(),
            }
        else:  # pragma: no cover - validated in __init__
            raise ValueError(f"unsupported ablation: {ablation}")
        fields = {field: np.asarray(fields[field], dtype=np.int64)
                  for field in BOX_FIELDS}
        mr.resolve_component_fields(fields)
        scenario_ids = _validate_scenario_ids(exposure["scenarioIds"], draw_count)
        basis_reason = {
            "combined": "boosted_components_combined",
            "minutes_only": "ablation_minutes_only_head_exposure_donor_stats",
            "shooting_only": "ablation_shooting_only_head_baseline_exposure",
            "non_shooting_only": "ablation_non_shooting_only_head_baseline_exposure",
        }[ablation]
        if self.arm == "residual_dependence":
            basis_reason = "boosted_components_residual_dependence_combined"
        delegated = bool(delegated_state["delegated"])
        fallback_reasons = []
        for item in head_fallbacks:
            reason = str(item.get("reason") or "component_head_fallback")
            if reason not in fallback_reasons:
                fallback_reasons.append(reason)
        if delegated and "delegated_to_released_baseline" not in fallback_reasons:
            fallback_reasons.append("delegated_to_released_baseline")
        fallback_status = bool(head_fallbacks or delegated)
        if fallback_status and delegated:
            fallback_mask[:] = True
        coverage = {
            "status": mpc.STATUS_FALLBACK if fallback_status else mpc.STATUS_USABLE,
            "reason": (fallback_reasons[0] if fallback_reasons else basis_reason),
            "arm": self.arm,
            "ablation": ablation,
            "fallbackMode": self.fallback_mode,
            "fallbackDraws": int(fallback_mask.sum()),
            "headCalls": list(head_calls),
            "disciplineStatus": discipline_meta.get("status"),
            "disciplineReasons": list(discipline_meta.get("reasons") or []),
            "dependenceAvailable": self.arm == "residual_dependence",
        }
        if fallback_status:
            coverage["headFallbackReasons"] = list(fallback_reasons)
            coverage["fallbackReason"] = coverage["reason"]
            coverage["headFallbacks"] = copy.deepcopy(head_fallbacks)
        provenance = {
            "arm": self.arm, "ablation": ablation,
            "headCalls": list(head_calls),
            "exposure": exposure_info,
            "exposureSha256": exposure_sha,
            "donor": donor_info,
            "discipline": discipline_meta,
            "dependence": {
                "arm": self.arm, "available": False, "applied": False,
                "reason": ("not_requested_for_independent_arm"
                           if self.arm != "residual_dependence"
                           else "pending_dependence_estimation"),
                "mode": self.dependence_mode,
            },
            "scenarioCount": int(draw_count),
            "rowSemantics": "one coherent box line per shared exposure draw",
            "independentEvidence": not delegated,
            "delegatedToReleased": bool(delegated),
        }
        if fallback_status:
            provenance["headFallbacks"] = copy.deepcopy(head_fallbacks)
            provenance["fallbackReason"] = coverage["reason"]
        return {
            "fields": fields, "minutes": minutes, "scenarioIds": scenario_ids,
            "forecastBasis": (
                "component_head_fallback" if fallback_status and
                self.arm not in ("residual_dependence",)
                else basis_reason),
            "coverage": coverage, "provenance": provenance,
            "sourceFlags": [f"{ablation}_head_scenario"] * int(draw_count),
            "fallbackFlags": [bool(item) for item in fallback_mask],
            "delegatedToReleased": bool(delegated),
            "headFallbacks": copy.deepcopy(head_fallbacks),
        }

    def _predict_dependence(self, case, draw_count, seed, weights, context, ctx_sha,
                            metadata):
        payload = self._predict_components(
            case, draw_count, seed, weights, context, ctx_sha, metadata)
        minutes = np.asarray(payload["minutes"], dtype=float)
        reference_minutes = float(np.median(minutes)) if len(minutes) else 0.0
        if self.dependence_mode == "donor_rank":
            eligible = eligible_donors(self.donors, case)
            correlation, estimate = estimate_donor_rank_correlation(
                eligible, case=case, reference_minutes=reference_minutes,
                min_rows=self.min_donor_rows, shrinkage=self.shrinkage,
                eig_floor=self.eig_floor, seed=seed)
        else:
            cache_key = (str(case.get("origin")), _day(case.get("targetDate")),
                         int(seed), self.dependence_mode, self.shrinkage,
                         self.eig_floor, self.min_oof_rows,
                         self.dependence_require_authoritative)
            if cache_key not in self._residual_cache:
                if len(self._residual_cache) > 128:
                    self._residual_cache.clear()
                self._residual_cache[cache_key] = estimate_oof_residual_correlation(
                    self.oof_residual_rows, as_of_origin=case["origin"],
                    as_of_target_date=case["targetDate"],
                    min_rows=self.min_oof_rows, shrinkage=self.shrinkage,
                    eig_floor=self.eig_floor, seed=seed,
                    require_authoritative=self.dependence_require_authoritative)
            correlation, estimate = self._residual_cache[cache_key]
        estimate = copy.deepcopy(estimate)
        if correlation is None or not estimate.get("available"):
            dependence = {
                "arm": "residual_dependence", "mode": self.dependence_mode,
                "available": False, "applied": False,
                "reason": estimate.get("reason") or "DEPENDENCE_UNAVAILABLE",
                "independentReferenceRetained": True,
                "estimate": estimate,
                "note": ("insufficient strictly-earlier residual/donor coverage; "
                         "independent conditional-head reference retained"),
            }
            payload["provenance"]["dependence"] = dependence
            payload["coverage"]["dependenceAvailable"] = False
            payload["coverage"]["dependenceReason"] = dependence["reason"]
            payload["forecastBasis"] = (
                "boosted_components_combined_independent_reference_"
                "dependence_unavailable")
            payload["sourceFlags"] = [
                "combined_head_scenario_dependence_unavailable"
            ] * int(draw_count)
            return payload
        try:
            reordered, copula_meta = apply_dependence_copula(
                payload["fields"], payload["minutes"], correlation,
                channels=DEPENDENCE_CHANNELS, seed=seed, case_id=case["caseId"])
        except ComponentUnavailableError as error:
            if error.code != "SCIPY_UNAVAILABLE":
                raise
            estimate["available"] = False
            estimate["reason"] = error.code
            estimate.pop("correlation", None)
            dependence = {
                "arm": "residual_dependence", "mode": self.dependence_mode,
                "available": False, "applied": False, "reason": error.code,
                "independentReferenceRetained": True, "estimate": estimate,
            }
            payload["provenance"]["dependence"] = dependence
            payload["coverage"]["dependenceAvailable"] = False
            payload["coverage"]["dependenceReason"] = error.code
            payload["forecastBasis"] = (
                "boosted_components_combined_independent_reference_"
                "dependence_unavailable")
            payload["sourceFlags"] = [
                "combined_head_scenario_dependence_unavailable"
            ] * int(draw_count)
            return payload
        payload["fields"] = reordered
        payload["provenance"]["dependence"] = {
            "arm": "residual_dependence", "mode": self.dependence_mode,
            "available": True, "applied": True,
            "independentReferenceRetained": False,
            "estimate": estimate, "copula": copula_meta,
        }
        payload["coverage"]["dependenceAvailable"] = True
        payload["coverage"]["dependenceApplied"] = True
        payload["coverage"]["dependenceMode"] = self.dependence_mode
        if payload["coverage"].get("status") != mpc.STATUS_FALLBACK:
            payload["coverage"]["reason"] = (
                "boosted_components_residual_dependence_combined")
        payload["sourceFlags"] = [
            f"combined_residual_dependence_{self.dependence_mode}"
        ] * int(draw_count)
        if payload["coverage"].get("status") != mpc.STATUS_FALLBACK:
            payload["forecastBasis"] = "boosted_components_residual_dependence_combined"
        return payload

    # ------------------------------------------------------------------
    def _source_versions_for(self, case):
        versions = {
            "featureVersion": case["featureVersion"],
            "exposureContractVersion": mr.EXPOSURE_CONTRACT_VERSION,
            "componentContractVersion": mr.COMPONENT_CONTRACT_VERSION,
            "outputContractVersion": mr.OUTPUT_CONTRACT_VERSION,
            "replayVersion": mr.REPLAY_VERSION,
            "composerVersion": COMPOSER_VERSION,
            "headAdapterContract": HEAD_ADAPTER_CONTRACT,
            "dependenceContract": DEPENDENCE_CONTRACT,
            "evidenceKind": self.evidence_kind,
            "minutesHead": _head_source_version(self.minutes_head),
            "shootingHead": _head_source_version(self.shooting_head),
            "countsHead": _head_source_version(self.counts_head),
            "currentSimulatorHead": _head_source_version(self.current_simulator_head),
            "baselineExposureProvider": _head_source_version(
                self.baseline_exposure_provider),
            "donorSource": (
                str(self.donor_identity.get("source"))
                if isinstance(self.donor_identity, dict)
                and self.donor_identity.get("source") not in (None, "")
                else "strictly_earlier_played_outcomes"),
        }
        if isinstance(self.donor_identity, dict):
            versions["donorIdentitySha256"] = mce.canonical_sha256(
                self.donor_identity)
            versions["donorAuthoritative"] = (
                "true" if self.donor_identity.get("authoritative") else "false")
            versions["donorEvidenceKind"] = str(
                self.donor_identity.get("evidenceKind") or "unspecified")
            if self.donor_identity.get("ledgerSha256"):
                versions["donorLedgerSha256"] = str(
                    self.donor_identity["ledgerSha256"])
            if self.donor_identity.get("fitInformationCutoff") not in (None, ""):
                versions["donorFitInformationCutoff"] = str(
                    self.donor_identity["fitInformationCutoff"])
        for key, value in self.source_versions.items():
            versions[str(key)] = str(value)
        return versions

    def _finalize_output(self, case, payload, draw_count, seed, weights,
                         context_sha):
        try:
            fields = mr.resolve_component_fields({
                field: np.asarray(payload["fields"][field], dtype=np.int64)
                for field in BOX_FIELDS
            })["fields"]
        except sl.ScoringLineError as exc:
            raise ValueError(str(exc)) from exc
        box = {field: [int(value) for value in np.asarray(fields[field]).tolist()]
               for field in BOX_FIELDS}
        n = int(draw_count)
        minutes = _validate_minutes(payload.get("minutes"), n)
        scenario_ids = _validate_scenario_ids(payload["scenarioIds"], n)
        fallback_flags = payload.get("fallbackFlags") or [False] * n
        if len(fallback_flags) != n or not all(isinstance(x, (bool, np.bool_))
                                               for x in fallback_flags):
            raise ValueError("fallbackFlags must be aligned booleans")
        source_flags = payload.get("sourceFlags") or ["component_scenario"] * n
        if len(source_flags) != n or any(not isinstance(x, str) or not x
                                         for x in source_flags):
            raise ValueError("sourceFlags must be aligned nonempty strings")
        scoring_version = model_module.scoring_version(weights)
        try:
            score_draws = sl.score_box_arrays(
                fields, weights, minutes=minutes,
                context="components output box draws")
        except sl.ScoringLineError as exc:
            raise ValueError(str(exc)) from exc
        score_draws = [float(value) for value in np.asarray(score_draws)]
        if not all(math.isfinite(value) for value in score_draws):
            raise ValueError("scored box draws contain non-finite values")
        try:
            paired = thresholds_module.forecast_statistics(
                score_draws, [float(value) for value in minutes],
                scoring_version=scoring_version, model_version=COMPOSER_VERSION,
                issued_at=str(case.get("origin")))
        except Exception as error:  # keep paired metadata failure explicit
            raise ValueError(f"paired threshold output failed: {error}") from error
        paired = _json_safe(paired)
        fallback_draws = sum(1 for item in fallback_flags if bool(item))
        coverage_out = copy.deepcopy(payload["coverage"])
        delegated = bool(
            payload.get("delegatedToReleased")
            or coverage_out.get("delegatedToReleased"))
        if str(coverage_out.get("status", "")).casefold() == mpc.STATUS_FALLBACK \
                or fallback_draws > 0 or delegated:
            contract_status = mpc.STATUS_FALLBACK
        else:
            contract_status = mpc.STATUS_USABLE
        if contract_status == mpc.STATUS_FALLBACK and fallback_draws == 0:
            fallback_flags = [True] * n
            fallback_draws = n
        scoring_identity = mpc.scoring_identity(scoring_version, weights)
        box_line_policy = (
            "complete_coherent_16_field_box_lines_with_aligned_minutes")
        fallback_reason = str(
            coverage_out.get("reason") or payload.get("forecastBasis")
            or "component_fallback")
        donor_identity = self.donor_identity if isinstance(
            self.donor_identity, dict) else None
        donor_binding = {
            "donorIdentitySha256": (mce.canonical_sha256(donor_identity)
                                    if donor_identity is not None else None),
            "donorSourceIdentity": (mce.compact_donor_identity(donor_identity)
                                    if donor_identity is not None else None),
            "donorAuthoritative": bool(
                donor_identity and donor_identity.get("authoritative")),
            "donorEvidenceKind": (donor_identity.get("evidenceKind")
                                  if donor_identity else None),
            "donorLedgerSha256": (
                donor_identity.get("ledgerSha256")
                if donor_identity else None),
            "donorFitInformationCutoff": (
                donor_identity.get("fitInformationCutoff")
                if donor_identity else None),
        }
        provenance = {
            "source": self.candidateId,
            "version": self.candidateVersion,
            "composerVersion": COMPOSER_VERSION,
            "modelVersion": COMPOSER_VERSION,
            "experimentVersion": COMPOSER_VERSION,
            "headAdapterContract": HEAD_ADAPTER_CONTRACT,
            "dependenceContract": DEPENDENCE_CONTRACT,
            "evidenceKind": self.evidence_kind,
            "activationStatus": "inactive_experimental",
            "defaultForecastChanged": False,
            "arm": self.arm,
            "ablation": self.ablation,
            "fallbackMode": self.fallback_mode,
            "fallback": bool(fallback_draws),
            "fallbackDraws": int(fallback_draws),
            "scoringIdentity": scoring_identity,
            "boxLinePolicy": box_line_policy,
            "usableDrawCount": n,
            "fallbackProvenance": {
                "fallback": bool(fallback_draws),
                "fallbackDraws": int(fallback_draws),
                "mode": self.fallback_mode,
                "coverageStatus": coverage_out.get("status"),
                "coverageReason": coverage_out.get("reason"),
                "forecastBasis": str(payload["forecastBasis"]),
            },
            "featureContextSha256": context_sha,
            "scenarioCount": n,
            "headSourceVersions": {
                "minutes": _head_source_version(self.minutes_head),
                "shooting": _head_source_version(self.shooting_head),
                "counts": _head_source_version(self.counts_head),
                "currentSimulator": _head_source_version(self.current_simulator_head),
                "baselineExposure": _head_source_version(
                    self.baseline_exposure_provider),
            },
            "experimentalNote": EXPERIMENT_NOTE,
            "pairedOutputsVersion": COMPOSER_VERSION,
            "scoringRequiresMinutes": bool(sl.requires_minutes(weights)),
            "fitInfo": copy.deepcopy(self._fit_info),
            "donorIdentitySha256": donor_binding["donorIdentitySha256"],
            "donorSourceIdentity": copy.deepcopy(
                donor_binding["donorSourceIdentity"]),
            "donorAuthoritative": donor_binding["donorAuthoritative"],
            "donorEvidenceKind": donor_binding["donorEvidenceKind"],
            "donorLedgerSha256": donor_binding["donorLedgerSha256"],
            "donorFitInformationCutoff": donor_binding[
                "donorFitInformationCutoff"],
            **copy.deepcopy(payload.get("provenance") or {}),
        }
        fallback_meta = None
        coverage_out["usableDrawCount"] = n
        coverage_out["scoringVersion"] = scoring_version
        coverage_out["scoringIdentity"] = scoring_identity
        coverage_out["boxLinePolicy"] = box_line_policy
        if contract_status == mpc.STATUS_FALLBACK:
            fallback_meta = mpc.build_fallback_metadata(
                source=self.candidateId, version=COMPOSER_VERSION,
                reason=fallback_reason, usable_draw_count=n,
                scoring_version=scoring_version, scoring_weights=weights,
                delegated_to_released=delegated,
                extra={
                    "boxLinePolicy": box_line_policy,
                    "fallbackMode": self.fallback_mode,
                    "fallbackDraws": int(fallback_draws),
                    "componentUnavailableReason": coverage_out.get(
                        "componentUnavailableReason"),
                    "headFallbacks": copy.deepcopy(
                        payload.get("headFallbacks")
                        or (payload.get("provenance") or {}).get("headFallbacks")
                        or []),
                    "disciplineStatus": (payload.get("provenance") or {}).get(
                        "discipline", {}).get("status"),
                    "disciplineReasons": list(
                        (payload.get("provenance") or {}).get(
                            "discipline", {}).get("reasons") or []),
                    "dependence": copy.deepcopy(
                        (payload.get("provenance") or {}).get("dependence")),
                    "scoringIdentity": scoring_identity,
                    "candidateId": self.candidateId,
                    "candidateVersion": self.candidateVersion,
                    "composerVersion": COMPOSER_VERSION,
                    "arm": self.arm,
                    "ablation": self.ablation,
                    "donorIdentitySha256": donor_binding["donorIdentitySha256"],
                    "donorSourceIdentity": copy.deepcopy(
                        donor_binding["donorSourceIdentity"]),
                    "donorAuthoritative": donor_binding["donorAuthoritative"],
                    "donorEvidenceKind": donor_binding["donorEvidenceKind"],
                    "donorLedgerSha256": donor_binding["donorLedgerSha256"],
                    "donorFitInformationCutoff": donor_binding[
                        "donorFitInformationCutoff"],
                })
            coverage_out["fallback"] = copy.deepcopy(fallback_meta)
            coverage_out["fallbackSource"] = self.candidateId
            coverage_out["fallbackVersion"] = COMPOSER_VERSION
            coverage_out["fallbackReason"] = fallback_reason
            coverage_out["fallbackDraws"] = int(fallback_draws)
            provenance["fallback"] = True
            provenance["fallbackDraws"] = int(fallback_draws)
            provenance["fallbackMetadata"] = copy.deepcopy(fallback_meta)
            provenance["fallbackReason"] = fallback_reason
            provenance["delegatedToReleased"] = bool(delegated)
            provenance["independentEvidence"] = not delegated
        else:
            provenance["delegatedToReleased"] = False
            provenance["independentEvidence"] = True
        output = {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "league": case.get("league") or "unknown",
            "scoringVersion": scoring_version,
            "featureVersion": case["featureVersion"],
            "origin": case["origin"],
            "gameId": str(case["gameId"]),
            "playerId": str(case["playerId"]),
            "outputKind": self.outputKind,
            "forecastBasis": str(payload["forecastBasis"]),
            "coverage": _json_safe(coverage_out),
            "donorEvidenceBinding": _json_safe(donor_binding),
            "trainingCutoff": self._effective_training_cutoff(),
            "fitManifest": (copy.deepcopy(self.fit_manifest)
                            if isinstance(self.fit_manifest, dict) else None),
            "sourceVersions": self._source_versions_for(case),
            "seed": int(seed),
            "scenarioIds": scenario_ids,
            "boxScoreDraws": box,
            "scoreDraws": score_draws,
            "minutesDraws": [float(value) for value in minutes],
            "fallbackFlags": [bool(value) for value in fallback_flags],
            "sourceFlags": list(source_flags),
            "featureContextSha256": context_sha,
            "arm": self.arm,
            "ablation": self.ablation,
            "experimental": True,
            "defaultForecastChanged": False,
            "evidenceKind": self.evidence_kind,
            "delegatedToReleased": bool(delegated),
            "fallback": contract_status == mpc.STATUS_FALLBACK,
            "summary": {
                "modelVersion": COMPOSER_VERSION,
                "experimentVersion": COMPOSER_VERSION,
                "fptsQuantiles": model_module.quantiles(np.asarray(score_draws)),
                "minutesQuantiles": model_module.quantiles(minutes),
                "forecastBasis": str(payload["forecastBasis"]),
                "fallbackDraws": sum(1 for item in fallback_flags if bool(item)),
                "contractStatus": contract_status,
            },
            "provenance": _json_safe(provenance),
            "pairedOutputs": paired,
        }
        if fallback_meta is not None:
            output["fallbackMetadata"] = _json_safe(fallback_meta)
        outcome = mpc.build_prediction_outcome(
            output, status=contract_status, reason=fallback_reason,
            fallback_metadata=fallback_meta, usable_draw_count=n,
            scoring_version=scoring_version, scoring_weights=weights,
            provenance=provenance)
        mpc.validate_prediction_outcome(
            outcome, output=output, expected_draw_count=n)
        output["predictionOutcome"] = _json_safe(outcome)
        mr.validate_candidate_output(
            output, case, draw_count=n, scoring_weights=weights,
            expected_seed=int(seed), allow_rescore=False)
        return _json_safe(output)

    def _empirical_fallback_output(self, case, draw_count, seed, weights,
                                   context_sha, component_reason):
        n = int(draw_count)
        eligible = eligible_donors(self.donors, case)
        full_pool = [donor for donor in eligible
                     if donor.get("disciplineComplete") and
                     all(field in donor["line"] for field in BOX_FIELDS)]
        if not full_pool:
            raise ComponentUnavailableError(
                "empirical donor fallback unavailable: no strictly-earlier "
                "complete donor line exists",
                code="ALL_EMPIRICAL_FALLBACK_UNAVAILABLE")
        origin_day = _day(case.get("origin"))
        target_role = _case_role_target(case)
        # Role-weighted recency selection; every selected line is complete.
        base_weights = []
        for donor in full_pool:
            try:
                days = max(0, (datetime.fromisoformat(origin_day).date() -
                               datetime.fromisoformat(donor["targetDate"]).date()).days)
            except ValueError:
                days = 0
            recency = math.exp(-days / 60.0)
            base_weights.append(_donor_role_weight(donor, target_role) * recency)
        weights_array = np.asarray(base_weights, dtype=float)
        if not np.all(np.isfinite(weights_array)) or weights_array.sum() <= 0:
            weights_array = np.ones(len(full_pool), dtype=float)
        weights_array = weights_array / weights_array.sum()
        rng = _stream_rng(seed, case["caseId"], "all-empirical-donor-fallback")
        chosen = []
        cumulative = np.cumsum(weights_array)
        for _ in range(n):
            index = int(np.searchsorted(cumulative, float(rng.random()),
                                        side="right"))
            chosen.append(full_pool[min(index, len(full_pool) - 1)])
        fields = {field: np.asarray([int(donor["line"][field]) for donor in chosen],
                                    dtype=np.int64)
                  for field in BOX_FIELDS}
        fields["pts"] = 2 * fields["fgm"] + fields["fg3m"] + fields["ftm"]
        minutes = np.asarray([float(donor["minutes"]) for donor in chosen], dtype=float)
        scenario_ids = _standard_scenario_ids(case, n)
        strict_chosen = bool(chosen) and all(
            (donor.get("availabilityKind") or (mce.classify_availability(
                donor.get("revisionKnownFrom")
                or donor.get("knownFrom"))["availabilityKind"]) )
            == "exact_timestamp"
            and donor.get("strictEarlierEligible") is not False
            and donor_available(donor, case)
            for donor in chosen)
        identity = self.donor_identity if isinstance(
            self.donor_identity, dict) else None
        donor_binding = {
            "donorIdentitySha256": (mce.canonical_sha256(identity)
                                    if identity is not None else None),
            "donorSourceIdentity": (mce.compact_donor_identity(identity)
                                    if identity is not None else None),
            "donorAuthoritative": bool(identity and identity.get("authoritative")),
            "donorEvidenceKind": (identity.get("evidenceKind")
                                  if identity else None),
            "donorLedgerSha256": identity.get("ledgerSha256") if identity else None,
            "donorFitInformationCutoff": (identity.get("fitInformationCutoff")
                                          if identity else None),
        }
        coverage = {
            "status": "fallback",
            "reason": "all_empirical_donor_fallback",
            "componentUnavailableReason": str(component_reason),
            "fallbackMode": "empirical_donor",
            "fallbackDraws": n,
            "donorPoolCount": len(full_pool),
            "strictlyEarlier": strict_chosen,
            **donor_binding,
        }
        provenance = {
            "fallback": True,
            "fallbackBasis": "all_empirical_donor_complete_lines",
            "componentUnavailableReason": str(component_reason),
            "donor": {
                "used": True, "purpose": "all_empirical_donor_fallback",
                "eligibleDonorCount": len(eligible),
                "completeDonorPoolCount": len(full_pool),
                "selectedDonorCount": len({d["donorId"] for d in chosen}),
                "strictlyEarlier": strict_chosen,
                "strictEarlierAuthority": all(
                    bool(d.get("authoritative"))
                    and not bool(d.get("diagnosticOnly"))
                    for d in chosen),
                "selection": "role-weighted recency donor sampling",
                **donor_binding,
            },
            "exposure": None,
            "discipline": {"status": "intact_historical_donor", "reasons": []},
            "dependence": {
                "arm": self.arm, "available": False, "applied": False,
                "reason": "all_empirical_donor_fallback",
            },
            "scenarioCount": n,
        }
        payload = {
            "fields": fields, "minutes": minutes, "scenarioIds": scenario_ids,
            "forecastBasis": "empirical_donor_fallback",
            "coverage": coverage, "provenance": provenance,
            "sourceFlags": ["all_empirical_donor_fallback"] * n,
            "fallbackFlags": [True] * n,
            "delegatedToReleased": False,
            "headFallbacks": [],
        }
        if not context_sha:
            context_sha = mr.canonical_sha256({
                "caseId": case.get("caseId"),
                "featureContextUnavailable": True,
                "componentUnavailableReason": str(component_reason),
            })
        return self._finalize_output(case, payload, n, seed, weights, context_sha)

    def predict(self, case, draw_count=320, seed=None, scoring_weights=None,
                metadata=None):
        weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
        n = int(draw_count)
        if n <= 0:
            raise ValueError("draw_count must be positive")
        if seed is None:
            seed = case.get("seed", 0)
        seed = int(seed)
        if seed < 0:
            raise ValueError("seed must be non-negative")
        clean_case = _sanitize_case(case)
        feature_error = None
        context = None
        try:
            context = build_feature_context(clean_case)
        except Exception as error:
            feature_error = error
        ctx_sha = feature_context_sha256(context) if context is not None else None
        effective_cutoff = self._effective_training_cutoff()
        try:
            cutoff_day = date.fromisoformat(str(effective_cutoff)[:10])
        except (TypeError, ValueError):
            cutoff_day = None
        try:
            target_day = date.fromisoformat(
                str(clean_case.get("targetDate", ""))[:10])
        except (TypeError, ValueError):
            target_day = None
        if cutoff_day is not None and target_day is not None and \
                target_day <= cutoff_day and self.fallback_mode != "empirical_donor":
            raise ComponentUnavailableError(
                f"target date {target_day.isoformat()} is not after fit "
                f"cutoff {cutoff_day.isoformat()}",
                code="STALE_FIT_CUTOFF")
        try:
            self._validate_prediction_evidence(clean_case)
        except mr.ConsumerEvidenceError as error:
            return self._excluded_output(
                clean_case, error, n, seed, weights)
        try:
            if feature_error is not None:
                raise ComponentUnavailableError(
                    f"invalid or missing pregame features: {feature_error}",
                    code="INVALID_FEATURES")
            if self.arm == "current_simulator":
                payload = self._predict_current(
                    clean_case, n, seed, weights, context, ctx_sha, metadata)
            elif self.arm == "residual_dependence":
                payload = self._predict_dependence(
                    clean_case, n, seed, weights, context, ctx_sha, metadata)
            else:
                payload = self._predict_components(
                    clean_case, n, seed, weights, context, ctx_sha, metadata)
        except ComponentUnavailableError as error:
            if self.fallback_mode == "empirical_donor":
                return self._empirical_fallback_output(
                    clean_case, n, seed, weights, ctx_sha,
                    error.code or str(error))
            raise
        return self._finalize_output(
            clean_case, payload, n, seed, weights, ctx_sha)


# ---------------------------------------------------------------------------
# Fixture wiring, task 8 export and experimental CLI
DEFAULT_FIXTURE_PATH = (Path(__file__).resolve().parent / "fixtures" /
                        "part2_task1" / "feature_fixture.json")
# Fixture/mock composer artifacts are still labelled non-real evidence, but
# carry an explicit simulated point-in-time cutoff strictly before the first
# fixture validation origin so consumer evidence validation can accept or
# reject them on the same rules as fitted artifacts.
FIXTURE_TRAINING_CUTOFF = "2027-01-02"


def _load_package(package_or_path):
    if isinstance(package_or_path, dict):
        mf.validate_fixture_package(package_or_path)
        return package_or_path
    return mf.load_fixture_package(package_or_path)


def build_fixture_candidate(package, *, donors=None, arm="independent_heads",
                            ablation="combined", dependence_mode="donor_rank",
                            fallback_mode="exclude",
                            candidate_version=CANDIDATE_VERSION,
                            min_oof_rows=30, min_donor_rows=12,
                            shrinkage=0.5, eig_floor=1e-6):
    """Build the fixture/mock head composer for contract and replay audits."""
    package = _load_package(package)
    if donors is None:
        donors = donor_pool_from_fixture_package(package)
    fixture_sha = mr.canonical_sha256(package)
    return ComponentsCandidate(
        minutes_head=FixtureMinutesHead(),
        shooting_head=FixtureShootingHead(),
        counts_head=FixtureCountsHead(),
        current_simulator_head=FixtureCurrentSimulatorHead(),
        baseline_exposure_provider=FixtureBaselineMinutesHead(),
        donors=donors,
        arm=arm, ablation=ablation, dependence_mode=dependence_mode,
        fallback_mode=fallback_mode,
        candidate_version=candidate_version,
        evidence_kind="fixture_mock",
        training_cutoff=FIXTURE_TRAINING_CUTOFF,
        source_versions={
            "fixtureVersion": str(package.get("fixtureVersion")),
            "fixtureSha256": fixture_sha,
            "headImplementation": "fixture_mock_heads",
            "realHeadsPendingIntegration": "true",
        },
        shrinkage=shrinkage, eig_floor=eig_floor,
        min_oof_rows=min_oof_rows, min_donor_rows=min_donor_rows)


def _compact_replay_summary(result, *, arm, ablation, dependence_mode):
    def compact_summary(summary):
        if not summary:
            return summary
        return {
            "cases": summary.get("cases"),
            "weightSum": summary.get("weightSum"),
            "distinctOutcomes": summary.get("distinctOutcomes"),
            "metrics": summary.get("metrics"),
            "strictBeatBrierByThreshold": summary.get("strictBeatBrierByThreshold"),
            "componentMetrics": summary.get("componentMetrics"),
            "minutesMetrics": summary.get("minutesMetrics"),
        }

    baseline = result.get("baselineComparison")
    compact_baseline = None
    if baseline:
        compact_baseline = {
            "commonScoredCases": baseline.get("commonScoredCases"),
            "metricDifferences": baseline.get("metricDifferences"),
            "pairedBootstrap": baseline.get("pairedBootstrap"),
        }
    return {
        "replayVersion": result.get("replayVersion"),
        "candidateId": result.get("candidateId"),
        "candidateVersion": result.get("candidateVersion"),
        "arm": arm,
        "ablation": ablation,
        "dependenceMode": dependence_mode if arm == "residual_dependence" else None,
        "evidenceKind": "fixture_mock",
        "realHeadsPendingIntegration": True,
        "activationStatus": "inactive_experimental",
        "scoringVersion": result.get("scoringVersion"),
        "drawCount": result.get("drawCount"),
        "evaluationMode": result.get("evaluationMode"),
        "evaluationSplits": result.get("evaluationSplits"),
        "caseCounts": result.get("caseCounts"),
        "statusCounts": result.get("statusCounts"),
        "fallbackReasons": result.get("fallbackReasons"),
        "excludedReasons": result.get("excludedReasons"),
        "thresholds": result.get("thresholds"),
        "thresholdProvenance": result.get("thresholdProvenance"),
        "metrics": {
            "pooledScored": compact_summary(result.get("metrics", {}).get("pooledScored")),
            "usable": compact_summary(result.get("metrics", {}).get("usable")),
            "fallback": compact_summary(result.get("metrics", {}).get("fallback")),
        },
        "baselineComparison": compact_baseline,
        "rawStorage": result.get("rawStorage"),
    }


def run_fixture_components(package_or_path, *, draw_count=32,
                           bootstrap_replicates=10, arms=None, ablations=None,
                           league_keys=("fixture_primary", "fixture_alternate",
                                        "fixture_minute"),
                           dependence_mode="donor_rank", fallback_mode="exclude",
                           export_dir=None, export_arm="independent_heads",
                           export_ablation="combined"):
    """Run fixture/mock component arms and ablations on all three fixture leagues."""
    package = _load_package(package_or_path)
    arms = list(arms or ARMS)
    ablations = list(ablations or ABLATIONS)
    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"unsupported arm: {arm!r}")
    for ablation in ablations:
        if ablation not in ABLATIONS:
            raise ValueError(f"unsupported ablation: {ablation!r}")
    if "residual_dependence" in arms and "combined" not in ablations:
        raise ValueError(
            "residual_dependence arm requires the combined ablation to be requested")
    donors = donor_pool_from_fixture_package(package)
    fixture_summary = mf.validate_fixture_package(package)
    runs = {}
    total_case_runs = 0
    for league_key in league_keys:
        if league_key not in package.get("leagues", {}):
            raise ValueError(f"unknown fixture league: {league_key!r}")
        dataset = mf.build_fixture_dataset(package, league_key)
        league = package["leagues"][league_key]
        weights = dict(league["weights"])
        scoring_version = league["scoringVersion"]
        league_runs = {}
        combos = []
        for arm in arms:
            if arm == "current_simulator":
                combos.append((arm, "combined"))
            elif arm == "independent_heads":
                combos.extend((arm, ablation) for ablation in ablations)
            elif arm == "residual_dependence" and "combined" in ablations:
                combos.append((arm, "combined"))
        for arm, ablation in combos:
            candidate = build_fixture_candidate(
                package, donors=donors, arm=arm, ablation=ablation,
                dependence_mode=dependence_mode, fallback_mode=fallback_mode)
            replay = mr.run_replay(
                candidate, cases=dataset["cases"], outcomes=dataset["outcomes"],
                evaluation_split="fixture_validation", training_split="training",
                draw_count=int(draw_count), scoring_weights=weights,
                scoring_version=scoring_version,
                league=league["leagueId"],
                bootstrap_replicates=int(bootstrap_replicates),
                include_case_lists=False, fit=True,
                metadata={"evidenceKind": "fixture_mock",
                          "arm": arm, "ablation": ablation})
            key = f"arm={arm}|ablation={ablation}"
            league_runs[key] = _compact_replay_summary(
                replay, arm=arm, ablation=ablation,
                dependence_mode=dependence_mode)
            total_case_runs += len(dataset["cases"])
        runs[league_key] = {
            "leagueId": league["leagueId"],
            "scoringVersion": scoring_version,
            "caseCount": len(dataset["cases"]),
            "outcomeCount": len(dataset["outcomes"]),
            "runs": league_runs,
        }
    result = {
        "command": "components-fixture",
        "composerVersion": COMPOSER_VERSION,
        "candidateId": CANDIDATE_ID,
        "candidateVersion": CANDIDATE_VERSION,
        "headAdapterContract": HEAD_ADAPTER_CONTRACT,
        "dependenceContract": DEPENDENCE_CONTRACT,
        "evidenceKind": "fixture_mock",
        "realHeadsPendingIntegration": True,
        "realHeadCompositionPending": ["ml_minutes.py", "ml_shooting.py",
                                       "ml_counts.py"],
        "activationStatus": "inactive_experimental",
        "defaultForecastChanged": False,
        "fixture": {
            "fixtureVersion": package.get("fixtureVersion"),
            "fixtureSha256": fixture_summary["fixtureSha256"],
            "targetDates": fixture_summary.get("targetDates"),
            "scenarioTypes": fixture_summary.get("scenarioTypes"),
        },
        "heads": {
            "minutes": _head_source_version(FixtureMinutesHead()),
            "baselineExposure": _head_source_version(FixtureBaselineMinutesHead()),
            "shooting": _head_source_version(FixtureShootingHead()),
            "counts": _head_source_version(FixtureCountsHead()),
            "currentSimulator": _head_source_version(FixtureCurrentSimulatorHead()),
            "evidenceKind": "fixture_mock",
        },
        "drawCount": int(draw_count),
        "bootstrapReplicates": int(bootstrap_replicates),
        "dependenceMode": dependence_mode,
        "fallbackMode": fallback_mode,
        "donorPoolCount": len(donors),
        "runs": runs,
        "totalCasePredictions": total_case_runs,
        "notes": [
            "Fixture/mock evidence only; no real task 4-6 head was present or called.",
            "No real-head performance, component selection, or activation gate claim is made.",
            "Default forecast remains unchanged and this candidate stays inactive.",
            "Real-head composition, ablation replay and development prediction export "
            "remain pending integration of ml_minutes.py, ml_shooting.py and ml_counts.py.",
        ],
    }
    if export_dir is not None:
        result["task8Export"] = export_predictions_artifacts(
            export_dir, package, arm=export_arm, ablation=export_ablation,
            dependence_mode=dependence_mode, fallback_mode=fallback_mode,
            draw_count=int(draw_count))
    return _json_safe(result)


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")
    return path


def export_predictions_artifacts(directory, package_or_path, *,
                                 league_keys=("fixture_primary", "fixture_alternate",
                                              "fixture_minute"),
                                 arm="independent_heads", ablation="combined",
                                 dependence_mode="donor_rank", fallback_mode="exclude",
                                 draw_count=32):
    """Export compact fixture/mock predictions + candidate/fit manifests for task 8.

    These artifacts are explicitly labelled ``fixture_mock`` and must be
    replaced by real-head development predictions after task 4-6 integration
    before any task 8 ensemble weight fitting or validation.
    """
    package = _load_package(package_or_path)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    donors = donor_pool_from_fixture_package(package)
    fixture_sha = mr.canonical_sha256(package)
    arrays = {}
    league_payloads = {}
    case_metadata = {}
    case_order = {}
    for league_key in league_keys:
        if league_key not in package.get("leagues", {}):
            raise ValueError(f"unknown fixture league: {league_key!r}")
        dataset = mf.build_fixture_dataset(package, league_key)
        league = package["leagues"][league_key]
        weights = dict(league["weights"])
        candidate = build_fixture_candidate(
            package, donors=donors, arm=arm, ablation=ablation,
            dependence_mode=dependence_mode, fallback_mode=fallback_mode)
        candidate.fit([], {}, training_cutoff=FIXTURE_TRAINING_CUTOFF)
        cases = list(dataset["cases"])
        skipped = [case for case in cases
                   if (case.get("coverage") or {}).get("statusOverride")]
        simulated_cases = [case for case in cases
                           if not (case.get("coverage") or {}).get("statusOverride")]
        ids = [case["caseId"] for case in simulated_cases]
        case_order[league_key] = ids
        n = int(draw_count)
        score_matrix = np.zeros((len(simulated_cases), n), dtype=float)
        minutes_matrix = np.zeros((len(simulated_cases), n), dtype=float)
        box_matrices = {field: np.zeros((len(simulated_cases), n), dtype=np.int32)
                        for field in BOX_FIELDS}
        records = []
        for index, case in enumerate(simulated_cases):
            output = candidate.predict(
                case, draw_count=n, seed=case["seed"], scoring_weights=weights)
            score_matrix[index, :] = np.asarray(output["scoreDraws"], dtype=float)
            minutes_matrix[index, :] = np.asarray(output["minutesDraws"], dtype=float)
            for field in BOX_FIELDS:
                box_matrices[field][index, :] = np.asarray(
                    output["boxScoreDraws"][field], dtype=np.int32)
            records.append({
                "index": index, "caseId": case["caseId"],
                "outcomeId": case["outcomeId"], "origin": case["origin"],
                "targetDate": case["targetDate"], "playerId": case["playerId"],
                "gameId": case["gameId"], "seed": int(case["seed"]),
                "scoringVersion": output["scoringVersion"],
                "forecastBasis": output["forecastBasis"],
                "coverageStatus": output["coverage"].get("status"),
                "contractStatus": mpc.classify_output(output),
                "fallbackMetadata": copy.deepcopy(output.get("fallbackMetadata")),
                "predictionOutcomeStatus": (output.get("predictionOutcome") or {}).get(
                    "status"),
                "delegatedToReleased": bool(
                    output.get("delegatedToReleased")
                    or (output.get("fallbackMetadata") or {}).get(
                        "delegatedToReleased")),
                "fallbackDraws": int(sum(1 for x in output["fallbackFlags"] if x)),
                "featureContextSha256": output["featureContextSha256"],
                "dependence": {
                    "available": output["provenance"]["dependence"].get("available"),
                    "applied": output["provenance"]["dependence"].get("applied"),
                    "mode": output["provenance"]["dependence"].get("mode"),
                    "reason": output["provenance"]["dependence"].get("reason"),
                },
                "boxScoreDrawsSha256": mr.canonical_sha256(
                    output["boxScoreDraws"]),
            })
        safe_prefix = {
            "fixture_primary": "primary",
            "fixture_alternate": "alternate",
            "fixture_minute": "minute",
        }.get(league_key, league_key)
        arrays[f"{safe_prefix}__scoreDraws"] = score_matrix
        arrays[f"{safe_prefix}__minutesDraws"] = minutes_matrix
        for field in BOX_FIELDS:
            arrays[f"{safe_prefix}__box_{field}"] = box_matrices[field]
        # Independently validate and rescore every exported draw with its
        # aligned fractional minutes under the active league configuration.
        try:
            validated_boxes = sl.resolve_box_arrays(
                {field: box_matrices[field].ravel() for field in BOX_FIELDS},
                context=f"component export {league_key} box draws")["fields"]
            validated_minutes = sl.validate_minutes_array(
                minutes_matrix.ravel(),
                label=f"component export {league_key} minutesDraws",
                length=len(simulated_cases) * n, allow_zero=True)
            rescored = sl.score_box_arrays(
                validated_boxes, weights, minutes=validated_minutes,
                context=f"component export {league_key} draw rescore")
        except sl.ScoringLineError as exc:
            raise ValueError(
                f"component export central validation failed: {exc}") from exc
        rescore_diff = float(np.max(np.abs(
            np.asarray(rescored, dtype=float) - score_matrix.ravel()))) if score_matrix.size else 0.0
        if rescore_diff > 1e-9:
            raise ValueError(
                f"component export scoreDraws disagree with canonical rescore "
                f"for {league_key}: {rescore_diff}")
        league_payloads[league_key] = {
            "leagueId": league["leagueId"],
            "scoringVersion": league["scoringVersion"],
            "scoringWeights": weights,
            "requiresMinutes": bool(sl.requires_minutes(weights)),
            "arrayPrefix": safe_prefix,
            "caseCount": len(simulated_cases),
            "evaluationCaseCount": len(cases),
            "outcomeCount": len(dataset["outcomes"]),
            "drawCount": n,
            "rescoreMaxAbsDiff": rescore_diff,
            "skippedStatusOverrideCases": [
                {"caseId": case["caseId"], "outcomeId": case["outcomeId"],
                 "origin": case["origin"], "targetDate": case["targetDate"],
                 "playerId": case["playerId"], "gameId": case["gameId"],
                 "reason": "official_status_zero_outside_played_game_simulator"}
                for case in skipped],
            "cases": records,
        }
        case_metadata[league_key] = records
    predictions_path = directory / "predictions.npz"
    np.savez_compressed(predictions_path, **arrays)
    predictions_sha = hashlib.sha256(predictions_path.read_bytes()).hexdigest()
    fit_payload = {
        "composerVersion": COMPOSER_VERSION,
        "candidateId": CANDIDATE_ID,
        "candidateVersion": CANDIDATE_VERSION,
        "evidenceKind": "fixture_mock",
        "realHeadsPendingIntegration": True,
        "realHeadsPresent": False,
        "fixtureVersion": package.get("fixtureVersion"),
        "fixtureSha256": fixture_sha,
        "headAdapterContract": HEAD_ADAPTER_CONTRACT,
        "dependenceContract": DEPENDENCE_CONTRACT,
        "exportedArm": arm,
        "exportedAblation": ablation,
        "dependenceMode": dependence_mode,
        "fallbackMode": fallback_mode,
        "headSourceVersions": {
            "minutes": _head_source_version(FixtureMinutesHead()),
            "baselineExposure": _head_source_version(FixtureBaselineMinutesHead()),
            "shooting": _head_source_version(FixtureShootingHead()),
            "counts": _head_source_version(FixtureCountsHead()),
            "currentSimulator": _head_source_version(FixtureCurrentSimulatorHead()),
        },
        "fitInfo": {
            "fitted": True,
            "trainingCutoff": FIXTURE_TRAINING_CUTOFF,
            "note": "no real head training occurred; fixture/mock wiring only",
            "donorPoolCount": len(donors),
        },
        "task8Usage": {
            "status": "fixture_mock_placeholder_only",
            "requiredBeforeWeightFitting": (
                "replace with real task 4-6 head development predictions and "
                "candidate/fit manifests"),
            "noRealHeadPerformanceClaim": True,
            "selectionPending": True,
        },
    }
    fit_dir = directory / "candidate_fit"
    fit_manifest = mr.save_artifact(
        fit_dir, fit_payload, candidate_id=CANDIDATE_ID,
        candidate_version=CANDIDATE_VERSION,
        training_cutoff=FIXTURE_TRAINING_CUTOFF,
        source_versions={
            "composerVersion": COMPOSER_VERSION,
            "fixtureVersion": str(package.get("fixtureVersion")),
            "fixtureSha256": fixture_sha,
            "evidenceKind": "fixture_mock",
            "headAdapterContract": HEAD_ADAPTER_CONTRACT,
            "dependenceContract": DEPENDENCE_CONTRACT,
            "realHeadsPendingIntegration": "true",
        })
    fit_manifest_sha = hashlib.sha256(
        (fit_dir / "artifact_manifest.json").read_bytes()).hexdigest()
    manifest = {
        "predictionsContractVersion": PREDICTIONS_EXPORT_VERSION,
        "composerVersion": COMPOSER_VERSION,
        "candidateId": CANDIDATE_ID,
        "candidateVersion": CANDIDATE_VERSION,
        "evidenceKind": "fixture_mock",
        "realHeadsPresent": False,
        "realHeadsPendingIntegration": True,
        "realHeadCompositionPending": ["ml_minutes.py", "ml_shooting.py",
                                       "ml_counts.py"],
        "selectionStatus": ("component selection pending real-head replay; "
                            "fixture/mock placeholder only"),
        "activationStatus": "inactive_experimental",
        "defaultForecastChanged": False,
        "exportedArm": arm,
        "exportedAblation": ablation,
        "dependenceMode": dependence_mode,
        "fallbackMode": fallback_mode,
        "drawCount": int(draw_count),
        "featureVersion": mf.FEATURE_VERSION,
        "fixtureVersion": package.get("fixtureVersion"),
        "fixtureSha256": fixture_sha,
        "arrayKeys": {
            "scoreDraws": "float64 [caseIndex, drawIndex]",
            "minutesDraws": "float64 [caseIndex, drawIndex]",
            "boxScoreDraws": "int32 per canonical field [caseIndex, drawIndex]",
        },
        "files": {
            "predictions.npz": predictions_sha,
            "candidate_fit/payload.json": fit_manifest["files"]["payload.json"],
            "candidate_fit/artifact_manifest.json": fit_manifest_sha,
        },
        "candidateFitArtifact": {
            "directory": "candidate_fit",
            "artifactContractVersion": fit_manifest["artifactContractVersion"],
            "manifestSha256": fit_manifest["manifestSha256"],
            "manifestFileSha256": fit_manifest_sha,
        },
        "caseOrder": case_order,
        "leagues": league_payloads,
        "notes": [
            "Fixture/mock predictions only; not real task 4-6 head evidence.",
            "Task 8 must wait for real-head development predictions and candidate/fit "
            "manifests before fitting or validating ensemble weights.",
            "Default forecast remains unchanged; candidate remains inactive experimental.",
        ],
    }
    manifest_path = _write_json(directory / "predictions_manifest.json", manifest)
    declared_fit = mr.load_artifact(fit_dir)
    if declared_fit["manifest"]["manifestSha256"] != fit_manifest["manifestSha256"]:
        raise ValueError("candidate fit artifact verification failed")
    with np.load(predictions_path, allow_pickle=False) as archive:
        if "primary__scoreDraws" not in archive.files:
            raise ValueError("exported predictions archive missing primary arrays")
    readme = (
        "# Task 7 component fixture/mock handoff artifacts\n\n"
        "Evidence kind: `fixture_mock` (no real task 4-6 heads were present).\n\n"
        "- `predictions.npz`: compressed aligned score, minutes and 16-field box "
        "draw arrays for fixture cases; array keys are documented in "
        "`predictions_manifest.json`.\n"
        "- `predictions_manifest.json`: case order, scoring/fixture provenance, "
        "file hashes and explicit pending-real-head markers.\n"
        f"- `candidate_fit/`: `{mr.ARTIFACT_CONTRACT_VERSION}` candidate/fit manifest "
        "labelled fixture mock only.\n\n"
        "Task 8 must replace these placeholder predictions with real-head "
        "development predictions after tasks 4-6 integration; no ensemble "
        "weight fitting or candidate activation may use these mock outputs as "
        "real model evidence.\n"
    )
    readme_path = directory / "README.md"
    readme_path.write_text(readme, encoding="utf-8")
    checksum_lines = []
    for relative in ("predictions.npz", "predictions_manifest.json",
                     "candidate_fit/payload.json",
                     "candidate_fit/artifact_manifest.json", "README.md"):
        target = directory / relative
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        checksum_lines.append(f"{digest}  {relative}")
    checksum_path = directory / "SHA256SUMS"
    checksum_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return {
        "directory": str(directory),
        "evidenceKind": "fixture_mock",
        "realHeadsPendingIntegration": True,
        "drawCount": int(draw_count),
        "exportedArm": arm,
        "exportedAblation": ablation,
        "dependenceMode": dependence_mode,
        "leagueCaseCounts": {key: len(case_order[key]) for key in case_order},
        "predictionsPath": str(predictions_path),
        "predictionsSha256": predictions_sha,
        "manifestPath": str(manifest_path),
        "manifestSha256": manifest_sha,
        "fitManifestSha256": fit_manifest["manifestSha256"],
        "fitManifestFileSha256": fit_manifest_sha,
        "checksumPath": str(checksum_path),
        "arrayKeys": sorted(arrays.keys()),
    }


def run_single_fixture_composition(package_or_path, *, case_index=0,
                                   case_id=None, league_key="fixture_primary",
                                   draw_count=32, arm="independent_heads",
                                   ablation="combined",
                                   dependence_mode="donor_rank",
                                   fallback_mode="exclude"):
    """Compose one fixture case with fixture/mock heads and summarize it."""
    package = _load_package(package_or_path)
    if league_key not in package.get("leagues", {}):
        raise ValueError(f"unknown fixture league: {league_key!r}")
    dataset = mf.build_fixture_dataset(package, league_key)
    cases = dataset["cases"]
    if case_id is not None:
        matches = [case for case in cases if str(case["caseId"]) == str(case_id)]
        if not matches:
            raise ValueError(f"unknown fixture caseId: {case_id!r}")
        case = matches[0]
    else:
        index = int(case_index)
        if index < 0 or index >= len(cases):
            raise ValueError("fixture case index out of range")
        case = cases[index]
    league = package["leagues"][league_key]
    candidate = build_fixture_candidate(
        package, arm=arm, ablation=ablation, dependence_mode=dependence_mode,
        fallback_mode=fallback_mode)
    output = candidate.predict(case, draw_count=int(draw_count),
                               seed=case["seed"],
                               scoring_weights=dict(league["weights"]))
    dependence = output["provenance"].get("dependence") or {}
    summary = {
        "command": "components-compose-fixture",
        "composerVersion": COMPOSER_VERSION,
        "candidateId": output["candidateId"],
        "candidateVersion": output["candidateVersion"],
        "evidenceKind": "fixture_mock",
        "realHeadsPendingIntegration": True,
        "activationStatus": "inactive_experimental",
        "defaultForecastChanged": False,
        "leagueKey": league_key,
        "caseId": case["caseId"],
        "outcomeId": case["outcomeId"],
        "origin": case["origin"],
        "targetDate": case["targetDate"],
        "playerId": case["playerId"],
        "gameId": case["gameId"],
        "arm": arm,
        "ablation": ablation,
        "dependenceMode": dependence_mode,
        "fallbackMode": fallback_mode,
        "drawCount": int(draw_count),
        "scenarioCount": len(output["scenarioIds"]),
        "seed": output["seed"],
        "scoringVersion": output["scoringVersion"],
        "featureContextSha256": output["featureContextSha256"],
        "forecastBasis": output["forecastBasis"],
        "coverage": output["coverage"],
        "fallbackDrawCount": int(sum(1 for flag in output["fallbackFlags"] if flag)),
        "sourceFlagKinds": sorted(set(output["sourceFlags"])),
        "summary": output["summary"],
        "pairedOutputs": output["pairedOutputs"],
        "dependence": {
            "available": dependence.get("available"),
            "applied": dependence.get("applied"),
            "mode": dependence.get("mode"),
            "reason": dependence.get("reason"),
        },
        "discipline": output["provenance"].get("discipline"),
        "donor": output["provenance"].get("donor"),
        "boxScoreDrawsSha256": mr.canonical_sha256(output["boxScoreDraws"]),
        "scoreDrawsSha256": mr.canonical_sha256(
            [round(float(value), 6) for value in output["scoreDraws"]]),
        "output": output,
    }
    return _json_safe(summary)


def cli_command(options):
    action = getattr(options, "ml_action", None)
    if action == "components-fixture":
        fixture = getattr(options, "fixture", None) or DEFAULT_FIXTURE_PATH
        package = mf.load_fixture_package(fixture)
        arms = None
        if getattr(options, "arms", None):
            arms = [item.strip() for item in str(options.arms).split(",") if item.strip()]
        ablations = None
        if getattr(options, "ablations", None):
            ablations = [item.strip() for item in str(options.ablations).split(",")
                         if item.strip()]
        result = run_fixture_components(
            package, draw_count=int(getattr(options, "draw_count", 32) or 32),
            bootstrap_replicates=int(getattr(options, "bootstrap_replicates", 10) or 10),
            arms=arms, ablations=ablations,
            dependence_mode=getattr(options, "dependence_mode", "donor_rank"),
            fallback_mode=getattr(options, "fallback_mode", "exclude"),
            export_dir=getattr(options, "export_dir", None),
            export_arm=getattr(options, "export_arm", "independent_heads"),
            export_ablation=getattr(options, "export_ablation", "combined"))
        if getattr(options, "output", None):
            _write_json(options.output, result)
        return result
    if action == "components-compose-fixture":
        fixture = getattr(options, "fixture", None) or DEFAULT_FIXTURE_PATH
        package = mf.load_fixture_package(fixture)
        result = run_single_fixture_composition(
            package,
            case_index=int(getattr(options, "case_index", 0) or 0),
            case_id=getattr(options, "case_id", None),
            league_key=getattr(options, "league_key", "fixture_primary"),
            draw_count=int(getattr(options, "draw_count", 32) or 32),
            arm=getattr(options, "arm", "independent_heads"),
            ablation=getattr(options, "ablation", "combined"),
            dependence_mode=getattr(options, "dependence_mode", "donor_rank"),
            fallback_mode=getattr(options, "fallback_mode", "exclude"))
        output = result.pop("output")
        if getattr(options, "output", None):
            _write_json(options.output, output)
            result["outputPath"] = str(options.output)
        if getattr(options, "include_draws", False):
            return output
        return result
    raise ValueError(f"unknown ml components subcommand: {action!r}")
