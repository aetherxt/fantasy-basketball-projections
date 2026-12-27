"""Shared prediction outcome contract and replay fallback/coverage policy.

This module is intentionally dependency-light (standard library only) so the
default forecast path never imports experimental ML modules.  Candidates,
replay adapters, the composer and the ensemble consume the same vocabulary:

* ``usable`` — the candidate produced a native, valid distribution.
* ``fallback`` — a genuine distribution from an explicitly declared fallback
  source (for example an origin-valid released comparator or coherent donor
  lines).  A fallback always records source, version, reason, usable draw count
  and scoring identity.
* ``unavailable`` / ``excluded`` — no distribution exists.  No predictive
  draws, boxes or minutes may be attached and a structured reason is required.
  ``unavailable`` is accepted as an input alias and normalized to ``excluded``
  in shared accounting.
* ``official_status_zero`` — the pre-existing official Doubtful/Out zero rule.
  This is distinct from an experimental failure and is a valid zero result.

Assignment A04b consumes these constructors/validators when patching the
forest, composer and ensemble fallback seams.  Assignment A03b publishes the
released comparator provider contract (``released-comparator-provider-1``) and
the shared fixture in ``fantasy_projections/fixtures/a03b/``.
:class:`StubReleasedProvider` implements that published interface for generic
fixture tests and retains backwards compatibility with the legacy
``released-provider-1`` shape; the production provider class itself is owned
and merged by A03b.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping

CONTRACT_VERSION = "shared-prediction-outcome-1"
RELEASED_PROVIDER_CONTRACT_VERSION = "released-comparator-provider-1"
RELEASED_PROVIDER_INTERFACE_VERSION = RELEASED_PROVIDER_CONTRACT_VERSION
LEGACY_RELEASED_PROVIDER_INTERFACE_VERSION = "released-provider-1"
RELEASED_PROVIDER_EXPORT_VERSION = "released-comparator-export-1"
RELEASED_PROVIDER_REQUIRED_CAPABILITIES = (
    "completeLines",
    "minutes",
    "disciplineEvidence",
    "officialStatusZero",
    "coveragePolicy",
    "scoreOnlyView",
    "rescoreableView",
    "alternateScoringWeights",
    "deterministicSeed",
    "originAware",
)
OFFICIAL_ZERO_COUNTS = (
    "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
    "ast", "stl", "blk", "tov", "pf", "tf", "ff",
)

STATUS_USABLE = "usable"
STATUS_FALLBACK = "fallback"
STATUS_UNAVAILABLE = "unavailable"
STATUS_EXCLUDED = "excluded"
STATUS_OFFICIAL_ZERO = "official_status_zero"

CANONICAL_STATUSES = (
    STATUS_USABLE,
    STATUS_FALLBACK,
    STATUS_EXCLUDED,
    STATUS_OFFICIAL_ZERO,
)
STATUS_ALIASES = {
    "usable": STATUS_USABLE,
    "fallback": STATUS_FALLBACK,
    "excluded": STATUS_EXCLUDED,
    "unavailable": STATUS_EXCLUDED,
    "not_available": STATUS_EXCLUDED,
    "official_status_zero": STATUS_OFFICIAL_ZERO,
    "official_zero": STATUS_OFFICIAL_ZERO,
}

# Public fallback policy declaration.  These are data so reports, manifests and
# candidate adapters can cite the exact predeclared behaviour.
PREDICTION_FALLBACK_POLICIES = {
    "direct": {
        "candidate": "direct_gbdt_score_quantile",
        "deterministicZeroForUnavailable": False,
        "realPlayedZeroAllowed": True,
        "officialStatusZeroAllowed": True,
        "unavailableBehavior": (
            "return structured unavailable outcome with no scoreDraws, "
            "boxScoreDraws or minutesDraws; central replay may apply the "
            "origin-valid released comparator fallback"),
        "unavailableReasons": (
            "not_fitted",
            "no_eligible_training_rows",
            "coverage_unusable_for_played_modeling",
            "missing_features",
            "invalid_features",
            "feature_vector_length_mismatch",
            "missing_feature_columns",
            "feature_schema_mismatch",
            "no_valid_features",
            "feature_version_mismatch",
            "missing_target_date",
            "target_date_not_after_training_cutoff",
            "nonfinite_model_output",
        ),
        "officialStatusBehavior": "official_status_zero with valid zero draws",
        "scoreOnly": True,
        "boxOrMinutesFallbackAllowed": False,
        "incompatibleScoringArtifacts": "reject_no_silent_rescore",
        "staleFitVersions": "reject_no_silent_rescore",
    },
    "forest": {
        "candidate": "forest_donor_quantile",
        "deterministicZeroForUnavailable": False,
        "realPlayedZeroAllowed": True,
        "officialStatusZeroAllowed": True,
        "thinSupport": (
            "mix only available coherent whole donor box lines with raw "
            "simulator whole lines and report effective share; never partial "
            "stat invention"),
        "unavailableBehavior": "excluded outcome with no draws when no donor exists",
        "rawBoxFallback": "coherent_whole_lines_only",
        "incompatibleScoringArtifacts": "reject_incompatible_fit_or_rescore_only_with_box",
    },
    "composer": {
        "candidate": "components_composer",
        "deterministicZeroForUnavailable": False,
        "realPlayedZeroAllowed": True,
        "officialStatusZeroAllowed": True,
        "missingHeadBehavior": (
            "raise ComponentUnavailableError / return excluded with no draws, "
            "or use explicit complete empirical donor fallback when configured"),
        "empiricalDonorFallback": "complete_coherent_whole_box_lines_only",
        "partialHeadInventionAllowed": False,
        "scoreOnlyFallbackCannotInventBoxesOrMinutes": True,
    },
    "ensemble": {
        "candidate": "distribution_ensemble",
        "deterministicZeroForUnavailable": False,
        "realPlayedZeroAllowed": True,
        "officialStatusZeroAllowed": True,
        "missingComponentPolicy": (
            "frozen renormalize or baseline_fallback; report effective weights "
            "and renormalization; exclude when no positive effective weight"),
        "effectiveWeightsRequired": True,
        "delegatedComponentIsIndependentEvidence": False,
        "fallbackComponentIndependence": (
            "a component that delegated to the released model is fallback, "
            "not independent evidence for fitting/weighting separate components"),
        "scoreOnlyInBoxMixture": "reject",
        "boxFallback": "coherent_whole_lines_only",
        "scoreOnlyFallbackCannotInventBoxesOrMinutes": True,
    },
    "replay": {
        "candidate": "shared_replay_adapter",
        "deterministicZeroForUnavailable": False,
        "realPlayedZeroAllowed": True,
        "officialStatusZeroAllowed": True,
        "unavailableCandidate": (
            "apply A03 origin-valid released comparator when available; "
            "otherwise explicitly exclude with structured reason"),
        "releasedComparatorOriginValidityRequired": True,
        "fallbackMustMatchReleasedReferenceDistribution": True,
        "referenceLabeling": (
            "RecentEmpiricalBaseline is labelled a separate diagnostic "
            "reference, never impersonating the released comparator"),
        "gradeCommonUsableSeparatelyFromAllEligible": True,
        "coverageStratification": ["roleBucket", "historyBucket", "leadBucket"],
        "incompatibleScoringArtifacts": "reject_no_silent_rescore",
        "staleFitVersions": "reject_no_silent_rescore",
    },
}


def policy_for(name):
    """Return a defensive copy of one declared fallback policy."""
    try:
        return copy.deepcopy(PREDICTION_FALLBACK_POLICIES[str(name)])
    except KeyError as error:
        raise KeyError(f"unknown prediction fallback policy: {name!r}") from error


# ---------------------------------------------------------------------------
# Small canonical identity helpers (no project imports)
def _canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def _sha256_json(value):
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _nonempty_str(value):
    return isinstance(value, str) and bool(value.strip())


def normalize_status(status):
    """Normalize a raw status string to the four canonical statuses."""
    key = str(status or "").strip().casefold().replace("-", "_")
    if key in STATUS_ALIASES:
        return STATUS_ALIASES[key]
    return None


def scoring_identity(scoring_version=None, scoring_weights=None):
    """Structured scoring identity attached to every outcome."""
    normalized = {"scoringVersion": (str(scoring_version)
                                     if scoring_version not in (None, "") else None)}
    if isinstance(scoring_weights, Mapping):
        weights = {}
        for key, value in scoring_weights.items():
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("scoring weights must be finite")
            weights[str(key)] = number
        weights = dict(sorted(weights.items()))
        normalized["scoringWeights"] = weights
        normalized["scoringWeightsSha256"] = _sha256_json(weights)
    else:
        normalized["scoringWeights"] = None
        normalized["scoringWeightsSha256"] = None
    normalized["scoringIdentitySha256"] = _sha256_json({
        "scoringVersion": normalized["scoringVersion"],
        "scoringWeightsSha256": normalized["scoringWeightsSha256"],
    })
    return normalized


def _draw_count_from_output(output):
    for key in ("scoreDraws", "minutesDraws"):
        value = output.get(key)
        if value is not None and not isinstance(value, Mapping):
            try:
                return int(len(value))
            except TypeError:
                continue
    boxes = output.get("boxScoreDraws")
    if isinstance(boxes, Mapping) and boxes:
        for value in boxes.values():
            if value is not None:
                try:
                    return int(len(value))
                except TypeError:
                    continue
    outcome = output.get("predictionOutcome")
    if isinstance(outcome, Mapping):
        count = outcome.get("usableDrawCount")
        if isinstance(count, int) and not isinstance(count, bool):
            return count
    count = output.get("drawCount")
    if isinstance(count, int) and not isinstance(count, bool):
        return count
    return 0


def _output_source_identity(output, fallback_metadata=None):
    source = None
    version = None
    source_versions = output.get("sourceVersions")
    if isinstance(source_versions, Mapping):
        for key in ("source", "fallbackSource", "releasedSource",
                    "candidateSource", "modelSource"):
            if _nonempty_str(source_versions.get(key)):
                source = str(source_versions[key])
                break
    if fallback_metadata:
        source = fallback_metadata.get("source") or source
        version = fallback_metadata.get("version") or version
    provenance = output.get("provenance")
    if isinstance(provenance, Mapping):
        if source is None:
            for key in ("source", "providerId", "releasedSource", "modelSource"):
                if _nonempty_str(provenance.get(key)):
                    source = str(provenance[key])
                    break
        if version is None:
            for key in ("version", "providerVersion", "releasedVersion",
                        "modelVersion"):
                if _nonempty_str(provenance.get(key)):
                    version = str(provenance[key])
                    break
    if source is None and _nonempty_str(output.get("candidateId")):
        source = str(output["candidateId"])
    if version is None and _nonempty_str(output.get("candidateVersion")):
        version = str(output["candidateVersion"])
    return {"source": source, "version": version,
            "candidateId": output.get("candidateId"),
            "candidateVersion": output.get("candidateVersion"),
            "sourceVersions": copy.deepcopy(output.get("sourceVersions") or {})}


# ---------------------------------------------------------------------------
# Outcome classification / construction / validation
def raw_output_status(output):
    """Return the raw declared status (including ``unavailable``)."""
    if not isinstance(output, Mapping):
        return None
    outcome = output.get("predictionOutcome")
    if isinstance(outcome, Mapping) and _nonempty_str(outcome.get("status")):
        return str(outcome["status"])
    coverage = output.get("coverage")
    if isinstance(coverage, Mapping) and _nonempty_str(coverage.get("status")):
        return str(coverage["status"])
    if isinstance(coverage, str) and coverage.strip():
        return coverage
    return None


def is_official_zero_output(output):
    if not isinstance(output, Mapping):
        return False
    outcome = output.get("predictionOutcome")
    if isinstance(outcome, Mapping) and normalize_status(outcome.get("status")) == \
            STATUS_OFFICIAL_ZERO:
        return True
    if output.get("overrideApplied") is True or output.get("officialZeroOverride") is True:
        return True
    coverage = output.get("coverage")
    if isinstance(coverage, Mapping):
        if coverage.get("overrideApplied") is True:
            return True
        if normalize_status(coverage.get("status")) == STATUS_OFFICIAL_ZERO:
            return True
    basis = str(output.get("forecastBasis") or "").strip().casefold()
    return basis == STATUS_OFFICIAL_ZERO


def classify_output(output):
    """Classify a candidate/component output into one canonical status.

    Compatible with legacy outputs which only carry ``coverage.status``,
    ``fallback`` or a ``forecastBasis`` containing ``fallback``.
    """
    if not isinstance(output, Mapping):
        return STATUS_EXCLUDED
    if is_official_zero_output(output):
        return STATUS_OFFICIAL_ZERO
    outcome = output.get("predictionOutcome")
    outcome_status = normalize_status(outcome.get("status")) \
        if isinstance(outcome, Mapping) else None
    coverage = output.get("coverage")
    coverage_status = None
    if isinstance(coverage, Mapping):
        coverage_status = normalize_status(coverage.get("status"))
    elif isinstance(coverage, str):
        coverage_status = normalize_status(coverage)
    statuses = (outcome_status, coverage_status)
    if STATUS_EXCLUDED in statuses:
        return STATUS_EXCLUDED
    basis = str(output.get("forecastBasis") or "").casefold()
    fallback_meta = output.get("fallbackMetadata")
    coverage_fallback = (isinstance(coverage, Mapping)
                         and coverage.get("fallback") is not None)
    outcome_fallback = (isinstance(outcome, Mapping)
                        and outcome.get("fallbackMetadata") is not None)
    delegated = bool(
        output.get("delegatedToReleased") is True
        or (isinstance(outcome, Mapping)
            and outcome.get("delegatedToReleased") is True)
        or (isinstance(coverage, Mapping)
            and coverage.get("delegatedToReleased") is True)
        or (isinstance(fallback_meta, Mapping)
            and fallback_meta.get("delegatedToReleased") is True)
        or (isinstance(coverage, Mapping)
            and isinstance(coverage.get("fallback"), Mapping)
            and coverage["fallback"].get("delegatedToReleased") is True)
        or (isinstance(outcome, Mapping)
            and isinstance(outcome.get("fallbackMetadata"), Mapping)
            and outcome["fallbackMetadata"].get("delegatedToReleased") is True))
    if (output.get("fallback") is True or STATUS_FALLBACK in statuses
            or "fallback" in basis or fallback_meta is not None
            or coverage_fallback or outcome_fallback or delegated):
        return STATUS_FALLBACK
    return STATUS_USABLE


def canonical_output_status(output):
    """Alias used by replay adapters: same as :func:`classify_output`."""
    return classify_output(output)


def build_fallback_metadata(*, source, version, reason, usable_draw_count,
                            scoring_version=None, scoring_weights=None,
                            delegated_to_released=True, extra=None):
    """Construct the mandatory fallback provenance record."""
    if not _nonempty_str(source):
        raise ValueError("fallback source must be a nonempty string")
    if not _nonempty_str(version):
        raise ValueError("fallback version must be a nonempty string")
    if not _nonempty_str(reason):
        raise ValueError("fallback reason must be a nonempty string")
    count = int(usable_draw_count)
    if count <= 0:
        raise ValueError("fallback usableDrawCount must be positive")
    if not _nonempty_str(scoring_version):
        raise ValueError("fallback scoringVersion must be a nonempty string")
    scoring = scoring_identity(scoring_version, scoring_weights)
    metadata = {
        "source": str(source),
        "version": str(version),
        "reason": str(reason),
        "usableDrawCount": count,
        "scoringVersion": str(scoring_version),
        "scoringWeightsSha256": scoring["scoringWeightsSha256"],
        "scoringIdentity": scoring,
        "delegatedToReleased": bool(delegated_to_released),
        "independentEvidence": not bool(delegated_to_released),
    }
    if extra:
        metadata["provenance"] = copy.deepcopy(dict(extra))
    return metadata


def build_prediction_outcome(output, *, status=None, reason=None,
                             fallback_metadata=None, usable_draw_count=None,
                             scoring_version=None, scoring_weights=None,
                             reasons=None, provenance=None):
    """Derive a normalized contract outcome from an output payload.

    The returned mapping is JSON-safe and includes status, basis, structured
    reasons, usable draw count, scoring identity, source/provenance and (for
    fallback outcomes) the required fallback metadata.
    """
    if not isinstance(output, Mapping):
        raise ValueError("output must be a mapping")
    canonical = normalize_status(status) if status is not None else \
        classify_output(output)
    if canonical is None:
        raise ValueError(f"unsupported prediction outcome status: {status!r}")
    coverage = output.get("coverage") if isinstance(output.get("coverage"), Mapping) else {}
    outcome_in = output.get("predictionOutcome") \
        if isinstance(output.get("predictionOutcome"), Mapping) else {}
    declared_raw = None
    if _nonempty_str(outcome_in.get("rawStatus")):
        declared_raw = str(outcome_in["rawStatus"])
    elif _nonempty_str(outcome_in.get("status")):
        declared_raw = str(outcome_in["status"])
    elif isinstance(output.get("coverage"), Mapping) and \
            _nonempty_str(coverage.get("status")):
        declared_raw = str(coverage["status"])
    elif isinstance(output.get("coverage"), str) and output["coverage"].strip():
        declared_raw = output["coverage"].strip()
    raw_status = declared_raw or (
        str(status) if status is not None else (raw_output_status(output) or canonical))
    reason_text = reason or coverage.get("reason") or outcome_in.get("reason")
    reason_list = []
    if reasons:
        reason_list.extend(str(item) for item in reasons if str(item))
    elif reason_text not in (None, ""):
        reason_list.append(str(reason_text))
    elif canonical in (STATUS_FALLBACK, STATUS_EXCLUDED, STATUS_OFFICIAL_ZERO):
        reason_list.append(canonical)
    if not reason_text and reason_list:
        reason_text = reason_list[0]
    draw_count = _draw_count_from_output(output)
    if usable_draw_count is not None:
        draw_count = int(usable_draw_count)
    if canonical == STATUS_EXCLUDED:
        draw_count = 0
    active_scoring = scoring_version or output.get("scoringVersion")
    scoring = scoring_identity(active_scoring, scoring_weights)
    fallback_meta = fallback_metadata
    if fallback_meta is None:
        for candidate in (
                output.get("fallbackMetadata"),
                coverage.get("fallback") if isinstance(coverage, Mapping) else None,
                output.get("provenance", {}).get("fallback")
                if isinstance(output.get("provenance"), Mapping) else None,
                outcome_in.get("fallbackMetadata")):
            if isinstance(candidate, Mapping):
                fallback_meta = copy.deepcopy(dict(candidate))
                break
    if canonical == STATUS_FALLBACK and not isinstance(fallback_meta, Mapping):
        source_info = _output_source_identity(output)
        delegated = False
        fallback_meta = build_fallback_metadata(
            source=source_info["source"] or "unknown_fallback_source",
            version=source_info["version"] or "unspecified",
            reason=reason_text or "fallback",
            usable_draw_count=max(1, draw_count),
            scoring_version=str(active_scoring or "unspecified"),
            scoring_weights=scoring_weights,
            delegated_to_released=delegated)
    if canonical != STATUS_FALLBACK:
        fallback_meta = None
    source_identity = _output_source_identity(output, fallback_meta)
    if provenance is None:
        provenance = output.get("provenance") if isinstance(output.get("provenance"), Mapping) else {}
    outcome = {
        "contractVersion": CONTRACT_VERSION,
        "status": canonical,
        "rawStatus": raw_status,
        "reason": str(reason_text) if reason_text not in (None, "") else None,
        "reasons": reason_list,
        "forecastBasis": str(output.get("forecastBasis") or canonical),
        "usableDrawCount": int(draw_count),
        "scoringIdentity": scoring,
        "scoringVersion": scoring["scoringVersion"],
        "source": source_identity,
        "provenance": copy.deepcopy(dict(provenance or {})),
        "fallbackMetadata": copy.deepcopy(fallback_meta),
        "officialStatusZero": canonical == STATUS_OFFICIAL_ZERO,
        "delegatedToReleased": bool(
            isinstance(fallback_meta, Mapping)
            and fallback_meta.get("delegatedToReleased") is True),
    }
    return outcome


def validate_prediction_outcome(outcome, *, output=None, expected_draw_count=None):
    """Validate a normalized outcome mapping and return it.

    Raises ``ValueError`` for malformed metadata; used by shared candidate
    output validation when a ``predictionOutcome`` block is present.
    """
    if not isinstance(outcome, Mapping):
        raise ValueError("predictionOutcome must be a mapping")
    version = outcome.get("contractVersion")
    if version != CONTRACT_VERSION:
        raise ValueError(
            f"predictionOutcome contractVersion mismatch: {version!r} "
            f"!= {CONTRACT_VERSION!r}")
    status = normalize_status(outcome.get("status"))
    if status is None:
        raise ValueError(f"unsupported predictionOutcome status: {outcome.get('status')!r}")
    if status != outcome.get("status"):
        # Raw alias unavailable is accepted as input but canonical status must be
        # one of the canonical values in built outcomes.  Allow raw alias in
        # manually authored outputs while validating canonical meaning.
        if str(outcome.get("status")).strip().casefold() not in ("unavailable",):
            raise ValueError("predictionOutcome status must be canonical")
    count = outcome.get("usableDrawCount")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("predictionOutcome usableDrawCount must be a nonnegative int")
    if expected_draw_count is not None and count != int(expected_draw_count) and \
            status not in (STATUS_EXCLUDED,):
        raise ValueError("predictionOutcome usableDrawCount mismatch")
    scoring = outcome.get("scoringIdentity")
    if not isinstance(scoring, Mapping) or not scoring.get("scoringIdentitySha256"):
        raise ValueError("predictionOutcome scoringIdentity required")
    if status == STATUS_EXCLUDED:
        if count != 0:
            raise ValueError("excluded/unavailable predictionOutcome must report 0 usable draws")
        if outcome.get("fallbackMetadata") is not None:
            raise ValueError("excluded/unavailable predictionOutcome must not carry fallback metadata")
        if not _nonempty_str(outcome.get("reason")):
            raise ValueError("excluded/unavailable predictionOutcome requires structured reason")
        if output is not None:
            for key in ("scoreDraws", "boxScoreDraws", "minutesDraws"):
                if output.get(key) is not None:
                    raise ValueError(
                        f"excluded/unavailable output must not carry {key}")
        return dict(outcome)
    if status == STATUS_FALLBACK:
        meta = outcome.get("fallbackMetadata")
        if not isinstance(meta, Mapping):
            raise ValueError("fallback predictionOutcome requires fallbackMetadata")
        for field in ("source", "version", "reason", "scoringVersion"):
            if not _nonempty_str(meta.get(field)):
                raise ValueError(f"fallback metadata missing {field}")
        meta_count = meta.get("usableDrawCount")
        if not isinstance(meta_count, int) or isinstance(meta_count, bool) or meta_count <= 0:
            raise ValueError("fallback metadata usableDrawCount must be positive")
        if meta_count != count:
            raise ValueError("fallback metadata usableDrawCount disagrees with outcome")
        if not isinstance(meta.get("independentEvidence"), bool):
            raise ValueError("fallback metadata independentEvidence must be bool")
        if meta.get("delegatedToReleased") is True and meta.get("independentEvidence") is True:
            raise ValueError("delegated released fallback cannot be independent evidence")
        if count <= 0:
            raise ValueError("fallback predictionOutcome requires positive usableDrawCount")
        return dict(outcome)
    if status == STATUS_OFFICIAL_ZERO:
        if outcome.get("officialStatusZero") is not True:
            raise ValueError("official_status_zero outcome must set officialStatusZero=True")
        if count <= 0:
            raise ValueError("official_status_zero outcome requires positive draw length")
        if output is not None:
            draws = output.get("scoreDraws")
            if draws is not None and any(float(value) != 0.0 for value in draws):
                raise ValueError("official_status_zero scoreDraws must be exactly zero")
            box_draws = output.get("boxScoreDraws")
            minutes_draws = output.get("minutesDraws")
            if box_draws is not None:
                if not isinstance(box_draws, Mapping):
                    raise ValueError(
                        "official_status_zero boxScoreDraws must be a mapping "
                        "of complete all-zero box lines")
                missing = [field for field in OFFICIAL_ZERO_COUNTS
                           if field not in box_draws]
                if missing:
                    raise ValueError(
                        "official_status_zero boxScoreDraws must be complete "
                        f"coherent zero lines; missing {missing}")
                for field in OFFICIAL_ZERO_COUNTS:
                    values = box_draws[field]
                    try:
                        values = list(values)
                    except TypeError as error:
                        raise ValueError(
                            "official_status_zero boxScoreDraws fields must "
                            "be sequences") from error
                    if len(values) != count:
                        raise ValueError(
                            "official_status_zero boxScoreDraws length must "
                            "match usableDrawCount")
                    try:
                        nonzero = any(float(value) != 0.0 for value in values)
                    except (TypeError, ValueError) as error:
                        raise ValueError(
                            "official_status_zero boxScoreDraws values must "
                            "be numeric zeros") from error
                    if nonzero:
                        raise ValueError(
                            "official_status_zero boxScoreDraws must be all "
                            "zero")
            if minutes_draws is not None:
                if box_draws is None:
                    raise ValueError(
                        "official_status_zero minutesDraws require coherent "
                        "zero boxScoreDraws")
                try:
                    minutes = list(minutes_draws)
                except TypeError as error:
                    raise ValueError(
                        "official_status_zero minutesDraws must be a sequence") from error
                if len(minutes) != count or any(
                        float(value) != 0.0 for value in minutes):
                    raise ValueError(
                        "official_status_zero minutesDraws must be all-zero "
                        "length usableDrawCount")
        return dict(outcome)
    # usable
    if outcome.get("fallbackMetadata") is not None:
        raise ValueError("usable predictionOutcome must not carry fallback metadata")
    if count <= 0:
        raise ValueError("usable predictionOutcome requires positive usableDrawCount")
    return dict(outcome)


def attach_prediction_outcome(output, **kwargs):
    """Return a shallow/deep-safe copy of ``output`` with ``predictionOutcome``."""
    updated = copy.deepcopy(output)
    updated["predictionOutcome"] = build_prediction_outcome(updated, **kwargs)
    return updated


def unavailable_output_fields(reason, *, reasons=None, provenance=None,
                              scoring_version=None, scoring_weights=None):
    """Common contract fields for unavailable/excluded outputs."""
    reason_list = list(reasons or [])
    if reason not in (None, "") and str(reason) not in reason_list:
        reason_list.insert(0, str(reason))
    scoring = scoring_identity(scoring_version, scoring_weights)
    return {
        "predictionOutcome": {
            "contractVersion": CONTRACT_VERSION,
            "status": STATUS_EXCLUDED,
            "rawStatus": STATUS_UNAVAILABLE,
            "reason": str(reason) if reason not in (None, "") else None,
            "reasons": reason_list,
            "usableDrawCount": 0,
            "scoringIdentity": scoring,
            "scoringVersion": scoring["scoringVersion"],
            "officialStatusZero": False,
            "delegatedToReleased": False,
            "fallbackMetadata": None,
            "provenance": copy.deepcopy(dict(provenance or {})),
        }
    }


def official_zero_outcome_fields(*, scoring_version, scoring_weights=None,
                                 draw_count, reason="official_status_override",
                                 provenance=None):
    """Contract outcome/provenance fields for the official zero override."""
    scoring = scoring_identity(scoring_version, scoring_weights)
    return {
        "predictionOutcome": {
            "contractVersion": CONTRACT_VERSION,
            "status": STATUS_OFFICIAL_ZERO,
            "rawStatus": STATUS_OFFICIAL_ZERO,
            "reason": reason,
            "reasons": [reason],
            "forecastBasis": STATUS_OFFICIAL_ZERO,
            "usableDrawCount": int(draw_count),
            "scoringIdentity": scoring,
            "scoringVersion": scoring["scoringVersion"],
            "officialStatusZero": True,
            "delegatedToReleased": False,
            "fallbackMetadata": None,
            "provenance": copy.deepcopy(dict(provenance or {})),
        }
    }


# ---------------------------------------------------------------------------
# Released comparator provider interface (A03b handoff)
class ReleasedProviderError(ValueError):
    """Structured failure from the released comparator provider."""

    def __init__(self, code, detail=None):
        self.code = str(code)
        self.detail = detail
        super().__init__(self.code if detail is None else f"{self.code}: {detail}")


def _provider_scoring_version(weights):
    """Match ``model.scoring_version`` without importing ML/numpy modules."""
    return hashlib.sha256(
        json.dumps(dict(weights or {}), sort_keys=True,
                   separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def _safe_provider_describe(provider):
    if isinstance(provider, Mapping):
        nested = provider.get("describe")
        if isinstance(nested, Mapping):
            return dict(nested)
        if callable(nested):
            try:
                value = nested()
            except Exception:
                return {}
            return dict(value) if isinstance(value, Mapping) else {}
        return dict(provider)
    method = getattr(provider, "describe", None)
    if callable(method):
        try:
            value = method()
        except Exception:
            return {}
        return dict(value) if isinstance(value, Mapping) else {}
    return {}


def _safe_source_fit_manifest(provider):
    if isinstance(provider, Mapping):
        manifest = provider.get("sourceFitManifest")
        if manifest is None:
            manifest = provider.get("source_fit_manifest")
        if callable(manifest):
            try:
                manifest = manifest()
            except Exception:
                manifest = None
        return copy.deepcopy(manifest) if isinstance(manifest, Mapping) else None
    method = getattr(provider, "source_fit_manifest", None)
    if callable(method):
        try:
            manifest = method()
        except Exception:
            return None
        return copy.deepcopy(manifest) if isinstance(manifest, Mapping) else None
    return None


def is_published_released_provider(provider):
    """Return True for the A03b ``released-comparator-provider-1`` shape."""
    if provider is None:
        return False
    if isinstance(provider, Mapping):
        version = (provider.get("contractVersion")
                   or provider.get("providerContractVersion"))
        return (version == RELEASED_PROVIDER_CONTRACT_VERSION
                or provider.get("providerKind") in ("production", "fixture_stub"))
    version = (getattr(provider, "contractVersion", None)
               or getattr(provider, "providerContractVersion", None))
    if version == RELEASED_PROVIDER_CONTRACT_VERSION:
        return True
    if getattr(provider, "providerKind", None) in ("production", "fixture_stub"):
        return True
    describe = _safe_provider_describe(provider)
    return describe.get("contractVersion") == RELEASED_PROVIDER_CONTRACT_VERSION


def is_released_provider(provider):
    if provider is None:
        return False
    if getattr(provider, "isReleasedProvider", False) is True:
        return True
    if callable(getattr(provider, "predict_case", None)):
        return True
    for attribute in ("providerId", "sourceId", "providerVersion",
                      "providerKind", "interfaceVersion", "contractVersion",
                      "originValidated"):
        if hasattr(provider, attribute):
            return True
    if callable(getattr(provider, "describe", None)) and \
            callable(getattr(provider, "predict", None)):
        return True
    if isinstance(provider, Mapping):
        return bool(provider.get("providerId") or provider.get("providerKind")
                    or provider.get("interfaceVersion")
                    or provider.get("contractVersion"))
    return False


def provider_descriptor(provider):
    if provider is None:
        return {
            "available": False, "providerId": None, "providerVersion": None,
            "providerKind": None, "interfaceVersion": None,
            "contractVersion": None, "originValidated": False,
            "authoritative": False, "productionEquivalent": False,
            "capabilities": {}, "sourceFitManifestSha256": None,
            "isFixtureStub": False, "providerType": None,
        }
    if isinstance(provider, Mapping):
        describe = _safe_provider_describe(provider)
        merged = {**describe, **dict(provider)}
        kind = merged.get("providerKind")
        explicit_contract = (merged.get("contractVersion")
                             or merged.get("providerContractVersion"))
        contract = (explicit_contract
                    or merged.get("interfaceVersion"))
        capabilities = merged.get("capabilities")
        capabilities = dict(capabilities) if isinstance(capabilities, Mapping) else {}
        manifest = _safe_source_fit_manifest(provider)
        manifest_sha = (merged.get("sourceFitManifestSha256")
                        or merged.get("sourceFingerprint")
                        or (_sha256_json(manifest) if manifest is not None else None))
        origin_validated = bool(
            merged.get("originValidated") or merged.get("originPolicy")
            or (kind == "production" and capabilities.get("originAware"))
            or merged.get("originValid") is True)
        return {
            "available": True,
            "providerId": (merged.get("providerId") or merged.get("sourceId")
                           or merged.get("source")),
            "providerVersion": (merged.get("providerVersion")
                                or merged.get("version")),
            "providerKind": str(kind) if kind is not None else None,
            "interfaceVersion": (str(contract) if contract is not None
                                 else LEGACY_RELEASED_PROVIDER_INTERFACE_VERSION),
            "contractVersion": (str(explicit_contract)
                                if explicit_contract is not None else None),
            "originValidated": origin_validated,
            "originPolicy": merged.get("originPolicy"),
            "authoritative": bool(merged.get("authoritative") is True),
            "productionEquivalent": bool(merged.get("productionEquivalent") is True),
            "capabilities": capabilities,
            "sourceFitManifestSha256": manifest_sha,
            "isFixtureStub": kind == "fixture_stub" or bool(merged.get("stub")),
            "providerType": type(provider).__name__,
        }
    describe = _safe_provider_describe(provider)
    kind = (getattr(provider, "providerKind", None)
            or describe.get("providerKind"))
    explicit_contract = (describe.get("contractVersion")
                         or getattr(provider, "contractVersion", None)
                         or getattr(provider, "providerContractVersion", None))
    contract = (explicit_contract
                or getattr(provider, "interfaceVersion", None))
    capabilities = (getattr(provider, "capabilities", None)
                    or describe.get("capabilities"))
    capabilities = dict(capabilities) if isinstance(capabilities, Mapping) else {}
    manifest = _safe_source_fit_manifest(provider)
    manifest_sha = (
        describe.get("sourceFitManifestSha256")
        or describe.get("sourceFingerprint")
        or (_sha256_json(manifest) if manifest is not None else None))
    explicit_origin_validated = getattr(provider, "originValidated", None)
    origin_validated = bool(
        explicit_origin_validated is True
        or (kind == "production" and capabilities.get("originAware") is True)
        or (explicit_origin_validated is None and kind == "fixture_stub"
            and capabilities.get("originAware") is True))
    return {
        "available": True,
        "providerId": (getattr(provider, "providerId", None)
                       or describe.get("providerId")
                       or getattr(provider, "sourceId", None)
                       or getattr(provider, "source", None)),
        "providerVersion": (getattr(provider, "providerVersion", None)
                            or describe.get("providerVersion")
                            or getattr(provider, "version", None)),
        "providerKind": str(kind) if kind is not None else None,
        "interfaceVersion": (str(contract) if contract is not None
                             else LEGACY_RELEASED_PROVIDER_INTERFACE_VERSION),
        "contractVersion": (str(explicit_contract)
                            if explicit_contract is not None else None),
        "originValidated": origin_validated,
        "originPolicy": (getattr(provider, "originPolicy", None)
                         or describe.get("originPolicy")),
        "authoritative": bool(
            describe.get("authoritative", getattr(provider, "authoritative", False))
            is True),
        "productionEquivalent": bool(
            describe.get("productionEquivalent",
                         getattr(provider, "productionEquivalent", False)) is True),
        "capabilities": capabilities,
        "sourceFitManifestSha256": manifest_sha,
        "isFixtureStub": kind == "fixture_stub" or bool(describe.get("stub")),
        "providerType": type(provider).__name__,
    }


def _invoke_provider_callable(func, case, draw_count, seed, scoring_weights,
                              scoring_version, metadata=None):
    signature = inspect.signature(func)
    params = signature.parameters
    accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD
                         for param in params.values())
    available = {
        "draw_count": int(draw_count),
        "drawCount": int(draw_count),
        "seed": int(seed),
        "scoring_weights": (dict(scoring_weights)
                            if isinstance(scoring_weights, Mapping) else scoring_weights),
        "scoring_version": scoring_version,
        "metadata": metadata,
    }
    kwargs = {}
    for name, value in available.items():
        if name in params or (accepts_kwargs and name in (
                "draw_count", "seed", "scoring_weights", "scoring_version",
                "metadata")):
            kwargs[name] = value
    return func(case, **kwargs)


def invoke_released_provider(provider, case, *, draw_count, seed,
                             scoring_weights=None, scoring_version=None,
                             metadata=None):
    """Invoke and validate an A03 released comparator provider.

    Supports both the published A03b interface
    (``released-comparator-provider-1``: ``describe()``,
    ``source_fit_manifest()``, ``predict(case, draw_count=320, seed=None,
    scoring_weights=None, metadata=None)`` and required identity/capability
    attributes) and the legacy ``released-provider-1`` fixture shape with
    ``predict_case`` / ``originValid`` attestation.

    Returns normalized draws, provider identity/authority/capability metadata
    and provenance.  Raises :class:`ReleasedProviderError` for
    unavailable/origin-invalid/mismatched-scoring or malformed providers so
    shared replay can exclude or fail closed with a structured reason.
    """
    if provider is None:
        raise ReleasedProviderError("released_provider_missing")
    descriptor = copy.deepcopy(provider_descriptor(provider))
    published_provider = is_published_released_provider(provider)
    result = None
    if callable(getattr(provider, "predict", None)) and published_provider:
        result = _invoke_provider_callable(
            provider.predict, case, draw_count, seed, scoring_weights,
            scoring_version, metadata=metadata)
    elif callable(getattr(provider, "predict_case", None)):
        result = _invoke_provider_callable(
            provider.predict_case, case, draw_count, seed, scoring_weights,
            scoring_version, metadata=metadata)
    elif callable(getattr(provider, "predict", None)):
        result = _invoke_provider_callable(
            provider.predict, case, draw_count, seed, scoring_weights,
            scoring_version, metadata=metadata)
    elif isinstance(provider, Mapping) and callable(provider.get("predict_case")):
        result = _invoke_provider_callable(
            provider["predict_case"], case, draw_count, seed, scoring_weights,
            scoring_version, metadata=metadata)
    elif isinstance(provider, Mapping) and callable(provider.get("predict")):
        result = _invoke_provider_callable(
            provider["predict"], case, draw_count, seed, scoring_weights,
            scoring_version, metadata=metadata)
    elif isinstance(provider, Mapping):
        case_id = str(case.get("caseId") or "")
        if case_id and case_id in provider:
            result = provider[case_id]
        elif "scoreDraws" in provider or "boxScoreDraws" in provider:
            result = provider
        else:
            raise ReleasedProviderError(
                "released_provider_case_missing",
                f"no comparator export for case {case_id}")
    elif callable(provider):
        result = _invoke_provider_callable(
            provider, case, draw_count, seed, scoring_weights, scoring_version,
            metadata=metadata)
    else:
        raise ReleasedProviderError("released_provider_unsupported_interface")
    if result is None:
        raise ReleasedProviderError("released_provider_no_result")
    if not isinstance(result, Mapping):
        raise ReleasedProviderError("released_provider_invalid_result_type")
    if result.get("available") is False:
        raise ReleasedProviderError(
            str(result.get("reason") or "released_provider_unavailable"))
    coverage = result.get("coverage")
    coverage_status = None
    if isinstance(coverage, Mapping):
        coverage_status = normalize_status(coverage.get("status"))
    elif isinstance(coverage, str):
        coverage_status = normalize_status(coverage)
    if coverage_status == STATUS_EXCLUDED:
        reason = (coverage.get("reason") if isinstance(coverage, Mapping)
                  else None) or result.get("reason") or "released_provider_unavailable"
        raise ReleasedProviderError(str(reason))
    provenance = result.get("provenance")
    if not isinstance(provenance, Mapping):
        provenance = {}
    result_contract = result.get("contractVersion")
    published = bool(
        result_contract == RELEASED_PROVIDER_CONTRACT_VERSION
        or published_provider
        or descriptor.get("contractVersion") == RELEASED_PROVIDER_CONTRACT_VERSION)
    if published:
        if str(result_contract or "") != RELEASED_PROVIDER_CONTRACT_VERSION:
            raise ReleasedProviderError(
                "released_provider_contract_version_mismatch",
                f"{result_contract!r} != {RELEASED_PROVIDER_CONTRACT_VERSION!r}")
        identity_fields = ("caseId", "playerId", "gameId", "origin")
        missing_identity = [field for field in identity_fields
                            if result.get(field) in (None, "")]
        if missing_identity:
            raise ReleasedProviderError(
                "released_provider_origin_validity_missing",
                f"published provider output missing identity: {missing_identity}")
        for field in identity_fields:
            if str(result[field]) != str(case.get(field)):
                raise ReleasedProviderError(
                    "released_provider_origin_invalid",
                    f"{field} mismatch: {result[field]!r} != {case.get(field)!r}")
        if result.get("outcomeId") not in (None, "") and \
                case.get("outcomeId") is not None and \
                str(result["outcomeId"]) != str(case["outcomeId"]):
            raise ReleasedProviderError(
                "released_provider_origin_invalid", "outcomeId mismatch")
        result_seed = result.get("seed")
        if result_seed is None or isinstance(result_seed, bool) or \
                not isinstance(result_seed, int):
            raise ReleasedProviderError(
                "released_provider_seed_missing",
                "published provider output requires integer seed")
        if int(result_seed) != int(seed):
            raise ReleasedProviderError(
                "released_provider_seed_mismatch",
                f"{result_seed} != {seed}")
        result_draw_count = result.get("drawCount")
        if result_draw_count is None or isinstance(result_draw_count, bool) or \
                not isinstance(result_draw_count, int):
            raise ReleasedProviderError(
                "released_provider_draw_count_missing",
                "published provider output requires integer drawCount")
        if int(result_draw_count) != int(draw_count):
            raise ReleasedProviderError(
                "released_provider_draw_count_mismatch",
                f"{result_draw_count} != {draw_count}")
        for field in ("providerId", "providerVersion", "providerKind"):
            value = result.get(field)
            expected = descriptor.get(field)
            if value not in (None, "") and expected not in (None, "") and \
                    str(value) != str(expected):
                raise ReleasedProviderError(
                    f"released_provider_{field}_mismatch",
                    f"{value!r} != {expected!r}")
            if descriptor.get(field) in (None, "") and value not in (None, ""):
                descriptor[field] = str(value)
        if descriptor.get("providerKind") == "fixture_stub":
            descriptor["authoritative"] = False
            descriptor["productionEquivalent"] = False
            descriptor["isFixtureStub"] = True
        descriptor["contractVersion"] = RELEASED_PROVIDER_CONTRACT_VERSION
        descriptor["interfaceVersion"] = RELEASED_PROVIDER_CONTRACT_VERSION
    origin_valid = result.get("originValid")
    if origin_valid is None:
        origin_valid = result.get("originValidated")
    if origin_valid is None:
        origin_valid = provenance.get("originValid")
    if origin_valid is None:
        origin_valid = provenance.get("originValidated")
    if origin_valid is False:
        raise ReleasedProviderError(
            str(result.get("reason")
                or (coverage.get("reason") if isinstance(coverage, Mapping) else None)
                or "released_provider_origin_invalid"))
    if origin_valid is not True:
        if published:
            # Published provider output identity (caseId/origin/player/game)
            # was verified above; fixture stub outputs remain explicitly
            # non-authoritative instead of claiming production origin awareness.
            origin_valid = True
        elif descriptor.get("originValidated") is True:
            origin_valid = True
        else:
            raise ReleasedProviderError(
                "released_provider_origin_validity_missing",
                "provider result must attest originValid=True or implement the "
                "published released-comparator-provider-1 identity contract")
    if published:
        source = (result.get("source")
                  or result.get("providerId")
                  or descriptor.get("providerId")
                  or provenance.get("source")
                  or provenance.get("providerId"))
        version = (result.get("version")
                   or result.get("providerVersion")
                   or descriptor.get("providerVersion")
                   or provenance.get("version")
                   or provenance.get("providerVersion"))
    else:
        source = (result.get("source")
                  or provenance.get("source")
                  or provenance.get("providerId")
                  or result.get("candidateId")
                  or descriptor.get("providerId"))
        version = (result.get("version")
                   or provenance.get("version")
                   or provenance.get("providerVersion")
                   or result.get("candidateVersion")
                   or descriptor.get("providerVersion"))
    if not _nonempty_str(source):
        raise ReleasedProviderError(
            "released_provider_source_missing",
            "provider result requires nonempty source")
    if not _nonempty_str(version):
        raise ReleasedProviderError(
            "released_provider_version_missing",
            "provider result requires nonempty version")
    explicit_scoring = (result.get("scoringVersion")
                        or result.get("outputScoringVersion")
                        or provenance.get("scoringVersion"))
    score_draws = result.get("scoreDraws")
    box_draws = result.get("boxScoreDraws")
    minutes_draws = result.get("minutesDraws")
    official_zero = bool(
        result.get("externalZeroOverride") is True
        or result.get("overrideApplied") is True
        or str(result.get("forecastBasis") or "") == STATUS_OFFICIAL_ZERO)
    if official_zero and score_draws is None:
        raise ReleasedProviderError(
            "released_provider_official_zero_missing_draws",
            "official zero provider output requires explicit zero scoreDraws")
    if score_draws is None and box_draws is None:
        raise ReleasedProviderError(
            "released_provider_missing_draws",
            "provider result requires scoreDraws or boxScoreDraws")
    if explicit_scoring is not None and scoring_version is not None and \
            str(explicit_scoring) != str(scoring_version):
        # Coherent whole box lines are rescoreable under the active scorer;
        # score-only artifacts with a mismatched scoring version are rejected.
        if box_draws is None:
            raise ReleasedProviderError(
                "released_provider_scoring_version_mismatch",
                f"{explicit_scoring} != {scoring_version}")
    resolved_scoring = (str(explicit_scoring) if explicit_scoring is not None
                        else (str(scoring_version) if scoring_version is not None
                              else None))
    if score_draws is not None:
        if isinstance(score_draws, Mapping):
            raise ReleasedProviderError("released_provider_invalid_score_draws")
        try:
            values = [float(value) for value in score_draws]
        except (TypeError, ValueError) as error:
            raise ReleasedProviderError(
                "released_provider_non_numeric_score_draws") from error
        if len(values) != int(draw_count):
            raise ReleasedProviderError(
                "released_provider_draw_count_mismatch",
                f"{len(values)} != {draw_count}")
        if not all(math.isfinite(value) for value in values):
            raise ReleasedProviderError("released_provider_nonfinite_score_draws")
        score_draws_out = values
        usable_draw_count = len(values)
    else:
        score_draws_out = None
        usable_draw_count = 0
    if box_draws is not None:
        if not isinstance(box_draws, Mapping) or not box_draws:
            raise ReleasedProviderError(
                "released_provider_invalid_box_draws",
                "boxScoreDraws must be a nonempty mapping of scorer fields")
        lengths = set()
        for value in box_draws.values():
            try:
                lengths.add(len(value))
            except TypeError as error:
                raise ReleasedProviderError(
                    "released_provider_invalid_box_draws") from error
        if lengths != {int(draw_count)}:
            raise ReleasedProviderError(
                "released_provider_draw_count_mismatch",
                f"boxScoreDraws lengths {sorted(lengths)} != {draw_count}")
        if score_draws_out is None:
            usable_draw_count = int(draw_count)
    if minutes_draws is not None:
        try:
            minutes_out = [float(value) for value in minutes_draws]
        except (TypeError, ValueError) as error:
            raise ReleasedProviderError(
                "released_provider_non_numeric_minutes") from error
        if len(minutes_out) != int(draw_count) or \
                not all(math.isfinite(value) and value >= 0.0 for value in minutes_out):
            raise ReleasedProviderError("released_provider_invalid_minutes")
    else:
        minutes_out = None
    if official_zero:
        if box_draws is not None or minutes_out is not None:
            raise ReleasedProviderError(
                "released_provider_official_override_invalid_lines",
                "official status zero must not invent box or minutes lines")
        if score_draws_out is None or any(value != 0.0 for value in score_draws_out):
            raise ReleasedProviderError(
                "released_provider_official_zero_nonzero_draws")
        usable_draw_count = len(score_draws_out)
    normalized_provenance = copy.deepcopy(dict(provenance))
    normalized_provenance.setdefault("source", str(source))
    normalized_provenance.setdefault("version", str(version))
    normalized_provenance.setdefault("originValid", True)
    if descriptor.get("providerId") is not None:
        normalized_provenance.setdefault("providerId", descriptor["providerId"])
    if descriptor.get("providerVersion") is not None:
        normalized_provenance.setdefault(
            "providerVersion", descriptor["providerVersion"])
    if descriptor.get("providerKind") is not None:
        normalized_provenance.setdefault("providerKind", descriptor["providerKind"])
    if descriptor.get("interfaceVersion") is not None:
        normalized_provenance.setdefault(
            "interfaceVersion", descriptor["interfaceVersion"])
    if descriptor.get("contractVersion") is not None:
        normalized_provenance.setdefault(
            "providerContractVersion", descriptor["contractVersion"])
    configuration = result.get("configuration")
    configuration_classification = None
    if isinstance(configuration, Mapping):
        configuration_classification = configuration.get("classification")
    elif isinstance(result.get("configurationClassification"), str):
        configuration_classification = result["configurationClassification"]
    if configuration_classification is not None:
        normalized_provenance.setdefault(
            "configurationClassification", configuration_classification)
    if published:
        descriptor["authoritative"] = bool(
            descriptor.get("authoritative") is True
            and descriptor.get("providerKind") == "production")
        descriptor["productionEquivalent"] = bool(
            descriptor.get("productionEquivalent") is True
            and descriptor.get("providerKind") == "production")
    return {
        "contractVersion": CONTRACT_VERSION,
        "interfaceVersion": descriptor.get("interfaceVersion")
        or LEGACY_RELEASED_PROVIDER_INTERFACE_VERSION,
        "providerContractVersion": descriptor.get("contractVersion"),
        "providerDescriptor": descriptor,
        "originValid": True,
        "originValidationMode": (
            "published_provider_output_identity" if published
            else "provider_attestation"),
        "providerId": descriptor.get("providerId"),
        "providerVersion": descriptor.get("providerVersion"),
        "providerKind": descriptor.get("providerKind"),
        "authoritative": bool(descriptor.get("authoritative")),
        "productionEquivalent": bool(descriptor.get("productionEquivalent")),
        "isFixtureStub": bool(descriptor.get("isFixtureStub")),
        "source": str(source),
        "version": str(version),
        "scoringVersion": resolved_scoring,
        "scoringVersionExplicit": explicit_scoring is not None,
        "scoringWeights": copy.deepcopy(
            result.get("scoringWeights")
            if isinstance(result.get("scoringWeights"), Mapping)
            else (dict(scoring_weights) if isinstance(scoring_weights, Mapping)
                  else None)),
        "scoreDraws": score_draws_out,
        "boxScoreDraws": copy.deepcopy(box_draws),
        "minutesDraws": minutes_out,
        "forecastBasis": str(result.get("forecastBasis")
                             or "released_simulator_reference"),
        "coverage": copy.deepcopy(coverage)
        if coverage is not None else {"status": STATUS_USABLE},
        "flags": copy.deepcopy(result.get("flags"))
        if isinstance(result.get("flags"), Mapping) else {},
        "configuration": copy.deepcopy(configuration)
        if isinstance(configuration, Mapping) else {},
        "configurationClassification": configuration_classification,
        "sourceVersions": copy.deepcopy(result.get("sourceVersions"))
        if isinstance(result.get("sourceVersions"), Mapping) else {},
        "lineEvidence": copy.deepcopy(result.get("lineEvidence"))
        if isinstance(result.get("lineEvidence"), Mapping) else None,
        "scenarioIds": copy.deepcopy(result.get("scenarioIds")),
        "seed": int(result.get("seed", seed)),
        "drawCount": int(draw_count),
        "officialStatusZero": official_zero,
        "externalZeroOverride": bool(result.get("externalZeroOverride") or official_zero),
        "overrideApplied": bool(result.get("overrideApplied")),
        "provenance": normalized_provenance,
        "usableDrawCount": int(usable_draw_count),
    }


class StubReleasedProvider:
    """Deterministic fixture provider implementing ``released-comparator-provider-1``.

    A03b owns the real ``replay_origin.FixtureReleasedComparatorProvider`` /
    ``ReleasedProductionComparatorProvider`` classes; this lightweight stub is
    only a test fixture in the A04a track and never touches the database or
    the default forecast path.  It implements the published A03b interface
    (``describe()``, ``source_fit_manifest()``,
    ``predict(case, draw_count=320, seed=None, scoring_weights=None,
    metadata=None)``) and keeps ``predict_case``/``isReleasedProvider`` as
    backwards-compatible aliases for the earlier A04a fixture tests.
    """

    contractVersion = RELEASED_PROVIDER_CONTRACT_VERSION
    interfaceVersion = RELEASED_PROVIDER_CONTRACT_VERSION
    providerContractVersion = RELEASED_PROVIDER_CONTRACT_VERSION
    providerId = "stub_released_comparator"
    providerVersion = "stub-released-provider-1"
    providerKind = "fixture_stub"
    authoritative = False
    productionEquivalent = False
    originValidated = True
    isReleasedProvider = True
    source = "stub_released_simulator"
    version = "stub-released-simulator-1"
    originPolicy = "fixture_origin_valid_attestation"
    capabilities = {
        "completeLines": False,
        "minutes": False,
        "disciplineEvidence": False,
        "officialStatusZero": True,
        "coveragePolicy": True,
        "scoreOnlyView": True,
        "rescoreableView": False,
        "alternateScoringWeights": False,
        "deterministicSeed": True,
        "originAware": True,
        "stub": True,
        "productionEquivalent": False,
    }

    def __init__(self, *, provider_id=None, provider_version=None, source=None,
                 version=None, base_score=18.0, spread=12.0, seed_salt=0,
                 unavailable_cases=None, invalid_origin_cases=None,
                 scoring_version_override=None, draws_by_case=None,
                 originValidated=True):
        if provider_id is not None:
            self.providerId = str(provider_id)
        if provider_version is not None:
            self.providerVersion = str(provider_version)
        if source is not None:
            self.source = str(source)
        if version is not None:
            self.version = str(version)
        self.base_score = float(base_score)
        self.spread = float(spread)
        self.seed_salt = int(seed_salt)
        self.unavailable_cases = frozenset(str(item) for item in
                                           (unavailable_cases or ()))
        self.invalid_origin_cases = frozenset(str(item) for item in
                                              (invalid_origin_cases or ()))
        self.scoring_version_override = scoring_version_override
        self.draws_by_case = copy.deepcopy(draws_by_case or {})
        self.originValidated = bool(originValidated)
        self.providerKind = "fixture_stub"
        self.authoritative = False
        self.productionEquivalent = False
        self.capabilities = copy.deepcopy(type(self).capabilities)

    def source_fit_manifest(self):
        base = {
            "contractVersion": RELEASED_PROVIDER_CONTRACT_VERSION,
            "providerId": self.providerId,
            "providerVersion": self.providerVersion,
            "providerKind": self.providerKind,
            "stub": True,
            "productionEquivalent": False,
            "authoritative": False,
            "source": self.source,
            "version": self.version,
            "seedSalt": self.seed_salt,
            "baseScore": self.base_score,
            "spread": self.spread,
            "note": ("A04a deterministic fixture stub for fallback contract "
                     "tests; A03b production provider replaces at integration"),
        }
        base["sourceFingerprint"] = _sha256_json(base)
        return base

    def describe(self):
        manifest = self.source_fit_manifest()
        return {
            "contractVersion": RELEASED_PROVIDER_CONTRACT_VERSION,
            "providerId": self.providerId,
            "providerVersion": self.providerVersion,
            "providerKind": self.providerKind,
            "authoritative": False,
            "productionEquivalent": False,
            "stub": True,
            "capabilities": copy.deepcopy(self.capabilities),
            "source": self.source,
            "version": self.version,
            "originValidated": self.originValidated,
            "originPolicy": self.originPolicy,
            "sourceFitManifestSha256": _sha256_json(manifest),
            "sourceFingerprint": manifest["sourceFingerprint"],
            "note": ("A04a deterministic fixture stub; not production authority"),
        }

    @staticmethod
    def _case_id(case):
        return str(case.get("caseId") or "|".join((
            str(case.get("origin")), str(case.get("targetDate")),
            str(case.get("playerId")), str(case.get("gameId")))))

    def _draws_for(self, case, draw_count, seed, scoring_version):
        case_id = self._case_id(case)
        provided = self.draws_by_case.get(case_id)
        if provided is not None:
            values = [float(value) for value in provided]
            if len(values) != int(draw_count):
                raise ReleasedProviderError(
                    "stub_provider_fixture_draw_count_mismatch",
                    f"{len(values)} != {draw_count}")
            return values
        draws = []
        for index in range(int(draw_count)):
            digest = hashlib.sha256(
                f"{self.providerId}|{self.seed_salt}|{case_id}|{seed}|"
                f"{scoring_version}|{index}".encode("utf-8")).digest()
            unit = int.from_bytes(digest[:8], "big") / float(2 ** 64)
            # Deterministic non-zero distribution with mean ~= base_score.
            value = self.base_score + self.spread * (2.0 * unit - 1.0)
            draws.append(round(value, 2))
        return draws

    def _base_output(self, case, draw_count, seed, weights, scoring_version,
                     coverage, forecast_basis):
        case_id = self._case_id(case)
        n = int(draw_count)
        configuration = {
            "classification": "fixture_stub_non_production",
            "authoritative": False,
            "productionEquivalent": False,
            "verifiedProduction": False,
            "historicalReference": False,
            "diagnosticOnly": True,
            "reasons": ["FIXTURE_STUB_NOT_PRODUCTION"],
            "approximationLabels": ["FIXTURE_STUB_PROVIDER"],
            "applied": {},
            "available": {},
            "modelVersion": self.version,
            "scoringVersion": str(scoring_version) if scoring_version else None,
        }
        provenance = {
            "source": self.source,
            "version": self.version,
            "providerId": self.providerId,
            "providerVersion": self.providerVersion,
            "providerKind": self.providerKind,
            "interfaceVersion": self.contractVersion,
            "providerContractVersion": self.contractVersion,
            "originValid": True,
            "originPolicy": self.originPolicy,
            "scoringVersion": (str(scoring_version)
                               if scoring_version is not None else None),
            "seed": int(seed),
            "drawCount": n,
            "fixtureOnly": True,
            "note": ("deterministic fixture released comparator; A03b "
                     "production provider replaces at integration"),
        }
        return {
            "contractVersion": RELEASED_PROVIDER_CONTRACT_VERSION,
            "providerId": self.providerId,
            "providerVersion": self.providerVersion,
            "providerKind": self.providerKind,
            "candidateId": self.providerId,
            "candidateVersion": self.providerVersion,
            "caseId": case_id,
            "outcomeId": case.get("outcomeId"),
            "playerId": case.get("playerId"),
            "gameId": case.get("gameId"),
            "origin": case.get("origin"),
            "targetDate": case.get("targetDate"),
            "featureVersion": case.get("featureVersion"),
            "league": case.get("league") or "unknown",
            "scoringVersion": (str(scoring_version)
                               if scoring_version is not None else None),
            "scoringWeights": copy.deepcopy(weights),
            "seed": int(seed),
            "drawCount": n,
            "forecastBasis": forecast_basis,
            "coverage": copy.deepcopy(coverage),
            "scenarioIds": [f"{case_id}::draw::{index:04d}"
                            for index in range(n)],
            "trainingCutoff": case.get("trainingCutoff") or "fixture",
            "sourceVersions": {
                "provider": self.providerVersion,
                "source": self.source,
                "version": self.version,
            },
            "configuration": configuration,
            "flags": {
                "fixtureStub": True,
                "productionEquivalent": False,
                "officialStatusZero": False,
            },
            "provenance": provenance,
            "modelVersion": self.version,
            "source": self.source,
            "version": self.version,
            "originValid": True,
            "originValidated": True,
            "lineEvidence": {
                "lineDrawCount": 0,
                "note": "score-only stub fixture; no complete box lines",
            },
        }

    def _predict(self, case, *, draw_count=320, seed=0, scoring_weights=None,
                 explicit_scoring_version=None, metadata=None):
        if not isinstance(case, Mapping):
            raise ReleasedProviderError("stub_provider_invalid_case")
        case_id = self._case_id(case)
        weights = (dict(scoring_weights)
                   if isinstance(scoring_weights, Mapping) else {})
        requested_version = (str(explicit_scoring_version)
                             if explicit_scoring_version is not None
                             else _provider_scoring_version(weights))
        resolved_version = (self.scoring_version_override
                            or requested_version)
        required = ("origin", "targetDate", "playerId", "gameId")
        origin_valid = all(case.get(field) not in (None, "") for field in required)
        if case.get("releasedOriginValid") is False or \
                case_id in self.invalid_origin_cases:
            origin_valid = False
        if not origin_valid:
            return {
                "available": False,
                "contractVersion": RELEASED_PROVIDER_CONTRACT_VERSION,
                "providerId": self.providerId,
                "providerVersion": self.providerVersion,
                "providerKind": self.providerKind,
                "originValid": False,
                "reason": "released_provider_origin_invalid",
                "source": self.source,
                "version": self.version,
                "scoringVersion": (str(resolved_version)
                                   if resolved_version else None),
            }
        n = int(draw_count)
        if case_id in self.unavailable_cases:
            output = self._base_output(
                case, n, int(seed), weights, resolved_version,
                {"status": STATUS_UNAVAILABLE,
                 "reason": "released_provider_case_unavailable",
                 "rescoringAvailable": False},
                "unavailable")
            output["scoreDraws"] = None
            output["boxScoreDraws"] = None
            output["minutesDraws"] = None
            output["scenarioIds"] = []
            output["flags"]["unavailableReason"] = "released_provider_case_unavailable"
            output["lineEvidence"] = {
                "lineDrawCount": 0,
                "missingReason": "released_provider_case_unavailable",
            }
            return output
        if n <= 0:
            raise ReleasedProviderError("stub_provider_invalid_draw_count")
        draws = self._draws_for(case, n, int(seed), resolved_version)
        output = self._base_output(
            case, n, int(seed), weights, resolved_version,
            {"status": STATUS_USABLE,
             "reason": "released_comparator_reference",
             "rescoringAvailable": False},
            "released_simulator_reference_stub")
        output["scoreDraws"] = draws
        output["boxScoreDraws"] = None
        output["minutesDraws"] = None
        if metadata is not None:
            output["provenance"]["requestMetadata"] = copy.deepcopy(metadata)
            output["metadata"] = copy.deepcopy(metadata)
        return output

    def predict_case(self, case, *, draw_count=320, seed=0,
                     scoring_weights=None, scoring_version=None):
        return self._predict(case, draw_count=draw_count, seed=seed,
                             scoring_weights=scoring_weights,
                             explicit_scoring_version=scoring_version)

    def predict(self, case, draw_count=320, seed=None, scoring_weights=None,
                metadata=None):
        resolved_seed = (int(seed) if seed is not None
                         else int(case.get("seed") or 0)
                         if isinstance(case, Mapping) else 0)
        return self._predict(case, draw_count=draw_count, seed=resolved_seed,
                             scoring_weights=scoring_weights, metadata=metadata)


# ---------------------------------------------------------------------------
# Component / ensemble independence and effective-weight policy helpers
def component_independence(output_or_status, *, status=None):
    """Return independence metadata for an ensemble component.

    A component that delegated to the released model is fallback, not
    independent evidence.  Excluded/unavailable and official-zero components
    are not independent model evidence either.  Native usable components and
    genuine non-delegating component models remain independent.
    """
    if isinstance(output_or_status, Mapping):
        declared_status = (status if status is not None
                           else classify_output(output_or_status))
        output = output_or_status
    else:
        declared_status = normalize_status(status if status is not None
                                           else output_or_status) or STATUS_USABLE
        output = {}
    canonical = normalize_status(declared_status) or STATUS_USABLE
    outcome = output.get("predictionOutcome") if isinstance(output, Mapping) else None
    fallback_meta = None
    if isinstance(outcome, Mapping) and isinstance(outcome.get("fallbackMetadata"), Mapping):
        fallback_meta = outcome["fallbackMetadata"]
    coverage = output.get("coverage") if isinstance(output, Mapping) else None
    if fallback_meta is None and isinstance(coverage, Mapping):
        if isinstance(coverage.get("fallback"), Mapping):
            fallback_meta = coverage["fallback"]
    provenance = output.get("provenance") if isinstance(output, Mapping) else None
    if fallback_meta is None and isinstance(provenance, Mapping):
        if isinstance(provenance.get("fallback"), Mapping):
            fallback_meta = provenance["fallback"]
    delegated = False
    if isinstance(fallback_meta, Mapping):
        delegated = bool(fallback_meta.get("delegatedToReleased") is True)
    if isinstance(outcome, Mapping) and outcome.get("delegatedToReleased") is True:
        delegated = True
    if isinstance(output, Mapping):
        if output.get("delegatedToReleased") is True:
            delegated = True
        for source in (coverage, provenance):
            if isinstance(source, Mapping) and source.get("delegatedToReleased") is True:
                delegated = True
        basis = str(output.get("forecastBasis") or "").casefold()
        if "released_model_fallback" in basis or "released_reference" in basis:
            delegated = True
    independent = bool(canonical == STATUS_USABLE and not delegated)
    fallback_source = None
    fallback_version = None
    fallback_reason = None
    if isinstance(fallback_meta, Mapping):
        fallback_source = fallback_meta.get("source")
        fallback_version = fallback_meta.get("version")
        fallback_reason = fallback_meta.get("reason")
    return {
        "status": canonical,
        "delegatedToReleased": delegated,
        "independentEvidence": independent,
        "fallbackSource": fallback_source,
        "fallbackVersion": fallback_version,
        "fallbackReason": fallback_reason,
    }


def expected_effective_weights(configured_weights, availability, statuses, *,
                               policy="renormalize",
                               baseline_component_id=None):
    """Reference implementation of the frozen ensemble fallback policy.

    Mirrors ``ml_ensemble._effective_component_weights`` so coverage audits can
    verify that a reported effective-weight vector follows the predeclared
    policy without refitting or silently changing weights.
    """
    if policy not in ("renormalize", "baseline_fallback"):
        raise ValueError(f"unknown ensemble fallback policy: {policy!r}")
    configured = {str(cid): float(weight)
                  for cid, weight in configured_weights.items()
                  if float(weight) > 0.0}
    missing = sorted(cid for cid in configured
                     if not bool(availability.get(cid, False)))
    fallback_components = sorted(
        cid for cid in configured
        if bool(availability.get(cid, False))
        and str(statuses.get(cid, "")).casefold() == STATUS_FALLBACK)
    if policy == "baseline_fallback" and missing:
        baseline_id = str(baseline_component_id) if baseline_component_id else None
        if baseline_id and bool(availability.get(baseline_id, False)):
            return {
                "effectiveWeights": {baseline_id: 1.0},
                "policy": policy,
                "missingComponents": missing,
                "renormalized": False,
                "fallbackUsed": True,
                "reason": "missing_component_baseline_fallback",
                "baselineFallback": True,
                "fallbackComponents": fallback_components,
            }
        return {
            "effectiveWeights": {},
            "policy": policy,
            "missingComponents": missing,
            "renormalized": False,
            "fallbackUsed": True,
            "reason": "missing_component_and_baseline_unavailable",
            "baselineFallback": True,
            "fallbackComponents": fallback_components,
        }
    available_positive = {cid: weight for cid, weight in configured.items()
                          if bool(availability.get(cid, False))}
    total = sum(available_positive.values())
    if total <= 0.0:
        return {
            "effectiveWeights": {},
            "policy": policy,
            "missingComponents": missing,
            "renormalized": False,
            "fallbackUsed": True,
            "reason": "no_component_available",
            "baselineFallback": False,
            "fallbackComponents": fallback_components,
        }
    effective = {cid: weight / total
                 for cid, weight in sorted(available_positive.items())}
    reason = ("missing_component_renormalized" if missing else
              ("component_explicit_fallback" if fallback_components else None))
    return {
        "effectiveWeights": effective,
        "policy": policy,
        "missingComponents": missing,
        "renormalized": bool(missing),
        "fallbackUsed": bool(missing or fallback_components),
        "reason": reason,
        "baselineFallback": False,
        "fallbackComponents": fallback_components,
    }


def ensemble_accounting_from_output(output):
    """Extract ensemble coverage/effective-weight accounting from an output."""
    if not isinstance(output, Mapping):
        return None
    coverage = output.get("coverage") if isinstance(output.get("coverage"), Mapping) else {}
    effective = (output.get("effectiveWeights")
                 or output.get("modelWeights")
                 or coverage.get("effectiveWeights")
                 or coverage.get("modelWeights"))
    configured = output.get("configuredWeights") or coverage.get("configuredWeights")
    statuses = output.get("componentCoverage") or coverage.get("componentStatuses")
    fallback_policy = output.get("fallbackPolicy") or coverage.get("fallbackPolicy")
    component_independence = coverage.get("componentIndependence")
    if not any(value is not None for value in (
            effective, configured, statuses, fallback_policy)):
        return None
    statuses_out = {}
    if isinstance(statuses, Mapping):
        statuses_out = {str(cid): normalize_status(status) or str(status)
                        for cid, status in statuses.items()}
    effective_out = {}
    if isinstance(effective, Mapping):
        effective_out = {str(cid): float(weight)
                         for cid, weight in effective.items()}
    configured_out = {}
    if isinstance(configured, Mapping):
        configured_out = {str(cid): float(weight)
                          for cid, weight in configured.items()}
    independence_out = {}
    if isinstance(component_independence, Mapping):
        for cid, value in component_independence.items():
            if isinstance(value, Mapping):
                independence_out[str(cid)] = {
                    "status": normalize_status(value.get("status")) or value.get("status"),
                    "delegatedToReleased": bool(value.get("delegatedToReleased")),
                    "independentEvidence": bool(value.get("independentEvidence")),
                    "fallbackSource": value.get("fallbackSource"),
                    "fallbackVersion": value.get("fallbackVersion"),
                    "fallbackReason": value.get("fallbackReason"),
                }
    if not independence_out:
        for cid, status in statuses_out.items():
            independence_out[cid] = component_independence(status)
    weight_sum = float(sum(effective_out.values())) if effective_out else 0.0
    return {
        "configuredWeights": configured_out,
        "effectiveWeights": effective_out,
        "effectiveWeightSum": weight_sum,
        "fallbackPolicy": fallback_policy,
        "renormalized": bool(coverage.get("renormalized")),
        "componentStatuses": statuses_out,
        "componentIndependence": independence_out,
        "independentComponentIds": sorted(
            cid for cid, entry in independence_out.items()
            if entry.get("independentEvidence")),
        "nonIndependentComponentIds": sorted(
            cid for cid, entry in independence_out.items()
            if not entry.get("independentEvidence")),
        "effectiveWeightSumValid": bool(
            (not effective_out) or abs(weight_sum - 1.0) <= 1e-9),
    }


# ---------------------------------------------------------------------------
# Coverage accounting (all-eligible vs common-usable denominators)
COVERAGE_DENOMINATORS = {
    "evaluationCases": "all evaluation cases in the replay",
    "eligiblePlayedCases": (
        "evaluation cases with a verified played outcome record; missing/DNP "
        "outcomes are reported separately"),
    "allEligible": (
        "eligible played cases with a usable, fallback, or official_status_zero "
        "prediction scored under the predeclared fallback policy"),
    "commonUsable": (
        "eligible played cases with a native usable (non-fallback, "
        "non-official) candidate prediction and an available paired reference"),
    "usableStrict": (
        "eligible played cases with a native usable candidate prediction "
        "regardless of reference availability"),
    "fallback": "eligible played cases graded as explicit fallback",
    "excluded": "eligible played cases with no distribution (excluded/unavailable)",
}


def summarize_coverage_records(records):
    """Summarize contract coverage with explicit denominators and strata.

    ``records`` is an iterable of mappings with at least ``status``
    (canonical), ``eligible``, ``scored`` and optional ``strata``,
    ``baselineAvailable``, ``fallbackMetadata`` and ``ensemble``.
    """
    records = list(records)
    dimension_names = ("roleBucket", "historyBucket", "leadBucket")

    def status_counts(items):
        counts = Counter()
        for item in items:
            counts[str(item.get("status"))] += 1
        return {
            "usable": int(counts.get(STATUS_USABLE, 0)),
            "fallback": int(counts.get(STATUS_FALLBACK, 0)),
            "excluded": int(counts.get(STATUS_EXCLUDED, 0)),
            "officialStatusZero": int(counts.get(STATUS_OFFICIAL_ZERO, 0)),
        }

    eligible = [item for item in records if item.get("eligible")]
    scored_all = [item for item in eligible if item.get("scored")]
    scored_common_usable = [
        item for item in scored_all
        if item.get("status") == STATUS_USABLE
        and item.get("baselineAvailable") is True
    ]
    scored_usable_strict = [
        item for item in scored_all if item.get("status") == STATUS_USABLE
    ]
    fallback_scored = [
        item for item in scored_all if item.get("status") == STATUS_FALLBACK
    ]
    official_scored = [
        item for item in scored_all if item.get("status") == STATUS_OFFICIAL_ZERO
    ]
    excluded_eligible = [
        item for item in eligible if item.get("status") == STATUS_EXCLUDED
    ]

    def weights(items):
        return float(sum(float(item.get("caseWeight", 1.0)) for item in items))

    def metrics_proxy(items):
        return {
            "cases": len(items),
            "weightSum": weights(items),
            "distinctOutcomes": len({
                item.get("outcomeId") for item in items
                if item.get("outcomeId") is not None}),
        }

    strata = {}
    for dimension in dimension_names:
        groups = defaultdict(list)
        for item in records:
            value = (item.get("strata") or {}).get(dimension, "unknown")
            groups[str(value)].append(item)
        dimension_out = {}
        for value, items in sorted(groups.items()):
            eligible_items = [item for item in items if item.get("eligible")]
            scored_items = [item for item in eligible_items if item.get("scored")]
            common_items = [
                item for item in scored_items
                if item.get("status") == STATUS_USABLE
                and item.get("baselineAvailable") is True
            ]
            dimension_out[value] = {
                "evaluationCases": len(items),
                "eligiblePlayedCases": len(eligible_items),
                "allEligibleScoredCases": len(scored_items),
                "commonUsableScoredCases": len(common_items),
                "statusCounts": status_counts(items),
                "eligibleStatusCounts": status_counts(eligible_items),
                "scoredStatusCounts": status_counts(scored_items),
                "ensembleAccounting": summarize_ensemble_accounting([
                    item.get("ensemble") for item in items
                    if isinstance(item.get("ensemble"), Mapping)]),
                "denominator": {
                    "allEligible": len(scored_items),
                    "commonUsable": len(common_items),
                },
            }
        strata[dimension] = dimension_out

    ensembles = [item.get("ensemble") for item in records
                 if isinstance(item.get("ensemble"), Mapping)]
    ensemble_summary = summarize_ensemble_accounting(ensembles)
    return {
        "contractVersion": CONTRACT_VERSION,
        "denominators": copy.deepcopy(COVERAGE_DENOMINATORS),
        "counts": {
            "evaluationCases": len(records),
            "eligiblePlayedCases": len(eligible),
            "allEligibleScoredCases": len(scored_all),
            "commonUsableScoredCases": len(scored_common_usable),
            "usableStrictScoredCases": len(scored_usable_strict),
            "fallbackScoredCases": len(fallback_scored),
            "officialStatusZeroScoredCases": len(official_scored),
            "excludedEligibleCases": len(excluded_eligible),
            "statusCounts": status_counts(records),
            "eligibleStatusCounts": status_counts(eligible),
        },
        "allEligible": {
            "denominator": COVERAGE_DENOMINATORS["allEligible"],
            "cases": len(scored_all),
            "weightSum": weights(scored_all),
            "statusCounts": status_counts(scored_all),
            "summary": metrics_proxy(scored_all),
        },
        "commonUsable": {
            "denominator": COVERAGE_DENOMINATORS["commonUsable"],
            "cases": len(scored_common_usable),
            "weightSum": weights(scored_common_usable),
            "statusCounts": status_counts(scored_common_usable),
            "summary": metrics_proxy(scored_common_usable),
        },
        "usableStrict": {
            "denominator": COVERAGE_DENOMINATORS["usableStrict"],
            "cases": len(scored_usable_strict),
            "weightSum": weights(scored_usable_strict),
        },
        "fallback": {
            "denominator": COVERAGE_DENOMINATORS["fallback"],
            "cases": len(fallback_scored),
            "weightSum": weights(fallback_scored),
        },
        "excluded": {
            "denominator": COVERAGE_DENOMINATORS["excluded"],
            "eligibleCases": len(excluded_eligible),
            "cases": len(excluded_eligible),
            "weightSum": weights(excluded_eligible),
        },
        "officialStatusZero": {
            "cases": len(official_scored),
            "weightSum": weights(official_scored),
        },
        "strata": strata,
        "ensembleAccounting": ensemble_summary,
    }


def summarize_ensemble_accounting(ensemble_records):
    records = [record for record in ensemble_records
               if isinstance(record, Mapping)]
    if not records:
        return {
            "ensembleCases": 0,
            "casesWithEffectiveWeights": 0,
            "casesWithFallback": 0,
            "casesRenormalized": 0,
            "fallbackPolicyCounts": {},
            "componentStatusCounts": {},
            "componentIndependenceCounts": {},
            "nonIndependentComponentIds": [],
            "effectiveWeightSignatures": {},
            "allEffectiveWeightSumsValid": True,
        }
    policy_counts = Counter()
    status_counts = defaultdict(Counter)
    independence_counts = defaultdict(Counter)
    weight_signatures = Counter()
    non_independent = set()
    cases_with_weights = 0
    cases_with_fallback = 0
    cases_renormalized = 0
    all_valid = True
    for record in records:
        policy = record.get("fallbackPolicy")
        if policy is not None:
            policy_counts[str(policy)] += 1
        effective = record.get("effectiveWeights") or {}
        if effective:
            cases_with_weights += 1
            signature = _canonical_json({str(key): round(float(value), 12)
                                         for key, value in sorted(effective.items())})
            weight_signatures[signature] += 1
        if not record.get("effectiveWeightSumValid", True):
            all_valid = False
        if record.get("renormalized"):
            cases_renormalized += 1
        statuses = record.get("componentStatuses") or {}
        if any(str(status).casefold() == STATUS_FALLBACK
               for status in statuses.values()):
            cases_with_fallback += 1
        if str(record.get("status", "")).casefold() == STATUS_FALLBACK:
            cases_with_fallback += 1
        for cid, status in statuses.items():
            status_counts[str(cid)][str(status)] += 1
        for cid, entry in (record.get("componentIndependence") or {}).items():
            if isinstance(entry, Mapping):
                independent = bool(entry.get("independentEvidence"))
            else:
                independent = bool(entry)
            independence_counts[str(cid)][
                "independent" if independent else "nonIndependent"] += 1
            if not independent:
                non_independent.add(str(cid))
    return {
        "ensembleCases": len(records),
        "casesWithEffectiveWeights": cases_with_weights,
        "casesWithFallback": cases_with_fallback,
        "casesRenormalized": cases_renormalized,
        "fallbackPolicyCounts": dict(sorted(policy_counts.items())),
        "componentStatusCounts": {
            cid: dict(sorted(counts.items()))
            for cid, counts in sorted(status_counts.items())
        },
        "componentIndependenceCounts": {
            cid: dict(sorted(counts.items()))
            for cid, counts in sorted(independence_counts.items())
        },
        "nonIndependentComponentIds": sorted(non_independent),
        "effectiveWeightSignatures": dict(sorted(weight_signatures.items())),
        "allEffectiveWeightSumsValid": all_valid,
    }
