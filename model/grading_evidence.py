"""Consumer glue for the shared final-result and scoring-evidence classifier.

Assignment A17b.  The evidence semantics themselves live in
:mod:`fantasy_projections.result_evidence` (A17a); this module only exposes the
small JSON-safe views and availability helpers shared by scorecard, evaluation,
Lock-In/history and ML grading consumers so they report the same state.
"""
from __future__ import annotations

import copy
import math

from . import result_evidence

CONSUMER_VERSION = "a17b-grading-consumers-1"

_AUTHORITATIVE_GRADE_AVAILABILITIES = frozenset({"authoritative"})
_ERROR_REASONS = frozenset({
    "CORRUPT", "INVALID", "CONTRADICTORY", "MISSING_ATTRIBUTE",
})


def is_discipline_required(weights):
    config = result_evidence.scoring_config_evidence(weights or {})
    return bool(config.get("disciplineRequired"))


def required_scoring_inputs(weights):
    return list(result_evidence.scoring_config_evidence(weights or {}).get("requiredInputs") or [])


def classify(record=None, scoring_weights=None, **kwargs):
    """Classify one record through the shared A17a classifier."""
    return result_evidence.classify_result(
        record, scoring_weights=scoring_weights, **kwargs)


def evidence_summary(classification):
    """JSON-safe compact evidence view for API/result payloads."""
    if not isinstance(classification, dict):
        return {
            "classifierVersion": result_evidence.CLASSIFIER_VERSION,
            "resultState": "missing_final",
            "gradeAvailability": "pending_missing_final",
            "gradeStatus": "pending",
            "scoringStatus": "not_evaluated",
            "authoritativeEligible": False,
            "provisionalSummaryEligible": False,
        }
    grade = classification.get("grade") or {}
    scoring = classification.get("scoring") or {}
    config = scoring.get("config") or {}
    appearance = classification.get("appearance") or {}
    observation = classification.get("observation") or {}
    reasons = list(classification.get("reasons") or [])
    return {
        "consumerVersion": CONSUMER_VERSION,
        "classifierVersion": classification.get("classifierVersion"),
        "resultState": classification.get("resultState"),
        "stateLabel": classification.get("stateLabel"),
        "resultStateLabel": classification.get("stateLabel"),
        "gradeAvailability": grade.get("availability"),
        "gradeStatus": grade.get("status"),
        "scoringEvidenceStatus": scoring.get("status"),
        "scoringStatus": scoring.get("status"),
        "scoringReason": scoring.get("reason"),
        "reason": grade.get("reason") or (reasons[0] if reasons else None),
        "reasons": reasons,
        "authoritativeEligible": bool(grade.get("authoritativeEligible")),
        "provisionalSummaryEligible": bool(grade.get("provisionalSummaryEligible")),
        "pending": bool(grade.get("pending")),
        "excludedNonappearance": bool(grade.get("excludedNonappearance")),
        "authoritativeFpts": scoring.get("authoritativeFpts"),
        "provisionalFpts": scoring.get("provisionalFpts"),
        "computedFpts": scoring.get("computedFpts"),
        "authoritativeFptsSource": scoring.get("authoritativeFptsSource"),
        "disciplineRequired": bool(scoring.get("disciplineRequired")),
        "disciplineWeights": copy.deepcopy(config.get("disciplineWeights") or {}),
        "disciplineVerified": scoring.get("disciplineVerified"),
        "disciplineUnverified": bool(scoring.get("disciplineUnverified")),
        "requiredInputs": list(scoring.get("requiredInputs") or []),
        "missingInputs": list(scoring.get("missingInputs") or []),
        "invalidInputs": list(scoring.get("invalidInputs") or []),
        "postedTotalEvidence": copy.deepcopy(scoring.get("postedTotalEvidence")),
        "provisionalNote": scoring.get("provisionalNote"),
        "originalStatus": classification.get("originalStatus"),
        "source": classification.get("source"),
        "sourceCanonical": classification.get("sourceCanonical"),
        "observation": copy.deepcopy(observation),
        "observationRevision": classification.get("observationRevision"),
        "evidenceKey": classification.get("evidenceKey"),
        "evidenceFingerprint": classification.get("evidenceFingerprint"),
        "minutes": appearance.get("minutes"),
        "minutesEvidence": appearance.get("minutesEvidence"),
        "verifiedPlayed": bool(appearance.get("verifiedPlayed")),
        "verifiedDnp": bool(appearance.get("verifiedDnp")),
    }


def classify_with_view(record=None, scoring_weights=None, **kwargs):
    classification = classify(record, scoring_weights=scoring_weights, **kwargs)
    return classification, evidence_summary(classification)


def authoritative_grade(classification):
    return result_evidence.authoritative_grade(classification)


def provisional_summary(classification):
    return result_evidence.provisional_summary(classification)


def evaluate_beat_threshold(classification, score_to_beat):
    return result_evidence.evaluate_beat_threshold(classification, score_to_beat)


def transition(previous, current):
    return result_evidence.classify_transition(previous, current)


def is_authoritative_played(classification):
    return bool(
        classification.get("resultState") == "verified_played"
        and (classification.get("scoring") or {}).get("status") == "verified_complete"
        and (classification.get("grade") or {}).get("availability") == "authoritative"
        and (classification.get("scoring") or {}).get("authoritativeFpts") is not None
        and math.isfinite(float((classification.get("scoring") or {}).get("authoritativeFpts")))
    )


def is_provisional_played(classification):
    return bool(
        classification.get("resultState") == "verified_played"
        and (classification.get("scoring") or {}).get("status")
        == "provisional_unverified_discipline"
    )


def ml_outcome_classification(outcome, weights=None):
    """Classify an ML outcome record using the shared classifier.

    ML outcome records carry a derived ``playedVerified`` boolean as well as
    the original source ``status``.  ``playedVerified`` is not a source status
    flag, so it is omitted before classification and only the preserved raw
    status/minutes/counts decide the result state.
    """
    if not isinstance(outcome, dict):
        return result_evidence.classify_result(
            None, scoring_weights=weights, missing_context={"reason": "outcome_not_a_mapping"})
    base = outcome
    evidence_input = outcome.get("evidenceRecord")
    if isinstance(evidence_input, dict):
        base = {**outcome, **evidence_input}
    record = {key: value for key, value in base.items()
              if key not in {"playedVerified", "positiveMinutes", "evidenceRecord"}}
    # outcome records built by ml_features use "minutes"; result_evidence
    # accepts either "min" or "minutes" and preserves explicit None.
    source = record.get("source") or "appearance"
    return result_evidence.classify_result(
        record, scoring_weights=weights, source=source)


def partition_outcomes(outcomes, weights=None):
    """Split outcomes into authoritative/provisional/excluded/diagnostic sets.

    Returns stable outcome-id lists and counts keyed by evidence state.  The
    input can be a mapping keyed by outcomeId or any iterable of outcome
    records.  ``outcomes`` itself is never mutated.
    """
    if isinstance(outcomes, dict):
        items = list(outcomes.items())
    else:
        items = []
        for index, outcome in enumerate(outcomes or ()):
            oid = (outcome.get("outcomeId") if isinstance(outcome, dict) else None)
            items.append((str(oid if oid is not None else index), outcome))
    buckets = {
        "authoritative": [],
        "provisional": [],
        "excludedNonappearance": [],
        "pendingUnknownIncomplete": [],
        "corruptContradictory": [],
        "missingFinal": [],
        "unavailableScoringEvidence": [],
    }
    by_result_state = {}
    by_grade_availability = {}
    details = {}
    for oid, outcome in items:
        oid = str(oid)
        classification = ml_outcome_classification(outcome, weights)
        result_state = classification.get("resultState")
        grade = classification.get("grade") or {}
        availability = grade.get("availability")
        by_result_state[result_state] = by_result_state.get(result_state, 0) + 1
        by_grade_availability[availability] = by_grade_availability.get(availability, 0) + 1
        if is_authoritative_played(classification):
            bucket = "authoritative"
        elif is_provisional_played(classification):
            bucket = "provisional"
        elif result_state == "verified_dnp":
            bucket = "excludedNonappearance"
        elif result_state == "unknown_incomplete":
            bucket = "pendingUnknownIncomplete"
        elif result_state == "corrupt_contradictory":
            bucket = "corruptContradictory"
        elif result_state == "missing_final":
            bucket = "missingFinal"
        elif availability == "unavailable_scoring_evidence":
            bucket = "unavailableScoringEvidence"
        else:
            bucket = "pendingUnknownIncomplete"
        buckets[bucket].append(oid)
        details[oid] = {
            "resultState": result_state,
            "gradeAvailability": availability,
            "gradeStatus": grade.get("status"),
            "scoringEvidenceStatus": (classification.get("scoring") or {}).get("status"),
            "scoringEvidenceReason": (classification.get("scoring") or {}).get("reason"),
            "authoritativeFpts": (classification.get("scoring") or {}).get("authoritativeFpts"),
            "provisionalFpts": (classification.get("scoring") or {}).get("provisionalFpts"),
            "computedFpts": (classification.get("scoring") or {}).get("computedFpts"),
            "authoritativeFptsSource": (
                classification.get("scoring") or {}).get("authoritativeFptsSource"),
            "reasons": list(classification.get("reasons") or []),
            "originalStatus": classification.get("originalStatus"),
            "evidenceFingerprint": classification.get("evidenceFingerprint"),
        }
    counts = {key: len(value) for key, value in buckets.items()}
    counts["total"] = len(items)
    counts["byResultState"] = by_result_state
    counts["byGradeAvailability"] = by_grade_availability
    return {
        "consumerVersion": CONSUMER_VERSION,
        "classifierVersion": result_evidence.CLASSIFIER_VERSION,
        "counts": counts,
        "buckets": buckets,
        "details": details,
        "authoritativeOutcomeIds": sorted(buckets["authoritative"]),
        "provisionalOutcomeIds": sorted(buckets["provisional"]),
        "excludedOutcomeIds": sorted(
            buckets["excludedNonappearance"] + buckets["pendingUnknownIncomplete"]
            + buckets["corruptContradictory"] + buckets["missingFinal"]
            + buckets["unavailableScoringEvidence"]),
    }
