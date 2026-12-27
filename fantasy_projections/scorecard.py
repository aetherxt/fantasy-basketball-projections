"""Persistent prospective Lock-In scorecard.

The scorecard grades pre-tip forecast revisions for players on the saved
roster against verified played appearances. Compact evaluation inputs survive
forecast-snapshot retention, so prospective calibration can accumulate over
the season and a requested lead-time cutoff can select the latest revision
that existed at least that many hours before tipoff. Beat probabilities use
the same strict rule as the live comparison: ``FPTS > scoreToBeat``; ties do
not count as a beat.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from itertools import product
import hashlib
import heapq
import json
import math
import sqlite3
import warnings as warnings_module
import zlib

import numpy as np

from . import final_resolution
from . import grading_evidence
from . import revision_store
from . import snapshot_identity
from . import schedule as schedule_model
from . import thresholds as threshold_stats
from . import utc_order
from .calibration import score_thresholds
from .model import score
from .service import pack, ts, unpack, utc

SCORECARD_VERSION = 1
HISTOGRAM_FORMAT_VERSION = 1
DISTRIBUTION_EVIDENCE_MISSING = "DISTRIBUTION_EVIDENCE_MISSING"
DISTRIBUTION_EVIDENCE_CORRUPT = "DISTRIBUTION_EVIDENCE_CORRUPT"
CORRECTION_EVIDENCE_MISSING = "CORRECTION_DISTRIBUTION_EVIDENCE_MISSING"
CORRECTION_EVIDENCE_CORRUPT = "CORRECTION_DISTRIBUTION_EVIDENCE_CORRUPT"
EVIDENCE_TABLE = "scorecard_distribution_evidence"
AUDIT_TABLE = "scorecard_grade_audit"
GRADE_STATUS_CURRENT = "current"
GRADE_STATUS_REMOVED_NONAPPEARANCE = "removed_nonappearance"
GRADE_STATUS_REMOVED_TIMING = "removed_timing_ineligible"
GRADE_STATUS_INVALIDATED_MISSING = "invalidated_evidence_missing"
GRADE_STATUS_INVALIDATED_CORRUPT = "invalidated_evidence_corrupt"
GRADE_STATUS_UNAVAILABLE_MISSING = "unavailable_evidence_missing"
GRADE_STATUS_UNAVAILABLE_CORRUPT = "unavailable_evidence_corrupt"
GRADE_STATUS_REMOVED_PROVISIONAL = "removed_scoring_provisional"
GRADE_STATUS_REMOVED_UNKNOWN = "removed_unknown_evidence"
GRADE_STATUS_PROVISIONAL = "provisional_summary_only"
GRADE_STATUS_INVALIDATED_COMPLETION = "invalidated_completion_evidence"
GRADE_STATUS_UNAVAILABLE_COMPLETION = "unavailable_completion_evidence"
UNAVAILABLE_STATUSES = {
    GRADE_STATUS_INVALIDATED_MISSING, GRADE_STATUS_INVALIDATED_CORRUPT,
    GRADE_STATUS_UNAVAILABLE_MISSING, GRADE_STATUS_UNAVAILABLE_CORRUPT,
    GRADE_STATUS_INVALIDATED_COMPLETION, GRADE_STATUS_UNAVAILABLE_COMPLETION,
}
PROVISIONAL_STATUSES = {GRADE_STATUS_REMOVED_PROVISIONAL, GRADE_STATUS_PROVISIONAL}
PENDING_EVIDENCE_STATUSES = {GRADE_STATUS_REMOVED_UNKNOWN}
GRID_QUANTILES = (.50, .75, .85, .90)
FALLBACK_THRESHOLDS = (10.0, 20.0, 30.0)
LEAD_BUCKETS = (
    {"key": "nearTip", "label": "Near tip (under 2 days)", "minHours": 0.0, "maxHours": 48.0},
    {"key": "twoToFourDays", "label": "2 to under 5 days", "minHours": 48.0, "maxHours": 120.0},
    {"key": "fivePlusDays", "label": "5 or more days", "minHours": 120.0, "maxHours": None},
)
RELIABILITY_BINS = 5
BOOTSTRAP_RESAMPLES = 200
# Model versions are compared only when their forecasts share a forecast
# origin or their lead times are close enough to be the same decision point.
MATCH_LEAD_WINDOW_HOURS = 24.0
MATCH_LEAD_RULE = (
    "match on the same player-game only when forecasts share the same issued_at "
    f"origin or their lead hours are within {MATCH_LEAD_WINDOW_HOURS:g} hours"
)

RECORD_COLUMNS = (
    "roster", "player", "game", "date", "week", "scoring_version", "model_version",
    "forecast_id", "issued_at", "tipoff", "lead_hours", "actual_fpts", "quantiles",
    "probabilities", "crps", "median_abs_error", "recorded_at", "result_known_from",
    "result_hash", "resolved_timing", "evidence_source",
)


def _issued_key(value):
    """Numeric UTC epoch key for literal timestamp sorting/comparison.

    Uses the shared canonical parser so valid legacy offset spellings sort by
    actual instant.  Invalid/blank values keep the historical ``-inf`` rank.
    """
    parsed = utc_order.parse_instant(value)
    if parsed is None:
        return float("-inf")
    return parsed.timestamp()


def _cutoff_identity(value):
    if value is None:
        return None
    return utc_order.cutoff_identity(value)


def _same_issued_instant(left, right):
    return utc_order.same_instant(left, right)


def _crps(draws, actual):
    values = np.sort(np.asarray(draws, dtype=float))
    n = len(values)
    return float(np.abs(values - actual).mean()
                 - np.dot(2 * np.arange(n) - n + 1, values) / n**2)


def _distribution_precision(scores):
    """Decimal places needed for shortest round-trip float representation."""
    precision = 0
    for value in scores:
        number = float(value)
        if number.is_integer():
            continue
        exponent = Decimal(repr(number)).as_tuple().exponent
        if isinstance(exponent, int) and exponent < 0:
            precision = max(precision, -exponent)
    return precision


def _build_distribution_evidence(draws):
    """Compact exact one-dimensional empirical FPTS histogram."""
    values = np.asarray(draws, dtype=float)
    if values.ndim != 1 or not len(values):
        raise ValueError("draws must be a non-empty one-dimensional sequence")
    if not np.isfinite(values).all():
        raise ValueError("draws must contain only finite numbers")
    scores, frequencies = np.unique(values, return_counts=True)
    score_list = [float(value) for value in scores]
    frequency_list = [int(value) for value in frequencies]
    payload = {
        "formatVersion": HISTOGRAM_FORMAT_VERSION,
        "scores": score_list,
        "frequencies": frequency_list,
        "sampleCount": int(values.size),
        "precision": _distribution_precision(score_list),
        "precisionMode": "decimal_places_shortest_roundtrip",
        "valueType": "float64",
        "dimension": "fpts",
        "jointDependence": False,
    }
    return payload


def _validate_distribution_evidence(payload):
    """Return ``(normalized, reason, message)`` for stored evidence."""
    if not isinstance(payload, dict):
        return None, DISTRIBUTION_EVIDENCE_CORRUPT, (
            "Compact distribution evidence payload is not a mapping.")
    if payload.get("formatVersion") != HISTOGRAM_FORMAT_VERSION:
        return None, DISTRIBUTION_EVIDENCE_CORRUPT, (
            "Compact distribution evidence has an unsupported format version.")
    scores = payload.get("scores")
    frequencies = payload.get("frequencies")
    sample_count = payload.get("sampleCount")
    precision = payload.get("precision")
    if not isinstance(scores, list) or not scores:
        return None, DISTRIBUTION_EVIDENCE_CORRUPT, (
            "Compact distribution evidence has no score support.")
    if not isinstance(frequencies, list) or len(frequencies) != len(scores):
        return None, DISTRIBUTION_EVIDENCE_CORRUPT, (
            "Compact distribution evidence frequencies do not match scores.")
    if (isinstance(sample_count, bool) or not isinstance(sample_count, int)
            or sample_count <= 0):
        return None, DISTRIBUTION_EVIDENCE_CORRUPT, (
            "Compact distribution evidence has an invalid sample count.")
    if (isinstance(precision, bool) or not isinstance(precision, int)
            or precision < 0):
        return None, DISTRIBUTION_EVIDENCE_CORRUPT, (
            "Compact distribution evidence has invalid precision metadata.")
    normalized_scores = []
    previous = None
    for value in scores:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, DISTRIBUTION_EVIDENCE_CORRUPT, (
                "Compact distribution evidence contains a non-numeric score.")
        number = float(value)
        if not math.isfinite(number):
            return None, DISTRIBUTION_EVIDENCE_CORRUPT, (
                "Compact distribution evidence contains a non-finite score.")
        if previous is not None and number <= previous:
            return None, DISTRIBUTION_EVIDENCE_CORRUPT, (
                "Compact distribution evidence scores are not strictly sorted.")
        normalized_scores.append(number)
        previous = number
    normalized_frequencies = []
    for count in frequencies:
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            return None, DISTRIBUTION_EVIDENCE_CORRUPT, (
                "Compact distribution evidence has a non-positive frequency.")
        normalized_frequencies.append(count)
    if sum(normalized_frequencies) != sample_count:
        return None, DISTRIBUTION_EVIDENCE_CORRUPT, (
            "Compact distribution evidence frequencies do not sum to sampleCount.")
    computed_precision = _distribution_precision(normalized_scores)
    if computed_precision != precision:
        return None, DISTRIBUTION_EVIDENCE_CORRUPT, (
            "Compact distribution evidence precision metadata does not match scores.")
    return {
        "formatVersion": HISTOGRAM_FORMAT_VERSION,
        "scores": normalized_scores,
        "frequencies": normalized_frequencies,
        "sampleCount": sample_count,
        "precision": precision,
        "precisionMode": payload.get("precisionMode"),
        "valueType": payload.get("valueType"),
        "dimension": payload.get("dimension"),
        "jointDependence": bool(payload.get("jointDependence", False)),
    }, None, None


def _histogram_crps(evidence, actual):
    """Compute CRPS as E|X-y| - 0.5 E|X-X'| from compact evidence exactly."""
    scores = np.asarray(evidence["scores"], dtype=float)
    frequencies = np.asarray(evidence["frequencies"], dtype=np.int64)
    sample_count = int(evidence["sampleCount"])
    n = float(sample_count)
    mae = float(np.sum(frequencies * np.abs(scores - float(actual))) / n)
    prefix_counts = np.concatenate(([0], np.cumsum(frequencies)[:-1])).astype(float)
    prefix_sums = np.concatenate(([0.0], np.cumsum(frequencies * scores)[:-1]))
    pair_term = float(
        np.sum(frequencies * (scores * prefix_counts - prefix_sums)) / (n * n))
    return float(mae - pair_term)


def _histogram_probabilities(evidence, thresholds):
    scores = np.asarray(evidence["scores"], dtype=float)
    frequencies = np.asarray(evidence["frequencies"], dtype=np.int64)
    sample_count = float(evidence["sampleCount"])
    return [float(frequencies[scores > float(value)].sum() / sample_count)
            for value in thresholds]


def _histogram_draw_array(evidence):
    return np.repeat(
        np.asarray(evidence["scores"], dtype=float),
        np.asarray(evidence["frequencies"], dtype=np.int64))


def _valid_quantiles(quantiles):
    if not isinstance(quantiles, (list, tuple)) or len(quantiles) != 5:
        return None
    result = []
    for value in quantiles:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        if not math.isfinite(number):
            return None
        result.append(number)
    return result


def _valid_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _valid_probabilities(probabilities, thresholds=None):
    if not isinstance(probabilities, (list, tuple)):
        return None
    if thresholds is not None and len(probabilities) != len(thresholds):
        return None
    if not probabilities:
        return None
    result = []
    for value in probabilities:
        number = _valid_number(value)
        if number is None or number < 0 or number > 1:
            return None
        result.append(number)
    return result


def _distribution_quantiles(revision, distribution):
    quantiles = _valid_quantiles(revision.get("quantiles"))
    if quantiles is not None:
        return quantiles
    if distribution["source"] in {"draws", "snapshot"}:
        values = np.sort(np.asarray(distribution["draws"], dtype=float))
        return _quantiles(values, revision.get("projectedFpts"))
    if distribution["source"] == "histogram":
        values = _histogram_draw_array(distribution["evidence"])
        return _quantiles(values, revision.get("projectedFpts"))
    return None


def _distribution_crps(distribution, actual):
    if distribution["source"] in {"draws", "snapshot"}:
        return _crps(distribution["draws"], actual)
    return _histogram_crps(distribution["evidence"], actual)


def _distribution_probabilities(distribution, thresholds):
    if distribution["source"] in {"draws", "snapshot"}:
        values = np.sort(np.asarray(distribution["draws"], dtype=float))
        return [float((values > float(value)).mean()) for value in thresholds]
    return _histogram_probabilities(distribution["evidence"], thresholds)


def _distribution_evidence_source(distribution):
    if distribution["source"] == "draws":
        return "draws"
    if distribution["source"] == "snapshot":
        return "snapshot_draws"
    if distribution["source"] == "stored_record":
        return "stored_record"
    return "compact_histogram"


def _quantiles(draws, projected):
    names = ("p10", "p25", "p50", "p75", "p90")
    if isinstance(projected, dict) and all(name in projected for name in names):
        return [float(projected[name]) for name in names]
    values = np.quantile(np.asarray(draws, dtype=float), [.10, .25, .50, .75, .90])
    return [round(float(value), 2) for value in values]


def lead_bucket(hours):
    for bucket in LEAD_BUCKETS:
        upper = bucket["maxHours"]
        if hours >= bucket["minHours"] and (upper is None or hours < upper):
            return bucket["key"]
    return LEAD_BUCKETS[-1]["key"]


def _resolved_roster_players(snapshot):
    """Resolved NBA player IDs on the saved roster.

    A missing or all-unresolved roster selects nobody: forecast maps can hold
    league-wide players, and they must never leak into roster grading when no
    Sleeper identity resolved to an NBA ID.
    """
    return {str(player["playerId"]) for player in (snapshot.get("roster") or [])
            if player.get("playerId")}


def _lead_hours(tipoff, issued):
    if not tipoff or not issued:
        return None
    try:
        return (ts(tipoff) - ts(issued)).total_seconds() / 3600
    except (TypeError, ValueError):
        return None


TIMING_EXCLUSION_REASONS = frozenset({
    "postponed_unresolved", "reschedule_unresolved", "missing_tipoff",
    "changed_boundary_assignment", "scheduled_time_fallback_move",
    "forecast_at_tipoff", "forecast_after_tipoff", "unverified_timing",
})


def _empty_exclusion_counts():
    return {
        "unmatchedFinals": 0, "statusZeroExcluded": 0,
        "nonAppearancesExcluded": 0, "unverifiedTimingExcluded": 0,
        "availabilityExcluded": 0,
        "pendingEvidenceExcluded": 0, "pendingEvidenceByReason": {},
        "provisionalSummaryOnly": 0, "provisionalByReason": {},
        "expiredDraws": 0, "expiredDrawByGroup": {},
        "exclusionReasons": {}, "exclusionDetails": [],
    }


def _add_exclusion(counts, reason, revision, *, legacy_key=None,
                   detail=None):
    if counts is None or not reason:
        return
    reasons = counts.setdefault("exclusionReasons", {})
    reasons[reason] = reasons.get(reason, 0) + 1
    if legacy_key:
        counts[legacy_key] = counts.get(legacy_key, 0) + 1
    if reason in TIMING_EXCLUSION_REASONS:
        counts["unverifiedTimingExcluded"] = counts.get("unverifiedTimingExcluded", 0) + 1
    if reason in {"published_at_or_after_tipoff",
                  "not_published_at_evaluation_cutoff"}:
        counts["availabilityExcluded"] = counts.get("availabilityExcluded", 0) + 1
    entry = {
        "league": (str(revision.get("league")) if revision.get("league") is not None
                   else None),
        "roster": (str(revision.get("roster")) if revision.get("roster") is not None
                   else None),
        "player": (str(revision.get("player")) if revision.get("player") is not None
                   else None),
        "game": (str(revision.get("game")) if revision.get("game") is not None
                 else None),
        "resolvedGameId": revision.get("resolvedGameId"),
        "scoringVersion": revision.get("scoringVersion"),
        "modelVersion": revision.get("modelVersion"),
        "issuedAt": revision.get("issuedAt"),
        "reason": reason,
        "resolutionStatus": revision.get("resolutionStatus"),
        "savedDate": revision.get("savedDate", revision.get("date")),
        "resolvedDate": revision.get("resolvedDate", revision.get("date")),
        "savedTipoff": revision.get("savedTipoff", revision.get("tipoff")),
        "resolvedTipoff": revision.get("resolvedTipoff", revision.get("tipoff")),
        "tipoffSource": revision.get("tipoffSource"),
        "timingVerified": bool(revision.get("timingVerified", False)),
        "identityVerified": revision.get("identityVerified") is not False,
        "disputedMove": bool(revision.get("disputedMove", False)),
        "changedBoundaryAssignment": bool(
            revision.get("changedBoundaryAssignment", False)),
        "cancelled": bool(revision.get("cancelled") or revision.get("canceled")),
        "leadHours": revision.get("leadHours"),
        "movedOutsideDecisionWeek": bool(
            revision.get("weekAssignmentChanged") or False),
        "provenance": revision.get("scheduleProvenance"),
    }
    if detail:
        entry.update(detail)
    counts.setdefault("exclusionDetails", []).append(entry)


def _revision_game_id(revision):
    """Resolve the game ID used to look up the official final.

    A changed game ID is only followed when the schedule resolver has verified
    explicit identity evidence; otherwise the revision is excluded/pending
    under ``identity_unverified`` before this helper is used for grading.
    """
    if (revision.get("changedGameId") and revision.get("identityVerified") is not False
            and revision.get("resolvedGameId")):
        return str(revision["resolvedGameId"])
    return str(revision.get("game"))


def _revision_schedule_exclusion(revision):
    """Return the precise reason canonical schedule/timing blocks a revision."""
    status = revision.get("resolutionStatus")
    if (revision.get("identityVerified") is False
            or status == "identity_unverified"
            or (revision.get("changedGameId")
                and revision.get("identityVerified") is not True)):
        return "identity_unverified"
    if (revision.get("cancelled") or revision.get("canceled")
            or status == "cancelled"):
        return "game_cancelled"
    if (revision.get("changedBoundaryAssignment")
            or (revision.get("weekAssignmentChanged")
                and revision.get("weekAssignmentVerified") is False)):
        return "changed_boundary_assignment"
    if (status == "postponed_unresolved"
            or (revision.get("postponed") and revision.get("rescheduleUnresolved")
                and not revision.get("timingVerified"))):
        return "postponed_unresolved"
    if status == "missing_tipoff":
        return "missing_tipoff"
    if revision.get("rescheduleUnresolved"):
        return "reschedule_unresolved"
    if revision.get("disputedMove") and not revision.get("timingVerified"):
        return "scheduled_time_fallback_move"
    tipoff = revision.get("resolvedTipoff") or revision.get("tipoff")
    if not tipoff or status == "missing_tipoff":
        return "missing_tipoff"
    lead = revision.get("leadHours")
    if lead is None:
        lead = _lead_hours(tipoff, revision.get("issuedAt"))
    if lead is not None:
        if abs(float(lead)) <= 1e-12:
            return "forecast_at_tipoff"
        if float(lead) < 0.0:
            return "forecast_after_tipoff"
    return None


def _merge_exclusion_counts(base, extra):
    merged = _empty_exclusion_counts()
    for source in (base or {}, extra or {}):
        for key in ("unmatchedFinals", "statusZeroExcluded", "nonAppearancesExcluded",
                    "unverifiedTimingExcluded", "availabilityExcluded",
                    "expiredDraws"):
            merged[key] = merged.get(key, 0) + int(source.get(key, 0) or 0)
        for key, value in (source.get("expiredDrawByGroup") or {}).items():
            merged["expiredDrawByGroup"][key] = (
                merged["expiredDrawByGroup"].get(key, 0) + int(value))
        for reason, count in (source.get("exclusionReasons") or {}).items():
            merged["exclusionReasons"][reason] = (
                merged["exclusionReasons"].get(reason, 0) + int(count))
        merged["exclusionDetails"].extend(source.get("exclusionDetails") or [])
    return merged


def _dedupe_exclusions(counts):
    if not counts:
        return counts
    seen = set()
    details = []
    reasons = defaultdict(int)
    for entry in counts.get("exclusionDetails") or []:
        key = (entry.get("league"), entry.get("roster"), entry.get("player"),
               entry.get("game"), entry.get("resolvedGameId"),
               entry.get("scoringVersion"), entry.get("modelVersion"),
               entry.get("issuedAt"), entry.get("reason"))
        if key in seen:
            continue
        seen.add(key)
        details.append(entry)
        reasons[entry.get("reason") or "unknown"] += 1
    counts["exclusionDetails"] = details
    counts["exclusionReasons"] = dict(sorted(reasons.items()))
    timing = sum(count for reason, count in reasons.items()
                 if reason in TIMING_EXCLUSION_REASONS)
    counts["unverifiedTimingExcluded"] = timing
    return counts


def _resolved_game_context(db, game_id, saved_date, saved_week, resolver=None):
    """Return the canonical ``(date, week)`` for a resolved game ID.

    Task 5 schedule-resolver seam: integration may pass a ``game_resolver``
    keyword to ``scorecard``, ``evaluate``, ``_load_record_bundle`` or
    ``update_scorecard``. The resolver is called as
    ``resolver(db, game_id, {"date": saved_date, "week": saved_week})`` and may
    return a mapping with optional ``date`` and ``week`` keys (or a
    ``(date, week)`` pair). Missing values fall back to the stored game
    date/week. Revision selection is always keyed by game ID across all stored
    dates; scorecard ``from``/``to`` filters are applied to the resolved date
    returned here, after revision selection and status exclusion.
    """
    if resolver is None:
        return saved_date, saved_week
    resolved = resolver(db, str(game_id), {"date": saved_date, "week": saved_week})
    if resolved is None:
        return saved_date, saved_week
    if isinstance(resolved, dict):
        date_value = resolved.get("date", saved_date)
        week_value = resolved.get("week", saved_week)
    else:
        try:
            date_value, week_value = resolved
        except (TypeError, ValueError):
            return saved_date, saved_week
    return (saved_date if date_value is None else date_value,
            saved_week if week_value is None else week_value)


def _resolve_grading_revision(db, league, revision, *, cache=None, as_of=None):
    """Overlay canonical actual schedule date/week/tipoff and provenance.

    This is the shared Task 2 grading resolver: saved fields stay visible and
    the resolved fields carry timing verification, identity evidence,
    cancellation and boundary-assignment status directly from
    :func:`schedule.resolve_game`.  ``as_of`` binds actual schedule revisions
    to an evaluation cutoff for historical views.
    """
    saved = {
        "date": revision.get("savedDate", revision.get("date")),
        "week": revision.get("savedWeek", revision.get("week")),
        "tipoff": revision.get("savedTipoff", revision.get("tipoff")),
        "weekAssignmentSource": revision.get("savedWeekAssignmentSource",
                                             revision.get("weekAssignmentSource")),
        "weekAssignmentVerified": revision.get("weekAssignmentVerified"),
    }
    key = (str(league), str(revision.get("game")), saved["date"], saved["week"],
           saved["tipoff"], saved["weekAssignmentSource"],
           saved["weekAssignmentVerified"],
           None if as_of is None else str(as_of))
    resolution = cache.get(key) if cache is not None else None
    if resolution is None:
        resolution = schedule_model.resolve_game(
            db, league, revision["game"], cutoff=revision.get("issuedAt"),
            saved=saved, actual=True, as_of=as_of)
        if cache is not None:
            cache[key] = resolution
    revision["savedDate"] = saved["date"]
    revision["savedWeek"] = saved["week"]
    revision["savedTipoff"] = saved["tipoff"]
    revision["savedDateNormalized"] = resolution.get("savedDate")
    revision["savedWeekNormalized"] = resolution.get("savedWeek")
    revision["savedTipoffNormalized"] = resolution.get("savedTipoff")
    resolved_date = resolution.get("resolvedDate") or resolution.get("date")
    revision["resolvedDate"] = resolved_date or saved["date"]
    revision["date"] = resolved_date or revision.get("date")
    resolved_week = resolution.get("resolvedWeek")
    if resolved_week is None:
        resolved_week = resolution.get("week")
    if resolved_week is not None:
        revision["resolvedWeek"] = resolved_week
        revision["week"] = resolved_week
    resolved_tipoff = resolution.get("resolvedTipoff")
    revision["resolvedTipoff"] = resolved_tipoff
    revision["tipoff"] = resolved_tipoff
    revision["verifiedTipoff"] = resolution.get("verifiedTipoff")
    revision["scheduledTipoff"] = resolution.get("scheduledTipoff")
    revision["weekAssignmentSource"] = resolution.get("weekAssignmentSource")
    revision["weekAssignmentVerified"] = bool(resolution.get("weekAssignmentVerified", False))
    revision["weekAssignmentChanged"] = bool(resolution.get("weekAssignmentChanged", False))
    revision["changedBoundaryAssignment"] = bool(
        resolution.get("changedBoundaryAssignment", False))
    revision["tipoffSource"] = resolution.get("tipoffSource")
    revision["timingVerified"] = bool(resolution.get("timingVerified", False))
    revision["scheduledTimeFallback"] = bool(resolution.get("scheduledTimeFallback", False))
    revision["rescheduleUnresolved"] = bool(resolution.get("rescheduleUnresolved", False))
    revision["gradingEligible"] = bool(resolution.get("gradingEligible", True))
    revision["resolutionStatus"] = resolution.get("resolutionStatus")
    revision["disputedMove"] = bool(resolution.get("disputedMove", False))
    revision["cancelled"] = bool(resolution.get("cancelled", False))
    revision["canceled"] = bool(resolution.get("canceled", False))
    revision["postponed"] = bool(resolution.get("postponed", False))
    revision["changedGameId"] = bool(resolution.get("changedGameId", False))
    revision["resolvedGameId"] = resolution.get("resolvedGameId", revision.get("game"))
    revision["identityVerified"] = resolution.get("identityVerified") is not False
    revision["identitySource"] = resolution.get("identitySource")
    revision["identityEvidence"] = resolution.get("identityEvidence")
    revision["identityStatus"] = resolution.get("identityStatus")
    revision["weeklyEligibilityVerified"] = bool(
        resolution.get("weeklyEligibilityVerified", False))
    revision["weeklyEligibilitySource"] = resolution.get("weeklyEligibilitySource")
    revision["weeklyEligibilityEvidence"] = resolution.get("weeklyEligibilityEvidence")
    revision["scheduleResolution"] = resolution
    revision["scheduleProvenance"] = resolution.get("provenance")
    issued = revision.get("issuedAt")
    lead = _lead_hours(revision.get("tipoff"), issued)
    revision["leadHours"] = round(lead, 4) if lead is not None else None
    revision["forecastAtOrAfterTipoff"] = bool(
        lead is not None and lead <= 0)
    return revision


def _attach_publication_availability(revision, availability):
    availability = availability if isinstance(availability, dict) else None
    revision["publicationAvailability"] = availability or {}
    revision["publicationAvailableAt"] = (
        availability.get("availableAt") if availability else None)
    revision["publishedAt"] = (
        availability.get("publishedAt") if availability else None)
    revision["availabilityBasis"] = (
        availability.get("availabilityBasis") if availability else None)
    revision["availabilityVerified"] = bool(
        availability.get("availabilityVerified") if availability else False)
    revision["legacyAvailability"] = bool(
        availability.get("legacy") if availability else True)
    return revision


def _publication_availability_exclusion(revision, evaluation_cutoff=None):
    """Return a D12 availability exclusion reason or ``None``.

    Legacy rows use the labelled issued-time fallback and retain their
    historical scorecard behavior (conservative prospective flags live in
    provenance, not in legacy arithmetic).  Verified durable publications are
    excluded when they were not yet published at the evaluation cutoff or when
    they first became available at/after the game's tipoff.
    """
    availability = revision.get("publicationAvailability")
    if not isinstance(availability, dict):
        return None
    if not availability.get("availabilityVerified"):
        return None
    published_dt = revision_store.optional_timestamp(
        availability.get("publishedAt"))
    if published_dt is None:
        return None
    if evaluation_cutoff is not None:
        cutoff = revision_store.optional_timestamp(evaluation_cutoff)
        if cutoff is not None and published_dt > cutoff:
            return "not_published_at_evaluation_cutoff"
    tipoff = revision.get("resolvedTipoff") or revision.get("tipoff")
    tipoff_dt = revision_store.optional_timestamp(tipoff)
    if tipoff_dt is not None and published_dt >= tipoff_dt:
        return "published_at_or_after_tipoff"
    return None


def _publication_detail(revision):
    availability = revision.get("publicationAvailability")
    if not isinstance(availability, dict):
        return None
    return {
        "publicationAvailability": availability,
        "publishedAt": availability.get("publishedAt"),
        "availableAt": availability.get("availableAt"),
        "availabilityBasis": availability.get("availabilityBasis"),
        "availabilityVerified": bool(availability.get("availabilityVerified")),
    }


def _snapshot_revisions(db, league, roster=None):
    """Enumerate every pre-tip forecast revision stored in snapshots.

    D16: saved snapshot rows are resolved to canonical identities with the
    shared ``snapshot_identity`` resolver.  Equivalent timestamp spellings of
    one body are enumerated once; conflicting or ineligible rows (distinct
    bodies at one instant, row/payload timestamp disagreement, malformed
    timestamps/bodies) are excluded from grading and replay unless durable
    publication identity evidence resolves the identity.
    """
    try:
        resolution = snapshot_identity.resolve_snapshot_rows(
            db, league=str(league),
            roster=None if roster is None else str(roster))
    except sqlite3.Error:
        resolution = {"identities": []}
    revisions = []
    cache = {}
    try:
        availability_index = revision_store.snapshot_availability_index(
            db, league=league, roster=roster)
    except sqlite3.Error:
        availability_index = None
    identities = sorted(
        resolution.get("identities") or [],
        key=lambda item: (item["instant"], item["league"], item["roster"]),
        reverse=True)
    for identity in identities:
        snapshot = identity.get("payload")
        if not isinstance(snapshot, dict):
            continue
        league_id = identity["league"]
        roster_id = identity["roster"]
        snapshot_issued = identity["issuedAt"]
        weights = snapshot.get("scoringWeights") or {}
        scoring = snapshot.get("scoringVersion")
        model = snapshot.get("modelVersion")
        roster_players = _resolved_roster_players(snapshot)
        for pid, games in (snapshot.get("forecasts") or {}).items():
            if str(pid) not in roster_players:
                continue
            for game in games:
                if not isinstance(game, dict):
                    continue
                game_id = game.get("gameId")
                if not game_id:
                    continue
                issued = game.get("issuedAt") or snapshot.get("issuedAt") or snapshot_issued
                revision = {
                    "league": league_id, "roster": str(roster_id), "player": str(pid),
                    "game": str(game_id), "date": game.get("date"), "week": game.get("week"),
                    "scoringVersion": scoring, "modelVersion": model,
                    "scoringWeights": weights, "forecastId": game.get("forecastId"),
                    "issuedAt": issued, "tipoff": game.get("tipoff"), "leadHours": None,
                    "forecastBasis": game.get("forecastBasis"),
                    "draws": game.get("_draws"), "minutesDraws": game.get("_minutesDraws"),
                    "thresholdStats": game.get("thresholdStats"),
                    "projectedFpts": game.get("projectedFpts"),
                    "quantiles": None, "source": "snapshot",
                    "calibrationVersion": game.get("calibrationVersion"),
                    "leadBucket": game.get("leadBucket"),
                    "leadHoursField": game.get("leadHours"),
                    "calibrationSampleSizes": game.get("calibrationSampleSizes"),
                    "calibrationFallbackStatus": game.get("calibrationFallbackStatus"),
                    "calibrationFallbackReason": game.get("calibrationFallbackReason"),
                    "originTimingStatus": game.get("originTimingStatus"),
                    "weekAssignmentSource": game.get("weekAssignmentSource"),
                    "weekAssignmentVerified": game.get("weekAssignmentVerified", False),
                }
                if availability_index is not None:
                    _attach_publication_availability(
                        revision, availability_index.resolve(
                            league_id, roster_id, snapshot_issued,
                            payload=snapshot))
                _resolve_grading_revision(db, league_id, revision, cache=cache)
                # Keep timing-ineligible revisions in the pool so evaluation
                # can surface precise exclusions instead of dropping them;
                # selection still only chooses pre-tip revisions.
                revisions.append(revision)
    return revisions


def _input_revisions(db, league, roster=None):
    """Load compact persisted evaluation inputs (all pre-tip revisions)."""
    columns = ("league", "roster", "player", "game", "date", "week", "scoring_version",
               "model_version", "forecast_id", "issued_at", "tipoff", "lead_hours",
               "forecast_basis", "scoring_weights", "quantiles", "draws")
    available = {row[1] for row in db.execute("PRAGMA table_info(scorecard_inputs)")}
    if not available:
        return []
    expired_column = "draws_expired_at" if "draws_expired_at" in available else None
    threshold_column = "threshold_stats" if "threshold_stats" in available else None
    metadata_column = "calibration_metadata" if "calibration_metadata" in available else None
    select_columns = list(columns)
    if expired_column:
        select_columns.append(expired_column)
    if threshold_column:
        select_columns.append(threshold_column)
    if metadata_column:
        select_columns.append(metadata_column)
    select_columns = tuple(select_columns)
    query = "SELECT " + ",".join(select_columns) + " FROM scorecard_inputs WHERE league=?"
    args = [league]
    if roster is not None:
        query += " AND roster=?"
        args.append(str(roster))
    revisions = []
    cache = {}
    availability_index = revision_store.snapshot_availability_index(
        db, league=league, roster=roster)
    issued_index = select_columns.index("issued_at")
    rows = db.execute(query, args).fetchall()
    rows = utc_order.sort_rows_by_timestamp(
        rows, lambda row: row[issued_index], reverse=True)
    for values in rows:
        row = dict(zip(select_columns, values))
        expired_at = row.get("draws_expired_at") if expired_column else None
        try:
            draws = unpack(row["draws"])
        except (TypeError, ValueError, EOFError, OSError, AttributeError, zlib.error):
            draws = None
        try:
            quantiles = json.loads(row["quantiles"])
        except (TypeError, ValueError):
            quantiles = None
        try:
            scoring_weights = json.loads(row["scoring_weights"])
        except (TypeError, ValueError):
            scoring_weights = {}
        stored_threshold_stats = None
        raw_threshold_stats = row.get("threshold_stats") if threshold_column else None
        if raw_threshold_stats:
            try:
                parsed_threshold_stats = json.loads(raw_threshold_stats)
                if isinstance(parsed_threshold_stats, dict):
                    stored_threshold_stats = parsed_threshold_stats
            except (TypeError, ValueError):
                stored_threshold_stats = None
        revision = {
            "league": row["league"], "roster": str(row["roster"]), "player": str(row["player"]),
            "game": str(row["game"]), "date": row["date"], "week": row["week"],
            "scoringVersion": row["scoring_version"], "modelVersion": row["model_version"],
            "scoringWeights": scoring_weights,
            "forecastId": row["forecast_id"], "issuedAt": row["issued_at"],
            "tipoff": row["tipoff"],
            "leadHours": (float(row["lead_hours"])
                          if row["lead_hours"] is not None else None),
            "forecastBasis": row["forecast_basis"], "draws": draws,
            "minutesDraws": None, "thresholdStats": stored_threshold_stats,
            "drawsExpired": expired_column is not None and expired_at is not None,
            "drawsExpiredAt": expired_at,
            "projectedFpts": None, "quantiles": quantiles,
            "source": "input",
        }
        if metadata_column and row.get(metadata_column):
            try:
                metadata = json.loads(row[metadata_column])
            except (TypeError, ValueError):
                metadata = {}
            if isinstance(metadata, dict):
                for key in ("calibrationVersion", "leadBucket", "leadHoursField",
                            "calibrationSampleSizes", "calibrationFallbackStatus",
                            "calibrationFallbackReason", "originTimingStatus",
                            "savedTipoff", "savedDate", "savedWeek"):
                    if key in metadata:
                        revision[key] = metadata[key]
                if "savedWeekAssignmentSource" in metadata:
                    revision["weekAssignmentSource"] = metadata["savedWeekAssignmentSource"]
                if "savedWeekAssignmentVerified" in metadata:
                    revision["weekAssignmentVerified"] = metadata["savedWeekAssignmentVerified"]
                # Restore the saved snapshot origin fields before resolution so
                # issue-time fallback and grading resolution see the original
                # saved tipoff/date rather than the prior resolved copy.
                if metadata.get("savedTipoff"):
                    revision["tipoff"] = metadata["savedTipoff"]
                    revision["savedTipoff"] = metadata["savedTipoff"]
                if metadata.get("savedDate"):
                    revision["date"] = metadata["savedDate"]
                    revision["savedDate"] = metadata["savedDate"]
                if metadata.get("savedWeek") is not None:
                    revision["week"] = metadata["savedWeek"]
                    revision["savedWeek"] = metadata["savedWeek"]
                if isinstance(metadata.get("publicationAvailability"), dict):
                    revision["publicationAvailability"] = metadata[
                        "publicationAvailability"]
        resolved_availability = availability_index.resolve(
            league, row["roster"], row["issued_at"])
        stored_availability = revision.get("publicationAvailability")
        if (isinstance(stored_availability, dict)
                and stored_availability.get("availabilityVerified")
                and not resolved_availability.get("availabilityVerified")):
            resolved_availability = stored_availability
        _attach_publication_availability(revision, resolved_availability)
        _resolve_grading_revision(db, league, revision, cache=cache)
        revisions.append(revision)
    return revisions


def _revision_identity(revision):
    """Identity of a concrete revision, including league, roster and origin.

    The normalized issued-at instant makes snapshot/input copies of the same
    revision deduplicate even when their textual UTC offset representation
    differs. Forecast ID and tipoff keep distinct revisions issued at the same
    instant separate unless they describe the same forecast.
    """
    return (
        str(revision.get("league")),
        str(revision["roster"]),
        str(revision["player"]),
        str(revision["game"]),
        str(revision["scoringVersion"]),
        str(revision["modelVersion"]),
        _origin_identity(_origin_key(revision)),
        str(revision.get("forecastId") or ""),
        str(revision.get("tipoff") or ""),
    )


def _revision_from_record(record):
    """Synthetic revision for an older persisted grade without input/snapshot."""
    league = record.get("league")
    revision = {
        "league": str(league) if league is not None else None,
        "roster": str(record.get("roster")), "player": str(record.get("player")),
        "game": str(record.get("game")), "date": record.get("date"),
        "week": record.get("week"),
        "scoringVersion": record.get("scoring_version"),
        "modelVersion": record.get("model_version"),
        "scoringWeights": None, "forecastId": record.get("forecast_id"),
        "issuedAt": record.get("issued_at"), "tipoff": record.get("tipoff"),
        "leadHours": (float(record["leadHours"])
                      if record.get("leadHours") is not None else None),
        "forecastBasis": "assumes_playing", "draws": None,
        "drawsExpired": False, "projectedFpts": None,
        "quantiles": record.get("quantiles"), "source": "record",
        "legacyRecordOnly": True, "existingRecord": record,
        "savedDate": record.get("date"), "savedWeek": record.get("week"),
        "savedTipoff": record.get("tipoff"),
    }
    return _attach_publication_availability(
        revision, revision_store.legacy_availability_metadata(
            record.get("issued_at"),
            basis=revision_store.AVAILABILITY_LEGACY_RECORD,
            source="stored_grade_record"))


def _all_revisions(db, league, roster=None, *, game_resolver=None, model=None,
                   scoring=None):
    """Union persisted inputs, stored grades and snapshots per revision.

    Persisted compact inputs carry the issued quantiles/scoring weights and the
    draw-expiry marker, so they win over an equivalent retained snapshot or
    stored grade. Snapshots supply revisions that have not yet been compacted
    into inputs; stored grade rows are a fallback for legacy databases whose
    inputs no longer exist. Each revision carries its existing stored grade so
    correction/audit provenance can be checked without separate queries.
    """
    combined = {}
    recorded = _fetch_records_map(db, league, roster)
    for record in recorded.values():
        revision = _revision_from_record(record)
        combined[_revision_identity(revision)] = revision
    for revision in _input_revisions(db, league, roster):
        existing = recorded.get(_revision_evidence_key(revision))
        revision["existingRecord"] = existing
        if existing is not None:
            _carry_forward_resolved_timing(revision, existing, game_resolver)
        combined[_revision_identity(revision)] = revision
    for revision in _snapshot_revisions(db, league, roster):
        key = _revision_identity(revision)
        if key in combined:
            continue
        existing = recorded.get(_revision_evidence_key(revision))
        revision["existingRecord"] = existing
        if existing is not None:
            _carry_forward_resolved_timing(revision, existing, game_resolver)
        combined[key] = revision
    revisions = list(combined.values())
    if model is not None:
        revisions = [rev for rev in revisions if rev.get("modelVersion") == model]
    if scoring is not None:
        revisions = [rev for rev in revisions if rev.get("scoringVersion") == scoring]
    return revisions


def _revision_key(revision):
    return (revision["roster"], revision["player"], revision["game"],
            revision["scoringVersion"], revision["modelVersion"])


def _select_latest_revision_map(revisions, min_lead_hours=0.0):
    """Latest revision per model/player-game meeting the requested lead cutoff."""
    minimum = 0.0 if min_lead_hours is None else float(min_lead_hours)
    selected = {}
    for revision in revisions:
        if revision.get("leadHours") is None:
            continue
        lead = float(revision["leadHours"])
        if lead <= 0 or lead < minimum:
            continue
        key = _revision_key(revision)
        previous = selected.get(key)
        if (previous is None
                or _issued_key(revision["issuedAt"]) > _issued_key(previous["issuedAt"])):
            selected[key] = revision
    return selected


def _select_latest_revisions(revisions, min_lead_hours=0.0):
    """Latest revision per model/player-game meeting the requested lead cutoff."""
    return list(_select_latest_revision_map(revisions, min_lead_hours).values())


def _revision_evidence_key(revision):
    return (str(revision["league"]), str(revision["roster"]), str(revision["player"]),
            str(revision["game"]), str(revision["scoringVersion"]),
            str(revision["modelVersion"]), str(revision["issuedAt"]))


def _record_evidence_key(row):
    return (str(row.get("league")), str(row.get("roster")), str(row.get("player")),
            str(row.get("game")), str(row.get("scoring_version") or row.get("scoringVersion")),
            str(row.get("model_version") or row.get("modelVersion")),
            str(row.get("issued_at") or row.get("issuedAt")))


def _load_distribution_evidence(db, revision):
    """Return ``(evidence, reason, message)`` for a forecast revision."""
    key = _revision_evidence_key(revision)
    try:
        row = db.execute(
            f"""SELECT format_version,sample_count,precision,payload
                FROM {EVIDENCE_TABLE}
                WHERE league=? AND roster=? AND player=? AND game=?
                  AND scoring_version=? AND model_version=? AND issued_at=?""",
            key).fetchone()
    except sqlite3.Error:
        return None, DISTRIBUTION_EVIDENCE_MISSING, (
            "No compact empirical FPTS histogram evidence is stored for this revision.")
    if row is None:
        return None, DISTRIBUTION_EVIDENCE_MISSING, (
            "No compact empirical FPTS histogram evidence is stored for this revision.")
    format_version, sample_count, precision, payload_blob = row
    try:
        payload = unpack(payload_blob)
    except (TypeError, ValueError, EOFError, OSError, AttributeError, zlib.error):
        return None, DISTRIBUTION_EVIDENCE_CORRUPT, (
            "Compact empirical FPTS histogram evidence could not be decoded.")
    evidence, reason, message = _validate_distribution_evidence(payload)
    if evidence is None:
        return None, reason, message
    if (format_version != payload.get("formatVersion")
            or sample_count != evidence["sampleCount"]
            or precision != evidence["precision"]):
        return None, DISTRIBUTION_EVIDENCE_CORRUPT, (
            "Compact empirical FPTS histogram metadata columns disagree with payload.")
    return evidence, None, None


def _store_distribution_evidence(db, revision, draws, *, now=None):
    """Persist exact compact histogram evidence for a forecast revision.

    Evidence for an immutable forecast revision is idempotent: an identical
    valid stored histogram is left untouched (including ``recorded_at``).
    Missing, corrupt or differing evidence is (re)written from exact draws.
    """
    payload = _build_distribution_evidence(draws)
    payload_blob = pack(payload)
    key = _revision_evidence_key(revision)
    existing = None
    try:
        existing = db.execute(
            f"""SELECT format_version,sample_count,precision,payload
                FROM {EVIDENCE_TABLE}
                WHERE league=? AND roster=? AND player=? AND game=?
                  AND scoring_version=? AND model_version=? AND issued_at=?""",
            key).fetchone()
    except sqlite3.Error:
        existing = None
    if existing is not None:
        try:
            existing_payload = unpack(existing[3])
        except (TypeError, ValueError, EOFError, OSError, AttributeError, zlib.error):
            existing_payload = None
        if (existing_payload == payload
                and existing[0] == payload["formatVersion"]
                and existing[1] == payload["sampleCount"]
                and existing[2] == payload["precision"]):
            return {"payloadBytes": len(payload_blob), "sampleCount": payload["sampleCount"],
                    "supportSize": len(payload["scores"]), "precision": payload["precision"],
                    "formatVersion": payload["formatVersion"], "changed": False,
                    "repaired": False}
    stamp = (now or utc()).isoformat()
    db.execute(
        f"""INSERT INTO {EVIDENCE_TABLE}
            (league,roster,player,game,scoring_version,model_version,issued_at,
             format_version,sample_count,precision,payload,recorded_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(league,roster,player,game,scoring_version,model_version,issued_at)
            DO UPDATE SET
              format_version=excluded.format_version,
              sample_count=excluded.sample_count,
              precision=excluded.precision,
              payload=excluded.payload,
              recorded_at=excluded.recorded_at""",
        (*key, payload["formatVersion"],
         payload["sampleCount"], payload["precision"], payload_blob, stamp))
    return {"payloadBytes": len(payload_blob), "sampleCount": payload["sampleCount"],
            "supportSize": len(payload["scores"]), "precision": payload["precision"],
            "formatVersion": payload["formatVersion"], "changed": True,
            "repaired": existing is not None}


def _snapshot_draws_for_revision(db, revision):
    """Return raw draws from a still-retained matching snapshot, if present.

    D16: only eligible canonical snapshot identities are consulted (the same
    resolver as roster/player lookup, Lock-In and scorecard enumeration); a
    conflicted/ineligible stored body never supplies draws for a revision.
    """
    try:
        resolution = snapshot_identity.resolve_snapshot_rows(
            db, league=str(revision["league"]),
            roster=str(revision["roster"]))
    except sqlite3.Error:
        return None
    identities = sorted(
        resolution.get("identities") or [],
        key=lambda item: (item["instant"], item["league"], item["roster"]),
        reverse=True)
    for identity in identities:
        snapshot = identity.get("payload")
        if not isinstance(snapshot, dict):
            continue
        snapshot_issued = identity["issuedAt"]
        if snapshot.get("modelVersion") != revision.get("modelVersion"):
            continue
        if snapshot.get("scoringVersion") != revision.get("scoringVersion"):
            continue
        games = (snapshot.get("forecasts") or {}).get(str(revision["player"])) or []
        for game in games:
            if not isinstance(game, dict):
                continue
            if str(game.get("gameId")) != str(revision["game"]):
                continue
            issued = game.get("issuedAt") or snapshot.get("issuedAt") or snapshot_issued
            if not _same_issued_instant(issued, revision.get("issuedAt")):
                continue
            raw = game.get("_draws")
            if raw:
                try:
                    values = np.asarray(raw, dtype=float)
                except (TypeError, ValueError):
                    continue
                if values.ndim == 1 and len(values) and np.isfinite(values).all():
                    return values
    return None


def _distribution_from_revision(db, revision):
    """Resolve exact forecast distribution from draws, histogram or snapshot."""
    raw = revision.get("draws")
    if raw:
        try:
            values = np.asarray(raw, dtype=float)
        except (TypeError, ValueError):
            values = None
        if values is not None and values.ndim == 1 and len(values):
            if np.isfinite(values).all():
                return {"source": "draws", "draws": np.sort(values)}
    evidence, reason, message = _load_distribution_evidence(db, revision)
    if evidence is not None:
        return {"source": "histogram", "evidence": evidence}
    snapshot_draws = _snapshot_draws_for_revision(db, revision)
    if snapshot_draws is not None:
        return {"source": "snapshot", "draws": np.sort(snapshot_draws)}
    return {"source": None, "reason": reason, "message": message}


def _evaluation_cutoff(as_of=None, *, now=None, execution_time=None):
    """Parse an explicit historical cutoff separately from execution time."""
    execution = execution_time or utc()
    if isinstance(execution, str):
        execution = final_resolution.parse_finalization_cutoff(
            execution, "executionTime")
    if execution.tzinfo is None:
        execution = execution.replace(tzinfo=timezone.utc)
    execution = execution.astimezone(timezone.utc)
    raw = as_of if as_of is not None else now
    if raw is None:
        return execution, execution, "execution_time_default"
    if isinstance(raw, datetime):
        parsed = raw
        if parsed.tzinfo is None:
            raise ValueError("evaluation cutoff needs an explicit timezone")
    else:
        parsed = final_resolution.parse_finalization_cutoff(
            raw, "asOf" if as_of is not None else "now")
    parsed = parsed.astimezone(timezone.utc)
    source = "requested_as_of" if as_of is not None else "requested_now"
    return parsed, execution, source


def _revision_at_cutoff(db, revision, cutoff_iso):
    """Resolve canonical schedule/game identity as of the evaluation cutoff."""
    resolution = revision.get("scheduleResolution") or {}
    needs_resolution = not resolution
    if not needs_resolution and cutoff_iso:
        cutoff_key = _issued_key(cutoff_iso)
        for key in ("revisionKnownFrom", "boundaryRevisionKnownFrom"):
            known = resolution.get(key)
            if known and _issued_key(known) > cutoff_key:
                needs_resolution = True
                break
    if not needs_resolution:
        return revision
    if revision.get("league") is None or revision.get("game") is None:
        return revision
    resolved = dict(revision)
    try:
        _resolve_grading_revision(
            db, revision["league"], resolved, as_of=cutoff_iso)
    except (sqlite3.Error, ValueError, TypeError):
        return revision
    return resolved


def _current_result_revision(db, game, player, as_of=None,
                             appearance_resolver=None):
    """Return the as-of stored final appearance wrapper for game/player.

    Resolves the A13a appearance revision observable at the evaluation cutoff
    (never a later correction) and preserves the raw stored bytes SHA-256 hash
    and original status/source provenance; classification is delegated to the
    shared A17a evidence classifier by :func:`_resolve_revision_outcome`.
    """
    cutoff = as_of if isinstance(as_of, datetime) else (
        final_resolution.parse_finalization_cutoff(as_of, "asOf")
        if as_of is not None else utc())
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=timezone.utc)
    observation = final_resolution.resolve_appearance_at(
        db, [str(game)], str(player), cutoff.astimezone(timezone.utc),
        resolver=appearance_resolver)
    return final_resolution._appearance_wrapper_from_observation(observation)


def _new_appearance_resolver(db):
    """Build one reusable A13a appearance resolver per scan/update/maintenance."""
    from . import revision_store
    try:
        return revision_store.RevisionResolver(
            db, kinds=(revision_store.APPEARANCE,))
    except Exception:  # noqa: BLE001 - legacy/minimal schemas use raw fallback
        return None


def _history_summary(record):
    if record is None:
        return None
    return {
        "actualFpts": record.get("actualFpts"),
        "quantiles": record.get("quantiles"),
        "probabilities": record.get("probabilities"),
        "crps": record.get("crps"),
        "medianAbsError": record.get("medianAbsError"),
        "resultKnownFrom": record.get("result_known_from"),
        "resultHash": record.get("result_hash"),
        "evidenceSource": record.get("evidence_source"),
        "recordedAt": record.get("recorded_at"),
    }


def _compact_threshold_evidence(revision):
    """Compact fixed-threshold evidence for one saved forecast revision."""
    stored = revision.get("thresholdStats")
    if isinstance(stored, dict):
        return threshold_stats.compact_evidence(stored)
    basis = revision.get("forecastBasis") or "assumes_playing"
    metadata = {
        "scoring_version": revision.get("scoringVersion"),
        "model_version": revision.get("modelVersion"),
        "issued_at": revision.get("issuedAt"),
    }
    if basis == "official_status_zero":
        return threshold_stats.compact_evidence(
            threshold_stats.official_zero_statistics(**metadata))
    if basis != "assumes_playing":
        return threshold_stats.compact_evidence(threshold_stats.unavailable_statistics(
            **metadata,
            reason=("FORECAST_UNAVAILABLE" if basis == "unavailable"
                    else "UNKNOWN_FORECAST_BASIS"),
            basis=basis))
    raw_draws = revision.get("draws")
    if not raw_draws:
        return None
    raw_minutes = revision.get("minutesDraws")
    minutes = (raw_minutes if isinstance(raw_minutes, (list, tuple)) else [])
    statistics = threshold_stats.forecast_statistics(
        raw_draws, minutes, **metadata)
    return threshold_stats.compact_evidence(statistics)


def _attainment_maps(revision, *, stored_only=False):
    draw_values = revision.get("draws")
    minutes_values = revision.get("minutesDraws")
    stored = revision.get("thresholdStats")
    if stored_only and isinstance(stored, dict):
        draw_values = []
        minutes_values = []
    game = {
        "forecastBasis": revision.get("forecastBasis") or "assumes_playing",
        "issuedAt": revision.get("issuedAt"),
        "modelVersion": revision.get("modelVersion"),
        "draws": draw_values,
        "minutesDraws": minutes_values,
        "thresholdStats": stored if isinstance(stored, dict) else None,
    }
    return threshold_stats.probability_maps(
        game, scoring_version=revision.get("scoringVersion"))


def _completion_outcome_fields(outcome):
    """Additive completion provenance carried into candidate/report entries."""
    completion = outcome.get("completion") or {}
    return {
        "completion": outcome.get("completion"),
        "verifiedCompletion": outcome.get("verifiedCompletion"),
        "completionState": outcome.get("completionState"),
        "completionReason": (outcome.get("completionReason")
                             or outcome.get("reason")),
        "completionBlocked": bool(outcome.get("completionBlocked")),
        "completionBlockKind": outcome.get("completionBlockKind"),
        "legacyCompletion": bool(outcome.get("legacyCompletion")),
        "failedRefetchFallback": outcome.get("failedRefetchFallback"),
        "finalRevision": outcome.get("finalRevision") or completion.get("finalRevision"),
        "completionStateRevision": (outcome.get("completionStateRevision")
                                    or completion.get("stateRevision")),
        "finalKnownFrom": completion.get("finalKnownFrom"),
        "coverageStatus": completion.get("coverageStatus"),
        "playerCoverage": completion.get("playerCoverage"),
        "mismatch": outcome.get("mismatch"),
    }


def _record_completion_block(counts, outcome, revision):
    if counts is None or not outcome.get("completionBlocked"):
        return
    reason = (outcome.get("reason") or outcome.get("completionReason")
              or "FINAL_COMPLETION_BLOCKED")
    counts["completionBlocked"] = counts.get("completionBlocked", 0) + 1
    by_reason = counts.setdefault("completionBlockedByReason", {})
    by_reason[reason] = by_reason.get(reason, 0) + 1
    fields = _completion_outcome_fields(outcome)
    counts.setdefault("completionBlockedRevisions", []).append({
        "league": revision.get("league"),
        "roster": (str(revision.get("roster"))
                   if revision.get("roster") is not None else None),
        "player": (str(revision.get("player"))
                   if revision.get("player") is not None else None),
        "game": (str(revision.get("game"))
                 if revision.get("game") is not None else None),
        "resolvedGameId": revision.get("resolvedGameId"),
        "scoringVersion": revision.get("scoringVersion"),
        "modelVersion": revision.get("modelVersion"),
        "forecastId": revision.get("forecastId"),
        "issuedAt": revision.get("issuedAt"),
        "date": outcome.get("date", revision.get("date")),
        "week": outcome.get("week", revision.get("week")),
        "reason": reason,
        "resultState": outcome.get("resultState"),
        "gradeAvailability": outcome.get("gradeAvailability"),
        "gradeStatus": outcome.get("gradeStatus"),
        "message": outcome.get("message"),
        "evidence": outcome.get("evidence"),
        "historicalGrade": _history_summary(outcome.get("history")),
        "historicalGradeAvailable": outcome.get("history") is not None,
        **fields,
    })


def _candidate_from_revision(db, revision, counts, game_resolver=None,
                             provisional_out=None, *, as_of=None,
                             appearance_resolver=None):
    has_counts = counts is not None
    counts = counts if counts is not None else {}
    schedule_reason = _revision_schedule_exclusion(revision)
    if schedule_reason is not None:
        _add_exclusion(counts, schedule_reason, revision)
        return None
    if not revision.get("gradingEligible", True):
        _add_exclusion(counts, "unverified_timing", revision)
        return None
    publication_reason = _publication_availability_exclusion(
        revision, revision.get("_evaluation_cutoff"))
    if publication_reason:
        _add_exclusion(counts, publication_reason, revision,
                       detail=_publication_detail(revision))
        return None
    if revision.get("forecastBasis") == "official_status_zero":
        _add_exclusion(counts, "official_status_zero", revision,
                       legacy_key="statusZeroExcluded")
        return None
    if revision.get("forecastBasis") != "assumes_playing":
        return None
    existing = revision.get("existingRecord")
    if "existingRecord" not in revision:
        existing = _fetch_grade_record_for_revision(db, revision)
    outcome = _resolve_revision_outcome(
        db, revision, existing, game_resolver, as_of=as_of,
        appearance_resolver=appearance_resolver)
    status = outcome.get("status")
    evidence = outcome.get("evidence") or {}
    if status == "excluded_timing":
        _add_exclusion(counts, outcome.get("exclusionReason") or "unverified_timing",
                       revision)
        return None
    if status == "pending":
        _add_exclusion(counts, "pending_final", revision,
                       legacy_key="unmatchedFinals",
                       detail={
                           "resultState": outcome.get("resultState"),
                           "gradeAvailability": outcome.get("gradeAvailability"),
                           "completionReason": outcome.get("completionReason"),
                           "completionState": outcome.get("completionState"),
                           "finalRevision": outcome.get("finalRevision"),
                           "completionStateRevision": outcome.get(
                               "completionStateRevision"),
                           "verifiedCompletion": outcome.get("verifiedCompletion"),
                       })
        _record_completion_block(counts, outcome, revision)
        return None
    if status == "pending_evidence":
        reason = outcome.get("reason") or "UNKNOWN_INCOMPLETE"
        if has_counts:
            by_reason = counts.setdefault("pendingEvidenceByReason", {})
            by_reason[reason] = by_reason.get(reason, 0) + 1
        _add_exclusion(
            counts, "pending_unknown_incomplete", revision,
            legacy_key="pendingEvidenceExcluded",
            detail={"evidenceReason": reason,
                    "resultState": outcome.get("resultState"),
                    "gradeAvailability": outcome.get("gradeAvailability"),
                    "gradeStatus": outcome.get("gradeStatus"),
                    "scoringEvidenceStatus": outcome.get("scoringEvidenceStatus"),
                    "scoringEvidenceReason": outcome.get("scoringEvidenceReason"),
                    "completionReason": outcome.get("completionReason"),
                    "completionState": outcome.get("completionState"),
                    "finalRevision": outcome.get("finalRevision"),
                    "completionStateRevision": outcome.get(
                        "completionStateRevision"),
                    "verifiedCompletion": outcome.get("verifiedCompletion")})
        _record_completion_block(counts, outcome, revision)
        return None
    if status == "excluded_nonappearance":
        _add_exclusion(counts, "non_appearance", revision,
                       legacy_key="nonAppearancesExcluded",
                       detail={"evidenceReason": outcome.get("evidenceReason"),
                               "resultState": outcome.get("resultState", "verified_dnp"),
                               "gradeAvailability": outcome.get(
                                   "gradeAvailability",
                                   "excluded_verified_nonappearance"),
                               "gradeStatus": outcome.get("gradeStatus", "excluded")})
        return None
    group_key = (revision["scoringVersion"], revision["modelVersion"])
    source = revision.get("source")
    expired_full = bool(
        revision.get("drawsExpired")
        or (source in {"input", "snapshot"} and not revision.get("draws")))
    if status == "unavailable":
        if has_counts:
            if expired_full:
                counts["expiredDraws"] = counts.get("expiredDraws", 0) + 1
                expired_groups = counts.setdefault("expiredDrawByGroup", {})
                expired_groups[group_key] = expired_groups.get(group_key, 0) + 1
                roster_groups = counts.setdefault("expiredDrawByRosterGroup", {})
                roster_key = (str(revision["roster"]), revision["scoringVersion"],
                              revision["modelVersion"])
                roster_groups[roster_key] = roster_groups.get(roster_key, 0) + 1
                weights_by_scoring = counts.setdefault(
                    "expiredDrawByScoringWeights", {})
                if (revision.get("scoringWeights") is not None
                        and revision["scoringVersion"] not in weights_by_scoring):
                    weights_by_scoring[revision["scoringVersion"]] = (
                        revision["scoringWeights"])
            counts["unavailableDraws"] = counts.get("unavailableDraws", 0) + 1
            reason = outcome.get("reason")
            reasons = counts.setdefault("unavailableByReason", {})
            reasons[reason] = reasons.get(reason, 0) + 1
            group_stats = counts.setdefault("unavailableByGroup", {}).setdefault(
                group_key, {"count": 0, "reasons": {}})
            group_stats["count"] += 1
            group_stats["reasons"][reason] = group_stats["reasons"].get(reason, 0) + 1
            model_counts = counts.setdefault("unavailableByModel", {})
            model_counts[revision["modelVersion"]] = (
                model_counts.get(revision["modelVersion"], 0) + 1)
            entry = {
                "league": revision["league"], "roster": str(revision["roster"]),
                "player": str(revision["player"]), "game": str(revision["game"]),
                "date": outcome.get("date", revision.get("date")),
                "week": outcome.get("week", revision.get("week")),
                "scoringVersion": revision["scoringVersion"],
                "modelVersion": revision["modelVersion"],
                "scoringWeights": revision.get("scoringWeights"),
                "forecastId": revision.get("forecastId"),
                "issuedAt": revision["issuedAt"], "tipoff": revision.get("tipoff"),
                "leadHours": (round(float(revision["leadHours"]), 4)
                              if revision.get("leadHours") is not None else None),
                "reason": reason, "message": outcome.get("message"),
                "distributionReason": outcome.get("distributionReason"),
                "correction": bool(outcome.get("correction")),
                "drawsExpired": bool(revision.get("drawsExpired") or expired_full),
                "historicalGrade": _history_summary(outcome.get("history")),
                "historicalGradeAvailable": outcome.get("history") is not None,
                "resultState": outcome.get("resultState"),
                "gradeAvailability": outcome.get("gradeAvailability"),
                "gradeStatus": outcome.get("gradeStatus"),
                "scoringEvidenceStatus": outcome.get("scoringEvidenceStatus"),
                "scoringEvidenceReason": outcome.get("scoringEvidenceReason"),
                "evidence": evidence,
                **_completion_outcome_fields(outcome),
            }
            counts.setdefault("unavailableRevisions", []).append(entry)
            _record_completion_block(counts, outcome, revision)
        return None
    # Provisional (unverified required discipline) or ready outcome.
    provisional_only = status == "provisional"
    distribution = outcome["distribution"]
    source_dist = distribution["source"]
    stored_probabilities = None
    if provisional_only:
        quantiles = (_distribution_quantiles(revision, distribution)
                     if source_dist is not None else None)
        realized = float(outcome.get("provisionalFpts"))
        actual = round(realized, 4)
        crps = (round(_distribution_crps(distribution, realized), 6)
                if source_dist is not None else None)
        median = (round(abs(float(quantiles[2]) - realized), 6)
                  if quantiles is not None else None)
    elif source_dist == "stored_record":
        stored = outcome.get("existingRecord") or existing
        quantiles = _valid_quantiles((stored or {}).get("quantiles"))
        if quantiles is None:
            return None
        actual = stored.get("actualFpts")
        realized = float(actual) if actual is not None else None
        crps = stored.get("crps")
        median = stored.get("medianAbsError")
        stored_probabilities = _valid_probabilities(
            (stored or {}).get("probabilities")) or []
    else:
        quantiles = _distribution_quantiles(revision, distribution)
        if quantiles is None:
            if has_counts:
                reason = "CORRECTION_QUANTILES_UNAVAILABLE"
                if expired_full:
                    counts["expiredDraws"] = counts.get("expiredDraws", 0) + 1
                    expired_groups = counts.setdefault("expiredDrawByGroup", {})
                    expired_groups[group_key] = expired_groups.get(group_key, 0) + 1
                    roster_groups = counts.setdefault("expiredDrawByRosterGroup", {})
                    roster_key = (str(revision["roster"]), revision["scoringVersion"],
                                  revision["modelVersion"])
                    roster_groups[roster_key] = roster_groups.get(roster_key, 0) + 1
                    weights_by_scoring = counts.setdefault(
                        "expiredDrawByScoringWeights", {})
                    if (revision.get("scoringWeights") is not None
                            and revision["scoringVersion"] not in weights_by_scoring):
                        weights_by_scoring[revision["scoringVersion"]] = (
                            revision["scoringWeights"])
                counts["unavailableDraws"] = counts.get("unavailableDraws", 0) + 1
                reasons = counts.setdefault("unavailableByReason", {})
                reasons[reason] = reasons.get(reason, 0) + 1
                group_stats = counts.setdefault("unavailableByGroup", {}).setdefault(
                    group_key, {"count": 0, "reasons": {}})
                group_stats["count"] += 1
                group_stats["reasons"][reason] = group_stats["reasons"].get(reason, 0) + 1
                model_counts = counts.setdefault("unavailableByModel", {})
                model_counts[revision["modelVersion"]] = (
                    model_counts.get(revision["modelVersion"], 0) + 1)
                counts.setdefault("unavailableRevisions", []).append({
                    "league": revision["league"], "roster": str(revision["roster"]),
                    "player": str(revision["player"]), "game": str(revision["game"]),
                    "date": outcome.get("date", revision.get("date")),
                    "week": outcome.get("week", revision.get("week")),
                    "scoringVersion": revision["scoringVersion"],
                    "modelVersion": revision["modelVersion"],
                    "scoringWeights": revision.get("scoringWeights"),
                    "forecastId": revision.get("forecastId"),
                    "issuedAt": revision["issuedAt"], "tipoff": revision.get("tipoff"),
                    "leadHours": (round(float(revision["leadHours"]), 4)
                                  if revision.get("leadHours") is not None else None),
                    "reason": reason,
                    "message": "Issued quantiles could not be recovered for this revision.",
                    "distributionReason": None, "correction": True,
                    "drawsExpired": bool(expired_full),
                    "historicalGrade": _history_summary(existing),
                    "historicalGradeAvailable": existing is not None,
                    "resultState": outcome.get("resultState"),
                    "gradeAvailability": outcome.get("gradeAvailability"),
                    "gradeStatus": outcome.get("gradeStatus"),
                    "scoringEvidenceStatus": outcome.get("scoringEvidenceStatus"),
                    "scoringEvidenceReason": outcome.get("scoringEvidenceReason"),
                    "evidence": evidence,
                    **_completion_outcome_fields(outcome),
                })
            return None
        realized = outcome["realized"]
        actual = round(float(realized), 4)
        crps = round(_distribution_crps(distribution, realized), 6)
        median = round(abs(float(quantiles[2]) - realized), 6)
    expiring_hit = bool(expired_full and source_dist not in (None, "draws"))
    if provisional_only:
        if has_counts:
            reason = (outcome.get("scoringEvidenceReason")
                      or "DISCIPLINE_UNVERIFIED_REQUIRED")
            counts["provisionalSummaryOnly"] = (
                counts.get("provisionalSummaryOnly", 0) + 1)
            by_reason = counts.setdefault("provisionalByReason", {})
            by_reason[reason] = by_reason.get(reason, 0) + 1
            revision_entry = {
                "league": revision["league"], "roster": str(revision["roster"]),
                "player": str(revision["player"]), "game": str(revision["game"]),
                "date": outcome.get("date", revision.get("date")),
                "week": outcome.get("week", revision.get("week")),
                "scoringVersion": revision["scoringVersion"],
                "modelVersion": revision["modelVersion"],
                "scoringWeights": revision.get("scoringWeights"),
                "forecastId": revision.get("forecastId"),
                "issuedAt": revision["issuedAt"], "tipoff": revision.get("tipoff"),
                "leadHours": (round(float(revision["leadHours"]), 4)
                              if revision.get("leadHours") is not None else None),
                "reason": reason,
                "resultState": outcome.get("resultState"),
                "gradeAvailability": outcome.get("gradeAvailability"),
                "gradeStatus": outcome.get("gradeStatus"),
                "scoringEvidenceStatus": outcome.get("scoringEvidenceStatus"),
                "scoringEvidenceReason": outcome.get("scoringEvidenceReason"),
                "provisionalFpts": outcome.get("provisionalFpts"),
                "computedFpts": outcome.get("computedFpts"),
                "authoritativeFpts": None,
                "authoritativeEligible": False,
                "provisionalSummaryEligible": True,
                "provisionalSummary": outcome.get("provisionalSummary"),
                "drawsExpired": bool(expired_full),
                "distributionAvailable": bool(source_dist is not None),
                "evidence": evidence,
                **_completion_outcome_fields(outcome),
            }
            counts.setdefault("provisionalRevisions", []).append(revision_entry)
    elif has_counts:
        if expiring_hit:
            counts["expiredDraws"] = counts.get("expiredDraws", 0) + 1
            expired_groups = counts.setdefault("expiredDrawByGroup", {})
            expired_groups[group_key] = expired_groups.get(group_key, 0) + 1
            roster_groups = counts.setdefault("expiredDrawByRosterGroup", {})
            roster_key = (str(revision["roster"]), revision["scoringVersion"],
                          revision["modelVersion"])
            roster_groups[roster_key] = roster_groups.get(roster_key, 0) + 1
            weights_by_scoring = counts.setdefault(
                "expiredDrawByScoringWeights", {})
            if (revision.get("scoringWeights") is not None
                    and revision["scoringVersion"] not in weights_by_scoring):
                weights_by_scoring[revision["scoringVersion"]] = (
                    revision["scoringWeights"])
        if source_dist == "histogram":
            counts["histogramEvaluated"] = counts.get("histogramEvaluated", 0) + 1
            hist_groups = counts.setdefault("histogramEvaluatedByGroup", {})
            hist_groups[group_key] = hist_groups.get(group_key, 0) + 1
        elif source_dist == "snapshot":
            counts["snapshotEvaluated"] = counts.get("snapshotEvaluated", 0) + 1
            snap_groups = counts.setdefault("snapshotEvaluatedByGroup", {})
            snap_groups[group_key] = snap_groups.get(group_key, 0) + 1
    attainment = _attainment_maps(revision)
    candidate = {
        "league": revision["league"], "roster": str(revision["roster"]),
        "player": str(revision["player"]), "game": str(revision["game"]),
        "date": outcome["date"],
        "week": outcome["week"],
        "scoringVersion": revision["scoringVersion"],
        "modelVersion": revision["modelVersion"],
        "scoringWeights": revision.get("scoringWeights"),
        "forecastId": revision.get("forecastId"),
        "issuedAt": revision["issuedAt"], "tipoff": revision.get("tipoff"),
        "leadHours": round(float(revision["leadHours"]), 4),
        "actualFpts": actual,
        "actualMinutes": round(float(
            (outcome.get("final") or {}).get("actual", {}).get("min", 0) or 0
            if isinstance((outcome.get("final") or {}).get("actual"), dict) else 0), 4),
        "fptsAttainmentProbabilities": attainment["fpts"],
        "minutesAttainmentProbabilities": attainment["minutes"],
        "attainmentCoverage": attainment["coverage"],
        "thresholdStats": revision.get("thresholdStats"),
        "quantiles": ([float(value) for value in quantiles]
                      if quantiles is not None else None),
        "crps": crps,
        "medianAbsError": median,
        "distribution": distribution,
        "distributionSource": _distribution_evidence_source(distribution),
        "storedProbabilities": stored_probabilities,
        "existingProbabilities": (_valid_probabilities(existing.get("probabilities"))
                                  if existing is not None else None),
        "drawsExpired": bool(expired_full),
        "resultKnownFrom": outcome["final"].get("knownFrom"),
        "resultHash": outcome["final"].get("hash"),
        "resultState": outcome.get("resultState"),
        "gradeAvailability": outcome.get("gradeAvailability"),
        "gradeStatus": outcome.get("gradeStatus"),
        "scoringEvidenceStatus": outcome.get("scoringEvidenceStatus"),
        "scoringEvidenceReason": outcome.get("scoringEvidenceReason"),
        "authoritativeFpts": (None if provisional_only else actual),
        "provisionalFpts": outcome.get("provisionalFpts"),
        "computedFpts": outcome.get("computedFpts"),
        "authoritativeFptsSource": outcome.get("authoritativeFptsSource"),
        "provisionalOnly": bool(provisional_only),
        "authoritative": not provisional_only,
        "diagnosticOnly": bool(provisional_only),
        "provisionalSummary": outcome.get("provisionalSummary"),
        "evidence": evidence,
        **_completion_outcome_fields(outcome),
    }
    if provisional_only:
        if provisional_out is not None:
            provisional_out.append(candidate)
        return None
    return candidate


def _candidate_probabilities(candidate, thresholds):
    """Return strict ``P(FPTS > threshold)`` values for a scan candidate."""
    if thresholds is None:
        return None
    source = candidate.get("distribution", {}).get("source")
    if source == "stored_record":
        stored = _valid_probabilities(candidate.get("storedProbabilities"))
        if stored is not None and len(stored) == len(thresholds):
            return stored
        existing = candidate.get("existingProbabilities")
        if existing is not None and len(existing) == len(thresholds):
            return existing
        return None
    distribution = candidate.get("distribution")
    if distribution is None or distribution.get("source") is None:
        return None
    return [float(value)
            for value in _distribution_probabilities(distribution, thresholds)]


def _empty_scan_counts():
    return {
        "unmatchedFinals": 0, "statusZeroExcluded": 0, "nonAppearancesExcluded": 0,
        "unverifiedTimingExcluded": 0, "availabilityExcluded": 0,
        "pendingEvidenceExcluded": 0, "pendingEvidenceByReason": {},
        "provisionalSummaryOnly": 0, "provisionalByReason": {},
        "provisionalRevisions": [],
        "completionBlocked": 0, "completionBlockedByReason": {},
        "completionBlockedRevisions": [],
        "expiredDraws": 0, "expiredDrawByGroup": {},
        "expiredDrawByRosterGroup": {}, "expiredDrawByScoringWeights": {},
        "exclusionReasons": {}, "exclusionDetails": [],
        "histogramEvaluated": 0, "histogramEvaluatedByGroup": {},
        "snapshotEvaluated": 0, "snapshotEvaluatedByGroup": {},
        "unavailableDraws": 0, "unavailableByReason": {},
        "unavailableByModel": {}, "unavailableByGroup": {},
        "unavailableRevisions": [],
    }


def _scan_revisions(db, league, roster=None, min_lead_hours=0.0, game_resolver=None,
                    model=None, scoring=None, as_of=None):
    """Return latest candidates, exclusion counts and retained played revisions.

    The latest revision meeting the lead cutoff determines each model's
    individual summary, and its status exclusion is applied before matching.
    Older retained played revisions remain available for lead-time-matched
    model comparisons unless that latest revision was excluded by status.
    ``game_resolver`` applies canonical game date/week values after revision
    selection; it does not change lead-time selection. ``as_of`` is the
    read-only historical evaluation cutoff for as-of appearance/final
    completion resolution (defaults to actual evaluation time).
    """
    revisions = _all_revisions(
        db, league, roster, game_resolver=game_resolver, model=model, scoring=scoring)
    for revision in revisions:
        revision["_evaluation_cutoff"] = as_of
    # D12: revisions whose durable publication was at/after tipoff (or not yet
    # available at the evaluation cutoff) never become newly available pretip
    # candidates; older legitimately available revisions remain selectable.
    publication_reasons = {}
    selectable = []
    for revision in revisions:
        reason = _publication_availability_exclusion(revision, as_of)
        if reason:
            publication_reasons[id(revision)] = reason
        else:
            selectable.append(revision)
    selected = _select_latest_revision_map(selectable, min_lead_hours)
    counts = _empty_scan_counts()
    candidates = []
    provisional = []
    eligible_keys = set()
    appearance_resolver = _new_appearance_resolver(db)
    for key, revision in selected.items():
        candidate = _candidate_from_revision(
            db, revision, counts, game_resolver, provisional_out=provisional,
            as_of=as_of, appearance_resolver=appearance_resolver)
        if candidate is not None:
            candidates.append(candidate)
            eligible_keys.add(key)
    counts["provisionalCandidates"] = provisional
    # Revisions excluded from latest-revision selection because canonical
    # timing resolved them at/after tipoff, lack a tipoff or were published
    # too late still need explicit visibility. Count each distinct revision once.
    selected_ids = {id(revision) for revision in selected.values()}
    minimum = 0.0 if min_lead_hours is None else float(min_lead_hours)
    for revision in revisions:
        if id(revision) in selected_ids:
            continue
        if id(revision) in publication_reasons:
            lead = revision.get("leadHours")
            if lead is not None and lead > 0 and lead < minimum:
                continue
            _add_exclusion(counts, publication_reasons[id(revision)],
                           revision, detail=_publication_detail(revision))
            continue
        lead = revision.get("leadHours")
        if lead is not None and lead > 0 and lead < minimum:
            # Intentionally outside the requested lead cutoff, not invalid.
            continue
        if lead is not None and lead > 0:
            continue
        reason = _revision_schedule_exclusion(revision)
        if reason is None:
            reason = ("forecast_at_tipoff"
                      if lead is not None and abs(float(lead)) <= 1e-12
                      else "forecast_after_tipoff")
        _add_exclusion(counts, reason, revision)
    retained = []
    for revision in revisions:
        if id(revision) in publication_reasons:
            continue
        key = _revision_key(revision)
        if key not in eligible_keys or revision.get("leadHours") is None:
            continue
        lead = float(revision["leadHours"])
        if lead <= 0 or lead < minimum:
            continue
        if revision.get("forecastBasis") != "assumes_playing":
            continue
        candidate = _candidate_from_revision(
            db, revision, None, game_resolver, as_of=as_of,
            appearance_resolver=appearance_resolver)
        if candidate is not None:
            retained.append(candidate)
    return candidates, counts, retained


def _record_columns_available(db):
    try:
        available = {row[1] for row in db.execute("PRAGMA table_info(scorecard_records)")}
    except sqlite3.Error:
        return []
    return [column for column in RECORD_COLUMNS if column in available]


def _parse_record_values(values, columns, *, league=None):
    raw = dict(zip(columns, values))
    try:
        quantiles = json.loads(raw.get("quantiles") or "[]")
    except (TypeError, ValueError):
        quantiles = []
    try:
        probabilities = json.loads(raw.get("probabilities") or "[]")
    except (TypeError, ValueError):
        probabilities = []
    return {
        "league": str(league) if league is not None else raw.get("league"),
        "roster": str(raw.get("roster")), "player": str(raw.get("player")),
        "game": str(raw.get("game")), "date": raw.get("date"),
        "week": raw.get("week"),
        "scoring_version": raw.get("scoring_version"),
        "model_version": raw.get("model_version"),
        "forecast_id": raw.get("forecast_id"), "issued_at": raw.get("issued_at"),
        "tipoff": raw.get("tipoff"), "leadHours": raw.get("lead_hours"),
        "actualFpts": raw.get("actual_fpts"), "quantiles": quantiles,
        "probabilities": probabilities, "crps": raw.get("crps"),
        "medianAbsError": raw.get("median_abs_error"),
        "recorded_at": raw.get("recorded_at"),
        "result_known_from": raw.get("result_known_from"),
        "result_hash": raw.get("result_hash"),
        "resolved_timing": raw.get("resolved_timing"),
        "evidence_source": raw.get("evidence_source"),
    }


def _fetch_grade_record(db, league, roster, player, game, scoring_version,
                        model_version, issued_at):
    columns = _record_columns_available(db)
    if not columns or "issued_at" not in columns:
        return None
    query = ("SELECT " + ",".join(columns) + " FROM scorecard_records "
             "WHERE league=? AND roster=? AND player=? AND game=? "
             "AND scoring_version=? AND model_version=? AND issued_at=?")
    row = db.execute(query, (str(league), str(roster), str(player), str(game),
                             str(scoring_version), str(model_version),
                             str(issued_at))).fetchone()
    if row is None:
        return None
    return _parse_record_values(row, columns, league=str(league))


def _fetch_grade_record_for_revision(db, revision):
    return _fetch_grade_record(
        db, revision["league"], revision["roster"], revision["player"],
        revision["game"], revision["scoringVersion"], revision["modelVersion"],
        revision["issuedAt"])


def _fetch_records_map(db, league, roster=None):
    columns = _record_columns_available(db)
    if not columns:
        return {}
    query = "SELECT " + ",".join(columns) + " FROM scorecard_records WHERE league=?"
    args = [str(league)]
    if roster is not None:
        query += " AND roster=?"
        args.append(str(roster))
    records = {}
    for values in db.execute(query, args):
        record = _parse_record_values(values, columns, league=str(league))
        key = _record_evidence_key(record)
        records[key] = record
    return records


def _audit_table_available(db):
    try:
        return bool(db.execute(
            """SELECT 1 FROM sqlite_master WHERE type='table' AND name=?""",
            (AUDIT_TABLE,)).fetchone())
    except sqlite3.Error:
        return False


AUDIT_SELECT_COLUMNS = (
    "audit_id", "league", "roster", "player", "game", "scoring_version",
    "model_version", "issued_at", "grade_status", "reason", "forecast_id",
    "date", "week", "tipoff", "lead_hours", "actual_fpts", "quantiles",
    "probabilities", "crps", "median_abs_error", "result_known_from",
    "result_hash", "resolved_timing", "evidence_source", "detail", "recorded_at",
)


def _latest_audit(db, key):
    if not _audit_table_available(db):
        return None
    row = db.execute(
        "SELECT " + ",".join(AUDIT_SELECT_COLUMNS) + f" FROM {AUDIT_TABLE} "
        "WHERE league=? AND roster=? AND player=? AND game=? "
        "AND scoring_version=? AND model_version=? AND issued_at=? "
        "ORDER BY audit_id DESC LIMIT 1", key).fetchone()
    if row is None:
        return None
    return dict(zip(AUDIT_SELECT_COLUMNS, row))


def _audit_rows_for_key(db, key):
    if not _audit_table_available(db):
        return []
    rows = db.execute(
        "SELECT " + ",".join(AUDIT_SELECT_COLUMNS) + f" FROM {AUDIT_TABLE} "
        "WHERE league=? AND roster=? AND player=? AND game=? "
        "AND scoring_version=? AND model_version=? AND issued_at=? "
        "ORDER BY audit_id DESC", key).fetchall()
    return [dict(zip(AUDIT_SELECT_COLUMNS, row)) for row in rows]


def _json_text(value, default):
    if isinstance(value, str):
        return value
    if value is None:
        value = default
    return json.dumps(value, separators=(",", ":"))


def _audit_payload_from_record(record):
    if record is None:
        return {field: None for field in (
            "forecast_id", "date", "week", "tipoff", "lead_hours", "actual_fpts",
            "quantiles", "probabilities", "crps", "median_abs_error",
            "result_known_from", "result_hash", "resolved_timing", "evidence_source")}
    timing = record.get("resolved_timing")
    if timing is not None and not isinstance(timing, str):
        timing = json.dumps(timing, sort_keys=True, separators=(",", ":"))
    return {
        "forecast_id": record.get("forecast_id"),
        "date": record.get("date"), "week": record.get("week"),
        "tipoff": record.get("tipoff"), "lead_hours": record.get("leadHours"),
        "actual_fpts": record.get("actualFpts"),
        "quantiles": _json_text(record.get("quantiles"), []),
        "probabilities": _json_text(record.get("probabilities"), []),
        "crps": record.get("crps"),
        "median_abs_error": record.get("medianAbsError"),
        "result_known_from": record.get("result_known_from"),
        "result_hash": record.get("result_hash"),
        "resolved_timing": timing,
        "evidence_source": record.get("evidence_source"),
    }


def _append_grade_audit(db, key, status, reason, payload, recorded_at, detail=None):
    """Append one deduplicated grade audit event for a forecast revision."""
    if not _audit_table_available(db):
        return False
    payload = {**{field: None for field in (
        "forecast_id", "date", "week", "tipoff", "lead_hours", "actual_fpts",
        "quantiles", "probabilities", "crps", "median_abs_error",
        "result_known_from", "result_hash", "resolved_timing", "evidence_source")},
        **(payload or {})}
    detail_text = (json.dumps(detail, sort_keys=True, separators=(",", ":"))
                   if detail is not None else None)
    latest = _latest_audit(db, key)
    if latest is not None:
        compare = {
            "grade_status": status, "reason": reason, "detail": detail_text,
            **payload,
        }
        if all(latest.get(field) == value for field, value in compare.items()):
            return False
    league, roster, player, game, scoring_version, model_version, issued_at = key
    db.execute(
        f"""INSERT INTO {AUDIT_TABLE}
            (league,roster,player,game,scoring_version,model_version,issued_at,
             grade_status,reason,forecast_id,date,week,tipoff,lead_hours,actual_fpts,
             quantiles,probabilities,crps,median_abs_error,result_known_from,result_hash,
             resolved_timing,evidence_source,recorded_at,detail)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (league, roster, player, game, scoring_version, model_version, issued_at,
         status, reason, payload["forecast_id"], payload["date"], payload["week"],
         payload["tipoff"], payload["lead_hours"], payload["actual_fpts"],
         payload["quantiles"], payload["probabilities"], payload["crps"],
         payload["median_abs_error"], payload["result_known_from"],
         payload["result_hash"], payload["resolved_timing"], payload["evidence_source"],
         recorded_at, detail_text))
    return True


def _timing_provenance(revision, date=None, week=None, *, game_resolver_applied=False):
    resolution = revision.get("scheduleResolution") or {}
    lead = revision.get("leadHours")
    return {
        "date": date if date is not None else revision.get("date"),
        "week": week if week is not None else revision.get("week"),
        "tipoff": revision.get("tipoff"),
        "leadHours": round(float(lead), 4) if lead is not None else None,
        "savedDate": revision.get("savedDate", revision.get("date")),
        "savedWeek": revision.get("savedWeek", revision.get("week")),
        "savedTipoff": revision.get("savedTipoff", revision.get("tipoff")),
        "tipoffSource": revision.get("tipoffSource"),
        "timingVerified": bool(revision.get("timingVerified", False)),
        "scheduledTimeFallback": bool(revision.get("scheduledTimeFallback", False)),
        "weekAssignmentSource": revision.get("weekAssignmentSource"),
        "weekAssignmentVerified": bool(revision.get("weekAssignmentVerified", False)),
        "rescheduleUnresolved": bool(revision.get("rescheduleUnresolved", False)),
        "gradingEligible": bool(revision.get("gradingEligible", True)),
        "scheduleRevisionId": resolution.get("revisionId"),
        "scheduleRevisionKnownFrom": resolution.get("revisionKnownFrom"),
        "boundaryRevisionId": resolution.get("boundaryRevisionId"),
        "gameResolverApplied": bool(game_resolver_applied),
    }


def _carry_forward_resolved_timing(revision, existing_record, game_resolver):
    """Reuse a previously persisted external-resolver date/week when still valid.

    The Task 5 ``game_resolver`` seam can override canonical date/week at write
    time without changing the stored schedule revision. On later reads/writes
    without a resolver, a persisted resolved timing that was produced by that
    seam remains valid only while saved game identity, tipoff and schedule
    provenance are unchanged.
    """
    if game_resolver is not None or existing_record is None:
        return False
    stored_raw = existing_record.get("resolved_timing")
    if not stored_raw:
        return False
    try:
        stored = json.loads(stored_raw) if isinstance(stored_raw, str) else stored_raw
    except (TypeError, ValueError):
        return False
    if not isinstance(stored, dict) or not stored.get("gameResolverApplied"):
        return False
    current = _timing_provenance(
        revision, revision.get("date"), revision.get("week"),
        game_resolver_applied=True)
    for field, value in stored.items():
        if field in {"date", "week", "gameResolverApplied"}:
            continue
        if current.get(field) != value:
            return False
    revision["date"] = stored.get("date")
    revision["week"] = stored.get("week")
    revision["resolvedDate"] = stored.get("date")
    revision["resolvedWeek"] = stored.get("week")
    return True


def _timing_matches_record(record, timing):
    if record is None:
        return False
    stored_raw = record.get("resolved_timing")
    if stored_raw:
        try:
            stored = json.loads(stored_raw) if isinstance(stored_raw, str) else stored_raw
        except (TypeError, ValueError):
            return False
        return stored == timing
    try:
        stored_lead = record.get("leadHours")
        lead_match = ((stored_lead is None and timing["leadHours"] is None)
                      or abs(float(stored_lead) - float(timing["leadHours"])) <= 1e-6)
    except (TypeError, ValueError):
        lead_match = False
    return (record.get("date") == timing["date"]
            and record.get("week") == timing["week"]
            and record.get("tipoff") == timing["tipoff"]
            and lead_match)


def _unavailable_reason_details(db, revision, realized, existing_record, base_reason,
                                *, final=None, as_of=None):
    key = _revision_evidence_key(revision)
    latest = _latest_audit(db, key)
    if final is None:
        final = _current_result_revision(
            db, revision["game"], str(revision["player"]), as_of=as_of)
    final_hash = final.get("hash") if final else None
    correction = False
    if existing_record is not None:
        if realized is None:
            same_actual = True
        else:
            try:
                same_actual = (abs(float(existing_record.get("actualFpts"))
                                   - round(float(realized), 4)) <= 1e-9)
            except (TypeError, ValueError):
                same_actual = False
        stored_hash = existing_record.get("result_hash")
        if not same_actual or (stored_hash and final_hash and stored_hash != final_hash):
            correction = True
    if latest is not None:
        status = latest.get("grade_status")
        if status in {GRADE_STATUS_REMOVED_NONAPPEARANCE, GRADE_STATUS_REMOVED_TIMING,
                      GRADE_STATUS_REMOVED_PROVISIONAL, GRADE_STATUS_REMOVED_UNKNOWN,
                      GRADE_STATUS_PROVISIONAL, GRADE_STATUS_INVALIDATED_COMPLETION,
                      GRADE_STATUS_UNAVAILABLE_COMPLETION}:
            correction = True
        if status in UNAVAILABLE_STATUSES and str(latest.get("reason") or "").startswith(
                "CORRECTION_"):
            correction = True
        if latest.get("result_hash") and final_hash and latest["result_hash"] != final_hash:
            correction = True
        if latest.get("actual_fpts") is not None:
            try:
                if abs(float(latest["actual_fpts"]) - round(float(realized), 4)) > 1e-9:
                    correction = True
            except (TypeError, ValueError):
                pass
    missing = base_reason == DISTRIBUTION_EVIDENCE_MISSING
    if correction:
        reason = CORRECTION_EVIDENCE_MISSING if missing else CORRECTION_EVIDENCE_CORRUPT
        message = (
            "A verified final result correction changed this revision, but its exact compact "
            "FPTS histogram is "
            + ("missing" if missing else "corrupt")
            + "; the previous grade is retained only as a historical audit record and is not "
              "returned as a current metric.")
    else:
        reason = base_reason
        message = (
            "The full forecast draws expired and the exact compact FPTS histogram is "
            + ("missing" if missing else "corrupt")
            + "; this revision cannot be regraded from distribution evidence.")
    return reason, message, correction


def _history_record(db, revision, existing_record):
    """Historical grade kept as an audit record for unavailable corrections."""
    if existing_record is not None:
        return existing_record
    latest = _latest_audit(db, _revision_evidence_key(revision))
    if latest is not None and latest.get("actual_fpts") is not None:
        return _record_from_audit(latest)
    return None


def _resolve_revision_outcome(db, revision, existing_record, game_resolver=None, *,
                              as_of=None, appearance_resolver=None):
    """Resolve final, timing, scoring and distribution evidence for a revision.

    Shared by persistent regrading, scorecard reads and direct evaluation so
    they agree on valid/invalid samples and correction-specific reasons.
    C09: the canonical as-of appearance revision and B02 verified final
    completion state are resolved through
    :func:`final_resolution.resolve_grading_evidence_at` before any
    authoritative grade.  A completion block never grades and surfaces the
    resolver's exact reason/revision; explicit stale/incomplete failures
    invalidate the current grade while preserving prior history in audit.
    """
    cutoff_dt = (as_of if isinstance(as_of, datetime)
                 else (final_resolution.parse_finalization_cutoff(as_of, "asOf")
                       if as_of is not None else utc()))
    if cutoff_dt.tzinfo is None:
        cutoff_dt = cutoff_dt.replace(tzinfo=timezone.utc)
    cutoff_dt = cutoff_dt.astimezone(timezone.utc)
    cutoff_iso = cutoff_dt.isoformat()
    rev = _revision_at_cutoff(db, revision, cutoff_iso)
    lead = rev.get("leadHours")
    weights = rev.get("scoringWeights")
    exclusion_reason = _revision_schedule_exclusion(rev)
    if exclusion_reason is None and not rev.get("gradingEligible", True):
        exclusion_reason = "unverified_timing"
    if exclusion_reason is None and (lead is None or float(lead) <= 0):
        if lead is not None and abs(float(lead)) <= 1e-12:
            exclusion_reason = "forecast_at_tipoff"
        else:
            exclusion_reason = "forecast_after_tipoff"
    if exclusion_reason is not None:
        return {"status": "excluded_timing", "reason": "TIMING_INELIGIBLE",
                "exclusionReason": exclusion_reason, "resultState": "not_evaluated",
                "message": "Resolved grading tipoff is not pre-tip for this revision."}
    game_id = _revision_game_id(rev)
    requested = str(rev["game"])
    game_ids = [game_id]
    if requested not in game_ids:
        game_ids.append(requested)
    selection = final_resolution.resolve_grading_evidence_at(
        db, game_ids=game_ids, requested_game_id=requested,
        resolved_game_id=game_id, player_id=str(rev["player"]),
        as_of=cutoff_iso, scoring_weights=weights,
        schedule_resolution=rev.get("scheduleResolution"),
        appearance_resolver=appearance_resolver)
    completion = selection.get("completion") or {}
    wrapper = selection.get("wrapper")
    raw_actual = (wrapper.get("actual")
                  if isinstance(wrapper, dict)
                  and isinstance(wrapper.get("actual"), dict) else {})
    raw_date = raw_actual.get("date") or (
        (selection.get("appearance") or {}).get("date"))
    saved_date = rev.get("savedDate") or rev.get("date") or raw_date
    saved_week = rev.get("savedWeek", rev.get("week"))
    date, week = _resolved_game_context(
        db, rev["game"], saved_date, saved_week, game_resolver)
    if game_resolver is None:
        date = rev.get("resolvedDate") or rev.get("date") or date
        if rev.get("resolvedWeek", rev.get("week")) is not None:
            week = rev.get("resolvedWeek", rev.get("week"))
    date = date or raw_date or ""
    timing = _timing_provenance(
        rev, date, week, game_resolver_applied=(game_resolver is not None))

    def _completion_fields():
        return {
            "completion": completion,
            "verifiedCompletion": selection.get("verifiedCompletion"),
            "completionState": selection.get("completionState"),
            "completionReason": selection.get("reason"),
            "completionBlocked": bool(
                selection.get("reason") is not None
                and not selection.get("gradingAllowed")),
            "completionBlockKind": selection.get("blockKind"),
            "legacyCompletion": bool(selection.get("legacyCoverage")),
            "legacyAbsence": bool(selection.get("legacyAbsent")),
            "failedRefetchFallback": selection.get("failedRefetchFallback"),
            "finalRevision": completion.get("finalRevision"),
            "completionStateRevision": completion.get("stateRevision"),
            "mismatch": selection.get("mismatch"),
        }

    def _evidence(evidence=None):
        base = dict(evidence if evidence is not None
                    else (selection.get("evidence") or {}))
        base.update(_completion_fields())
        return base

    if not selection.get("gradingAllowed"):
        status = ("pending" if selection.get("blockKind") == "pending"
                  else "unavailable")
        reason = (selection.get("reason")
                  or completion.get("reason") or "FINAL_COMPLETION_BLOCKED")
        evidence = _evidence()
        history = _history_record(db, revision, existing_record)
        outcome = {
            "status": status,
            "reason": reason,
            "evidenceReason": reason,
            "message": ("Verified final completion is not available for "
                        "scoring (" + str(reason) + ")."),
            "resultState": selection.get("resultState") or "missing_final",
            "gradeAvailability": selection.get("gradeAvailability") or (
                "pending_missing_final" if status == "pending"
                else "unavailable_final_coverage"),
            "gradeStatus": selection.get("gradeStatus") or (
                "pending" if status == "pending" else "unavailable"),
            "scoringEvidenceStatus": selection.get("scoringEvidenceStatus") or (
                "not_evaluated" if status == "pending"
                else "unavailable_completion"),
            "scoringEvidenceReason": (
                selection.get("scoringEvidenceReason") or reason),
            "evidence": evidence,
            "classification": selection.get("classification"),
            "final": None,
            "timing": timing, "date": date, "week": week,
            "actualFpts": None,
            "history": history,
            "correction": bool(existing_record is not None or history is not None),
            "resultKnownFrom": completion.get("finalKnownFrom"),
            "resultHash": completion.get("finalRevision"),
        }
        outcome.update(_completion_fields())
        return outcome

    final = wrapper
    if final is None:
        classification = selection.get("classification")
        evidence = _evidence()
        outcome = {
            "status": "pending", "resultState": "missing_final",
            "gradeAvailability": "pending_missing_final",
            "gradeStatus": "pending",
            "scoringEvidenceStatus": (evidence.get("scoringStatus")
                                      or evidence.get("scoringEvidenceStatus")),
            "scoringEvidenceReason": evidence.get("scoringReason"),
            "evidence": evidence, "reason": "MISSING_FINAL",
            "classification": classification, "timing": timing,
            "date": date, "week": week,
            "appearanceResolutionStatus": (
                (selection.get("appearance") or {}).get("resolutionStatus")),
        }
        outcome.update(_completion_fields())
        return outcome
    classification = selection.get("classification")
    evidence = _evidence()
    result_state = classification.get("resultState")
    if final.get("invalid") or result_state == "corrupt_contradictory":
        reason = (evidence.get("scoringReason") or evidence.get("reason")
                  or "FINAL_BODY_DECODE_FAILED")
        history = _history_record(db, revision, existing_record)
        outcome = {
            "status": "unavailable", "reason": reason,
            "message": ("The verified final appearance evidence is corrupt or "
                        "contradictory (" + str(reason) + ")."),
            "correction": bool(existing_record is not None or history is not None),
            "history": history, "final": final, "timing": timing,
            "date": date, "week": week, "actualFpts": None,
            "resultState": result_state,
            "gradeAvailability": evidence.get("gradeAvailability"),
            "gradeStatus": evidence.get("gradeStatus"),
            "scoringEvidenceStatus": evidence.get("scoringEvidenceStatus"),
            "scoringEvidenceReason": evidence.get("scoringReason"),
            "evidence": evidence, "classification": classification,
        }
        outcome.update(_completion_fields())
        return outcome
    if result_state == "verified_dnp":
        outcome = {
            "status": "excluded_nonappearance", "reason": "VERIFIED_NONAPPEARANCE",
            "evidenceReason": evidence.get("reason"),
            "resultState": result_state,
            "gradeAvailability": evidence.get("gradeAvailability"),
            "gradeStatus": evidence.get("gradeStatus"),
            "scoringEvidenceStatus": evidence.get("scoringEvidenceStatus"),
            "scoringEvidenceReason": evidence.get("scoringReason"),
            "evidence": evidence, "classification": classification,
            "final": final, "timing": timing, "date": date, "week": week,
        }
        outcome.update(_completion_fields())
        return outcome
    if result_state == "unknown_incomplete":
        outcome = {
            "status": "pending_evidence",
            "reason": evidence.get("reason") or "UNKNOWN_INCOMPLETE",
            "evidenceReason": evidence.get("reason"),
            "resultState": result_state,
            "gradeAvailability": evidence.get("gradeAvailability"),
            "gradeStatus": evidence.get("gradeStatus"),
            "scoringEvidenceStatus": evidence.get("scoringEvidenceStatus"),
            "scoringEvidenceReason": evidence.get("scoringReason"),
            "evidence": evidence, "classification": classification,
            "history": _history_record(db, revision, existing_record),
            "final": final, "timing": timing, "date": date, "week": week,
            "actualFpts": None,
        }
        outcome.update(_completion_fields())
        return outcome
    if result_state != "verified_played":
        reason = evidence.get("reason") or "UNKNOWN_FINAL_EVIDENCE"
        history = _history_record(db, revision, existing_record)
        outcome = {
            "status": "unavailable", "reason": reason,
            "message": "The final evidence state could not be scored.",
            "correction": bool(existing_record is not None or history is not None),
            "history": history, "final": final, "timing": timing,
            "date": date, "week": week, "actualFpts": None,
            "resultState": result_state,
            "gradeAvailability": evidence.get("gradeAvailability"),
            "gradeStatus": evidence.get("gradeStatus"),
            "scoringEvidenceStatus": evidence.get("scoringEvidenceStatus"),
            "scoringEvidenceReason": evidence.get("scoringReason"),
            "evidence": evidence, "classification": classification,
        }
        outcome.update(_completion_fields())
        return outcome
    if weights is None:
        # A legacy stored grade with no persisted compact input has no scoring
        # settings to recompute from. Keep it reusable only while its recorded
        # result hash still matches the verified final; otherwise surface an
        # explicit correction-specific reason instead of guessing.
        history = _history_record(db, revision, existing_record)
        if existing_record is not None:
            stored_hash = existing_record.get("result_hash")
            final_hash = final.get("hash")
            hash_mismatch = bool(stored_hash and final_hash and stored_hash != final_hash)
            if not stored_hash and final.get("knownFrom") and existing_record.get("recorded_at"):
                # A pre-provenance row has no result hash. A correction updates
                # appearances.known_from after the grade was recorded, so a
                # later revision timestamp proves the stored actual may be stale.
                try:
                    hash_mismatch = (
                        _issued_key(final["knownFrom"])
                        > _issued_key(existing_record["recorded_at"]))
                except (TypeError, ValueError, AttributeError):
                    hash_mismatch = True
            valid = (_valid_quantiles(existing_record.get("quantiles")) is not None
                     and _valid_probabilities(existing_record.get("probabilities")) is not None
                     and existing_record.get("crps") is not None
                     and existing_record.get("medianAbsError") is not None)
            if valid and not hash_mismatch:
                outcome = {
                    "status": "ready", "legacyStored": True, "final": final,
                    "realized": existing_record.get("actualFpts"),
                    "distribution": {"source": "stored_record"},
                    "timing": timing, "date": date, "week": week,
                    "existingRecord": existing_record,
                    "resultState": result_state,
                    "gradeAvailability": evidence.get("gradeAvailability"),
                    "gradeStatus": evidence.get("gradeStatus"),
                    "scoringEvidenceStatus": evidence.get("scoringEvidenceStatus"),
                    "evidence": evidence, "classification": classification,
                }
                outcome.update(_completion_fields())
                return outcome
        outcome = {
            "status": "unavailable",
            "reason": "CORRECTION_SCORING_FAILED",
            "message": ("Scoring settings are unavailable for this legacy revision, "
                        "so the changed final cannot be regraded."),
            "correction": True, "history": history, "final": final,
            "timing": timing, "date": date, "week": week, "actualFpts": None,
            "resultState": result_state,
            "gradeAvailability": evidence.get("gradeAvailability"),
            "gradeStatus": evidence.get("gradeStatus"),
            "scoringEvidenceStatus": evidence.get("scoringEvidenceStatus"),
            "scoringEvidenceReason": evidence.get("scoringReason"),
            "evidence": evidence, "classification": classification,
        }
        outcome.update(_completion_fields())
        return outcome
    scoring_status = evidence.get("scoringEvidenceStatus")
    if scoring_status == "provisional_unverified_discipline":
        distribution = _distribution_from_revision(db, revision)
        outcome = {
            "status": "provisional", "resultState": result_state,
            "gradeAvailability": evidence.get("gradeAvailability"),
            "gradeStatus": evidence.get("gradeStatus"),
            "scoringEvidenceStatus": scoring_status,
            "scoringEvidenceReason": evidence.get("scoringReason"),
            "provisionalFpts": evidence.get("provisionalFpts"),
            "computedFpts": evidence.get("computedFpts"),
            "authoritativeFpts": None,
            "provisionalSummary": grading_evidence.provisional_summary(classification),
            "evidence": evidence, "classification": classification,
            "distribution": distribution, "final": final, "timing": timing,
            "date": date, "week": week,
        }
        outcome.update(_completion_fields())
        return outcome
    if not grading_evidence.is_authoritative_played(classification):
        reason = (evidence.get("scoringReason") or evidence.get("reason")
                  or "SCORING_EVIDENCE_UNAVAILABLE")
        history = _history_record(db, revision, existing_record)
        outcome = {
            "status": "unavailable", "reason": reason,
            "message": ("Scoring evidence is unavailable for the verified final ("
                        + str(reason) + ")."),
            "correction": bool(existing_record is not None or history is not None),
            "history": history, "final": final, "timing": timing,
            "date": date, "week": week, "actualFpts": None,
            "resultState": result_state,
            "gradeAvailability": evidence.get("gradeAvailability"),
            "gradeStatus": evidence.get("gradeStatus"),
            "scoringEvidenceStatus": scoring_status,
            "scoringEvidenceReason": evidence.get("scoringReason"),
            "provisionalSummary": grading_evidence.provisional_summary(classification),
            "evidence": evidence, "classification": classification,
        }
        outcome.update(_completion_fields())
        return outcome
    realized = float(evidence.get("authoritativeFpts"))
    if not math.isfinite(realized):
        outcome = {
            "status": "unavailable", "reason": "NON_FINITE_AUTHORITATIVE_FPTS",
            "message": "The authoritative score is not finite.",
            "correction": True, "history": _history_record(db, revision, existing_record),
            "final": final, "timing": timing, "date": date, "week": week,
            "actualFpts": None, "resultState": result_state,
            "gradeAvailability": evidence.get("gradeAvailability"),
            "gradeStatus": evidence.get("gradeStatus"),
            "scoringEvidenceStatus": scoring_status,
            "evidence": evidence, "classification": classification,
        }
        outcome.update(_completion_fields())
        return outcome
    distribution = _distribution_from_revision(db, revision)
    if distribution["source"] is None:
        reason, message, correction = _unavailable_reason_details(
            db, revision, realized, existing_record, distribution["reason"],
            final=final, as_of=cutoff_iso)
        outcome = {
            "status": "unavailable", "reason": reason, "message": message,
            "correction": correction,
            "history": _history_record(db, revision, existing_record),
            "distributionReason": distribution["reason"],
            "final": final, "timing": timing, "date": date, "week": week,
            "actualFpts": round(float(realized), 4),
            "resultState": result_state,
            "gradeAvailability": evidence.get("gradeAvailability"),
            "gradeStatus": evidence.get("gradeStatus"),
            "scoringEvidenceStatus": scoring_status,
            "scoringEvidenceReason": evidence.get("scoringReason"),
            "authoritativeFptsSource": evidence.get("authoritativeFptsSource"),
            "evidence": evidence, "classification": classification,
        }
        outcome.update(_completion_fields())
        return outcome
    outcome = {
        "status": "ready", "final": final, "realized": realized,
        "distribution": distribution, "timing": timing, "date": date,
        "week": week, "resultState": result_state,
        "gradeAvailability": evidence.get("gradeAvailability"),
        "gradeStatus": evidence.get("gradeStatus"),
        "scoringEvidenceStatus": scoring_status,
        "scoringEvidenceReason": evidence.get("scoringReason"),
        "authoritativeFptsSource": evidence.get("authoritativeFptsSource"),
        "provisionalFpts": evidence.get("provisionalFpts"),
        "computedFpts": evidence.get("computedFpts"),
        "evidence": evidence, "classification": classification,
    }
    outcome.update(_completion_fields())
    return outcome


def _grade_revision_state(db, revision, thresholds, *, existing_record=None,
                          game_resolver=None, persist=False, now=None, as_of=None,
                          appearance_resolver=None):
    """Shared regrading routine for persistent scorecard, reads and retention.

    Keeps issued distributions/scoring/forecast revisions immutable, resolves
    the latest verified final, reuses an identical grade only while its exact
    distribution evidence is available (or for a legacy stored-only record),
    regrades exactly from draws or compact histogram evidence, or returns an
    explicit correction/evidence-unavailable state. ``as_of`` binds the
    appearance revision and B02 final completion state to an evaluation cutoff.
    """
    outcome = _resolve_revision_outcome(
        db, revision, existing_record, game_resolver=game_resolver,
        as_of=as_of, appearance_resolver=appearance_resolver)
    if outcome.get("status") != "ready":
        return outcome
    completion_state = {
        key: outcome.get(key) for key in (
            "completion", "verifiedCompletion", "completionState",
            "completionReason", "completionBlocked", "completionBlockKind",
            "legacyCompletion", "failedRefetchFallback", "finalRevision",
            "completionStateRevision", "mismatch")
        if key in outcome
    }
    final = outcome["final"]
    realized = outcome["realized"]
    distribution = outcome["distribution"]
    timing = outcome["timing"]
    date = outcome["date"]
    week = outcome["week"]
    thresholds = list(thresholds) if thresholds is not None else None
    if outcome.get("legacyStored"):
        existing = outcome["existingRecord"]
        stored_probabilities = _valid_probabilities(existing.get("probabilities"))
        if (thresholds is not None
                and (stored_probabilities is None
                     or len(stored_probabilities) != len(thresholds))):
            return {"status": "unavailable",
                    "reason": "CORRECTION_THRESHOLD_GRID_UNAVAILABLE",
                    "message": ("Frozen score thresholds do not match this legacy "
                                "stored grade, so current probabilities cannot be "
                                "verified."),
                    "correction": True, "history": existing, "final": final,
                    "timing": timing, "date": date, "week": week,
                    "actualFpts": existing.get("actualFpts"),
                    **completion_state}
        grade = {
            "league": revision["league"], "roster": str(revision["roster"]),
            "player": str(revision["player"]), "game": str(revision["game"]),
            "date": date, "week": week,
            "scoring_version": revision["scoringVersion"],
            "model_version": revision["modelVersion"],
            "forecast_id": revision.get("forecastId"),
            "issued_at": revision["issuedAt"], "tipoff": revision.get("tipoff"),
            "leadHours": timing["leadHours"],
            "actualFpts": existing.get("actualFpts"),
            "quantiles": list(_valid_quantiles(existing.get("quantiles")) or []),
            "probabilities": list(_valid_probabilities(existing.get("probabilities")) or []),
            "crps": existing.get("crps"),
            "medianAbsError": existing.get("medianAbsError"),
            "result_known_from": final.get("knownFrom"),
            "result_hash": final.get("hash"),
            "resolved_timing": json.dumps(timing, sort_keys=True, separators=(",", ":")),
            "evidence_source": existing.get("evidence_source") or "stored_record",
        }
        return {"status": "graded", "grade": grade, "reused": True,
                "timingChanged": not _timing_matches_record(existing, timing),
                "provenanceChanged": (
                    existing.get("result_hash") != final.get("hash")
                    or existing.get("result_known_from") != final.get("knownFrom")),
                "final": final, "timing": timing, "distribution": distribution,
                **completion_state}
    probabilities_existing = (existing_record.get("probabilities")
                              if existing_record is not None else None)
    quantiles_existing = (existing_record.get("quantiles")
                          if existing_record is not None else None)
    provenance_match = False
    legacy_match = False
    if existing_record is not None:
        try:
            same_actual = (abs(float(existing_record.get("actualFpts"))
                               - round(float(realized), 4)) <= 1e-9)
        except (TypeError, ValueError):
            same_actual = False
        stored_hash = existing_record.get("result_hash")
        if stored_hash:
            provenance_match = same_actual and stored_hash == final.get("hash")
        else:
            legacy_match = same_actual
    probs_ok = (thresholds is None
                or (isinstance(probabilities_existing, list)
                    and len(probabilities_existing) == len(thresholds)))
    can_reuse = (bool(existing_record) and (provenance_match or legacy_match)
                 and probs_ok and _valid_quantiles(quantiles_existing) is not None
                 and existing_record.get("crps") is not None
                 and existing_record.get("medianAbsError") is not None)
    if can_reuse:
        timing_changed = not _timing_matches_record(existing_record, timing)
        grade = {
            "league": revision["league"], "roster": str(revision["roster"]),
            "player": str(revision["player"]), "game": str(revision["game"]),
            "date": date, "week": week,
            "scoring_version": revision["scoringVersion"],
            "model_version": revision["modelVersion"],
            "forecast_id": revision.get("forecastId"),
            "issued_at": revision["issuedAt"], "tipoff": revision.get("tipoff"),
            "leadHours": timing["leadHours"],
            "actualFpts": existing_record.get("actualFpts"),
            "quantiles": list(quantiles_existing),
            "probabilities": list(probabilities_existing),
            "crps": existing_record.get("crps"),
            "medianAbsError": existing_record.get("medianAbsError"),
            "result_known_from": final.get("knownFrom"),
            "result_hash": final.get("hash"),
            "resolved_timing": json.dumps(timing, sort_keys=True, separators=(",", ":")),
            # Preserve the recorded derivation source when the grade is
            # otherwise unchanged (so a refresh after draw expiry is a no-op);
            # if timing forces a rewrite, describe the evidence actually used.
            "evidence_source": (_distribution_evidence_source(distribution)
                                if timing_changed
                                else (existing_record.get("evidence_source")
                                      or _distribution_evidence_source(distribution))),
        }
        return {"status": "graded", "grade": grade, "reused": True,
                "timingChanged": timing_changed,
                "provenanceChanged": (
                    existing_record.get("result_hash") != final.get("hash")
                    or existing_record.get("result_known_from") != final.get("knownFrom")),
                "final": final, "timing": timing, "distribution": distribution,
                **completion_state}
    if thresholds is None:
        return {"status": "unavailable",
                "reason": "CORRECTION_THRESHOLD_GRID_UNAVAILABLE",
                "message": "Frozen score thresholds are unavailable for this scoring version.",
                "correction": True, "history": existing_record, "final": final,
                "timing": timing, "date": date, "week": week,
                "actualFpts": round(float(realized), 4),
                **completion_state}
    quantiles = _distribution_quantiles(revision, distribution)
    if quantiles is None:
        return {"status": "unavailable",
                "reason": "CORRECTION_QUANTILES_UNAVAILABLE",
                "message": "Issued quantiles could not be recovered for this revision.",
                "correction": True, "history": existing_record, "final": final,
                "timing": timing, "date": date, "week": week,
                "actualFpts": round(float(realized), 4),
                **completion_state}
    probabilities = [round(float(value), 6)
                     for value in _distribution_probabilities(distribution, thresholds)]
    grade = {
        "league": revision["league"], "roster": str(revision["roster"]),
        "player": str(revision["player"]), "game": str(revision["game"]),
        "date": date, "week": week,
        "scoring_version": revision["scoringVersion"],
        "model_version": revision["modelVersion"],
        "forecast_id": revision.get("forecastId"),
        "issued_at": revision["issuedAt"], "tipoff": revision.get("tipoff"),
        "leadHours": timing["leadHours"],
        "actualFpts": round(float(realized), 4),
        "quantiles": [float(value) for value in quantiles],
        "probabilities": probabilities,
        "crps": round(_distribution_crps(distribution, realized), 6),
        "medianAbsError": round(abs(float(quantiles[2]) - realized), 6),
        "result_known_from": final.get("knownFrom"),
        "result_hash": final.get("hash"),
        "resolved_timing": json.dumps(timing, sort_keys=True, separators=(",", ":")),
        "evidence_source": _distribution_evidence_source(distribution),
    }
    return {"status": "graded", "grade": grade, "reused": False,
            "final": final, "timing": timing, "distribution": distribution,
            **completion_state}


def _record_from_audit(audit_row):
    if not audit_row:
        return None
    try:
        quantiles = json.loads(audit_row.get("quantiles") or "[]")
        probabilities = json.loads(audit_row.get("probabilities") or "[]")
    except (TypeError, ValueError):
        return None
    return {
        "league": audit_row.get("league"),
        "roster": str(audit_row.get("roster")),
        "player": str(audit_row.get("player")),
        "game": str(audit_row.get("game")),
        "date": audit_row.get("date"), "week": audit_row.get("week"),
        "scoring_version": audit_row.get("scoring_version"),
        "model_version": audit_row.get("model_version"),
        "forecast_id": audit_row.get("forecast_id"),
        "issued_at": audit_row.get("issued_at"), "tipoff": audit_row.get("tipoff"),
        "leadHours": audit_row.get("lead_hours"),
        "actualFpts": audit_row.get("actual_fpts"), "quantiles": quantiles,
        "probabilities": probabilities, "crps": audit_row.get("crps"),
        "medianAbsError": audit_row.get("median_abs_error"),
        "recorded_at": audit_row.get("recorded_at"),
        "result_known_from": audit_row.get("result_known_from"),
        "result_hash": audit_row.get("result_hash"),
        "resolved_timing": audit_row.get("resolved_timing"),
        "evidence_source": audit_row.get("evidence_source"),
    }


def _restore_grade_from_audit(db, revision, final, timing, thresholds):
    """Restore a historical grade only when the final content is identical."""
    key = _revision_evidence_key(revision)
    for audit_row in _audit_rows_for_key(db, key):
        if audit_row.get("result_hash") != final.get("hash"):
            continue
        if audit_row.get("actual_fpts") is None:
            continue
        record = _record_from_audit(audit_row)
        if record is None:
            continue
        quantiles = _valid_quantiles(record.get("quantiles"))
        probabilities = record.get("probabilities")
        if quantiles is None or not isinstance(probabilities, list):
            continue
        if thresholds is not None and len(probabilities) != len(thresholds):
            continue
        if record.get("crps") is None or record.get("medianAbsError") is None:
            continue
        return {
            "league": revision["league"], "roster": str(revision["roster"]),
            "player": str(revision["player"]), "game": str(revision["game"]),
            "date": timing["date"], "week": timing["week"],
            "scoring_version": revision["scoringVersion"],
            "model_version": revision["modelVersion"],
            "forecast_id": revision.get("forecastId"),
            "issued_at": revision["issuedAt"], "tipoff": revision.get("tipoff"),
            "leadHours": timing["leadHours"],
            "actualFpts": record.get("actualFpts"),
            "quantiles": [float(value) for value in quantiles],
            "probabilities": [float(value) for value in probabilities],
            "crps": record.get("crps"),
            "medianAbsError": record.get("medianAbsError"),
            "result_known_from": final.get("knownFrom"),
            "result_hash": final.get("hash"),
            "resolved_timing": json.dumps(timing, sort_keys=True, separators=(",", ":")),
            "evidence_source": "audit_snapshot",
        }
    return None


def _upsert_grade_record(db, grade, stamp):
    timing = grade.get("resolved_timing")
    if timing is not None and not isinstance(timing, str):
        timing = json.dumps(timing, sort_keys=True, separators=(",", ":"))
    db.execute(
        """INSERT INTO scorecard_records
            (league,roster,player,game,date,week,scoring_version,model_version,forecast_id,
             issued_at,tipoff,lead_hours,actual_fpts,quantiles,probabilities,crps,
             median_abs_error,recorded_at,result_known_from,result_hash,resolved_timing,
             evidence_source)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(league,roster,player,game,scoring_version,model_version,issued_at)
            DO UPDATE SET
              date=excluded.date, week=excluded.week, forecast_id=excluded.forecast_id,
              tipoff=excluded.tipoff, lead_hours=excluded.lead_hours,
              actual_fpts=excluded.actual_fpts, quantiles=excluded.quantiles,
              probabilities=excluded.probabilities, crps=excluded.crps,
              median_abs_error=excluded.median_abs_error, recorded_at=excluded.recorded_at,
              result_known_from=excluded.result_known_from,
              result_hash=excluded.result_hash,
              resolved_timing=excluded.resolved_timing,
              evidence_source=excluded.evidence_source""",
        (str(grade["league"]), str(grade["roster"]), str(grade["player"]),
         str(grade["game"]), grade.get("date"), grade.get("week"),
         grade.get("scoring_version"), grade.get("model_version"),
         grade.get("forecast_id"), grade.get("issued_at"), grade.get("tipoff"),
         grade.get("leadHours"), grade.get("actualFpts"),
         json.dumps([float(value) for value in grade["quantiles"]]),
         json.dumps([float(value) for value in grade["probabilities"]]),
         grade.get("crps"), grade.get("medianAbsError"), stamp,
         grade.get("result_known_from"), grade.get("result_hash"), timing,
         grade.get("evidence_source")))


def _delete_grade_record(db, key):
    league, roster, player, game, scoring_version, model_version, issued_at = key
    cursor = db.execute(
        """DELETE FROM scorecard_records
           WHERE league=? AND roster=? AND player=? AND game=?
             AND scoring_version=? AND model_version=? AND issued_at=?""", key)
    return bool(cursor.rowcount)


def _number_matches(left, right, tolerance=1e-6):
    if left is None or right is None:
        return left is None and right is None
    try:
        return abs(float(left) - float(right)) <= tolerance
    except (TypeError, ValueError):
        return left == right


def _number_list_matches(left, right, tolerance=1e-6):
    if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)):
        return False
    if len(left) != len(right):
        return False
    return all(_number_matches(a, b, tolerance) for a, b in zip(left, right))


def _grade_record_matches(existing, grade):
    if existing is None:
        return False
    for field in ("date", "week", "forecast_id", "tipoff", "result_known_from",
                  "result_hash", "resolved_timing", "evidence_source"):
        if existing.get(field) != grade.get(field):
            return False
    for field in ("leadHours", "actualFpts", "crps", "medianAbsError"):
        if not _number_matches(existing.get(field), grade.get(field)):
            return False
    for field in ("quantiles", "probabilities"):
        if not _number_list_matches(existing.get(field), grade.get(field)):
            return False
    return True


def _minimal_audit_payload(revision, date=None, week=None):
    timing = _timing_provenance(revision, date, week)
    return {
        "forecast_id": revision.get("forecastId"),
        "date": timing.get("date"), "week": timing.get("week"),
        "tipoff": timing.get("tipoff"), "lead_hours": timing.get("leadHours"),
        "quantiles": "[]", "probabilities": "[]",
        "resolved_timing": json.dumps(timing, sort_keys=True, separators=(",", ":")),
    }


def _grade_state_detail(state):
    """Compact audit detail including completion reason/state revision."""
    detail = {}
    if state.get("final") is not None:
        detail["currentResultKnownFrom"] = state["final"].get("knownFrom")
        detail["currentResultHash"] = state["final"].get("hash")
    if (state.get("completion") is not None
            or state.get("verifiedCompletion") is not None):
        completion = state.get("completion") or {}
        detail.update({
            "completion": completion,
            "verifiedCompletion": state.get("verifiedCompletion"),
            "completionState": state.get("completionState"),
            "completionReason": state.get("completionReason") or state.get("reason"),
            "completionBlocked": bool(state.get("completionBlocked")),
            "completionBlockKind": state.get("completionBlockKind"),
            "finalRevision": state.get("finalRevision")
            or completion.get("finalRevision"),
            "completionStateRevision": (
                state.get("completionStateRevision")
                or completion.get("stateRevision")),
            "legacyCompletion": bool(state.get("legacyCompletion")),
            "failedRefetchFallback": state.get("failedRefetchFallback"),
            "mismatch": state.get("mismatch"),
        })
    return detail


def _persist_revision_state(db, revision, state, existing_record, *, now=None,
                            detail=None):
    """Persist one revision state idempotently; return whether anything changed."""
    key = _revision_evidence_key(revision)
    stamp = (now or utc()).isoformat()
    detail = dict(detail or {})
    for field, value in _grade_state_detail(state).items():
        detail.setdefault(field, value)
    status = state.get("status")
    if status == "graded":
        grade = state["grade"]
        if _grade_record_matches(existing_record, grade):
            return False
        _upsert_grade_record(db, grade, stamp)
        _append_grade_audit(db, key, GRADE_STATUS_CURRENT, None,
                            _audit_payload_from_record(grade), stamp)
        return True
    if status == "excluded_nonappearance":
        if existing_record is not None:
            deleted = _delete_grade_record(db, key)
            audited = _append_grade_audit(
                db, key, GRADE_STATUS_REMOVED_NONAPPEARANCE, "VERIFIED_NONAPPEARANCE",
                _audit_payload_from_record(existing_record), stamp, detail=detail)
            return bool(deleted or audited)
        return False
    if status == "excluded_timing":
        if existing_record is not None:
            deleted = _delete_grade_record(db, key)
            payload = _audit_payload_from_record(existing_record)
            audited = _append_grade_audit(
                db, key, GRADE_STATUS_REMOVED_TIMING, "TIMING_INELIGIBLE",
                payload, stamp, detail=detail)
            return bool(deleted or audited)
        return False
    if status == "provisional":
        detail = {
            **(detail or {}),
            "resultState": state.get("resultState"),
            "gradeAvailability": state.get("gradeAvailability"),
            "gradeStatus": state.get("gradeStatus"),
            "scoringEvidenceStatus": state.get("scoringEvidenceStatus"),
            "scoringEvidenceReason": state.get("scoringEvidenceReason"),
            "provisionalFpts": state.get("provisionalFpts"),
            "computedFpts": state.get("computedFpts"),
            "authoritativeFpts": None,
            "provisionalOnly": True,
            "provisionalSummary": state.get("provisionalSummary"),
        }
        reason = (state.get("scoringEvidenceReason")
                  or "DISCIPLINE_UNVERIFIED_REQUIRED")
        if existing_record is not None:
            deleted = _delete_grade_record(db, key)
            audited = _append_grade_audit(
                db, key, GRADE_STATUS_REMOVED_PROVISIONAL, reason,
                _audit_payload_from_record(existing_record), stamp, detail=detail)
            return bool(deleted or audited)
        payload = _minimal_audit_payload(
            revision, state.get("timing", {}).get("date"),
            state.get("timing", {}).get("week"))
        return bool(_append_grade_audit(
            db, key, GRADE_STATUS_PROVISIONAL, reason, payload, stamp,
            detail=detail))
    if status == "pending":
        if state.get("completionBlocked") and existing_record is not None:
            deleted = _delete_grade_record(db, key)
            reason = (state.get("reason")
                      or "FINAL_COMPLETION_BLOCKED")
            pending_detail = {
                **detail,
                "resultState": state.get("resultState"),
                "gradeAvailability": state.get("gradeAvailability"),
                "gradeStatus": state.get("gradeStatus"),
                "completionPendingOnly": True,
            }
            audited = _append_grade_audit(
                db, key, GRADE_STATUS_REMOVED_UNKNOWN, reason,
                _audit_payload_from_record(existing_record), stamp,
                detail=pending_detail)
            return bool(deleted or audited)
        return False
    if status == "pending_evidence":
        detail = {
            **detail,
            "resultState": state.get("resultState"),
            "gradeAvailability": state.get("gradeAvailability"),
            "gradeStatus": state.get("gradeStatus"),
            "scoringEvidenceStatus": state.get("scoringEvidenceStatus"),
            "scoringEvidenceReason": state.get("scoringEvidenceReason"),
            "evidenceReason": state.get("reason"),
            "pendingEvidenceOnly": True,
        }
        reason = state.get("reason") or "UNKNOWN_INCOMPLETE"
        if existing_record is not None:
            deleted = _delete_grade_record(db, key)
            audited = _append_grade_audit(
                db, key, GRADE_STATUS_REMOVED_UNKNOWN, reason,
                _audit_payload_from_record(existing_record), stamp, detail=detail)
            return bool(deleted or audited)
        return False
    if status == "unavailable":
        deleted = False
        if existing_record is not None:
            deleted = _delete_grade_record(db, key)
        history = state.get("history")
        payload = (_audit_payload_from_record(history) if history is not None
                   else _minimal_audit_payload(
                       revision, state.get("timing", {}).get("date"),
                       state.get("timing", {}).get("week")))
        missing = (state.get("reason") in {
            DISTRIBUTION_EVIDENCE_MISSING, CORRECTION_EVIDENCE_MISSING})
        if state.get("completionBlocked"):
            base_status = (
                GRADE_STATUS_INVALIDATED_COMPLETION
                if existing_record is not None or history is not None
                else GRADE_STATUS_UNAVAILABLE_COMPLETION)
        else:
            base_status = (GRADE_STATUS_INVALIDATED_MISSING if existing_record is not None
                           or history is not None else GRADE_STATUS_UNAVAILABLE_MISSING)
            if not missing:
                base_status = (GRADE_STATUS_INVALIDATED_CORRUPT
                               if existing_record is not None or history is not None
                               else GRADE_STATUS_UNAVAILABLE_CORRUPT)
        audit_detail = {
            "message": state.get("message"),
            "correction": bool(state.get("correction")),
            "actualFpts": state.get("actualFpts"),
            "distributionReason": state.get("reason"),
            **detail,
        }
        audited = _append_grade_audit(db, key, base_status, state.get("reason"), payload,
                                      stamp, detail=audit_detail)
        return bool(deleted or audited)
    return False


def _grade_and_persist_revision(db, revision, thresholds, *, existing_record=None,
                                game_resolver=None, persist=False, now=None,
                                as_of=None, appearance_resolver=None):
    state = _grade_revision_state(
        db, revision, thresholds, existing_record=existing_record,
        game_resolver=game_resolver, as_of=as_of,
        appearance_resolver=appearance_resolver)
    if persist:
        detail = _grade_state_detail(state)
        _persist_revision_state(
            db, revision, state, existing_record, now=now, detail=detail)
    return state


def _scan_snapshots(db, league, roster=None, min_lead_hours=0.0, game_resolver=None,
                    as_of=None):
    """Return latest pre-tip candidates per model/scoring plus exclusion counts.

    Candidates come from retained snapshots plus compact persisted inputs, so
    direct evaluation still works after snapshots expire. Revisions are
    deduplicated by model/scoring/player-game after applying the requested
    minimum lead cutoff.
    """
    candidates, counts, _ = _scan_revisions(
        db, league, roster, min_lead_hours, game_resolver=game_resolver,
        as_of=as_of)
    return candidates, counts


def _persist_snapshot_inputs(db, league, roster=None, *, now=None, stats=None,
                             publication_cutoff=None):
    """Persist compact pre-tip evaluation inputs before snapshots expire.

    Existing immutable input revisions are never rewritten (even after their
    draws expire or the original snapshot is re-read). Compact distribution
    evidence is written from exact snapshot draws whenever available so it can
    also repair missing/corrupt evidence while a snapshot is still retained.
    D12 excludes revisions first published at/after tipoff (or after the
    evaluation availability cutoff) from compact pretip input persistence.
    """
    stamp = (now or utc()).isoformat()
    written = 0
    input_columns = {row[1] for row in db.execute("PRAGMA table_info(scorecard_inputs)")}
    has_threshold_stats = "threshold_stats" in input_columns
    has_calibration_metadata = "calibration_metadata" in input_columns
    for revision in _snapshot_revisions(db, league, roster):
        availability_reason = _publication_availability_exclusion(
            revision, publication_cutoff)
        if availability_reason:
            if stats is not None:
                stats["snapshotInputsAvailabilityExcluded"] = stats.get(
                    "snapshotInputsAvailabilityExcluded", 0) + 1
                by_reason = stats.setdefault(
                    "snapshotInputsAvailabilityExcludedByReason", {})
                by_reason[availability_reason] = by_reason.get(
                    availability_reason, 0) + 1
            continue
        basis = revision.get("forecastBasis")
        if not basis:
            continue
        raw_draws = revision.get("draws")
        if basis == "assumes_playing":
            if not raw_draws:
                continue
            draws = np.asarray(raw_draws, dtype=float)
            if not len(draws):
                continue
            quantiles = _quantiles(np.sort(draws), revision.get("projectedFpts"))
            try:
                evidence_info = _store_distribution_evidence(
                    db, revision, draws, now=now)
            except ValueError:
                evidence_info = None
            if stats is not None and evidence_info and evidence_info["changed"]:
                stats["evidenceWritten"] = stats.get("evidenceWritten", 0) + 1
                if evidence_info["repaired"]:
                    stats["evidenceRepaired"] = stats.get("evidenceRepaired", 0) + 1
        else:
            # Keep excluded status revisions (for example official_status_zero)
            # with their issue time so later selection cannot fall back to an
            # older played-game forecast after the snapshot expires.
            draws = np.asarray(raw_draws if raw_draws else [], dtype=float)
            quantiles = (_quantiles(np.sort(draws), revision.get("projectedFpts"))
                         if len(draws) else [])
        saved_tipoff = revision.get("savedTipoff", revision["tipoff"])
        saved_lead = _lead_hours(saved_tipoff, revision["issuedAt"])
        if saved_lead is None:
            saved_lead = revision.get("leadHours")
        if saved_lead is None:
            saved_lead = 0.0
        compact_thresholds = _compact_threshold_evidence(revision)
        threshold_json = (json.dumps(compact_thresholds, separators=(",", ":"),
                                     allow_nan=False)
                          if compact_thresholds is not None else None)
        calibration_metadata = json.dumps({
            "calibrationVersion": revision.get("calibrationVersion"),
            "leadBucket": revision.get("leadBucket"),
            "leadHoursField": revision.get("leadHoursField"),
            "calibrationSampleSizes": revision.get("calibrationSampleSizes"),
            "calibrationFallbackStatus": revision.get("calibrationFallbackStatus"),
            "calibrationFallbackReason": revision.get("calibrationFallbackReason"),
            "originTimingStatus": revision.get("originTimingStatus"),
            "savedTipoff": revision.get("savedTipoff", saved_tipoff),
            "savedDate": revision.get("savedDate", revision.get("date")),
            "savedWeek": revision.get("savedWeek", revision.get("week")),
            "savedWeekAssignmentSource": revision.get("weekAssignmentSource"),
            "savedWeekAssignmentVerified": bool(
                revision.get("weekAssignmentVerified", False)),
            "publicationAvailability": revision.get("publicationAvailability"),
        }, ensure_ascii=False, separators=(",", ":"))
        insert_columns = [
            "league", "roster", "player", "game", "date", "week",
            "scoring_version", "model_version", "forecast_id", "issued_at",
            "tipoff", "lead_hours", "forecast_basis", "scoring_weights",
            "quantiles", "draws",
        ]
        values = [
            league, revision["roster"], revision["player"], revision["game"],
            revision.get("savedDate", revision.get("date")),
            revision.get("savedWeek", revision.get("week")),
            revision["scoringVersion"], revision["modelVersion"],
            revision.get("forecastId"), revision["issuedAt"],
            saved_tipoff, saved_lead, basis,
            json.dumps(revision["scoringWeights"]), json.dumps(quantiles),
            pack([float(value) for value in draws]),
        ]
        if has_threshold_stats:
            insert_columns.append("threshold_stats")
            values.append(threshold_json)
        if has_calibration_metadata:
            insert_columns.append("calibration_metadata")
            values.append(calibration_metadata)
        insert_columns.append("recorded_at")
        values.append(stamp)
        insert_sql = (
            f"INSERT INTO scorecard_inputs ({','.join(insert_columns)}) "
            f"VALUES ({','.join('?' for _ in insert_columns)}) "
            "ON CONFLICT(league,roster,player,game,scoring_version,model_version,issued_at) "
            "DO NOTHING")
        if has_threshold_stats or has_calibration_metadata:
            updates = []
            conditions = []
            if has_threshold_stats:
                updates.append(
                    "threshold_stats=CASE WHEN scorecard_inputs.draws_expired_at IS NOT NULL "
                    "THEN COALESCE(scorecard_inputs.threshold_stats, excluded.threshold_stats) "
                    "ELSE COALESCE(excluded.threshold_stats, scorecard_inputs.threshold_stats) END")
                conditions.append(
                    "(excluded.threshold_stats IS NOT NULL AND "
                    "(scorecard_inputs.threshold_stats IS NULL OR "
                    "(scorecard_inputs.draws_expired_at IS NULL AND "
                    "scorecard_inputs.threshold_stats IS NOT excluded.threshold_stats)))")
            if has_calibration_metadata:
                updates.append(
                    "calibration_metadata=excluded.calibration_metadata")
                conditions.append(
                    "(excluded.calibration_metadata IS NOT NULL AND "
                    "scorecard_inputs.calibration_metadata IS NOT "
                    "excluded.calibration_metadata)")
            insert_sql = insert_sql.replace(
                "DO NOTHING",
                "DO UPDATE SET " + ", ".join(updates) + " WHERE " + " OR ".join(conditions))
        cursor = db.execute(insert_sql, tuple(values))
        if cursor.rowcount:
            written += 1
    return written


def _stored_grid(db, league, scoring_version):
    try:
        columns = {row[1] for row in db.execute(
            "PRAGMA table_info(scorecard_thresholds)")}
    except sqlite3.Error:
        return None
    if not {"thresholds", "basis", "based_through"}.issubset(columns):
        return None
    cutoff_expr = "cutoff" if "cutoff" in columns else "NULL"
    incomplete_expr = "incomplete_history" if "incomplete_history" in columns else "0"
    missing_expr = "missing_evidence" if "missing_evidence" in columns else "'[]'"
    try:
        row = db.execute(
            f"""SELECT thresholds,basis,based_through,{cutoff_expr},
                       {incomplete_expr},{missing_expr}
                FROM scorecard_thresholds
                WHERE league=? AND scoring_version=?""",
            (league, scoring_version)).fetchone()
    except sqlite3.Error:
        return None
    if not row:
        return None
    missing = json.loads(row[5] or "[]")
    return {"scores": json.loads(row[0]), "basis": row[1], "basedThrough": row[2],
            "cutoff": row[3], "incompleteHistory": bool(row[4]),
            "missingEvidence": missing, "missingEvidenceCount": len(missing)}


def _known_by_cutoff(known_from, cutoff):
    """Whether an outcome timestamp was available at the grid cutoff.

    Timestamp cutoffs compare actual UTC instants; date-only cutoffs retain
    their inclusive whole-date policy using the UTC date of the timestamp.
    Unparseable values are not treated as known.
    """
    if not known_from:
        return True
    if cutoff is None:
        return True
    known_text = str(known_from).strip()
    cutoff_text = str(cutoff).strip()
    if not known_text or not cutoff_text:
        return False
    cutoff_date_only = len(cutoff_text) <= 10 and "T" not in cutoff_text
    known_date_only = len(known_text) <= 10 and "T" not in known_text
    if cutoff_date_only or known_date_only:
        known_day = utc_order.utc_date_text(known_text)
        cutoff_day = utc_order.utc_date_text(cutoff_text)
        if known_day is None or cutoff_day is None:
            return False
        return known_day <= cutoff_day
    known_dt = utc_order.parse_instant(known_text)
    cutoff_dt = utc_order.parse_instant(cutoff_text)
    if known_dt is None or cutoff_dt is None:
        return False
    return known_dt <= cutoff_dt


def _grid_evidence(db, league, scoring_version, cutoff):
    cutoff = _cutoff_identity(cutoff)
    try:
        row = db.execute("""SELECT payload FROM scorecard_grid_evidence
                            WHERE league=? AND scoring_version=? AND cutoff=?""",
                         (league, scoring_version, cutoff)).fetchone()
    except sqlite3.Error:
        return None
    if not row:
        return None
    try:
        return unpack(row[0])
    except (TypeError, ValueError, EOFError, OSError, zlib.error):
        return None


def _store_grid_evidence(db, league, scoring_version, cutoff, payload, now=None):
    cutoff = _cutoff_identity(cutoff)
    db.execute("""INSERT OR IGNORE INTO scorecard_grid_evidence
                  (league,scoring_version,cutoff,payload,recorded_at)
                  VALUES (?,?,?,?,?)""",
               (league, scoring_version, cutoff, pack(payload),
                (now or utc()).isoformat()))


def _appearance_evidence_at_cutoff(db, game, player, body, known_from, cutoff,
                                   *, resolver=None):
    """Resolve a box-score version and flag expired historical evidence.

    Uses the shared A13a :class:`revision_store.RevisionResolver`.  Returns
    ``(body, missing)``. ``body`` is the current or retained revision available
    at the cutoff. If neither is present, ``missing`` is True when the
    appearance was first known by the cutoff (so an earlier version must have
    existed but has expired) and False when it was first published after the
    cutoff (a legitimate exclusion from the grid).
    """
    from . import revision_store
    if cutoff is None:
        return body, False
    if resolver is None:
        resolver = revision_store.RevisionResolver(
            db, kinds=(revision_store.APPEARANCE,))
    cutoff_text = str(cutoff).strip()
    if len(cutoff_text) <= 10:
        # Date-only cutoff keeps inclusive whole-date semantics.
        try:
            cutoff_dt = (revision_store.parse_timestamp(cutoff_text[:10])
                         + timedelta(days=1) - timedelta(microseconds=1))
        except (TypeError, ValueError):
            return body, False
    else:
        try:
            cutoff_dt = revision_store.parse_timestamp(cutoff_text)
        except (TypeError, ValueError):
            if not _known_by_cutoff(known_from, cutoff):
                return None, False
            return body, False
    resolved = resolver.resolve(revision_store.APPEARANCE, game, player, cutoff_dt)
    if resolved["status"] == revision_store.STATUS_AVAILABLE:
        return resolved.get("bodyBytes"), False
    if resolved["status"] == revision_store.STATUS_EXPIRED:
        return None, True
    return None, False


def _appearance_at_cutoff(db, game, player, body, known_from, cutoff):
    """Resolve the box-score version available for a game at ``cutoff``.

    The current appearance row is used when it was already known by the
    cutoff. Otherwise the retained revision whose validity interval covers the
    cutoff is used; an appearance first published after the cutoff has no such
    version and is excluded.
    """
    resolved, _ = _appearance_evidence_at_cutoff(
        db, game, player, body, known_from, cutoff)
    return resolved


def _grid_for(db, league, scoring_version, weights, cutoff, *, persist, now,
              store_evidence=False):
    """Return the frozen league-scaled score grid for a scoring version.

    ``cutoff`` is the evaluation-period start (normally the earliest pre-tip
    forecast issue timestamp). Only appearances strictly earlier than that
    cutoff date and already known by the cutoff timestamp may choose the grid.
    Each appearance is resolved to the box-score revision available at the
    cutoff, so later corrections do not rewrite the reconstructed grid.
    Cutoff-specific score evidence is retained for unfrozen grids; if an
    appearance known by the cutoff has lost its historical version, the grid
    reports ``incompleteHistory`` and lists the missing evidence instead of
    silently treating it as absent history.
    """
    stored = _stored_grid(db, league, scoring_version)
    if stored is not None:
        return stored
    cutoff_text = _cutoff_identity(cutoff) if cutoff is not None else None
    cutoff_day = utc_order.utc_date_text(cutoff_text) if cutoff_text else None
    evidence = (_grid_evidence(db, league, scoring_version, cutoff_text)
                if cutoff_text is not None else None)
    missing = []
    if evidence is not None:
        scores = [float(value) for value in (evidence.get("scores") or [])]
        based_through = evidence.get("basedThrough")
        missing = list(evidence.get("missingEvidence") or [])
    else:
        scores = []
        dates = []
        if cutoff_day:
            grid_as_of = None
            if cutoff_text:
                try:
                    if len(str(cutoff_text).strip()) <= 10:
                        grid_as_of = final_resolution.parse_finalization_cutoff(
                            str(cutoff_text).strip()[:10]
                            + "T23:59:59.999999+00:00", "cutoff")
                    else:
                        grid_as_of = final_resolution.parse_finalization_cutoff(
                            cutoff_text, "cutoff")
                except ValueError:
                    grid_as_of = None
            appearance_resolver = _new_appearance_resolver(db)
            try:
                appearance_rows = db.execute(
                    "SELECT game,player,date,body,known_from FROM appearances WHERE date<? ORDER BY date",
                    (cutoff_day,)).fetchall()
            except sqlite3.Error:
                try:
                    appearance_rows = [
                        (game, player, day, body, "")
                        for game, player, day, body in db.execute(
                            "SELECT game,player,date,body FROM appearances WHERE date<? ORDER BY date",
                            (cutoff_day,))]
                except sqlite3.Error:
                    appearance_rows = []
            for game, player, day, body, known_from in appearance_rows:
                if grid_as_of is None:
                    resolved, absent = _appearance_evidence_at_cutoff(
                        db, game, player, body, known_from, cutoff,
                        resolver=appearance_resolver)
                    if absent:
                        missing.append({"game": game, "player": player,
                                        "date": day})
                        continue
                    if resolved is None:
                        continue
                    try:
                        row = unpack(resolved)
                    except (TypeError, ValueError, EOFError, OSError,
                            zlib.error):
                        continue
                    if not isinstance(row, dict):
                        continue
                    if final_resolution.final_completion_at(
                            db, str(game), str(player), cutoff).get(
                                "blocksScoring"):
                        continue
                    classification = grading_evidence.classify(
                        row, scoring_weights=weights, source="appearance",
                        known_from=known_from or None)
                else:
                    selection = final_resolution.resolve_grading_evidence_at(
                        db, game_ids=[str(game)], player_id=str(player),
                        as_of=grid_as_of, scoring_weights=weights,
                        appearance_resolver=appearance_resolver)
                    appearance = selection.get("appearance") or {}
                    if (appearance.get("expired")
                            or appearance.get("resolutionStatus") == "expired"):
                        missing.append({"game": game, "player": player,
                                        "date": day})
                        continue
                    if not appearance.get("present"):
                        continue
                    if not selection.get("gradingAllowed"):
                        continue
                    classification = selection.get("classification")
                if (isinstance(classification, dict)
                        and grading_evidence.is_authoritative_played(
                            classification)):
                    scores.append(float(
                        classification["scoring"]["authoritativeFpts"]))
                    dates.append(day)
        missing.sort(key=lambda item: (str(item.get("date") or ""),
                                       str(item.get("game")), str(item.get("player"))))
        based_through = max(dates) if dates else None
        if (not missing and cutoff_text is not None
                and (persist or store_evidence)):
            _store_grid_evidence(
                db, league, scoring_version, cutoff_text,
                {"scores": [float(value) for value in scores],
                 "basedThrough": based_through, "missingEvidence": []}, now)
    if missing:
        thresholds = (score_thresholds(scores, GRID_QUANTILES) if scores
                      else list(FALLBACK_THRESHOLDS))
        basis = "incomplete_history"
    elif scores:
        thresholds = score_thresholds(scores, GRID_QUANTILES)
        basis = "historical_quantiles"
    else:
        thresholds = list(FALLBACK_THRESHOLDS)
        basis = "fallback_no_earlier_scores"
    thresholds = [float(value) for value in thresholds]
    meta = {"scores": thresholds, "basis": basis, "basedThrough": based_through,
            "cutoff": cutoff_text, "incompleteHistory": bool(missing),
            "missingEvidence": missing, "missingEvidenceCount": len(missing)}
    if persist:
        db.execute("""INSERT OR IGNORE INTO scorecard_thresholds
                      (league,scoring_version,thresholds,basis,based_through,cutoff,
                       incomplete_history,missing_evidence,created_at)
                      VALUES (?,?,?,?,?,?,?,?,?)""",
                   (league, scoring_version, json.dumps(thresholds), basis, based_through,
                    cutoff_text, int(bool(missing)), json.dumps(missing),
                    (now or utc()).isoformat()))
    return meta


def _unfrozen_grid_contexts(db, frozen):
    """Return ``(league, scoring, cutoff) -> weights`` for unfrozen grids.

    Every retained forecast issue time is a possible threshold-grid cutoff when
    a lead-time cutoff selects a subset of revisions. Collecting all of them
    lets pruning preserve cutoff-specific evidence before versions expire.
    """
    contexts = {}
    for league, scoring, issued, weights_json in db.execute(
            """SELECT league,scoring_version,issued_at,scoring_weights
               FROM scorecard_inputs WHERE forecast_basis='assumes_playing'"""):
        if not issued or (league, scoring) in frozen:
            continue
        try:
            weights = json.loads(weights_json or "{}")
        except (TypeError, ValueError):
            weights = {}
        cutoff = _cutoff_identity(issued)
        key = (league, scoring, cutoff)
        if key not in contexts or (not contexts[key] and weights):
            contexts[key] = weights
    for league, roster, snapshot_issued, body in db.execute(
            "SELECT league,roster,issued,body FROM snapshots"):
        try:
            snapshot = unpack(body)
        except (TypeError, ValueError, EOFError, OSError, zlib.error):
            continue
        scoring = snapshot.get("scoringVersion")
        if not scoring or (league, scoring) in frozen:
            continue
        weights = snapshot.get("scoringWeights") or {}
        for games in (snapshot.get("forecasts") or {}).values():
            for game in games or []:
                if (not isinstance(game, dict)
                        or game.get("forecastBasis") != "assumes_playing"):
                    continue
                issued = (game.get("issuedAt") or snapshot.get("issuedAt")
                          or snapshot_issued)
                lead = _lead_hours(game.get("tipoff"), issued)
                if lead is None or lead <= 0:
                    continue
                cutoff = _cutoff_identity(issued)
                key = (league, scoring, cutoff)
                if key not in contexts or (not contexts[key] and weights):
                    contexts[key] = weights
    return contexts


def preserve_grid_evidence(db, *, now=None):
    """Store cutoff-specific evidence for unfrozen threshold grids.

    Task 7 retention hook: call this before deleting box-score revisions with
    a custom maintenance path. ``prune_appearance_revisions`` calls it itself;
    frozen ``scorecard_thresholds`` rows, ``scorecard_grid_evidence`` and
    ``appearance_coverage`` must be retained so grids can be reconstructed or
    incomplete history can be reported after revisions expire.
    """
    frozen = {(league, scoring) for league, scoring in db.execute(
        "SELECT league,scoring_version FROM scorecard_thresholds")}
    contexts = _unfrozen_grid_contexts(db, frozen)
    for (league, scoring, cutoff), weights in contexts.items():
        _grid_for(db, league, scoring, weights, cutoff, persist=False, now=now,
                  store_evidence=True)
    return len(contexts)


def _effective_cutoff_instant(cutoff):
    """Cutoff instant matching date-only inclusive-end grid resolution."""
    if cutoff is None:
        return None
    text = str(cutoff).strip()
    if not text:
        return None
    if len(text) <= 10:
        parsed = utc_order.parse_instant(text[:10])
        if parsed is None:
            return None
        return parsed + timedelta(days=1) - timedelta(microseconds=1)
    return utc_order.parse_instant(text)


def _record_appearance_conflict_once(db, game, player, known_from, existing,
                                    incoming):
    """Record an explicit equivalent-timestamp appearance conflict once."""
    try:
        columns = {row[1] for row in db.execute(
            "PRAGMA table_info(source_revision_conflicts)")}
    except sqlite3.Error:
        return False
    if not columns:
        return False
    resolution = "equivalent_timestamp_payload_conflict_retained"
    try:
        found = db.execute(
            """SELECT 1 FROM source_revision_conflicts
               WHERE kind='appearance' AND game=? AND subject=?
                 AND known_from=? AND resolution=?""",
            (str(game), str(player), str(known_from), resolution)).fetchone()
        if found:
            return False
        from . import revision_store
        revision_store._record_conflict(
            db, kind="appearance", game=game, subject=player,
            known_from=known_from, existing_body=existing,
            incoming_body=incoming, existing_source="legacy_appearance_revision",
            incoming_source="legacy_appearance_revision",
            resolution=resolution,
            detail=("equivalent canonical UTC timestamps have differing "
                    "appearance payloads; both retained"))
        return True
    except sqlite3.Error:
        return False


def prune_appearance_revisions(db, *, report=None):
    """Prune old box-score revisions while retaining unfrozen grid evidence.

    The refresh rule removes revisions whose exclusive validity end is at or
    before the earliest needed retained cutoff (the oldest retained snapshot
    instant, plus any earlier pending-decision reference), comparing actual
    canonical UTC instants rather than raw SQL text. Before deleting,
    cutoff-specific score evidence is materialized for every unfrozen grid
    cutoff that may still be queried, so an unfrozen grid can be reconstructed
    (or explicitly report incomplete history) after its historical box-score
    versions expire. Revisions still needed by an unfrozen cutoff whose evidence
    could not be materialized stay protected to limit further loss. Frozen grids
    and clean cutoff evidence are already persisted, so their historical
    versions can drop.

    Unparseable/unknown timestamps and equivalent-instant conflicting payloads
    are retained with explicit warnings (conflicts also receive conflict-audit
    rows when supported).  Returns the integer number of deleted revisions for
    backwards compatibility; pass ``report={}`` (or use
    :func:`prune_appearance_revisions_with_report`) for structured warnings.
    """
    from . import revision_store

    result = {
        "deleted": 0, "protected": 0, "warnings": [],
        "earliestNeededCutoff": None, "snapshotCount": 0,
        "invalidTimestampRowsRetained": 0, "candidateRows": 0,
        "conflictingRowsRetained": 0, "expiredRows": 0,
    }
    snapshot_rows = None
    try:
        snapshot_rows = list(db.execute(
            "SELECT league,roster,issued FROM snapshots"))
    except sqlite3.Error:
        snapshot_rows = None
    if not snapshot_rows:
        if report is not None:
            report.update(result)
        return 0

    from . import retention
    inventory = retention.snapshot_timestamp_inventory(db)
    if inventory["invalid"]:
        result["warnings"].extend(inventory["warnings"])
        result["warnings"].append(
            "appearance revision pruning skipped because retained snapshots "
            "have unparseable issued timestamps; no revisions deleted")
        result["snapshotCount"] = len(snapshot_rows)
        if report is not None:
            report.update(result)
        for warning in result["warnings"]:
            warnings_module.warn(warning, stacklevel=2)
        return 0
    earliest_snapshot = inventory["earliest"]
    result["snapshotCount"] = len(snapshot_rows)
    protection = retention.pending_decision_protections(db)
    protected_instants = [earliest_snapshot]
    for key in ("snapshotRefs", "inputRefs", "playerIssuedKeys",
                "revisionKeys"):
        for item in protection.get(key) or ():
            if not item:
                continue
            value = item[-1]
            if isinstance(value, datetime):
                protected_instants.append(value.astimezone(timezone.utc))
            elif isinstance(value, str):
                parsed = utc_order.parse_instant(value)
                if parsed is not None:
                    protected_instants.append(parsed)
    earliest_needed = min(protected_instants)
    result["earliestNeededCutoff"] = earliest_needed.isoformat()

    try:
        raw_rows = list(db.execute(
            """SELECT game,player,date,known_from,known_until,body
               FROM appearance_revisions"""))
    except sqlite3.Error:
        raw_rows = []
    parsed_rows = []
    for game, player, day, known_from, known_until, body in raw_rows:
        raw_from = "" if known_from is None else str(known_from)
        from_text = raw_from.strip()
        if not from_text:
            valid_from = None
            from_blank = True
            from_invalid = False
        else:
            valid_from = utc_order.parse_instant(from_text)
            from_blank = False
            from_invalid = valid_from is None
        valid_until = utc_order.parse_instant(known_until)
        row = {
            "game": str(game), "player": str(player), "date": day,
            "known_from": raw_from, "known_from_stripped": from_text,
            "known_until": known_until, "body": body,
            "valid_from": valid_from, "valid_from_blank": from_blank,
            "valid_from_invalid": from_invalid, "valid_until": valid_until,
            "candidate": False,
        }
        if from_invalid:
            result["invalidTimestampRowsRetained"] += 1
            result["warnings"].append(
                f"appearance revision {game}/{player} has unparseable "
                f"known_from {known_from!r}; retained until resolved")
        if valid_until is None:
            result["invalidTimestampRowsRetained"] += 1
            result["warnings"].append(
                f"appearance revision {game}/{player} known_from={known_from!r} "
                f"has unparseable/blank known_until {known_until!r}; retained "
                "until resolved")
        elif (not from_invalid and valid_until <= earliest_needed):
            row["candidate"] = True
        parsed_rows.append(row)
    candidates = [row for row in parsed_rows if row["candidate"]]
    result["candidateRows"] = len(candidates)
    if not candidates:
        if report is not None:
            report.update(result)
        for warning in result["warnings"]:
            warnings_module.warn(warning, stacklevel=2)
        return 0

    # Equivalent canonical start timestamps with differing payloads are legacy
    # conflicts: preserve all rows and record explicit conflict audit.
    start_groups = defaultdict(list)
    for row in parsed_rows:
        if row["valid_from_invalid"]:
            continue
        start_key = (row["game"], row["player"],
                     row["valid_from"].isoformat()
                     if row["valid_from"] is not None else "")
        start_groups[start_key].append(row)
    conflict_keys = set()
    for (_game, _player, canonical_start), group in start_groups.items():
        if len(group) < 2:
            continue
        try:
            digests = {revision_store.body_digest(item["body"])
                       for item in group}
        except Exception:
            digests = {bytes(item["body"]) for item in group}
        if len(digests) <= 1:
            continue
        ordered = sorted(group, key=lambda item: item["known_from"])
        for item in ordered:
            conflict_keys.add((item["game"], item["player"],
                               item["known_from"]))
        result["conflictingRowsRetained"] += len(ordered)
        result["warnings"].append(
            f"appearance revisions {ordered[0]['game']}/"
            f"{ordered[0]['player']} at canonical start {canonical_start!r} "
            "have differing payloads; retained all conflicting legacy rows")
        for extra in ordered[1:]:
            _record_appearance_conflict_once(
                db, ordered[0]["game"], ordered[0]["player"],
                canonical_start, ordered[0]["body"], extra["body"])

    frozen = {(league, scoring) for league, scoring in db.execute(
        "SELECT league,scoring_version FROM scorecard_thresholds")}
    db.execute("SAVEPOINT c22_prune_appearance")
    try:
        preserve_grid_evidence(db)
        cutoffs = _unfrozen_grid_contexts(db, frozen)
        # Clean unfrozen grids now have cutoff-specific evidence and no longer
        # need their historical revisions; protect only cutoffs still missing
        # evidence. Compare actual parsed cutoffs and UTC cutoff dates.
        missing_cutoffs = []
        protect_all = False
        for (league, scoring, cutoff) in cutoffs:
            if _grid_evidence(db, league, scoring, cutoff) is not None:
                continue
            cutoff_dt = _effective_cutoff_instant(cutoff)
            cutoff_day = utc_order.utc_date_text(cutoff)
            if cutoff_dt is None or cutoff_day is None:
                protect_all = True
                result["warnings"].append(
                    f"unfrozen grid cutoff {cutoff!r} for {league}/{scoring} "
                    "has an unparseable timestamp; appearance revisions retained")
                continue
            missing_cutoffs.append((cutoff_dt, cutoff_day))
        protected_keys = set(conflict_keys)
        for row in candidates:
            key = (row["game"], row["player"], row["known_from"])
            if key in protected_keys:
                continue
            day = None
            if row["date"] is not None and str(row["date"]).strip():
                day = str(row["date"]).strip()[:10]
            if protect_all:
                protected_keys.add(key)
                continue
            for cutoff_dt, cutoff_day in missing_cutoffs:
                if day is None or day >= cutoff_day:
                    continue
                if (row["valid_from"] is not None
                        and row["valid_from"] > cutoff_dt):
                    continue
                if row["valid_until"] is None or cutoff_dt >= row["valid_until"]:
                    continue
                protected_keys.add(key)
                break
        to_delete = [
            row for row in candidates
            if (row["game"], row["player"], row["known_from"])
            not in protected_keys
        ]
        result["protected"] = len(candidates) - len(to_delete)
        if to_delete:
            expired = [{
                "game": row["game"], "subject": row["player"],
                "player": row["player"], "date": row["date"],
                "known_from": row["known_from"],
                "known_until": row["known_until"], "body": row["body"],
                "reason": "opt_in_prune_before_oldest_retained_snapshot",
            } for row in to_delete]
            revision_store.record_expired_revisions(
                db, revision_store.APPEARANCE, expired,
                reason="opt_in_prune_before_oldest_retained_snapshot")
            db.executemany(
                """DELETE FROM appearance_revisions
                   WHERE game=? AND player=? AND known_from=?""",
                [(row["game"], row["player"], row["known_from"])
                 for row in to_delete])
        db.execute("RELEASE SAVEPOINT c22_prune_appearance")
    except Exception:
        db.execute("ROLLBACK TO SAVEPOINT c22_prune_appearance")
        db.execute("RELEASE SAVEPOINT c22_prune_appearance")
        raise
    result["deleted"] = len(to_delete)
    result["expiredRows"] = len(to_delete)
    if report is not None:
        report.update(result)
    for warning in result["warnings"]:
        warnings_module.warn(warning, stacklevel=2)
    return len(to_delete)


def prune_appearance_revisions_with_report(db):
    """Return structured deletion/warning report for appearance pruning."""
    report = {}
    prune_appearance_revisions(db, report=report)
    return report


def update_scorecard(db, league, roster=None, *, now=None, as_of=None,
                     game_resolver=None, availability_cutoff=None):
    """Persist compact inputs/evidence, then regrade every pre-tip revision.

    Pending inputs stay in ``scorecard_inputs`` until their final appears, even
    after the source snapshots have expired. Threshold grids are frozen at the
    earliest pre-tip forecast origin for each scoring version. Compact exact
    histograms are stored before draws expire so verified final corrections
    regrade exactly; missing/corrupt evidence invalidates stale current metrics
    while retaining the prior grade in the append-only audit history. A
    verified non-appearance removes saved grades while keeping inputs/evidence
    for a later played correction. ``game_resolver`` is the Task 5 canonical
    date/week seam.

    C09: ``as_of`` (or the existing ``now`` seam) is the evidence cutoff for
    appearance revision and B02 final-completion selection; wall-clock
    execution time is recorded separately in record/audit ``recorded_at`` and
    the returned metadata. Completion-blocked revisions never grade and retain
    prior grade history in audit when a current grade is invalidated.
    """
    from .retention import ensure_schema
    ensure_schema(db)
    cutoff_dt, execution_dt, clock_source = _evaluation_cutoff(
        as_of=as_of, now=now)
    cutoff_iso = cutoff_dt.isoformat()
    selected_availability_cutoff = (
        cutoff_iso if availability_cutoff is None else availability_cutoff)
    stamp = execution_dt.isoformat()
    evidence_stats = {"evidenceWritten": 0, "evidenceRepaired": 0}
    _persist_snapshot_inputs(
        db, league, roster=roster, now=execution_dt, stats=evidence_stats,
        publication_cutoff=selected_availability_cutoff)
    raw_inputs = _input_revisions(db, league, roster)
    inputs = []
    availability_excluded = []
    availability_excluded_reasons = defaultdict(int)
    for revision in raw_inputs:
        reason = _publication_availability_exclusion(
            revision, selected_availability_cutoff)
        if reason:
            availability_excluded_reasons[reason] += 1
            availability_excluded.append({
                "league": league,
                "roster": str(revision.get("roster")),
                "player": str(revision.get("player")),
                "game": str(revision.get("game")),
                "scoringVersion": revision.get("scoringVersion"),
                "modelVersion": revision.get("modelVersion"),
                "forecastId": revision.get("forecastId"),
                "issuedAt": revision.get("issuedAt"),
                "tipoff": revision.get("tipoff"),
                "reason": reason, **(_publication_detail(revision) or {}),
            })
            continue
        inputs.append(revision)
    by_scoring = defaultdict(list)
    for revision in inputs:
        if revision.get("forecastBasis") != "assumes_playing":
            continue
        by_scoring[revision["scoringVersion"]].append(revision)
    thresholds_by_scoring = {}
    for scoring_version, group in sorted(by_scoring.items()):
        weights = next((row.get("scoringWeights") for row in group
                        if row.get("scoringWeights")), {})
        cutoff = min((row["issuedAt"] for row in group), key=_issued_key)
        grid = _grid_for(db, league, scoring_version, weights, cutoff,
                         persist=True, now=execution_dt)
        thresholds_by_scoring[scoring_version] = grid["scores"]

    # Store compact empirical FPTS evidence while full draws are retained so
    # later corrections can always be regraded exactly after expiry.
    for revision in inputs:
        if revision.get("forecastBasis") != "assumes_playing":
            continue
        if revision.get("draws"):
            try:
                info = _store_distribution_evidence(
                    db, revision, revision["draws"], now=execution_dt)
            except ValueError:
                info = None
            if info and info["changed"]:
                evidence_stats["evidenceWritten"] += 1
                if info["repaired"]:
                    evidence_stats["evidenceRepaired"] += 1
        elif revision.get("drawsExpired") or not revision.get("draws"):
            # While a snapshot is still retained, recover missing/corrupt
            # compact evidence from its exact raw draws without extending the
            # expired compact input's draw blob.
            snapshot_draws = _snapshot_draws_for_revision(db, revision)
            if snapshot_draws is not None:
                try:
                    info = _store_distribution_evidence(
                        db, revision, snapshot_draws, now=execution_dt)
                except ValueError:
                    info = None
                if info and info["changed"]:
                    evidence_stats["evidenceWritten"] += 1
                    if info["repaired"]:
                        evidence_stats["evidenceRepaired"] += 1

    written = 0
    records_updated = 0
    records_unchanged = 0
    records_removed = 0
    records_removed_provisional = 0
    records_removed_unknown = 0
    records_invalidated = 0
    histogram_evaluated = 0
    expired_draws = 0
    unavailable_reasons = defaultdict(int)
    unavailable_revisions = []
    provisional_reasons = defaultdict(int)
    provisional_revisions = []
    pending_evidence_reasons = defaultdict(int)
    pending_evidence_revisions = []
    pending_completion_reasons = defaultdict(int)
    pending_completion_revisions = []
    completion_blocked_reasons = defaultdict(int)
    completion_blocked_revisions = []
    appearance_resolver = _new_appearance_resolver(db)
    for revision in sorted(inputs, key=lambda row: (
            _issued_key(row.get("issuedAt")),
            str(row.get("issuedAt") or ""), str(row.get("roster") or ""),
            str(row.get("player") or ""), str(row.get("game") or ""),
            str(row.get("modelVersion") or ""), str(row.get("scoringVersion") or ""))):
        if revision.get("forecastBasis") != "assumes_playing":
            continue
        existing = _fetch_grade_record_for_revision(db, revision)
        thresholds = thresholds_by_scoring.get(revision["scoringVersion"])
        state = _grade_revision_state(
            db, revision, thresholds, existing_record=existing,
            game_resolver=game_resolver, as_of=cutoff_iso,
            appearance_resolver=appearance_resolver)
        detail = _grade_state_detail(state)
        changed = _persist_revision_state(
            db, revision, state, existing, now=execution_dt, detail=detail)

        def _completion_entry():
            fields = _completion_outcome_fields(state)
            return {
                "league": league, "roster": str(revision["roster"]),
                "player": str(revision["player"]), "game": str(revision["game"]),
                "date": state.get("date", revision.get("date")),
                "week": state.get("week", revision.get("week")),
                "scoringVersion": revision["scoringVersion"],
                "modelVersion": revision["modelVersion"],
                "forecastId": revision.get("forecastId"),
                "issuedAt": revision["issuedAt"],
                "tipoff": revision.get("tipoff"),
                "leadHours": (round(float(revision["leadHours"]), 4)
                              if revision.get("leadHours") is not None else None),
                "reason": (state.get("reason")
                           or state.get("completionReason")),
                "resultState": state.get("resultState"),
                "gradeAvailability": state.get("gradeAvailability"),
                "gradeStatus": state.get("gradeStatus"),
                "historicalGrade": _history_summary(state.get("history")),
                "historicalGradeAvailable": state.get("history") is not None,
                "evidence": state.get("evidence"),
                **fields,
            }

        if state.get("completionBlocked"):
            reason = (state.get("reason") or state.get("completionReason")
                      or "FINAL_COMPLETION_BLOCKED")
            completion_blocked_reasons[reason] += 1
            completion_blocked_revisions.append(_completion_entry())
            if state.get("completionBlockKind") == "pending":
                pending_completion_reasons[reason] += 1
                pending_completion_revisions.append(_completion_entry())
        status = state.get("status")
        if status == "graded":
            written += 1
            if changed:
                records_updated += 1
            else:
                records_unchanged += 1
            source = state.get("distribution", {}).get("source")
            if source == "histogram":
                histogram_evaluated += 1
            if revision.get("drawsExpired") or (not revision.get("draws")
                                                and source != "draws"):
                expired_draws += 1
        elif status == "provisional":
            reason = (state.get("scoringEvidenceReason")
                      or "DISCIPLINE_UNVERIFIED_REQUIRED")
            provisional_reasons[reason] += 1
            if changed:
                if existing is not None:
                    records_removed_provisional += 1
            provisional_revisions.append({
                "league": league, "roster": str(revision["roster"]),
                "player": str(revision["player"]), "game": str(revision["game"]),
                "date": state.get("date", revision.get("date")),
                "week": state.get("week", revision.get("week")),
                "scoringVersion": revision["scoringVersion"],
                "modelVersion": revision["modelVersion"],
                "forecastId": revision.get("forecastId"),
                "issuedAt": revision["issuedAt"], "tipoff": revision.get("tipoff"),
                "leadHours": (round(float(revision["leadHours"]), 4)
                              if revision.get("leadHours") is not None else None),
                "reason": reason,
                "resultState": state.get("resultState", "verified_played"),
                "gradeAvailability": state.get(
                    "gradeAvailability", "provisional_summary_only"),
                "gradeStatus": state.get("gradeStatus", "provisional"),
                "scoringEvidenceStatus": state.get(
                    "scoringEvidenceStatus", "provisional_unverified_discipline"),
                "provisionalFpts": state.get("provisionalFpts"),
                "computedFpts": state.get("computedFpts"),
                "authoritativeFpts": None,
                "authoritativeEligible": False,
                "provisionalSummaryEligible": True,
                "provisionalSummary": state.get("provisionalSummary"),
                "drawsExpired": bool(revision.get("drawsExpired")),
                "evidence": state.get("evidence"),
                **_completion_outcome_fields(state),
            })
        elif status == "pending":
            if state.get("completionBlocked"):
                reason = (state.get("reason")
                          or "FINAL_COMPLETION_BLOCKED")
                if changed and existing is not None:
                    records_removed_unknown += 1
                pending_completion_reasons.setdefault(reason, 0)
        elif status == "pending_evidence":
            reason = state.get("reason") or "UNKNOWN_INCOMPLETE"
            pending_evidence_reasons[reason] += 1
            if changed:
                records_removed_unknown += 1
            pending_evidence_revisions.append({
                "league": league, "roster": str(revision["roster"]),
                "player": str(revision["player"]), "game": str(revision["game"]),
                "date": state.get("date", revision.get("date")),
                "week": state.get("week", revision.get("week")),
                "scoringVersion": revision["scoringVersion"],
                "modelVersion": revision["modelVersion"],
                "forecastId": revision.get("forecastId"),
                "issuedAt": revision["issuedAt"], "tipoff": revision.get("tipoff"),
                "leadHours": (round(float(revision["leadHours"]), 4)
                              if revision.get("leadHours") is not None else None),
                "reason": reason,
                "resultState": state.get("resultState", "unknown_incomplete"),
                "gradeAvailability": state.get(
                    "gradeAvailability", "pending_unknown_incomplete"),
                "gradeStatus": state.get("gradeStatus", "pending"),
                "historicalGrade": _history_summary(state.get("history")),
                "historicalGradeAvailable": state.get("history") is not None,
                "evidence": state.get("evidence"),
                **_completion_outcome_fields(state),
            })
        elif status == "unavailable":
            reason = state.get("reason")
            unavailable_reasons[reason] += 1
            if changed:
                records_invalidated += 1
            unavailable_revisions.append({
                "league": league, "roster": str(revision["roster"]),
                "player": str(revision["player"]), "game": str(revision["game"]),
                "date": state.get("date", revision.get("date")),
                "week": state.get("week", revision.get("week")),
                "scoringVersion": revision["scoringVersion"],
                "modelVersion": revision["modelVersion"],
                "forecastId": revision.get("forecastId"),
                "issuedAt": revision["issuedAt"], "tipoff": revision.get("tipoff"),
                "leadHours": (round(float(revision["leadHours"]), 4)
                              if revision.get("leadHours") is not None else None),
                "reason": reason, "message": state.get("message"),
                "distributionReason": state.get("distributionReason"),
                "correction": bool(state.get("correction")),
                "drawsExpired": bool(revision.get("drawsExpired")),
                "historicalGrade": _history_summary(state.get("history")),
                "historicalGradeAvailable": state.get("history") is not None,
                "resultState": state.get("resultState"),
                "gradeAvailability": state.get("gradeAvailability"),
                "gradeStatus": state.get("gradeStatus"),
                "scoringEvidenceStatus": state.get("scoringEvidenceStatus"),
                "scoringEvidenceReason": state.get("scoringEvidenceReason"),
                "evidence": state.get("evidence"),
                **_completion_outcome_fields(state),
            })
        elif status in {"excluded_nonappearance", "excluded_timing"} and changed:
            records_removed += 1
    pending = 0
    for revision in inputs:
        if roster is not None and str(revision["roster"]) != str(roster):
            continue
        if revision.get("forecastBasis") != "assumes_playing":
            continue
        lookup_ids = [str(revision["game"])]
        if (revision.get("changedGameId") and revision.get("identityVerified")
                and revision.get("resolvedGameId")):
            resolved_id = str(revision["resolvedGameId"])
            if resolved_id not in lookup_ids:
                lookup_ids.insert(0, resolved_id)
        matched = False
        for lookup_id in lookup_ids:
            if db.execute("SELECT 1 FROM appearances WHERE game=? AND player=?",
                          (lookup_id, str(revision["player"]))).fetchone():
                matched = True
                break
        if not matched:
            pending += 1
    return {"written": written, "scoringVersions": sorted(by_scoring),
            "recordedAt": stamp, "pendingInputs": pending,
            "evaluationCutoff": cutoff_iso, "asOf": cutoff_iso,
            "evaluationClock": clock_source,
            "evaluationExecutedAt": execution_dt.isoformat(),
            "historicalView": bool(cutoff_dt < execution_dt),
            "readOnly": False,
            "recordsUpdated": records_updated, "recordsUnchanged": records_unchanged,
            "recordsRemoved": records_removed,
            "recordsRemovedProvisional": records_removed_provisional,
            "recordsRemovedUnknownEvidence": records_removed_unknown,
            "recordsInvalidated": records_invalidated,
            "histogramEvaluated": histogram_evaluated, "expiredDraws": expired_draws,
            "unavailableDraws": len(unavailable_revisions),
            "unavailableByReason": dict(unavailable_reasons),
            "unavailableRevisions": unavailable_revisions,
            "provisionalSummaryOnly": len(provisional_revisions),
            "provisionalByReason": dict(provisional_reasons),
            "provisionalRevisions": provisional_revisions,
            "pendingEvidence": len(pending_evidence_revisions),
            "pendingEvidenceByReason": dict(pending_evidence_reasons),
            "pendingEvidenceRevisions": pending_evidence_revisions,
            "completionBlocked": len(completion_blocked_revisions),
            "completionBlockedByReason": dict(completion_blocked_reasons),
            "completionBlockedRevisions": completion_blocked_revisions,
            "pendingCompletion": len(pending_completion_revisions),
            "pendingCompletionByReason": dict(pending_completion_reasons),
            "pendingCompletionRevisions": pending_completion_revisions,
            "availabilityExcluded": len(availability_excluded),
            "availabilityExcludedByReason": dict(sorted(
                availability_excluded_reasons.items())),
            "availabilityExcludedRevisions": availability_excluded,
            **evidence_stats}


def _record_revision(row):
    return {"roster": str(row["roster"]), "player": str(row["player"]),
            "game": str(row["game"]), "scoringVersion": row["scoring_version"],
            "modelVersion": row["model_version"], "issuedAt": row["issued_at"],
            "date": row.get("date"), "week": row.get("week"),
            "tipoff": row.get("tipoff"),
            "savedDate": row.get("savedDate", row.get("date")),
            "savedWeek": row.get("savedWeek", row.get("week")),
            "savedTipoff": row.get("savedTipoff", row.get("tipoff")),
            "leadHours": float(row["leadHours"]), "forecastBasis": "assumes_playing",
            "record": row}


def _excluded_input_revisions(db, league, roster=None, start=None, end=None,
                              model=None, scoring=None):
    """Persisted non-playing revision markers used to suppress older records."""
    query = """SELECT roster,player,game,date,week,tipoff,scoring_version,model_version,
                      issued_at,lead_hours,forecast_basis FROM scorecard_inputs
               WHERE league=? AND forecast_basis!='assumes_playing'"""
    args = [league]
    if roster is not None:
        query += " AND roster=?"
        args.append(str(roster))
    if model is not None:
        query += " AND model_version=?"
        args.append(model)
    if scoring is not None:
        query += " AND scoring_version=?"
        args.append(scoring)
    revisions = []
    cache = {}
    for values in db.execute(query, args):
        (roster_id, player, game, day, week, tipoff, scoring_version,
         model_version, issued_at, lead_hours, basis) = values
        revision = {
            "league": league, "roster": str(roster_id), "player": str(player),
            "game": str(game), "date": day, "week": week,
            "scoringVersion": scoring_version, "modelVersion": model_version,
            "issuedAt": issued_at, "tipoff": tipoff,
            "leadHours": (float(lead_hours) if lead_hours is not None else None),
            "forecastBasis": basis, "record": None,
        }
        # Resolve the latest schedule as well, so a rescheduled game suppresses
        # an older record under the same actual-tipoff lead calculation.
        _resolve_grading_revision(db, league, revision, cache=cache)
        revisions.append(revision)
    return revisions


def _threshold_unavailable_entry(candidate, existing_record):
    """Unavailable report entry for a legacy grade with a mismatched grid."""
    return {
        "league": candidate.get("league"), "roster": str(candidate["roster"]),
        "player": str(candidate["player"]), "game": str(candidate["game"]),
        "date": candidate.get("date"), "week": candidate.get("week"),
        "scoringVersion": candidate["scoringVersion"],
        "modelVersion": candidate["modelVersion"],
        "scoringWeights": candidate.get("scoringWeights"),
        "forecastId": candidate.get("forecastId"),
        "issuedAt": candidate["issuedAt"], "tipoff": candidate.get("tipoff"),
        "leadHours": (round(float(candidate["leadHours"]), 4)
                      if candidate.get("leadHours") is not None else None),
        "reason": "CORRECTION_THRESHOLD_GRID_UNAVAILABLE",
        "message": ("Frozen score thresholds do not match this legacy stored grade, "
                    "so current probabilities cannot be verified."),
        "distributionReason": None, "correction": True,
        "drawsExpired": bool(candidate.get("drawsExpired")),
        "historicalGrade": _history_summary(existing_record),
        "historicalGradeAvailable": existing_record is not None,
    }


def _candidate_record_row(candidate, thresholds):
    probabilities = _candidate_probabilities(candidate, thresholds)
    if probabilities is None:
        probabilities = candidate.get("storedProbabilities") or []
    return {
        "verifiedCompletion": candidate.get("verifiedCompletion"),
        "completionState": candidate.get("completionState"),
        "completionReason": candidate.get("completionReason"),
        "finalRevision": candidate.get("finalRevision"),
        "legacyCompletion": bool(candidate.get("legacyCompletion")),
        "failedRefetchFallback": candidate.get("failedRefetchFallback"),
        "league": candidate.get("league"),
        "roster": str(candidate["roster"]), "player": str(candidate["player"]),
        "game": str(candidate["game"]), "date": candidate.get("date"),
        "week": candidate.get("week"),
        "scoring_version": candidate["scoringVersion"],
        "model_version": candidate["modelVersion"],
        "thresholds": thresholds,
        "forecast_id": candidate.get("forecastId"),
        "issued_at": candidate["issuedAt"], "tipoff": candidate.get("tipoff"),
        "leadHours": float(candidate["leadHours"]),
        "actualFpts": candidate["actualFpts"],
        "actualMinutes": candidate.get("actualMinutes"),
        "fptsAttainmentProbabilities": candidate.get("fptsAttainmentProbabilities"),
        "minutesAttainmentProbabilities": candidate.get("minutesAttainmentProbabilities"),
        "attainmentCoverage": candidate.get("attainmentCoverage"),
        "thresholdStats": candidate.get("thresholdStats"),
        "quantiles": [float(value) for value in candidate["quantiles"]],
        "probabilities": [round(float(value), 6) for value in probabilities],
        "crps": candidate["crps"], "medianAbsError": candidate["medianAbsError"],
        "result_known_from": candidate.get("resultKnownFrom"),
        "result_hash": candidate.get("resultHash"),
        "evidence_source": candidate.get("distributionSource"),
        "distributionSource": candidate.get("distributionSource"),
        "drawsExpired": bool(candidate.get("drawsExpired")),
    }


def _group_label(scoring_version, model_version):
    return f"{scoring_version}|{model_version}"


def _public_group_stats(group_map):
    rows = []
    for key, stats in sorted(group_map.items()):
        if isinstance(key, tuple):
            scoring_version, model_version = key
        else:
            scoring_version, model_version = (str(key).split("|", 1) + [""])[:2]
        rows.append({
            "group": _group_label(scoring_version, model_version),
            "scoringVersion": scoring_version,
            "modelVersion": model_version,
            "unavailableRevisions": stats.get("count", 0),
            "unavailableByReason": dict(stats.get("reasons") or {}),
        })
    return rows


def _scan_report(valid_candidates, unavailable_entries, base_counts):
    """Build JSON-safe reporting counts from selected candidate revisions."""
    unavailable_by_reason = defaultdict(int)
    unavailable_by_model = defaultdict(int)
    unavailable_by_group = {}
    for entry in unavailable_entries:
        reason = entry.get("reason")
        scoring_version = entry.get("scoringVersion")
        model_version = entry.get("modelVersion")
        unavailable_by_reason[reason] += 1
        unavailable_by_model[model_version] += 1
        group = unavailable_by_group.setdefault(
            (scoring_version, model_version), {"count": 0, "reasons": {}})
        group["count"] += 1
        group["reasons"][reason] = group["reasons"].get(reason, 0) + 1
    expired_by_group = defaultdict(int)
    histogram_by_group = defaultdict(int)
    snapshot_by_group = defaultdict(int)
    expired_draws = 0
    histogram_evaluated = 0
    snapshot_evaluated = 0
    for candidate in valid_candidates:
        group = (candidate["scoringVersion"], candidate["modelVersion"])
        if candidate.get("drawsExpired"):
            expired_draws += 1
            expired_by_group[group] += 1
        if candidate.get("distributionSource") == "compact_histogram":
            histogram_evaluated += 1
            histogram_by_group[group] += 1
        elif candidate.get("distributionSource") == "snapshot_draws":
            snapshot_evaluated += 1
            snapshot_by_group[group] += 1
    for entry in unavailable_entries:
        if entry.get("drawsExpired"):
            expired_draws += 1
            expired_by_group[(entry.get("scoringVersion"),
                              entry.get("modelVersion"))] += 1
    expired_by_model = defaultdict(int)
    for (_, model_version), count in expired_by_group.items():
        expired_by_model[model_version] += count
    histogram_by_model = defaultdict(int)
    for (_, model_version), count in histogram_by_group.items():
        histogram_by_model[model_version] += count
    unavailable_group_public = {
        _group_label(*key): {
            "unavailableRevisions": stats.get("count", 0),
            "unavailableByReason": dict(stats.get("reasons") or {}),
        }
        for key, stats in unavailable_by_group.items()
    }
    exclusion_counts = _dedupe_exclusions({
        "unmatchedFinals": base_counts.get("unmatchedFinals", 0),
        "statusZeroExcluded": base_counts.get("statusZeroExcluded", 0),
        "nonAppearancesExcluded": base_counts.get("nonAppearancesExcluded", 0),
        "unverifiedTimingExcluded": base_counts.get("unverifiedTimingExcluded", 0),
        "pendingEvidenceExcluded": base_counts.get("pendingEvidenceExcluded", 0),
        "provisionalSummaryOnly": base_counts.get("provisionalSummaryOnly", 0),
        "expiredDraws": base_counts.get("expiredDraws", 0),
        "expiredDrawByGroup": dict(base_counts.get("expiredDrawByGroup") or {}),
        "exclusionReasons": dict(base_counts.get("exclusionReasons") or {}),
        "exclusionDetails": list(base_counts.get("exclusionDetails") or []),
    })
    unavailable_by_result_state = defaultdict(int)
    for entry in unavailable_entries:
        state = entry.get("resultState") or "unavailable"
        unavailable_by_result_state[str(state)] += 1
    grade_availability_counts = {
        "authoritative": len(valid_candidates),
        "provisional_summary_only": int(
            base_counts.get("provisionalSummaryOnly", 0)),
        "excluded_verified_nonappearance": int(
            base_counts.get("nonAppearancesExcluded", 0)),
        "pending_missing_final": int(base_counts.get("unmatchedFinals", 0)),
        "pending_unknown_incomplete": int(
            base_counts.get("pendingEvidenceExcluded", 0)),
        "unavailable_corrupt_contradictory": int(
            unavailable_by_result_state.get("corrupt_contradictory", 0)),
        "unavailable_scoring_evidence": int(sum(
            1 for entry in unavailable_entries
            if entry.get("gradeAvailability") == "unavailable_scoring_evidence")),
    }
    return {
        "unmatchedFinals": base_counts.get("unmatchedFinals", 0),
        "statusZeroExcluded": base_counts.get("statusZeroExcluded", 0),
        "nonAppearancesExcluded": base_counts.get("nonAppearancesExcluded", 0),
        "unverifiedTimingExcluded": exclusion_counts["unverifiedTimingExcluded"],
        "pendingEvidenceExcluded": int(base_counts.get("pendingEvidenceExcluded", 0)),
        "pendingEvidenceByReason": dict(
            sorted((base_counts.get("pendingEvidenceByReason") or {}).items())),
        "pendingUnknownIncompleteExcluded": int(
            base_counts.get("pendingEvidenceExcluded", 0)),
        "completionBlocked": int(base_counts.get("completionBlocked", 0)),
        "completionBlockedByReason": dict(
            sorted((base_counts.get("completionBlockedByReason") or {}).items())),
        "completionBlockedRevisions": list(
            base_counts.get("completionBlockedRevisions") or []),
        "pendingCompletionByReason": dict(
            sorted((base_counts.get("completionBlockedByReason") or {}).items())),
        "provisionalSummaryOnly": int(base_counts.get("provisionalSummaryOnly", 0)),
        "provisionalByReason": dict(
            sorted((base_counts.get("provisionalByReason") or {}).items())),
        "provisionalRevisions": list(base_counts.get("provisionalRevisions") or []),
        "gradeAvailabilityCounts": grade_availability_counts,
        "unavailableByResultState": dict(sorted(unavailable_by_result_state.items())),
        "exclusionReasons": exclusion_counts["exclusionReasons"],
        "exclusionDetails": exclusion_counts["exclusionDetails"],
        "pendingFinalsExcluded": base_counts.get("unmatchedFinals", 0),
        "expiredDrawsExcluded": base_counts.get("expiredDraws", 0),
        "expiredDraws": expired_draws,
        "expiredDrawByModel": dict(sorted(expired_by_model.items())),
        "expiredDrawModels": sorted(expired_by_model),
        "expiredDrawByGroup": {
            _group_label(*key): count for key, count in sorted(expired_by_group.items())},
        "histogramEvaluated": histogram_evaluated,
        "histogramEvaluatedByModel": dict(sorted(histogram_by_model.items())),
        "histogramEvaluatedByGroup": {
            _group_label(*key): count for key, count in sorted(histogram_by_group.items())},
        "snapshotEvaluated": snapshot_evaluated,
        "snapshotEvaluatedByGroup": {
            _group_label(*key): count for key, count in sorted(snapshot_by_group.items())},
        "unavailableDraws": len(unavailable_entries),
        "unavailableByReason": dict(sorted(unavailable_by_reason.items())),
        "unavailableByModel": dict(sorted(unavailable_by_model.items())),
        "unavailableByGroup": unavailable_group_public,
        "unavailableGroups": _public_group_stats(unavailable_by_group),
        "unavailableRevisions": list(unavailable_entries),
    }


def _stored_attainment_evidence(db, league, model=None, scoring=None):
    """Load preserved fixed-threshold evidence for compact scorecard inputs."""
    try:
        columns = {row[1] for row in db.execute("PRAGMA table_info(scorecard_inputs)")}
    except sqlite3.Error:
        return {}
    if not columns:
        return {}
    threshold_expr = "threshold_stats" if "threshold_stats" in columns else "NULL"
    draws_expr = "draws" if "draws" in columns else "NULL"
    expired_expr = "draws_expired_at" if "draws_expired_at" in columns else "NULL"
    query = f"""SELECT roster,player,game,scoring_version,model_version,issued_at,
                       {threshold_expr},{draws_expr},{expired_expr}
                FROM scorecard_inputs WHERE league=?"""
    args = [league]
    if model is not None:
        query += " AND model_version=?"
        args.append(model)
    if scoring is not None:
        query += " AND scoring_version=?"
        args.append(scoring)
    output = {}
    for (roster, player, game, scoring_version, model_version, issued_at,
         raw_thresholds, raw_draws, expired_at) in db.execute(query, args):
        stored = None
        if raw_thresholds:
            try:
                parsed = json.loads(raw_thresholds)
                if isinstance(parsed, dict):
                    stored = parsed
            except (TypeError, ValueError):
                stored = None
        draws = []
        if stored is None and raw_draws and expired_at is None:
            try:
                unpacked = unpack(raw_draws)
                if isinstance(unpacked, list):
                    draws = unpacked
            except (TypeError, ValueError, EOFError):
                draws = []
        maps = _attainment_maps({
            "scoringVersion": scoring_version, "modelVersion": model_version,
            "issuedAt": issued_at, "forecastBasis": "assumes_playing",
            "draws": draws, "thresholdStats": stored,
        }, stored_only=bool(stored))
        output[(str(roster), str(player), str(game), scoring_version,
                model_version, issued_at)] = maps
    return output


def build_provisional_summary(provisional_candidates, thresholds_by_scoring):
    """Build a separately labelled diagnostic provisional historical summary.

    Provisional unverified-discipline outcomes never enter authoritative
    models/records; their box-line scores and forecast distributions are shown
    only here with explicit provenance and ``authoritative: false``.
    """
    candidates = list(provisional_candidates or [])
    rows_by_group = defaultdict(list)
    revisions = []
    by_reason = defaultdict(int)
    by_availability = defaultdict(int)
    for candidate in candidates:
        reason = (candidate.get("scoringEvidenceReason")
                  or "DISCIPLINE_UNVERIFIED_REQUIRED")
        by_reason[reason] += 1
        availability = candidate.get("gradeAvailability") or "provisional_summary_only"
        by_availability[availability] += 1
        group = (candidate["scoringVersion"], candidate["modelVersion"])
        thresholds = thresholds_by_scoring.get(candidate["scoringVersion"])
        distribution = candidate.get("distribution") or {}
        quantiles = candidate.get("quantiles")
        row_evaluated = False
        if (thresholds is not None and quantiles is not None
                and candidate.get("crps") is not None
                and distribution.get("source") is not None):
            row = _candidate_record_row(candidate, thresholds)
            if len(row["probabilities"]) == len(thresholds):
                rows_by_group[group].append(row)
                row_evaluated = True
        revisions.append({
            "league": candidate.get("league"),
            "roster": str(candidate.get("roster")),
            "player": str(candidate.get("player")),
            "game": str(candidate.get("game")),
            "date": candidate.get("date"),
            "week": candidate.get("week"),
            "scoringVersion": candidate["scoringVersion"],
            "modelVersion": candidate["modelVersion"],
            "scoringWeights": candidate.get("scoringWeights"),
            "forecastId": candidate.get("forecastId"),
            "issuedAt": candidate.get("issuedAt"),
            "tipoff": candidate.get("tipoff"),
            "leadHours": candidate.get("leadHours"),
            "reason": reason,
            "resultState": candidate.get("resultState", "verified_played"),
            "gradeAvailability": availability,
            "gradeStatus": candidate.get("gradeStatus", "provisional"),
            "scoringEvidenceStatus": candidate.get(
                "scoringEvidenceStatus", "provisional_unverified_discipline"),
            "provisionalFpts": candidate.get("provisionalFpts"),
            "computedFpts": candidate.get("computedFpts"),
            "authoritativeFpts": None,
            "authoritativeFptsSource": None,
            "authoritativeEligible": False,
            "provisionalSummaryEligible": True,
            "provisionalSummary": candidate.get("provisionalSummary"),
            "distributionSource": (distribution or {}).get("source"),
            "distributionAvailable": bool((distribution or {}).get("source")),
            "diagnosticMetricsEvaluated": row_evaluated,
            "drawsExpired": bool(candidate.get("drawsExpired")),
            "resultKnownFrom": candidate.get("resultKnownFrom"),
            "resultHash": candidate.get("resultHash"),
            "evidence": candidate.get("evidence"),
        })
    models = []
    for (scoring_version, model_version), group in sorted(rows_by_group.items()):
        thresholds = thresholds_by_scoring.get(scoring_version) or []
        metrics = _metrics(group, thresholds)
        group_revision_count = sum(
            1 for item in revisions
            if item["scoringVersion"] == scoring_version
            and item["modelVersion"] == model_version)
        models.append({
            "recordType": "provisional_historical_summary",
            "authoritative": False,
            "diagnosticOnly": True,
            "provisionalOnly": True,
            "scoringVersion": scoring_version,
            "modelVersion": model_version,
            "provisionalRevisionCount": group_revision_count,
            "diagnosticEvaluatedRevisions": len(group),
            "diagnosticPlayedGames": metrics["playedGames"] if metrics else 0,
            "crps": metrics["crps"] if metrics else None,
            "medianMae": metrics["medianMae"] if metrics else None,
            "intervals": metrics["intervals"] if metrics else None,
            "beatOdds": metrics["beatOdds"] if metrics else [],
            "attainment": metrics["attainment"] if metrics else None,
            "rule": ("diagnostic only: unverified required discipline weights; "
                     "never authoritative accuracy/beat/threshold grading"),
        })
    return {
        "recordType": "provisional_historical_summary",
        "consumerVersion": grading_evidence.CONSUMER_VERSION,
        "classifierVersion": "result-evidence-1",
        "authoritative": False,
        "diagnosticOnly": True,
        "provisionalOnly": True,
        "revisionCount": len(candidates),
        "evaluatedRevisionCount": sum(len(group) for group in rows_by_group.values()),
        "byReason": dict(sorted(by_reason.items())),
        "byGradeAvailability": dict(sorted(by_availability.items())),
        "models": models,
        "revisions": revisions,
        "note": ("Provisional historical box-line score summaries for revisions whose "
                 "required technical/flagrant discipline evidence is unverified under "
                 "the exact league scoring weights; excluded from authoritative metrics."),
    }


def _load_record_bundle_meta(db, league, roster=None, start=None, end=None, model=None,
                             scoring=None, min_lead_hours=None, game_resolver=None,
                             as_of=None):
    candidates, counts, retained = _scan_revisions(
        db, league, roster=roster, min_lead_hours=min_lead_hours,
        game_resolver=game_resolver, model=model, scoring=scoring,
        as_of=as_of)
    provisional_candidates = counts.pop("provisionalCandidates", [])
    try:
        threshold_meta = _threshold_metadata(db, league, scoring=scoring)
    except sqlite3.Error:
        threshold_meta = []
    thresholds_by_scoring = {
        item["scoringVersion"]: item["scores"] for item in threshold_meta}
    candidate_rows = []
    extra_unavailable = []
    for candidate in candidates:
        thresholds = thresholds_by_scoring.get(candidate["scoringVersion"])
        row = _candidate_record_row(candidate, thresholds)
        if thresholds is not None and len(row["probabilities"]) != len(thresholds):
            # A legacy stored-only revision cannot provide probabilities for a
            # changed/unavailable grid; report it as unavailable instead of
            # silently dropping it or returning stale metrics as current.
            existing = _fetch_grade_record_for_revision(db, candidate)
            extra_unavailable.append(
                _threshold_unavailable_entry(candidate, existing))
            continue
        candidate_rows.append((candidate, row))
    records = []
    canonical_context = {}
    selected_candidates = []
    for candidate, row in sorted(candidate_rows, key=lambda item: (
            str(item[1].get("date") or ""), str(item[1]["game"]),
            str(item[1]["roster"]), str(item[1]["player"]),
            str(item[1]["model_version"]), str(item[1]["scoring_version"]),
            _issued_key(item[1]["issued_date"] if "issued_date" in item[1]
                        else item[1]["issued_at"]),
            str(item[1]["issued_date"] if "issued_date" in item[1]
                else item[1]["issued_at"]))):
        day = str(row.get("date") or "")
        if start is not None and day < start:
            continue
        if end is not None and day > end:
            continue
        records.append(row)
        selected_candidates.append(candidate)
        canonical_context[_revision_key(_record_revision(row))] = (
            row.get("date"), row.get("week"))
    unavailable_entries = []
    for entry in (*counts.get("unavailableRevisions", []), *extra_unavailable):
        day = str(entry.get("date") or "")
        if start is not None and day < start:
            continue
        if end is not None and day > end:
            continue
        unavailable_entries.append(entry)
    report = _scan_report(selected_candidates, unavailable_entries, counts)
    provisional_summary = build_provisional_summary(
        provisional_candidates, thresholds_by_scoring)
    report["provisionalSummary"] = provisional_summary
    report["provisionalRevisions"] = provisional_summary["revisions"]
    report["provisionalSummaryOnly"] = provisional_summary["revisionCount"]
    report["provisionalByReason"] = provisional_summary["byReason"]
    # Retained played revisions remain available for model matching unless
    # the latest eligible revision for that model/player-game was excluded or
    # filtered out after resolution.
    minimum = 0.0 if min_lead_hours is None else float(min_lead_hours)
    eligible_keys = {_revision_key(_record_revision(row)) for row in records}
    matching = []
    for candidate in retained:
        key = (str(candidate["roster"]), str(candidate["player"]),
               str(candidate["game"]), candidate["scoringVersion"],
               candidate["modelVersion"])
        if candidate.get("leadHours") is None or float(candidate["leadHours"]) < minimum:
            continue
        if key not in eligible_keys:
            continue
        thresholds = thresholds_by_scoring.get(candidate["scoringVersion"])
        row = _candidate_record_row(candidate, thresholds)
        if thresholds is not None and len(row["probabilities"]) != len(thresholds):
            continue
        if game_resolver is not None and key in canonical_context:
            date_value, week_value = canonical_context[key]
            row = {**row, "date": date_value, "week": week_value}
        matching.append(row)
    matching.sort(key=lambda r: (str(r.get("date") or ""), str(r["game"]), str(r["roster"]),
                                 str(r["player"]), str(r["model_version"]),
                                 str(r["scoring_version"]),
                                 _issued_key(r.get("issued_at")),
                                 str(r["issued_at"])))
    return records, matching, report


def _load_record_bundle(db, league, roster=None, start=None, end=None, model=None,
                        scoring=None, min_lead_hours=None, game_resolver=None,
                        as_of=None):
    records, matching, _ = _load_record_bundle_meta(
        db, league, roster=roster, start=start, end=end, model=model, scoring=scoring,
        min_lead_hours=min_lead_hours, game_resolver=game_resolver, as_of=as_of)
    return records, matching


def _load_records(db, league, roster=None, start=None, end=None, model=None, scoring=None,
                  min_lead_hours=None, game_resolver=None, as_of=None):
    records, _ = _load_record_bundle(
        db, league, roster=roster, start=start, end=end, model=model, scoring=scoring,
        min_lead_hours=min_lead_hours, game_resolver=game_resolver, as_of=as_of)
    return records


def _reliability(probabilities, outcomes, bins=RELIABILITY_BINS):
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = []
    ece = 0.0
    total = len(probabilities)
    for index in range(bins):
        lower, upper = float(edges[index]), float(edges[index + 1])
        if index == bins - 1:
            mask = (probabilities >= lower) & (probabilities <= upper)
        else:
            mask = (probabilities >= lower) & (probabilities < upper)
        count = int(mask.sum())
        if count:
            mean_predicted = float(probabilities[mask].mean())
            observed = float(outcomes[mask].mean())
            ece += count / total * abs(mean_predicted - observed)
            result.append({"lower": round(lower, 2), "upper": round(upper, 2), "count": count,
                           "meanPredicted": round(mean_predicted, 5),
                           "observedRate": round(observed, 5)})
        else:
            result.append({"lower": round(lower, 2), "upper": round(upper, 2), "count": 0,
                           "meanPredicted": None, "observedRate": None})
    return result, float(ece)


def _metrics(records, thresholds):
    if not records:
        return None
    actual = np.array([row["actualFpts"] for row in records], dtype=float)
    quantiles = np.array([row["quantiles"] for row in records], dtype=float)
    n = len(records)
    coverage50 = float(((quantiles[:, 1] <= actual) & (actual <= quantiles[:, 3])).mean())
    coverage80 = float(((quantiles[:, 0] <= actual) & (actual <= quantiles[:, 4])).mean())
    width50 = float((quantiles[:, 3] - quantiles[:, 1]).mean())
    width80 = float((quantiles[:, 4] - quantiles[:, 0]).mean())
    beat_odds = []
    for index, threshold in enumerate(thresholds):
        probabilities = np.array([row["probabilities"][index] for row in records], dtype=float)
        outcomes = (actual > threshold).astype(float)
        reliability, ece = _reliability(probabilities, outcomes)
        beat_odds.append({
            "scoreToBeat": round(float(threshold), 2),
            "brier": round(float(((probabilities - outcomes) ** 2).mean()), 5),
            "ece": round(ece, 5),
            "n": n,
            "reliability": reliability,
        })
    attainment_fpts = threshold_stats.attainment_family_summary(
        records, threshold_stats.DEFAULT_FPTS_THRESHOLDS, family="fpts",
        actual_key="actualFpts", probability_key="fptsAttainmentProbabilities")
    attainment_minutes = threshold_stats.attainment_family_summary(
        records, threshold_stats.DEFAULT_MINUTES_THRESHOLDS, family="minutes",
        actual_key="actualMinutes", probability_key="minutesAttainmentProbabilities")
    if (attainment_fpts["coverage"] == "available"
            and attainment_minutes["coverage"] == "available"):
        attainment_coverage = "available"
        attainment_reasons = []
    elif (attainment_fpts["coverage"] in {"available", "partial"}
          or attainment_minutes["coverage"] in {"available", "partial"}):
        attainment_coverage = "partial"
        attainment_reasons = [
            reason for reason in (attainment_fpts.get("coverageReason"),
                                  attainment_minutes.get("coverageReason")) if reason]
    else:
        attainment_coverage = "unavailable"
        attainment_reasons = [
            reason for reason in (attainment_fpts.get("coverageReason"),
                                  attainment_minutes.get("coverageReason")) if reason]
    return {
        "playedGames": n,
        "crps": round(float(np.mean([row["crps"] for row in records])), 5),
        "medianMae": round(float(np.mean([row["medianAbsError"] for row in records])), 5),
        "intervals": {
            "50": {"nominal": 0.5, "observedCoverage": round(coverage50, 5),
                   "meanWidth": round(width50, 5), "n": n},
            "80": {"nominal": 0.8, "observedCoverage": round(coverage80, 5),
                   "meanWidth": round(width80, 5), "n": n},
        },
        "beatOdds": beat_odds,
        "attainment": {
            "operator": threshold_stats.OPERATOR,
            "rule": "FPTS/minutes >= threshold (inclusive attainment; separate from strict FPTS > scoreToBeat)",
            "fpts": attainment_fpts,
            "minutes": attainment_minutes,
            "coverage": attainment_coverage,
            "coverageReasons": attainment_reasons,
        },
    }


def _by_lead_time(records, thresholds):
    output = []
    for bucket in LEAD_BUCKETS:
        upper = bucket["maxHours"]
        subset = [row for row in records
                  if row["leadHours"] >= bucket["minHours"]
                  and (upper is None or row["leadHours"] < upper)]
        metrics = _metrics(subset, thresholds)
        output.append({**bucket, "playedGames": len(subset), "metrics": metrics})
    return output


def _bootstrap(records, thresholds, seed):
    use_week = all(row.get("week") is not None for row in records)
    blocks = defaultdict(list)
    for row in records:
        key = ("week", row["week"]) if use_week else ("date", row["date"])
        blocks[key].append(row)
    groups = list(blocks.values())
    label = "week_block_bootstrap" if use_week else "date_block_bootstrap"
    result = {"method": label, "blockKey": "week" if use_week else "date",
              "blockCount": len(groups), "resamples": BOOTSTRAP_RESAMPLES,
              "adequateBlocks": len(groups) >= 2, "metrics": None}
    if len(groups) < 2:
        return result
    rng = np.random.default_rng(seed)
    samples = defaultdict(list)
    for _ in range(BOOTSTRAP_RESAMPLES):
        picked = rng.integers(0, len(groups), len(groups))
        sample = [row for index in picked for row in groups[int(index)]]
        metrics = _metrics(sample, thresholds)
        samples["crps"].append(metrics["crps"])
        samples["interval50Coverage"].append(metrics["intervals"]["50"]["observedCoverage"])
        samples["interval80Coverage"].append(metrics["intervals"]["80"]["observedCoverage"])
        for beat in metrics["beatOdds"]:
            samples[("brier", beat["scoreToBeat"])].append(beat["brier"])
    def bounds(values):
        return [round(float(np.quantile(values, .025)), 5),
                round(float(np.quantile(values, .975)), 5)]
    result["metrics"] = {
        "crps": bounds(samples["crps"]),
        "interval50Coverage": bounds(samples["interval50Coverage"]),
        "interval80Coverage": bounds(samples["interval80Coverage"]),
        "beatBrier": [
            {"scoreToBeat": round(float(threshold), 2), "interval": bounds(samples[("brier", round(float(threshold), 2))])}
            for threshold in thresholds
        ],
    }
    return result


def _threshold_metadata(db, league, scoring=None):
    try:
        columns = {row[1] for row in db.execute(
            "PRAGMA table_info(scorecard_thresholds)")}
    except sqlite3.Error:
        return []
    if not {"scoring_version", "thresholds", "basis",
            "based_through"}.issubset(columns):
        return []
    cutoff_expr = "cutoff" if "cutoff" in columns else "NULL"
    incomplete_expr = "incomplete_history" if "incomplete_history" in columns else "0"
    missing_expr = "missing_evidence" if "missing_evidence" in columns else "'[]'"
    query = (f"SELECT scoring_version,thresholds,basis,based_through,{cutoff_expr},"
             f"{incomplete_expr},{missing_expr} "
             "FROM scorecard_thresholds WHERE league=?")
    args = [league]
    if scoring is not None:
        query += " AND scoring_version=?"
        args.append(scoring)
    query += " ORDER BY scoring_version"
    output = []
    try:
        rows = db.execute(query, args).fetchall()
    except sqlite3.Error:
        return []
    for (scoring_version, values, basis, based_through, cutoff,
         incomplete_history, missing_evidence) in rows:
        missing = json.loads(missing_evidence or "[]")
        output.append({"scoringVersion": scoring_version, "scores": json.loads(values),
                       "basis": basis, "basedThrough": based_through, "cutoff": cutoff,
                       "incompleteHistory": bool(incomplete_history),
                       "missingEvidence": missing,
                       "missingEvidenceCount": len(missing)})
    return output


def _row_issued(row):
    return row.get("issued_at") or row.get("issuedAt")


def _comparable_lead(rows):
    origins = [_origin_key(row) for row in rows]
    if origins and all(value is not None for value in origins) and len(set(origins)) == 1:
        return True
    leads = [float(_row_lead(row)) for row in rows]
    return max(leads) - min(leads) <= MATCH_LEAD_WINDOW_HOURS + 1e-9


def _origin_key(row):
    issued = _row_issued(row) if isinstance(row, dict) else row
    if issued is None:
        return None
    value = _issued_key(issued)
    return value if value != float("-inf") else str(issued)


def _origin_iso(value):
    """Normalize an issued-at text to its UTC ISO representation."""
    if value is None:
        return None
    raw = _row_issued(value) if isinstance(value, dict) else value
    if raw is None:
        return None
    canonical = utc_order.canonical_text(raw)
    if canonical is not None:
        return canonical
    return str(raw)


def _row_lead(row):
    value = row.get("leadHours")
    if value is None:
        value = row.get("lead_hours")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _row_scoring_version(row):
    value = row.get("scoring_version")
    if value is None:
        value = row.get("scoringVersion")
    return None if value is None else str(value)


def _row_model_version(row):
    value = row.get("model_version")
    if value is None:
        value = row.get("modelVersion")
    return None if value is None else str(value)


def _row_forecast_id(row):
    value = row.get("forecast_id")
    if value is None:
        value = row.get("forecastId")
    return "" if value is None else str(value)


def _origin_identity(value):
    """Comparable identity key for a normalized or raw origin value."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return (0, float(value))
    return (1, str(value))


def _row_revision_identity(row):
    lead = _row_lead(row)
    return (
        _origin_identity(_origin_key(row)),
        _row_forecast_id(row),
        str(row.get("tipoff") or ""),
        None if lead is None else round(lead, 9),
        _row_scoring_version(row),
        _row_model_version(row),
    )


def _matching_key(row):
    league = row.get("league")
    if league is None:
        league = row.get("leagueId")
    return (
        "" if league is None else str(league),
        "" if _row_scoring_version(row) is None else _row_scoring_version(row),
        str(row["roster"]),
        str(row["player"]),
        str(row["game"]),
    )


def _row_canonical_sort_key(row):
    """Later issued revisions first with a deterministic identity tie-break."""
    return (-_issued_key(_row_issued(row)), _row_revision_identity(row))


def _rounded_bucket_upper(value):
    """Largest float that still rounds to ``value`` at six decimal places."""
    candidate = value + 0.5e-6
    steps = 0
    while round(candidate, 6) < value and steps < 100000:
        candidate = math.nextafter(candidate, math.inf)
        steps += 1
    while round(candidate, 6) > value and steps < 100000:
        candidate = math.nextafter(candidate, -math.inf)
        steps += 1
    while round(math.nextafter(candidate, math.inf), 6) == value and steps < 100000:
        candidate = math.nextafter(candidate, math.inf)
        steps += 1
    return candidate


def _bounded_lead_window_selection(per_model):
    """Select one revision per model inside the lead window without product().

    Each ``per_model`` list is already in canonical order (later issued first,
    then revision identity). The algorithm finds the minimum lead spread with
    a sorted sweep over all revisions, then scans every unique lead lower
    bound once with per-model max-issued heaps over the bounded window. For a
    fixed lower bound, choosing each model's latest-issued revision inside the
    window maximizes both the minimum and maximum selected issue times, so it
    realizes the exact existing rank ``(spread, -min(issued), -max(issued))``
    with a deterministic per-model canonical index tie-break.
    """
    if not per_model or any(not choices for choices in per_model):
        return None, None
    window = MATCH_LEAD_WINDOW_HOURS
    model_events = []
    all_events = []
    for model_index, choices in enumerate(per_model):
        tagged = []
        for canonical_index, row in enumerate(choices):
            lead = _row_lead(row)
            if lead is None:
                continue
            tagged.append((lead, canonical_index, row))
        tagged.sort(key=lambda item: (item[0], item[1]))
        if not tagged:
            return None, None
        model_events.append(tagged)
        for lead, canonical_index, row in tagged:
            all_events.append((lead, model_index, canonical_index, row))
    all_events.sort(key=lambda item: (item[0], item[1], item[2]))
    # Phase 1: minimal comparable spread across all model lists.
    counts = [0] * len(per_model)
    covered = 0
    left = 0
    min_spread = None
    for right in range(len(all_events)):
        right_lead, right_model, _, _ = all_events[right]
        counts[right_model] += 1
        if counts[right_model] == 1:
            covered += 1
        while covered == len(per_model):
            spread = right_lead - all_events[left][0]
            if min_spread is None or spread < min_spread:
                min_spread = spread
            left_model = all_events[left][1]
            counts[left_model] -= 1
            if counts[left_model] == 0:
                covered -= 1
            left += 1
    if min_spread is None or min_spread > window + 1e-9:
        return None, None
    rounded_spread = round(min_spread, 6)
    upper_span = _rounded_bucket_upper(rounded_spread)
    if upper_span > window + 1e-9:
        upper_span = window + 1e-9
    if upper_span < min_spread:
        upper_span = min_spread
    # Phase 2: slide bounded lead windows and choose the deterministic best
    # combination among windows sharing the minimal rounded lead spread.
    unique_lower = sorted({item[0] for item in all_events})
    heaps = [[] for _ in per_model]
    high = [0] * len(per_model)
    best_rank = None
    best_selected = None
    best_indices = None
    for lower in unique_lower:
        upper_lead = lower + upper_span
        for model_index, tagged in enumerate(model_events):
            heap = heaps[model_index]
            index = high[model_index]
            while index < len(tagged) and tagged[index][0] <= upper_lead:
                lead, canonical_index, row = tagged[index]
                heapq.heappush(
                    heap,
                    (-_issued_key(_row_issued(row)), canonical_index, lead, row),
                )
                index += 1
            high[model_index] = index
            while heap and heap[0][2] < lower:
                heapq.heappop(heap)
        if any(not heap for heap in heaps):
            continue
        selected = [heap[0][3] for heap in heaps]
        indices = tuple(heap[0][1] for heap in heaps)
        leads = [float(_row_lead(row)) for row in selected]
        spread = max(leads) - min(leads)
        if spread > window + 1e-9 or round(spread, 6) != rounded_spread:
            continue
        issued = [_issued_key(_row_issued(row)) for row in selected]
        rank = (rounded_spread, -min(issued), -max(issued), indices)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_selected = selected
            best_indices = indices
    if best_selected is None:
        return None, None
    return best_selected, best_indices


def _match_rows_by_model_detailed(rows, model_versions):
    """Match retained model revisions at one common origin or close lead times.

    ``rows`` may contain multiple retained revisions per model and
    player-game. For each common player-game, revisions sharing a common
    forecast origin (compared as UTC instants) are preferred; otherwise the
    bounded sorted-lead-window selection chooses a comparable set within
    ``MATCH_LEAD_WINDOW_HOURS`` with the smallest lead spread, breaking ties
    toward later issued revisions. The search never enumerates the Cartesian
    product of the retained revision lists. Selection metadata includes
    selected origins, min/max/spread lead times, matched counts and exclusion
    reasons/counts.
    """
    model_versions = list(model_versions)
    revisions = {model: defaultdict(list) for model in model_versions}
    seen = {model: defaultdict(set) for model in model_versions}
    for row in rows:
        model = _row_model_version(row)
        if model not in revisions:
            continue
        lead = _row_lead(row)
        if lead is None:
            continue
        key = _matching_key(row)
        identity = _row_revision_identity(row)
        if identity in seen[model][key]:
            continue
        seen[model][key].add(identity)
        revisions[model][key].append(row)
    for model in model_versions:
        for key in revisions[model]:
            revisions[model][key].sort(key=_row_canonical_sort_key)
    if not model_versions:
        return {
            "matchedKeys": [], "matchedRows": {}, "maxLeadDifferenceHours": 0.0,
            "excludedForLeadMismatch": 0, "candidatePlayerGames": 0,
            "missingModelPlayerGames": 0,
            "excludedByReason": {"noComparableLeadWithinWindow": 0,
                                  "missingModelRevision": 0},
            "matchedPlayerGames": 0, "matchedModelRecords": 0,
            "minMatchedLeadHours": None, "maxMatchedLeadHours": None,
            "selectedOriginTimes": [], "selectedOriginsByModel": {},
            "minLeadDifferenceHours": None,
            "cases": [],
        }
    key_sets = [set(revisions[model]) for model in model_versions]
    all_keys = set().union(*key_sets) if key_sets else set()
    common = set.intersection(*key_sets) if key_sets else set()
    matched_keys = []
    matched_rows = {model: {} for model in model_versions}
    max_difference = 0.0
    min_difference = None
    all_selected_leads = []
    selected_origins = set()
    selected_origins_by_model = {model: set() for model in model_versions}
    cases = []
    for key in sorted(common):
        per_model = [revisions[model][key] for model in model_versions]
        origins = []
        for choices in per_model:
            mapping = {}
            for row in choices:
                origin = _origin_key(row)
                if origin is not None and origin not in mapping:
                    mapping[origin] = row
            origins.append(mapping)
        common_origins = set.intersection(*(set(mapping) for mapping in origins))
        selected_rows = None
        match_type = None
        if common_origins:
            best_origin = max(
                common_origins,
                key=lambda origin: (
                    (1, origin, "") if isinstance(origin, (int, float))
                    else (0, 0.0, str(origin))
                ),
            )
            selected_rows = [origins[index][best_origin]
                             for index in range(len(model_versions))]
            match_type = "common_origin"
        else:
            selected_rows, _ = _bounded_lead_window_selection(per_model)
            match_type = "lead_window"
        if selected_rows is None or not _comparable_lead(selected_rows):
            continue
        matched_keys.append(key)
        leads = [float(_row_lead(row)) for row in selected_rows]
        spread = max(leads) - min(leads)
        max_difference = max(max_difference, spread)
        min_difference = (spread if min_difference is None
                          else min(min_difference, spread))
        all_selected_leads.extend(leads)
        case_origins = {}
        case_models = []
        for model, row in zip(model_versions, selected_rows):
            matched_rows[model][key] = row
            origin_iso = _origin_iso(row)
            if origin_iso is not None:
                selected_origins.add(origin_iso)
                selected_origins_by_model[model].add(origin_iso)
                case_origins[model] = origin_iso
            case_models.append({
                "modelVersion": model,
                "issuedAt": _row_issued(row),
                "originTime": origin_iso,
                "leadHours": round(float(_row_lead(row)), 4),
                "forecastId": _row_forecast_id(row) or None,
                "tipoff": row.get("tipoff"),
            })
        cases.append({
            "league": key[0] or None,
            "scoringVersion": key[1] or None,
            "roster": key[2],
            "player": key[3],
            "game": key[4],
            "matchType": match_type,
            "selectedOrigins": case_origins,
            "minLeadHours": round(min(leads), 4),
            "maxLeadHours": round(max(leads), 4),
            "leadSpreadHours": round(spread, 4),
            "models": case_models,
        })
    excluded = len(common) - len(matched_keys)
    missing_model = len(all_keys) - len(common)
    return {
        "matchedKeys": matched_keys,
        "matchedRows": matched_rows,
        "maxLeadDifferenceHours": max_difference,
        "minLeadDifferenceHours": min_difference,
        "excludedForLeadMismatch": excluded,
        "candidatePlayerGames": len(common),
        "missingModelPlayerGames": missing_model,
        "excludedByReason": {
            "noComparableLeadWithinWindow": excluded,
            "missingModelRevision": missing_model,
        },
        "matchedPlayerGames": len(matched_keys),
        "matchedModelRecords": len(matched_keys) * len(model_versions),
        "minMatchedLeadHours": (round(min(all_selected_leads), 4)
                                if all_selected_leads else None),
        "maxMatchedLeadHours": (round(max(all_selected_leads), 4)
                                if all_selected_leads else None),
        "selectedOriginTimes": sorted(selected_origins),
        "selectedOriginsByModel": {
            model: sorted(values)
            for model, values in selected_origins_by_model.items()
        },
        "cases": cases,
    }


def _match_rows_by_model(rows, model_versions):
    """Backward-compatible 4-tuple wrapper with legacy player-game keys."""
    details = _match_rows_by_model_detailed(rows, model_versions)
    legacy_keys = [(key[2], key[3], key[4]) for key in details["matchedKeys"]]
    legacy_rows = {}
    for model in model_versions:
        mapping = details["matchedRows"].get(model, {})
        legacy_rows[model] = {
            (key[2], key[3], key[4]): row
            for key, row in mapping.items()
        }
    return (legacy_keys, legacy_rows, details["maxLeadDifferenceHours"],
            details["excludedForLeadMismatch"])


def _version_identity(league, roster, scoring_version, model_version):
    return {
        "leagueId": league,
        "rosterId": None if roster is None else str(roster),
        "scoringVersion": scoring_version,
        "modelVersion": model_version,
    }


def _versioned_coverage_entry(league, roster, scoring_version, model_version,
                              sample_size, expired_count, *, graded_samples=None,
                              draws_complete=None, sample_status=None,
                              metrics_status=None):
    """Shared versioned coverage/expiry diagnostic entry.

    ``sample_size`` is the number of considered metric samples (for direct
    evaluation, graded plus expired-eligible samples; for the persistent
    scorecard, retained graded records). ``graded_samples`` is the subset with
    usable metric evidence. ``expired_count`` counts eligible revisions whose
    forecast draws are no longer available. The status fields distinguish a
    complete sample, a partial sample with some draws expired, and a sample
    with only expired draws.
    """
    expired_count = int(expired_count or 0)
    sample_size = int(sample_size or 0)
    graded = (max(0, sample_size - expired_count) if graded_samples is None
              else max(0, int(graded_samples)))
    if draws_complete is None:
        draws_complete = expired_count == 0
    if sample_status is None:
        if expired_count == 0:
            sample_status = "complete" if graded > 0 else "no_samples"
        elif graded > 0:
            sample_status = "partial_draws_expired"
        else:
            sample_status = "draws_expired"
    if metrics_status is None:
        metrics_status = ("available" if sample_status == "complete"
                          else sample_status)
    if draws_complete:
        draws_status = "available"
    elif graded > 0:
        draws_status = "partial_draws_expired"
    else:
        draws_status = "draws_expired"
    roster_value = None if roster is None else str(roster)
    return {
        "leagueId": league,
        "rosterId": roster_value,
        "scoringVersion": scoring_version,
        "modelVersion": model_version,
        "identity": _version_identity(league, roster_value, scoring_version,
                                      model_version),
        "sampleSize": sample_size,
        "gradedSamples": graded,
        "playedGames": graded,
        "expiredDrawRevisions": expired_count,
        "count": expired_count,
        "drawsComplete": draws_complete,
        "sampleComplete": sample_status == "complete",
        "sampleStatus": sample_status,
        "drawsStatus": draws_status,
        "metricsStatus": metrics_status,
    }


def _comparison_diagnostics(scoring_version, model_versions, details, *,
                            league=None, roster=None, include_cases=False):
    diagnostics = {
        "leagueId": league,
        "rosterId": None if roster is None else str(roster),
        "scoringVersion": scoring_version,
        "modelVersions": list(model_versions),
        "matchedPlayerGames": details["matchedPlayerGames"],
        "matchedRecords": details["matchedPlayerGames"],
        "matchedModelRecords": details["matchedModelRecords"],
        "matchedCases": details["matchedPlayerGames"],
        "candidatePlayerGames": details["candidatePlayerGames"],
        "missingModelPlayerGames": details["missingModelPlayerGames"],
        "leadTimeWindowHours": MATCH_LEAD_WINDOW_HOURS,
        "minMatchedLeadHours": details["minMatchedLeadHours"],
        "maxMatchedLeadHours": details["maxMatchedLeadHours"],
        "minMatchedLeadDifferenceHours": (
            None if details.get("minLeadDifferenceHours") is None
            else round(details["minLeadDifferenceHours"], 4)),
        "maxMatchedLeadDifferenceHours": round(
            details["maxLeadDifferenceHours"], 4),
        "selectedOriginTimes": list(details["selectedOriginTimes"]),
        "selectedOriginsByModel": {
            model: list(values)
            for model, values in details["selectedOriginsByModel"].items()
        },
        "excludedForLeadMismatch": details["excludedForLeadMismatch"],
        "excludedByReason": dict(details["excludedByReason"]),
        "leadTimeWindowApplied": details["candidatePlayerGames"] > 0,
    }
    if include_cases:
        diagnostics["cases"] = list(details["cases"])
    return diagnostics


def _coverage_comparison_entry(scoring_version, model_versions, *, league=None,
                               roster=None, excluded_reason=None,
                               sufficient_models=None):
    """Zero-match coverage diagnostic for a scoring configuration."""
    details = _match_rows_by_model_detailed([], list(model_versions))
    entry = _comparison_diagnostics(
        scoring_version, model_versions, details, league=league, roster=roster)
    if sufficient_models is None:
        sufficient_models = len(model_versions) >= 2
    entry["sufficientModels"] = sufficient_models
    if excluded_reason is not None:
        entry["excludedByReason"] = excluded_reason
    elif not sufficient_models:
        entry["excludedByReason"] = {"insufficientModels": 1}
    return entry


def summarise(league, records, threshold_meta, min_lead_hours=None, revision_records=None,
              report=None, roster=None):
    thresholds_by_scoring = {item["scoringVersion"]: item["scores"] for item in threshold_meta}
    unavailable_groups = {}
    if report is not None:
        for item in report.get("unavailableGroups", []):
            unavailable_groups[(item["scoringVersion"], item["modelVersion"])] = item
    groups = defaultdict(list)
    for row in records:
        groups[(row["scoring_version"], row["model_version"])].append(row)
    models = []
    seen_groups = set()
    for (scoring_version, model_version), group in sorted(groups.items()):
        thresholds = thresholds_by_scoring.get(scoring_version)
        if thresholds is None:
            continue
        metrics = _metrics(group, thresholds)
        seed = int(hashlib.sha256(
            f"scorecard:{league}:{model_version}:{scoring_version}".encode()).hexdigest()[:8], 16)
        unavailable = unavailable_groups.get((scoring_version, model_version))
        if unavailable is not None:
            metrics_status = "partial_evidence_unavailable"
            partial = True
            reasons = dict(unavailable.get("unavailableByReason") or {})
            unavailable_count = int(unavailable.get("unavailableRevisions", 0))
        else:
            metrics_status = "available"
            partial = False
            reasons = {}
            unavailable_count = 0
        seen_groups.add((scoring_version, model_version))
        provisional_for_group = [
            item for item in ((report or {}).get("provisionalRevisions") or [])
            if item.get("scoringVersion") == scoring_version
            and item.get("modelVersion") == model_version]
        provisional_reason_counts = defaultdict(int)
        for item in provisional_for_group:
            provisional_reason_counts[item.get("reason") or "unknown"] += 1
        models.append({
            "leagueId": league,
            "rosterId": None if roster is None else str(roster),
            "identity": _version_identity(league, roster, scoring_version, model_version),
            "scoringVersion": scoring_version,
            "modelVersion": model_version,
            "thresholds": thresholds,
            "playedGames": metrics["playedGames"],
            "validRecords": metrics["playedGames"],
            "metricsAvailable": True,
            "metricsStatus": metrics_status,
            "partial": partial,
            "unavailableRevisions": unavailable_count,
            "unavailableByReason": reasons,
            "provisionalSummaryOnly": len(provisional_for_group),
            "provisionalByReason": dict(sorted(provisional_reason_counts.items())),
            "crps": metrics["crps"],
            "medianMae": metrics["medianMae"],
            "intervals": metrics["intervals"],
            "beatOdds": metrics["beatOdds"],
            "attainment": metrics["attainment"],
            "leadTimes": _by_lead_time(group, thresholds),
            "uncertainty": _bootstrap(group, thresholds, seed),
        })
    # Report groups whose current revisions are unavailable (for example a
    # corrected final after exact evidence expired) instead of dropping them
    # or returning zero-valued metrics as if they were observed samples.
    for (scoring_version, model_version), unavailable in sorted(unavailable_groups.items()):
        if (scoring_version, model_version) in seen_groups:
            continue
        thresholds = thresholds_by_scoring.get(scoring_version)
        reasons = dict(unavailable.get("unavailableByReason") or {})
        single_reason = next(iter(reasons)) if len(reasons) == 1 else None
        models.append({
            "leagueId": league,
            "rosterId": None if roster is None else str(roster),
            "identity": _version_identity(league, roster, scoring_version, model_version),
            "scoringVersion": scoring_version,
            "modelVersion": model_version,
            "thresholds": thresholds or [],
            "playedGames": 0,
            "validRecords": 0,
            "metricsAvailable": False,
            "metricsStatus": "unavailable",
            "partial": False,
            "unavailableRevisions": int(unavailable.get("unavailableRevisions", 0)),
            "unavailableByReason": reasons,
            "unavailableReason": single_reason,
            "reason": single_reason,
            "provisionalSummaryOnly": sum(
                1 for item in ((report or {}).get("provisionalRevisions") or [])
                if item.get("scoringVersion") == scoring_version
                and item.get("modelVersion") == model_version),
            "provisionalByReason": dict(sorted((
                lambda counter: counter)(
                    defaultdict(int, {
                        r: sum(1 for item in ((report or {}).get(
                            "provisionalRevisions") or [])
                               if item.get("scoringVersion") == scoring_version
                               and item.get("modelVersion") == model_version
                               and (item.get("reason") or "unknown") == r)
                        for r in {
                            item.get("reason") or "unknown"
                            for item in ((report or {}).get(
                                "provisionalRevisions") or [])
                            if item.get("scoringVersion") == scoring_version
                            and item.get("modelVersion") == model_version}})).items())),
            "crps": None,
            "medianMae": None,
            "intervals": None,
            "beatOdds": [],
            "leadTimes": [],
            "uncertainty": None,
        })
    models.sort(key=lambda item: (item["scoringVersion"], item["modelVersion"]))
    # When more than one model has graded the same player-games under one
    # scoring version at comparable lead times, report each model on that
    # common intersection. Matching searches all retained revisions meeting the
    # lead cutoff, while individual summaries keep the latest revision.
    matched = []
    comparison_coverage = []
    latest_by_scoring = defaultdict(list)
    for row in records:
        latest_by_scoring[row["scoring_version"]].append(row)
    revisions_by_scoring = defaultdict(list)
    for row in (revision_records if revision_records is not None else records):
        revisions_by_scoring[row["scoring_version"]].append(row)
    for scoring_version, group in sorted(latest_by_scoring.items()):
        thresholds = thresholds_by_scoring.get(scoring_version)
        model_versions = sorted({row["model_version"] for row in group})
        if thresholds is None:
            continue
        if len(model_versions) < 2:
            comparison_coverage.append(_coverage_comparison_entry(
                scoring_version, model_versions, league=league, roster=roster))
            continue
        model_set = set(model_versions)
        matching_rows = [row for row in revisions_by_scoring.get(scoring_version, group)
                         if row["model_version"] in model_set]
        details = _match_rows_by_model_detailed(matching_rows, model_versions)
        coverage_entry = _comparison_diagnostics(
            scoring_version, model_versions, details,
            league=league, roster=roster)
        coverage_entry["sufficientModels"] = True
        comparison_coverage.append(coverage_entry)
        matched_keys = details["matchedKeys"]
        by_model = details["matchedRows"]
        if not matched_keys:
            continue
        matched_models = []
        for model in model_versions:
            subset = [by_model[model][key] for key in matched_keys]
            metrics = _metrics(subset, thresholds)
            matched_models.append({
                "leagueId": league,
                "rosterId": None if roster is None else str(roster),
                "identity": _version_identity(league, roster, scoring_version, model),
                "scoringVersion": scoring_version,
                "modelVersion": model,
                "playedGames": metrics["playedGames"],
                "matchedRecords": metrics["playedGames"],
                "crps": metrics["crps"],
                "medianMae": metrics["medianMae"],
                "intervals": metrics["intervals"],
                "beatOdds": metrics["beatOdds"],
                "attainment": metrics["attainment"],
            })
        comparison = _comparison_diagnostics(
            scoring_version, model_versions, details, league=league, roster=roster,
            include_cases=True)
        comparison.update({
            "playerGames": len(matched_keys),
            "matchedPlayerGames": len(matched_keys),
            "matchedRecords": len(matched_keys),
            "matchedModelRecords": len(matched_keys) * len(model_versions),
            "models": matched_models,
        })
        matched.append(comparison)
    dates = [row["date"] for row in records]
    scope = ("latest pre-tip assumes-playing forecast revision per player, game, model and "
             "scoring version; verified played results only; official status-zero and "
             "nonappearances excluded")
    if min_lead_hours is not None:
        scope += f"; latest eligible revision with lead time >= {float(min_lead_hours):g} hours"
    report = report or _scan_report([], [], {})
    unavailable_draws = report.get("unavailableDraws", 0)
    result = {
        "leagueId": league,
        "rosterId": None if roster is None else str(roster),
        "scorecardVersion": SCORECARD_VERSION,
        "rule": "FPTS > scoreToBeat",
        "tieRule": "strictly greater; ties do not count as a beat",
        "minimumLeadHours": min_lead_hours,
        "scope": scope,
        "recordCount": len(records),
        "recordedFrom": min(dates) if dates else None,
        "recordedThrough": max(dates) if dates else None,
        "leadTimeBuckets": [dict(bucket) for bucket in LEAD_BUCKETS],
        "matchedComparisonLeadWindowHours": MATCH_LEAD_WINDOW_HOURS,
        "matchedComparisonRule": MATCH_LEAD_RULE,
        "thresholds": threshold_meta,
        "models": models,
        "matchedComparisons": matched,
        "matchedComparisonCoverage": comparison_coverage,
        "metricsStatus": ("available" if unavailable_draws == 0
                          else ("partial_evidence_unavailable" if records
                                else "unavailable")),
        "distributionEvidenceComplete": unavailable_draws == 0,
        "fullDrawsRetained": report.get("expiredDraws", 0) == 0,
    }
    for key in ("unmatchedFinals", "statusZeroExcluded", "nonAppearancesExcluded",
                "unverifiedTimingExcluded", "expiredDraws", "expiredDrawByModel",
                "expiredDrawModels", "expiredDrawByGroup", "histogramEvaluated",
                "histogramEvaluatedByModel", "histogramEvaluatedByGroup",
                "snapshotEvaluated", "snapshotEvaluatedByGroup",
                "unavailableDraws", "unavailableByReason", "unavailableByModel",
                "unavailableByGroup", "unavailableGroups", "unavailableRevisions",
                "exclusionReasons", "exclusionDetails", "pendingFinalsExcluded",
                "expiredDrawsExcluded", "pendingEvidenceExcluded",
                "pendingEvidenceByReason", "pendingUnknownIncompleteExcluded",
                "completionBlocked", "completionBlockedByReason",
                "completionBlockedRevisions", "pendingCompletionByReason",
                "provisionalSummaryOnly", "provisionalByReason",
                "provisionalRevisions", "provisionalSummary",
                "gradeAvailabilityCounts", "unavailableByResultState"):
        result[key] = report.get(key)
    return result


def _input_expiry_groups(db, league, roster=None, start=None, end=None, model=None,
                         scoring=None):
    """Input-table draw-expiry counts by roster/scoring/model version."""
    query = """SELECT roster,scoring_version,model_version,COUNT(*),
                      SUM(CASE WHEN draws_expired_at IS NOT NULL THEN 1 ELSE 0 END)
               FROM scorecard_inputs WHERE league=?"""
    args = [league]
    if roster is not None:
        query += " AND roster=?"
        args.append(str(roster))
    if start is not None:
        query += " AND date>=?"
        args.append(start)
    if end is not None:
        query += " AND date<=?"
        args.append(end)
    if model is not None:
        query += " AND model_version=?"
        args.append(model)
    if scoring is not None:
        query += " AND scoring_version=?"
        args.append(scoring)
    query += """ GROUP BY roster,scoring_version,model_version
                 ORDER BY scoring_version,model_version,roster"""
    try:
        rows = db.execute(query, args).fetchall()
    except sqlite3.Error:
        return {}
    return {
        (str(roster_id), str(scoring_version), str(model_version)):
            (int(total or 0), int(expired or 0))
        for roster_id, scoring_version, model_version, total, expired in rows
    }


def _coverage_diagnostics(league, records, input_groups):
    """Combine retained grade counts with input expiry by version and roster."""
    record_counts = defaultdict(int)
    for row in records:
        key = (str(row["roster"]), str(row["scoring_version"]),
               str(row["model_version"]))
        record_counts[key] += 1
    keys = set(record_counts)
    for key, (_, expired) in input_groups.items():
        if expired > 0:
            keys.add(key)
    coverage = []
    expired_entries = []
    for key in sorted(keys, key=lambda item: (item[1], item[2], item[0])):
        roster_id, scoring_version, model_version = key
        _, expired = input_groups.get(key, (0, 0))
        recorded = record_counts.get(key, 0)
        if recorded > 0:
            sample_status = "complete"
        elif expired > 0:
            sample_status = "draws_expired"
        else:
            sample_status = "no_samples"
        entry = _versioned_coverage_entry(
            league, roster_id, scoring_version, model_version, recorded, expired,
            graded_samples=recorded, draws_complete=expired == 0,
            sample_status=sample_status,
            metrics_status="available" if recorded > 0 else sample_status)
        coverage.append(entry)
        if expired > 0:
            expired_entries.append(dict(entry))
    return expired_entries, coverage


def scorecard(db, league, roster=None, start=None, end=None, model=None, scoring=None,
              min_lead_hours=None, game_resolver=None, as_of=None):
    cutoff, execution, clock_source = _evaluation_cutoff(as_of=as_of)
    cutoff_iso = cutoff.isoformat()
    records, matching_records, report = _load_record_bundle_meta(
        db, league, roster=roster, start=start, end=end, model=model, scoring=scoring,
        min_lead_hours=min_lead_hours, game_resolver=game_resolver,
        as_of=cutoff_iso)
    try:
        threshold_meta = _threshold_metadata(db, league, scoring=scoring)
    except sqlite3.Error:
        threshold_meta = []
    result = summarise(league, records, threshold_meta, min_lead_hours=min_lead_hours,
                       revision_records=matching_records, report=report, roster=roster)
    query = "SELECT COUNT(*) FROM scorecard_inputs WHERE league=? AND draws_expired_at IS NOT NULL"
    args = [league]
    if roster is not None:
        query += " AND roster=?"
        args.append(str(roster))
    if start is not None:
        query += " AND date>=?"
        args.append(start)
    if end is not None:
        query += " AND date<=?"
        args.append(end)
    if model is not None:
        query += " AND model_version=?"
        args.append(model)
    if scoring is not None:
        query += " AND scoring_version=?"
        args.append(scoring)
    try:
        result["expiredDrawInputs"] = db.execute(query, args).fetchone()[0]
    except sqlite3.Error:
        result["expiredDrawInputs"] = 0
    input_groups = _input_expiry_groups(
        db, league, roster=roster, start=start, end=end, model=model, scoring=scoring)
    expired_entries, coverage = _coverage_diagnostics(league, records, input_groups)
    result["expiredDrawByScoringModel"] = expired_entries
    result["coverageByScoringModel"] = coverage
    covered_scoring = {entry["scoringVersion"]
                       for entry in result["matchedComparisonCoverage"]}
    expired_by_scoring = defaultdict(list)
    for (_roster_id, scoring_version, model_version), (_total, expired) in input_groups.items():
        if expired > 0:
            expired_by_scoring[scoring_version].append(model_version)
    for scoring_version in sorted(set(expired_by_scoring) - covered_scoring):
        model_versions = sorted(set(expired_by_scoring[scoring_version]))
        result["matchedComparisonCoverage"].append(_coverage_comparison_entry(
            scoring_version, model_versions, league=league, roster=roster,
            excluded_reason={"drawsExpired": len(model_versions)}))
    result["matchedComparisonCoverage"].sort(key=lambda entry: entry["scoringVersion"])
    # Keep the historical physical-retention fields for compatibility while
    # exposing exact distribution availability separately.
    result["drawsComplete"] = result["expiredDrawInputs"] == 0
    result["drawsStatus"] = ("available" if result["drawsComplete"]
                             else "partial_draws_expired")
    result["distributionEvidenceComplete"] = result.get("unavailableDraws", 0) == 0
    result.update({
        "evaluationCutoff": cutoff_iso,
        "asOf": cutoff_iso,
        "evaluationClock": clock_source,
        "evaluationExecutedAt": execution.isoformat(),
        "historicalView": bool(cutoff < execution),
        "readOnly": True,
    })
    return result
