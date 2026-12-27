"""Shared as-of Lock-In final resolution and outcome classification (A18b).

The live Lock-In finalizer (:mod:`fantasy_projections.lock_in`) and the replay
resolver (:mod:`fantasy_projections.form_replay`) both call
:func:`resolve_final_game` so a decision grade uses exactly one cutoff,
schedule resolution, appearance-revision lookup and A17a outcome/scoring
classifier.  The supplied finalization timestamp (``now_iso``) is meaningful:

* appearance bytes are resolved through A13a :mod:`revision_store` at
  ``now_iso``; a final first observed later stays pending and a superseded
  revision is used when a later correction was not observable yet;
* actual schedule/boundary resolution uses ``schedule.resolve_game(...,
  actual=True, as_of=now_iso)`` so later schedule corrections do not leak
  into an earlier grade;
* a future claimed decision or future-observed linked evidence is rejected;
* A17a :func:`result_evidence.classify_result` determines played/DNP/unknown/
  corrupt state and whether scoring evidence is authoritative or provisional;
* A14a final-coverage completion timestamps are honored when available.

The resolver never mutates decision, evidence, result, appearance or schedule
rows; result persistence and append-only idempotency remain in the callers.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone

from . import grading_evidence, result_evidence, revision_store, schedule as schedule_model

RESOLVER_VERSION = "b02-final-resolution-2"
GRADING_SELECTION_VERSION = "c09-final-completion-grading-1"
AS_OF_SEMANTICS = {
    "version": RESOLVER_VERSION,
    "appearanceRevisionResolver": "a13a-revision-store-1",
    "finalCoverageResolver": "b02-final-coverage-history-2",
    "outcomeClassifier": result_evidence.CLASSIFIER_VERSION,
    "scheduleResolution": "actual_as_of_cutoff",
    "staleResultPolicy": "append_only_revision_at_later_availability",
}
# Additive top-level result keys that did not exist before A18b.  They are
# ignored when comparing a newly computed payload against a pre-A18b stored
# result so re-finalizing an unchanged legacy grade stays idempotent.
ADDITIVE_RESULT_KEYS = (
    "resolverVersion",
    "responseSemantics",
    "decisionEvidence",
    "outcomeEvidenceSummary",
    "scoringEvidenceSummary",
)
ADDITIVE_GAME_KEYS = (
    "resolverVersion",
    "resultState",
    "outcomeEvidence",
    "scoringStatus",
    "scoringReason",
    "gradeAvailability",
    "gradeStatus",
    "outcomeAuthoritative",
    "authoritative",
    "authoritativeFpts",
    "provisionalFpts",
    "computedFpts",
    "scoringError",
    "appearancePresent",
    "appearanceResolutionStatus",
    "appearanceResolutionReason",
    "appearanceKnownFrom",
    "appearanceKnownUntil",
    "appearanceRevisionId",
    "appearanceBodySha256",
    "appearanceSource",
    "appearanceVerified",
    "observationPending",
    "verifiedCompletion",
    "completionPending",
    "finalRevision",
    "dateChanged",
    "weekChanged",
    "tipoffChanged",
    "sameWeekVerifiedMove",
    "crossWeekVerifiedMove",
    "moveVerified",
    "ambiguousEligibility",
    "scoringEvidence",
)
AUTHORITATIVE_ELIGIBILITY_SOURCES = frozenset({
    "nba_official_record", "nba_official_schedule", "nba_official_final",
    "sleeper_verified", "sleeper_matchup_calendar",
})
ROOTED_ELIGIBILITY_SOURCES = frozenset({
    "saved_snapshot_week", "saved_schedule_week",
})
PENDING_COMPLETION_SENTINEL = "verified_completion_not_yet_observed"


class FinalizationCutoffError(ValueError):
    """Raised when finalization is requested before a decision/evidence exists."""

    def __init__(self, message, *, code="FINALIZATION_CUTOFF_VIOLATION", detail=None):
        self.code = code
        self.detail = detail
        super().__init__(message)


# ---------------------------------------------------------------------------
# Cutoff validation and shared canonical views


def parse_finalization_cutoff(value, label="now"):
    """Parse a timezone-qualified ISO timestamp to an aware UTC datetime."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        text = value.strip()
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError(
                f"{label} must be a timezone-qualified ISO 8601 timestamp"
            ) from error
    else:
        raise ValueError(f"{label} must be a timezone-qualified ISO 8601 timestamp")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{label} needs an explicit timezone")
    return parsed.astimezone(timezone.utc)


def _parse_optional_ts(value):
    if value in (None, ""):
        return None
    try:
        return parse_finalization_cutoff(str(value), "timestamp")
    except ValueError:
        return None


def _linked_evidence_observations(db, decision):
    """Return ``(evidence_id, observedAt)`` rows linked to a decision."""
    observations = []
    seen = set()
    evidence = decision.get("evidence") if isinstance(decision, dict) else None
    records = []
    if isinstance(evidence, dict):
        if isinstance(evidence.get("evidenceRecords"), list):
            records.extend(evidence["evidenceRecords"])
        if isinstance(evidence.get("evidenceRecord"), dict):
            records.append(evidence["evidenceRecord"])
    for record in records:
        if not isinstance(record, dict):
            continue
        evidence_id = record.get("evidenceId")
        observed_at = record.get("observedAt")
        if observed_at is None:
            continue
        key = (evidence_id, observed_at)
        if key in seen:
            continue
        seen.add(key)
        observations.append((evidence_id, observed_at))
    if db is not None:
        evidence_ids = []
        if isinstance(decision, dict):
            if isinstance(decision.get("evidenceRecordIds"), list):
                evidence_ids.extend(decision["evidenceRecordIds"])
            if isinstance(evidence, dict) and isinstance(
                    evidence.get("evidenceRecordIds"), list):
                evidence_ids.extend(evidence["evidenceRecordIds"])
        if evidence_ids:
            try:
                placeholders = ",".join("?" for _ in evidence_ids)
                rows = db.execute(
                    "SELECT evidence_id, observed_at FROM lock_in_evidence_records "
                    f"WHERE evidence_id IN ({placeholders})",
                    [str(item) for item in evidence_ids],
                ).fetchall()
            except sqlite3.Error:
                rows = []
            for evidence_id, observed_at in rows:
                key = (evidence_id, observed_at)
                if key in seen:
                    continue
                seen.add(key)
                observations.append((evidence_id, observed_at))
    return observations


def validate_finalization_cutoff(db, decision, now_iso):
    """Reject a future claimed decision or future-observed linked evidence.

    Retrospective entries recorded locally after the game remain valid: the
    actual ``recordedAt`` is preserved and reported as retrospective evidence,
    but ``now_iso`` must not precede the decision being finalized or the source
    observation time of any evidence relied upon.
    """
    cutoff = parse_finalization_cutoff(now_iso, "now")
    if isinstance(decision, dict):
        decision_at = _parse_optional_ts(decision.get("decisionAt"))
        if decision_at is not None and decision_at > cutoff:
            raise FinalizationCutoffError(
                f"decisionAt {decision.get('decisionAt')} is after finalization "
                f"cutoff {cutoff.isoformat()}; a future decision cannot be "
                "finalized as of an earlier cutoff",
                code="FINALIZATION_BEFORE_DECISION",
                detail={"decisionAt": decision.get("decisionAt"),
                        "cutoff": cutoff.isoformat()},
            )
        for evidence_id, observed_at in _linked_evidence_observations(db, decision):
            observed = _parse_optional_ts(observed_at)
            if observed is not None and observed > cutoff:
                raise FinalizationCutoffError(
                    f"linked evidence {evidence_id} observedAt {observed_at} is "
                    f"after finalization cutoff {cutoff.isoformat()}; future "
                    "evidence cannot be used at an earlier cutoff",
                    code="FINALIZATION_BEFORE_EVIDENCE_OBSERVATION",
                    detail={"evidenceId": evidence_id, "observedAt": observed_at,
                            "cutoff": cutoff.isoformat()},
                )
    return cutoff


def decision_evidence_summary(decision):
    """Compact, explicit A18a evidence status for finalization payloads."""
    if not isinstance(decision, dict):
        return None
    evidence = decision.get("evidence")
    if not isinstance(evidence, dict):
        # Decisions read through legacy/raw dicts without evidence are marked
        # legacy_unverified instead of being treated as verified.
        evidence = {}
    classification = evidence.get("classification") or {}
    verification = evidence.get("verification") or {}
    eligibility = evidence.get("prospectiveEligibility") or {}
    actual_record = evidence.get("actualRecord") or {}
    claimed = evidence.get("claimed") or {}
    timing_class = (
        decision.get("timingClass")
        or classification.get("timingClass")
        or ("unknown_legacy" if not evidence else None)
    )
    evidence_class = (
        decision.get("evidenceClass")
        or classification.get("evidenceClass")
        or ("legacy_unverified" if not evidence else None)
    )
    verification_status = (
        decision.get("verificationStatus")
        or verification.get("status")
        or ("legacy_unverified" if not evidence else None)
    )
    verification_class = (
        decision.get("verificationClass")
        or verification.get("class")
        or ("legacy_unverified" if not evidence else None)
    )
    return {
        "evidenceVersion": evidence.get("version")
        or decision.get("evidenceVersion"),
        "evidenceClass": evidence_class,
        "timingClass": timing_class,
        "verificationStatus": verification_status,
        "verificationClass": verification_class,
        "retrospective": timing_class == "retrospective",
        "contemporaneous": timing_class == "contemporaneous",
        "selfReported": verification_class in {"self_reported", "self_reported_unverified"}
        or verification_status == "self_reported_unverified",
        "authoritativeVerified": bool(
            decision.get("authoritativeVerified")
            if decision.get("authoritativeVerified") is not None
            else verification.get("authoritativeVerified", False)
        ),
        "excludedFromEvidence": bool(
            decision.get("excludedFromEvidence")
            if decision.get("excludedFromEvidence") is not None
            else classification.get("excluded", False)
        ),
        "prospectiveEligible": bool(
            decision.get("prospectiveEligible")
            if decision.get("prospectiveEligible") is not None
            else eligibility.get("eligible", False)
        ),
        "authoritativeProspectiveEligible": bool(
            decision.get("authoritativeProspectiveEligible")
            if decision.get("authoritativeProspectiveEligible") is not None
            else eligibility.get("authoritativeEligible", False)
        ),
        "prospectiveBlockers": list(
            decision.get("prospectiveBlockers")
            or eligibility.get("blockers") or []
        ),
        "groupKey": decision.get("groupKey") or evidence.get("groupKey"),
        "evidenceRevision": (
            decision.get("evidenceRevision")
            if decision.get("evidenceRevision") is not None
            else evidence.get("persistedRevision")
        ),
        "evidenceRevisionCount": (
            decision.get("evidenceRevisionCount")
            if decision.get("evidenceRevisionCount") is not None
            else len(decision.get("evidenceHistory") or [])
        ),
        "evidencePersisted": bool(
            decision.get("evidencePersisted")
            if decision.get("evidencePersisted") is not None
            else evidence.get("persisted", False)
        ),
        "legacy": bool(
            evidence.get("legacy")
            or evidence_class == "legacy_unverified"
            or not evidence
        ),
        "evidenceRecordIds": list(
            decision.get("evidenceRecordIds")
            or evidence.get("evidenceRecordIds") or []
        ),
        "claimedDecisionAt": claimed.get("decisionAt") or decision.get("decisionAt"),
        "actualRecordedAt": actual_record.get("recordedAt")
        or decision.get("recordedAt"),
    }


def outcome_evidence_summary(classification):
    """Compact JSON-safe view of an A17a classification for result payloads."""
    if not isinstance(classification, dict):
        return None
    scoring = classification.get("scoring") or {}
    grade = classification.get("grade") or {}
    appearance = classification.get("appearance") or {}
    status_mapping = classification.get("status") or {}
    observation = classification.get("observation") or {}
    return {
        "classifierVersion": classification.get("classifierVersion"),
        "resultState": classification.get("resultState"),
        "stateLabel": classification.get("stateLabel"),
        "appearanceStatus": appearance.get("status"),
        "verifiedPlayed": bool(appearance.get("verifiedPlayed")),
        "verifiedDnp": bool(appearance.get("verifiedDnp")),
        "documentedNonappearance": bool(appearance.get("documentedNonappearance")),
        "minutes": appearance.get("minutes"),
        "originalStatus": classification.get("originalStatus"),
        "source": classification.get("source"),
        "sourceCanonical": classification.get("sourceCanonical"),
        "statusCanonical": status_mapping.get("canonicalStatus"),
        "statusDocumented": bool(status_mapping.get("documented")),
        "observation": {
            "knownFrom": observation.get("knownFrom"),
            "revisionKnownFrom": observation.get("revisionKnownFrom"),
            "knownUntil": observation.get("knownUntil"),
            "hash": observation.get("hash"),
            "recordHash": observation.get("recordHash"),
            "date": observation.get("date"),
            "game": observation.get("game"),
            "player": observation.get("player"),
            "source": observation.get("source"),
            "sourceCanonical": observation.get("sourceCanonical"),
            "originalStatus": observation.get("originalStatus"),
            "rawStatus": observation.get("rawStatus"),
            "recordStatus": observation.get("recordStatus"),
        },
        "observationRevision": classification.get("observationRevision"),
        "scoringStatus": scoring.get("status"),
        "scoringReason": scoring.get("reason"),
        "requiredInputs": list(scoring.get("requiredInputs") or []),
        "missingInputs": list(scoring.get("missingInputs") or []),
        "invalidInputs": list(scoring.get("invalidInputs") or []),
        "disciplineRequired": scoring.get("disciplineRequired"),
        "disciplineVerified": scoring.get("disciplineVerified"),
        "disciplineUnverified": bool(scoring.get("disciplineUnverified")),
        "provisionalFpts": scoring.get("provisionalFpts"),
        "computedFpts": scoring.get("computedFpts"),
        "authoritativeFpts": scoring.get("authoritativeFpts"),
        "authoritativeFptsSource": scoring.get("authoritativeFptsSource"),
        "postedTotalEvidence": copy.deepcopy(scoring.get("postedTotalEvidence")),
        "gradeAvailability": grade.get("availability"),
        "gradeStatus": grade.get("status"),
        "authoritativeEligible": bool(grade.get("authoritativeEligible")),
        "provisionalSummaryEligible": bool(grade.get("provisionalSummaryEligible")),
        "pending": bool(grade.get("pending")),
        "excludedNonappearance": bool(grade.get("excludedNonappearance")),
        "reason": grade.get("reason"),
        "reasons": list(grade.get("reasons") or classification.get("reasons") or []),
        "evidenceKey": classification.get("evidenceKey"),
        "evidenceFingerprint": classification.get("evidenceFingerprint"),
    }


def scoring_evidence_summary(game_results):
    """Summarize per-game authoritative/provisional/pending scoring evidence."""
    scoring_counts = {}
    outcome_counts = {}
    availability_counts = {}
    authoritative_games = []
    provisional_games = []
    unavailable_games = []
    pending_games = []
    for entry in game_results or []:
        if not isinstance(entry, dict):
            continue
        game_id = entry.get("gameId")
        result_state = entry.get("resultState")
        scoring_status = entry.get("scoringStatus")
        availability = entry.get("gradeAvailability")
        if result_state:
            outcome_counts[result_state] = outcome_counts.get(result_state, 0) + 1
        if scoring_status:
            scoring_counts[scoring_status] = scoring_counts.get(scoring_status, 0) + 1
        if availability:
            availability_counts[availability] = (
                availability_counts.get(availability, 0) + 1)
        if entry.get("outcomeAuthoritative"):
            authoritative_games.append(game_id)
        elif entry.get("status") == "played" and availability == "provisional_summary_only":
            provisional_games.append(game_id)
        elif entry.get("status") == "played" and (
                entry.get("scoringStatus") or "").startswith("unavailable"):
            unavailable_games.append(game_id)
        elif result_state in {"unknown_incomplete", "corrupt_contradictory",
                              "missing_final"} or entry.get("observationPending"):
            pending_games.append(game_id)
    return {
        "classifierVersion": result_evidence.CLASSIFIER_VERSION,
        "scoringStatusCounts": dict(sorted(scoring_counts.items())),
        "outcomeStateCounts": dict(sorted(outcome_counts.items())),
        "gradeAvailabilityCounts": dict(sorted(availability_counts.items())),
        "authoritativeGameIds": [gid for gid in authoritative_games if gid is not None],
        "provisionalGameIds": [gid for gid in provisional_games if gid is not None],
        "unavailableGameIds": [gid for gid in unavailable_games if gid is not None],
        "pendingGameIds": [gid for gid in pending_games if gid is not None],
        "allPlayedAuthoritative": bool(
            not provisional_games and not unavailable_games
            and not pending_games),
    }


# ---------------------------------------------------------------------------
# As-of appearance and final-completion resolution


def _table_exists(db, name):
    try:
        return bool(db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (str(name),),
        ).fetchone())
    except sqlite3.Error:
        return False


def _raw_appearance_fallback(db, game_id, player_id, cutoff):
    """Detect a corrupt/unreadable current row the revision loader skipped."""
    try:
        row = db.execute(
            "SELECT body, known_from, date FROM appearances WHERE game=? AND player=?",
            (str(game_id), str(player_id)),
        ).fetchone()
    except sqlite3.OperationalError:
        try:
            legacy = db.execute(
                "SELECT body, date FROM appearances WHERE game=? AND player=?",
                (str(game_id), str(player_id)),
            ).fetchone()
        except sqlite3.Error:
            legacy = None
        row = (legacy[0], None, legacy[1]) if legacy is not None else None
    except sqlite3.Error:
        return None
    if row is None:
        return None
    body, known_from, day = row
    raw_bytes = body if isinstance(body, (bytes, bytearray)) else bytes(body or b"")
    raw_hash = hashlib.sha256(raw_bytes).hexdigest() if raw_bytes else None
    known_dt = _parse_optional_ts(known_from)
    if known_dt is not None and known_dt > cutoff:
        return None
    try:
        decoded = revision_store.unpack(body)
    except Exception as error:  # noqa: BLE001 - corrupt stored body is evidence
        return {
            "status": "corrupt",
            "gameId": str(game_id),
            "appearance": None,
            "decodeError": f"{type(error).__name__}: {error}",
            "knownFrom": known_from or None,
            "knownUntil": None,
            "revisionId": None,
            "bodySha256": revision_store.body_digest({"raw": str(body)[:200]}),
            "rawBodySha256": raw_hash,
            "date": day,
            "source": "appearance",
            "verified": False,
            "legacyBlank": not bool(known_from and str(known_from).strip()),
            "resolutionStatus": "corrupt",
            "resolutionReason": "FINAL_BODY_DECODE_FAILED",
        }
    if isinstance(decoded, dict):
        decoded = dict(decoded)
        decoded.setdefault("game", str(game_id))
        decoded.setdefault("player", str(player_id))
        return {
            "status": "available",
            "gameId": str(game_id),
            "appearance": decoded,
            "decodeError": None,
            "knownFrom": known_from or None,
            "knownUntil": None,
            "revisionId": None,
            "bodySha256": revision_store.body_digest(decoded),
            "rawBodySha256": raw_hash,
            "date": day,
            "source": "appearance",
            "verified": False,
            "legacyBlank": not bool(known_from and str(known_from).strip()),
            "resolutionStatus": "available",
            "resolutionReason": None,
        }
    return {
        "status": "corrupt",
        "gameId": str(game_id),
        "appearance": None,
        "decodeError": "stored appearance body is not a mapping",
        "knownFrom": known_from or None,
        "knownUntil": None,
        "revisionId": None,
        "bodySha256": None,
        "rawBodySha256": raw_hash,
        "date": day,
        "source": "appearance",
        "verified": False,
        "legacyBlank": not bool(known_from and str(known_from).strip()),
        "resolutionStatus": "corrupt",
        "resolutionReason": "FINAL_BODY_NOT_A_MAPPING",
    }


def resolve_appearance_at(db, game_ids, player_id, as_of, *, resolver=None):
    """Resolve the appearance revision observable at ``as_of`` (A13a store).

    Candidate game IDs are checked in order (a verified renamed game ID first,
    then the originally requested ID).  The latest eligible revision whose
    known-from interval covers ``as_of`` is returned; a revision first known
    after the cutoff is never substituted.
    """
    cutoff = (as_of if isinstance(as_of, datetime)
              else parse_finalization_cutoff(as_of, "asOf"))
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=timezone.utc)
    cutoff = cutoff.astimezone(timezone.utc)
    if db is None and resolver is None:
        return {
            "status": "missing",
            "gameId": str(game_ids[0]) if game_ids else None,
            "appearance": None,
            "decodeError": None,
            "knownFrom": None,
            "knownUntil": None,
            "revisionId": None,
            "bodySha256": None,
            "date": None,
            "source": None,
            "verified": False,
            "legacyBlank": False,
            "backdated": False,
            "current": False,
            "resolutionStatus": "missing",
            "resolutionReason": revision_store.REASON_NO_EVIDENCE,
            "futureUnknown": False,
            "expired": False,
            "missing": True,
            "firstKnownFrom": None,
            "expiredHistory": [],
        }
    if resolver is None:
        try:
            resolver = revision_store.RevisionResolver(
                db, kinds=(revision_store.APPEARANCE,))
        except Exception:  # noqa: BLE001 - legacy schema without sidecar tables
            resolver = None
    first_absent = None
    for game_id in game_ids:
        game_id = str(game_id)
        try:
            resolved = (resolver.resolve(
                revision_store.APPEARANCE, game_id, str(player_id), cutoff)
                if resolver is not None else None)
        except Exception:  # noqa: BLE001 - fall through to raw row check
            resolved = None
        if resolved and resolved.get("status") == revision_store.STATUS_AVAILABLE:
            raw_bytes = resolved.get("bodyBytes")
            if not isinstance(raw_bytes, (bytes, bytearray)):
                raw_bytes = None
            raw_hash = (hashlib.sha256(bytes(raw_bytes)).hexdigest()
                        if raw_bytes else resolved.get("bodySha256"))
            return {
                "status": "available",
                "gameId": game_id,
                "appearance": resolved.get("body"),
                "decodeError": None,
                "knownFrom": resolved.get("knownFrom"),
                "knownUntil": resolved.get("knownUntil"),
                "revisionId": resolved.get("revisionId"),
                "bodySha256": resolved.get("bodySha256"),
                "rawBodySha256": raw_hash,
                "date": resolved.get("date"),
                "source": resolved.get("source"),
                "verified": bool(resolved.get("verified")),
                "legacyBlank": bool(resolved.get("legacyBlank")),
                "backdated": bool(resolved.get("backdated")),
                "current": bool(resolved.get("current")),
                "resolutionStatus": resolved.get("status"),
                "resolutionReason": resolved.get("reason"),
                "futureUnknown": False,
                "expired": False,
                "missing": False,
                "firstKnownFrom": resolved.get("firstKnownFrom"),
                "expiredHistory": list(resolved.get("expiredHistory") or []),
            }
        raw = _raw_appearance_fallback(db, game_id, str(player_id), cutoff)
        if raw is not None:
            return {
                **raw,
                "futureUnknown": False,
                "expired": False,
                "missing": False,
                "firstKnownFrom": (resolved or {}).get("firstKnownFrom"),
                "expiredHistory": list((resolved or {}).get("expiredHistory") or []),
            }
        if first_absent is None:
            first_absent = {
                "status": (resolved or {}).get("status") or "missing",
                "gameId": game_id,
                "appearance": None,
                "decodeError": None,
                "knownFrom": None,
                "knownUntil": None,
                "revisionId": None,
                "bodySha256": None,
                "rawBodySha256": None,
                "date": None,
                "source": None,
                "verified": False,
                "legacyBlank": False,
                "backdated": False,
                "current": False,
                "resolutionStatus": (resolved or {}).get("status") or "missing",
                "resolutionReason": (resolved or {}).get("reason"),
                "futureUnknown": bool((resolved or {}).get("futureUnknown")),
                "expired": bool((resolved or {}).get("expired")),
                "missing": bool((resolved or {}).get("missing", True)),
                "firstKnownFrom": (resolved or {}).get("firstKnownFrom"),
                "expiredHistory": list((resolved or {}).get("expiredHistory") or []),
            }
    return first_absent or {
        "status": "missing",
        "gameId": str(game_ids[0]) if game_ids else None,
        "appearance": None,
        "decodeError": None,
        "knownFrom": None,
        "knownUntil": None,
        "revisionId": None,
        "bodySha256": None,
        "rawBodySha256": None,
        "date": None,
        "source": None,
        "verified": False,
        "legacyBlank": False,
        "backdated": False,
        "current": False,
        "resolutionStatus": "missing",
        "resolutionReason": revision_store.REASON_NO_EVIDENCE,
        "futureUnknown": False,
        "expired": False,
        "missing": True,
        "firstKnownFrom": None,
        "expiredHistory": [],
    }


def final_completion_at(db, game_id, player_id, as_of):
    """Check verified-final/completion evidence as of ``as_of`` (B02).

    Delegates to the shared chronological coverage resolver: only coverage
    state known by ``as_of`` is selected, an identical later re-fetch keeps
    the original completion availability, and a later correction does not
    replace earlier applicable evidence.  Missing/minimal schemas fall back
    conservatively to the current coverage row (older tests remain supported).
    """
    cutoff = (as_of if isinstance(as_of, datetime)
              else parse_finalization_cutoff(as_of, "asOf"))
    result = {
        "checked": False,
        "present": False,
        "verifiedFinal": False,
        "blocksScoring": False,
        "reason": None,
        "finalKnownFrom": None,
        "finalSource": None,
        "finalRevision": None,
        "coverageStatus": None,
        "playerCoverage": None,
    }
    if db is None:
        return result
    try:
        from . import final_coverage
    except Exception:
        final_coverage = None
    if final_coverage is not None:
        try:
            resolved = final_coverage.resolve_at(
                db, game_id, player_id, cutoff)
        except (sqlite3.Error, ValueError):
            resolved = None
        if resolved is not None:
            blocks = bool(resolved.get("blocksScoring"))
            return {
                "checked": bool(resolved.get("checked")),
                "present": bool(resolved.get("present")),
                "verifiedFinal": bool(resolved.get("verifiedFinal")),
                "blocksScoring": blocks,
                "reason": resolved.get("completionReason") if blocks else None,
                "finalKnownFrom": resolved.get("finalKnownFrom"),
                "finalSource": resolved.get("finalSource"),
                "finalRevision": resolved.get("finalRevision"),
                "coverageStatus": resolved.get("coverageStatus"),
                "playerCoverage": resolved.get("playerCoverage"),
                "finalObservedAt": resolved.get("finalObservedAt"),
                "finalStatus": resolved.get("finalStatus"),
                "stateRevision": resolved.get("stateRevision"),
                "coverageRevision": resolved.get("stateRevision"),
                "stateDigest": resolved.get("stateDigest"),
                "availabilityFrom": resolved.get("availabilityFrom"),
                "availabilityUntil": resolved.get("availabilityUntil"),
                "availabilityKnown": resolved.get("availabilityKnown"),
                "availabilityBasis": resolved.get("availabilityBasis"),
                "legacy": bool(resolved.get("legacy")),
                "knownAtCutoff": bool(resolved.get("knownAtCutoff")),
                "futureKnown": bool(resolved.get("futureKnown")),
                "sourceTable": resolved.get("sourceTable"),
            }
    # Defensive fallback for isolated callers without final_coverage.py.
    if not _table_exists(db, "final_game_coverage"):
        return result
    try:
        row = db.execute(
            "SELECT * FROM final_game_coverage WHERE game=?", (str(game_id),),
        ).fetchone()
    except sqlite3.Error:
        return result
    if row is None:
        return result
    columns = [item[0] for item in db.execute(
        "SELECT * FROM final_game_coverage LIMIT 0").description]
    data = dict(zip(columns, row))
    result.update({
        "checked": True, "present": True,
        "verifiedFinal": bool(data.get("verified_final")) and not bool(data.get("stale")),
        "finalKnownFrom": data.get("final_known_from"),
        "finalSource": data.get("final_source"),
        "finalRevision": data.get("final_revision"),
        "coverageStatus": data.get("coverage_status"),
    })
    if not result["verifiedFinal"]:
        return result
    completion_text = data.get("final_known_from") or data.get("final_observed_at")
    completion_dt = _parse_optional_ts(completion_text)
    if completion_dt is None or completion_dt > cutoff:
        result.update({"blocksScoring": True,
                       "reason": PENDING_COMPLETION_SENTINEL})
        return result
    if _table_exists(db, "final_player_coverage"):
        try:
            prow = db.execute(
                "SELECT * FROM final_player_coverage WHERE game=? AND player=?",
                (str(game_id), str(player_id))).fetchone()
        except sqlite3.Error:
            prow = None
        if prow is not None:
            pcols = [item[0] for item in db.execute(
                "SELECT * FROM final_player_coverage LIMIT 0").description]
            pdata = dict(zip(pcols, prow))
            result["playerCoverage"] = {
                "available": bool(pdata.get("available")),
                "status": pdata.get("status_canonical") or pdata.get("status"),
                "resultState": pdata.get("result_state"),
                "boxComplete": bool(pdata.get("box_complete")),
            }
            if not pdata.get("available"):
                result.update({"blocksScoring": True,
                               "reason": "verified_final_missing_player_status"})
    return result


# ---------------------------------------------------------------------------
# C09 shared final-completion / grading-evidence selection

_COMPLETION_PROVENANCE_KEYS = (
    "checked", "present", "verifiedFinal", "blocksScoring", "reason",
    "finalKnownFrom", "finalSource", "finalRevision", "coverageStatus",
    "playerCoverage", "finalObservedAt", "finalStatus", "stateRevision",
    "coverageRevision", "stateDigest", "availabilityFrom", "availabilityUntil",
    "availabilityKnown", "availabilityBasis", "legacy", "knownAtCutoff",
    "futureKnown", "sourceTable",
)


def _completion_history_rows(db, game_id):
    try:
        from . import final_coverage
        history = final_coverage.coverage_history(db, game=game_id)
    except Exception:  # noqa: BLE001 - legacy/minimal database fallback
        return []
    rows = history.get("game") if isinstance(history, dict) else None
    return [dict(row) for row in (rows or []) if isinstance(row, dict)]


def _player_coverage_summary(db, game_id, player_id, cutoff_iso,
                             required_players, game_source_table):
    """Resolve player coverage for an earlier verified state (B02 contract)."""
    try:
        from . import final_coverage
        resolved = final_coverage.FinalCoverageResolver(db).resolve_player(
            str(game_id), str(player_id), cutoff_iso)
    except Exception:  # noqa: BLE001
        resolved = None
    if not isinstance(resolved, dict):
        return None, (
            "verified_final_missing_player_status"
            if str(player_id) in {str(item) for item in (required_players or ())}
            else None)
    known = bool(resolved.get("knownAtCutoff"))
    present = bool(resolved.get("present"))
    source_table = resolved.get("sourceTable")
    usable = known or (source_table == "current" and present)
    coverage = {
        "available": bool(resolved.get("available")),
        "status": resolved.get("statusCanonical") or resolved.get("status"),
        "resultState": resolved.get("resultState"),
        "boxComplete": bool(resolved.get("boxComplete")),
        "statusComplete": bool(resolved.get("statusComplete")),
        "stateRevision": resolved.get("stateRevision"),
        "availableFrom": resolved.get("availabilityFrom"),
        "legacy": resolved.get("legacy"),
        "availabilityBasis": resolved.get("availabilityBasis"),
        "sourceTable": source_table,
    } if (known or present) else None
    if usable:
        if not resolved.get("available"):
            return coverage, "verified_final_missing_player_status"
        return coverage, None
    if (str(game_source_table or "revisions") == "revisions"
            and str(player_id) in {
                str(item) for item in (required_players or ())}):
        return coverage, "verified_final_missing_player_status"
    return coverage, None


def _failed_refetch_fallback(db, game_id, player_id, cutoff, completion):
    """Recover an earlier still-valid verified final after a failed re-fetch."""
    if not completion.get("present") or completion.get("verifiedFinal"):
        return None
    if completion.get("legacy"):
        return None
    rows = _completion_history_rows(db, game_id)
    if not rows:
        return None
    selected_revision = completion.get("stateRevision")
    selected_row = next(
        (row for row in rows
         if row.get("state_revision") == selected_revision), None)
    change_reason = str((selected_row or {}).get("change_reason")
                        or completion.get("changeReason") or "")
    stale_reason = str((selected_row or {}).get("stale_reason")
                       or completion.get("staleReason") or "")
    failed = (str(completion.get("coverageStatus") or "").lower() == "failed"
              or change_reason.startswith("attempt_failed")
              or stale_reason == "previous_attempt_failed")
    if not failed:
        return None
    earlier_rows = []
    for row in rows:
        start = _parse_optional_ts(row.get("available_from"))
        if start is None or start > cutoff:
            continue
        if (selected_row is not None
                and row.get("state_revision") == selected_row.get(
                    "state_revision")):
            continue
        if (int(row.get("verified_final") or 0)
                and not int(row.get("stale") or 0)):
            earlier_rows.append((start, row))
    if not earlier_rows:
        return None
    earlier_rows.sort(key=lambda item: item[0])
    earlier = earlier_rows[-1][1]
    required_players = earlier.get("required_players") or ()
    player_cov, player_block = _player_coverage_summary(
        db, game_id, player_id, cutoff.isoformat(), required_players,
        "revisions")
    final_known = (earlier.get("final_known_from")
                   or earlier.get("final_observed_at"))
    completion_dt = _parse_optional_ts(final_known)
    blocks = False
    reason = None
    if completion_dt is None or completion_dt > cutoff:
        blocks = True
        reason = PENDING_COMPLETION_SENTINEL
    elif player_block is not None:
        blocks = True
        reason = player_block
    fallback = {
        "applied": True,
        "failedAttemptStateRevision": completion.get("stateRevision"),
        "failedAttemptCoverageStatus": completion.get("coverageStatus"),
        "failedAttemptChangeReason": change_reason or None,
        "failedAttemptStaleReason": stale_reason or None,
        "failedAttemptObservedAt": completion.get("finalObservedAt"),
        "effectiveStateRevision": earlier.get("state_revision"),
        "effectiveAvailableFrom": earlier.get("available_from"),
        "effectiveFinalKnownFrom": final_known,
        "effectiveFinalRevision": earlier.get("final_revision"),
    }
    effective = {
        "checked": True,
        "present": True,
        "verifiedFinal": True,
        "blocksScoring": blocks,
        "reason": reason,
        "finalKnownFrom": final_known,
        "finalSource": earlier.get("final_source"),
        "finalRevision": earlier.get("final_revision"),
        "coverageStatus": earlier.get("coverage_status"),
        "playerCoverage": player_cov,
        "finalObservedAt": earlier.get("final_observed_at"),
        "finalStatus": earlier.get("final_status"),
        "stateRevision": earlier.get("state_revision"),
        "coverageRevision": earlier.get("state_revision"),
        "stateDigest": earlier.get("state_digest"),
        "availabilityFrom": earlier.get("available_from"),
        "availabilityUntil": None,
        "availabilityKnown": bool(int(earlier.get("availability_known", 1))),
        "availabilityBasis": earlier.get("availability_basis"),
        "legacy": bool(earlier.get("legacy")),
        "knownAtCutoff": True,
        "futureKnown": False,
        "sourceTable": "revisions",
        "failedRefetchFallback": fallback,
    }
    return effective


def _classify_completion_selection(completion, *, legacy_absent,
                                   failed_fallback):
    """Map completion provenance to the C09 canonical state/reason labels."""
    if legacy_absent:
        return "absent_legacy", "none", None
    blocks = bool(completion.get("blocksScoring"))
    verified = bool(completion.get("verifiedFinal"))
    legacy = bool(completion.get("legacy"))
    coverage_status = str(completion.get("coverageStatus") or "").lower()
    if blocks:
        reason = completion.get("reason") or PENDING_COMPLETION_SENTINEL
        if reason == PENDING_COMPLETION_SENTINEL:
            return "pending_completion", "pending", reason
        if reason == "verified_final_missing_player_status":
            return "pending_player_coverage", "pending", reason
        return "pending_other", "pending", reason
    if verified:
        if failed_fallback and failed_fallback.get("applied"):
            return "complete_failed_refetch_fallback", "none", None
        return ("complete_legacy" if legacy else "complete"), "none", None
    if legacy:
        return "legacy_unverified", "unavailable", (
            "verified_final_legacy_unverified")
    if coverage_status == "stale" or completion.get("stale"):
        return "stale", "unavailable", "verified_final_stale"
    if coverage_status == "failed":
        return "failed", "unavailable", "verified_final_failed"
    if coverage_status == "incomplete":
        return "incomplete", "unavailable", "verified_final_incomplete"
    if coverage_status in {"postponed", "cancelled", "canceled", "scheduled",
                           "unknown", "in_progress"}:
        return "not_final", "unavailable", "verified_final_not_complete"
    return "unverified", "unavailable", "verified_final_unverified"


def _verified_completion_view(completion, state, reason, *,
                              legacy_absent, failed_fallback):
    view = {key: completion.get(key) for key in _COMPLETION_PROVENANCE_KEYS}
    view.update({
        "reason": reason,
        "blocksScoring": bool(completion.get("blocksScoring")),
        "completionState": state,
        "legacyAbsent": bool(legacy_absent),
        "legacyCoverage": bool(legacy_absent or completion.get("legacy")),
        "failedRefetchFallback": copy.deepcopy(failed_fallback),
    })
    return view


def resolve_completion_for_grading(db, game_id, player_id, as_of, *,
                                   allow_failed_refetch_fallback=True):
    """Canonical C09 completion/eligibility selection for grading consumers.

    Wraps the B02 as-of completion resolver with explicit state labels and
    distinguishes:
    * verified complete (including legacy explicit completion),
    * pending completion / missing player status surfaces (preserving the
      resolver's exact reason and state/final revision),
    * explicitly incomplete, stale, failed, disputed/non-final or unverified
      finals (blocking authoritative grades),
    * a failed later re-fetch with an earlier still-valid verified result
      (uses the earlier verified state and records the failed attempt), and
    * legacy absence of a coverage table/row (explicit legacy state).
    """
    cutoff = (as_of if isinstance(as_of, datetime)
              else parse_finalization_cutoff(as_of, "asOf"))
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=timezone.utc)
    cutoff = cutoff.astimezone(timezone.utc)
    cutoff_iso = cutoff.isoformat()
    game_id = str(game_id)
    player_id = None if player_id is None else str(player_id)
    completion = final_completion_at(db, game_id, player_id, cutoff)
    completion = dict(completion or {})
    coverage_table_present = (
        _table_exists(db, "final_game_coverage")
        or _table_exists(db, "final_game_coverage_revisions"))
    # Add raw change/stale provenance from the selected chronological state.
    if completion.get("present") and db is not None:
        rows = _completion_history_rows(db, game_id)
        selected_row = next(
            (row for row in rows
             if row.get("state_revision") == completion.get("stateRevision")),
            None)
        if selected_row is not None:
            completion.setdefault(
                "changeReason", selected_row.get("change_reason"))
            completion.setdefault(
                "staleReason", selected_row.get("stale_reason"))
            completion.setdefault("stale", bool(selected_row.get("stale")))
            completion.setdefault(
                "requiredPlayers", list(selected_row.get("required_players") or ()))
            completion.setdefault(
                "availablePlayers", list(selected_row.get("available_players") or ()))
            completion.setdefault(
                "missingPlayers", list(selected_row.get("missing_players") or ()))
    legacy_absent = (
        not bool(completion.get("checked"))
        and not bool(completion.get("present")))
    if (not legacy_absent and bool(completion.get("futureKnown"))
            and bool(completion.get("present"))
            and not bool(completion.get("verifiedFinal"))
            and not bool(completion.get("blocksScoring"))):
        # No coverage state was observable at the requested cutoff yet (only
        # a later non-final schedule/placeholder state exists). Treat it as
        # legacy absence so valid earlier appearance evidence remains usable
        # without leaking the later state.
        legacy_absent = True
    failed_fallback = None
    if (allow_failed_refetch_fallback and not legacy_absent
            and not completion.get("verifiedFinal")):
        effective = _failed_refetch_fallback(
            db, game_id, player_id, cutoff, completion)
        if effective is not None:
            failed_fallback = effective.get("failedRefetchFallback")
            completion = effective
    state, block_kind, reason = _classify_completion_selection(
        completion, legacy_absent=legacy_absent,
        failed_fallback=failed_fallback)
    verified_completion = _verified_completion_view(
        completion, state, reason, legacy_absent=legacy_absent,
        failed_fallback=failed_fallback)
    return {
        "selectionVersion": GRADING_SELECTION_VERSION,
        "gameId": game_id,
        "playerId": player_id,
        "asOf": cutoff_iso,
        "checked": bool(completion.get("checked")),
        "present": bool(completion.get("present")),
        "verifiedFinal": bool(completion.get("verifiedFinal")),
        "blocksScoring": bool(completion.get("blocksScoring")),
        "completionState": state,
        "completionReason": completion.get("reason"),
        "reason": reason,
        "blockKind": block_kind,
        "eligibleForGrading": block_kind == "none",
        "legacy": bool(completion.get("legacy") or legacy_absent),
        "legacyAbsent": bool(legacy_absent),
        "legacyCoverage": bool(legacy_absent or completion.get("legacy")),
        "coverageTablePresent": bool(coverage_table_present),
        "failedRefetchFallback": copy.deepcopy(failed_fallback),
        "completion": completion,
        "verifiedCompletion": verified_completion,
        "surfaceReason": reason,
        "surfaceRevision": {
            "stateRevision": completion.get("stateRevision"),
            "coverageRevision": completion.get("coverageRevision"),
            "finalRevision": completion.get("finalRevision"),
            "availabilityFrom": completion.get("availabilityFrom"),
            "failedAttemptStateRevision": (
                failed_fallback or {}).get("failedAttemptStateRevision"),
        },
    }


def completion_check_at(db, game_id, player_id, as_of, *,
                        allow_failed_refetch_fallback=True):
    """Compact normalized C09 completion check for label/consumer hooks.

    Consumers (C10a/C13/C15/C16/C04/C05) should treat
    ``eligibleForGrading``/``blockKind`` as the completion eligibility gate;
    ``blocksScoring`` preserves the underlying B02 resolver flag exactly.
    """
    selected = resolve_completion_for_grading(
        db, game_id, player_id, as_of,
        allow_failed_refetch_fallback=allow_failed_refetch_fallback)
    completion = selected.get("completion") or {}
    return {
        "contractVersion": GRADING_SELECTION_VERSION,
        "asOf": selected.get("asOf"),
        "gameId": selected.get("gameId"),
        "playerId": selected.get("playerId"),
        "checked": bool(selected.get("checked")),
        "present": bool(selected.get("present")),
        "verifiedFinal": bool(selected.get("verifiedFinal")),
        "blocksScoring": bool(selected.get("blocksScoring")),
        "eligibleForGrading": bool(selected.get("eligibleForGrading")),
        "blockKind": selected.get("blockKind"),
        "completionState": selected.get("completionState"),
        "reason": selected.get("reason"),
        "completionReason": selected.get("completionReason"),
        "legacy": bool(selected.get("legacy")),
        "legacyAbsent": bool(selected.get("legacyAbsent")),
        "legacyCoverage": bool(selected.get("legacyCoverage")),
        "coverageTablePresent": bool(selected.get("coverageTablePresent")),
        "finalKnownFrom": completion.get("finalKnownFrom"),
        "finalObservedAt": completion.get("finalObservedAt"),
        "finalSource": completion.get("finalSource"),
        "finalRevision": completion.get("finalRevision"),
        "coverageStatus": completion.get("coverageStatus"),
        "playerCoverage": copy.deepcopy(completion.get("playerCoverage")),
        "stateRevision": completion.get("stateRevision"),
        "coverageRevision": completion.get("coverageRevision"),
        "availabilityFrom": completion.get("availabilityFrom"),
        "availabilityKnown": completion.get("availabilityKnown"),
        "availabilityBasis": completion.get("availabilityBasis"),
        "knownAtCutoff": bool(completion.get("knownAtCutoff")),
        "futureKnown": bool(completion.get("futureKnown")),
        "failedRefetchFallback": copy.deepcopy(
            selected.get("failedRefetchFallback")),
        "surfaceRevision": copy.deepcopy(selected.get("surfaceRevision")),
    }


def _appearance_wrapper_from_observation(observation):
    """Scorecard-compatible wrapper preserving existing result-hash semantics."""
    if not isinstance(observation, dict):
        return None
    status = observation.get("status")
    if status == "available" and isinstance(observation.get("appearance"), dict):
        actual = dict(observation["appearance"])
        source = (actual.get("statusSource") or actual.get("boxSource")
                  or observation.get("source") or "appearance")
        return {
            "knownFrom": observation.get("knownFrom"),
            "hash": (observation.get("rawBodySha256")
                     or observation.get("bodySha256")),
            "semanticBodySha256": observation.get("bodySha256"),
            "date": observation.get("date"),
            "actual": actual,
            "invalid": False,
            "source": source,
            "revisionId": observation.get("revisionId"),
            "legacyBlank": bool(observation.get("legacyBlank")),
            "resolutionStatus": observation.get("resolutionStatus"),
            "resolutionReason": observation.get("resolutionReason"),
            "futureUnknown": bool(observation.get("futureUnknown")),
            "expired": bool(observation.get("expired")),
        }
    if status == "corrupt" or observation.get("decodeError"):
        return {
            "knownFrom": observation.get("knownFrom"),
            "hash": (observation.get("rawBodySha256")
                     or observation.get("bodySha256")),
            "semanticBodySha256": observation.get("bodySha256"),
            "date": observation.get("date"),
            "actual": None,
            "invalid": True,
            "source": observation.get("source") or "appearance",
            "decodeError": observation.get("decodeError"),
            "revisionId": observation.get("revisionId"),
            "legacyBlank": bool(observation.get("legacyBlank")),
            "resolutionStatus": observation.get("resolutionStatus"),
            "resolutionReason": observation.get("resolutionReason"),
        }
    return None


def _completion_evidence_fields(selection):
    """Additive completion provenance merged into evidence/outcome payloads."""
    failed = selection.get("failedRefetchFallback")
    completion = selection.get("completion") or {}
    return {
        "completionState": selection.get("completionState"),
        "completionReason": selection.get("reason"),
        "completionBlocked": bool(
            selection.get("reason") is not None
            and selection.get("gradingAllowed") is False),
        "completionBlockKind": selection.get("blockKind"),
        "legacyCompletion": bool(selection.get("legacyCoverage")),
        "legacyAbsence": bool(selection.get("legacyAbsent")),
        "failedRefetchFallback": copy.deepcopy(failed),
        "finalRevision": completion.get("finalRevision"),
        "completionStateRevision": completion.get("stateRevision"),
        "verifiedCompletion": copy.deepcopy(selection.get("verifiedCompletion")),
        "appearanceResolutionStatus": (
            selection.get("appearance") or {}).get("resolutionStatus"),
        "appearanceRevisionId": (
            selection.get("appearance") or {}).get("revisionId"),
        "mismatch": copy.deepcopy(selection.get("mismatch")),
    }


def _merge_completion_evidence(evidence, selection):
    result = dict(evidence or {})
    result.update(_completion_evidence_fields(selection))
    return result


def _coverage_appearance_mismatch(observation, completion, classification):
    """Detect explicit coverage/appearance status or revision mismatches."""
    if not completion.get("checked") or not completion.get("present"):
        return None
    if completion.get("legacy"):
        return None
    player_cov = completion.get("playerCoverage")
    appearance_known = _parse_optional_ts(observation.get("knownFrom"))
    completion_known = _parse_optional_ts(completion.get("finalKnownFrom"))
    base = {
        "finalKnownFrom": completion.get("finalKnownFrom"),
        "finalRevision": completion.get("finalRevision"),
        "stateRevision": completion.get("stateRevision"),
        "coverageStatus": completion.get("coverageStatus"),
        "playerCoverage": copy.deepcopy(player_cov),
        "appearanceKnownFrom": observation.get("knownFrom"),
        "appearanceRevisionId": observation.get("revisionId"),
        "appearanceBodySha256": observation.get("bodySha256"),
        "appearanceResultState": (classification or {}).get("resultState"),
    }
    if (appearance_known is not None and completion_known is not None
            and appearance_known > completion_known):
        return {
            **base,
            "reason": "coverage_appearance_revision_mismatch",
            "detail": ("appearance revision is newer than the verified final "
                       "completion state at the requested cutoff"),
        }
    present = (observation.get("status") == "available"
               and isinstance(observation.get("appearance"), dict))
    cov_status_raw = None
    if isinstance(player_cov, dict):
        cov_status_raw = (player_cov.get("status")
                          or player_cov.get("resultState"))
    cov_status = None
    if cov_status_raw is not None:
        canonical = result_evidence.map_source_status(
            cov_status_raw, source="final_coverage").get("canonicalStatus")
        cov_status = canonical or str(cov_status_raw).strip().lower()
    result_state = (classification or {}).get("resultState")
    if not present:
        if (isinstance(player_cov, dict)
                and bool(player_cov.get("available"))):
            return {
                **base,
                "reason": "coverage_appearance_missing",
                "detail": ("verified player coverage says available but no "
                           "appearance revision is observable at the cutoff"),
            }
        return None
    if cov_status is None:
        return None
    if result_state == "verified_played" and cov_status != "played":
        return {
            **base,
            "reason": "coverage_appearance_status_mismatch",
            "detail": "coverage says non-played/unknown but appearance is played",
            "coverageStatusCanonical": cov_status,
        }
    if result_state == "verified_dnp" and cov_status != "dnp":
        return {
            **base,
            "reason": "coverage_appearance_status_mismatch",
            "detail": "coverage says played/unknown but appearance is verified DNP",
            "coverageStatusCanonical": cov_status,
        }
    if result_state in {"unknown_incomplete", "corrupt_contradictory",
                        "missing_final"} and cov_status in {"played", "dnp"}:
        return {
            **base,
            "reason": "coverage_appearance_status_mismatch",
            "detail": ("player coverage is available but the appearance "
                       "revision is not verified played/DNP"),
            "coverageStatusCanonical": cov_status,
        }
    return None


def _blocked_grade_view(selection, classification, *, block_kind, reason,
                        mismatch=None):
    """Canonical pending/unavailable grade labels for blocked completion."""
    pending = block_kind == "pending"
    grade_availability = (
        "pending_missing_final" if pending else "unavailable_final_coverage")
    grade_status = "pending" if pending else "unavailable"
    scoring_status = "not_evaluated" if pending else "unavailable_completion"
    evidence = grading_evidence.evidence_summary(classification)
    evidence.update({
        "gradeAvailability": grade_availability,
        "gradeStatus": grade_status,
        "scoringEvidenceStatus": scoring_status,
        "scoringStatus": scoring_status,
        "scoringReason": reason,
        "reason": reason,
    })
    evidence = _merge_completion_evidence(evidence, {
        **selection,
        "gradingAllowed": False,
        "reason": reason,
        "blockKind": block_kind,
        "mismatch": mismatch,
    })
    return {
        "gradingAllowed": False,
        "blockKind": block_kind,
        "reason": reason,
        "resultState": (classification or {}).get("resultState") or "missing_final",
        "gradeAvailability": grade_availability,
        "gradeStatus": grade_status,
        "scoringEvidenceStatus": scoring_status,
        "scoringEvidenceReason": reason,
        "authoritativeFpts": None,
        "provisionalFpts": None,
        "computedFpts": None,
        "authoritativeFptsSource": None,
        "classification": classification,
        "evidence": evidence,
        "mismatch": copy.deepcopy(mismatch),
    }


def resolve_grading_evidence_at(db, *, game_ids=None, requested_game_id=None,
                                resolved_game_id=None, player_id, as_of,
                                scoring_weights=None,
                                allow_failed_refetch_fallback=True,
                                schedule_resolution=None,
                                appearance_resolver=None):
    """Shared C09 canonical completion/grade label resolver.

    Resolves the canonical requested/rescheduled game and player, the as-of
    appearance revision (A13a) and the B02 completion state, enforces verified
    completion and coverage/appearance consistency, and classifies verified
    outcomes with the shared A17a/A17b evidence classifier.  Read-only: no
    appearance, coverage, grade or schedule row is written.
    """
    cutoff = (as_of if isinstance(as_of, datetime)
              else parse_finalization_cutoff(as_of, "asOf"))
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=timezone.utc)
    cutoff = cutoff.astimezone(timezone.utc)
    cutoff_iso = cutoff.isoformat()
    candidates = []
    # Ordered unique candidate identifiers: explicit list, resolved ID first,
    # then requested ID.
    for value in [*(game_ids or ()), resolved_game_id, requested_game_id]:
        if value is None:
            continue
        text = str(value)
        if text and text not in candidates:
            candidates.append(text)
    if not candidates:
        raise ValueError("at least one game ID is required")
    player_id = str(player_id)
    observation = resolve_appearance_at(
        db, candidates, player_id, cutoff, resolver=appearance_resolver)
    matched_game_id = observation.get("gameId") or candidates[0]
    completion_selection = resolve_completion_for_grading(
        db, matched_game_id, player_id, cutoff,
        allow_failed_refetch_fallback=allow_failed_refetch_fallback)
    completion = completion_selection.get("completion") or {}
    wrapper = _appearance_wrapper_from_observation(observation)
    appearance_public = {
        "status": observation.get("status"),
        "gameId": matched_game_id,
        "present": observation.get("status") == "available"
        and isinstance(observation.get("appearance"), dict),
        "corrupt": observation.get("status") == "corrupt",
        "knownFrom": observation.get("knownFrom"),
        "knownUntil": observation.get("knownUntil"),
        "revisionId": observation.get("revisionId"),
        "bodySha256": observation.get("bodySha256"),
        "rawBodySha256": observation.get("rawBodySha256"),
        "date": observation.get("date"),
        "source": observation.get("source"),
        "verified": bool(observation.get("verified")),
        "legacyBlank": bool(observation.get("legacyBlank")),
        "backdated": bool(observation.get("backdated")),
        "current": bool(observation.get("current")),
        "resolutionStatus": observation.get("resolutionStatus"),
        "resolutionReason": observation.get("resolutionReason"),
        "futureUnknown": bool(observation.get("futureUnknown")),
        "expired": bool(observation.get("expired")),
        "missing": bool(observation.get("missing")),
        "firstKnownFrom": observation.get("firstKnownFrom"),
        "record": (copy.deepcopy(observation.get("appearance"))
                   if isinstance(observation.get("appearance"), dict) else None),
    }
    base = {
        "selectionVersion": GRADING_SELECTION_VERSION,
        "requestedGameId": (str(requested_game_id)
                            if requested_game_id is not None
                            else candidates[-1]),
        "resolvedGameId": candidates[0],
        "gameIds": candidates,
        "matchedGameId": matched_game_id,
        "playerId": player_id,
        "asOf": cutoff_iso,
        "scheduleResolution": copy.deepcopy(schedule_resolution),
        "appearance": appearance_public,
        "wrapper": wrapper,
        "completionState": completion_selection.get("completionState"),
        "completionReason": completion_selection.get("completionReason"),
        "legacy": bool(completion_selection.get("legacy")),
        "legacyAbsent": bool(completion_selection.get("legacyAbsent")),
        "legacyCoverage": bool(completion_selection.get("legacyCoverage")),
        "coverageTablePresent": bool(
            completion_selection.get("coverageTablePresent")),
        "failedRefetchFallback": copy.deepcopy(
            completion_selection.get("failedRefetchFallback")),
        "completion": copy.deepcopy(completion),
        "verifiedCompletion": copy.deepcopy(
            completion_selection.get("verifiedCompletion")),
        "surfaceRevision": copy.deepcopy(
            completion_selection.get("surfaceRevision")),
        "mismatch": None,
    }
    if completion_selection.get("blockKind") != "none":
        block_kind = completion_selection.get("blockKind")
        reason = completion_selection.get("reason")
        missing_context = {
            "reason": reason,
            "completionState": completion_selection.get("completionState"),
            "coverageStatus": completion.get("coverageStatus"),
            "finalKnownFrom": completion.get("finalKnownFrom"),
            "finalRevision": completion.get("finalRevision"),
            "stateRevision": completion.get("stateRevision"),
            "playerCoverage": copy.deepcopy(completion.get("playerCoverage")),
            "game": matched_game_id,
            "player": player_id,
        }
        classification = result_evidence.classify_result(
            None, scoring_weights=scoring_weights, source="final_coverage",
            missing_context=missing_context)
        selection = {
            **completion_selection,
            "appearance": appearance_public,
            "gradingAllowed": False,
            "reason": reason,
            "blockKind": block_kind,
            "mismatch": None,
        }
        blocked = _blocked_grade_view(
            selection, classification, block_kind=block_kind, reason=reason)
        return {**base, **blocked}
    # Completion allows grading. Classify visible appearance evidence.
    if isinstance(wrapper, dict) and wrapper.get("invalid"):
        classification = result_evidence.classify_result(
            wrapper, scoring_weights=scoring_weights,
            source=wrapper.get("source") or "appearance")
    elif isinstance(wrapper, dict):
        classification = result_evidence.classify_result(
            wrapper, scoring_weights=scoring_weights,
            source=wrapper.get("source") or "appearance")
    else:
        classification = result_evidence.classify_result(
            None, scoring_weights=scoring_weights,
            source="appearance_revision_store",
            missing_context={
                "game": matched_game_id, "player": player_id,
                "resolutionStatus": observation.get("resolutionStatus"),
                "resolutionReason": observation.get("resolutionReason"),
                "futureUnknown": observation.get("futureUnknown"),
                "expired": observation.get("expired"),
                "firstKnownFrom": observation.get("firstKnownFrom"),
                "appearanceRevisionId": observation.get("revisionId"),
                "completionState": completion_selection.get("completionState"),
                "legacyCompletion": bool(completion_selection.get("legacyCoverage")),
            })
    mismatch = _coverage_appearance_mismatch(
        observation, completion, classification)
    selection = {
        **completion_selection,
        "appearance": appearance_public,
        "mismatch": mismatch,
    }
    if mismatch is not None:
        reason = mismatch.get("reason")
        missing_context = {
            **mismatch,
            "game": matched_game_id,
            "player": player_id,
            "completionState": completion_selection.get("completionState"),
        }
        missing_classification = result_evidence.classify_result(
            None, scoring_weights=scoring_weights, source="final_coverage",
            missing_context=missing_context)
        blocked = _blocked_grade_view(
            selection, missing_classification, block_kind="pending",
            reason=reason, mismatch=mismatch)
        blocked["appearanceClassification"] = classification
        blocked["appearanceEvidence"] = _merge_completion_evidence(
            grading_evidence.evidence_summary(classification), selection)
        return {**base, **blocked}
    summary = _merge_completion_evidence(
        grading_evidence.evidence_summary(classification), selection)
    grade = classification.get("grade") or {}
    scoring = classification.get("scoring") or {}
    return {
        **base,
        "gradingAllowed": True,
        "blockKind": "none",
        "reason": None,
        "resultState": classification.get("resultState"),
        "gradeAvailability": grade.get("availability"),
        "gradeStatus": grade.get("status"),
        "scoringEvidenceStatus": scoring.get("status"),
        "scoringEvidenceReason": scoring.get("reason"),
        "authoritativeFpts": scoring.get("authoritativeFpts"),
        "provisionalFpts": scoring.get("provisionalFpts"),
        "computedFpts": scoring.get("computedFpts"),
        "authoritativeFptsSource": scoring.get("authoritativeFptsSource"),
        "classification": classification,
        "evidence": summary,
    }


# ---------------------------------------------------------------------------
# Shared final outcome resolution


def _normalize_ts(value, label="timestamp"):
    parsed = _parse_optional_ts(value)
    if parsed is None:
        return None
    return parsed.isoformat()


def _authoritative_weekly_eligibility(game_input, resolved):
    for source_mapping in (resolved or {}, game_input or {}):
        if not isinstance(source_mapping, dict):
            continue
        for key in ("authoritativeWeeklyEligibility", "weeklyEligibilityVerified",
                    "weeklyEligibilityConfirmed", "movedGameRemainedEligible",
                    "decisionWeekEligible"):
            if key not in source_mapping:
                continue
            value = source_mapping.get(key)
            if value in (None, False, "", 0):
                continue
            source = (source_mapping.get("weeklyEligibilitySource")
                      or source_mapping.get("authoritativeEvidenceSource")
                      or source_mapping.get("eligibilityEvidenceSource"))
            evidence = source_mapping.get("weeklyEligibilityEvidence")
            if isinstance(value, dict):
                source = source or value.get("source") or value.get("identitySource")
                evidence = evidence if evidence is not None else value.get("evidence")
                value = value.get("verified", value.get("value", True))
            if isinstance(evidence, dict) and source is None:
                source = evidence.get("source") or evidence.get("identitySource")
            if isinstance(value, str):
                source = source or value
                value = True
            if not value:
                continue
            source_text = str(source).strip() if source not in (None, "") else None
            if source_text in AUTHORITATIVE_ELIGIBILITY_SOURCES:
                return True, source_text, evidence
    return False, None, None


def _final_revision_metadata(db, game_id, player_id, issued_dt, as_of_dt,
                             resolution=None):
    """Revision provenance restricted to what was observable at ``as_of``.

    Later corrections stored after the cutoff never leak into an earlier
    grade payload (so re-reading an earlier cutoff stays idempotent).  A
    historical revision counts as superseded only when its replacement was
    already known by ``as_of``; it counts as a post-issue correction only when
    that replacement happened after the forecast issue time.
    """
    revisions = []
    if db is not None:
        try:
            revisions = [
                {"knownFrom": kf, "knownUntil": ku}
                for kf, ku in db.execute(
                    "SELECT known_from, known_until FROM appearance_revisions "
                    "WHERE game=? AND player=? ORDER BY known_from",
                    (str(game_id), str(player_id)),
                )
            ]
        except sqlite3.Error:
            revisions = []
    superseded_by_cutoff = []
    revisions_after_issue = []
    for revision in revisions:
        until = _parse_optional_ts(revision.get("knownUntil"))
        if until is None or until > as_of_dt:
            continue
        superseded_by_cutoff.append(revision)
        if until > issued_dt:
            revisions_after_issue.append(revision)
    selected_known_from = (resolution or {}).get("knownFrom")
    return {
        "currentKnownFrom": selected_known_from,
        "supersededRevisionCount": len(superseded_by_cutoff),
        "revisionsAfterIssueCount": len(revisions_after_issue),
        "correctionAfterIssue": bool(revisions_after_issue),
        "selectedRevisionId": (resolution or {}).get("revisionId"),
        "selectedKnownFrom": selected_known_from,
        "selectedKnownUntil": (resolution or {}).get("knownUntil"),
        "resolutionStatus": (resolution or {}).get("resolutionStatus"),
        "resolutionReason": (resolution or {}).get("resolutionReason"),
    }


def resolve_final_game(db, decision, game_input, now_iso, *,
                       schedule_resolver=None, appearance_loader=None):
    """Resolve one decision game as of ``now_iso`` using shared semantics.

    Combines A13a schedule/as-of appearance revision resolution with A17a
    classification and returns the superset of fields consumed by both the
    live Lock-In finalizer and the form-replay decision grader.
    """
    cutoff = validate_finalization_cutoff(db, decision, now_iso)
    now_iso = cutoff.isoformat()
    game_input = game_input or {}
    requested_id = str(game_input.get("gameId", ""))
    saved = {
        "date": game_input.get("date"),
        "week": game_input.get("week"),
        "tipoff": game_input.get("tipoff"),
    }
    if schedule_resolver is not None:
        resolution = schedule_resolver(
            db, decision, game_input, now_iso) or {}
        custom_schedule = True
    else:
        resolution = schedule_model.resolve_game(
            db, decision["leagueId"], requested_id,
            cutoff=decision.get("forecastIssuedAt"), saved=saved,
            actual=True, as_of=now_iso) or {}
        custom_schedule = False

    appearance_game_ids = [requested_id]
    resolved_id = resolution.get("resolvedGameId")
    if (resolution.get("changedGameId") and resolution.get("identityVerified") is not False
            and resolved_id and str(resolved_id) not in appearance_game_ids):
        appearance_game_ids.insert(0, str(resolved_id))

    decode_error = None
    raw_invalid = False
    if appearance_loader is not None:
        appearance = appearance_loader(db, decision, game_input, now_iso)
        appearance_present = appearance is not None
        observation = {
            "status": "available" if appearance_present else "missing",
            "gameId": appearance_game_ids[0],
            "appearance": appearance,
            "decodeError": None,
            "knownFrom": None,
            "knownUntil": None,
            "revisionId": None,
            "bodySha256": None,
            "date": (appearance.get("date") if isinstance(appearance, dict) else None),
            "source": "appearance_loader",
            "verified": False,
            "legacyBlank": True,
            "resolutionStatus": "available" if appearance_present else "missing",
            "resolutionReason": None,
            "futureUnknown": False,
            "expired": False,
            "missing": not appearance_present,
        }
        matched_game_id = appearance_game_ids[0]
    elif db is None:
        appearance = None
        appearance_present = False
        observation = resolve_appearance_at(
            None, appearance_game_ids, decision.get("playerId"), cutoff)
        matched_game_id = observation.get("gameId") or requested_id
    else:
        observation = resolve_appearance_at(
            db, appearance_game_ids, decision.get("playerId"), cutoff)
        appearance = observation.get("appearance")
        appearance_present = bool(
            observation.get("status") == "available" and appearance is not None)
        decode_error = observation.get("decodeError")
        raw_invalid = observation.get("status") == "corrupt"
        matched_game_id = observation.get("gameId") or requested_id

    completion = (final_completion_at(
        db, matched_game_id, decision.get("playerId"), cutoff)
        if db is not None and appearance_loader is None else {
            "checked": False, "present": False, "verifiedFinal": False,
            "blocksScoring": False, "reason": None, "finalKnownFrom": None,
            "finalSource": None, "finalRevision": None, "coverageStatus": None,
            "playerCoverage": None,
        })

    completion_pending = bool(completion.get("blocksScoring"))
    observation_pending = bool(
        not appearance_present or completion_pending)
    raw_known_until = observation.get("knownUntil")
    parsed_known_until = _parse_optional_ts(raw_known_until)
    effective_known_until = (
        raw_known_until
        if parsed_known_until is None or parsed_known_until <= cutoff
        else None)
    if completion_pending and appearance_present:
        # Bytes exist but verified completion is not yet observable at the
        # cutoff (A14a final_known_from / player coverage): treat as pending,
        # never read the future final.
        classification = result_evidence.classify_result(
            None,
            scoring_weights=decision.get("scoringWeights"),
            source="final_coverage",
            missing_context={
                "reason": completion.get("reason"),
                "finalKnownFrom": completion.get("finalKnownFrom"),
                "game": matched_game_id,
                "player": decision.get("playerId"),
            },
        )
        classification_used_future_bytes = True
    elif appearance_loader is not None:
        classification = result_evidence.classify_result(
            appearance,
            scoring_weights=decision.get("scoringWeights"),
            source=(
                (appearance.get("statusSource") or appearance.get("boxSource")
                 or appearance.get("source"))
                if isinstance(appearance, dict) and (
                    appearance.get("statusSource") or appearance.get("boxSource")
                    or appearance.get("source"))
                else "official_final_appearance"),
        )
        classification_used_future_bytes = False
    elif decode_error or raw_invalid:
        classification = result_evidence.classify_result(
            None,
            scoring_weights=decision.get("scoringWeights"),
            source=observation.get("source") or "appearance",
            known_from=observation.get("knownFrom"),
            known_until=effective_known_until,
            decode_error=decode_error or "corrupt stored appearance body",
        )
        classification_used_future_bytes = False
    elif not appearance_present:
        classification = result_evidence.classify_result(
            None,
            scoring_weights=decision.get("scoringWeights"),
            source="appearance_revision_store",
            missing_context={
                "resolutionStatus": observation.get("resolutionStatus"),
                "resolutionReason": observation.get("resolutionReason"),
                "futureUnknown": observation.get("futureUnknown"),
                "expired": observation.get("expired"),
                "firstKnownFrom": observation.get("firstKnownFrom"),
                "game": matched_game_id,
                "player": decision.get("playerId"),
            },
        )
        classification_used_future_bytes = False
    else:
        # Prefer the row's own normalized status/box provenance; the revision
        # store's observation source (for example ``import``) can be a writer
        # label that would override documented official-final statusRaw.
        appearance_source = None
        if isinstance(appearance, dict):
            appearance_source = (
                appearance.get("statusSource") or appearance.get("boxSource")
                or appearance.get("source"))
        classification = result_evidence.classify_result(
            appearance,
            scoring_weights=decision.get("scoringWeights"),
            source=(appearance_source or observation.get("source")
                    or "official_final_appearance"),
            known_from=observation.get("knownFrom"),
            known_until=effective_known_until,
        )
        classification_used_future_bytes = False
    if not classification_used_future_bytes and not appearance_present:
        # Ensure missing/future observations never look like a present body.
        appearance = None

    evidence_view = outcome_evidence_summary(classification)
    result_state = classification.get("resultState") or "missing_final"
    if result_state == "verified_played":
        status = "played"
        played = True
    elif result_state == "verified_dnp":
        status = "dnp"
        played = False
    else:
        status = "unknown"
        played = None

    authoritative = bool(
        evidence_view["gradeAvailability"] == "authoritative"
        and evidence_view["scoringStatus"] == "verified_complete"
        and evidence_view["authoritativeFpts"] is not None)
    outcome_authoritative = bool(
        result_state == "verified_dnp"
        or (result_state == "verified_played" and authoritative))
    scoring_error = None
    realized_raw = None
    realized_fpts = None
    beat = None
    if status == "played":
        if authoritative:
            realized_raw = float(evidence_view["authoritativeFpts"])
            if not math.isfinite(realized_raw):
                raise ValueError(
                    f"Non-finite realized FPTS for game {game_input.get('gameId')}")
            realized_fpts = round(realized_raw, 4)
            beat = realized_raw > float(decision["scoreToBeat"])
        else:
            scoring_error = (
                evidence_view.get("scoringReason")
                or evidence_view.get("reason")
                or evidence_view.get("scoringStatus")
            )

    issued_dt = parse_finalization_cutoff(
        decision.get("forecastIssuedAt"), "forecastIssuedAt")
    decision_dt = parse_finalization_cutoff(
        decision.get("decisionAt"), "decisionAt")
    effective_tipoff_raw = resolution.get("resolvedTipoff")
    if effective_tipoff_raw is None and "resolvedTipoff" not in resolution:
        effective_tipoff_raw = (resolution.get("tipoff")
                                or resolution.get("verifiedTipoff")
                                or resolution.get("scheduledTipoff"))
        if effective_tipoff_raw is None and custom_schedule:
            effective_tipoff_raw = game_input.get("tipoff")
    effective_tipoff = _normalize_ts(effective_tipoff_raw)
    lead_hours = None
    forecast_after_tipoff = False
    decision_after_tipoff = False
    if effective_tipoff:
        tipoff_dt = parse_finalization_cutoff(effective_tipoff, "resolved tipoff")
        lead_hours = round((tipoff_dt - issued_dt).total_seconds() / 3600.0, 4)
        forecast_after_tipoff = tipoff_dt <= issued_dt
        decision_after_tipoff = tipoff_dt <= decision_dt
    resolved_date = resolution.get("resolvedDate") or resolution.get("date")
    appearance_date = (appearance.get("date")
                       if isinstance(appearance, dict) else None)
    date_mismatch = bool(
        appearance_date and resolved_date
        and str(appearance_date)[:10] != str(resolved_date)[:10])
    saved_date = game_input.get("date")
    saved_week = game_input.get("week")
    resolved_week = (resolution.get("resolvedWeek")
                     if resolution.get("resolvedWeek") is not None
                     else resolution.get("week"))
    if resolved_week is None:
        resolved_week = resolution.get("actualWeek")
    if resolved_week is None and (custom_schedule or resolution.get("resolvedWeek") is None
                                  and resolution.get("resolutionStatus") == "saved_snapshot_fallback"):
        resolved_week = saved_week
    try:
        resolved_week_int = int(resolved_week) if resolved_week is not None else None
    except (TypeError, ValueError):
        resolved_week_int = None
    saved_week_int = None
    if saved_week is not None:
        try:
            saved_week_int = int(saved_week)
        except (TypeError, ValueError):
            saved_week_int = None
    actual_date = resolved_date or appearance_date
    date_changed = bool(
        saved_date and actual_date
        and str(saved_date)[:10] != str(actual_date)[:10])
    week_changed = bool(
        resolved_week_int is not None and saved_week_int is not None
        and resolved_week_int != saved_week_int)
    scheduled_tipoff = _normalize_ts(
        resolution.get("scheduledTipoff") or resolution.get("scheduled_time"))
    saved_tipoff = _normalize_ts(game_input.get("tipoff"))
    tipoff_changed = False
    if scheduled_tipoff and saved_tipoff:
        tipoff_changed = scheduled_tipoff != saved_tipoff
    timing_verified = bool(resolution.get("timingVerified", False))
    week_assignment_verified = bool(resolution.get("weekAssignmentVerified", False))
    reschedule_unresolved = bool(resolution.get("rescheduleUnresolved", False))
    changed_boundary = bool(resolution.get("changedBoundaryAssignment"))
    identity_unverified = resolution.get("identityVerified") is False
    cancelled = bool(resolution.get("cancelled") or resolution.get("canceled"))
    postponed = bool(resolution.get("postponed"))
    disputed = bool(resolution.get("disputedMove") or resolution.get("rescheduled")
                    or date_changed or week_changed or tipoff_changed
                    or reschedule_unresolved)
    move_verified = bool(
        timing_verified
        or (week_changed and week_assignment_verified
            and resolution.get("weekAssignmentSource") not in ROOTED_ELIGIBILITY_SOURCES)
        or resolution.get("authoritativeCrossWeekVerifiedMove"))
    reschedule_pending = bool(False if cancelled else (
        reschedule_unresolved or date_mismatch
        or (disputed and not move_verified)
        or resolution.get("resolutionStatus") in {
            "postponed_unresolved", "missing_tipoff"}
        or identity_unverified))
    same_week_verified_move = bool(
        timing_verified and (date_changed or tipoff_changed) and not week_changed)
    cross_week_verified_move = bool(week_changed and move_verified)
    authoritative_weekly, auth_source, auth_evidence = _authoritative_weekly_eligibility(
        game_input, resolution)
    authoritative_decision = bool(
        resolution.get("authoritativeDecisionEligibility")
        or resolution.get("authoritativeEligibility")
        or resolution.get("authoritativeCrossWeekEligibility")
        or authoritative_weekly)
    schedule_source = (resolution.get("revisionSource")
                       or resolution.get("scheduleSource")
                       or resolution.get("weekAssignmentSource")
                       or resolution.get("tipoffSource"))
    final_revision = _final_revision_metadata(
        db, matched_game_id, decision.get("playerId"), issued_dt, cutoff,
        resolution={**observation, "knownUntil": effective_known_until})

    scoring_status = evidence_view.get("scoringStatus")
    grade_availability = evidence_view.get("gradeAvailability")
    scoring_reason = evidence_view.get("scoringReason") or evidence_view.get("reason")
    if status == "played" and not authoritative:
        if scoring_status == "provisional_unverified_discipline":
            grade_reason_code = "scoring_provisional"
        elif str(scoring_status or "").startswith("unavailable") or grade_availability == (
                "unavailable_scoring_evidence"):
            grade_reason_code = "scoring_unavailable"
        else:
            grade_reason_code = "pending_scoring_evidence"
    elif status == "played":
        grade_reason_code = "graded"
    elif status == "dnp":
        grade_reason_code = "non_appearance"
    else:
        grade_reason_code = "pending_final"

    return {
        # Schedule / identity fields (shared by live and replay)
        "resolverVersion": RESOLVER_VERSION,
        "boundaryRevisionId": resolution.get("boundaryRevisionId"),
        "boundaryRevisionKnownFrom": resolution.get("boundaryRevisionKnownFrom"),
        "boundaryRevisionSource": resolution.get("boundaryRevisionSource"),
        "boundaryRevisionObservedAt": resolution.get("boundaryRevisionObservedAt"),
        "boundaryRevisionSourceVersion": resolution.get("boundaryRevisionSourceVersion"),
        "boundaryRevisionVerified": resolution.get("boundaryRevisionVerified"),
        "weekAssignmentSource": resolution.get("weekAssignmentSource"),
        "weekAssignmentVerified": week_assignment_verified,
        "discrepancies": list(resolution.get("discrepancies") or []),
        "coverageGaps": list(resolution.get("coverageGaps") or []),
        "evidenceKey": resolution.get("evidenceKey"),
        # Outcome fields
        "status": status,
        "played": played,
        "realizedFpts": realized_fpts,
        "realizedRawFpts": realized_raw,
        "appearanceStatus": (
            appearance.get("status") if isinstance(appearance, dict) else None),
        "appearanceDate": appearance_date,
        "appearancePresent": bool(appearance_present and not completion_pending),
        "appearanceResolutionStatus": observation.get("resolutionStatus"),
        "appearanceResolutionReason": observation.get("resolutionReason"),
        "appearanceKnownFrom": observation.get("knownFrom"),
        "appearanceKnownUntil": effective_known_until,
        "appearanceRevisionId": observation.get("revisionId"),
        "appearanceBodySha256": observation.get("bodySha256"),
        "appearanceSource": observation.get("source"),
        "appearanceVerified": bool(observation.get("verified")),
        "observationPending": observation_pending,
        "verifiedCompletion": {
            "checked": bool(completion.get("checked")),
            "present": bool(completion.get("present")),
            "verifiedFinal": bool(completion.get("verifiedFinal")),
            "blocksScoring": completion_pending,
            "reason": completion.get("reason"),
            "finalKnownFrom": completion.get("finalKnownFrom"),
            "finalSource": completion.get("finalSource"),
            "finalRevision": completion.get("finalRevision"),
            "finalObservedAt": completion.get("finalObservedAt"),
            "stateRevision": completion.get("stateRevision"),
            "coverageRevision": completion.get("coverageRevision"),
            "stateDigest": completion.get("stateDigest"),
            "availabilityFrom": completion.get("availabilityFrom"),
            "availabilityUntil": completion.get("availabilityUntil"),
            "availabilityKnown": completion.get("availabilityKnown"),
            "availabilityBasis": completion.get("availabilityBasis"),
            "legacy": completion.get("legacy"),
            "knownAtCutoff": completion.get("knownAtCutoff"),
            "futureKnown": completion.get("futureKnown"),
            "coverageStatus": completion.get("coverageStatus"),
            "playerCoverage": completion.get("playerCoverage"),
        },
        "completionPending": completion_pending,
        "ambiguousEligibility": bool(
            result_state == "unknown_incomplete" and appearance_present
            and not completion_pending),
        "scoringError": scoring_error,
        "beat": beat,
        "source": ("official_final_appearance" if appearance_present
                   and not completion_pending else None),
        "verifiedTipoff": resolution.get("verifiedTipoff"),
        "actualDate": resolved_date,
        "resolvedDate": resolved_date,
        "actualWeek": resolved_week_int,
        "resolvedWeek": resolved_week_int,
        "resolvedTipoff": effective_tipoff,
        "savedDate": resolution.get("savedDate", game_input.get("date")),
        "savedWeek": resolution.get("savedWeek", game_input.get("week")),
        "savedTipoff": resolution.get("savedTipoff", game_input.get("tipoff")),
        "timingVerified": timing_verified,
        "leadHours": lead_hours,
        "forecastAfterTipoff": forecast_after_tipoff,
        "decisionAfterTipoff": decision_after_tipoff,
        "forecastIssuedAt": decision.get("forecastIssuedAt"),
        "decisionAt": decision.get("decisionAt"),
        "scheduledTipoff": (scheduled_tipoff
                            or _normalize_ts(resolution.get("scheduledTipoff"))),
        "tipoffSource": resolution.get("tipoffSource"),
        "scheduleSource": schedule_source,
        "rescheduleUnresolved": reschedule_unresolved,
        "reschedulePendingVerification": reschedule_pending,
        "resolutionStatus": resolution.get("resolutionStatus"),
        "disputedMove": disputed,
        "weekAssignmentChanged": bool(resolution.get("weekAssignmentChanged")
                                      if resolution.get("weekAssignmentChanged") is not None
                                      else week_changed),
        "changedBoundaryAssignment": changed_boundary,
        "changedGameId": bool(resolution.get("changedGameId")),
        "resolvedGameId": resolution.get("resolvedGameId", requested_id),
        "identityVerified": resolution.get("identityVerified") is not False,
        "identitySource": resolution.get("identitySource"),
        "identityEvidence": resolution.get("identityEvidence"),
        "cancelled": cancelled,
        "canceled": cancelled,
        "postponed": postponed,
        "gradingEligible": bool(resolution.get("gradingEligible", True)),
        "authoritativeWeeklyEligibility": bool(authoritative_weekly),
        "weeklyEligibilityVerified": bool(
            authoritative_weekly or resolution.get("weeklyEligibilityVerified", False)),
        "weeklyEligibilitySource": auth_source or resolution.get("weeklyEligibilitySource"),
        "weeklyEligibilityEvidence": (auth_evidence if auth_evidence is not None
                                      else resolution.get("weeklyEligibilityEvidence")),
        "scheduleProvenance": resolution.get("provenance"),
        # Replay-specific fields
        "moveVerified": move_verified,
        "dateChanged": date_changed,
        "weekChanged": week_changed,
        "tipoffChanged": tipoff_changed,
        "sameWeekVerifiedMove": same_week_verified_move,
        "crossWeekVerifiedMove": cross_week_verified_move,
        "authoritativeDecisionEligibility": authoritative_decision,
        "finalRevision": final_revision,
        # A17a outcome/scoring evidence
        "resultState": result_state,
        "outcomeEvidence": evidence_view,
        "scoringEvidence": evidence_view,
        "scoringStatus": scoring_status,
        "scoringReason": scoring_reason,
        "gradeAvailability": grade_availability,
        "gradeStatus": evidence_view.get("gradeStatus"),
        "outcomeAuthoritative": outcome_authoritative,
        "authoritative": authoritative,
        "authoritativeFpts": evidence_view.get("authoritativeFpts"),
        "provisionalFpts": evidence_view.get("provisionalFpts"),
        "computedFpts": evidence_view.get("computedFpts"),
        "scoringReasonCode": grade_reason_code,
        "finalizationCutoff": now_iso,
        "asOfSemantics": dict(AS_OF_SEMANTICS),
    }


def canonical_result_view(payload, *, strip_a18b=False):
    """Canonical JSON view used for append-only idempotency comparisons."""
    if not isinstance(payload, dict):
        return payload
    view = json.loads(json.dumps(payload, sort_keys=True, allow_nan=False))
    view.pop("recordedAt", None)
    if strip_a18b:
        for key in ADDITIVE_RESULT_KEYS:
            view.pop(key, None)
        for collection in ("games", "singleGame"):
            entries = view.get(collection)
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict):
                        for key in ADDITIVE_GAME_KEYS:
                            entry.pop(key, None)
        weekly = view.get("weekly")
        if isinstance(weekly, dict):
            for key in ("scoringStatus", "scoringReason", "outcomeEvidence",
                        "outcomeAuthoritative", "scoringEvidence"):
                weekly.pop(key, None)
        provenance = view.get("provenance")
        if isinstance(provenance, dict):
            for key in ("outcomeEvidence", "decisionEvidence"):
                provenance.pop(key, None)
        schedule_verification = view.get("scheduleVerification")
        if isinstance(schedule_verification, dict):
            schedule_verification.pop("resolverVersion", None)
            schedule_verification.pop("asOfSemantics", None)
        flags = view.get("flags")
        if isinstance(flags, dict):
            for key in ("scoringProvisional", "scoringUnavailable",
                        "scoringPending", "outcomeObservationPending"):
                flags.pop(key, None)
    return view
