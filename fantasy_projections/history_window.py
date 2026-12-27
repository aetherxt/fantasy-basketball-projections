"""Shared point-in-time history game-window resolver (assignment A15).

One resolver result is the single source of truth for the player-history game
list, totals, per-stat quantiles, FPTS/minutes per-36, summary denominators
and inclusive historical threshold rates.  Two distinct windows are always
built and published together:

* ``appearanceWindow`` -- the last ``N`` verified played appearances known at
  the snapshot's ``issuedAt`` revision (DNPs and missing rows are not played
  appearances and never fill this window).
* ``teamGameWindow`` -- the last ``N`` completed, eligible team games for the
  player's team spell(s) known at the snapshot's ``issuedAt`` revision.  A
  completed team game with a documented DNP, a missing final/outcome row or
  unknown team membership stays in this window with a status row; it is never
  silently replaced by an older played game, and missing outcomes are never
  scored as zero.

Inputs are the A13a as-of player rows, A13a as-of team-game rows (resolved at
the snapshot issue instant, never the latest team table), the shared
``player_schedule`` membership spells/schedule context and the A17a result /
scoring-evidence classifier.  A16a canonical scoring-line validation is
applied to rows carrying explicit normalized box provenance.  When no
schedule/team-game revision exists, the represented team rows are used with
explicit provisional timing/coverage labels; a fallback based only on
represented player results is always marked provisional.
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, datetime, timezone

from . import result_evidence

HISTORY_WINDOW_VERSION = "history-game-window-1"
HISTORY_WINDOW_SCHEMA = "history-game-window-1"
WINDOW_APPEARANCES = "appearances"
WINDOW_TEAM_GAMES = "teamGames"
VALID_WINDOWS = frozenset({WINDOW_APPEARANCES, WINDOW_TEAM_GAMES})

COUNTING_FIELDS = (
    "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
    "ast", "stl", "blk", "tov",
)
PLAYED_OUTCOME = "played"
VERIFIED_DNP_OUTCOME = "verified_dnp"
MISSING_FINAL_OUTCOME = "missing_final"
MISSING_OUTCOME = "missing_outcome"
UNKNOWN_MEMBERSHIP_OUTCOME = "unknown_team_membership"

# Additive C15a participation/score taxonomy.  Actual participation (did the
# player appear?), minutes/box observations and fantasy-score evidence are
# distinct observations and are never collapsed into one "played" flag.
PARTICIPATION_VERIFIED_PLAYED = "verified_played"
PARTICIPATION_VERIFIED_DNP = "verified_dnp"
PARTICIPATION_PENDING_UNKNOWN = "pending_missing_unknown"
VALID_PARTICIPATION_STATUSES = frozenset({
    PARTICIPATION_VERIFIED_PLAYED, PARTICIPATION_VERIFIED_DNP,
    PARTICIPATION_PENDING_UNKNOWN,
})
SCORE_AUTHORITATIVE = "authoritative"
SCORE_PROVISIONAL = "provisional"
SCORE_UNAVAILABLE = "unavailable"
SCORE_NOT_APPLICABLE = "not_applicable"
SCORE_PENDING_UNKNOWN = "pending_missing_unknown"
VALID_SCORE_STATUSES = frozenset({
    SCORE_AUTHORITATIVE, SCORE_PROVISIONAL, SCORE_UNAVAILABLE,
    SCORE_NOT_APPLICABLE, SCORE_PENDING_UNKNOWN,
})
# Result-evidence reasons that establish a verified played appearance while
# only the scoring/box evidence is incomplete or corrupt.  Status, minutes and
# participation provenance were already validated by result_evidence before
# these reasons can occur.
_SCORE_ONLY_INCOMPLETE_REASONS = frozenset({
    "MISSING_REQUIRED_SCORING_EVIDENCE",
    "INVALID_COUNT_EVIDENCE",
})
_COMPLETION_BLOCK_GAPS = {
    "verified_completion_not_yet_observed": "VERIFIED_COMPLETION_NOT_YET_OBSERVED",
    "verified_final_missing_player_status": "PLAYER_COVERAGE_UNAVAILABLE",
    "verified_final_stale": "FINAL_COVERAGE_STALE",
    "verified_final_incomplete": "FINAL_COVERAGE_INCOMPLETE",
    "verified_final_failed": "FINAL_COVERAGE_FAILED",
    "verified_final_not_complete": "FINAL_COVERAGE_NOT_FINAL",
    "verified_final_unverified": "FINAL_COVERAGE_UNVERIFIED",
    "verified_final_legacy_unverified": "FINAL_COVERAGE_UNVERIFIED",
    "coverage_appearance_revision_mismatch": "COVERAGE_APPEARANCE_REVISION_MISMATCH",
    "coverage_appearance_status_mismatch": "COVERAGE_STATUS_CONFLICT",
    "coverage_appearance_missing": "COVERAGE_APPEARANCE_MISSING",
}


def _finite(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _date_text(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        try:
            return date.fromisoformat(text[:10]).isoformat()
        except ValueError:
            return None
    return None


def _utc_stamp(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _canonical_team(value, aliases):
    if value is None or value == "":
        return None
    text = str(value)
    if text in aliases:
        return str(aliases[text])
    upper = text.upper()
    if upper in aliases:
        return str(aliases[upper])
    if text.lower() in aliases:
        return str(aliases[text.lower()])
    return text


def _legacy_row_without_status(row):
    """True for legacy direct history fixtures that omit status provenance.

    Stored appearance rows and new history callers carry an explicit status.
    Historic direct ``model.history`` rows (synthetic test fixtures) predate
    the status field and used positive minutes as their only played marker; an
    explicit blank/unknown/played status is never inferred here.
    """
    return (isinstance(row, dict)
            and not any(key in row for key in ("status", "statusRaw", "statusSource"))
            and row.get("player") is None and row.get("playerId") is None
            and _finite(row.get("min")) is not None
            and _finite(row.get("min")) > 0)


def _has_box_provenance(row):
    # Explicit normalized box/status provenance markers only; legacy archive
    # rows and synthetic history fixtures may carry quarter features without a
    # normalized provenance marker and retain their legacy score algebra.
    return any(row.get(key) is not None for key in (
        "statusSource", "boxSource", "source"))


def _a16a_validation_error(row):
    """Return a canonical scoring-line validation error message, if any.

    Only applied to rows that carry normalized box/archive provenance so the
    pre-existing synthetic direct history fixtures (which predate the
    canonical box contract and intentionally exercise scoring algebra) keep
    their legacy behavior.  A17a's result/scoring classifier still governs
    every row.
    """
    if not _has_box_provenance(row):
        return None
    try:
        from . import scoring_line
    except Exception:
        return None
    line = {}
    for field in scoring_line.COUNT_FIELDS:
        if field in row and row.get(field) is not None:
            line[field] = row.get(field)
    require_complete = all(field in line for field in scoring_line.COUNT_FIELDS)
    try:
        scoring_line.validate_scoring_line(line, require_complete=require_complete)
    except Exception as error:
        code = getattr(error, "code", None)
        return f"{code}:{error}" if code else str(error)
    return None


def _box_evidence(record, classification, canonical_error=None):
    """Classify usable individual box fields independently from score algebra."""
    counts = classification.get("countEvidence")
    if not isinstance(counts, dict):
        counts = {}
    normalized = dict(counts.get("normalizedCounts") or {})
    raw_counts = dict(counts.get("rawCounts") or {})
    invalid = [field for field in (counts.get("invalidFields") or ())
               if field in COUNTING_FIELDS]
    box = {}
    verified_fields = []
    for field in COUNTING_FIELDS:
        if field in normalized:
            box[field] = normalized[field]
            verified_fields.append(field)
        else:
            box[field] = None
    missing_fields = []
    for field in COUNTING_FIELDS:
        raw_value = raw_counts.get(field) if field in raw_counts else record.get(field)
        if field not in normalized:
            if field in invalid:
                continue
            if raw_value is None:
                missing_fields.append(field)
            elif field not in raw_counts and field in record:
                missing_fields.append(field)
            elif field not in raw_counts:
                missing_fields.append(field)
    if canonical_error:
        status = "invalid"
    elif invalid:
        status = "partial" if verified_fields else "unavailable"
    elif all(field in normalized for field in COUNTING_FIELDS):
        status = "complete"
    elif verified_fields:
        status = "partial"
    else:
        status = "unavailable"
    return {
        "boxScore": box,
        "boxScoreStatus": status,
        "verifiedBoxFields": verified_fields,
        "boxMissingFields": sorted(set(missing_fields)),
        "boxInvalidFields": sorted(set(invalid)),
        "missingScoringInputs": list(counts.get("missingFields") or ()),
        "invalidScoringInputs": list(counts.get("invalidFields") or ()),
        "requiredScoringInputs": list(counts.get("requiredFields") or ()),
    }


def _score_evidence_payload(*, score_status, scoring_status, reason,
                            fpts_source, authoritative_fpts, provisional_fpts,
                            provisional, missing_inputs, invalid_inputs,
                            scoring_version, discipline_required,
                            discipline_verified, canonical_error):
    return {
        "status": score_status,
        "scoringStatus": scoring_status,
        "reason": reason,
        "fptsSource": fpts_source,
        "authoritativeFpts": authoritative_fpts,
        "provisionalFpts": provisional_fpts,
        "provisional": bool(provisional),
        "scoreAvailable": score_status in {SCORE_AUTHORITATIVE, SCORE_PROVISIONAL},
        "missingInputs": list(missing_inputs or ()),
        "invalidInputs": list(invalid_inputs or ()),
        "scoringVersion": scoring_version,
        "disciplineRequired": bool(discipline_required),
        "disciplineVerified": discipline_verified,
        "canonicalLineError": canonical_error,
    }


def _participation_payload(*, status, status_canonical, documented,
                           minutes_evidence, minutes, starter,
                           legacy_inferred, reasons):
    return {
        "status": status,
        "statusCanonical": status_canonical,
        "documented": bool(documented),
        "minutesEvidence": minutes_evidence,
        "minutes": minutes,
        "starter": starter,
        "legacyStatusInferred": bool(legacy_inferred),
        "reasons": list(reasons or ()),
    }


def classify_history_row(row, weights):
    """Classify participation, minutes/box observations and score independently.

    Uses the shared A17a/A16a evidence classifier for status, minutes, count
    validity and canonical scoring.  A verified played positive-minute row
    whose scoring inputs are incomplete/invalid (for example one missing
    required scoring field) still has a verified played participation: it
    occupies its chronological appearance position, retains known minutes,
    starter and usable verified box fields, and reports explicit unavailable
    or provisional FPTS.  Status, minute or final-coverage ambiguity remains
    pending/unknown rather than certifying presence.  DNP and missing scores
    are never scored as zero.
    """
    if row is None:
        score_evidence = _score_evidence_payload(
            score_status=SCORE_PENDING_UNKNOWN,
            scoring_status="not_evaluated", reason="MISSING_FINAL",
            fpts_source=None, authoritative_fpts=None, provisional_fpts=None,
            provisional=False, missing_inputs=[], invalid_inputs=[],
            scoring_version=None, discipline_required=False,
            discipline_verified=None, canonical_error=None)
        participation = _participation_payload(
            status=PARTICIPATION_PENDING_UNKNOWN, status_canonical="unknown",
            documented=False, minutes_evidence="missing", minutes=None,
            starter=None, legacy_inferred=False, reasons=["MISSING_FINAL"])
        return {
            "outcome": MISSING_FINAL_OUTCOME,
            "status": MISSING_FINAL_OUTCOME,
            "resultState": "missing_final",
            "participationStatus": PARTICIPATION_PENDING_UNKNOWN,
            "scoreStatus": SCORE_PENDING_UNKNOWN,
            "scoreAvailable": False,
            "scoringStatus": "not_evaluated",
            "scoringEvidenceStatus": "not_evaluated",
            "scoringEvidenceReason": "MISSING_FINAL",
            "gradeAvailability": "pending_missing_final",
            "hasPlayerRow": False,
            "played": False,
            "minutes": None,
            "fpts": None,
            "authoritativeFpts": None,
            "provisionalFpts": None,
            "fptsSource": None,
            "provisionalScore": False,
            "boxScore": None,
            "boxScoreStatus": "pending_unknown",
            "verifiedBoxFields": [],
            "boxMissingFields": [],
            "boxInvalidFields": [],
            "missingScoringInputs": [],
            "missingScoringInputsRequired": [],
            "invalidScoringInputs": [],
            "requiredScoringInputs": [],
            "scoringVersion": None,
            "starter": None,
            "reason": None,
            "reasons": ["MISSING_FINAL"],
            "observationRevision": None,
            "knownFrom": None,
            "legacyStatusInferred": False,
            "canonicalLineError": None,
            "statusSourceCanonical": None,
            "teamMembershipStatus": "not_evaluated",
            "participationEvidence": participation,
            "scoreEvidence": score_evidence,
        }
    original = row if isinstance(row, dict) else {}
    record = original
    legacy_inferred = False
    if _legacy_row_without_status(original):
        record = {**original, "status": "played"}
        legacy_inferred = True
    try:
        classification = result_evidence.classify_result(
            record, scoring_weights=(weights or {}))
    except Exception as error:
        classification = {
            "resultState": "corrupt_contradictory",
            "status": {"canonicalStatus": "unknown", "documented": False,
                       "mappingRule": "classifier_error"},
            "source": None, "sourceCanonical": None,
            "scoring": {"status": "unavailable_corrupt", "authoritativeFpts": None,
                        "provisionalFpts": None, "computedFpts": None,
                        "authoritativeFptsSource": None,
                        "reason": "CLASSIFIER_ERROR", "config": {},
                        "requiredInputs": [], "missingInputs": [],
                        "invalidInputs": [], "disciplineRequired": False,
                        "disciplineVerified": None},
            "grade": {"availability": "unavailable_corrupt_contradictory",
                      "reason": "CLASSIFIER_ERROR"},
            "appearance": {"minutes": None, "minutesEvidence": "invalid"},
            "observation": {"knownFrom": None, "revisionKnownFrom": None},
            "countEvidence": {},
            "reasons": ["CLASSIFIER_ERROR", str(error)],
        }
    raw_state = classification.get("resultState")
    scoring = classification.get("scoring") or {}
    grade = classification.get("grade") or {}
    appearance = classification.get("appearance") or {}
    observation = classification.get("observation") or {}
    status_mapping = classification.get("status") or {}
    config = scoring.get("config") or {}
    reasons = list(classification.get("reasons") or [])
    canonical_status = status_mapping.get("canonicalStatus")
    documented = bool(status_mapping.get("documented"))
    minutes_evidence = appearance.get("minutesEvidence")
    minutes_value = _finite(appearance.get("minutes", record.get("min")))
    positive_minutes = bool(
        minutes_evidence == "positive" and minutes_value is not None
        and minutes_value > 0)
    score_only_incomplete = bool(
        reasons
        and any(reason in _SCORE_ONLY_INCOMPLETE_REASONS for reason in reasons)
        and all(reason in _SCORE_ONLY_INCOMPLETE_REASONS for reason in reasons))
    participation_played = bool(
        raw_state == "verified_played"
        or (score_only_incomplete and canonical_status == "played"
            and documented and positive_minutes))
    participation_dnp = bool(raw_state == "verified_dnp")
    scoring_version = config.get("scoringVersion")
    status_source = (classification.get("sourceCanonical")
                     or classification.get("source"))
    observed_from = (observation.get("revisionKnownFrom")
                     or observation.get("knownFrom"))

    if participation_played:
        canonical_error = _a16a_validation_error(original)
        if canonical_error:
            reasons = list(reasons) + [
                "CANONICAL_SCORING_LINE_INVALID", canonical_error]
        result_state = ("corrupt_contradictory"
                        if canonical_error and raw_state == "verified_played"
                        else raw_state)
        authoritative = _finite(scoring.get("authoritativeFpts"))
        provisional = _finite(scoring.get("provisionalFpts"))
        score_status = SCORE_UNAVAILABLE
        fpts = None
        fpts_source = None
        provisional_score = False
        authoritative_fpts = None
        provisional_fpts = None
        effective_scoring_status = scoring.get("status")
        scoring_reason = scoring.get("reason")
        if raw_state == "verified_played" and not canonical_error:
            if authoritative is not None:
                score_status = SCORE_AUTHORITATIVE
                fpts = float(authoritative)
                fpts_source = "authoritative"
                authoritative_fpts = float(authoritative)
            elif provisional is not None and scoring.get("status") == (
                    "provisional_unverified_discipline"):
                score_status = SCORE_PROVISIONAL
                fpts = float(provisional)
                fpts_source = "provisional"
                provisional_score = True
                provisional_fpts = float(provisional)
            else:
                score_status = SCORE_UNAVAILABLE
                scoring_reason = (scoring.get("reason")
                                  or grade.get("reason")
                                  or "SCORING_EVIDENCE_UNAVAILABLE")
        elif canonical_error:
            effective_scoring_status = "unavailable_corrupt"
            scoring_reason = "CANONICAL_SCORING_LINE_INVALID"
        elif raw_state == "corrupt_contradictory":
            effective_scoring_status = scoring.get("status") or "unavailable_corrupt"
            scoring_reason = (scoring.get("reason") or grade.get("reason")
                              or "INVALID_COUNT_EVIDENCE")
        else:
            effective_scoring_status = scoring.get("status") or "unavailable_incomplete"
            scoring_reason = (scoring.get("reason") or grade.get("reason")
                              or (reasons[0] if reasons else None))
        box_evidence = _box_evidence(record, classification, canonical_error)
        starter = record.get("starter")
        starter = starter if isinstance(starter, bool) else None
        score_evidence = _score_evidence_payload(
            score_status=score_status, scoring_status=effective_scoring_status,
            reason=scoring_reason, fpts_source=fpts_source,
            authoritative_fpts=authoritative_fpts,
            provisional_fpts=provisional_fpts,
            provisional=provisional_score,
            missing_inputs=(box_evidence["missingScoringInputs"]
                            or scoring.get("missingInputs") or []),
            invalid_inputs=(box_evidence["invalidScoringInputs"]
                            or scoring.get("invalidInputs") or []),
            scoring_version=scoring_version,
            discipline_required=scoring.get("disciplineRequired"),
            discipline_verified=scoring.get("disciplineVerified"),
            canonical_error=canonical_error)
        participation = _participation_payload(
            status=PARTICIPATION_VERIFIED_PLAYED,
            status_canonical=canonical_status,
            documented=documented, minutes_evidence=minutes_evidence,
            minutes=float(minutes_value), starter=starter,
            legacy_inferred=legacy_inferred, reasons=reasons)
        return {
            "outcome": PLAYED_OUTCOME,
            "status": "played",
            "resultState": result_state or "unknown_incomplete",
            "participationStatus": PARTICIPATION_VERIFIED_PLAYED,
            "scoreStatus": score_status,
            "scoreAvailable": fpts is not None,
            "scoringStatus": effective_scoring_status,
            "scoringEvidenceStatus": effective_scoring_status,
            "scoringEvidenceReason": scoring_reason,
            "gradeAvailability": grade.get("availability"),
            "hasPlayerRow": True,
            "played": True,
            "minutes": float(minutes_value),
            "fpts": fpts,
            "authoritativeFpts": authoritative_fpts,
            "provisionalFpts": provisional_fpts,
            "fptsSource": fpts_source,
            "provisionalScore": bool(provisional_score),
            "boxScore": box_evidence["boxScore"],
            "boxScoreStatus": box_evidence["boxScoreStatus"],
            "verifiedBoxFields": box_evidence["verifiedBoxFields"],
            "boxMissingFields": box_evidence["boxMissingFields"],
            "boxInvalidFields": box_evidence["boxInvalidFields"],
            "missingScoringInputs": box_evidence["missingScoringInputs"],
            "missingScoringInputsRequired": list(
                box_evidence["missingScoringInputs"]),
            "invalidScoringInputs": box_evidence["invalidScoringInputs"],
            "requiredScoringInputs": box_evidence["requiredScoringInputs"],
            "scoringVersion": scoring_version,
            "starter": starter,
            "reason": record.get("reason") if record.get("reason") is not None
            else (scoring_reason if score_status in {
                SCORE_UNAVAILABLE, SCORE_PENDING_UNKNOWN} else None),
            "reasons": reasons,
            "observationRevision": observed_from,
            "knownFrom": observation.get("knownFrom"),
            "legacyStatusInferred": legacy_inferred,
            "canonicalLineError": canonical_error,
            "statusSourceCanonical": status_source,
            "teamMembershipStatus": "not_evaluated",
            "participationEvidence": participation,
            "scoreEvidence": score_evidence,
        }
    if participation_dnp:
        score_evidence = _score_evidence_payload(
            score_status=SCORE_NOT_APPLICABLE,
            scoring_status=scoring.get("status") or "not_applicable",
            reason="DOCUMENTED_NONAPPEARANCE_STATUS", fpts_source=None,
            authoritative_fpts=None, provisional_fpts=None, provisional=False,
            missing_inputs=[], invalid_inputs=[],
            scoring_version=scoring_version,
            discipline_required=scoring.get("disciplineRequired"),
            discipline_verified=scoring.get("disciplineVerified"),
            canonical_error=None)
        participation = _participation_payload(
            status=PARTICIPATION_VERIFIED_DNP,
            status_canonical=canonical_status, documented=documented,
            minutes_evidence=minutes_evidence, minutes=None, starter=None,
            legacy_inferred=legacy_inferred, reasons=reasons)
        return {
            "outcome": VERIFIED_DNP_OUTCOME,
            "status": "dnp",
            "resultState": raw_state,
            "participationStatus": PARTICIPATION_VERIFIED_DNP,
            "scoreStatus": SCORE_NOT_APPLICABLE,
            "scoreAvailable": False,
            "scoringStatus": scoring.get("status") or "not_applicable",
            "scoringEvidenceStatus": scoring.get("status") or "not_applicable",
            "scoringEvidenceReason": "DOCUMENTED_NONAPPEARANCE_STATUS",
            "gradeAvailability": grade.get("availability"),
            "hasPlayerRow": True,
            "played": False,
            "minutes": None,
            "fpts": None,
            "authoritativeFpts": None,
            "provisionalFpts": None,
            "fptsSource": None,
            "provisionalScore": False,
            "boxScore": None,
            "boxScoreStatus": "not_applicable",
            "verifiedBoxFields": [],
            "boxMissingFields": [],
            "boxInvalidFields": [],
            "missingScoringInputs": [],
            "missingScoringInputsRequired": [],
            "invalidScoringInputs": [],
            "requiredScoringInputs": [],
            "scoringVersion": scoring_version,
            "starter": None,
            "reason": record.get("reason"),
            "reasons": reasons,
            "observationRevision": observed_from,
            "knownFrom": observation.get("knownFrom"),
            "legacyStatusInferred": legacy_inferred,
            "canonicalLineError": None,
            "statusSourceCanonical": status_source,
            "teamMembershipStatus": "not_evaluated",
            "participationEvidence": participation,
            "scoreEvidence": score_evidence,
        }
    # Any other state (unknown/incomplete/corrupt/missing) with a stored row
    # is a pending/unknown participation outcome: never excluded as DNP, never
    # certified as present and never scored 0.
    reason = (grade.get("reason") or scoring.get("reason")
              or (reasons[0] if reasons else None))
    score_evidence = _score_evidence_payload(
        score_status=SCORE_PENDING_UNKNOWN,
        scoring_status=scoring.get("status") or "unavailable_incomplete",
        reason=reason, fpts_source=None, authoritative_fpts=None,
        provisional_fpts=None, provisional=False,
        missing_inputs=scoring.get("missingInputs") or [],
        invalid_inputs=scoring.get("invalidInputs") or [],
        scoring_version=scoring_version,
        discipline_required=scoring.get("disciplineRequired"),
        discipline_verified=scoring.get("disciplineVerified"),
        canonical_error=None)
    participation = _participation_payload(
        status=PARTICIPATION_PENDING_UNKNOWN,
        status_canonical=canonical_status, documented=documented,
        minutes_evidence=minutes_evidence, minutes=None, starter=None,
        legacy_inferred=legacy_inferred, reasons=reasons)
    return {
        "outcome": MISSING_OUTCOME,
        "status": "missing_outcome",
        "resultState": raw_state or "unknown_incomplete",
        "participationStatus": PARTICIPATION_PENDING_UNKNOWN,
        "scoreStatus": SCORE_PENDING_UNKNOWN,
        "scoreAvailable": False,
        "scoringStatus": scoring.get("status") or "unavailable_incomplete",
        "scoringEvidenceStatus": scoring.get("status") or "unavailable_incomplete",
        "scoringEvidenceReason": reason,
        "gradeAvailability": grade.get("availability"),
        "hasPlayerRow": True,
        "played": False,
        "minutes": None,
        "fpts": None,
        "authoritativeFpts": None,
        "provisionalFpts": None,
        "fptsSource": None,
        "provisionalScore": False,
        "boxScore": None,
        "boxScoreStatus": "pending_unknown",
        "verifiedBoxFields": [],
        "boxMissingFields": [],
        "boxInvalidFields": [],
        "missingScoringInputs": list(scoring.get("missingInputs") or ()),
        "missingScoringInputsRequired": list(
            scoring.get("missingInputs") or ()),
        "invalidScoringInputs": list(scoring.get("invalidInputs") or ()),
        "requiredScoringInputs": list(scoring.get("requiredInputs") or ()),
        "scoringVersion": scoring_version,
        "starter": None,
        "reason": reason,
        "reasons": reasons,
        "observationRevision": observed_from,
        "knownFrom": observation.get("knownFrom"),
        "legacyStatusInferred": legacy_inferred,
        "canonicalLineError": None,
        "statusSourceCanonical": status_source,
        "teamMembershipStatus": "not_evaluated",
        "participationEvidence": participation,
        "scoreEvidence": score_evidence,
    }


def entry_participation_status(entry):
    """Return the additive C15a participation status for a history entry."""
    if not isinstance(entry, dict):
        return PARTICIPATION_PENDING_UNKNOWN
    status = entry.get("participationStatus")
    if status in VALID_PARTICIPATION_STATUSES:
        return status
    outcome = entry.get("outcome")
    if outcome == PLAYED_OUTCOME:
        return PARTICIPATION_VERIFIED_PLAYED
    if outcome == VERIFIED_DNP_OUTCOME:
        return PARTICIPATION_VERIFIED_DNP
    return PARTICIPATION_PENDING_UNKNOWN


def entry_score_status(entry):
    """Return the additive C15a score-evidence status for a history entry."""
    if not isinstance(entry, dict):
        return SCORE_PENDING_UNKNOWN
    status = entry.get("scoreStatus")
    if status in VALID_SCORE_STATUSES:
        return status
    participation = entry_participation_status(entry)
    if participation == PARTICIPATION_VERIFIED_DNP:
        return SCORE_NOT_APPLICABLE
    if participation != PARTICIPATION_VERIFIED_PLAYED:
        return SCORE_PENDING_UNKNOWN
    if _finite(entry.get("fpts")) is None:
        return SCORE_UNAVAILABLE
    if entry.get("provisionalScore") or entry.get("fptsSource") == "provisional":
        return SCORE_PROVISIONAL
    return SCORE_AUTHORITATIVE


def entry_sample_counts(entries):
    """Shared attendance, minutes and score-cohort sample counts.

    Attendance is the verified played-appearance set (regardless of score
    availability); minutes are verified positive minutes attached to those
    appearances; authoritative, provisional and unscorable played cohorts are
    kept separate with their matching minutes/exposure denominators.
    """
    entries = [entry for entry in (entries or ()) if isinstance(entry, dict)]
    played = [entry for entry in entries
              if entry_participation_status(entry) == PARTICIPATION_VERIFIED_PLAYED]
    dnp = [entry for entry in entries
           if entry_participation_status(entry) == PARTICIPATION_VERIFIED_DNP]
    missing_final = [entry for entry in entries
                     if entry.get("outcome") == MISSING_FINAL_OUTCOME]
    missing_outcome = [entry for entry in entries
                       if entry.get("outcome") == MISSING_OUTCOME]
    unknown_membership = [entry for entry in entries
                          if entry.get("outcome") == UNKNOWN_MEMBERSHIP_OUTCOME]
    authoritative = [entry for entry in played
                     if entry_score_status(entry) == SCORE_AUTHORITATIVE]
    provisional = [entry for entry in played
                   if entry_score_status(entry) == SCORE_PROVISIONAL]
    unscorable = [entry for entry in played
                  if entry_score_status(entry) not in {
                      SCORE_AUTHORITATIVE, SCORE_PROVISIONAL}]

    def _minutes(group):
        total = 0.0
        count = 0
        for entry in group:
            value = _finite(entry.get("minutes"))
            if value is not None:
                total += value
                count += 1
        return round(total, 2), count

    def _fpts(group):
        return [value for value in (_finite(entry.get("fpts")) for entry in group)
                if value is not None]

    total_minutes, minutes_count = _minutes(played)
    auth_minutes, auth_minutes_count = _minutes(authoritative)
    prov_minutes, prov_minutes_count = _minutes(provisional)
    unscore_minutes, unscore_minutes_count = _minutes(unscorable)
    auth_fpts = _fpts(authoritative)
    prov_fpts = _fpts(provisional)
    combined_fpts = _fpts(authoritative + provisional)
    return {
        "selectedGames": len(entries),
        "playedAppearances": len(played),
        "attendanceAppearances": len(played),
        "minutesSampleSize": minutes_count,
        "totalMinutes": total_minutes,
        "authoritativeSampleSize": len(authoritative),
        "authoritativeScoredAppearances": len(authoritative),
        "provisionalSampleSize": len(provisional),
        "provisionalScoredAppearances": len(provisional),
        "scoredAppearances": len(authoritative) + len(provisional),
        "scoredSampleSize": len(authoritative) + len(provisional),
        "unscorablePlayedAppearances": len(unscorable),
        "unscorableSampleSize": len(unscorable),
        "authoritativeMinutes": auth_minutes,
        "provisionalMinutes": prov_minutes,
        "scoredMinutes": round(auth_minutes + prov_minutes, 2),
        "unscorableMinutes": unscore_minutes,
        "authoritativeMinutesSampleSize": auth_minutes_count,
        "provisionalMinutesSampleSize": prov_minutes_count,
        "unscorableMinutesSampleSize": unscore_minutes_count,
        "playedZeroAppearances": sum(1 for value in combined_fpts if value == 0.0),
        "authoritativeZeroAppearances": sum(1 for value in auth_fpts if value == 0.0),
        "provisionalZeroAppearances": sum(1 for value in prov_fpts if value == 0.0),
        "verifiedDnp": len(dnp),
        "missingFinal": len(missing_final),
        "missingOutcome": len(missing_outcome),
        "unknownTeamMembership": len(unknown_membership),
    }


def fpts_per36(fpts_total, minutes_total):
    """FPTS per 36 using only the matching score cohort's minutes."""
    if not minutes_total or minutes_total <= 0:
        return None
    return round(36.0 * float(fpts_total) / float(minutes_total), 2)


def team_game_rows_at(db, as_of, *, cutoff_date=None, resolver=None):
    """Resolve team-game rows known at ``as_of`` using the A13a resolver.

    Later corrections and newly imported team games remain invisible to older
    snapshots.  Legacy rows with blank/missing availability metadata are
    available (explicitly labelled ``legacyBlank``), mirroring appearance rows.
    """
    from . import revision_store

    stamp = _utc_stamp(as_of)
    if stamp is None:
        raise ValueError("as_of needs a valid timestamp")
    runtime = resolver or revision_store.RevisionResolver(
        db, kinds=(revision_store.TEAM_GAME,))
    cutoff = _date_text(cutoff_date)
    keys = set()
    try:
        for game, team in db.execute("SELECT game,team FROM team_games"):
            keys.add((str(game), str(team)))
        for game, team in db.execute(
                "SELECT DISTINCT game,team FROM team_game_revisions"):
            keys.add((str(game), str(team)))
    except Exception:
        for key in runtime._records.get(revision_store.TEAM_GAME, {}):  # pragma: no cover
            keys.add(key)
    rows = []
    status_counts = defaultdict(int)
    excluded_future = []
    excluded_other = []
    first_known = []
    for game, team in sorted(keys):
        resolved = runtime.resolve(revision_store.TEAM_GAME, game, team, stamp)
        status = resolved.get("status")
        if status != revision_store.STATUS_AVAILABLE or not resolved.get("available"):
            # Keys whose first known version is after the read cut are simply
            # unknown at this point in time; do not leak their existence into
            # the older snapshot's coverage metadata.
            if status in {"future_unknown", "futureUnknown"}:
                continue
            if status == revision_store.STATUS_MISSING:
                status_counts["missing"] += 1
                excluded_other.append(game)
            else:
                status_counts[status or "unavailable"] += 1
                excluded_other.append(game)
            continue
        body = resolved.get("body")
        if not isinstance(body, dict):
            status_counts["unreadable"] += 1
            excluded_other.append(game)
            continue
        day = _date_text(body.get("date") or resolved.get("date"))
        if cutoff is not None and day is not None and day > cutoff:
            status_counts["afterCutoff"] += 1
            excluded_other.append(game)
            continue
        row = dict(body)
        row["game"] = str(row.get("game", game))
        row["team"] = str(row.get("team", team))
        if day is not None:
            row["date"] = day
        row["_historyAsOf"] = {
            "status": status,
            "knownFrom": resolved.get("knownFrom"),
            "knownUntil": resolved.get("knownUntil"),
            "revisionId": resolved.get("revisionId"),
            "bodySha256": resolved.get("bodySha256"),
            "source": resolved.get("source"),
            "verified": bool(resolved.get("verified")),
            "legacyBlank": bool(resolved.get("legacyBlank")),
            "backdated": bool(resolved.get("backdated")),
            "current": bool(resolved.get("current")),
        }
        rows.append(row)
        status_counts["available"] += 1
        if resolved.get("knownFrom") not in (None, ""):
            first_known.append(resolved.get("knownFrom"))
    rows.sort(key=lambda row: (str(row.get("date") or ""),
                               str(row.get("game") or ""),
                               str(row.get("team") or "")))
    coverage = {
        "available": bool(rows),
        "source": "revision_store.TeamGameResolver",
        "asOf": stamp.isoformat(),
        "cutoffDate": cutoff,
        "rowCount": len(rows),
        "entityCount": len({(row.get("game"), row.get("team")) for row in rows}),
        "gameCount": len({str(row.get("game")) for row in rows}),
        "statusCounts": dict(sorted(status_counts.items())),
        "futureUnknownGameIds": sorted({g for g in excluded_future}),
        "excludedGameIds": sorted({g for g in excluded_other}),
        "legacyBlankCount": sum(
            1 for row in rows if row["_historyAsOf"].get("legacyBlank")),
        "verifiedVersionCount": sum(
            1 for row in rows if row["_historyAsOf"].get("verified")),
        "knownFromRange": ({"from": min(first_known), "to": max(first_known)}
                           if first_known else None),
        "strictPointInTime": True,
    }
    return {"rows": rows, "coverage": coverage}


def _membership_for_day(team_id, day, spells):
    if day is None:
        return False, None, None
    verified = []
    for spell in spells or ():
        start, end = spell.get("from"), spell.get("to")
        if start and day < str(start)[:10]:
            continue
        if end and day > str(end)[:10]:
            continue
        if str(spell.get("teamId")) != str(team_id):
            continue
        if spell.get("verified"):
            verified.append(spell)
    if verified:
        verified.sort(key=lambda item: int(item.get("basis") == "observed_team_rows"),
                      reverse=True)
        return True, True, verified[0].get("basis")
    other_verified = any(
        spell.get("verified") and
        (not spell.get("from") or day >= str(spell.get("from"))[:10]) and
        (not spell.get("to") or day <= str(spell.get("to"))[:10])
        for spell in spells or ())
    if not other_verified:
        for spell in spells or ():
            start, end = spell.get("from"), spell.get("to")
            if start and day < str(start)[:10]:
                continue
            if end and day > str(end)[:10]:
                continue
            if str(spell.get("teamId")) == str(team_id) and not spell.get("verified"):
                return True, False, spell.get("basis")
    return False, None, None


def _spells_and_trades(rows, *, player_id, person, schedule_context,
                       membership_resolution, role_events, as_of, explicit_team):
    from . import player_schedule

    if isinstance(membership_resolution, dict):
        membership = membership_resolution.get("membership") or {}
        spells = [dict(spell) for spell in membership.get("spells") or ()
                  if isinstance(spell, dict)]
        trades = [dict(event) for event in membership.get("tradeEvents") or ()
                  if isinstance(event, dict)]
        meta = {
            "proxyTeam": membership.get("proxyTeam"),
            "proxyBasis": membership.get("proxyBasis"),
            "lastPlayedTeam": membership.get("lastPlayedTeam"),
            "snapshotTeam": membership.get("snapshotTeam"),
            "verified": bool(membership.get("verified")),
        }
    else:
        context = schedule_context if isinstance(schedule_context, dict) else {
            "teamAliases": {}, "available": False}
        try:
            spells, _normalized, trades, derived_meta = player_schedule.derive_team_spells(
                str(player_id or ""), person, rows, role_events or [], context,
                as_of=as_of)
            meta = {
                "proxyTeam": derived_meta.get("proxyTeam"),
                "proxyBasis": derived_meta.get("proxyBasis"),
                "lastPlayedTeam": derived_meta.get("lastPlayedTeam"),
                "snapshotTeam": derived_meta.get("snapshotTeam"),
                "verified": any(bool(spell.get("verified")) for spell in spells),
            }
        except Exception:
            spells, trades, meta = [], [], {
                "proxyTeam": None, "proxyBasis": None, "lastPlayedTeam": None,
                "snapshotTeam": None, "verified": False}
    aliases = (schedule_context or {}).get("teamAliases") or {}
    canonical_spells = []
    for spell in spells:
        copied = dict(spell)
        team = _canonical_team(spell.get("teamId"), aliases)
        if team is None:
            continue
        copied["teamId"] = team
        canonical_spells.append(copied)
    spells = canonical_spells
    canonical_trades = []
    for event in trades:
        copied = dict(event)
        if copied.get("fromTeam") is not None:
            copied["fromTeam"] = _canonical_team(copied.get("fromTeam"), aliases)
        if copied.get("toTeam") is not None:
            copied["toTeam"] = _canonical_team(copied.get("toTeam"), aliases)
        elif copied.get("team") is not None:
            copied["toTeam"] = _canonical_team(copied.get("team"), aliases)
        canonical_trades.append(copied)
    explicit = _canonical_team(explicit_team, aliases)
    if explicit and not any(str(spell.get("teamId")) == str(explicit)
                            and not spell.get("verified") for spell in spells):
        if not any(str(spell.get("teamId")) == str(explicit) for spell in spells):
            spells.append({
                "teamId": explicit, "from": None, "to": None,
                "verified": False, "basis": "explicit_team_proxy",
                "gameIds": [], "source": "explicit_team_argument",
            })
    if meta.get("proxyTeam") is not None:
        meta["proxyTeam"] = _canonical_team(meta.get("proxyTeam"), aliases)
    for key in ("lastPlayedTeam", "snapshotTeam"):
        if meta.get(key) is not None:
            meta[key] = _canonical_team(meta.get(key), aliases)
    return spells, sorted(canonical_trades,
                          key=lambda event: (str(event.get("effectiveDate") or ""),
                                             str(event.get("knownFrom") or ""))), meta


def _trade_team_on(day, trades):
    chosen = None
    for event in trades or ():
        effective = _date_text(event.get("effectiveDate"))
        if effective and day and effective <= day:
            to_team = event.get("toTeam") or event.get("team")
            if to_team is not None:
                chosen = str(to_team)
    return chosen


def _final_coverage_lookup(db, as_of, game_ids):
    """As-of game/player final coverage lookup (B02 resolver contract).

    Selects the coverage state revision known at ``as_of`` through the shared
    :class:`final_coverage.FinalCoverageResolver`; never reads a later
    identical re-fetch timestamp or a later correction as earlier evidence.
    """
    if db is None or not game_ids:
        return {}
    try:
        from . import final_coverage
    except Exception:
        return {}
    stamp = _utc_stamp(as_of)
    if stamp is None:
        return {}
    resolver = final_coverage.FinalCoverageResolver(db)
    output = {}
    for game_id in sorted({str(value) for value in game_ids if value is not None}):
        try:
            resolved = resolver.resolve_game(game_id, stamp)
        except Exception:
            continue
        if not resolved.get("knownAtCutoff"):
            continue
        verified = bool(resolved.get("verifiedFinal"))
        completion_iso = None
        for value in (resolved.get("finalKnownFrom"),
                      resolved.get("finalObservedAt")):
            parsed = _utc_stamp(value)
            if parsed is not None:
                completion_iso = parsed.isoformat()
                break
        completion_pending = bool(
            verified and (completion_iso is None or completion_iso > stamp.isoformat()))
        players = {}
        try:
            players = resolver.resolve_players(game_id, stamp)
        except Exception:
            players = {}
        output[game_id] = {
            "knownAtCutoff": True,
            "finalKnownFrom": resolved.get("finalKnownFrom"),
            "finalObservedAt": resolved.get("finalObservedAt"),
            "verifiedFinal": verified,
            "stale": bool(resolved.get("stale")),
            "boxComplete": bool(resolved.get("boxComplete")),
            "dnpStatusComplete": bool(resolved.get("dnpStatusComplete")),
            "playerCoverageComplete": bool(resolved.get("playerCoverageComplete")),
            "coverageStatus": resolved.get("coverageStatus"),
            "finalSource": resolved.get("finalSource"),
            "finalRevision": resolved.get("finalRevision"),
            "finalStatus": resolved.get("finalStatus"),
            "stateRevision": resolved.get("stateRevision"),
            "stateDigest": resolved.get("stateDigest"),
            "availabilityFrom": resolved.get("availabilityFrom"),
            "availabilityUntil": resolved.get("availabilityUntil"),
            "availabilityKnown": resolved.get("availabilityKnown"),
            "availabilityBasis": resolved.get("availabilityBasis"),
            "legacy": bool(resolved.get("legacy")),
            "sourceTable": resolved.get("sourceTable"),
            "changeReason": resolved.get("changeReason"),
            "scheduleState": resolved.get("scheduleState"),
            "scheduleStatusText": resolved.get("scheduleStatusText"),
            "requiredPlayers": list(resolved.get("requiredPlayers") or ()),
            "availablePlayers": list(resolved.get("availablePlayers") or ()),
            "missingPlayers": list(resolved.get("missingPlayers") or ()),
            "unresolvedReasons": list(resolved.get("unresolvedReasons") or ()),
            "optionalGaps": list(resolved.get("optionalGaps") or ()),
            "completionPending": completion_pending,
            "completionReason": ("verified_completion_not_yet_observed"
                                 if completion_pending else None),
            "players": players,
        }
    return output


def _completion_state_for_history(db, game_id, player_id, as_of):
    """As-of C09 completion eligibility for one player/history game.

    Prefers ``final_resolution.completion_check_at`` when the C09 contract is
    present in the tree; otherwise normalizes the shared B02
    ``final_coverage.FinalCoverageResolver.resolve`` result using the same
    C09 state taxonomy.  A coverage state whose first availability is after the
    requested historical snapshot was not observable at that cutoff and is
    treated as legacy absence so later final rows never leak into earlier
    history reads.
    """
    if db is None or game_id is None or as_of is None:
        return None
    stamp = _utc_stamp(as_of)
    if stamp is None:
        return None
    game_text = str(game_id)
    pid = None if player_id is None else str(player_id)
    checked = None
    contract_version = None
    source = None
    try:
        from . import final_resolution
        checker = getattr(final_resolution, "completion_check_at", None)
    except Exception:
        checker = None
    if callable(checker):
        try:
            raw = checker(db, game_text, pid, stamp)
        except Exception:
            raw = None
        if isinstance(raw, dict):
            checked = raw
            contract_version = (raw.get("contractVersion")
                                or "c09-final-completion-grading-1")
            source = "final_resolution.completion_check_at"
    if checked is None:
        try:
            from . import final_coverage
            raw = final_coverage.FinalCoverageResolver(db).resolve(
                game_text, pid, stamp)
        except Exception:
            return None
        if not isinstance(raw, dict):
            return None
        present = bool(raw.get("present"))
        checked_flag = bool(raw.get("checked"))
        future_known = bool(raw.get("futureKnown"))
        known_at_cutoff = raw.get("knownAtCutoff")
        known_at_cutoff = (True if known_at_cutoff is None
                           else bool(known_at_cutoff))
        verified = bool(raw.get("verifiedFinal"))
        blocks = bool(raw.get("blocksScoring"))
        legacy = bool(raw.get("legacy"))
        coverage_status = str(raw.get("coverageStatus") or "").lower()
        legacy_absent = (not checked_flag and not present)
        if (not legacy_absent and future_known and present
                and not known_at_cutoff):
            # State first became available after the historical cutoff; it is
            # not observable evidence at this snapshot.
            legacy_absent = True
        if legacy_absent:
            state, block_kind, reason = "absent_legacy", "none", None
        elif blocks:
            raw_reason = (raw.get("completionReason")
                          or "verified_completion_not_yet_observed")
            if raw_reason == "verified_completion_not_yet_observed":
                state = "pending_completion"
            elif raw_reason == "verified_final_missing_player_status":
                state = "pending_player_coverage"
            else:
                state = "pending_other"
            block_kind, reason = "pending", raw_reason
        elif verified:
            state = "complete_legacy" if legacy else "complete"
            block_kind, reason = "none", None
        elif legacy:
            state, block_kind = "legacy_unverified", "unavailable"
            reason = "verified_final_legacy_unverified"
        elif raw.get("stale") or coverage_status == "stale":
            state, block_kind, reason = (
                "stale", "unavailable", "verified_final_stale")
        elif coverage_status == "failed":
            state, block_kind, reason = (
                "failed", "unavailable", "verified_final_failed")
        elif coverage_status == "incomplete":
            state, block_kind, reason = (
                "incomplete", "unavailable", "verified_final_incomplete")
        elif coverage_status in {"postponed", "cancelled", "canceled",
                                 "scheduled", "unknown", "in_progress"}:
            state, block_kind, reason = (
                "not_final", "unavailable", "verified_final_not_complete")
        else:
            state, block_kind, reason = (
                "unverified", "unavailable", "verified_final_unverified")
        checked = {
            "checked": checked_flag,
            "present": present,
            "verifiedFinal": verified,
            "blocksScoring": blocks,
            "eligibleForGrading": block_kind == "none",
            "blockKind": block_kind,
            "completionState": state,
            "reason": reason,
            "completionReason": (raw.get("completionReason") if blocks
                                 else None),
            "legacy": legacy or legacy_absent,
            "legacyAbsent": legacy_absent,
            "legacyCoverage": legacy or legacy_absent,
            "finalKnownFrom": raw.get("finalKnownFrom"),
            "finalObservedAt": raw.get("finalObservedAt"),
            "finalSource": raw.get("finalSource"),
            "finalRevision": raw.get("finalRevision"),
            "coverageStatus": raw.get("coverageStatus"),
            "playerCoverage": raw.get("playerCoverage"),
            "stateRevision": raw.get("stateRevision"),
            "coverageRevision": raw.get("stateRevision"),
            "availabilityFrom": raw.get("availabilityFrom"),
            "availabilityKnown": raw.get("availabilityKnown"),
            "availabilityBasis": raw.get("availabilityBasis"),
            "knownAtCutoff": known_at_cutoff,
            "futureKnown": future_known,
            "stale": bool(raw.get("stale") or coverage_status == "stale"),
            "failedRefetchFallback": None,
            "surfaceRevision": {
                "stateRevision": raw.get("stateRevision"),
                "coverageRevision": raw.get("stateRevision"),
                "finalRevision": raw.get("finalRevision"),
                "availabilityFrom": raw.get("availabilityFrom"),
                "failedAttemptStateRevision": None,
            },
        }
        contract_version = "c09-final-completion-grading-1-compat-b02"
        source = "final_coverage.FinalCoverageResolver.resolve"
    # Future-only coverage states (first available after the requested cutoff)
    # do not leak into an earlier historical history snapshot.
    if (checked.get("futureKnown") and not checked.get("knownAtCutoff")
            and checked.get("completionState") != "absent_legacy"):
        checked = {
            **checked,
            "eligibleForGrading": True,
            "blockKind": "none",
            "completionState": "absent_legacy",
            "legacy": True,
            "legacyAbsent": True,
            "legacyCoverage": True,
            "reason": None,
            "completionReason": None,
        }
    return {
        "contractVersion": contract_version,
        "source": source,
        "checked": bool(checked.get("checked")),
        "present": bool(checked.get("present")),
        "verifiedFinal": bool(checked.get("verifiedFinal")),
        "blocksScoring": bool(checked.get("blocksScoring")),
        "eligibleForGrading": bool(checked.get("eligibleForGrading")),
        "blockKind": checked.get("blockKind") or (
            "none" if checked.get("eligibleForGrading") else "unavailable"),
        "completionState": checked.get("completionState"),
        "reason": checked.get("reason"),
        "completionReason": (checked.get("completionReason")
                             or checked.get("reason")),
        "legacy": bool(checked.get("legacy")),
        "legacyAbsent": bool(checked.get("legacyAbsent")),
        "legacyCoverage": bool(checked.get("legacyCoverage")),
        "finalKnownFrom": checked.get("finalKnownFrom"),
        "finalObservedAt": checked.get("finalObservedAt"),
        "finalSource": checked.get("finalSource"),
        "finalRevision": checked.get("finalRevision"),
        "coverageStatus": checked.get("coverageStatus"),
        "playerCoverage": checked.get("playerCoverage"),
        "stateRevision": checked.get("stateRevision"),
        "coverageRevision": checked.get("coverageRevision"),
        "availabilityFrom": checked.get("availabilityFrom"),
        "availabilityKnown": checked.get("availabilityKnown"),
        "availabilityBasis": checked.get("availabilityBasis"),
        "knownAtCutoff": bool(checked.get("knownAtCutoff")),
        "futureKnown": bool(checked.get("futureKnown")),
        "stale": bool(checked.get("stale")),
        "failedRefetchFallback": checked.get("failedRefetchFallback"),
        "surfaceRevision": checked.get("surfaceRevision"),
    }


def sanitize_appearance_coverage(coverage, as_of):
    """Keep an older snapshot's coverage free of later-known entities."""
    if not isinstance(coverage, dict):
        return coverage
    stamp = _utc_stamp(as_of)
    indicators = {}
    for key, first_known in (coverage.get("firstKnownIndicators") or {}).items():
        if not first_known:
            indicators[key] = first_known
            continue
        try:
            parsed_first = _utc_stamp(first_known)
        except Exception:
            parsed_first = None
        if parsed_first is not None and stamp is not None:
            if parsed_first <= stamp:
                indicators[key] = first_known
        else:
            indicators[key] = first_known
    return {
        **coverage,
        "firstKnownIndicators": indicators,
        "futureUnknown": 0,
        "future_unknown": 0,
    }


def _public_entry(entry):
    keys = (
        "gameId", "date", "team", "teamId", "outcome", "status", "resultState",
        "participationStatus", "scoreStatus", "scoreAvailable",
        "scoringStatus", "scoringEvidenceStatus", "scoringEvidenceReason",
        "gradeAvailability", "hasPlayerRow", "played",
        "minutes", "fpts", "authoritativeFpts", "provisionalFpts",
        "fptsSource", "provisionalScore", "boxScore", "boxScoreStatus",
        "verifiedBoxFields", "boxMissingFields", "boxInvalidFields",
        "missingScoringInputs", "invalidScoringInputs", "requiredScoringInputs",
        "scoringVersion", "starter", "reason", "reasons",
        "observationRevision", "knownFrom", "legacyStatusInferred",
        "canonicalLineError", "statusSourceCanonical", "teamMembershipStatus",
        "completionState", "completionBlockKind", "completionEligible",
        "completionReason", "completionMismatch", "membershipVerified",
        "membershipBasis", "membershipProvisional", "timingVerified",
        "timingBasis", "provisional", "source", "appearanceSource",
        "coverageGaps", "finalCoverage", "playerFinalCoverage",
        "participationEvidence", "scoreEvidence",
    )
    return {key: entry.get(key) for key in keys if key in entry}


def resolve_history_window(
        rows, *, n=10, window=WINDOW_APPEARANCES, weights=None, score_fn=None,
        cutoff_date=None, as_of=None, team=None, person=None, player_id=None,
        team_game_rows=None, team_game_coverage=None, schedule_context=None,
        membership_resolution=None, role_events=None, restrictions=None,
        db=None, league=None, season=None, final_coverage=None):

    if window not in VALID_WINDOWS:
        raise ValueError("window must be appearances or teamGames")
    weights = dict(weights or {})
    cutoff = _date_text(cutoff_date)
    if cutoff is None and as_of is not None:
        stamp = _utc_stamp(as_of)
        cutoff = stamp.date().isoformat() if stamp is not None else None
    as_of_text = None
    if as_of is not None:
        stamp_value = _utc_stamp(as_of)
        as_of_text = stamp_value.isoformat() if stamp_value is not None else str(as_of)

    raw_rows = [dict(row) for row in (rows or ()) if isinstance(row, dict)]
    for row in raw_rows:
        if row.get("game") is not None:
            row["game"] = str(row["game"])
        if row.get("gameId") is not None and row.get("game") is None:
            row["game"] = str(row["gameId"])
        if row.get("date") is not None:
            row["date"] = _date_text(row.get("date")) or str(row.get("date"))[:10]
    cutoff_rows = [row for row in raw_rows
                   if _date_text(row.get("date")) is not None
                   and (cutoff is None or _date_text(row.get("date")) <= cutoff)]
    cutoff_rows.sort(key=lambda row: (str(row.get("date") or ""),
                                      str(row.get("game") or "")))

    aliases = (schedule_context or {}).get("teamAliases") or {}
    spells, trades, membership_meta = _spells_and_trades(
        cutoff_rows, player_id=player_id, person=person,
        schedule_context=schedule_context,
        membership_resolution=membership_resolution,
        role_events=role_events, as_of=as_of_text, explicit_team=team)
    observed_team_rows = []
    for row in cutoff_rows:
        raw_team = row.get("team")
        if raw_team in (None, ""):
            continue
        team_id = _canonical_team(raw_team, aliases)
        day = _date_text(row.get("date"))
        if team_id and day:
            observed_team_rows.append((day, str(row.get("game") or ""), team_id))
    observed_team_rows.sort()

    def trade_team(day):
        return _trade_team_on(day, trades)

    def bracket_ambiguous(day, game_id):
        if not day or not observed_team_rows:
            return False
        before = [item for item in observed_team_rows
                  if item[0] <= day and not (game_id and item[1] == str(game_id))]
        after = [item for item in observed_team_rows
                 if item[0] >= day and not (game_id and item[1] == str(game_id))]
        if not before or not after:
            return False
        return before[-1][2] != after[0][2]

    # Appearance rows (coverage gating and selection happen after the
    # as-of final-coverage lookup below so it covers appearance games too).
    classified_rows = []
    for row in cutoff_rows:
        evidence = classify_history_row(row, weights)
        classified_rows.append({
            **evidence,
            "gameId": str(row.get("game") or row.get("gameId") or ""),
            "date": _date_text(row.get("date")),
            "team": _canonical_team(row.get("team"), aliases),
            "row": row,
        })

    # Team-game candidates.
    ignore_row_only = (team_game_rows is not None
                       and len(team_game_rows) == 0
                       and not (schedule_context or {}).get("available"))
    schedule_games = ((schedule_context or {}).get("gamesById")
                      if (schedule_context or {}).get("available") else {}) or {}
    schedule_by_id = {}
    for game_id, game in schedule_games.items():
        if not isinstance(game, dict):
            continue
        day = _date_text(game.get("date"))
        if day is None:
            continue
        if cutoff is not None and day > cutoff:
            continue
        teams = set()
        for key in ("homeTeamId", "awayTeamId", "teamId"):
            value = game.get(key)
            if value not in (None, ""):
                teams.add(_canonical_team(value, aliases))
        for key in ("home", "away", "team"):
            value = game.get(key)
            if value not in (None, "") and not teams:
                teams.add(_canonical_team(value, aliases))
        teams.discard(None)
        if teams:
            schedule_by_id[str(game_id)] = {"game": dict(game), "teams": teams,
                                             "date": day}

    candidate_teams = defaultdict(set)
    candidate_dates = {}
    candidate_rows = defaultdict(list)
    row_game_ids = {str(row.get("game")) for row in cutoff_rows
                    if row.get("game") is not None}
    spell_team_ids = {str(spell.get("teamId")) for spell in spells
                      if spell.get("teamId") is not None}
    # Restrict the candidate universe to the player's spell teams plus any
    # represented player game (a represented game with conflicting metadata is
    # still reported as unknown membership rather than silently dropped).
    if team_game_rows is not None:
        for row in team_game_rows:
            if not isinstance(row, dict):
                continue
            game_id = row.get("game")
            team = row.get("team")
            if game_id is None or team in (None, ""):
                continue
            day = _date_text(row.get("date"))
            if day is None:
                continue
            if cutoff is not None and day > cutoff:
                continue
            game_id = str(game_id)
            team = _canonical_team(team, aliases)
            if (spell_team_ids and team not in spell_team_ids
                    and game_id not in row_game_ids):
                continue
            candidate_teams[game_id].add(team)
            candidate_dates[game_id] = max(candidate_dates.get(game_id, day), day)
            candidate_rows[game_id].append(row)
    for game_id, item in schedule_by_id.items():
        teams = set(item["teams"])
        if spell_team_ids and not (teams & spell_team_ids) and game_id not in row_game_ids:
            continue
        candidate_teams[game_id] |= teams
        candidate_dates[game_id] = max(candidate_dates.get(game_id, item["date"]),
                                       item["date"])
    if not ignore_row_only:
        for row in cutoff_rows:
            game_id = row.get("game")
            if not game_id:
                continue
            game_id = str(game_id)
            day = _date_text(row.get("date"))
            if day is None or (cutoff is not None and day > cutoff):
                continue
            candidate_rows[game_id].append(row)
            if game_id not in candidate_dates:
                candidate_dates[game_id] = day
            if game_id not in schedule_by_id and not candidate_teams.get(game_id):
                # A represented player row without team-game metadata remains a
                # candidate reported as unknown membership, matching the legacy
                # safety rule rather than silently dropping it.  Existing
                # team-game metadata is never overwritten by a row team mark.
                row_team = _canonical_team(row.get("team"), aliases)
                if row_team:
                    candidate_teams[game_id].add(row_team)
    if team_game_rows is None and not schedule_by_id:
        team_mode = "unavailable"
    elif not candidate_teams and not candidate_rows:
        team_mode = "empty"
    elif ignore_row_only:
        team_mode = "empty"
    else:
        team_mode = "available"

    # Determine row for each game (latest if duplicates).
    game_row = {}
    for row in cutoff_rows:
        game_id = row.get("game")
        if game_id:
            key = str(game_id)
            existing = game_row.get(key)
            if existing is None or (str(row.get("date") or "") >=
                                    str(existing.get("date") or "")):
                game_row[key] = row

    final_game_ids = {game_id for game_id in candidate_dates}
    final_game_ids.update(
        str(row.get("game")) for row in cutoff_rows
        if row.get("game") is not None)
    if final_coverage is None:
        final_coverage = _final_coverage_lookup(db, as_of_text, final_game_ids)
    elif not isinstance(final_coverage, dict):
        final_coverage = {}

    completion_cache = {}

    def _completion_for(pid, game_id):
        key = (str(pid) if pid is not None else None, str(game_id))
        if key not in completion_cache:
            completion_cache[key] = _completion_state_for_history(
                db, str(game_id), pid, as_of_text)
        return completion_cache[key]

    def _coverage_public(coverage_entry, player_cov=None, completion=None):
        coverage_entry = coverage_entry or {}
        completion = completion or {}
        payload = {
            "knownAtCutoff": bool(coverage_entry.get("knownAtCutoff")),
            "stateRevision": (completion.get("stateRevision")
                              or coverage_entry.get("stateRevision")),
            "availabilityFrom": (completion.get("availabilityFrom")
                                 or coverage_entry.get("availabilityFrom")),
            "availabilityUntil": coverage_entry.get("availabilityUntil"),
            "availabilityKnown": (completion.get("availabilityKnown")
                                  if completion.get("availabilityKnown") is not None
                                  else coverage_entry.get("availabilityKnown")),
            "availabilityBasis": (completion.get("availabilityBasis")
                                  or coverage_entry.get("availabilityBasis")),
            "legacy": bool(completion.get("legacy")
                           if completion else coverage_entry.get("legacy")),
            "legacyAbsent": bool(completion.get("legacyAbsent")),
            "verifiedFinal": bool(
                completion.get("verifiedFinal")
                if completion else coverage_entry.get("verifiedFinal")),
            "stale": bool(completion.get("stale")
                          if completion else coverage_entry.get("stale")),
            "coverageStatus": (completion.get("coverageStatus")
                               or coverage_entry.get("coverageStatus")),
            "finalSource": (completion.get("finalSource")
                            or coverage_entry.get("finalSource")),
            "finalRevision": (completion.get("finalRevision")
                              or coverage_entry.get("finalRevision")),
            "finalKnownFrom": (completion.get("finalKnownFrom")
                               or coverage_entry.get("finalKnownFrom")),
            "finalStatus": coverage_entry.get("finalStatus"),
            "sourceTable": coverage_entry.get("sourceTable"),
            "changeReason": coverage_entry.get("changeReason"),
            "completionPending": bool(
                completion.get("completionState") in {
                    "pending_completion", "pending_player_coverage",
                    "pending_other"}
                if completion else coverage_entry.get("completionPending")),
            "completionReason": (completion.get("reason")
                                 if completion else
                                 coverage_entry.get("completionReason")),
            "completionState": completion.get("completionState"),
            "completionBlockKind": completion.get("blockKind"),
            "completionEligible": (bool(completion.get("eligibleForGrading"))
                                   if completion else None),
            "completionContractVersion": completion.get("contractVersion"),
            "completionSource": completion.get("source"),
            "failedRefetchFallback": completion.get("failedRefetchFallback"),
            "surfaceRevision": completion.get("surfaceRevision"),
            "playerCoverage": player_cov,
        }
        return payload

    def _downgrade_coverage_entry(entry, *, reason, result_state, gaps,
                                  grading_available=None):
        if entry.get("outcome") in {PLAYED_OUTCOME, VERIFIED_DNP_OUTCOME,
                                    MISSING_OUTCOME}:
            entry.update({
                "outcome": MISSING_OUTCOME,
                "status": "missing_outcome",
                "resultState": result_state or "unknown_incomplete",
                "participationStatus": PARTICIPATION_PENDING_UNKNOWN,
                "scoreStatus": SCORE_PENDING_UNKNOWN,
                "scoreAvailable": False,
                "scoringStatus": "unavailable_incomplete",
                "scoringEvidenceStatus": "unavailable_incomplete",
                "scoringEvidenceReason": reason,
                "gradeAvailability": (
                    grading_available or "pending_unknown_incomplete"),
                "gradeStatus": "unavailable" if grading_available ==
                "unavailable_final_coverage" else "pending",
                "played": False,
                "minutes": None,
                "fpts": None,
                "authoritativeFpts": None,
                "provisionalFpts": None,
                "fptsSource": None,
                "provisionalScore": False,
                "boxScore": None,
                "boxScoreStatus": "pending_unknown",
                "verifiedBoxFields": [],
                "starter": None,
                "reason": reason,
            })
            participation = entry.get("participationEvidence")
            if isinstance(participation, dict):
                participation = dict(participation)
                participation.update({
                    "status": PARTICIPATION_PENDING_UNKNOWN,
                    "minutes": None,
                    "starter": None,
                    "reasons": sorted(set(list(participation.get("reasons") or ())
                                          + [reason])),
                })
                entry["participationEvidence"] = participation
            score_evidence = entry.get("scoreEvidence")
            if isinstance(score_evidence, dict):
                score_evidence = dict(score_evidence)
                score_evidence.update({
                    "status": SCORE_PENDING_UNKNOWN,
                    "scoringStatus": "unavailable_incomplete",
                    "reason": reason,
                    "fptsSource": None,
                    "authoritativeFpts": None,
                    "provisionalFpts": None,
                    "provisional": False,
                    "scoreAvailable": False,
                })
                entry["scoreEvidence"] = score_evidence
        merged = sorted(set(list(entry.get("coverageGaps") or ()) + list(gaps)))
        entry["coverageGaps"] = merged
        return entry

    def _apply_final_coverage_evidence(entry, game_id, pid):
        game_key = str(game_id)
        coverage_entry = (final_coverage.get(game_key)
                          if isinstance(final_coverage, dict) else None)
        if not isinstance(coverage_entry, dict):
            coverage_entry = None
        completion = _completion_for(pid, game_key)
        if coverage_entry is None and (
                completion is None
                or completion.get("absent_legacy_ignored")
                or completion.get("completionState") == "absent_legacy"):
            return entry
        player_cov = None
        if pid is not None and coverage_entry is not None:
            player_cov = (coverage_entry.get("players") or {}).get(str(pid))
        if player_cov is None and completion is not None:
            raw_player_cov = completion.get("playerCoverage")
            if isinstance(raw_player_cov, dict):
                player_cov = raw_player_cov
        if completion is not None:
            entry["completionState"] = completion.get("completionState")
            entry["completionBlockKind"] = completion.get("blockKind")
            entry["completionEligible"] = bool(
                completion.get("eligibleForGrading"))
            entry["completionReason"] = completion.get("reason")
            entry["completionMismatch"] = None
        entry["finalCoverage"] = _coverage_public(
            coverage_entry, player_cov, completion)
        if player_cov is not None:
            entry["playerFinalCoverage"] = player_cov
        gaps = list(entry.get("coverageGaps") or ())
        blocked_reason = None
        blocked_state = "unknown_incomplete"
        blocked_grading = None
        if completion is not None and not completion.get("eligibleForGrading"):
            blocked_reason = (completion.get("reason")
                              or completion.get("completionReason")
                              or "FINAL_COMPLETION_BLOCKED")
            blocked_state = "unknown_incomplete"
            blocked_grading = ("unavailable_final_coverage"
                               if completion.get("blockKind") == "unavailable"
                               else "pending_unknown_incomplete")
            gaps.append(_COMPLETION_BLOCK_GAPS.get(
                blocked_reason, "FINAL_COMPLETION_BLOCKED"))
            if blocked_reason == "verified_final_missing_player_status":
                gaps.append("PLAYER_COVERAGE_UNAVAILABLE")
            if blocked_reason == "verified_completion_not_yet_observed":
                gaps.append("VERIFIED_COMPLETION_NOT_YET_OBSERVED")
            if entry.get("outcome") == VERIFIED_DNP_OUTCOME:
                pass  # blocked rows still become pending missing_outcome
        # Coverage/appearance mismatch checks (C09 contract) also apply when
        # completion itself is eligible.
        mismatch = None
        if completion is not None and completion.get("eligibleForGrading"):
            leg = bool(completion.get("legacyAbsent"))
            obs_known = _utc_stamp(entry.get("knownFrom"))
            final_known = _utc_stamp(completion.get("finalKnownFrom"))
            if (not leg and obs_known is not None and final_known is not None
                    and obs_known > final_known):
                mismatch = {
                    "reason": "coverage_appearance_revision_mismatch",
                    "detail": ("appearance revision is newer than the verified "
                               "final completion state at the requested cutoff"),
                    "appearanceKnownFrom": entry.get("knownFrom"),
                    "finalKnownFrom": completion.get("finalKnownFrom"),
                    "finalRevision": completion.get("finalRevision"),
                    "stateRevision": completion.get("stateRevision"),
                    "appearanceResultState": entry.get("resultState"),
                }
            else:
                cov_status_raw = None
                if isinstance(player_cov, dict):
                    cov_status_raw = (player_cov.get("statusCanonical")
                                      or player_cov.get("status"))
                cov_status = None
                if cov_status_raw is not None:
                    mapped = result_evidence.map_source_status(
                        cov_status_raw, source="final_coverage")
                    cov_status = (mapped.get("canonicalStatus")
                                  or str(cov_status_raw).strip().lower())
                participation = entry_participation_status(entry)
                if entry.get("outcome") == MISSING_FINAL_OUTCOME:
                    if isinstance(player_cov, dict) and player_cov.get("available"):
                        mismatch = {
                            "reason": "coverage_appearance_missing",
                            "detail": ("verified player coverage says available "
                                       "but no appearance revision is observable "
                                       "at the cutoff"),
                            "appearanceKnownFrom": entry.get("knownFrom"),
                            "finalKnownFrom": completion.get("finalKnownFrom"),
                            "finalRevision": completion.get("finalRevision"),
                            "stateRevision": completion.get("stateRevision"),
                            "playerCoverage": player_cov,
                        }
                elif (participation == PARTICIPATION_VERIFIED_PLAYED
                      and cov_status and cov_status != "played"):
                    mismatch = {
                        "reason": "coverage_appearance_status_mismatch",
                        "detail": "coverage says non-played/unknown but appearance is played",
                        "coverageStatusCanonical": cov_status,
                        "appearanceKnownFrom": entry.get("knownFrom"),
                        "finalKnownFrom": completion.get("finalKnownFrom"),
                        "finalRevision": completion.get("finalRevision"),
                        "stateRevision": completion.get("stateRevision"),
                        "playerCoverage": player_cov,
                    }
                elif (participation == PARTICIPATION_VERIFIED_DNP
                      and cov_status and cov_status != "dnp"):
                    mismatch = {
                        "reason": "coverage_appearance_status_mismatch",
                        "detail": "coverage says played/unknown but appearance is verified DNP",
                        "coverageStatusCanonical": cov_status,
                        "appearanceKnownFrom": entry.get("knownFrom"),
                        "finalKnownFrom": completion.get("finalKnownFrom"),
                        "finalRevision": completion.get("finalRevision"),
                        "stateRevision": completion.get("stateRevision"),
                        "playerCoverage": player_cov,
                    }
                elif (participation == PARTICIPATION_PENDING_UNKNOWN
                      and cov_status in {"played", "dnp"}):
                    mismatch = {
                        "reason": "coverage_appearance_status_mismatch",
                        "detail": ("player coverage is available but the "
                                   "appearance revision is not verified played/DNP"),
                        "coverageStatusCanonical": cov_status,
                        "appearanceKnownFrom": entry.get("knownFrom"),
                        "finalKnownFrom": completion.get("finalKnownFrom"),
                        "finalRevision": completion.get("finalRevision"),
                        "stateRevision": completion.get("stateRevision"),
                        "playerCoverage": player_cov,
                    }
            if mismatch is not None:
                blocked_reason = mismatch["reason"]
                blocked_state = ("contradictory_coverage"
                                 if blocked_reason ==
                                 "coverage_appearance_status_mismatch"
                                 else "unknown_incomplete")
                blocked_grading = "pending_unknown_incomplete"
                gaps.append(_COMPLETION_BLOCK_GAPS.get(
                    blocked_reason, "FINAL_COMPLETION_BLOCKED"))
                if blocked_reason == "coverage_appearance_status_mismatch":
                    gaps.append("COVERAGE_STATUS_CONFLICT")
                entry["completionMismatch"] = mismatch
                entry["completionEligible"] = False
                entry["completionReason"] = blocked_reason
        elif completion is None and coverage_entry is not None:
            # Defensive fallback for callers that supply a raw coverage map
            # without a database resolver (legacy compatibility path).
            if coverage_entry.get("completionPending"):
                blocked_reason = (coverage_entry.get("completionReason")
                                  or "verified_completion_not_yet_observed")
                gaps.append("VERIFIED_COMPLETION_NOT_YET_OBSERVED")
            elif isinstance(player_cov, dict) and not player_cov.get("available"):
                blocked_reason = (player_cov.get("unresolvedReason")
                                  or "verified_final_missing_player_status")
                gaps.append("PLAYER_COVERAGE_UNAVAILABLE")
            elif player_cov is None and pid is not None:
                required = {str(value) for value in
                            (coverage_entry.get("requiredPlayers") or ())}
                if (str(pid) in required
                        and coverage_entry.get("sourceTable") != "current"):
                    blocked_reason = "verified_final_missing_player_status"
                    gaps.append("PARTIAL_PLAYER_COVERAGE")
            if blocked_reason is not None:
                blocked_state = "unknown_incomplete"
                gaps.append(_COMPLETION_BLOCK_GAPS.get(
                    blocked_reason, "FINAL_COMPLETION_BLOCKED"))
            if (coverage_entry.get("stale")
                    or str(coverage_entry.get("coverageStatus") or "").lower()
                    == "stale"):
                gaps.append("FINAL_COVERAGE_STALE")
        elif completion is not None and coverage_entry is not None:
            if (coverage_entry.get("stale")
                    or str(coverage_entry.get("coverageStatus") or "").lower()
                    == "stale"):
                gaps.append("FINAL_COVERAGE_STALE")
        if blocked_reason is not None:
            _downgrade_coverage_entry(
                entry, reason=blocked_reason, result_state=blocked_state,
                gaps=gaps, grading_available=blocked_grading)
        entry["coverageGaps"] = sorted(set(
            list(entry.get("coverageGaps") or ()) + gaps))
        return entry

    final_coverage_summary = {
        "resolver": "final_coverage.FinalCoverageResolver",
        "contractVersion": "b02-final-coverage-history-2",
        "asOf": as_of_text,
        "cutoffDate": cutoff,
        "knownGameIds": sorted(final_coverage),
        "states": {
            game_id: {
                "knownAtCutoff": bool(coverage.get("knownAtCutoff")),
                "stateRevision": coverage.get("stateRevision"),
                "availabilityFrom": coverage.get("availabilityFrom"),
                "availabilityUntil": coverage.get("availabilityUntil"),
                "availabilityKnown": coverage.get("availabilityKnown"),
                "availabilityBasis": coverage.get("availabilityBasis"),
                "legacy": bool(coverage.get("legacy")),
                "verifiedFinal": bool(coverage.get("verifiedFinal")),
                "stale": bool(coverage.get("stale")),
                "coverageStatus": coverage.get("coverageStatus"),
                "finalSource": coverage.get("finalSource"),
                "finalRevision": coverage.get("finalRevision"),
                "finalKnownFrom": coverage.get("finalKnownFrom"),
                "completionPending": bool(coverage.get("completionPending")),
                "completionReason": coverage.get("completionReason"),
                "sourceTable": coverage.get("sourceTable"),
                "players": sorted((coverage.get("players") or {}).keys()),
            }
            for game_id, coverage in sorted(final_coverage.items())
            if isinstance(coverage, dict)
        },
    }

    scoring_version_value = None
    try:
        from . import model as model_module
        scoring_version_value = model_module.scoring_version(weights)
    except Exception:
        scoring_version_value = None
    for entry in classified_rows:
        row = entry.get("row") if isinstance(entry.get("row"), dict) else {}
        pid = row.get("player") if row.get("player") is not None else player_id
        _apply_final_coverage_evidence(entry, entry.get("gameId"), pid)
    played_rows = [entry for entry in classified_rows
                   if entry_participation_status(entry) ==
                   PARTICIPATION_VERIFIED_PLAYED]
    played_rows.sort(key=lambda entry: (str(entry.get("date") or ""),
                                        str(entry.get("gameId") or "")))
    selected_appearances = played_rows[-n:] if n else []
    for index, entry in enumerate(selected_appearances):
        entry["selectedOrder"] = index
        entry["source"] = "as_of_player_appearances"
        entry["appearanceSource"] = "as_of_player_appearances"
        entry["provisional"] = False
        entry.setdefault("coverageGaps", [])

    eligible_candidates = []
    excluded_games = []
    schedule_excluded_counts = defaultdict(int)
    fallback_entries = []
    if team_mode == "unavailable":
        # Explicit provisional fallback: represented player rows only.
        for entry in classified_rows:
            copied = dict(entry)
            existing_gaps = list(copied.get("coverageGaps") or ())
            copied.update({
                "teamId": entry.get("team"),
                "membershipVerified": False,
                "membershipBasis": "represented_results_only",
                "membershipProvisional": True,
                "teamMembershipStatus": "provisional",
                "timingVerified": False,
                "timingBasis": "represented_results_only",
                "provisional": True,
                "source": "represented_results_only",
                "coverageGaps": sorted(set(existing_gaps + [
                    "TEAM_GAMES_UNAVAILABLE",
                    "FALLBACK_REPRESENTED_RESULTS_ONLY"])),
            })
            fallback_entries.append(copied)
        fallback_entries.sort(key=lambda item: (str(item.get("date") or ""),
                                                str(item.get("gameId") or "")))
        team_entries = fallback_entries[-n:] if n else []
    elif team_mode == "empty":
        team_entries = []
    else:
        for game_id in sorted(candidate_teams):
            day = candidate_dates.get(game_id)
            if day is None:
                continue
            schedule_item = schedule_by_id.get(game_id)
            row = game_row.get(game_id)
            teams = set(candidate_teams.get(game_id) or ())
            metadata_available = bool(
                candidate_rows.get(game_id) or schedule_item is not None)
            coverage_entry = (final_coverage.get(game_id)
                              if isinstance(final_coverage, dict) else None)
            if isinstance(coverage_entry, dict) and not coverage_entry.get(
                    "verifiedFinal"):
                coverage_state = str(
                    coverage_entry.get("coverageStatus") or "").lower()
                if coverage_state in {"postponed", "cancelled", "canceled",
                                      "scheduled", "in_progress", "unknown"}:
                    if (schedule_item is None
                            or coverage_state in {"postponed", "cancelled",
                                                  "canceled"}):
                        reason = ("POSTPONED" if coverage_state == "postponed"
                                  else ("CANCELLED" if coverage_state.startswith(
                                      "cancel") else coverage_state.upper()))
                        schedule_excluded_counts[reason] += 1
                        excluded_games.append({
                            "gameId": game_id, "date": day,
                            "reason": reason, "state": coverage_state,
                            "source": "final_coverage"})
                        continue
            if schedule_item is not None:
                from . import player_schedule
                state = player_schedule._game_state(schedule_item["game"], as_of_text)
                timing_verified = bool(schedule_item["game"].get("verifiedTipoff"))
                timing_basis = ("verified_tipoff" if timing_verified
                                else ("scheduled_tipoff_provisional"
                                      if (schedule_item["game"].get("scheduledTipoff")
                                          or schedule_item["game"].get("tipoff"))
                                      else "schedule_date_provisional"))
                game_source = "schedule_revision"
                gaps = []
                if not timing_verified:
                    gaps.append("ACTUAL_TIPOFF_UNVERIFIED")
                if schedule_item["game"].get("weekAssignmentVerified") is False:
                    gaps.append("WEEK_ASSIGNMENT_PROVISIONAL")
                if state != "completed":
                    reason = ("POSTPONED" if state == "unresolved"
                              and schedule_item["game"].get("postponed")
                              else state.upper())
                    schedule_excluded_counts[reason] += 1
                    excluded_games.append({
                        "gameId": game_id, "date": day,
                        "reason": reason, "state": state})
                    continue
            else:
                state = "completed"
                timing_verified = False
                timing_basis = "as_of_team_game_row_date_only"
                game_source = ("as_of_team_game_rows"
                               if team_game_rows is not None
                               and candidate_rows.get(game_id)
                               else "schedule_revision")
                gaps = ["SCHEDULE_REVISION_UNAVAILABLE",
                        "TEAM_GAME_TIMING_UNVERIFIED"]
            row_team = None
            if row is not None and row.get("team") not in (None, ""):
                row_team = _canonical_team(row.get("team"), aliases)
            membership_verified = None
            membership_basis = None
            membership_provisional = False
            team_id = None
            membership_unknown = False
            if not metadata_available:
                membership_unknown = True
                membership_basis = "no_team_game_metadata"
            elif row_team is not None:
                if teams and row_team not in teams:
                    membership_unknown = True
                    membership_basis = "player_row_team_not_in_team_game_metadata"
                else:
                    trade_team_id = trade_team(day)
                    if trade_team_id is not None and trade_team_id != row_team:
                        membership_unknown = True
                        membership_basis = "row_team_conflicts_with_trade"
                    else:
                        member, verified, basis = _membership_for_day(
                            row_team, day, spells)
                        if verified:
                            membership_verified = True
                            membership_basis = ("observed_team_game_row" if basis is None
                                                else basis)
                        elif member:
                            membership_verified = False
                            membership_basis = basis or "proxy"
                            membership_provisional = True
                        else:
                            # The player's own row still carries team identity
                            # unless explicitly contradicted by a trade/spell.
                            if trade_team_id is None:
                                membership_verified = True
                                membership_basis = "observed_team_game_row"
                            else:
                                membership_unknown = True
                                membership_basis = "team_membership_not_active"
                        team_id = row_team
            else:
                if not teams:
                    membership_unknown = True
                    membership_basis = "no_team_game_metadata"
                else:
                    trade_team_id = trade_team(day)
                    ambiguous = (trade_team_id is None
                                 and bracket_ambiguous(day, game_id))
                    if ambiguous:
                        membership_unknown = True
                        membership_basis = "trade_gap_ambiguous"
                    else:
                        matches = []
                        if trade_team_id is not None:
                            if trade_team_id in teams:
                                matches.append((trade_team_id, True, "documented_trade"))
                        else:
                            for candidate_team in sorted(teams):
                                member, verified, basis = _membership_for_day(
                                    candidate_team, day, spells)
                                if member:
                                    matches.append((candidate_team, bool(verified),
                                                    basis or "proxy"))
                        verified_matches = [item for item in matches if item[1]]
                        if len({item[0] for item in verified_matches}) > 1:
                            membership_unknown = True
                            membership_basis = "multiple_team_memberships"
                        elif verified_matches:
                            team_id, membership_verified, membership_basis = verified_matches[0]
                        elif matches:
                            team_id, membership_verified, membership_basis = matches[0]
                            membership_provisional = True
                        else:
                            # Game belongs to a team the player is not a member
                            # of at this date (e.g. former team after a trade).
                            schedule_excluded_counts["NOT_PLAYER_TEAM"] += 1
                            excluded_games.append({
                                "gameId": game_id, "date": day,
                                "reason": "NOT_PLAYER_TEAM", "state": "completed"})
                            continue
            if membership_unknown:
                team_id = row_team or next(iter(sorted(teams)), None)
            evidence = (classify_history_row(row, weights) if row is not None
                        else classify_history_row(None, weights))
            if membership_unknown:
                evidence = {
                    **evidence,
                    "outcome": UNKNOWN_MEMBERSHIP_OUTCOME,
                    "status": "unknown_team_membership",
                    "participationStatus": PARTICIPATION_PENDING_UNKNOWN,
                    "scoreStatus": SCORE_PENDING_UNKNOWN,
                    "scoreAvailable": False,
                    "played": False,
                    "minutes": None,
                    "fpts": None,
                    "authoritativeFpts": None,
                    "provisionalFpts": None,
                    "boxScore": None,
                    "boxScoreStatus": "pending_unknown",
                    "verifiedBoxFields": [],
                    "fptsSource": None,
                    "provisionalScore": False,
                    "reason": membership_basis or "UNKNOWN_TEAM_MEMBERSHIP",
                }
            entry = {
                **evidence,
                "gameId": game_id,
                "date": day,
                "team": team_id,
                "teamId": team_id,
                "membershipVerified": membership_verified,
                "membershipBasis": membership_basis,
                "membershipProvisional": bool(membership_provisional),
                "teamMembershipStatus": (
                    "unknown" if membership_unknown else
                    ("verified" if membership_verified is True else
                     ("provisional" if membership_provisional else "not_evaluated"))),
                "timingVerified": bool(timing_verified),
                "timingBasis": timing_basis,
                "source": game_source,
                "provisional": bool((not timing_verified)
                                    or membership_provisional),
                "coverageGaps": sorted(set(gaps + (
                    ["TEAM_MEMBERSHIP_PROVISIONAL"] if membership_provisional else []
                ) + (["UNKNOWN_TEAM_MEMBERSHIP"] if membership_unknown else []))),
                "scheduleGameState": state,
            }
            row_pid = (row.get("player")
                       if isinstance(row, dict) and row.get("player") is not None
                       else player_id)
            _apply_final_coverage_evidence(entry, game_id, row_pid)
            eligible_candidates.append(entry)
        eligible_candidates.sort(key=lambda item: (str(item.get("date") or ""),
                                                   str(item.get("gameId") or "")))
        team_entries = eligible_candidates[-n:] if n else []

    for index, entry in enumerate(team_entries):
        entry["selectedOrder"] = index

    # Team window coverage/denominators.
    played_team_entries = [entry for entry in team_entries
                           if entry["outcome"] == PLAYED_OUTCOME]
    verified_dnp = [entry for entry in team_entries
                    if entry["outcome"] == VERIFIED_DNP_OUTCOME]
    missing_final = [entry for entry in team_entries
                     if entry["outcome"] == MISSING_FINAL_OUTCOME]
    missing_outcome = [entry for entry in team_entries
                       if entry["outcome"] == MISSING_OUTCOME]
    unknown_membership = [entry for entry in team_entries
                          if entry["outcome"] == UNKNOWN_MEMBERSHIP_OUTCOME]
    known_outcomes = len(played_team_entries) + len(verified_dnp)
    if team_mode == "unavailable":
        team_coverage = "unavailable"
        team_coverage_reason = "TEAM_GAMES_UNAVAILABLE"
        team_available = False
    elif team_mode == "empty":
        if not spells and not observed_team_rows:
            team_coverage = "unavailable"
            team_coverage_reason = "UNKNOWN_TEAM_MEMBERSHIP"
        else:
            team_coverage = "empty"
            team_coverage_reason = "NO_VERIFIED_TEAM_GAMES_AT_CUTOFF"
        team_available = False
    elif not team_entries:
        team_coverage = "empty"
        team_coverage_reason = "NO_VERIFIED_TEAM_GAMES_IN_WINDOW"
        team_available = False
    elif known_outcomes == 0:
        team_coverage = "unavailable"
        team_available = False
        if unknown_membership:
            team_coverage_reason = "UNKNOWN_TEAM_MEMBERSHIP"
        elif missing_final:
            team_coverage_reason = "MISSING_FINALS_ONLY"
        else:
            team_coverage_reason = "NO_KNOWN_TEAM_GAME_OUTCOMES"
    elif missing_final or missing_outcome or unknown_membership:
        team_coverage = "partial"
        team_available = True
        reasons = []
        if missing_final:
            reasons.append("MISSING_FINAL")
        if missing_outcome:
            reasons.append("MISSING_OUTCOME")
        if unknown_membership:
            reasons.append("UNKNOWN_TEAM_MEMBERSHIP")
        team_coverage_reason = ",".join(reasons)
    else:
        team_coverage = "available"
        team_available = True
        team_coverage_reason = None

    team_gaps = sorted({gap for entry in team_entries
                        for gap in (entry.get("coverageGaps") or ())})
    if team_mode == "unavailable":
        team_gaps = sorted(set(team_gaps + ["TEAM_GAMES_UNAVAILABLE"]))
    if schedule_excluded_counts.get("POSTPONED"):
        team_gaps = sorted(set(team_gaps + ["POSTPONED_GAMES_EXCLUDED"]))
    non_completed = {
        reason for reason in schedule_excluded_counts
        if reason not in {"NOT_PLAYER_TEAM", "POSTPONED"}}
    if non_completed:
        team_gaps = sorted(set(team_gaps + ["NON_COMPLETED_GAMES_EXCLUDED"]))
    team_source = {
        "teamGameRows": "revision_store.TeamGameResolver" if team_mode == "available"
        else ("provided_as_of_team_game_rows" if team_game_rows is not None
              else "unavailable"),
        "teamGameCoverage": team_game_coverage,
        "schedule": {
            "available": bool((schedule_context or {}).get("available")),
            "sourceKind": (schedule_context or {}).get("sourceKind"),
            "source": (schedule_context or {}).get("source"),
            "scheduleVersion": (schedule_context or {}).get("scheduleVersion"),
            "boundaryRevisionId": (schedule_context or {}).get("boundaryRevisionId"),
            "leagueId": (schedule_context or {}).get("leagueId"),
            "season": (schedule_context or {}).get("season"),
            "provisional": (schedule_context or {}).get("provisional"),
            "boundaryVerified": (schedule_context or {}).get("boundaryVerified"),
        },
        "membership": {
            "verified": bool(any(spell.get("verified") for spell in spells)),
            "proxyTeam": membership_meta.get("proxyTeam"),
            "proxyBasis": membership_meta.get("proxyBasis"),
            "lastPlayedTeam": membership_meta.get("lastPlayedTeam"),
            "snapshotTeam": membership_meta.get("snapshotTeam"),
            "teams": sorted({str(spell.get("teamId")) for spell in spells
                             if spell.get("teamId") is not None}),
        },
        "timing": {
            "verified": all(bool(entry.get("timingVerified"))
                            for entry in team_entries) if team_entries else None,
            "basis": sorted({str(entry.get("timingBasis")) for entry in team_entries
                             if entry.get("timingBasis")}),
        },
        "fallback": (team_mode == "unavailable"),
        "provisional": bool(
            team_mode == "unavailable"
            or any(entry.get("provisional") for entry in team_entries)
            or ((schedule_context or {}).get("provisional")
                if (schedule_context or {}).get("available") else True)),
        "finalCoverage": final_coverage_summary,
    }
    team_teams = []
    for entry in team_entries:
        if entry.get("team") and entry["team"] not in team_teams:
            team_teams.append(entry["team"])
    team_selected_chronological = [entry["gameId"] for entry in team_entries]
    appearance_selected_chronological = [entry["gameId"]
                                         for entry in selected_appearances]
    team_counts = entry_sample_counts(team_entries)

    team_window = {
        "window": WINDOW_TEAM_GAMES,
        "denominator": "verified_team_games_with_known_outcome",
        "appearanceDenominator": "played_appearances_in_team_game_window",
        "available": bool(team_available),
        "windowGames": len(team_entries),
        "verifiedTeamGames": (len(team_entries) - len(unknown_membership)
                              if team_mode == "available" else None),
        "membershipVerifiedGames": (
            sum(1 for entry in team_entries
                if entry.get("membershipVerified") is True)
            if team_mode == "available" else None),
        "provisionalMembershipGames": sum(
            1 for entry in team_entries if entry.get("membershipProvisional")),
        "sampleSize": (known_outcomes if team_mode == "available" else None),
        "appearanceSampleSize": (len(played_team_entries)
                                 if team_mode == "available" else None),
        "played": (len(played_team_entries) if team_mode == "available" else None),
        "playedZero": sum(
            1 for entry in played_team_entries
            if _finite(entry.get("fpts")) == 0.0),
        "verifiedDnp": (len(verified_dnp) if team_mode == "available" else None),
        "missingFinal": (len(missing_final) if team_mode == "available" else None),
        "missingOutcome": (len(missing_outcome) if team_mode == "available" else None),
        "unknownTeamMembership": (len(unknown_membership)
                                  if team_mode == "available" else None),
        "authoritativeSampleSize": team_counts["authoritativeSampleSize"],
        "provisionalSampleSize": team_counts["provisionalSampleSize"],
        "unscorablePlayedAppearances": team_counts[
            "unscorablePlayedAppearances"],
        "scoredAppearances": team_counts["scoredAppearances"],
        "minutesSampleSize": team_counts["minutesSampleSize"],
        "totalMinutes": team_counts["totalMinutes"],
        "authoritativeMinutes": team_counts["authoritativeMinutes"],
        "provisionalMinutes": team_counts["provisionalMinutes"],
        "unscorableMinutes": team_counts["unscorableMinutes"],
        "scoredMinutes": team_counts["scoredMinutes"],
        "sampleCounts": team_counts,
        "scoreCoverage": (
            "empty" if not played_team_entries else
            "available" if team_counts["authoritativeSampleSize"] ==
            len(played_team_entries) else
            "partial" if team_counts["authoritativeSampleSize"] > 0 else
            "unavailable"),
        "scoreCoverageReason": (
            None if played_team_entries and
            team_counts["authoritativeSampleSize"] == len(played_team_entries)
            else ("NO_PLAYED_APPEARANCES_WITHIN_WINDOW"
                  if not played_team_entries else
                  ("SOME_PLAYED_APPEARANCES_NOT_AUTHORITATIVE"
                   if team_counts["authoritativeSampleSize"] > 0 else
                   "NO_AUTHORITATIVE_SCORED_APPEARANCES"))),
        "scoreEvidenceCoverage": (
            "empty" if not played_team_entries else
            "available" if team_counts["unscorablePlayedAppearances"] == 0 else
            "partial" if team_counts["scoredAppearances"] > 0 else
            "unavailable"),
        "scoreEvidenceCoverageReason": (
            None if played_team_entries and
            team_counts["unscorablePlayedAppearances"] == 0 else
            ("NO_PLAYED_APPEARANCES_WITHIN_WINDOW"
             if not played_team_entries else
             ("SOME_PLAYED_APPEARANCES_UNSCORABLE"
              if team_counts["scoredAppearances"] > 0 else
              "NO_VALID_SCORED_APPEARANCES"))),
        "coverage": team_coverage,
        "coverageReason": team_coverage_reason,
        "reason": team_coverage_reason if team_coverage == "unavailable" else None,
        "coverageGaps": team_gaps,
        "teams": team_teams,
        "selectedGameIds": list(reversed(team_selected_chronological)),
        "selectedGameIdsChronological": team_selected_chronological,
        "outcomes": {
            entry["gameId"]: entry["outcome"] for entry in reversed(team_entries)
        },
        "games": [_public_entry(entry) for entry in reversed(team_entries)],
        "gamesChronological": [_public_entry(entry) for entry in team_entries],
        "excludedGames": sorted(excluded_games,
                                key=lambda item: (str(item.get("date") or ""),
                                                  str(item.get("gameId") or ""))),
        "excludedCounts": dict(sorted(schedule_excluded_counts.items())),
        "source": team_source,
        "provisional": bool(team_source["provisional"]),
        "scoringVersion": scoring_version_value,
        "coverageCounts": {
            "windowGames": len(team_entries),
            "knownOutcomeGames": known_outcomes,
            "playedAppearances": len(played_team_entries),
            "playedZeroAppearances": sum(
                1 for entry in played_team_entries
                if _finite(entry.get("fpts")) == 0.0),
            "verifiedDnp": len(verified_dnp),
            "missingFinal": len(missing_final),
            "missingOutcome": len(missing_outcome),
            "unknownTeamMembership": len(unknown_membership),
            "authoritativeScoredAppearances": team_counts[
                "authoritativeScoredAppearances"],
            "provisionalScoredAppearances": team_counts[
                "provisionalScoredAppearances"],
            "unscorablePlayedAppearances": team_counts[
                "unscorablePlayedAppearances"],
            "scoredAppearances": team_counts["scoredAppearances"],
        },
        "unknownCounts": {
            "missingFinal": (len(missing_final) if team_mode == "available" else None),
            "missingOutcome": (len(missing_outcome) if team_mode == "available" else None),
            "unknownTeamMembership": (len(unknown_membership)
                                      if team_mode == "available" else None),
        },
        "_entries": team_entries,
    }

    appearance_coverage = "available" if selected_appearances else "empty"
    appearance_reason = (None if selected_appearances
                         else "NO_PLAYED_APPEARANCES_WITHIN_WINDOW")
    appearance_counts = entry_sample_counts(selected_appearances)
    appearance_window = {
        "window": WINDOW_APPEARANCES,
        "denominator": "played_appearances",
        "sampleSize": len(selected_appearances),
        "playedAppearances": len(selected_appearances),
        "playedZero": sum(1 for entry in selected_appearances
                          if _finite(entry.get("fpts")) == 0.0),
        "authoritativeSampleSize": appearance_counts["authoritativeSampleSize"],
        "provisionalSampleSize": appearance_counts["provisionalSampleSize"],
        "unscorablePlayedAppearances": appearance_counts[
            "unscorablePlayedAppearances"],
        "scoredAppearances": appearance_counts["scoredAppearances"],
        "minutesSampleSize": appearance_counts["minutesSampleSize"],
        "totalMinutes": appearance_counts["totalMinutes"],
        "authoritativeMinutes": appearance_counts["authoritativeMinutes"],
        "provisionalMinutes": appearance_counts["provisionalMinutes"],
        "unscorableMinutes": appearance_counts["unscorableMinutes"],
        "scoredMinutes": appearance_counts["scoredMinutes"],
        "sampleCounts": appearance_counts,
        "scoreCoverage": (
            "empty" if not selected_appearances else
            "available" if appearance_counts["authoritativeSampleSize"] ==
            len(selected_appearances) else
            "partial" if appearance_counts["authoritativeSampleSize"] > 0 else
            "unavailable"),
        "scoreCoverageReason": (
            None if selected_appearances and
            appearance_counts["authoritativeSampleSize"] ==
            len(selected_appearances) else
            ("NO_PLAYED_APPEARANCES_WITHIN_WINDOW" if not selected_appearances
             else ("SOME_PLAYED_APPEARANCES_NOT_AUTHORITATIVE"
                   if appearance_counts["authoritativeSampleSize"] > 0 else
                   "NO_AUTHORITATIVE_SCORED_APPEARANCES"))),
        "scoreEvidenceCoverage": (
            "empty" if not selected_appearances else
            "available" if appearance_counts["unscorablePlayedAppearances"] == 0
            else "partial" if appearance_counts["scoredAppearances"] > 0
            else "unavailable"),
        "scoreEvidenceCoverageReason": (
            None if selected_appearances and
            appearance_counts["unscorablePlayedAppearances"] == 0 else
            ("NO_PLAYED_APPEARANCES_WITHIN_WINDOW" if not selected_appearances
             else ("SOME_PLAYED_APPEARANCES_UNSCORABLE"
                   if appearance_counts["scoredAppearances"] > 0
                   else "NO_VALID_SCORED_APPEARANCES"))),
        "verifiedDnpInHistory": sum(
            1 for entry in classified_rows
            if entry["outcome"] == VERIFIED_DNP_OUTCOME),
        "coverage": appearance_coverage,
        "coverageReason": appearance_reason,
        "selectedGameIds": list(reversed(appearance_selected_chronological)),
        "selectedGameIdsChronological": appearance_selected_chronological,
        "games": [_public_entry(entry) for entry in reversed(selected_appearances)],
        "gamesChronological": [_public_entry(entry) for entry in selected_appearances],
        "source": {
            "appearanceRows": "as_of_player_appearances",
            "asOf": as_of_text,
            "cutoffDate": cutoff,
        },
        "appearanceSource": "as_of_player_appearances",
        "scoringVersion": scoring_version_value,
        "provisional": False,
        "coverageGaps": [],
        "_entries": selected_appearances,
    }

    selected_entries = (team_entries if window == WINDOW_TEAM_GAMES
                        else selected_appearances)
    selected_counts = entry_sample_counts(selected_entries)
    selected_chronological = [entry["gameId"] for entry in selected_entries]
    selected_games = [_public_entry(entry) for entry in reversed(selected_entries)]
    selected_outcomes = {entry["gameId"]: entry["outcome"]
                         for entry in reversed(selected_entries)}
    unknown_counts = dict(team_window["unknownCounts"])
    coverage = {
        "available": bool(
            (appearance_window["coverage"] == "available")
            or (team_window["available"])),
        "appearanceWindow": {
            "coverage": appearance_window["coverage"],
            "coverageReason": appearance_window["coverageReason"],
            "scoreCoverage": appearance_window["scoreCoverage"],
            "scoreCoverageReason": appearance_window["scoreCoverageReason"],
        },
        "teamGameWindow": {
            "coverage": team_window["coverage"],
            "coverageReason": team_window["coverageReason"],
            "scoreCoverage": team_window["scoreCoverage"],
            "scoreCoverageReason": team_window["scoreCoverageReason"],
            "provisional": team_window["provisional"],
        },
        "provisional": bool(team_window["provisional"]),
        "gaps": sorted(set(
            list(team_gaps)
            + ([] if appearance_window["coverage"] == "available"
               else [str(appearance_reason)])
        )),
        "unknownCounts": unknown_counts,
        "asOf": as_of_text,
        "cutoffDate": cutoff,
    }
    return {
        "version": HISTORY_WINDOW_VERSION,
        "schemaVersion": HISTORY_WINDOW_SCHEMA,
        "scoringVersion": scoring_version_value,
        "playerId": str(player_id) if player_id is not None else None,
        "leagueId": str(league) if league is not None else
        ((schedule_context or {}).get("leagueId")),
        "season": str(season) if season is not None else
        ((schedule_context or {}).get("season")),
        "asOf": as_of_text,
        "cutoffDate": cutoff,
        "lastN": n,
        "window": window,
        "selectedWindow": window,
        "selectedGameIds": list(reversed(selected_chronological)),
        "selectedGameIdsChronological": selected_chronological,
        "selectedGames": selected_games,
        "selectedOutcomes": selected_outcomes,
        "games": selected_games,
        "appearanceSource": "as_of_player_appearances",
        "sampleCounts": {
            "appearanceWindow": appearance_counts,
            "teamGameWindow": team_counts,
            "selectedWindow": selected_counts,
        },
        "appearanceWindow": appearance_window,
        "teamGameWindow": team_window,
        "finalCoverage": final_coverage_summary,
        "coverage": coverage,
        "unknownCounts": unknown_counts,
        "source": team_source,
        "provisional": bool(team_window["provisional"]),
        "widerHistory": {
            "scope": "wider_cutoff_played_appearances",
            "asOf": as_of_text,
            "cutoffDate": cutoff,
            "playedAppearances": len(played_rows),
        },
    }


def public_window_summary(resolution):
    """Compact public metadata for a resolved history window result."""
    if not isinstance(resolution, dict):
        return None
    appearance = resolution.get("appearanceWindow") or {}
    team = resolution.get("teamGameWindow") or {}
    return {
        "version": resolution.get("version"),
        "schemaVersion": resolution.get("schemaVersion"),
        "scoringVersion": resolution.get("scoringVersion"),
        "playerId": resolution.get("playerId"),
        "leagueId": resolution.get("leagueId"),
        "season": resolution.get("season"),
        "asOf": resolution.get("asOf"),
        "cutoffDate": resolution.get("cutoffDate"),
        "lastN": resolution.get("lastN"),
        "selectedWindow": resolution.get("selectedWindow"),
        "appearanceSource": resolution.get("appearanceSource"),
        "selectedGameIds": list(resolution.get("selectedGameIds") or ()),
        "selectedGameIdsChronological": list(
            resolution.get("selectedGameIdsChronological") or ()),
        "selectedOutcomes": dict(resolution.get("selectedOutcomes") or {}),
        "sampleCounts": resolution.get("sampleCounts"),
        "appearanceWindow": {
            "sampleSize": appearance.get("sampleSize"),
            "playedAppearances": appearance.get("playedAppearances"),
            "authoritativeSampleSize": appearance.get("authoritativeSampleSize"),
            "provisionalSampleSize": appearance.get("provisionalSampleSize"),
            "unscorablePlayedAppearances": appearance.get(
                "unscorablePlayedAppearances"),
            "scoredAppearances": appearance.get("scoredAppearances"),
            "minutesSampleSize": appearance.get("minutesSampleSize"),
            "totalMinutes": appearance.get("totalMinutes"),
            "authoritativeMinutes": appearance.get("authoritativeMinutes"),
            "provisionalMinutes": appearance.get("provisionalMinutes"),
            "unscorableMinutes": appearance.get("unscorableMinutes"),
            "scoredMinutes": appearance.get("scoredMinutes"),
            "sampleCounts": appearance.get("sampleCounts"),
            "scoreCoverage": appearance.get("scoreCoverage"),
            "scoreCoverageReason": appearance.get("scoreCoverageReason"),
            "coverage": appearance.get("coverage"),
            "coverageReason": appearance.get("coverageReason"),
            "selectedGameIds": list(appearance.get("selectedGameIds") or ()),
            "selectedGameIdsChronological": list(
                appearance.get("selectedGameIdsChronological") or ()),
            "source": appearance.get("source"),
        },
        "teamGameWindow": {
            "windowGames": team.get("windowGames"),
            "verifiedTeamGames": team.get("verifiedTeamGames"),
            "membershipVerifiedGames": team.get("membershipVerifiedGames"),
            "sampleSize": team.get("sampleSize"),
            "appearanceSampleSize": team.get("appearanceSampleSize"),
            "played": team.get("played"),
            "playedZero": team.get("playedZero"),
            "verifiedDnp": team.get("verifiedDnp"),
            "missingFinal": team.get("missingFinal"),
            "missingOutcome": team.get("missingOutcome"),
            "unknownTeamMembership": team.get("unknownTeamMembership"),
            "authoritativeSampleSize": team.get("authoritativeSampleSize"),
            "provisionalSampleSize": team.get("provisionalSampleSize"),
            "unscorablePlayedAppearances": team.get(
                "unscorablePlayedAppearances"),
            "scoredAppearances": team.get("scoredAppearances"),
            "minutesSampleSize": team.get("minutesSampleSize"),
            "totalMinutes": team.get("totalMinutes"),
            "authoritativeMinutes": team.get("authoritativeMinutes"),
            "provisionalMinutes": team.get("provisionalMinutes"),
            "unscorableMinutes": team.get("unscorableMinutes"),
            "scoredMinutes": team.get("scoredMinutes"),
            "sampleCounts": team.get("sampleCounts"),
            "scoreCoverage": team.get("scoreCoverage"),
            "scoreCoverageReason": team.get("scoreCoverageReason"),
            "coverage": team.get("coverage"),
            "coverageReason": team.get("coverageReason"),
            "coverageGaps": list(team.get("coverageGaps") or ()),
            "selectedGameIds": list(team.get("selectedGameIds") or ()),
            "selectedGameIdsChronological": list(
                team.get("selectedGameIdsChronological") or ()),
            "outcomes": dict(team.get("outcomes") or {}),
            "excludedGames": list(team.get("excludedGames") or ()),
            "excludedCounts": dict(team.get("excludedCounts") or ()),
            "source": team.get("source"),
            "provisional": team.get("provisional"),
            "unknownCounts": dict(team.get("unknownCounts") or {}),
        },
        "finalCoverage": resolution.get("finalCoverage"),
        "coverage": resolution.get("coverage"),
        "unknownCounts": resolution.get("unknownCounts"),
        "source": resolution.get("source"),
        "provisional": resolution.get("provisional"),
        "widerHistory": resolution.get("widerHistory"),
    }
