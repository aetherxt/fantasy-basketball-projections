"""Canonical C16 replay target-label and C09 completion adapter.

This module is the caller-side bridge used by the absence, advanced and
opportunity replay paths (C16c).  It reuses the existing shared canonical
evidence components instead of implementing another classifier:

* ``result_evidence.classify_result`` / ``grading_evidence.classify`` for the
  appearance/scoring/grade evidence state under the exact league weights;
* ``final_resolution.resolve_appearance_at`` for the as-of appearance revision;
* ``final_resolution.completion_check_at`` (C09) when integrated, with a
  conservative normalisation of ``final_resolution.final_completion_at``
  otherwise;
* ``scoring_line.validate_scoring_line`` for separately validated stat targets.

All semantic thresholds are explicit:

* a target label is authoritative only when its appearance revision is
  observable at the exact grade/fit cutoff (``known_from <= cutoff`` and
  ``known_until > cutoff``), completion is eligible, the appearance is
  verified played, and the shared classifier returns verified complete
  scoring with an authoritative grade;
* blank or date-only availability is retained as a clearly labelled legacy
  diagnostic and never silently treated as exact recorded availability;
* an observation first known after the cutoff, an expired revision, a
  nonappearance, unknown/incomplete/corrupt evidence or provisional-unverified
  discipline is excluded from authoritative FPTS metrics and gate cohorts;
* a separately valid stat target (for example minutes, usage rate, assist rate
  or an individually verified count) may be authoritative even when the full
  fantasy score is unavailable, but the returned record never promotes that
  fact into a full fantasy-score authority claim.

Contract version: ``c16-replay-label-adapter-1``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta, timezone
from types import MappingProxyType

import numpy as np

from . import (final_resolution, grading_evidence, replay_origin,
               result_evidence, revision_store, scoring_line, utc_order)

ADAPTER_VERSION = "c16-replay-label-adapter-1"
LABEL_CONTRACT_VERSION = "c16-replay-label-1"
CUTOFF_SELECTION_CONTRACT_VERSION = "d07-utc-cutoff-selection-1"

AUTHORITATIVE = "authoritative"
PROVISIONAL = "provisional"
LEGACY_DIAGNOSTIC = "legacy_diagnostic"
EXCLUDED_NONAPPEARANCE = "excluded_nonappearance"
PENDING = "pending"
UNAVAILABLE = "unavailable"

AVAILABILITY_EXACT = "exact"
AVAILABILITY_DATE_ONLY = "date_only"
AVAILABILITY_BLANK = "blank"

STAT_TARGET_AUTHORITATIVE = "authoritative_stat_target"
STAT_TARGET_LEGACY = "legacy_diagnostic_stat_target"
STAT_TARGET_INVALID = "invalid_stat_target"

COUNT_STATS = ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb",
               "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "tf", "ff")
RATE_STATS = ("usage", "assistRate")
STAT_TARGET_UNITS = MappingProxyType({
    "min": "minutes",
    "usage": "attempts_per_minute",
    "assistRate": "assists_per_minute",
    "reb": "count",
})


# ---------------------------------------------------------------------------
# Timestamp / cutoff helpers

def _utc(value, label="timestamp"):
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime.combine(value, time.min)
    else:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as error:
            raise ValueError(f"{label} is not a valid ISO timestamp: {value!r}") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _is_date_only(value):
    if isinstance(value, date) and not isinstance(value, datetime):
        return True
    if not isinstance(value, str):
        return False
    text = value.strip()
    return len(text) == 10 and text[4:5] == "-" and text[7:8] == "-"


def day_start(value):
    day = value if isinstance(value, date) and not isinstance(value, datetime) else date.fromisoformat(str(value)[:10])
    return datetime.combine(day, time.min, tzinfo=timezone.utc)


def day_end(value):
    day = value if isinstance(value, date) and not isinstance(value, datetime) else date.fromisoformat(str(value)[:10])
    return datetime.combine(day + timedelta(days=1), time.min, tzinfo=timezone.utc) - timedelta(microseconds=1)


def availability_info(value):
    """Classify an availability field as exact, date-only or blank."""
    if value is None:
        return {"raw": None, "value": None, "quality": AVAILABILITY_BLANK}
    if isinstance(value, str) and not value.strip():
        return {"raw": value, "value": None, "quality": AVAILABILITY_BLANK}
    try:
        if _is_date_only(value):
            parsed = day_end(value)
            return {"raw": value, "value": parsed.isoformat(),
                    "quality": AVAILABILITY_DATE_ONLY}
        parsed = _utc(value, label="availability")
        return {"raw": value, "value": parsed.isoformat(),
                "quality": AVAILABILITY_EXACT}
    except (TypeError, ValueError):
        return {"raw": value, "value": None, "quality": "invalid"}


def parse_cutoff(value, label="cutoff"):
    """Resolve a cutoff to an inclusive exact UTC instant.

    A date-only cutoff keeps the historical conservative inclusive end-of-day
    boundary and is labelled so callers can report it.
    """
    if value is None:
        raise ValueError(f"{label} is required")
    if _is_date_only(value):
        parsed = day_end(value)
        return {"raw": value, "value": parsed.isoformat(), "dateOnly": True,
                "semantics": "inclusive_end_of_utc_day"}
    parsed = _utc(value, label=label)
    return {"raw": value, "value": parsed.isoformat(), "dateOnly": False,
            "semantics": "inclusive_exact_utc_instant"}


def _cutoff_dt(as_of):
    return _utc(parse_cutoff(as_of)["value"], label="cutoff")


# ---------------------------------------------------------------------------
# Completion normalisation (C09 contract compatible)

_PENDING_REASONS = {
    "verified_completion_not_yet_observed",
    "verified_final_missing_player_status",
    "coverage_appearance_revision_mismatch",
    "coverage_appearance_status_mismatch",
    "coverage_appearance_missing",
    "pending_completion",
    "pending_player_coverage",
    "pending_other",
}
_UNAVAILABLE_REASONS = {
    "verified_final_stale", "verified_final_incomplete",
    "verified_final_failed", "verified_final_not_complete",
    "verified_final_unverified", "verified_final_legacy_unverified",
    "stale", "incomplete", "failed", "not_final", "unverified",
    "legacy_unverified",
}


def _normalize_completion(raw, *, game_id=None, player_id=None, as_of=None):
    raw = dict(raw or {})
    state = raw.get("completionState")
    block_kind = raw.get("blockKind")
    eligible = raw.get("eligibleForGrading")
    reason = raw.get("completionReason", raw.get("reason"))
    blocks = raw.get("blocksScoring")
    legacy = bool(raw.get("legacy") or raw.get("legacyAbsent") or raw.get("legacyCoverage"))
    checked = bool(raw.get("checked", False))
    present = bool(raw.get("present", False))
    verified = bool(raw.get("verifiedFinal", False))

    if state is None:
        if blocks:
            if reason in _PENDING_REASONS or str(reason or "").startswith("pending"):
                state = "pending_player_coverage" if "player" in str(reason) else "pending_completion"
                block_kind = block_kind or "pending"
            else:
                if reason == "verified_final_stale" or "stale" in str(reason):
                    state = "stale"
                elif reason == "verified_final_incomplete" or "incomplete" in str(reason):
                    state = "incomplete"
                elif reason == "verified_final_failed" or "failed" in str(reason):
                    state = "failed"
                elif reason == "verified_final_unverified" or "unverified" in str(reason):
                    state = "unverified"
                elif reason == "verified_final_not_complete" or "not_complete" in str(reason):
                    state = "not_final"
                else:
                    state = "incomplete"
                block_kind = block_kind or "unavailable"
        elif checked and present and not verified:
            state = "unverified" if not raw.get("legacy") else "legacy_unverified"
            block_kind = block_kind or "unavailable"
            reason = reason or "verified_final_unverified"
        elif checked and present and verified:
            state = "complete_legacy" if legacy else "complete"
            block_kind = block_kind or "none"
        else:
            state = "absent_legacy"
            block_kind = "none"
            legacy = True
            eligible = True if eligible is None else eligible
    if block_kind is None:
        block_kind = "none" if state in {
            "complete", "complete_legacy", "complete_failed_refetch_fallback",
            "absent_legacy", "legacy_unavailable"} else (
            "pending" if state in {"pending_completion", "pending_player_coverage",
                                   "pending_other"} or state.startswith("pending")
            else "unavailable")
    if eligible is None:
        eligible = block_kind == "none" and not blocks
    if blocks is None:
        blocks = not bool(eligible)
    surface = raw.get("surfaceRevision")
    if not isinstance(surface, dict):
        surface = {
            "stateRevision": raw.get("stateRevision", raw.get("coverageRevision")),
            "coverageRevision": raw.get("coverageRevision", raw.get("stateRevision")),
            "finalRevision": raw.get("finalRevision"),
            "availabilityFrom": raw.get("availabilityFrom"),
            "failedAttemptStateRevision": raw.get("failedAttemptStateRevision"),
        }
    normalized = {
        "contractVersion": "c09-final-completion-grading-1",
        "completionState": state,
        "blockKind": block_kind,
        "reason": reason,
        "eligibleForGrading": bool(eligible),
        "blocksScoring": bool(blocks),
        "checked": checked,
        "present": present,
        "verifiedFinal": verified,
        "legacy": bool(legacy),
        "legacyAbsent": bool(raw.get("legacyAbsent", state == "absent_legacy")),
        "legacyCoverage": bool(raw.get("legacyCoverage", state == "absent_legacy")),
        "asOf": as_of,
        "gameId": raw.get("gameId", game_id),
        "playerId": raw.get("playerId", player_id),
        "finalKnownFrom": raw.get("finalKnownFrom"),
        "finalObservedAt": raw.get("finalObservedAt"),
        "finalSource": raw.get("finalSource"),
        "finalRevision": raw.get("finalRevision"),
        "stateRevision": raw.get("stateRevision"),
        "coverageRevision": raw.get("coverageRevision"),
        "availabilityFrom": raw.get("availabilityFrom"),
        "coverageStatus": raw.get("coverageStatus"),
        "playerCoverage": raw.get("playerCoverage"),
        "failedRefetchFallback": raw.get("failedRefetchFallback"),
        "surfaceRevision": surface,
        "source": "shared_c09_completion_adapter",
    }
    for key in ("knownAtCutoff", "futureKnown", "availabilityKnown",
                "availabilityBasis", "availabilityUntil"):
        if key in raw:
            normalized[key] = raw[key]
    return normalized


def normalize_completion(db=None, game_id=None, player_id=None, as_of=None, *,
                         completion_check=None, completion_hook=None,
                         allow_failed_refetch_fallback=True):
    """Resolve C09 completion for one player/game at an exact cutoff.

    ``completion_check`` may be a precomputed dict, a store mapping or a
    callable; ``completion_hook`` is the C10a-style ``(game, player, as_of)``
    hook.  With no evidence source the historical legacy-absence contract is
    returned explicitly labelled (``absent_legacy``) so callers cannot confuse
    it with a verified final.
    """
    normalized_cutoff = parse_cutoff(as_of)["value"] if as_of is not None else None
    if isinstance(completion_check, dict):
        raw = completion_check
    elif callable(completion_check):
        try:
            raw = completion_check(game_id, player_id, normalized_cutoff)
        except TypeError:
            raw = completion_check(game_id=game_id, player_id=player_id,
                                   as_of=normalized_cutoff)
        if not isinstance(raw, dict):
            raw = {}
    elif callable(completion_hook):
        try:
            raw = completion_hook(game_id, player_id, normalized_cutoff)
        except TypeError:
            raw = completion_hook(game_id=game_id, player_id=player_id,
                                  as_of=normalized_cutoff)
        if isinstance(raw, dict):
            merged = dict(raw)
            if "completion" in raw and isinstance(raw.get("completion"), dict):
                merged = {**raw["completion"], **{k: v for k, v in raw.items() if k != "completion"}}
            raw = merged
        else:
            raw = {}
    elif db is not None:
        check_at = getattr(final_resolution, "completion_check_at", None)
        if callable(check_at):
            try:
                raw = check_at(
                    db, game_id, player_id, normalized_cutoff,
                    allow_failed_refetch_fallback=allow_failed_refetch_fallback)
            except TypeError:
                raw = check_at(db, game_id, player_id, normalized_cutoff)
        else:
            raw = final_resolution.final_completion_at(
                db, game_id, player_id, normalized_cutoff)
    else:
        raw = {"checked": False, "present": False, "verifiedFinal": False,
               "blocksScoring": False, "reason": None, "legacyAbsent": True,
               "legacyCoverage": True}
    return _normalize_completion(raw, game_id=game_id, player_id=player_id,
                                 as_of=normalized_cutoff)


# ---------------------------------------------------------------------------
# Appearance/stat verification independent of full fantasy scoring

def _flag(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
        return None
    token = str(value).strip().casefold()
    if token in {"1", "true", "yes", "y"}:
        return True
    if token in {"0", "false", "no", "n"}:
        return False
    return None


def _minutes_evidence(record):
    if not isinstance(record, dict):
        return {"raw": None, "value": None, "evidence": "missing"}
    raw = record.get("min") if "min" in record else record.get("minutes")
    if raw is None:
        return {"raw": raw, "value": None, "evidence": "missing"}
    if isinstance(raw, bool):
        return {"raw": raw, "value": None, "evidence": "invalid"}
    try:
        number = float(raw)
    except (TypeError, ValueError, OverflowError):
        return {"raw": raw, "value": None, "evidence": "invalid"}
    if not math.isfinite(number) or number < 0 or number > 60.0:
        return {"raw": raw, "value": None, "evidence": "invalid"}
    if number == 0:
        return {"raw": raw, "value": 0.0, "evidence": "zero"}
    return {"raw": raw, "value": number, "evidence": "positive"}


def verify_appearance(record, *, source=None):
    """Verify appearance membership/status independent of full-line scoring.

    This parallels the shared A17a appearance extraction so a stat target can
    remain valid when an unrelated scoring field is missing, while never
    converting unknown/corrupt/DNP rows into played appearances.
    """
    if record is None:
        return {
            "state": "missing_final", "verifiedPlayed": False,
            "verifiedDnp": False, "minutes": None,
            "minutesEvidence": "missing",
            "reason": "MISSING_FINAL", "statusMapping": None,
        }
    if not isinstance(record, dict):
        return {
            "state": "corrupt_contradictory", "verifiedPlayed": False,
            "verifiedDnp": False, "minutes": None,
            "minutesEvidence": "invalid",
            "reason": "FINAL_BODY_NOT_A_MAPPING", "statusMapping": None,
        }
    raw_status = record.get("statusRaw") if "statusRaw" in record else record.get("status")
    played_flag = record.get("played")
    if played_flag is None:
        played_flag = record.get("statusPlayedFlag")
    in_box = record.get("inBoxScore")
    if in_box is None:
        in_box = record.get("statusInBoxScore")
    mapping = result_evidence.map_source_status(
        raw_status, source=source, played=played_flag, in_box_score=in_box,
        reason=record.get("reason"))
    canonical = mapping["canonicalStatus"]
    minutes = _minutes_evidence(record)
    explicit_played = _flag(played_flag)
    if minutes["evidence"] == "invalid":
        return {
            "state": "corrupt_contradictory", "verifiedPlayed": False,
            "verifiedDnp": False, "minutes": None,
            "minutesEvidence": "invalid", "reason": "INVALID_MINUTES",
            "statusMapping": mapping,
        }
    if explicit_played is True and canonical == "dnp":
        return {
            "state": "corrupt_contradictory", "verifiedPlayed": False,
            "verifiedDnp": False, "minutes": None,
            "minutesEvidence": minutes["evidence"],
            "reason": "CONTRADICTORY_PLAYED_FLAG_AND_NONAPPEARANCE_STATUS",
            "statusMapping": mapping,
        }
    if explicit_played is False and canonical == "played":
        return {
            "state": "corrupt_contradictory", "verifiedPlayed": False,
            "verifiedDnp": False, "minutes": None,
            "minutesEvidence": minutes["evidence"],
            "reason": "CONTRADICTORY_PLAYED_FLAG_AND_PLAYED_STATUS",
            "statusMapping": mapping,
        }
    if canonical == "played":
        if minutes["evidence"] == "zero":
            return {
                "state": "corrupt_contradictory", "verifiedPlayed": False,
                "verifiedDnp": False, "minutes": 0.0,
                "minutesEvidence": "zero", "reason": "PLAYED_STATUS_ZERO_MINUTES",
                "statusMapping": mapping,
            }
        if minutes["evidence"] == "missing":
            return {
                "state": "unknown_incomplete", "verifiedPlayed": False,
                "verifiedDnp": False, "minutes": None,
                "minutesEvidence": "missing",
                "reason": "MISSING_MINUTES_FOR_PLAYED_STATUS",
                "statusMapping": mapping,
            }
        return {
            "state": "verified_played", "verifiedPlayed": True,
            "verifiedDnp": False, "minutes": minutes["value"],
            "minutesEvidence": "positive", "reason": None,
            "statusMapping": mapping,
        }
    if canonical == "dnp" and mapping["documented"]:
        if minutes["evidence"] == "positive":
            return {
                "state": "corrupt_contradictory", "verifiedPlayed": False,
                "verifiedDnp": False, "minutes": minutes["value"],
                "minutesEvidence": "positive",
                "reason": "NONAPPEARANCE_STATUS_POSITIVE_MINUTES",
                "statusMapping": mapping,
            }
        return {
            "state": "verified_dnp", "verifiedPlayed": False,
            "verifiedDnp": True, "minutes": minutes["value"],
            "minutesEvidence": minutes["evidence"],
            "reason": "DOCUMENTED_NONAPPEARANCE_STATUS",
            "statusMapping": mapping,
        }
    reason = ("MISSING_STATUS" if mapping.get("mappingRule") == "missing_status"
              else "UNRECOGNIZED_OR_UNKNOWN_STATUS")
    if minutes["evidence"] == "positive":
        reason = ("MISSING_STATUS_WITH_POSITIVE_MINUTES"
                  if mapping.get("mappingRule") == "missing_status"
                  else "UNRECOGNIZED_STATUS_WITH_POSITIVE_MINUTES")
    return {
        "state": "unknown_incomplete", "verifiedPlayed": False,
        "verifiedDnp": False, "minutes": minutes["value"],
        "minutesEvidence": minutes["evidence"], "reason": reason,
        "statusMapping": mapping,
    }


# ---------------------------------------------------------------------------
# Revision resolution

def _row_hash(row):
    if row is None:
        return None
    try:
        payload = json.dumps(row, sort_keys=True, separators=(",", ":"),
                             default=str, allow_nan=False).encode()
    except (TypeError, ValueError):
        payload = json.dumps(row, sort_keys=True, separators=(",", ":"),
                             default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def _entry_times(entry):
    known = entry.get("knownFrom", entry.get("known_from"))
    until = entry.get("knownUntil", entry.get("known_until"))
    return availability_info(known), availability_info(until)


def _in_memory_versions(store, player_id):
    pid = str(player_id)
    versions = store.get("appearanceVersions") if isinstance(store, dict) else None
    if versions and pid in versions:
        return list(versions[pid])
    if versions:
        for key, values in versions.items():
            if str(key) == pid:
                return list(values)
    return []


def _resolve_entries_at(entries, cutoff_dt, *, game_id=None, player_id=None):
    """Select latest eligible entry whose known interval covers cutoff."""
    relevant = []
    for entry in entries or ():
        if not isinstance(entry, dict):
            continue
        if game_id is not None and str(entry.get("game")) != str(game_id):
            continue
        info_from, info_until = _entry_times(entry)
        if info_from["quality"] == "invalid" or info_until["quality"] == "invalid":
            continue
        from_dt = _utc(info_from["value"]) if info_from["value"] else None
        until_dt = _utc(info_until["value"]) if info_until["value"] else None
        relevant.append((entry, from_dt, until_dt, info_from, info_until))
    eligible = []
    future = []
    expired = []
    for entry, from_dt, until_dt, info_from, info_until in relevant:
        if until_dt is not None and until_dt <= cutoff_dt:
            expired.append(entry)
            continue
        if from_dt is not None and from_dt > cutoff_dt:
            future.append(entry)
            continue
        eligible.append((entry, from_dt, info_from, info_until))
    if eligible:
        eligible.sort(key=lambda item: (
            item[1] or datetime.min.replace(tzinfo=timezone.utc),
            1 if str(item[0].get("source")) == "current" else 0,
        ))
        entry, from_dt, info_from, info_until = eligible[-1]
        row = entry.get("row", entry.get("appearance"))
        return {
            "resolutionStatus": "available",
            "resolutionReason": None,
            "row": row,
            "knownFrom": info_from["value"],
            "knownUntil": info_until["value"],
            "availabilityQuality": info_from["quality"],
            "revisionId": entry.get("revisionId", entry.get("id")),
            "revisionHash": entry.get("revisionHash", entry.get("hash")) or _row_hash(row),
            "revisionSource": entry.get("source"),
            "futureUnknown": False,
            "expired": False,
            "candidateCount": len(relevant),
            "eligibleCount": len(eligible),
            "futureCount": len(future),
            "expiredCount": len(expired),
        }
    if future:
        return {
            "resolutionStatus": "future_after_fit_cutoff",
            "resolutionReason": "LABEL_KNOWN_AFTER_FIT_CUTOFF",
            "row": future[-1].get("row", future[-1].get("appearance")),
            "knownFrom": _entry_times(future[-1])[0]["value"],
            "knownUntil": _entry_times(future[-1])[1]["value"],
            "availabilityQuality": "future",
            "revisionId": future[-1].get("revisionId", future[-1].get("id")),
            "revisionHash": future[-1].get("revisionHash", future[-1].get("hash")),
            "revisionSource": future[-1].get("source"),
            "futureUnknown": True, "expired": False,
            "candidateCount": len(relevant), "eligibleCount": 0,
            "futureCount": len(future), "expiredCount": len(expired),
        }
    if expired:
        return {
            "resolutionStatus": "unavailable_expired_revision",
            "resolutionReason": "REVISION_EXPIRED_BEFORE_CUTOFF",
            "row": None,
            "knownFrom": None,
            "knownUntil": _entry_times(expired[-1])[1]["value"],
            "availabilityQuality": "expired",
            "revisionId": expired[-1].get("revisionId", expired[-1].get("id")),
            "revisionHash": expired[-1].get("revisionHash", expired[-1].get("hash")),
            "revisionSource": expired[-1].get("source"),
            "futureUnknown": False, "expired": True,
            "candidateCount": len(relevant), "eligibleCount": 0,
            "futureCount": len(future), "expiredCount": len(expired),
        }
    return {
        "resolutionStatus": "missing",
        "resolutionReason": "NO_APPEARANCE_REVISION_AT_CUTOFF",
        "row": None, "knownFrom": None, "knownUntil": None,
        "availabilityQuality": "missing", "revisionId": None,
        "revisionHash": None, "revisionSource": None,
        "futureUnknown": False, "expired": False,
        "candidateCount": len(relevant), "eligibleCount": 0,
        "futureCount": 0, "expiredCount": 0,
    }


def _resolve_store_entry(store, game_id, player_id, cutoff_dt):
    pid = str(player_id)
    versions = _in_memory_versions(store, pid)
    if versions:
        resolved = _resolve_entries_at(versions, cutoff_dt, game_id=game_id,
                                       player_id=pid)
        return resolved
    appearance_index = store.get("appearanceIndex") if isinstance(store, dict) else None
    row = None
    if isinstance(appearance_index, dict):
        row = appearance_index.get((str(game_id), pid))
        if row is None:
            row = appearance_index.get(f"{game_id}:{pid}")
    if row is None and isinstance(store, dict):
        for candidate in store.get("histories", {}).get(pid, []) or ():
            if str(candidate.get("game")) == str(game_id):
                row = candidate
                break
    if row is None:
        return _resolve_entries_at([], cutoff_dt, game_id=game_id, player_id=pid)
    known_map = store.get("appearancesKnownFrom") if isinstance(store, dict) else {}
    known_raw = None
    if isinstance(known_map, dict):
        known_raw = known_map.get((str(game_id), pid))
        if known_raw is None:
            known_raw = known_map.get(f"{game_id}:{pid}")
    if known_raw is None:
        known_raw = row.get("known_from", row.get("knownFrom"))
    until_raw = row.get("known_until", row.get("knownUntil"))
    entry = {
        "game": str(game_id), "date": str(row.get("date", ""))[:10],
        "row": row, "knownFrom": known_raw, "knownUntil": until_raw,
        "revisionId": row.get("revisionId", row.get("revision_id")),
        "revisionHash": row.get("revisionHash", row.get("bodySha256")),
        "source": row.get("revisionSource", row.get("source", "current")),
        "player": pid,
    }
    return _resolve_entries_at([entry], cutoff_dt, game_id=game_id, player_id=pid)


def resolve_db_revision(db, game_id, player_id, cutoff_dt, *, resolver=None):
    try:
        resolved = final_resolution.resolve_appearance_at(
            db, [str(game_id)], str(player_id), cutoff_dt, resolver=resolver)
    except TypeError:
        resolved = final_resolution.resolve_appearance_at(
            db, [str(game_id)], str(player_id), cutoff_dt)
    status = resolved.get("status")
    if status == "available":
        row = resolved.get("appearance")
        known_info = availability_info(resolved.get("knownFrom"))
        return {
            "resolutionStatus": "available",
            "resolutionReason": None,
            "row": row,
            "knownFrom": known_info["value"],
            "knownUntil": resolved.get("knownUntil"),
            "availabilityQuality": known_info["quality"],
            "revisionId": resolved.get("revisionId"),
            "revisionHash": resolved.get("bodySha256") or _row_hash(row),
            "revisionSource": resolved.get("source", "appearance"),
            "futureUnknown": False, "expired": False,
            "candidateCount": 1, "eligibleCount": 1,
            "futureCount": 0, "expiredCount": 0,
            "rawResolutionStatus": status,
            "resolutionReasonDetail": resolved.get("resolutionReason"),
            "legacyBlank": bool(resolved.get("legacyBlank")),
        }
    if status == "corrupt":
        return {
            "resolutionStatus": "unavailable_corrupt",
            "resolutionReason": resolved.get("decodeError") or "FINAL_BODY_DECODE_FAILED",
            "row": None, "knownFrom": resolved.get("knownFrom"),
            "knownUntil": resolved.get("knownUntil"),
            "availabilityQuality": "invalid",
            "revisionId": resolved.get("revisionId"),
            "revisionHash": resolved.get("bodySha256"),
            "revisionSource": resolved.get("source"),
            "futureUnknown": False, "expired": False,
        }
    future = bool(resolved.get("futureUnknown"))
    expired = bool(resolved.get("expired"))
    if future:
        return {
            "resolutionStatus": "future_after_fit_cutoff",
            "resolutionReason": resolved.get("resolutionReason") or "LABEL_KNOWN_AFTER_FIT_CUTOFF",
            "row": None, "knownFrom": None, "knownUntil": None,
            "availabilityQuality": "future",
            "revisionId": resolved.get("revisionId"),
            "revisionHash": resolved.get("bodySha256"),
            "revisionSource": resolved.get("source"),
            "futureUnknown": True, "expired": False,
            "firstKnownFrom": resolved.get("firstKnownFrom"),
            "expiredHistory": list(resolved.get("expiredHistory") or []),
        }
    if expired:
        return {
            "resolutionStatus": "unavailable_expired_revision",
            "resolutionReason": resolved.get("resolutionReason") or "REVISION_EXPIRED_BEFORE_CUTOFF",
            "row": None, "knownFrom": None, "knownUntil": None,
            "availabilityQuality": "expired",
            "revisionId": resolved.get("revisionId"),
            "revisionHash": resolved.get("bodySha256"),
            "revisionSource": resolved.get("source"),
            "futureUnknown": False, "expired": True,
            "firstKnownFrom": resolved.get("firstKnownFrom"),
            "expiredHistory": list(resolved.get("expiredHistory") or []),
        }
    return {
        "resolutionStatus": "missing",
        "resolutionReason": resolved.get("resolutionReason") or "NO_APPEARANCE_REVISION_AT_CUTOFF",
        "row": None, "knownFrom": None, "knownUntil": None,
        "availabilityQuality": "missing",
        "revisionId": resolved.get("revisionId"),
        "revisionHash": resolved.get("bodySha256"),
        "revisionSource": resolved.get("source"),
        "futureUnknown": False, "expired": False,
        "firstKnownFrom": resolved.get("firstKnownFrom"),
        "expiredHistory": list(resolved.get("expiredHistory") or []),
    }


def _looks_like_db(value):
    return value is not None and hasattr(value, "execute") and not isinstance(value, dict)


# ---------------------------------------------------------------------------
# Target label classification

def classify_label(record, *, as_of, scoring_weights=None, game_id=None,
                   player_id=None, date=None, origin=None, case_id=None,
                   known_from=None, known_until=None,
                   availability_quality=None, revision=None, completion=None,
                   source=None, resolution_status=None,
                   resolution_reason=None, revision_id=None,
                   revision_hash=None, revision_source=None,
                   diagnostic_reference=None):
    """Classify one resolved target row into an explicit replay label record."""
    cutoff = parse_cutoff(as_of)
    cutoff_dt = _utc(cutoff["value"])
    revision = dict(revision or {})
    resolution_status = resolution_status or revision.get("resolutionStatus")
    resolution_reason = resolution_reason or revision.get("resolutionReason")
    revision_id = revision_id if revision_id is not None else revision.get("revisionId")
    revision_hash = revision_hash if revision_hash is not None else revision.get("revisionHash")
    revision_source = revision_source if revision_source is not None else revision.get("revisionSource")
    if known_from is None:
        known_from = revision.get("knownFrom")
    if known_until is None:
        known_until = revision.get("knownUntil")
    if availability_quality is None:
        availability_quality = revision.get("availabilityQuality")
    availability = availability_info(known_from)
    until_info = availability_info(known_until)
    if availability_quality is None or availability_quality == "future" or availability_quality == "expired":
        quality = availability["quality"]
    else:
        quality = availability_quality
    if quality == "missing":
        quality = AVAILABILITY_BLANK

    completion_check = completion if isinstance(completion, dict) else _normalize_completion(
        completion, game_id=game_id, player_id=player_id,
        as_of=cutoff["value"])
    record = record if isinstance(record, dict) else None

    # Full-line classification (diagnostic and authoritative evidence).
    if record is not None:
        classification = grading_evidence.classify(
            record, scoring_weights,
            known_from=known_from if quality == AVAILABILITY_EXACT else None,
            known_until=known_until,
            source=source,
            posted_total=None,
            posted_scoring_version=None,
            posted_total_verified=None)
    else:
        classification = result_evidence.classify_result(
            None, scoring_weights=scoring_weights, source=source,
            known_from=known_from, known_until=known_until,
            missing_context={"reason": resolution_reason or "TARGET_RECORD_MISSING"})
    summary = grading_evidence.evidence_summary(classification)
    scoring = classification.get("scoring") or {}
    grade = classification.get("grade") or {}
    appearance_verification = verify_appearance(record, source=source)
    result_state = classification.get("resultState")
    scoring_status = scoring.get("status")
    grade_availability = grade.get("availability")
    authoritative_fpts = scoring.get("authoritativeFpts")
    provisional_fpts = scoring.get("provisionalFpts")
    computed_fpts = scoring.get("computedFpts")
    reasons = list(classification.get("reasons") or [])

    # Availability/cutoff/revision gate.
    availability_eligible = False
    if resolution_status in {
            "future_after_fit_cutoff", "unavailable_expired_revision",
            "unavailable_corrupt", "missing"}:
        label_status = UNAVAILABLE
        eligibility = {
            "future_after_fit_cutoff": "future_after_fit_cutoff",
            "unavailable_expired_revision": "unavailable_expired_revision",
            "unavailable_corrupt": "unavailable_corrupt",
            "missing": "pending_missing_final",
        }[resolution_status]
        reason = resolution_reason or {
            "future_after_fit_cutoff": "LABEL_KNOWN_AFTER_FIT_CUTOFF",
            "unavailable_expired_revision": "REVISION_EXPIRED_BEFORE_CUTOFF",
            "unavailable_corrupt": "FINAL_BODY_DECODE_FAILED",
            "missing": "NO_APPEARANCE_REVISION_AT_CUTOFF",
        }[resolution_status]
    elif quality == AVAILABILITY_EXACT:
        known_dt = _utc(availability["value"])
        until_dt = _utc(until_info["value"]) if until_info["value"] else None
        if known_dt > cutoff_dt:
            label_status = UNAVAILABLE
            eligibility = "future_after_fit_cutoff"
            reason = "LABEL_KNOWN_AFTER_FIT_CUTOFF"
        elif until_dt is not None and until_dt <= cutoff_dt:
            label_status = UNAVAILABLE
            eligibility = "unavailable_expired_revision"
            reason = "REVISION_EXPIRED_BEFORE_CUTOFF"
        else:
            availability_eligible = True
            label_status = None
            eligibility = None
            reason = None
    elif quality == AVAILABILITY_BLANK:
        availability_eligible = False
        label_status = LEGACY_DIAGNOSTIC
        eligibility = "legacy_diagnostic_blank_availability"
        reason = "LEGACY_BLANK_AVAILABILITY_DIAGNOSTIC"
    elif quality == AVAILABILITY_DATE_ONLY:
        known_dt = _utc(availability["value"])
        if known_dt <= cutoff_dt:
            availability_eligible = False
            label_status = LEGACY_DIAGNOSTIC
            eligibility = "legacy_diagnostic_date_only_availability"
            reason = "DATE_ONLY_AVAILABILITY_DIAGNOSTIC"
        else:
            availability_eligible = False
            label_status = UNAVAILABLE
            eligibility = "future_after_fit_cutoff"
            reason = "LABEL_KNOWN_AFTER_FIT_CUTOFF"
    elif quality == "invalid":
        availability_eligible = False
        label_status = UNAVAILABLE
        eligibility = "unavailable_legacy_blank"
        reason = "INVALID_AVAILABILITY"
    else:
        availability_eligible = False
        label_status = UNAVAILABLE
        eligibility = "unavailable_legacy_blank"
        reason = "REMOVED_AVAILABILITY"

    # Completion gate applies whenever a concrete outcome could otherwise be
    # authoritative; unavailable resolution reasons remain primary.
    if label_status not in {UNAVAILABLE, PENDING} and not completion_check.get("eligibleForGrading", False):
        block_kind = completion_check.get("blockKind")
        if block_kind == "pending":
            label_status = PENDING
            eligibility = "pending_final_completion"
        else:
            label_status = UNAVAILABLE
            eligibility = "unavailable_completion"
        reason = completion_check.get("reason") or "FINAL_COMPLETION_BLOCKED"
        availability_eligible = False

    # Outcome classification gate.  Provisional / DNP / pending / corrupt rows
    # never become authoritative full fantasy labels.
    if label_status not in {UNAVAILABLE, PENDING, LEGACY_DIAGNOSTIC}:
        if result_state == "verified_dnp":
            label_status = EXCLUDED_NONAPPEARANCE
            eligibility = "excluded_nonappearance"
            reason = reasons[0] if reasons else "DOCUMENTED_NONAPPEARANCE_STATUS"
        elif result_state == "unknown_incomplete":
            label_status = PENDING
            eligibility = "pending_unknown_incomplete"
            reason = reasons[0] if reasons else "UNKNOWN_INCOMPLETE"
        elif result_state == "corrupt_contradictory":
            label_status = UNAVAILABLE
            eligibility = "unavailable_corrupt"
            reason = reasons[0] if reasons else "CORRUPT_CONTRADICTION"
        elif result_state == "missing_final":
            label_status = PENDING
            eligibility = "pending_missing_final"
            reason = reasons[0] if reasons else "MISSING_FINAL"
        elif grading_evidence.is_provisional_played(classification):
            label_status = PROVISIONAL
            eligibility = "provisional_diagnostic"
            reason = scoring.get("reason") or "DISCIPLINE_UNVERIFIED_REQUIRED"
        elif result_state == "verified_played" and scoring_status == "verified_complete":
            if availability_eligible:
                label_status = AUTHORITATIVE
                eligibility = "authoritative"
                reason = None
            elif label_status != LEGACY_DIAGNOSTIC:
                label_status = LEGACY_DIAGNOSTIC
                eligibility = "legacy_diagnostic_blank_availability"
                reason = "LEGACY_AVAILABILITY_DIAGNOSTIC"
        else:
            label_status = UNAVAILABLE
            eligibility = "unavailable_scoring_evidence"
            reason = scoring.get("reason") or (reasons[0] if reasons else "SCORING_EVIDENCE_UNAVAILABLE")

    # A legacy diagnostic label keeps the raw value for explicit diagnostic
    # reporting but is never authoritative.
    if label_status == LEGACY_DIAGNOSTIC and "LEGACY" not in str(reason or "") \
            and "DATE_ONLY" not in str(reason or ""):
        reason = "LEGACY_AVAILABILITY_DIAGNOSTIC"

    authoritative = label_status == AUTHORITATIVE
    diagnostic_only = label_status in {PROVISIONAL, LEGACY_DIAGNOSTIC}
    label_value = authoritative_fpts if authoritative else (
        provisional_fpts if label_status == PROVISIONAL else None)
    config = scoring.get("config") or {}

    return {
        "adapterVersion": ADAPTER_VERSION,
        "labelContractVersion": LABEL_CONTRACT_VERSION,
        "gameId": str(game_id) if game_id is not None else None,
        "playerId": str(player_id) if player_id is not None else None,
        "date": str(date)[:10] if date is not None else None,
        "origin": origin,
        "caseId": case_id,
        "asOf": cutoff["value"],
        "fitInformationCutoff": cutoff["value"],
        "fitInformationCutoffDateOnly": cutoff["dateOnly"],
        "labelStatus": label_status,
        "labelEligibility": eligibility,
        "authoritative": authoritative,
        "authoritativeEligible": authoritative,
        "diagnosticOnly": diagnostic_only,
        "provisional": label_status == PROVISIONAL,
        "pending": label_status == PENDING,
        "excludedNonappearance": label_status == EXCLUDED_NONAPPEARANCE,
        "legacyDiagnostic": label_status == LEGACY_DIAGNOSTIC,
        "unavailable": label_status == UNAVAILABLE,
        "availabilityEligible": availability_eligible,
        "availabilityQuality": quality,
        "labelAvailableAt": availability["value"],
        "labelKnownUntil": until_info["value"],
        "labelRevisionId": revision_id,
        "labelRevisionHash": revision_hash or _row_hash(record),
        "labelRevisionSource": revision_source,
        "revisionResolution": {
            "status": resolution_status or "direct",
            "reason": resolution_reason,
            "selectedRevisionId": revision_id,
            "selectedRevisionHash": revision_hash or _row_hash(record),
            "labelAvailableAt": availability["value"],
            "labelKnownUntil": until_info["value"],
            "labelAvailabilityQuality": quality,
            "labelAvailabilityAuthoritative": quality == AVAILABILITY_EXACT and availability_eligible,
            "futureUnknown": bool(revision.get("futureUnknown")),
            "expired": bool(revision.get("expired")),
            "candidateCount": revision.get("candidateCount"),
            "eligibleCount": revision.get("eligibleCount"),
            "futureCount": revision.get("futureCount"),
            "expiredCount": revision.get("expiredCount"),
            "firstKnownFrom": revision.get("firstKnownFrom"),
            "expiredHistory": list(revision.get("expiredHistory") or []),
        },
        "resultState": result_state,
        "appearanceState": appearance_verification["state"],
        "appearanceVerification": {
            "verifiedPlayed": appearance_verification["verifiedPlayed"],
            "verifiedDnp": appearance_verification["verifiedDnp"],
            "minutes": appearance_verification["minutes"],
            "minutesEvidence": appearance_verification["minutesEvidence"],
            "reason": appearance_verification["reason"],
        },
        "gradeAvailability": grade_availability,
        "gradeStatus": grade.get("status"),
        "scoringEvidenceStatus": scoring_status,
        "scoringReason": scoring.get("reason"),
        "scoringVersion": config.get("scoringVersion"),
        "scoringWeights": dict(scoring_weights) if isinstance(scoring_weights, dict) else scoring_weights,
        "disciplineRequired": bool(config.get("disciplineRequired")),
        "disciplineVerified": scoring.get("disciplineVerified"),
        "authoritativeFpts": authoritative_fpts,
        "provisionalFpts": provisional_fpts,
        "computedFpts": computed_fpts,
        "diagnosticFpts": computed_fpts if diagnostic_only else None,
        "labelValue": label_value,
        "reasons": reasons,
        "reason": reason,
        "completionCheck": completion_check,
        "completionBlocked": not completion_check.get("eligibleForGrading", False),
        "evidence": summary,
        "classification": {
            "resultState": result_state,
            "gradeAvailability": grade_availability,
            "gradeStatus": grade.get("status"),
            "scoringEvidenceStatus": scoring_status,
            "scoringReason": scoring.get("reason"),
            "authoritativeFpts": authoritative_fpts,
            "provisionalFpts": provisional_fpts,
            "computedFpts": computed_fpts,
            "reasons": reasons,
        },
        "source": source,
        "diagnosticReference": diagnostic_reference,
        "recordPresent": record is not None,
    }


def resolve_record_at(*, db=None, store=None, game_id, player_id, as_of,
                      revision_resolver=None):
    """Resolve only the selected row/revision metadata at ``as_of``."""
    cutoff = parse_cutoff(as_of)
    cutoff_dt = _utc(cutoff["value"])
    source_obj = db if db is not None else (store if _looks_like_db(store) else None)
    if source_obj is not None:
        resolution = resolve_db_revision(
            source_obj, game_id, player_id, cutoff_dt,
            resolver=revision_resolver)
    elif isinstance(store, dict):
        resolution = _resolve_store_entry(store, game_id, player_id, cutoff_dt)
    else:
        resolution = {
            "resolutionStatus": "missing",
            "resolutionReason": "NO_APPEARANCE_REVISION_AT_CUTOFF",
            "row": None, "knownFrom": None, "knownUntil": None,
            "availabilityQuality": "missing", "revisionId": None,
            "revisionHash": None, "revisionSource": None,
        }
    result = dict(resolution)
    result["record"] = resolution.get("row")
    result["asOf"] = cutoff["value"]
    return result


def _resolve_target_label_c16c(*, db=None, store=None, game_id, player_id, as_of,
                         scoring_weights, date=None, origin=None,
                         case_id=None, row=None, known_from=None,
                         known_until=None, availability_quality=None,
                         completion_check=None, completion_hook=None,
                         source=None, revision_resolver=None,
                         appearance_resolver=None, state=None):
    """Resolve revision/completion and classify one replay target label.

    ``db`` and ``store`` are optional; supplying ``row`` directly classifies
    the caller-provided observation (still requiring explicit availability to
    authorise it).  ``appearance_resolver`` may return a row or a dict with
    ``row``/``knownFrom``/``knownUntil``/``status``/``revisionId``.
    """
    cutoff = parse_cutoff(as_of)
    cutoff_dt = _utc(cutoff["value"])
    source_obj = db if db is not None else (store if _looks_like_db(store) else None)
    if source_obj is None and _looks_like_db(state):
        source_obj = state
    store_dict = store if isinstance(store, dict) else None

    revision = None
    if appearance_resolver is not None:
        try:
            custom = appearance_resolver(
                db=source_obj, game_id=game_id, player_id=player_id,
                as_of=cutoff["value"], cutoff=cutoff_dt)
        except TypeError:
            custom = appearance_resolver(
                str(game_id), str(player_id), cutoff_dt)
        if isinstance(custom, dict) and custom.get("status") == "available":
            custom_row = custom.get("row", custom.get("appearance"))
            revision = {
                "resolutionStatus": "available", "resolutionReason": None,
                "row": custom_row,
                "knownFrom": availability_info(custom.get("knownFrom"))["value"],
                "knownUntil": custom.get("knownUntil"),
                "availabilityQuality": availability_info(custom.get("knownFrom"))["quality"],
                "revisionId": custom.get("revisionId"),
                "revisionHash": custom.get("revisionHash", custom.get("bodySha256")) or _row_hash(custom_row),
                "revisionSource": custom.get("source", "appearance_resolver"),
                "futureUnknown": False, "expired": False,
            }
        elif isinstance(custom, dict):
            revision = {
                "resolutionStatus": custom.get("status", "missing"),
                "resolutionReason": custom.get("reason"),
                "row": custom.get("row"),
                "knownFrom": custom.get("knownFrom"),
                "knownUntil": custom.get("knownUntil"),
                "availabilityQuality": custom.get("availabilityQuality", "missing"),
                "revisionId": custom.get("revisionId"),
                "revisionHash": custom.get("revisionHash", custom.get("bodySha256")),
                "revisionSource": custom.get("source"),
                "futureUnknown": bool(custom.get("futureUnknown")),
                "expired": bool(custom.get("expired")),
            }
        elif isinstance(custom, dict) and custom.get("row") is not None:
            revision = {
                "resolutionStatus": "available", "resolutionReason": None,
                "row": custom.get("row"), "knownFrom": custom.get("knownFrom"),
                "knownUntil": custom.get("knownUntil"),
                "availabilityQuality": availability_info(custom.get("knownFrom"))["quality"],
                "revisionId": custom.get("revisionId"),
                "revisionHash": custom.get("revisionHash", custom.get("bodySha256")),
                "revisionSource": custom.get("source"),
            }
        else:
            revision = {
                "resolutionStatus": "missing",
                "resolutionReason": "NO_APPEARANCE_REVISION_AT_CUTOFF",
                "row": None, "knownFrom": None, "knownUntil": None,
                "availabilityQuality": "missing", "revisionId": None,
                "revisionHash": None, "revisionSource": None,
            }
    elif source_obj is not None:
        revision = resolve_db_revision(
            source_obj, game_id, player_id, cutoff_dt,
            resolver=revision_resolver)
    elif store_dict is not None:
        revision = _resolve_store_entry(store_dict, game_id, player_id, cutoff_dt)
    elif row is not None:
        info_from = availability_info(known_from if known_from is not None else (
            row.get("known_from", row.get("knownFrom")) if isinstance(row, dict) else None))
        info_until = availability_info(known_until if known_until is not None else (
            row.get("known_until", row.get("knownUntil")) if isinstance(row, dict) else None))
        status = "available"
        reason = None
        if availability_quality == "future":
            status, reason = "future_after_fit_cutoff", "LABEL_KNOWN_AFTER_FIT_CUTOFF"
        elif availability_quality == "expired":
            status, reason = "unavailable_expired_revision", "REVISION_EXPIRED_BEFORE_CUTOFF"
        elif info_from["quality"] == "exact" and _utc(info_from["value"]) > cutoff_dt:
            status, reason = "future_after_fit_cutoff", "LABEL_KNOWN_AFTER_FIT_CUTOFF"
        elif info_until["quality"] == "exact" and _utc(info_until["value"]) <= cutoff_dt:
            status, reason = "unavailable_expired_revision", "REVISION_EXPIRED_BEFORE_CUTOFF"
        revision = {
            "resolutionStatus": status, "resolutionReason": reason,
            "row": row,
            "knownFrom": info_from["value"], "knownUntil": info_until["value"],
            "availabilityQuality": availability_quality or info_from["quality"],
            "revisionId": row.get("revisionId", row.get("revision_id")) if isinstance(row, dict) else None,
            "revisionHash": row.get("revisionHash", row.get("bodySha256")) if isinstance(row, dict) else None,
            "revisionSource": row.get("revisionSource", row.get("source")) if isinstance(row, dict) else None,
            "futureUnknown": status == "future_after_fit_cutoff",
            "expired": status == "unavailable_expired_revision",
        }
    else:
        revision = {
            "resolutionStatus": "missing",
            "resolutionReason": "NO_APPEARANCE_REVISION_AT_CUTOFF",
            "row": None, "knownFrom": None, "knownUntil": None,
            "availabilityQuality": "missing", "revisionId": None,
            "revisionHash": None, "revisionSource": None,
        }

    if row is None and revision.get("row") is not None:
        row = revision.get("row")
    if known_from is None and revision is not None:
        known_from = revision.get("knownFrom")
    if known_until is None and revision is not None:
        known_until = revision.get("knownUntil")
    if availability_quality is None and revision is not None:
        availability_quality = revision.get("availabilityQuality")

    # Completion source: explicit hook/check first, then DB, then store maps.
    if completion_check is None and completion_hook is None:
        if isinstance(store_dict, dict):
            checks = store_dict.get("completionChecks")
            if isinstance(checks, dict):
                completion_check = checks.get((str(game_id), str(player_id)))
                if completion_check is None:
                    completion_check = checks.get(f"{game_id}:{player_id}")
            elif callable(store_dict.get("completionCheck")):
                completion_hook = store_dict.get("completionCheck")
    completion = normalize_completion(
        source_obj, game_id=game_id, player_id=player_id,
        as_of=cutoff["value"], completion_check=completion_check,
        completion_hook=completion_hook)

    resolution_status = revision.get("resolutionStatus") if isinstance(revision, dict) else "direct"
    resolution_reason = revision.get("resolutionReason") if isinstance(revision, dict) else None
    result = classify_label(
        row, as_of=cutoff["value"], scoring_weights=scoring_weights,
        game_id=game_id, player_id=player_id, date=date, origin=origin,
        case_id=case_id, known_from=known_from, known_until=known_until,
        availability_quality=availability_quality, revision=revision,
        completion=completion, source=source,
        resolution_status=resolution_status,
        resolution_reason=resolution_reason,
        revision_id=revision.get("revisionId") if isinstance(revision, dict) else None,
        revision_hash=revision.get("revisionHash") if isinstance(revision, dict) else None,
        revision_source=revision.get("revisionSource") if isinstance(revision, dict) else None)
    if row is not None and not result.get("recordPresent"):
        result["recordPresent"] = True
    return result


# ---------------------------------------------------------------------------
# Separately valid stat targets

def _validated_count_line(record):
    line = {}
    for field in scoring_line.ALLOWED_SCORING_FIELDS:
        if field in record and record.get(field) is not None:
            line[field] = record.get(field)
    counts = scoring_line.validate_scoring_line(
        line, require_complete=False, context="stat target line")
    return counts


def stat_target(label, record, stat, *, cutoff=None):
    """Validate one separately usable stat target with explicit authority.

    ``stat`` may be a scalar count, ``min``, ``usage`` (attempts per minute)
    or ``assistRate`` (assists per minute).  Counts are validated through the
    canonical scoring-line identity validator; minutes are validated as a
    separate finite positive exposure.  Full fantasy score authority is never
    promoted from this result.
    """
    label = label if isinstance(label, dict) else {}
    cutoff_info = parse_cutoff(cutoff if cutoff is not None else label.get("asOf"))

    def invalid(reason, *, authority=STAT_TARGET_INVALID):
        return {
            "stat": stat,
            "value": None,
            "valid": False,
            "authority": authority,
            "eligible": False,
            "reason": reason,
            "units": STAT_TARGET_UNITS.get(stat, "count"),
            "gameId": label.get("gameId"),
            "playerId": label.get("playerId"),
            "date": label.get("date"),
            "asOf": cutoff_info["value"],
            "labelStatus": label.get("labelStatus"),
            "labelAvailableAt": label.get("labelAvailableAt"),
            "availabilityQuality": label.get("availabilityQuality"),
            "labelRevisionId": label.get("labelRevisionId"),
            "labelRevisionHash": label.get("labelRevisionHash"),
            "sourceRevisionId": label.get("labelRevisionId"),
            "sourceRevisionHash": label.get("labelRevisionHash"),
            "promotesFullFantasyScore": False,
        }

    if not isinstance(record, dict):
        return invalid("TARGET_RECORD_MISSING")
    completion = label.get("completionCheck") or {}
    if completion and completion.get("eligibleForGrading") is False:
        reason = completion.get("reason") or "FINAL_COMPLETION_BLOCKED"
        return invalid(reason)
    resolution = label.get("revisionResolution") or {}
    if resolution.get("status") in {"future_after_fit_cutoff",
                                    "unavailable_expired_revision",
                                    "unavailable_corrupt", "missing"}:
        return invalid(resolution.get("reason") or resolution.get("status"))
    availability = label.get("labelAvailableAt")
    availability_quality = label.get("availabilityQuality")
    if availability_quality == AVAILABILITY_EXACT:
        if not availability or _utc(availability) > _utc(cutoff_info["value"]):
            return invalid("LABEL_KNOWN_AFTER_FIT_CUTOFF")
    elif availability_quality in {AVAILABILITY_BLANK, AVAILABILITY_DATE_ONLY}:
        pass  # validated value may be reported as legacy diagnostic below
    elif availability_quality in {"future"}:
        return invalid("LABEL_KNOWN_AFTER_FIT_CUTOFF")
    elif availability_quality in {"expired"}:
        return invalid("REVISION_EXPIRED_BEFORE_CUTOFF")
    else:
        return invalid("AVAILABILITY_NOT_VERIFIED")

    verification = verify_appearance(record, source=label.get("source"))
    if verification["state"] == "verified_dnp":
        return invalid("DOCUMENTED_NONAPPEARANCE_STATUS")
    if verification["state"] != "verified_played":
        return invalid(verification.get("reason") or "APPEARANCE_NOT_VERIFIED_PLAYED")
    if verification["minutes"] is None or float(verification["minutes"]) <= 0:
        return invalid("MISSING_OR_NONPOSITIVE_MINUTES")

    try:
        counts = _validated_count_line(record)
    except scoring_line.ScoringLineError as error:
        return invalid(error.code or str(error))

    value = None
    if stat == "min":
        try:
            value = scoring_line.validate_minutes_value(
                record.get("min", record.get("minutes")), label="min",
                allow_zero=False, max_value=60.0)
        except scoring_line.ScoringLineError as error:
            return invalid(error.code or str(error))
    elif stat == "usage":
        for field in ("fga", "fta"):
            if field not in counts:
                return invalid(f"MISSING_REQUIRED_STAT_FIELD:{field}")
        minutes = float(verification["minutes"])
        if minutes <= 0:
            return invalid("NONPOSITIVE_EXPOSURE")
        value = (float(counts["fga"]) + 0.44 * float(counts["fta"])) / minutes
    elif stat == "assistRate":
        if "ast" not in counts:
            return invalid("MISSING_REQUIRED_STAT_FIELD:ast")
        minutes = float(verification["minutes"])
        if minutes <= 0:
            return invalid("NONPOSITIVE_EXPOSURE")
        value = float(counts["ast"]) / minutes
    elif stat == "reb":
        if "oreb" not in counts or "dreb" not in counts:
            missing = [f for f in ("oreb", "dreb") if f not in counts]
            return invalid("MISSING_REQUIRED_STAT_FIELD:" + ",".join(missing))
        value = float(counts["oreb"] + counts["dreb"])
    elif stat in COUNT_STATS:
        canonical = "reb" if stat == "reb" else stat
        if canonical not in counts:
            return invalid(f"MISSING_REQUIRED_STAT_FIELD:{stat}")
        value = float(counts[canonical])
    else:
        return invalid(f"UNSUPPORTED_STAT_TARGET:{stat}")

    if value is None or not math.isfinite(float(value)):
        return invalid("INVALID_STAT_TARGET_VALUE")
    exact_availability = (
        availability_quality == AVAILABILITY_EXACT
        and isinstance(label.get("revisionResolution"), dict)
        and label["revisionResolution"].get("labelAvailabilityAuthoritative") is True)
    authority = STAT_TARGET_AUTHORITATIVE if exact_availability else STAT_TARGET_LEGACY
    return {
        "stat": stat,
        "value": float(value),
        "valid": True,
        "authority": authority,
        "eligible": authority == STAT_TARGET_AUTHORITATIVE,
        "reason": None if authority == STAT_TARGET_AUTHORITATIVE else (
            label.get("reason") or "LEGACY_AVAILABILITY_DIAGNOSTIC"),
        "units": STAT_TARGET_UNITS.get(stat, "count"),
        "gameId": label.get("gameId"),
        "playerId": label.get("playerId"),
        "date": label.get("date"),
        "asOf": cutoff_info["value"],
        "labelStatus": label.get("labelStatus"),
        "labelAvailableAt": availability,
        "availabilityQuality": availability_quality,
        "labelRevisionId": label.get("labelRevisionId"),
        "labelRevisionHash": label.get("labelRevisionHash"),
        "sourceRevisionId": label.get("labelRevisionId"),
        "sourceRevisionHash": label.get("labelRevisionHash"),
        "promotesFullFantasyScore": False,
    }


# ---------------------------------------------------------------------------
# Frozen thresholds over canonical authoritative FPTS labels

def frozen_threshold_labels(histories, scoring_weights, cutoff, *,
                            reference=22.0, quantiles=(.50, .75, .85, .90),
                            db=None, store=None, source=None,
                            sample_limit=20, case_id_prefix="threshold",
                            revision_resolver=None):
    """Build a frozen threshold grid from authoritative FPTS labels only.

    ``histories`` is a mapping ``player_id -> rows`` already restricted to the
    chronological training span.  Every row's as-of revision and completion is
    resolved at ``cutoff``; only authoritative played FPTS values enter the
    grid.  Excluded rows remain in structured diagnostics and coverage counts.
    """
    cutoff_info = parse_cutoff(cutoff)
    values = []
    label_counts = {}
    reason_counts = {}
    diagnostic_sample = []
    excluded = 0
    total = 0
    for pid, rows in (histories or {}).items():
        for row in rows or ():
            if not isinstance(row, dict):
                continue
            day = str(row.get("date", ""))[:10]
            if not day or day >= str(cutoff_info["value"])[:10]:
                continue
            total += 1
            game_id = row.get("game")
            label = _resolve_target_label_c16c(
                db=db, store=store, game_id=game_id, player_id=pid,
                as_of=cutoff_info["value"], scoring_weights=scoring_weights,
                date=day, case_id=f"{case_id_prefix}:{pid}:{game_id}",
                row=row if (db is None and store is None) else None,
                source=source, revision_resolver=revision_resolver)
            status = label.get("labelStatus")
            label_counts[status] = label_counts.get(status, 0) + 1
            if status == AUTHORITATIVE and label.get("authoritativeFpts") is not None:
                values.append(float(label["authoritativeFpts"]))
                continue
            excluded += 1
            reason = label.get("reason") or status
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            if len(diagnostic_sample) < sample_limit:
                diagnostic_sample.append({
                    "caseId": label.get("caseId"),
                    "gameId": str(game_id) if game_id is not None else None,
                    "playerId": str(pid),
                    "date": day,
                    "labelStatus": status,
                    "reason": reason,
                    "diagnosticFpts": label.get("diagnosticFpts"),
                    "provisionalFpts": label.get("provisionalFpts"),
                    "labelAvailableAt": label.get("labelAvailableAt"),
                    "labelRevisionId": label.get("labelRevisionId"),
                    "completionBlocked": label.get("completionBlocked"),
                })
    grid = []
    if values:
        for q in quantiles:
            value = round(float(np.quantile(values, q)), 2)
            if not grid or value != grid[-1]:
                grid.append(value)
    thresholds = list(dict.fromkeys([*grid, float(reference)]))
    meta = {
        "grid": grid,
        "reference": float(reference),
        "trainingGames": len(values),
        "eligibleTrainingGames": len(values),
        "excludedTrainingRows": excluded,
        "candidateTrainingRows": total,
        "labelCounts": dict(sorted(label_counts.items())),
        "exclusionReasons": dict(sorted(reason_counts.items())),
        "diagnosticSample": diagnostic_sample,
        "labelCutoff": cutoff_info["value"],
        "labelCutoffDateOnly": cutoff_info["dateOnly"],
        "labelContractVersion": LABEL_CONTRACT_VERSION,
        "adapterVersion": ADAPTER_VERSION,
        "authority": ("authoritative_label_cohort" if values
                      else "UNAVAILABLE_NO_AUTHORITATIVE_LABELS"),
        "coverageBlocker": (
            None if values else
            "No authoritative FPTS training labels at the frozen cutoff; "
            "raw/provisional/DNP/future/expired rows were excluded."),
        "excludedAuthority": "excluded_from_threshold_grid",
    }
    return thresholds, meta


def completion_evidence_kind(completion):
    completion = completion or {}
    if completion.get("legacy"):
        return "legacy_absence"
    return completion.get("completionState") or "unknown"


# ---------------------------------------------------------------------------
# C16b role/thin-history/short-game replay label adapter surface (preserved)
# ---------------------------------------------------------------------------

CONTRACT_VERSION = "c16-replay-label-1"
TARGET_LABEL_VERSION = CONTRACT_VERSION

LABEL_AUTHORITATIVE = "authoritative"
LABEL_PROVISIONAL = "provisional"
LABEL_LEGACY_DIAGNOSTIC = "legacy_diagnostic"
LABEL_PENDING = "pending"
LABEL_EXCLUDED_NONAPPEARANCE = "excluded_nonappearance"
LABEL_UNAVAILABLE = "unavailable"

LABEL_STATUSES = (
    LABEL_AUTHORITATIVE,
    LABEL_PROVISIONAL,
    LABEL_LEGACY_DIAGNOSTIC,
    LABEL_PENDING,
    LABEL_EXCLUDED_NONAPPEARANCE,
    LABEL_UNAVAILABLE,
)

_PENDING_COMPLETION_REASONS = frozenset({
    "pending_completion", "verified_completion_not_yet_observed",
    "verified_final_missing_player_status", "pending_other",
    "completion_not_yet_observed",
})
_EMPTY_BOX_EVIDENCE = {
    "presentFields": [],
    "normalizedCounts": {},
    "rawCounts": {},
    "missingFields": [],
    "invalidFields": [],
    "requiredFields": [],
}


def _parse_ts(value):
    if isinstance(value, datetime):
        dt = value
    else:
        dt = replay_origin.parse_timestamp(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _optional_ts(value):
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        return _parse_ts(value)
    except (TypeError, ValueError):
        return None


def _finite_float(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _json_safe(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        items = sorted(value) if isinstance(value, set) else value
        return [_json_safe(item) for item in items]
    return str(value)


def _dedupe(values):
    return list(dict.fromkeys(str(item) for item in values if item))


# ---------------------------------------------------------------------------
# Cutoff metadata


def normalize_grading_cutoff(value=None, *, source_mode="database", now=None):
    """Return normalized cutoff metadata for a replay invocation.

    ``value=None`` uses the evaluation wall clock once and records that exact
    cutoff.  Explicit timestamps are canonicalized to UTC.  A date-only value
    is conservatively expanded to the last representable instant of that UTC
    day and marked non-authoritative/diagnostic.
    """
    if isinstance(value, dict) and "value" in value:
        result = copy.deepcopy(value)
        result.setdefault("contractVersion", CONTRACT_VERSION)
        return result
    date_only = False
    if value is None:
        dt = (now if isinstance(now, datetime)
              else _parse_ts(now) if now is not None
              else datetime.now(timezone.utc))
        dt = dt.astimezone(timezone.utc)
        source = ("evaluation_wall_clock"
                  if source_mode in {"database", "histories_row",
                                     "evidence_history_rows"}
                  else "in_memory_evaluation_clock")
        authoritative = source_mode in {
            "database", "histories_row", "evidence_history_rows"}
        semantics = "exact_utc_inclusive_wall_clock"
    else:
        raw = str(value).strip()
        if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
            day = replay_origin._date(raw)
            dt = datetime(day.year, day.month, day.day, 23, 59, 59, 999999,
                          tzinfo=timezone.utc)
            date_only = True
            source = "explicit_date_only_boundary"
            authoritative = False
            semantics = "conservative_end_of_day_utc_inclusive"
        else:
            dt = _parse_ts(raw)
            source = "explicit_argument"
            authoritative = True
            semantics = "exact_utc_inclusive"
    return {
        "contractVersion": CONTRACT_VERSION,
        "value": dt.isoformat(),
        "boundary": dt.isoformat(),
        "dateOnly": date_only,
        "semantics": semantics,
        "source": source,
        "authoritativeCutoff": bool(authoritative),
        "sourceMode": source_mode,
    }


def _cutoff_precedes_or_equal(left, right):
    return _parse_ts(left) <= _parse_ts(right)


# ---------------------------------------------------------------------------
# Label accessors (consumers must use these rather than raw row scores)


def is_authoritative_label(label):
    return bool(
        isinstance(label, dict)
        and label.get("labelStatus") == LABEL_AUTHORITATIVE
        and label.get("authoritative") is True
        and _finite_float(label.get("labelValue")) is not None
    )


def authoritative_fpts(label):
    """Return the authoritative FPTS value, or ``None`` when not eligible."""
    if not is_authoritative_label(label):
        return None
    return _finite_float(label.get("labelValue"))


def diagnostic_fpts(label):
    """Return a clearly diagnostic FPTS value for provisional/legacy cohorts."""
    if not isinstance(label, dict):
        return None
    status = label.get("labelStatus")
    if status in {LABEL_PROVISIONAL, LABEL_LEGACY_DIAGNOSTIC}:
        return _finite_float(label.get("diagnosticFpts"))
    return None


def verified_minutes(label):
    """Return independently verified played minutes, or ``None``."""
    if not isinstance(label, dict):
        return None
    if not label.get("playedVerified"):
        return None
    if label.get("minutesAuthority") != "verified_played_minutes":
        return None
    return _finite_float(label.get("verifiedMinutes"))


def verified_box_counts(label):
    """Return valid normalized count fields (progressively valid, not zeros)."""
    if not isinstance(label, dict):
        return {}
    box = label.get("boxCountEvidence")
    if not isinstance(box, dict):
        return {}
    return dict(box.get("normalizedCounts") or {})


def missing_label_reasons(label):
    if not isinstance(label, dict):
        return ["MISSING_LABEL"]
    reasons = []
    reasons.extend(label.get("reasons") or [])
    if label.get("scoringReason"):
        reasons.append(label["scoringReason"])
    resolution = label.get("revisionResolution") or {}
    if resolution.get("reason"):
        reasons.append(resolution["reason"])
    completion = label.get("completionCheck") or {}
    if completion.get("reason"):
        reasons.append(completion["reason"])
    return _dedupe(reasons)


def label_public_view(label):
    """Compact JSON-safe label view without large raw-row payloads."""
    if not isinstance(label, dict):
        return {}
    return _json_safe({
        key: value for key, value in label.items()
        if key not in {"appearanceRow", "rawRow"}
    })


# ---------------------------------------------------------------------------
# Completion normalization (C09 when present; baseline B02 fallback)


def _c16b_normalize_completion(raw):
    if not isinstance(raw, dict):
        return {
            "checked": False,
            "present": False,
            "verifiedFinal": False,
            "blocksScoring": False,
            "eligibleForGrading": True,
            "blockKind": "none",
            "completionState": "absent_legacy",
            "reason": None,
            "legacy": True,
            "legacyAbsent": True,
            "legacyCoverage": False,
            "finalKnownFrom": None,
            "finalSource": None,
            "finalRevision": None,
            "coverageStatus": None,
            "playerCoverage": None,
            "knownAtCutoff": True,
            "futureKnown": False,
            "failedRefetchFallback": None,
            "surfaceRevision": None,
        }
    checked = bool(raw.get("checked"))
    present = bool(raw.get("present"))
    verified = bool(raw.get("verifiedFinal"))
    blocks = bool(raw.get("blocksScoring"))
    reason = raw.get("reason") or raw.get("completionReason")
    legacy = bool(raw.get("legacy") or raw.get("legacyAbsent")
                  or raw.get("legacyCoverage"))
    if not checked and not present:
        legacy = True
    eligible = raw.get("eligibleForGrading")
    block_kind = raw.get("blockKind")
    if block_kind is None:
        if blocks:
            pending = (reason in _PENDING_COMPLETION_REASONS
                       or bool(raw.get("futureKnown"))
                       or bool((raw.get("playerCoverage") or {}).get("available") is False
                               and reason == "verified_final_missing_player_status"))
            block_kind = "pending" if pending else "unavailable"
        elif checked and present and not verified and not legacy:
            block_kind = "unavailable"
            blocks = True
            if reason is None:
                coverage_status = str(raw.get("coverageStatus") or "").lower()
                if "stale" in coverage_status:
                    reason = "verified_final_stale"
                elif "incomplete" in coverage_status:
                    reason = "verified_final_incomplete"
                elif "failed" in coverage_status:
                    reason = "verified_final_failed"
                else:
                    reason = "verified_final_unverified"
        else:
            block_kind = "none"
    if eligible is None:
        eligible = block_kind == "none" or legacy
    completion_state = raw.get("completionState")
    if completion_state is None:
        if block_kind == "pending":
            completion_state = ("pending_player_coverage"
                                if reason == "verified_final_missing_player_status"
                                else "pending_completion")
        elif block_kind == "unavailable":
            completion_state = "unavailable"
        elif legacy:
            completion_state = "absent_legacy"
        elif verified:
            completion_state = "complete"
        else:
            completion_state = "unverified"
    return {
        "checked": checked,
        "present": present,
        "verifiedFinal": verified,
        "blocksScoring": bool(blocks),
        "eligibleForGrading": bool(eligible and block_kind == "none"),
        "blockKind": block_kind,
        "completionState": completion_state,
        "reason": reason,
        "legacy": legacy,
        "legacyAbsent": bool(raw.get("legacyAbsent") or (not checked and not present)),
        "legacyCoverage": bool(raw.get("legacyCoverage")),
        "finalKnownFrom": raw.get("finalKnownFrom"),
        "finalSource": raw.get("finalSource"),
        "finalRevision": raw.get("finalRevision"),
        "coverageStatus": raw.get("coverageStatus"),
        "playerCoverage": copy.deepcopy(raw.get("playerCoverage")),
        "knownAtCutoff": bool(raw.get("knownAtCutoff", True)),
        "futureKnown": bool(raw.get("futureKnown", False)),
        "failedRefetchFallback": copy.deepcopy(raw.get("failedRefetchFallback")),
        "surfaceRevision": copy.deepcopy(raw.get("surfaceRevision")),
    }


def _completion_check(db, game_id, player_id, cutoff):
    if db is None:
        return _c16b_normalize_completion(None)
    fn = getattr(final_resolution, "completion_check_at", None)
    try:
        if fn is not None:
            return _c16b_normalize_completion(fn(db, str(game_id), str(player_id), cutoff))
    except Exception:
        pass
    try:
        raw = final_resolution.final_completion_at(
            db, str(game_id), str(player_id), cutoff)
        return _c16b_normalize_completion(raw)
    except Exception as error:  # pragma: no cover - defensive
        return _c16b_normalize_completion({
            "checked": False, "present": False,
            "reason": f"COMPLETION_CHECK_ERROR:{type(error).__name__}",
        })


# ---------------------------------------------------------------------------
# Shared label construction


def _normalized_box_evidence(classification):
    if not isinstance(classification, dict):
        return copy.deepcopy(_EMPTY_BOX_EVIDENCE)
    raw = classification.get("countEvidence")
    if not isinstance(raw, dict):
        return copy.deepcopy(_EMPTY_BOX_EVIDENCE)
    return {
        "presentFields": list(raw.get("presentFields") or []),
        "normalizedCounts": dict(raw.get("normalizedCounts") or {}),
        "rawCounts": copy.deepcopy(raw.get("rawCounts") or {}),
        "missingFields": list(raw.get("missingFields") or []),
        "invalidFields": list(raw.get("invalidFields") or []),
        "requiredFields": list(raw.get("requiredFields") or []),
    }


def _scoring_provenance_labels(scoring_provenance):
    labels = []
    if isinstance(scoring_provenance, dict):
        source = str(scoring_provenance.get("source") or "")
        if "fallback" in source or "approximation" in source:
            labels.append("PREDECLARED_FALLBACK_SCORING_WEIGHTS")
        if scoring_provenance.get("strictPointInTime") is False:
            labels.append("NON_STRICT_ORIGIN_SCORING_PROVENANCE")
        for item in scoring_provenance.get("approximationLabels") or []:
            if item:
                labels.append(str(item))
    elif isinstance(scoring_provenance, str) and scoring_provenance:
        if "fallback" in scoring_provenance or "approximation" in scoring_provenance:
            labels.append("PREDECLARED_FALLBACK_SCORING_WEIGHTS")
    return labels


def _build_label(*, cutoff_meta, game_id, player_id, target_date, origin,
                 scoring_weights, scoring_provenance, model_version,
                 source_mode, classification, evidence, completion, resolution,
                 availability, scoring_version_hint=None,
                 block_reason=None, block_kind=None, mismatch=None,
                 approximation_labels=None):
    classification = classification if isinstance(classification, dict) else None
    evidence = evidence if isinstance(evidence, dict) else None
    completion = completion if isinstance(completion, dict) else _c16b_normalize_completion(None)
    resolution = resolution if isinstance(resolution, dict) else {}
    availability = availability if isinstance(availability, dict) else {}
    availability_quality = availability.get("quality")
    available_from = availability.get("knownFrom")
    known_until = availability.get("knownUntil")
    availability_authoritative = bool(availability.get("authoritative"))
    revision_id = (availability.get("revisionId")
                   or resolution.get("selectedRevisionId"))
    body_sha256 = (availability.get("bodySha256")
                   or resolution.get("selectedRevisionHash"))
    source = (availability.get("source")
              or resolution.get("selectedRevisionSource"))
    label = {
        "labelContractVersion": CONTRACT_VERSION,
        "targetLabelContractVersion": TARGET_LABEL_VERSION,
        "labelSourceKind": source_mode,
        "caseId": None,
        "gameId": str(game_id) if game_id is not None else None,
        "playerId": str(player_id) if player_id is not None else None,
        "targetDate": str(target_date)[:10] if target_date is not None else None,
        "predictionOrigin": origin,
        "modelVersion": model_version,
        "scoringVersion": scoring_version_hint,
        "gradingCutoff": cutoff_meta.get("value"),
        "gradingCutoffBoundary": cutoff_meta.get("boundary"),
        "gradingCutoffDateOnly": bool(cutoff_meta.get("dateOnly")),
        "gradingCutoffSemantics": cutoff_meta.get("semantics"),
        "gradingCutoffSource": cutoff_meta.get("source"),
        "gradingCutoffAuthoritative": bool(
            cutoff_meta.get("authoritativeCutoff")),
        "labelAvailableAt": available_from,
        "labelKnownUntil": known_until,
        "labelRevisionId": revision_id,
        "labelRevisionHash": body_sha256,
        "labelRevisionSource": source,
        "availabilityQuality": availability_quality,
        "availabilityAuthoritative": availability_authoritative,
        "labelStatus": LABEL_UNAVAILABLE,
        "labelEligibility": "unavailable",
        "labelAuthority": "unavailable",
        "authoritative": False,
        "diagnosticOnly": True,
        "provisional": False,
        "pending": False,
        "excludedNonappearance": False,
        "labelValue": None,
        "authoritativeFpts": None,
        "provisionalFpts": None,
        "computedFpts": None,
        "diagnosticFpts": None,
        "resultState": None,
        "gradeAvailability": None,
        "gradeStatus": None,
        "scoringEvidenceStatus": None,
        "scoringReason": None,
        "reasons": [],
        "evidence": None,
        "evidenceFingerprint": None,
        "evidenceKey": None,
        "boxCountEvidence": copy.deepcopy(_EMPTY_BOX_EVIDENCE),
        "minutes": None,
        "minutesEvidence": None,
        "verifiedMinutes": None,
        "minutesAuthority": None,
        "verifiedPlayed": False,
        "verifiedDnp": False,
        "playedVerified": False,
        "disciplineRequired": False,
        "disciplineVerified": None,
        "requiredInputs": [],
        "missingInputs": [],
        "invalidInputs": [],
        "postedTotalEvidence": None,
        "completionCheck": copy.deepcopy(completion),
        "completionState": completion.get("completionState"),
        "revisionResolution": copy.deepcopy(resolution),
        "approximationLabels": [],
        "outcomeIdentity": {
            "gameId": str(game_id) if game_id is not None else None,
            "playerId": str(player_id) if player_id is not None else None,
            "targetDate": (str(target_date)[:10]
                           if target_date is not None else None),
            "revisionId": revision_id,
            "bodySha256": body_sha256,
            "availableAt": available_from,
        },
        "note": None,
    }
    approximations = list(approximation_labels or [])
    approximations.extend(_scoring_provenance_labels(scoring_provenance))
    if availability_quality == "legacy_blank":
        approximations.append("LEGACY_BLANK_REVISION_AVAILABILITY")
    if availability_quality == "explicit_row_context":
        approximations.append("EXPLICIT_ROW_CONTEXT_WITHOUT_REVISION_HISTORY")
    if completion.get("legacy"):
        approximations.append("LEGACY_FINAL_COMPLETION_ABSENCE")
    resolution_block = resolution.get("blockKind")
    resolution_reason = resolution.get("reason")

    if classification is not None:
        summary = evidence or grading_evidence.evidence_summary(classification)
        config = ((classification.get("scoring") or {}).get("config") or {})
        label.update({
            "resultState": summary.get("resultState"),
            "gradeAvailability": summary.get("gradeAvailability"),
            "gradeStatus": summary.get("gradeStatus"),
            "scoringEvidenceStatus": summary.get("scoringEvidenceStatus"),
            "scoringReason": summary.get("scoringReason"),
            "reasons": list(summary.get("reasons") or []),
            "evidence": copy.deepcopy(summary),
            "evidenceFingerprint": summary.get("evidenceFingerprint"),
            "evidenceKey": summary.get("evidenceKey"),
            "boxCountEvidence": _normalized_box_evidence(classification),
            "minutes": summary.get("minutes"),
            "minutesEvidence": summary.get("minutesEvidence"),
            "verifiedPlayed": bool(summary.get("verifiedPlayed")),
            "verifiedDnp": bool(summary.get("verifiedDnp")),
            "disciplineRequired": bool(summary.get("disciplineRequired")),
            "disciplineVerified": summary.get("disciplineVerified"),
            "requiredInputs": list(summary.get("requiredInputs") or []),
            "missingInputs": list(summary.get("missingInputs") or []),
            "invalidInputs": list(summary.get("invalidInputs") or []),
            "postedTotalEvidence": copy.deepcopy(
                summary.get("postedTotalEvidence")),
            "authoritativeFpts": summary.get("authoritativeFpts"),
            "provisionalFpts": summary.get("provisionalFpts"),
            "computedFpts": summary.get("computedFpts"),
        })
        if config.get("scoringVersion") is not None:
            label["scoringVersion"] = config.get("scoringVersion")
    elif isinstance(evidence, dict):
        label["evidence"] = copy.deepcopy(evidence)

    # Resolution-level blocks (future/expired/corrupt/missing).
    if resolution_block or resolution.get("status") in {
            "missing_final", "future_unknown", "expired_unavailable",
            "corrupt_unavailable", "legacy_blank_not_eligible"}:
        status = resolution.get("status")
        reason = resolution_reason or block_reason
        if status == "future_unknown":
            label.update({
                "labelStatus": LABEL_UNAVAILABLE,
                "labelEligibility": "future_after_grading_cutoff",
                "labelAuthority": "unavailable_future",
                "pending": False,
                "diagnosticOnly": True,
                "reasons": _dedupe(["LABEL_KNOWN_AFTER_GRADING_CUTOFF",
                                    reason]),
                "scoringReason": reason or "LABEL_KNOWN_AFTER_GRADING_CUTOFF",
                "note": ("Actual outcome revision was not known by the declared "
                         "grading cutoff; no label was backdated."),
            })
        elif status == "expired_unavailable":
            label.update({
                "labelStatus": LABEL_UNAVAILABLE,
                "labelEligibility": "unavailable_expired_revision",
                "labelAuthority": "unavailable_expired",
                "pending": False,
                "diagnosticOnly": True,
                "reasons": _dedupe(["LABEL_REVISION_EXPIRED_UNAVAILABLE",
                                    reason]),
                "scoringReason": reason or "LABEL_REVISION_EXPIRED_UNAVAILABLE",
                "note": "No eligible outcome revision remains at the grading cutoff.",
            })
        elif status == "corrupt_unavailable":
            label.update({
                "labelStatus": LABEL_UNAVAILABLE,
                "labelEligibility": "unavailable_corrupt_contradictory",
                "labelAuthority": "unavailable_corrupt",
                "pending": False,
                "diagnosticOnly": True,
                "reasons": _dedupe([reason or "FINAL_BODY_DECODE_FAILED"]),
                "scoringReason": reason or "FINAL_BODY_DECODE_FAILED",
            })
        else:
            pending_block = (block_kind == "pending"
                             or status in {"missing_final",
                                           "legacy_blank_not_eligible"})
            label.update({
                "labelStatus": LABEL_PENDING if pending_block else LABEL_UNAVAILABLE,
                "labelEligibility": ("pending_missing_final" if pending_block
                                     else "unavailable_final_coverage"),
                "labelAuthority": "pending" if pending_block else "unavailable",
                "pending": bool(pending_block),
                "diagnosticOnly": True,
                "reasons": _dedupe([reason or ("MISSING_FINAL" if pending_block
                                               else "FINAL_COVERAGE_UNAVAILABLE")]),
                "scoringReason": reason or ("MISSING_FINAL" if pending_block
                                            else "FINAL_COVERAGE_UNAVAILABLE"),
            })
        label["minutes"] = None
        label["minutesEvidence"] = None
        label["verifiedMinutes"] = None
        label["minutesAuthority"] = None
        label["verifiedPlayed"] = False
        label["verifiedDnp"] = False
        label["playedVerified"] = False
        label["approximationLabels"] = _dedupe(approximations)
        return label

    # Completion/mismatch blocks.
    effective_block_kind = block_kind or completion.get("blockKind")
    effective_block_reason = block_reason
    if effective_block_reason is None and isinstance(mismatch, dict):
        effective_block_reason = mismatch.get("reason")
    if effective_block_reason is None:
        effective_block_reason = completion.get("reason")
    if effective_block_kind in {"pending", "unavailable"}:
        pending = effective_block_kind == "pending"
        if mismatch:
            label["mismatch"] = copy.deepcopy(mismatch)
        label.update({
            "labelStatus": LABEL_PENDING if pending else LABEL_UNAVAILABLE,
            "labelEligibility": ("pending_final_completion" if pending
                                 else "unavailable_final_coverage"),
            "labelAuthority": "pending" if pending else "unavailable",
            "pending": bool(pending),
            "diagnosticOnly": True,
            "reasons": _dedupe([effective_block_reason
                                or ("FINAL_COMPLETION_PENDING" if pending
                                    else "FINAL_COMPLETION_UNAVAILABLE")]
                               + label["reasons"]),
            "scoringReason": (effective_block_reason
                              or ("FINAL_COMPLETION_PENDING" if pending
                                  else "FINAL_COMPLETION_UNAVAILABLE")),
            "note": ("Verified final completion blocks grading at the declared "
                     "cutoff; no grade or score was fabricated."),
        })
        label["minutes"] = None
        label["minutesEvidence"] = None
        label["verifiedMinutes"] = None
        label["minutesAuthority"] = None
        label["verifiedPlayed"] = False
        label["verifiedDnp"] = False
        label["playedVerified"] = False
        label["approximationLabels"] = _dedupe(approximations)
        return label

    if classification is None:
        label["approximationLabels"] = _dedupe(approximations)
        return label

    appearance = classification.get("appearance") or {}
    status_mapping = classification.get("status") or {}
    canonical_status = status_mapping.get("canonicalStatus")
    minutes_value = _finite_float(appearance.get("minutes"))
    minutes_evidence = appearance.get("minutesEvidence")
    result_state = classification.get("resultState")
    if (result_state != "corrupt_contradictory"
            and minutes_value is not None
            and minutes_evidence in {"positive", "zero"}
            and canonical_status in {"played", "dnp"}):
        if canonical_status == "played" and minutes_evidence == "positive":
            label["verifiedMinutes"] = float(minutes_value)
            label["minutesAuthority"] = "verified_played_minutes"
        elif canonical_status == "dnp" and minutes_evidence == "zero":
            label["verifiedMinutes"] = 0.0
            label["minutesAuthority"] = "verified_nonappearance_minutes"
    played_verified = bool(
        canonical_status == "played"
        and minutes_evidence == "positive"
        and result_state != "corrupt_contradictory"
    )
    label["playedVerified"] = played_verified

    scoring = classification.get("scoring") or {}
    grade = classification.get("grade") or {}
    scoring_status = scoring.get("status")
    authoritative_played = grading_evidence.is_authoritative_played(classification)
    provisional_played = grading_evidence.is_provisional_played(classification)

    if result_state == "verified_dnp":
        label.update({
            "labelStatus": LABEL_EXCLUDED_NONAPPEARANCE,
            "labelEligibility": "excluded_nonappearance",
            "labelAuthority": "excluded",
            "excludedNonappearance": True,
            "pending": False,
            "diagnosticOnly": False,
            "authoritative": False,
            "provisional": False,
            "labelValue": None,
            "note": "Documented DNP/nonappearance is excluded from scoring labels.",
        })
    elif result_state in {"unknown_incomplete", "missing_final"}:
        reason = (label.get("scoringReason")
                  or (label["reasons"][0] if label["reasons"] else None)
                  or "OUTCOME_PENDING_INCOMPLETE")
        label.update({
            "labelStatus": LABEL_PENDING,
            "labelEligibility": "pending_unknown_incomplete",
            "labelAuthority": "pending",
            "pending": True,
            "diagnosticOnly": True,
            "reasons": _dedupe([reason] + label["reasons"]),
            "scoringReason": reason,
            "note": "Unavailable/partial outcome evidence remains pending.",
        })
    elif result_state == "corrupt_contradictory":
        reason = (label.get("scoringReason")
                  or (label["reasons"][0] if label["reasons"] else None)
                  or "OUTCOME_CORRUPT_CONTRADICTORY")
        label.update({
            "labelStatus": LABEL_UNAVAILABLE,
            "labelEligibility": "unavailable_corrupt_contradictory",
            "labelAuthority": "unavailable_corrupt",
            "pending": False,
            "diagnosticOnly": True,
            "reasons": _dedupe([reason] + label["reasons"]),
            "scoringReason": reason,
        })
        label["playedVerified"] = False
        label["verifiedMinutes"] = None
        label["minutesAuthority"] = None
    elif result_state == "verified_played":
        if provisional_played or scoring_status == "provisional_unverified_discipline":
            approximations.append("PROVISIONAL_UNVERIFIED_DISCIPLINE_SCORING")
            value = (_finite_float(scoring.get("provisionalFpts"))
                     if _finite_float(scoring.get("provisionalFpts")) is not None
                     else _finite_float(scoring.get("computedFpts")))
            label.update({
                "labelStatus": LABEL_PROVISIONAL,
                "labelEligibility": "provisional_diagnostic",
                "labelAuthority": "provisional_diagnostic_only",
                "provisional": True,
                "authoritative": False,
                "diagnosticOnly": True,
                "pending": False,
                "labelValue": None,
                "diagnosticFpts": value,
                "note": ("Verified played outcome but required discipline "
                         "evidence is unverified; kept in the separately "
                         "reported provisional diagnostic set."),
            })
        elif authoritative_played:
            value = _finite_float(scoring.get("authoritativeFpts"))
            if value is None:
                reason = "AUTHORITATIVE_FPTS_UNAVAILABLE"
                label.update({
                    "labelStatus": LABEL_UNAVAILABLE,
                    "labelEligibility": "unavailable_scoring_evidence",
                    "labelAuthority": "unavailable",
                    "diagnosticOnly": True,
                    "reasons": _dedupe([reason] + label["reasons"]),
                    "scoringReason": reason,
                })
            elif availability_authoritative:
                label.update({
                    "labelStatus": LABEL_AUTHORITATIVE,
                    "labelEligibility": "authoritative",
                    "labelAuthority": "authoritative",
                    "authoritative": True,
                    "diagnosticOnly": False,
                    "labelValue": value,
                    "note": ("Verified played outcome with complete scoring "
                             "evidence and recorded revision availability at "
                             "or before the declared grading cutoff."),
                })
            else:
                approximations.append("LEGACY_DIAGNOSTIC_TARGET_LABEL")
                label.update({
                    "labelStatus": LABEL_LEGACY_DIAGNOSTIC,
                    "labelEligibility": "legacy_diagnostic",
                    "labelAuthority": "legacy_diagnostic_only",
                    "authoritative": False,
                    "diagnosticOnly": True,
                    "labelValue": value,
                    "diagnosticFpts": value,
                    "note": ("Released-compatible legacy/diagnostic label: "
                             "revision availability is blank or not recorded; "
                             "never counted as authoritative."),
                })
        else:
            reason = (label.get("scoringReason")
                      or (label["reasons"][0] if label["reasons"] else None)
                      or "SCORING_EVIDENCE_UNAVAILABLE")
            label.update({
                "labelStatus": LABEL_UNAVAILABLE,
                "labelEligibility": "unavailable_scoring_evidence",
                "labelAuthority": "unavailable_scoring",
                "diagnosticOnly": True,
                "reasons": _dedupe([reason] + label["reasons"]),
                "scoringReason": reason,
            })
    else:
        label.update({
            "labelStatus": LABEL_UNAVAILABLE,
            "labelEligibility": "unavailable_no_result_state",
            "labelAuthority": "unavailable",
            "diagnosticOnly": True,
        })
    label["approximationLabels"] = _dedupe(approximations)
    return _json_safe(label)


# ---------------------------------------------------------------------------
# Revision resolution metadata helpers


def _revision_resolution_from_resolver(resolver, game_id, player_id,
                                       cutoff_meta, selected_observation):
    cutoff = _parse_ts(cutoff_meta["value"])
    entries = []
    if resolver is not None:
        try:
            entries = resolver.history(
                revision_store.APPEARANCE, str(game_id), str(player_id))
        except Exception:
            entries = []
    selected_id = selected_observation.get("revisionId")
    selected_hash = selected_observation.get("bodySha256")
    future_ids = []
    superseded_ids = []
    legacy_ids = []
    for entry in entries:
        rid = entry.get("revisionId") or entry.get("bodySha256")
        known = _optional_ts(entry.get("knownFrom"))
        until = _optional_ts(entry.get("knownUntil"))
        is_selected = bool(
            rid is not None and selected_id is not None and str(rid) == str(selected_id)
        ) or bool(
            selected_id is None and selected_hash is not None
            and str(entry.get("bodySha256")) == str(selected_hash))
        if entry.get("legacyBlank") or not entry.get("knownFrom"):
            if not is_selected:
                legacy_ids.append(rid)
        if known is not None and known > cutoff:
            if not is_selected:
                future_ids.append(rid)
        elif until is not None and until <= cutoff:
            if not is_selected:
                superseded_ids.append(rid)
    status = selected_observation.get("resolutionStatus") or selected_observation.get("status")
    reason = selected_observation.get("resolutionReason")
    expired_history = list(selected_observation.get("expiredHistory") or [])
    if status == "available":
        res_status = "resolved"
    elif status == "corrupt":
        res_status = "corrupt_unavailable"
    elif selected_observation.get("futureUnknown") or status == "future_unknown":
        res_status = "future_unknown"
    elif selected_observation.get("expired") or status == "expired":
        res_status = "expired_unavailable"
    else:
        res_status = "missing_final"
    legacy_blank_selected = bool(selected_observation.get("legacyBlank"))
    return {
        "status": res_status,
        "selectedRevisionId": selected_id,
        "selectedRevisionHash": selected_hash,
        "selectedRevisionSource": selected_observation.get("source"),
        "selectionBasis": (
            "recorded_observation" if status == "available"
            and not legacy_blank_selected
            else "legacy_blank_known_from" if status == "available"
            else "none"),
        "candidateCount": len(entries) or (1 if status == "available" else 0),
        "eligibleRevisionIds": ([selected_id] if selected_id is not None else []),
        "excludedFutureRevisionIds": sorted({str(x) for x in future_ids if x is not None}),
        "excludedSupersededRevisionIds": sorted({str(x) for x in superseded_ids if x is not None}),
        "excludedLegacyBlankRevisionIds": sorted({str(x) for x in legacy_ids if x is not None}),
        "diagnosticCandidateRevisionIds": ([selected_id]
                                            if legacy_blank_selected else []),
        "laterCorrectionExcluded": bool(future_ids),
        "preservesEarlierRevision": bool(status == "available" and future_ids),
        "futureBeyondCutoff": res_status == "future_unknown",
        "expiredRevisionUnavailable": res_status == "expired_unavailable",
        "missingFinal": res_status == "missing_final",
        "legacyBlankNotEligible": False,
        "legacyBlankSelected": legacy_blank_selected,
        "expiredRevisionIds": sorted({
            str(entry.get("bodySha256") or entry.get("knownFrom"))
            for entry in expired_history if isinstance(entry, dict)
        }),
        "reason": reason,
        "candidateRevisionCount": len(entries),
    }


def _explicit_revision_resolution(*, revision_id, body_sha256, status,
                                  known_from, known_until, reason=None):
    return {
        "status": status,
        "selectedRevisionId": revision_id,
        "selectedRevisionHash": body_sha256,
        "selectedRevisionSource": "explicit_row",
        "selectionBasis": "recorded_observation" if known_from else "explicit_row_context",
        "candidateCount": 1 if status in {"resolved", "resolved_explicit_row_context"} else 0,
        "eligibleRevisionIds": ([revision_id] if revision_id is not None else []),
        "excludedFutureRevisionIds": [],
        "excludedSupersededRevisionIds": [],
        "excludedLegacyBlankRevisionIds": [],
        "diagnosticCandidateRevisionIds": ([revision_id] if revision_id is not None else []),
        "laterCorrectionExcluded": False,
        "preservesEarlierRevision": False,
        "futureBeyondCutoff": status == "future_unknown",
        "expiredRevisionUnavailable": status == "expired_unavailable",
        "missingFinal": status == "missing_final",
        "legacyBlankNotEligible": False,
        "legacyBlankSelected": False,
        "reason": reason,
        "candidateRevisionCount": 1,
    }


# ---------------------------------------------------------------------------
# Adapter


class ReplayLabelAdapter:
    """Resolve canonical labels for one replay invocation/cutoff."""

    def __init__(self, db=None, *, grading_cutoff=None, source_mode="database",
                 model_version=None, default_scoring=None,
                 prefer_c09=True):
        self.db = db
        self.source_mode = source_mode
        self.model_version = model_version
        self.default_scoring = (dict(default_scoring)
                                if default_scoring is not None else None)
        self.prefer_c09 = bool(prefer_c09)
        self.cutoff = normalize_grading_cutoff(
            grading_cutoff, source_mode=source_mode)
        self._resolver = None
        self._cache = {}
        if db is not None:
            try:
                self._resolver = revision_store.RevisionResolver(
                    db, kinds=(revision_store.APPEARANCE,))
            except Exception:
                self._resolver = None

    @property
    def grading_cutoff(self):
        return self.cutoff["value"]

    def _cache_key(self, *parts):
        return tuple(str(item) for item in parts)

    def label_for_row(self, row, *, game_id=None, player_id=None,
                      target_date=None, scoring_weights=None,
                      scoring_provenance=None, origin=None,
                      known_from=None, known_until=None, source="appearance",
                      revision_id=None, body_sha256=None,
                      source_mode=None, require_recorded_availability=False,
                      approximation_labels=None):
        if not isinstance(row, dict):
            raise ValueError("row must be a mapping")
        game = str(game_id if game_id is not None
                   else row.get("game", row.get("gameId", "")))
        player = str(player_id if player_id is not None
                     else row.get("player", row.get("playerId", "")))
        day = str(target_date if target_date is not None
                  else row.get("date", ""))[:10]
        scoring = ({str(k): float(v) for k, v in scoring_weights.items()}
                   if scoring_weights is not None
                   else (dict(self.default_scoring)
                         if self.default_scoring is not None else None))
        mode = source_mode or self.source_mode or "in_memory_explicit_rows"
        raw_known_from = (known_from if known_from is not None else
                          row.get("_known_from", row.get("known_from",
                                                        row.get("knownFrom"))))
        raw_known_until = (known_until if known_until is not None else
                           row.get("_known_until", row.get("known_until",
                                                           row.get("knownUntil"))))
        if raw_known_from is not None and not str(raw_known_from).strip():
            raw_known_from = None
        if raw_known_until is not None and not str(raw_known_until).strip():
            raw_known_until = None
        try:
            row_digest = revision_store.body_digest(row)
        except Exception:
            row_digest = repr(sorted(row.items()))
        key = self._cache_key(
            "row", mode, game, player, day, self.grading_cutoff,
            self.cutoff.get("dateOnly"), self.cutoff.get("authoritativeCutoff"),
            bool(require_recorded_availability),
            scoring_weights_key(scoring), str(raw_known_from), str(raw_known_until),
            str(source), str(revision_id), str(body_sha256), row_digest)
        if key in self._cache:
            return copy.deepcopy(self._cache[key])
        cutoff_dt = _parse_ts(self.cutoff["value"])
        known_dt = _optional_ts(raw_known_from)
        until_dt = _optional_ts(raw_known_until)
        future = bool(known_dt is not None and known_dt > cutoff_dt)
        expired = bool(until_dt is not None and until_dt <= cutoff_dt)
        if future or expired:
            status = "future_unknown" if future else "expired_unavailable"
            resolution = _explicit_revision_resolution(
                revision_id=revision_id, body_sha256=body_sha256, status=status,
                known_from=raw_known_from, known_until=raw_known_until,
                reason=("LABEL_KNOWN_AFTER_GRADING_CUTOFF" if future
                        else "LABEL_REVISION_EXPIRED_UNAVAILABLE"))
            label = _build_label(
                cutoff_meta=self.cutoff, game_id=game, player_id=player,
                target_date=day, origin=origin, scoring_weights=scoring,
                scoring_provenance=scoring_provenance,
                model_version=self.model_version, source_mode=mode,
                classification=None, evidence=None,
                completion=_c16b_normalize_completion(None), resolution=resolution,
                availability={"quality": ("future_unknown" if future
                                          else "expired_revision"),
                              "knownFrom": raw_known_from,
                              "knownUntil": raw_known_until,
                              "revisionId": revision_id,
                              "bodySha256": body_sha256,
                              "source": source, "authoritative": False},
                approximation_labels=approximation_labels)
            self._cache[key] = copy.deepcopy(label)
            return label
        if raw_known_from is not None:
            availability_quality = "recorded_observation"
            availability_authoritative = bool(
                self.cutoff.get("authoritativeCutoff"))
            known_for_classifier = raw_known_from
        elif require_recorded_availability or mode == "database":
            availability_quality = "legacy_blank"
            availability_authoritative = False
            known_for_classifier = None
        else:
            availability_quality = "explicit_row_context"
            availability_authoritative = True
            known_for_classifier = raw_known_from
        try:
            classification = grading_evidence.classify(
                row, scoring_weights=scoring, source=source,
                known_from=known_for_classifier,
                known_until=raw_known_until)
            evidence = grading_evidence.evidence_summary(classification)
        except Exception as error:  # pragma: no cover - defensive
            classification = None
            evidence = {"resultState": "corrupt_contradictory",
                        "gradeAvailability": "unavailable_corrupt_contradictory",
                        "gradeStatus": "unavailable",
                        "scoringEvidenceStatus": "unavailable_corrupt",
                        "scoringReason": f"CLASSIFICATION_ERROR:{type(error).__name__}",
                        "reasons": [f"CLASSIFICATION_ERROR:{type(error).__name__}"],
                        "authoritativeEligible": False,
                        "provisionalSummaryEligible": False,
                        "verifiedPlayed": False, "verifiedDnp": False,
                        "minutes": None, "minutesEvidence": None}
            require_recorded_availability = True
        resolution_status = ("resolved" if availability_quality in {
            "recorded_observation", "explicit_row_context"} else "resolved_legacy")
        resolution = _explicit_revision_resolution(
            revision_id=revision_id, body_sha256=body_sha256,
            status=resolution_status, known_from=raw_known_from,
            known_until=raw_known_until)
        if availability_quality == "legacy_blank":
            resolution["legacyBlankSelected"] = True
            resolution["selectionBasis"] = "legacy_blank_known_from"
            resolution["diagnosticCandidateRevisionIds"] = (
                [revision_id] if revision_id is not None else [])
        label = _build_label(
            cutoff_meta=self.cutoff, game_id=game, player_id=player,
            target_date=day, origin=origin, scoring_weights=scoring,
            scoring_provenance=scoring_provenance,
            model_version=self.model_version, source_mode=mode,
            classification=classification, evidence=evidence,
            completion=_c16b_normalize_completion(None), resolution=resolution,
            availability={"quality": availability_quality,
                          "knownFrom": raw_known_from,
                          "knownUntil": raw_known_until,
                          "revisionId": revision_id,
                          "bodySha256": body_sha256,
                          "source": source,
                          "authoritative": availability_authoritative},
            approximation_labels=approximation_labels)
        self._cache[key] = copy.deepcopy(label)
        return label

    def label_for_game(self, game_id, player_id, target_date, *,
                       scoring_weights=None, scoring_provenance=None,
                       origin=None, game_ids=None, resolved_game_id=None,
                       schedule_resolution=None, source_mode=None,
                       require_recorded_availability=True,
                       completion_check=None, appearance_resolver=None,
                       approximation_labels=None):
        mode = source_mode or self.source_mode or "database"
        game = str(game_id)
        player = str(player_id)
        day = str(target_date)[:10]
        scoring = ({str(k): float(v) for k, v in scoring_weights.items()}
                   if scoring_weights is not None
                   else (dict(self.default_scoring)
                         if self.default_scoring is not None else None))
        key = self._cache_key(
            "game", mode, game, player, day, self.grading_cutoff,
            self.cutoff.get("dateOnly"), self.cutoff.get("authoritativeCutoff"),
            bool(require_recorded_availability), scoring_weights_key(scoring),
            str(game_ids), str(resolved_game_id))
        if key in self._cache:
            return copy.deepcopy(self._cache[key])
        if self.db is None:
            raise ValueError("label_for_game requires a database connection")
        cutoff_iso = self.cutoff["value"]
        candidates = []
        for value in [*(game_ids or ()), resolved_game_id, game]:
            if value is None:
                continue
            text = str(value)
            if text and text not in candidates:
                candidates.append(text)
        resolver = appearance_resolver or self._resolver
        c09_fn = getattr(final_resolution, "resolve_grading_evidence_at", None)
        if (c09_fn is not None and self.prefer_c09
                and completion_check is None and mode == "database"):
            try:
                c09 = c09_fn(
                    self.db, game_ids=candidates,
                    requested_game_id=game,
                    resolved_game_id=resolved_game_id,
                    player_id=player, as_of=cutoff_iso,
                    scoring_weights=scoring,
                    schedule_resolution=schedule_resolution,
                    appearance_resolver=resolver)
            except TypeError:
                c09 = c09_fn(
                    self.db, game_ids=candidates,
                    requested_game_id=game,
                    resolved_game_id=resolved_game_id,
                    player_id=player, as_of=cutoff_iso,
                    scoring_weights=scoring,
                    schedule_resolution=schedule_resolution)
            except Exception:
                c09 = None
            if c09 is not None:
                label = self._label_from_c09(
                    c09, game=game, player=player, day=day,
                    scoring=scoring, scoring_provenance=scoring_provenance,
                    origin=origin, mode=mode, resolver=resolver,
                    approximation_labels=approximation_labels)
                self._cache[key] = copy.deepcopy(label)
                return label
        observation = final_resolution.resolve_appearance_at(
            self.db, candidates, player, cutoff_iso, resolver=resolver)
        matched_game_id = observation.get("gameId") or candidates[0]
        if completion_check is None:
            completion = _completion_check(
                self.db, matched_game_id, player, cutoff_iso)
        else:
            try:
                raw = completion_check(matched_game_id, player, cutoff_iso)
            except TypeError:
                raw = completion_check(matched_game_id, player)
            completion = _c16b_normalize_completion(raw)
        resolution = _revision_resolution_from_resolver(
            resolver, matched_game_id, player, self.cutoff, observation)
        resolution["requestedGameId"] = game
        resolution["resolvedGameId"] = candidates[0]
        resolution["matchedGameId"] = matched_game_id
        status = observation.get("status")
        if observation.get("futureUnknown"):
            resolution["status"] = "future_unknown"
            resolution["futureBeyondCutoff"] = True
            resolution["reason"] = (observation.get("resolutionReason")
                                    or "first_known_after_as_of")
        elif observation.get("expired"):
            resolution["status"] = "expired_unavailable"
            resolution["expiredRevisionUnavailable"] = True
            resolution["reason"] = (observation.get("resolutionReason")
                                    or "historical_revision_expired")
        elif status == "corrupt":
            resolution["status"] = "corrupt_unavailable"
            resolution["reason"] = (observation.get("resolutionReason")
                                    or observation.get("decodeError")
                                    or "FINAL_BODY_DECODE_FAILED")
        elif status != "available":
            resolution["status"] = "missing_final"
            resolution["missingFinal"] = True
            resolution["reason"] = (observation.get("resolutionReason")
                                    or "no_evidence")
            if observation.get("expiredHistory"):
                resolution["expiredRevisionUnavailable"] = True
        resolution["expiredHistory"] = copy.deepcopy(
            observation.get("expiredHistory") or [])
        legacy_blank = bool(observation.get("legacyBlank"))
        raw_known_from = observation.get("knownFrom")
        if status == "available" and not resolution.get("status") in {
                "future_unknown", "expired_unavailable", "corrupt_unavailable",
                "missing_final"}:
            resolution["status"] = "resolved"
            availability_quality = ("legacy_blank" if legacy_blank
                                    else "recorded_observation")
            availability_authoritative = bool(
                not legacy_blank
                and resolution.get("status") == "resolved"
                and comprehension_availability_ok(raw_known_from, cutoff_iso)
                and self.cutoff.get("authoritativeCutoff")
                and mode == "database")
        else:
            availability_quality = (
                "corrupt" if status == "corrupt"
                else "future_unknown" if resolution.get("status") == "future_unknown"
                else "expired_revision" if resolution.get("status") == "expired_unavailable"
                else "missing")
            availability_authoritative = False
        availability = {
            "quality": availability_quality,
            "knownFrom": raw_known_from,
            "knownUntil": observation.get("knownUntil"),
            "revisionId": observation.get("revisionId"),
            "bodySha256": observation.get("bodySha256"),
            "source": (observation.get("source")
                       or observation.get("resolutionStatus")),
            "authoritative": availability_authoritative,
            "legacyBlank": legacy_blank,
            "backdated": bool(observation.get("backdated")),
            "verified": bool(observation.get("verified")),
            "resolutionStatus": observation.get("resolutionStatus"),
        }
        classification = None
        evidence = None
        mismatch = None
        block_reason = None
        block_kind = None
        if resolution["status"] in {"missing_final", "future_unknown",
                                    "expired_unavailable", "corrupt_unavailable"}:
            pass
        elif completion.get("blockKind") in {"pending", "unavailable"}:
            block_kind = completion["blockKind"]
            block_reason = completion.get("reason")
        else:
            wrapper = None
            if status == "available" and isinstance(observation.get("appearance"), dict):
                actual = copy.deepcopy(observation["appearance"])
                source_value = (actual.get("statusSource")
                                or actual.get("boxSource")
                                or observation.get("source") or "appearance")
                wrapper = {
                    "knownFrom": (None if legacy_blank else raw_known_from),
                    "hash": observation.get("bodySha256"),
                    "date": observation.get("date"),
                    "actual": actual,
                    "invalid": False,
                    "source": source_value,
                    "revisionId": observation.get("revisionId"),
                    "legacyBlank": legacy_blank,
                    "resolutionStatus": observation.get("resolutionStatus"),
                }
            elif status == "corrupt":
                wrapper = {
                    "knownFrom": raw_known_from,
                    "hash": observation.get("bodySha256"),
                    "date": observation.get("date"),
                    "actual": None,
                    "invalid": True,
                    "source": "appearance",
                    "decodeError": observation.get("decodeError"),
                }
            try:
                if wrapper is not None:
                    classification = grading_evidence.classify(
                        wrapper, scoring_weights=scoring,
                        source=wrapper.get("source") or "appearance")
                else:
                    classification = grading_evidence.classify(
                        None, scoring_weights=scoring,
                        source="appearance_revision_store",
                        missing_context={
                            "game": matched_game_id, "player": player,
                            "asOf": cutoff_iso,
                            "resolutionStatus": observation.get("resolutionStatus"),
                            "resolutionReason": observation.get("resolutionReason"),
                            "futureUnknown": observation.get("futureUnknown"),
                            "expired": observation.get("expired"),
                            "appearanceRevisionId": observation.get("revisionId"),
                        })
                evidence = grading_evidence.evidence_summary(classification)
            except Exception as error:  # pragma: no cover - defensive
                evidence = {
                    "resultState": "corrupt_contradictory",
                    "gradeAvailability": "unavailable_corrupt_contradictory",
                    "gradeStatus": "unavailable",
                    "scoringEvidenceStatus": "unavailable_corrupt",
                    "scoringReason": f"CLASSIFICATION_ERROR:{type(error).__name__}",
                    "reasons": [f"CLASSIFICATION_ERROR:{type(error).__name__}"],
                    "authoritativeEligible": False,
                    "provisionalSummaryEligible": False,
                    "verifiedPlayed": False, "verifiedDnp": False,
                    "minutes": None, "minutesEvidence": None,
                }
                classification = None
            # Coverage/appearance mismatch semantics for legacy coverage rows.
            if (completion.get("checked") and completion.get("present")
                    and not completion.get("legacy") and classification is not None):
                appearance_known = _optional_ts(raw_known_from)
                final_known = _optional_ts(completion.get("finalKnownFrom"))
                if (appearance_known is not None and final_known is not None
                        and appearance_known > final_known):
                    mismatch = {
                        "reason": "coverage_appearance_revision_mismatch",
                        "appearanceKnownFrom": raw_known_from,
                        "finalKnownFrom": completion.get("finalKnownFrom"),
                    }
                else:
                    player_cov = completion.get("playerCoverage")
                    cov_status = None
                    if isinstance(player_cov, dict):
                        cov_status = (player_cov.get("status")
                                      or player_cov.get("resultState"))
                    result_state = evidence.get("resultState")
                    if cov_status is not None and result_state is not None:
                        canonical = result_evidence.map_source_status(
                            cov_status, source="final_coverage").get("canonicalStatus")
                        cov_status = canonical or str(cov_status).strip().lower()
                        if result_state == "verified_played" and cov_status != "played":
                            mismatch = {
                                "reason": "coverage_appearance_status_mismatch",
                                "coverageStatus": cov_status,
                                "appearanceResultState": result_state,
                            }
                        elif result_state == "verified_dnp" and cov_status != "dnp":
                            mismatch = {
                                "reason": "coverage_appearance_status_mismatch",
                                "coverageStatus": cov_status,
                                "appearanceResultState": result_state,
                            }
                if mismatch is not None:
                    block_kind = "pending"
                    block_reason = mismatch["reason"]
            if (classification is None and resolution["status"] == "resolved"
                    and status != "available"):
                # No appearance row and no explicit completion block: keep
                # missing final pending rather than fabricate a grade.
                block_kind = "pending"
                block_reason = "MISSING_FINAL"
        label = _build_label(
            cutoff_meta=self.cutoff, game_id=matched_game_id or game,
            player_id=player, target_date=(
                observation.get("date") or day),
            origin=origin, scoring_weights=scoring,
            scoring_provenance=scoring_provenance,
            model_version=self.model_version, source_mode=mode,
            classification=classification, evidence=evidence,
            completion=completion, resolution=resolution,
            availability=availability, block_reason=block_reason,
            block_kind=block_kind, mismatch=mismatch,
            approximation_labels=approximation_labels)
        label["requestedGameId"] = game
        label["matchedGameId"] = matched_game_id
        self._cache[key] = copy.deepcopy(label)
        return label

    def _label_from_c09(self, result, *, game, player, day, scoring,
                        scoring_provenance, origin, mode, resolver,
                        approximation_labels=None):
        matched_game_id = result.get("matchedGameId") or game
        appearance = result.get("appearance") or {}
        observation = {
            "status": appearance.get("status"),
            "gameId": matched_game_id,
            "appearance": appearance.get("record"),
            "decodeError": (result.get("evidence") or {}).get("decodeError"),
            "resolutionStatus": appearance.get("resolutionStatus"),
            "resolutionReason": appearance.get("resolutionReason"),
            "knownFrom": appearance.get("knownFrom"),
            "knownUntil": appearance.get("knownUntil"),
            "revisionId": appearance.get("revisionId"),
            "bodySha256": appearance.get("bodySha256"),
            "date": appearance.get("date"),
            "source": appearance.get("source"),
            "verified": appearance.get("verified"),
            "legacyBlank": appearance.get("legacyBlank"),
            "backdated": appearance.get("backdated"),
            "current": appearance.get("current"),
            "futureUnknown": appearance.get("futureUnknown"),
            "expired": appearance.get("expired"),
            "expiredHistory": appearance.get("expiredHistory") or [],
        }
        resolution = _revision_resolution_from_resolver(
            resolver, matched_game_id, player, self.cutoff, observation)
        resolution["requestedGameId"] = game
        resolution["resolvedGameId"] = result.get("resolvedGameId") or game
        resolution["matchedGameId"] = matched_game_id
        resolution["status"] = (
            "future_unknown" if appearance.get("futureUnknown")
            else "expired_unavailable" if appearance.get("expired")
            else "corrupt_unavailable" if appearance.get("status") == "corrupt"
            else "missing_final" if appearance.get("status") not in {"available", "corrupt"}
            and not result.get("gradingAllowed")
            else "resolved")
        if resolution["status"] == "future_unknown":
            resolution["futureBeyondCutoff"] = True
        if resolution["status"] == "expired_unavailable":
            resolution["expiredRevisionUnavailable"] = True
        if resolution["status"] == "missing_final":
            resolution["missingFinal"] = True
        resolution["reason"] = result.get("reason") or appearance.get("resolutionReason")
        completion_raw = {
            "checked": bool(result.get("verifiedCompletion") is not None
                            or (not result.get("legacyAbsent") and result.get("completionState") not in {None, "absent_legacy"})),
            "present": result.get("completionState") not in {None, "absent_legacy"},
            "verifiedFinal": result.get("completionState") in {
                "complete", "complete_failed_refetch_fallback", "complete_legacy"},
            "blocksScoring": bool(result.get("blockKind") in {"pending", "unavailable"}),
            "eligibleForGrading": bool(result.get("gradingAllowed")),
            "blockKind": result.get("blockKind"),
            "completionState": result.get("completionState"),
            "reason": result.get("reason"),
            "legacy": bool(result.get("legacy") or result.get("legacyAbsent")
                           or result.get("legacyCoverage")),
            "legacyAbsent": result.get("legacyAbsent"),
            "legacyCoverage": result.get("legacyCoverage"),
            "finalKnownFrom": (result.get("verifiedCompletion") or {}).get("finalKnownFrom"),
            "finalSource": (result.get("verifiedCompletion") or {}).get("finalSource"),
            "finalRevision": result.get("finalRevision"),
            "coverageStatus": (result.get("verifiedCompletion") or {}).get("coverageStatus"),
            "playerCoverage": (result.get("verifiedCompletion") or {}).get("playerCoverage"),
            "knownAtCutoff": (result.get("verifiedCompletion") or {}).get("knownAtCutoff", True),
            "futureKnown": (result.get("verifiedCompletion") or {}).get("futureKnown", False),
            "failedRefetchFallback": result.get("failedRefetchFallback"),
            "surfaceRevision": result.get("surfaceRevision"),
        }
        completion = _c16b_normalize_completion(completion_raw)
        legacy_blank = bool(appearance.get("legacyBlank"))
        known_from = None if legacy_blank else appearance.get("knownFrom")
        availability_authoritative = bool(
            appearance.get("status") == "available"
            and not legacy_blank
            and self.cutoff.get("authoritativeCutoff")
            and mode == "database"
            and comprehension_availability_ok(
                appearance.get("knownFrom"), self.cutoff["value"]))
        availability = {
            "quality": ("legacy_blank" if legacy_blank
                        else "recorded_observation" if appearance.get("status") == "available"
                        else "corrupt" if appearance.get("status") == "corrupt"
                        else "future_unknown" if appearance.get("futureUnknown")
                        else "expired_revision" if appearance.get("expired")
                        else "missing"),
            "knownFrom": appearance.get("knownFrom"),
            "knownUntil": appearance.get("knownUntil"),
            "revisionId": appearance.get("revisionId"),
            "bodySha256": appearance.get("bodySha256"),
            "source": appearance.get("source"),
            "authoritative": availability_authoritative,
            "legacyBlank": legacy_blank,
        }
        classification = result.get("classification")
        evidence = result.get("evidence")
        block_reason = result.get("reason")
        block_kind = result.get("blockKind") if not result.get("gradingAllowed") else None
        mismatch = result.get("mismatch")
        label = _build_label(
            cutoff_meta=self.cutoff, game_id=matched_game_id or game,
            player_id=player, target_date=day, origin=origin,
            scoring_weights=scoring, scoring_provenance=scoring_provenance,
            model_version=self.model_version, source_mode=mode,
            classification=classification, evidence=evidence,
            completion=completion, resolution=resolution,
            availability=availability, block_reason=block_reason,
            block_kind=block_kind, mismatch=mismatch,
            approximation_labels=approximation_labels)
        label["requestedGameId"] = game
        label["matchedGameId"] = matched_game_id
        return label


def comprehension_availability_ok(known_from, cutoff):
    """False only when an explicit availability is later than the cutoff."""
    known = _optional_ts(known_from)
    if known is None:
        return False
    return known <= _parse_ts(cutoff)


def scoring_weights_key(scoring):
    if not isinstance(scoring, dict):
        return ""
    return ";".join(f"{key}={float(value)!r}" for key, value in sorted(scoring.items()))


# ---------------------------------------------------------------------------
# Outcome enumeration / resolution helper shared by replay entry points


def appearance_keys(db, *, start=None, end=None):
    """Stable distinct (date, game, player) keys from appearance stores."""
    keys = set()
    queries = [
        "SELECT game,player,date FROM appearances",
        "SELECT game,player,date FROM appearance_revisions",
        "SELECT game,subject,date FROM source_revision_meta "
        "WHERE kind='appearance'",
        "SELECT game,subject,date FROM source_revision_expirations "
        "WHERE kind='appearance'",
    ]
    for query in queries:
        try:
            rows = db.execute(query).fetchall()
        except (sqlite3.Error, AttributeError):
            rows = []
        for game, player, date_text in rows:
            day = str(date_text or "")[:10]
            if not day or not game or player is None:
                continue
            if start is not None and day < str(start)[:10]:
                continue
            if end is not None and day > str(end)[:10]:
                continue
            keys.add((day, str(game), str(player)))
    return sorted(keys, key=lambda item: (item[0], item[1], item[2]))


def label_counts(labels):
    """Count label statuses/eligibility/reasons for provenance/readiness."""
    status_counts = {status: 0 for status in LABEL_STATUSES}
    eligibility_counts = defaultdict(int)
    result_state_counts = defaultdict(int)
    availability_counts = defaultdict(int)
    reason_counts = defaultdict(int)
    scoring_versions = defaultdict(int)
    totals = {
        "total": 0,
        "authoritative": 0,
        "provisional": 0,
        "legacyDiagnostic": 0,
        "pending": 0,
        "excludedNonappearance": 0,
        "unavailable": 0,
        "futureAfterCutoff": 0,
        "expiredRevisionUnavailable": 0,
        "afterCutoffCorrectionExcluded": 0,
        "preservesEarlierRevision": 0,
        "legacyBlank": 0,
        "completionBlocked": 0,
        "playedVerified": 0,
        "verifiedMinutes": 0,
        "playedMinutesUnavailable": 0,
        "boxCountsNormalized": 0,
    }
    for label in labels:
        if not isinstance(label, dict):
            continue
        totals["total"] += 1
        status = label.get("labelStatus") or LABEL_UNAVAILABLE
        status_counts[status] = status_counts.get(status, 0) + 1
        eligibility = label.get("labelEligibility") or "unavailable"
        eligibility_counts[eligibility] += 1
        result_state_counts[label.get("resultState") or "none"] += 1
        availability_counts[label.get("availabilityQuality") or "none"] += 1
        for reason in missing_label_reasons(label):
            reason_counts[reason] += 1
        version = label.get("scoringVersion")
        if version is not None:
            scoring_versions[str(version)] += 1
        if is_authoritative_label(label):
            totals["authoritative"] += 1
        if status == LABEL_PROVISIONAL:
            totals["provisional"] += 1
        if status == LABEL_LEGACY_DIAGNOSTIC:
            totals["legacyDiagnostic"] += 1
        if status == LABEL_PENDING:
            totals["pending"] += 1
        if status == LABEL_EXCLUDED_NONAPPEARANCE:
            totals["excludedNonappearance"] += 1
        if status == LABEL_UNAVAILABLE:
            totals["unavailable"] += 1
        if eligibility == "future_after_grading_cutoff":
            totals["futureAfterCutoff"] += 1
        if eligibility == "unavailable_expired_revision":
            totals["expiredRevisionUnavailable"] += 1
        resolution = label.get("revisionResolution") or {}
        if resolution.get("laterCorrectionExcluded"):
            totals["afterCutoffCorrectionExcluded"] += 1
        if resolution.get("preservesEarlierRevision"):
            totals["preservesEarlierRevision"] += 1
        if label.get("availabilityQuality") == "legacy_blank":
            totals["legacyBlank"] += 1
        if label.get("labelEligibility") == "pending_final_completion":
            totals["completionBlocked"] += 1
        if label.get("playedVerified"):
            totals["playedVerified"] += 1
            if verified_minutes(label) is not None:
                totals["verifiedMinutes"] += 1
            else:
                totals["playedMinutesUnavailable"] += 1
        box = label.get("boxCountEvidence") or {}
        if box.get("normalizedCounts"):
            totals["boxCountsNormalized"] += 1
    return {
        "contractVersion": CONTRACT_VERSION,
        "statusCounts": dict(sorted(status_counts.items())),
        "eligibilityCounts": dict(sorted(eligibility_counts.items())),
        "resultStateCounts": dict(sorted(result_state_counts.items())),
        "availabilityQualityCounts": dict(sorted(availability_counts.items())),
        "missingReasonCounts": dict(sorted(reason_counts.items())),
        "scoringVersionCounts": dict(sorted(scoring_versions.items())),
        **totals,
    }


def merge_label_counts(target, addition):
    """Merge two ``label_counts`` dictionaries deterministically."""
    result = copy.deepcopy(target or {})
    for key, value in (addition or {}).items():
        if key in {"statusCounts", "eligibilityCounts", "resultStateCounts",
                   "availabilityQualityCounts", "missingReasonCounts",
                   "scoringVersionCounts"}:
            merged = dict(result.get(key) or {})
            for item_key, item_value in (value or {}).items():
                merged[item_key] = merged.get(item_key, 0) + int(item_value)
            result[key] = dict(sorted(merged.items()))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            result[key] = result.get(key, 0) + value
        elif value is not None:
            result[key] = value
    result.setdefault("contractVersion", CONTRACT_VERSION)
    return result


def outcome_exclusion_counts(labels):
    counts = defaultdict(int)
    for label in labels:
        if not isinstance(label, dict) or label.get("playedVerified"):
            continue
        status = label.get("labelStatus")
        eligibility = label.get("labelEligibility")
        if status == LABEL_EXCLUDED_NONAPPEARANCE:
            counts["DOCUMENTED_DNP_NONAPPEARANCE"] += 1
        elif status == LABEL_PENDING:
            counts["PENDING_OUTCOME_" + str(label.get("resultState") or "unknown").upper()] += 1
        elif eligibility == "future_after_grading_cutoff":
            counts["FUTURE_AFTER_GRADING_CUTOFF"] += 1
        elif eligibility == "unavailable_expired_revision":
            counts["EXPIRED_REVISION_UNAVAILABLE"] += 1
        elif eligibility == "unavailable_corrupt_contradictory":
            counts["CORRUPT_CONTRADICTORY"] += 1
        else:
            counts["UNAVAILABLE_" + str(eligibility or "unknown"
                                        ).upper()] += 1
    return dict(sorted(counts.items()))


def resolve_target_labels(db, *, start, end, evidence_for, adapter,
                          require_recorded_availability=True,
                          origin_for_day=None):
    """Resolve every appearance key in a replay block at the adapter cutoff.

    Returns the played-label target row mapping plus labels and counts.  The
    caller must still resolve origin-known team/opportunity identity separately;
    this helper only attaches legitimate outcome labels for retrospective
    grading/diagnostic membership.
    """
    origin_fn = origin_for_day or replay_origin.origin_for_day
    start_text = str(start)[:10]
    end_text = str(end)[:10]
    by_player = defaultdict(list)
    labels_by_key = {}
    labels = []
    target_keys = []
    outcome_counts = defaultdict(int)
    keys = appearance_keys(db, start=start_text, end=end_text)
    evidence_cache = {}

    def _evidence(day):
        if day not in evidence_cache:
            evidence_cache[day] = evidence_for(day) or {}
        return evidence_cache[day]

    for day, game, pid in keys:
        evidence = _evidence(day)
        scoring = evidence.get("scoring")
        if not scoring and adapter.default_scoring:
            scoring = adapter.default_scoring
        scoring = {str(k): float(v) for k, v in (scoring or {}).items()}
        origin = origin_fn(day)
        label = adapter.label_for_game(
            game, pid, day, scoring_weights=scoring,
            scoring_provenance=evidence.get("scoringProvenance"),
            origin=origin, source_mode="database",
            require_recorded_availability=require_recorded_availability)
        label["caseId"] = replay_origin.case_id(origin, day, pid, game)
        label["origin"] = origin
        labels_by_key[(day, game, pid)] = label
        labels.append(label)
        if label.get("playedVerified"):
            row = {
                "date": day, "game": game, "player": pid,
                "min": label.get("verifiedMinutes"),
            }
            by_player[pid].append(row)
            target_keys.append((day, game, pid))
        else:
            reason = label.get("labelEligibility") or label.get("labelStatus")
            outcome_counts[str(reason)] += 1
    for rows in by_player.values():
        rows.sort(key=lambda r: (str(r["date"]), str(r["game"])))
    counts = label_counts(labels)
    counts["outcomeExclusions"] = dict(sorted(outcome_counts.items()))
    counts["appearanceKeys"] = len(keys)
    counts["playedTargetKeys"] = len(target_keys)
    return {
        "keys": keys,
        "labels": labels,
        "labelsByKey": labels_by_key,
        "byPlayer": dict(by_player),
        "targetKeys": target_keys,
        "counts": counts,
        "evidenceCache": evidence_cache,
    }

# ---------------------------------------------------------------------------
# C16a form/weekly replay target-label adapter surface (preserved; unified)
# ---------------------------------------------------------------------------

REPLAY_TARGET_CONTRACT_VERSION = "c16-replay-target-label-1"
TARGET_LABEL_RECORD_VERSION = "c16-replay-target-label-record-1"

LABEL_AUTHORITATIVE = "authoritative"
LABEL_PROVISIONAL = "provisional"
LABEL_LEGACY_DIAGNOSTIC = "legacy_diagnostic"
LABEL_PENDING = "pending"
LABEL_EXCLUDED_NONAPPEARANCE = "excluded_nonappearance"
LABEL_UNAVAILABLE = "unavailable"
LABEL_STATUSES = (
    LABEL_AUTHORITATIVE,
    LABEL_PROVISIONAL,
    LABEL_LEGACY_DIAGNOSTIC,
    LABEL_PENDING,
    LABEL_EXCLUDED_NONAPPEARANCE,
    LABEL_UNAVAILABLE,
)

ELIGIBILITY_AUTHORITATIVE = "authoritative"
ELIGIBILITY_PROVISIONAL = "provisional_diagnostic"
ELIGIBILITY_LEGACY = "legacy_diagnostic"
ELIGIBILITY_FIXTURE = "fixture_diagnostic_only"
ELIGIBILITY_PENDING_FINAL = "pending_missing_final"
ELIGIBILITY_PENDING_COMPLETION = "pending_final_completion"
ELIGIBILITY_PENDING_INCOMPLETE = "pending_unknown_incomplete"
ELIGIBILITY_PENDING_OTHER = "pending_other"
ELIGIBILITY_EXCLUDED = "excluded_nonappearance"
ELIGIBILITY_FUTURE = "future_after_grade_cutoff"
ELIGIBILITY_EXPIRED = "unavailable_expired_revision"
ELIGIBILITY_CORRUPT = "unavailable_corrupt_contradictory"
ELIGIBILITY_UNAVAILABLE = "unavailable_scoring_evidence"
ELIGIBILITY_COMPLETION_UNAVAILABLE = "unavailable_final_completion"

_FIXTURE_TRUE_KEYS = (
    "contractFixtureOnly", "contractFixture", "contractFixtureMarker",
    "fixtureContract", "contractFixtureValidation", "contractFixtureInput",
    "syntheticOnly", "synthetic", "syntheticFixture", "syntheticFixtureOnly",
    "fixtureOnly", "isFixture", "fixtureMarked", "fixtureMarker",
    "notRealEvidence", "nonRealEvidence", "mockOnly", "stubNonProduction",
)
_FIXTURE_TOKENS = ("synthetic", "fixture", "contract_fixture", "mock", "stub")


def _finite(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_ts_c16a(value, *, end_of_day=False):
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    if isinstance(value, date):
        day = value
        if end_of_day:
            return datetime.combine(day, time(23, 59, 59, 999999),
                                    tzinfo=timezone.utc)
        return datetime.combine(day, time(0, 0, 0), tzinfo=timezone.utc)
    text = str(value).strip()
    if not text:
        return None
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        day = date.fromisoformat(text)
        if end_of_day:
            return datetime.combine(day, time(23, 59, 59, 999999),
                                    tzinfo=timezone.utc)
        return datetime.combine(day, time(0, 0, 0), tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _iso(value):
    parsed = _parse_ts_c16a(value)
    return parsed.isoformat() if parsed is not None else None


def _date_text(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)[:10] or None


def normalize_grade_cutoff(value, *, default=None):
    """Normalize a declared grading/fit cutoff.

    Exact UTC timestamps are authoritative cutoffs.  Date-only or unspecified
    cutoffs remain conservative end-of-day boundaries (or the provided
    default) and are marked non-authoritative for target-label authority.
    """
    raw = value if value is not None else default
    if raw is None:
        return {
            "value": None,
            "boundary": None,
            "effective": None,
            "dateOnly": False,
            "semantics": "unspecified_grade_cutoff",
            "authoritativeCutoff": False,
            "source": "unspecified",
            "approximationLabels": ["UNSPECIFIED_GRADE_CUTOFF"],
        }
    date_only = False
    if isinstance(raw, datetime):
        text = raw.isoformat()
    elif isinstance(raw, date):
        date_only = True
        text = raw.isoformat()
    else:
        text = str(raw).strip()
        if not text:
            return normalize_grade_cutoff(None)
        date_only = (len(text) == 10 and text[4] == "-" and text[7] == "-")
    if date_only:
        day = date.fromisoformat(text[:10])
        end = datetime.combine(day, time(23, 59, 59, 999999),
                               tzinfo=timezone.utc)
        boundary = datetime.combine(day + timedelta(days=1), time(0, 0, 0),
                                    tzinfo=timezone.utc)
        return {
            "value": end.isoformat(),
            "boundary": boundary.isoformat(),
            "effective": end.isoformat(),
            "dateOnly": True,
            "semantics": "conservative_end_of_day_inclusive_date_only_cutoff",
            "authoritativeCutoff": False,
            "source": "date_only",
            "approximationLabels": ["LEGACY_DATE_ONLY_GRADE_CUTOFF"],
        }
    parsed = _parse_ts_c16a(text)
    return {
        "value": parsed.isoformat(),
        "boundary": parsed.isoformat(),
        "effective": parsed.isoformat(),
        "dateOnly": False,
        "semantics": "exact_utc_timestamp_inclusive_cutoff",
        "authoritativeCutoff": True,
        "source": "exact_timestamp",
        "approximationLabels": [],
    }


def scoring_weights_sha256(weights):
    normalized = {}
    for key, value in (weights or {}).items():
        number = _finite(value)
        normalized[str(key)] = number if number is not None else value
    text = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _scoring_version(weights, explicit=None):
    if explicit:
        return str(explicit)
    try:
        from . import model
        return model.scoring_version(weights or {})
    except Exception:  # noqa: BLE001 - identity best effort
        return None


def _fixture_marker(obj):
    if not isinstance(obj, dict):
        return None
    for key in _FIXTURE_TRUE_KEYS:
        if obj.get(key) is True:
            return key
    kind = obj.get("evidenceKind")
    if isinstance(kind, str):
        token = kind.strip().lower()
        if any(item in token for item in _FIXTURE_TOKENS):
            return "evidenceKind:" + token
    declared = obj.get("declaredEvidenceKind")
    if isinstance(declared, str):
        token = declared.strip().lower()
        if any(item in token for item in _FIXTURE_TOKENS):
            return "declaredEvidenceKind:" + token
    return None


def is_fixture_marked(obj, *, _depth=0):
    """Conservatively detect explicit non-real/fixture markers.

    Only explicit true fixture flags or fixture-labelled evidence kinds count;
    false booleans and ordinary narrative text never mark evidence.
    """
    if _depth > 3:
        return None
    marker = _fixture_marker(obj)
    if marker:
        return marker
    if isinstance(obj, dict):
        for key in ("provenance", "sourceProvenance", "meta", "configuration",
                    "schedule", "origin", "targetLabel"):
            value = obj.get(key)
            if isinstance(value, (dict, list)):
                found = is_fixture_marked(value, _depth=_depth + 1)
                if found:
                    return found
    elif isinstance(obj, list):
        for item in obj[:20]:
            if isinstance(item, (dict, list)):
                found = is_fixture_marked(item, _depth=_depth + 1)
                if found:
                    return found
    return None


def _fixture_evidence_kind(marker):
    if not marker:
        return "unspecified"
    if "contract" in marker.lower():
        return "contract_fixture"
    return "diagnostic_fixture"


# ---------------------------------------------------------------------------
# Completion normalization (C09 fallback when the full C09 helper is not
# merged yet, and delegation when it is present)


def _legacy_absent_completion(game_id, player_id, as_of):
    return {
        "contractVersion": "c09-final-completion-grading-1",
        "asOf": _iso(as_of),
        "gameId": None if game_id is None else str(game_id),
        "playerId": None if player_id is None else str(player_id),
        "checked": False,
        "present": False,
        "verifiedFinal": False,
        "blocksScoring": False,
        "eligibleForGrading": True,
        "blockKind": "none",
        "completionState": "absent_legacy",
        "reason": None,
        "completionReason": None,
        "legacy": False,
        "legacyAbsent": True,
        "legacyCoverage": True,
        "coverageTablePresent": False,
        "finalKnownFrom": None,
        "finalObservedAt": None,
        "finalSource": None,
        "finalRevision": None,
        "coverageStatus": None,
        "playerCoverage": None,
        "stateRevision": None,
        "coverageRevision": None,
        "availabilityFrom": None,
        "availabilityKnown": False,
        "availabilityBasis": None,
        "knownAtCutoff": False,
        "futureKnown": False,
        "failedRefetchFallback": None,
        "surfaceRevision": {},
    }


def _table_exists(db, name):
    try:
        return bool(db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (str(name),)).fetchone())
    except sqlite3.Error:
        return False


def _table_has_rows(db, name):
    if not _table_exists(db, name):
        return False
    try:
        return bool(db.execute(f"SELECT 1 FROM {name} LIMIT 1").fetchone())
    except sqlite3.Error:
        return True


def _normalize_baseline_completion(raw, *, game_id, player_id, as_of):
    """Map B02 ``final_completion_at`` to the C09 compact consumer shape."""
    raw = dict(raw or {})
    checked = bool(raw.get("checked"))
    present = bool(raw.get("present"))
    verified = bool(raw.get("verifiedFinal"))
    blocks = bool(raw.get("blocksScoring"))
    legacy = bool(raw.get("legacy"))
    future = bool(raw.get("futureKnown"))
    coverage_status = str(raw.get("coverageStatus") or "").lower()
    legacy_absent = (not checked and not present)
    if (not legacy_absent and future and present and not verified and not blocks):
        legacy_absent = True
    if legacy_absent:
        state, block_kind, reason = "absent_legacy", "none", None
        eligible = True
    elif blocks:
        reason_raw = raw.get("reason") or raw.get("completionReason")
        if reason_raw == "verified_completion_not_yet_observed" or not checked:
            state = "pending_completion"
        elif reason_raw == "verified_final_missing_player_status":
            state = "pending_player_coverage"
        else:
            state = "pending_other"
        block_kind, reason, eligible = "pending", reason_raw, False
    elif verified:
        state = "complete_legacy" if legacy else "complete"
        block_kind, reason, eligible = "none", None, True
    elif legacy:
        state, block_kind, reason, eligible = (
            "legacy_unverified", "unavailable",
            "verified_final_legacy_unverified", False)
    elif coverage_status == "stale":
        state, block_kind, reason, eligible = (
            "stale", "unavailable", "verified_final_stale", False)
    elif coverage_status == "failed":
        state, block_kind, reason, eligible = (
            "failed", "unavailable", "verified_final_failed", False)
    elif coverage_status == "incomplete":
        state, block_kind, reason, eligible = (
            "incomplete", "unavailable", "verified_final_incomplete", False)
    elif coverage_status in {"postponed", "cancelled", "canceled", "scheduled",
                             "unknown", "in_progress"}:
        state, block_kind, reason, eligible = (
            "not_final", "unavailable", "verified_final_not_complete", False)
    else:
        state, block_kind, reason, eligible = (
            "unverified", "unavailable", "verified_final_unverified", False)
    return {
        "contractVersion": "c09-final-completion-grading-1",
        "asOf": _iso(as_of),
        "gameId": None if game_id is None else str(game_id),
        "playerId": None if player_id is None else str(player_id),
        "checked": checked,
        "present": present,
        "verifiedFinal": verified,
        "blocksScoring": blocks,
        "eligibleForGrading": eligible,
        "blockKind": block_kind,
        "completionState": state,
        "reason": reason,
        "completionReason": raw.get("completionReason") or raw.get("reason"),
        "legacy": legacy,
        "legacyAbsent": legacy_absent,
        "legacyCoverage": bool(legacy_absent or legacy),
        "coverageTablePresent": bool(checked or present),
        "finalKnownFrom": raw.get("finalKnownFrom"),
        "finalObservedAt": raw.get("finalObservedAt"),
        "finalSource": raw.get("finalSource"),
        "finalRevision": raw.get("finalRevision"),
        "coverageStatus": raw.get("coverageStatus"),
        "playerCoverage": copy.deepcopy(raw.get("playerCoverage")),
        "stateRevision": raw.get("stateRevision"),
        "coverageRevision": raw.get("coverageRevision"),
        "availabilityFrom": raw.get("availabilityFrom"),
        "availabilityKnown": bool(raw.get("availabilityKnown")),
        "availabilityBasis": raw.get("availabilityBasis"),
        "knownAtCutoff": bool(raw.get("knownAtCutoff")),
        "futureKnown": future,
        "failedRefetchFallback": copy.deepcopy(
            raw.get("failedRefetchFallback")),
        "surfaceRevision": {
            "stateRevision": raw.get("stateRevision"),
            "coverageRevision": raw.get("coverageRevision"),
            "finalRevision": raw.get("finalRevision"),
            "availabilityFrom": raw.get("availabilityFrom"),
            "failedAttemptStateRevision": None,
        },
    }


def normalize_completion_check(raw, *, game_id=None, player_id=None, as_of=None):
    if not isinstance(raw, dict):
        return _legacy_absent_completion(game_id, player_id, as_of)
    if not {"eligibleForGrading", "blockKind", "completionState"} & set(raw):
        return _normalize_baseline_completion(
            raw, game_id=game_id, player_id=player_id, as_of=as_of)
    result = copy.deepcopy(raw)
    if "completionState" not in result:
        result["completionState"] = (
            "complete" if result.get("eligibleForGrading", True)
            else "pending_other")
    state_value = str(result.get("completionState") or "")
    if "eligibleForGrading" not in result:
        if "blockKind" in result:
            result["eligibleForGrading"] = bool(
                result.get("blockKind") == "none")
        elif state_value in {
                "complete", "complete_legacy",
                "complete_failed_refetch_fallback", "absent_legacy"}:
            result["eligibleForGrading"] = True
        else:
            result["eligibleForGrading"] = False
    if "blockKind" not in result:
        if result["eligibleForGrading"]:
            result["blockKind"] = "none"
        elif state_value.startswith("pending"):
            result["blockKind"] = "pending"
        else:
            result["blockKind"] = "unavailable"
    result.setdefault("gameId", None if game_id is None else str(game_id))
    result.setdefault("playerId", None if player_id is None else str(player_id))
    result.setdefault("asOf", _iso(as_of))
    result.setdefault("reason", None)
    result.setdefault("blocksScoring", not bool(result["eligibleForGrading"]))
    result.setdefault("legacyAbsent", False)
    result.setdefault("legacyCoverage", bool(result.get("legacy")))
    result.setdefault("surfaceRevision", {})
    return result


class CompletionLookup:
    """Reusable read-only completion lookup with an empty-coverage fast path."""

    def __init__(self, db=None):
        self.db = db
        self._legacy_empty = None
        if db is not None and not hasattr(final_resolution, "completion_check_at"):
            self._legacy_empty = not (
                _table_has_rows(db, "final_game_coverage")
                or _table_has_rows(db, "final_game_coverage_revisions"))

    def __call__(self, game_id, player_id, as_of, *, allow_failed_refetch_fallback=True):
        cutoff_iso = _iso(as_of)
        if self.db is None:
            return _legacy_absent_completion(game_id, player_id, as_of)
        if hasattr(final_resolution, "completion_check_at"):
            try:
                return normalize_completion_check(
                    final_resolution.completion_check_at(
                        self.db, str(game_id), str(player_id), cutoff_iso,
                        allow_failed_refetch_fallback=allow_failed_refetch_fallback),
                    game_id=game_id, player_id=player_id, as_of=as_of)
            except TypeError:
                return normalize_completion_check(
                    final_resolution.completion_check_at(
                        self.db, str(game_id), str(player_id), cutoff_iso),
                    game_id=game_id, player_id=player_id, as_of=as_of)
        if self._legacy_empty:
            return _legacy_absent_completion(game_id, player_id, as_of)
        raw = final_resolution.final_completion_at(
            self.db, str(game_id), str(player_id), cutoff_iso)
        return _normalize_baseline_completion(
            raw, game_id=game_id, player_id=player_id, as_of=as_of)


def _call_completion_hook(hook, game_id, player_id, cutoff_value):
    if hook is None:
        return None
    if isinstance(hook, dict):
        return normalize_completion_check(
            hook, game_id=game_id, player_id=player_id, as_of=cutoff_value)
    if not callable(hook):
        return None
    for args in ((game_id, player_id, cutoff_value),
                 (str(game_id), str(player_id), cutoff_value),
                 (game_id, player_id)):
        try:
            return normalize_completion_check(
                hook(*args), game_id=game_id, player_id=player_id,
                as_of=cutoff_value)
        except TypeError:
            continue
    return None


# ---------------------------------------------------------------------------
# Label construction


def _row_known_from(row, explicit_known_from=None, explicit_known_until=None):
    for value in (explicit_known_from,
                  (row or {}).get("_known_from"),
                  (row or {}).get("known_from"),
                  (row or {}).get("knownFrom")):
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    explicit = explicit_known_from
    if explicit is not None:
        return str(explicit).strip()
    return ""


def _row_known_until(row, explicit_known_until=None):
    for value in (explicit_known_until,
                  (row or {}).get("_known_until"),
                  (row or {}).get("known_until"),
                  (row or {}).get("knownUntil")):
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return ""


def _per_stat_outcome(classification, *, revision):
    counts = (classification or {}).get("countEvidence") or {}
    normalized = counts.get("normalizedCounts") or {}
    appearance = (classification or {}).get("appearance") or {}
    minutes = _finite((appearance.get("minutes") if isinstance(appearance, dict)
                       else None))
    minutes_evidence = (appearance.get("minutesEvidence")
                        if isinstance(appearance, dict) else None)
    invalid = list(counts.get("invalidFields") or [])
    result = {
        "version": "c16-replay-per-stat-outcome-1",
        "revisionId": revision.get("revisionId"),
        "revisionHash": revision.get("bodySha256"),
        "knownFrom": revision.get("knownFrom"),
        "countsValid": not invalid,
        "invalidFields": invalid,
        "missingRequiredFields": list(counts.get("missingFields") or []),
        "stats": {},
    }
    if minutes is not None and minutes_evidence not in {"invalid", "missing"}:
        result["stats"]["min"] = {"value": minutes, "valid": True,
                                  "evidence": minutes_evidence or "seen"}
    for field, value in normalized.items():
        result["stats"][field] = {"value": int(value), "valid": True,
                                  "evidence": "canonical_count_line"}
    result["availableStats"] = sorted(result["stats"])
    return result


def _compact_outcome_identity(case_id, game_id, player_id, target_date,
                              scoring_version, revision, classification):
    revision_id = revision.get("revisionId")
    revision_hash = revision.get("bodySha256")
    evidence_key = (classification or {}).get("evidenceKey")
    payload = {
        "caseId": case_id,
        "gameId": game_id,
        "playerId": player_id,
        "targetDate": target_date,
        "scoringVersion": scoring_version,
        "revisionId": revision_id,
        "revisionHash": revision_hash,
        "evidenceKey": evidence_key,
        "resultState": (classification or {}).get("resultState"),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    outcome_id = "out:" + hashlib.sha256(encoded.encode()).hexdigest()[:24]
    return payload, outcome_id


def _base_label(*, case_id, game_id, player_id, target_date,
                prediction_origin, scoring_weights, scoring_version,
                model_version, cutoff_info, opportunity=None):
    weights = {str(k): float(v) for k, v in (scoring_weights or {}).items()}
    return {
        "labelContractVersion": REPLAY_TARGET_CONTRACT_VERSION,
        "schemaVersion": TARGET_LABEL_RECORD_VERSION,
        "caseId": case_id,
        "gameId": None if game_id is None else str(game_id),
        "playerId": None if player_id is None else str(player_id),
        "targetDate": _date_text(target_date),
        "predictionOrigin": _iso(prediction_origin),
        "scoringVersion": scoring_version,
        "scoringWeights": weights,
        "scoringWeightsSha256": scoring_weights_sha256(weights),
        "modelVersion": model_version,
        "gradeCutoff": cutoff_info.get("value"),
        "gradeCutoffBoundary": cutoff_info.get("boundary"),
        "gradeCutoffDateOnly": bool(cutoff_info.get("dateOnly")),
        "gradeCutoffSemantics": cutoff_info.get("semantics"),
        "gradeCutoffAuthoritative": bool(cutoff_info.get("authoritativeCutoff")),
        "fitInformationCutoff": cutoff_info.get("value"),
        "fitInformationCutoffBoundary": cutoff_info.get("boundary"),
        "fitInformationCutoffDateOnly": bool(cutoff_info.get("dateOnly")),
        "fitInformationCutoffSemantics": cutoff_info.get("semantics"),
        "fitInformationCutoffAuthoritative": bool(
            cutoff_info.get("authoritativeCutoff")),
        "labelAvailableAt": None,
        "outcomeKnownAt": None,
        "labelKnownUntil": None,
        "labelRevisionId": None,
        "labelRevisionHash": None,
        "labelRevisionSource": None,
        "labelStatus": LABEL_UNAVAILABLE,
        "labelEligibility": ELIGIBILITY_UNAVAILABLE,
        "labelAuthority": "unavailable",
        "authoritative": False,
        "diagnosticOnly": True,
        "provisional": False,
        "pending": False,
        "excludedNonappearance": False,
        "authoritativeFpts": None,
        "provisionalFpts": None,
        "computedFpts": None,
        "labelValue": None,
        "diagnosticValue": None,
        "resultState": None,
        "gradeAvailability": None,
        "gradeStatus": None,
        "scoringEvidenceStatus": None,
        "scoringReason": None,
        "reason": None,
        "reasons": [],
        "evidenceFingerprint": None,
        "evidenceKey": None,
        "evidence": None,
        "boxCountEvidence": None,
        "perStat": None,
        "minutes": None,
        "minutesEvidence": None,
        "verifiedPlayed": False,
        "verifiedDnp": False,
        "disciplineRequired": False,
        "disciplineVerified": None,
        "requiredInputs": [],
        "missingInputs": [],
        "invalidInputs": [],
        "postedTotalEvidence": None,
        "completionCheck": None,
        "verifiedCompletion": None,
        "revisionResolution": None,
        "appearance": None,
        "record": None,
        "mismatch": None,
        "approximationLabels": list(
            cutoff_info.get("approximationLabels") or []),
        "outcomeId": None,
        "outcomeKey": None,
        "outcomeIdentity": None,
        "evidenceKind": "unspecified",
        "fixtureMarker": None,
        "opportunitySource": (
            opportunity.get("opportunitySource") if isinstance(opportunity, dict)
            else None),
        "opportunityFixedPregame": bool(
            opportunity.get("fixedPregame") if isinstance(opportunity, dict)
            else False),
        "opportunityAuthoritative": bool(
            opportunity.get("authoritative") if isinstance(opportunity, dict)
            else False),
        "opportunityDiagnosticOnly": bool(
            opportunity.get("diagnosticOnly")
            if isinstance(opportunity, dict) else True),
        "opportunityApproximationLabels": list(
            (opportunity or {}).get("approximationLabels") or []
            if isinstance(opportunity, dict) else []),
    }


def _approximation(label, *codes):
    labels = list(label.get("approximationLabels") or [])
    for code in codes:
        if code and code not in labels:
            labels.append(code)
    label["approximationLabels"] = labels


def _finalize_label(label, *, classification, completion, observation,
                    availability_authoritative, availability_quality,
                    fixture_marker, record_known_from, record_known_until):
    summary = (grading_evidence.evidence_summary(classification)
               if isinstance(classification, dict) else {})
    appearance = observation.get("appearance") or {}
    revision = {
        "revisionId": observation.get("revisionId"),
        "bodySha256": observation.get("bodySha256"),
        "rawBodySha256": observation.get("rawBodySha256"),
        "knownFrom": record_known_from,
        "knownUntil": record_known_until,
        "source": observation.get("source"),
        "resolutionStatus": observation.get("resolutionStatus"),
        "resolutionReason": observation.get("resolutionReason"),
        "legacyBlank": bool(observation.get("legacyBlank")),
        "futureUnknown": bool(observation.get("futureUnknown")),
        "expired": bool(observation.get("expired")),
        "missing": bool(observation.get("missing")),
        "corrupt": observation.get("status") == "corrupt",
        "current": bool(observation.get("current")),
        "verified": bool(observation.get("verified")),
        "backdated": bool(observation.get("backdated")),
        "firstKnownFrom": observation.get("firstKnownFrom"),
    }
    raw_appearance = observation.get("appearance")
    label["appearance"] = revision
    label["record"] = (copy.deepcopy(raw_appearance)
                       if isinstance(raw_appearance, dict) and raw_appearance
                       else None)
    label["labelRevisionId"] = revision["revisionId"]
    label["labelRevisionHash"] = revision["bodySha256"]
    label["labelRevisionSource"] = revision["source"]
    label["labelAvailableAt"] = (
        record_known_from if record_known_from else None)
    label["outcomeKnownAt"] = label["labelAvailableAt"]
    label["labelKnownUntil"] = record_known_until or None
    label["revisionResolution"] = {
        "status": ("resolved" if observation.get("status") == "available"
                   else observation.get("status")),
        "selectedRevisionId": revision["revisionId"],
        "selectedRevisionHash": revision["bodySha256"],
        "selectedRevisionSource": revision["source"],
        "selectionBasis": (availability_quality
                           if availability_quality else
                           observation.get("resolutionStatus")),
        "labelAvailableAt": label["labelAvailableAt"],
        "labelKnownUntil": label["labelKnownUntil"],
        "labelAvailabilityQuality": availability_quality,
        "labelAvailabilityAuthoritative": bool(availability_authoritative),
        "legacyBlank": revision["legacyBlank"],
        "futureBeyondGradeCutoff": revision["futureUnknown"],
        "expiredRevisionUnavailable": revision["expired"],
        "missingFinal": revision["missing"],
        "corrupt": revision["corrupt"],
        "candidateCount": observation.get("candidateCount", 1),
        "eligibleRevisionIds": ([revision["revisionId"]]
                                if revision["revisionId"] else []),
        "excludedFutureRevisionIds": [],
        "excludedSupersededRevisionIds": [],
        "diagnosticCandidateRevisionIds": [],
        "laterCorrectionExcluded": False,
        "preservesEarlierRevision": bool(observation.get("current") is False
                                         and observation.get("status") == "available"),
    }
    label["completionCheck"] = completion
    label["verifiedCompletion"] = copy.deepcopy(
        completion.get("verifiedCompletion") or completion)
    label["evidence"] = summary
    label["resultState"] = summary.get("resultState")
    label["gradeAvailability"] = summary.get("gradeAvailability")
    label["gradeStatus"] = summary.get("gradeStatus")
    label["scoringEvidenceStatus"] = summary.get("scoringEvidenceStatus")
    label["scoringReason"] = summary.get("scoringReason")
    label["reasons"] = list(summary.get("reasons") or [])
    label["evidenceFingerprint"] = summary.get("evidenceFingerprint")
    label["evidenceKey"] = summary.get("evidenceKey")
    label["boxCountEvidence"] = copy.deepcopy(
        (classification or {}).get("countEvidence") or {})
    label["perStat"] = _per_stat_outcome(classification, revision=revision)
    label["minutes"] = summary.get("minutes")
    label["minutesEvidence"] = summary.get("minutesEvidence")
    label["verifiedPlayed"] = bool(summary.get("verifiedPlayed"))
    label["verifiedDnp"] = bool(summary.get("verifiedDnp"))
    label["disciplineRequired"] = bool(summary.get("disciplineRequired"))
    label["disciplineVerified"] = summary.get("disciplineVerified")
    label["requiredInputs"] = list(summary.get("requiredInputs") or [])
    label["missingInputs"] = list(summary.get("missingInputs") or [])
    label["invalidInputs"] = list(summary.get("invalidInputs") or [])
    label["postedTotalEvidence"] = copy.deepcopy(
        summary.get("postedTotalEvidence"))
    label["authoritativeFpts"] = _finite(summary.get("authoritativeFpts"))
    label["provisionalFpts"] = _finite(summary.get("provisionalFpts"))
    label["computedFpts"] = _finite(summary.get("computedFpts"))

    completion_blocked = bool(
        completion and (completion.get("eligibleForGrading") is False
                        or completion.get("blockKind") in {"pending", "unavailable"}))
    block_reason = completion.get("reason") if completion_blocked else None
    mismatch = observation.get("mismatch")
    label["mismatch"] = copy.deepcopy(mismatch)
    if mismatch:
        block_reason = mismatch.get("reason") or block_reason or "coverage_appearance_mismatch"
        completion_blocked = True

    result_state = label.get("resultState")
    scoring_status = label.get("scoringEvidenceStatus")
    if fixture_marker:
        label["evidenceKind"] = _fixture_evidence_kind(fixture_marker)
        label["fixtureMarker"] = fixture_marker
        _approximation(label, "FIXTURE_DIAGNOSTIC_ONLY")

    # Future/expired/missing/corrupt observations never expose a score.
    if observation.get("futureUnknown"):
        label.update({
            "labelStatus": LABEL_UNAVAILABLE,
            "labelEligibility": ELIGIBILITY_FUTURE,
            "labelAuthority": "unavailable_future",
            "reasons": list(dict.fromkeys(["LABEL_KNOWN_AFTER_GRADE_CUTOFF"]
                                          + label["reasons"])),
            "reason": "LABEL_KNOWN_AFTER_GRADE_CUTOFF",
            "scoringReason": "LABEL_KNOWN_AFTER_GRADE_CUTOFF",
            "labelValue": None,
            "diagnosticValue": None,
        })
        _approximation(label, "LABEL_KNOWN_AFTER_GRADE_CUTOFF")
    elif observation.get("expired"):
        label.update({
            "labelStatus": LABEL_UNAVAILABLE,
            "labelEligibility": ELIGIBILITY_EXPIRED,
            "labelAuthority": "unavailable_expired",
            "reasons": list(dict.fromkeys(["LABEL_REVISION_EXPIRED_UNAVAILABLE"]
                                          + label["reasons"])),
            "reason": "LABEL_REVISION_EXPIRED_UNAVAILABLE",
            "scoringReason": "LABEL_REVISION_EXPIRED_UNAVAILABLE",
            "labelValue": None,
            "diagnosticValue": None,
        })
        _approximation(label, "LABEL_REVISION_EXPIRED_UNAVAILABLE")
    elif observation.get("status") == "corrupt":
        label.update({
            "labelStatus": LABEL_UNAVAILABLE,
            "labelEligibility": ELIGIBILITY_CORRUPT,
            "labelAuthority": "unavailable_corrupt",
            "reasons": list(dict.fromkeys(
                [observation.get("decodeError") or "FINAL_BODY_DECODE_FAILED"]
                + label["reasons"])),
            "reason": observation.get("decodeError") or "FINAL_BODY_DECODE_FAILED",
            "scoringReason": observation.get("decodeError") or "FINAL_BODY_DECODE_FAILED",
        })
    elif completion_blocked:
        block_kind = (completion or {}).get("blockKind") or "pending"
        if block_kind == "unavailable":
            status = LABEL_UNAVAILABLE
            eligibility = ELIGIBILITY_COMPLETION_UNAVAILABLE
            authority = "unavailable_completion"
        else:
            status = LABEL_PENDING
            eligibility = ELIGIBILITY_PENDING_COMPLETION
            authority = "pending"
        label.update({
            "labelStatus": status,
            "labelEligibility": eligibility,
            "labelAuthority": authority,
            "pending": status == LABEL_PENDING,
            "reason": block_reason or "FINAL_COMPLETION_PENDING",
            "scoringReason": block_reason or "FINAL_COMPLETION_PENDING",
            "reasons": list(dict.fromkeys(
                [block_reason or "FINAL_COMPLETION_PENDING"] + label["reasons"])),
            "labelValue": None,
            "diagnosticValue": None,
        })
        _approximation(label, "FINAL_COMPLETION_GATE")
    elif observation.get("status") == "missing" and not observation.get("appearance"):
        label.update({
            "labelStatus": LABEL_PENDING,
            "labelEligibility": ELIGIBILITY_PENDING_FINAL,
            "labelAuthority": "pending",
            "pending": True,
            "reason": "MISSING_FINAL",
            "scoringReason": "MISSING_FINAL",
            "reasons": list(dict.fromkeys(["MISSING_FINAL"] + label["reasons"])),
            "labelValue": None,
            "diagnosticValue": None,
        })
    elif result_state == "verified_dnp":
        label.update({
            "labelStatus": LABEL_EXCLUDED_NONAPPEARANCE,
            "labelEligibility": ELIGIBILITY_EXCLUDED,
            "labelAuthority": "excluded",
            "excludedNonappearance": True,
            "pending": False,
            "diagnosticOnly": False,
            "reason": label.get("scoringReason") or "DOCUMENTED_NONAPPEARANCE_STATUS",
        })
    elif result_state in {"unknown_incomplete", "missing_final"}:
        reason = (label.get("scoringReason")
                  or (label["reasons"][0] if label["reasons"] else None)
                  or "OUTCOME_PENDING_INCOMPLETE")
        label.update({
            "labelStatus": LABEL_PENDING,
            "labelEligibility": ELIGIBILITY_PENDING_INCOMPLETE,
            "labelAuthority": "pending",
            "pending": True,
            "reason": reason,
            "reasons": list(dict.fromkeys([reason] + label["reasons"])),
        })
    elif result_state == "corrupt_contradictory":
        reason = (label.get("scoringReason")
                  or (label["reasons"][0] if label["reasons"] else None)
                  or "OUTCOME_CORRUPT_CONTRADICTORY")
        label.update({
            "labelStatus": LABEL_UNAVAILABLE,
            "labelEligibility": ELIGIBILITY_CORRUPT,
            "labelAuthority": "unavailable_corrupt",
            "reason": reason,
            "reasons": list(dict.fromkeys([reason] + label["reasons"])),
        })
    elif result_state == "verified_played":
        if (grading_evidence.is_provisional_played(classification)
                or scoring_status == "provisional_unverified_discipline"):
            _approximation(label, "PROVISIONAL_UNVERIFIED_DISCIPLINE_SCORING")
            value = label["provisionalFpts"]
            label.update({
                "labelStatus": LABEL_PROVISIONAL,
                "labelEligibility": ELIGIBILITY_PROVISIONAL,
                "labelAuthority": "provisional_diagnostic_only",
                "provisional": True,
                "authoritative": False,
                "diagnosticOnly": True,
                "labelValue": None,
                "diagnosticValue": value,
                "reason": (label.get("scoringReason")
                           or "DISCIPLINE_UNVERIFIED_REQUIRED"),
                "reasons": list(dict.fromkeys(
                    [label.get("scoringReason")
                     or "DISCIPLINE_UNVERIFIED_REQUIRED"] + label["reasons"])),
            })
        elif grading_evidence.is_authoritative_played(classification):
            value = _finite(label.get("authoritativeFpts"))
            if value is None:
                label.update({
                    "labelStatus": LABEL_UNAVAILABLE,
                    "labelEligibility": ELIGIBILITY_UNAVAILABLE,
                    "labelAuthority": "unavailable",
                    "reason": "AUTHORITATIVE_FPTS_UNAVAILABLE",
                    "reasons": ["AUTHORITATIVE_FPTS_UNAVAILABLE"],
                })
            elif (availability_authoritative
                  and label["gradeCutoffAuthoritative"]
                  and not fixture_marker):
                label.update({
                    "labelStatus": LABEL_AUTHORITATIVE,
                    "labelEligibility": ELIGIBILITY_AUTHORITATIVE,
                    "labelAuthority": "authoritative",
                    "authoritative": True,
                    "diagnosticOnly": False,
                    "labelValue": value,
                    "diagnosticValue": value,
                })
            else:
                reasons = []
                if fixture_marker:
                    reasons.append("FIXTURE_DIAGNOSTIC_ONLY")
                if not label["gradeCutoffAuthoritative"]:
                    reasons.append("LEGACY_DATE_ONLY_GRADE_CUTOFF")
                if not availability_authoritative:
                    if revision.get("legacyBlank"):
                        reasons.append("LEGACY_BLANK_KNOWN_FROM_DIAGNOSTIC")
                    elif availability_quality == "date_only":
                        reasons.append("DATE_ONLY_LABEL_AVAILABILITY_DIAGNOSTIC")
                    elif availability_quality == "recorded_but_cutoff_not_exact":
                        reasons.append("LEGACY_DATE_ONLY_GRADE_CUTOFF")
                    else:
                        reasons.append("LEGACY_DIAGNOSTIC_TARGET_LABEL")
                _approximation(label, *(reasons or ["LEGACY_DIAGNOSTIC_TARGET_LABEL"]))
                label.update({
                    "labelStatus": (LABEL_LEGACY_DIAGNOSTIC
                                    if not fixture_marker else LABEL_LEGACY_DIAGNOSTIC),
                    "labelEligibility": (ELIGIBILITY_FIXTURE if fixture_marker
                                         else ELIGIBILITY_LEGACY),
                    "labelAuthority": ("fixture_diagnostic_only" if fixture_marker
                                       else "legacy_diagnostic_only"),
                    "authoritative": False,
                    "diagnosticOnly": True,
                    "labelValue": value,
                    "diagnosticValue": value,
                    "note": ("Scoring evidence is complete but label availability "
                             "or cutoff is legacy/date-only; retained only as a "
                             "distinctly labelled diagnostic."),
                })
        else:
            reason = (label.get("scoringReason")
                      or (label["reasons"][0] if label["reasons"] else None)
                      or "SCORING_EVIDENCE_UNAVAILABLE")
            label.update({
                "labelStatus": LABEL_UNAVAILABLE,
                "labelEligibility": ELIGIBILITY_UNAVAILABLE,
                "labelAuthority": "unavailable_scoring",
                "reason": reason,
                "reasons": list(dict.fromkeys([reason] + label["reasons"])),
            })
    else:
        label.update({
            "labelStatus": LABEL_UNAVAILABLE,
            "labelEligibility": ELIGIBILITY_UNAVAILABLE,
            "labelAuthority": "unavailable",
            "reason": label.get("reason") or "UNAVAILABLE_NO_RESULT_STATE",
        })
    if label["labelStatus"] != LABEL_AUTHORITATIVE:
        label["authoritative"] = False
        label["diagnosticOnly"] = not bool(label.get("excludedNonappearance") is False
                                           and label["labelStatus"] == LABEL_EXCLUDED_NONAPPEARANCE)
    identity, outcome_id = _compact_outcome_identity(
        label.get("caseId"), label.get("gameId"), label.get("playerId"),
        label.get("targetDate"), label.get("scoringVersion"), revision,
        classification)
    label["outcomeIdentity"] = identity
    label["outcomeId"] = outcome_id
    label["outcomeKey"] = outcome_id
    label["approximationLabels"] = list(dict.fromkeys(
        item for item in label.get("approximationLabels") or [] if item))
    return label


def _resolve_target_label_c16a(
        *,
        db=None,
        source_row=None,
        game_id=None,
        player_id=None,
        target_date=None,
        prediction_origin=None,
        grade_cutoff=None,
        scoring_weights=None,
        scoring_version=None,
        model_version=None,
        case_id=None,
        requested_game_id=None,
        resolved_game_id=None,
        row_known_from=None,
        row_known_until=None,
        availability=None,
        completion=None,
        completion_check=None,
        completion_lookup=None,
        appearance_resolver=None,
        source=None,
        fixture_markers=None,
        evidence_kind=None,
        opportunity=None,
        schedule_resolution=None,
):
    """Resolve one verified replay target label at the declared cutoff.

    Supply either ``db`` plus ``game_id``/``player_id`` (revision-store
    resolution at ``grade_cutoff``) or an in-memory ``source_row`` carrying
    ``_known_from``/``knownFrom`` metadata.  Never returns an authoritative
    label for provisional scoring, DNP, pending/blocked completion, future or
    expired revisions, corrupt/partial data, fixture-marked inputs or a
    non-exact cutoff.
    """
    cutoff_info = normalize_grade_cutoff(grade_cutoff)
    cutoff_effective = cutoff_info.get("effective")
    cutoff_dt = _parse_ts_c16a(cutoff_effective) if cutoff_effective else None
    weights = {str(key): float(value)
               for key, value in (scoring_weights or {}).items()}
    version_value = _scoring_version(weights, scoring_version)
    if fixture_markers is None:
        fixture_markers = is_fixture_marked(source_row) or is_fixture_marked(
            opportunity) or is_fixture_marked(evidence_kind if isinstance(
                evidence_kind, dict) else None)
    fixture_marker = None if not fixture_markers else str(fixture_markers)

    # --- DB as-of revision path ------------------------------------------
    if db is not None and source_row is None:
        candidates = []
        for value in (resolved_game_id, requested_game_id, game_id):
            if value is not None and str(value) not in candidates:
                candidates.append(str(value))
        if not candidates:
            raise ValueError("game_id is required for DB target-label resolution")
        if player_id is None:
            raise ValueError("player_id is required for DB target-label resolution")
        player_id = str(player_id)
        if hasattr(final_resolution, "resolve_grading_evidence_at"):
            try:
                selection = final_resolution.resolve_grading_evidence_at(
                    db, game_ids=candidates,
                    requested_game_id=requested_game_id or candidates[-1],
                    resolved_game_id=resolved_game_id or candidates[0],
                    player_id=player_id,
                    as_of=cutoff_effective or datetime.now(timezone.utc).isoformat(),
                    scoring_weights=weights,
                    appearance_resolver=appearance_resolver,
                    schedule_resolution=schedule_resolution)
            except TypeError:
                selection = final_resolution.resolve_grading_evidence_at(
                    db, game_ids=candidates,
                    requested_game_id=requested_game_id or candidates[-1],
                    resolved_game_id=resolved_game_id or candidates[0],
                    player_id=player_id,
                    as_of=cutoff_effective or datetime.now(timezone.utc).isoformat(),
                    scoring_weights=weights)
            appearance = selection.get("appearance") or {}
            matched_game = selection.get("matchedGameId") or (
                appearance.get("gameId") or candidates[0])
            completion_base = dict(
                (selection.get("verifiedCompletion") or {})
                or (selection.get("completion") or {})
                or _legacy_absent_completion(
                    matched_game, player_id, cutoff_effective))
            if "gradingAllowed" in selection:
                completion_base["eligibleForGrading"] = bool(
                    selection.get("gradingAllowed"))
            if selection.get("blockKind") is not None:
                completion_base["blockKind"] = selection.get("blockKind")
            if selection.get("reason") is not None:
                completion_base["reason"] = selection.get("reason")
            if selection.get("completionState") is not None:
                completion_base["completionState"] = selection.get(
                    "completionState")
            completion_view = normalize_completion_check(
                completion_base,
                game_id=matched_game, player_id=player_id,
                as_of=cutoff_effective)
            observation = {
                "status": ("corrupt" if appearance.get("corrupt")
                           else ("available"
                                 if appearance.get("present")
                                 or appearance.get("record") is not None
                                 else ("future_unknown" if appearance.get(
                                     "futureUnknown") else
                                       ("expired" if appearance.get("expired")
                                        else "missing")))),
                "gameId": matched_game,
                "appearance": appearance.get("record"),
                "decodeError": (selection.get("evidence") or {}).get("reason"),
                "knownFrom": appearance.get("knownFrom"),
                "knownUntil": appearance.get("knownUntil"),
                "revisionId": appearance.get("revisionId"),
                "bodySha256": appearance.get("bodySha256"),
                "rawBodySha256": appearance.get("rawBodySha256"),
                "date": appearance.get("date"),
                "source": appearance.get("source"),
                "verified": bool(appearance.get("verified")),
                "legacyBlank": bool(appearance.get("legacyBlank")),
                "backdated": bool(appearance.get("backdated")),
                "current": bool(appearance.get("current")),
                "resolutionStatus": appearance.get("resolutionStatus"),
                "resolutionReason": appearance.get("resolutionReason"),
                "futureUnknown": bool(appearance.get("futureUnknown")),
                "expired": bool(appearance.get("expired")),
                "missing": bool(appearance.get("missing")),
                "firstKnownFrom": appearance.get("firstKnownFrom"),
                "mismatch": selection.get("mismatch"),
            }
            classification = selection.get("classification")
            if classification is None:
                if observation["status"] == "available" and isinstance(
                        observation.get("appearance"), dict):
                    classification = grading_evidence.classify(
                        observation["appearance"], scoring_weights=weights,
                        source=source or observation.get("source") or "appearance",
                        known_from=(observation.get("knownFrom")
                                    if not observation.get("legacyBlank") else None),
                        known_until=observation.get("knownUntil"))
                else:
                    missing_context = {
                        "game": matched_game, "player": player_id,
                        "reason": selection.get("reason"),
                        "completionState": selection.get("completionState"),
                    }
                    classification = grading_evidence.classify(
                        None, scoring_weights=weights,
                        source="appearance_revision_store",
                        known_from=observation.get("knownFrom"),
                        known_until=observation.get("knownUntil"),
                        missing_context=missing_context)
            if selection.get("gradingAllowed") is False and (
                    selection.get("blockKind") in {"pending", "unavailable"}):
                # Preserve the explicit completion/mismatch gate over any
                # appearance classification.
                completion_view["eligibleForGrading"] = False
                completion_view["blockKind"] = selection.get("blockKind")
                completion_view["reason"] = selection.get("reason")
                completion_view["completionState"] = selection.get(
                    "completionState") or completion_view.get("completionState")
            if fixture_markers is None:
                fixture_markers = is_fixture_marked(observation.get("appearance"))
            record_known, record_until = _availability_from_observation(
                observation, cutoff_info)
            avail_auth, avail_quality = _availability_authority(
                observation, cutoff_info, record_known, record_until,
                availability)
            return _label_with_observation(
                observation=observation, classification=classification,
                completion=completion_view, cutoff_info=cutoff_info,
                scoring_weights=weights, scoring_version_value=version_value,
                model_version=model_version, case_id=case_id,
                game_id=matched_game, requested_game_id=requested_game_id or game_id or matched_game,
                player_id=player_id, target_date=target_date,
                prediction_origin=prediction_origin,
                availability_authoritative=avail_auth,
                availability_quality=avail_quality,
                record_known_from=record_known, record_known_until=record_until,
                fixture_marker=(str(fixture_markers) if fixture_markers else None),
                opportunity=opportunity, source=source)
        # Baseline-composition path (C09 helper not yet merged).
        observation = final_resolution.resolve_appearance_at(
            db, candidates, player_id,
            cutoff_effective or datetime.now(timezone.utc).isoformat(),
            resolver=appearance_resolver)
        matched_game = observation.get("gameId") or candidates[0]
        lookup = completion_lookup or CompletionLookup(db)
        if callable(completion_check) or isinstance(completion_check, dict):
            completion_view = (_call_completion_hook(
                completion_check, matched_game, player_id,
                cutoff_effective or datetime.now(timezone.utc).isoformat())
                or _legacy_absent_completion(matched_game, player_id,
                                             cutoff_effective))
        else:
            completion_view = lookup(
                matched_game, player_id,
                cutoff_effective or datetime.now(timezone.utc).isoformat())
        if completion is not None:
            completion_view = normalize_completion_check(
                completion, game_id=matched_game, player_id=player_id,
                as_of=cutoff_effective)
        obs_status = observation.get("status")
        record_known, record_until = _availability_from_observation(
            observation, cutoff_info)
        if (obs_status == "available" and isinstance(
                observation.get("appearance"), dict)):
            body = observation["appearance"]
            known_for_classifier = (
                record_known if record_known and not observation.get("legacyBlank")
                else None)
            classification = grading_evidence.classify(
                body, scoring_weights=weights,
                source=source or observation.get("source") or "appearance",
                known_from=known_for_classifier,
                known_until=observation.get("knownUntil"))
        elif obs_status == "corrupt":
            wrapper = {
                "actual": None, "invalid": True,
                "knownFrom": observation.get("knownFrom"),
                "hash": (observation.get("rawBodySha256")
                         or observation.get("bodySha256")),
                "date": observation.get("date"),
                "source": observation.get("source") or "appearance",
                "decodeError": observation.get("decodeError"),
            }
            classification = result_evidence.classify_result(
                wrapper, scoring_weights=weights,
                source=observation.get("source") or "appearance")
            observation["decodeError"] = (
                observation.get("decodeError") or "FINAL_BODY_DECODE_FAILED")
        else:
            missing_context = {
                "game": matched_game, "player": player_id,
                "resolutionStatus": observation.get("resolutionStatus"),
                "resolutionReason": observation.get("resolutionReason"),
                "futureUnknown": observation.get("futureUnknown"),
                "expired": observation.get("expired"),
                "firstKnownFrom": observation.get("firstKnownFrom"),
            }
            classification = grading_evidence.classify(
                None, scoring_weights=weights,
                source="appearance_revision_store",
                known_from=observation.get("knownFrom"),
                known_until=observation.get("knownUntil"),
                missing_context=missing_context)
        if fixture_markers is None:
            fixture_markers = is_fixture_marked(observation.get("appearance"))
        avail_auth, avail_quality = _availability_authority(
            observation, cutoff_info, record_known, record_until, availability)
        return _label_with_observation(
            observation=observation, classification=classification,
            completion=completion_view, cutoff_info=cutoff_info,
            scoring_weights=weights, scoring_version_value=version_value,
            model_version=model_version, case_id=case_id,
            game_id=matched_game,
            requested_game_id=requested_game_id or game_id or matched_game,
            player_id=player_id, target_date=target_date,
            prediction_origin=prediction_origin,
            availability_authoritative=avail_auth,
            availability_quality=avail_quality,
            record_known_from=record_known,
            record_known_until=record_until,
            fixture_marker=(str(fixture_markers) if fixture_markers else None),
            opportunity=opportunity, source=source)

    # --- In-memory source-row path --------------------------------------
    row = source_row
    if player_id is None and isinstance(row, dict):
        player_id = row.get("player")
    if game_id is None and isinstance(row, dict):
        game_id = row.get("game")
    game_id = None if game_id is None else str(game_id)
    player_id = None if player_id is None else str(player_id)
    if target_date is None and isinstance(row, dict):
        target_date = row.get("date")
    if case_id is None and game_id and player_id:
        case_id = (f"target:{_iso(prediction_origin) or ''}|"
                   f"{_date_text(target_date) or ''}|{player_id}|{game_id}")
    obs_future = bool(isinstance(row, dict) and (
        row.get("_futureUnknown") or row.get("futureUnknown")))
    obs_expired = bool(isinstance(row, dict) and (
        row.get("_expired") or row.get("expired")))
    obs_corrupt = bool(isinstance(row, dict) and (
        row.get("_corrupt") or row.get("corrupt")))
    known_from = _row_known_from(row, row_known_from)
    known_until = _row_known_until(row, row_known_until)
    if isinstance(row, dict):
        availability = availability if availability is not None else (
            row.get("_availability") if isinstance(row.get("_availability"), dict)
            else None)
    if availability is None and isinstance(availability, (str,)):
        availability = {"quality": str(availability)}
    availability = availability if isinstance(availability, dict) else {}
    known_dt = _parse_ts_c16a(known_from) if known_from else None
    until_dt = _parse_ts_c16a(known_until) if known_until else None
    if known_dt is not None and cutoff_dt is not None and known_dt > cutoff_dt:
        obs_future = True
    if until_dt is not None and cutoff_dt is not None and cutoff_dt >= until_dt:
        obs_expired = True
    if row is None:
        obs_status = "missing"
        observation = {
            "status": "missing", "gameId": game_id,
            "appearance": None, "decodeError": None,
            "knownFrom": known_from or None, "knownUntil": known_until or None,
            "revisionId": None, "bodySha256": None, "rawBodySha256": None,
            "date": _date_text(target_date), "source": source or "appearance",
            "verified": False, "legacyBlank": not bool(known_from),
            "backdated": False, "current": False,
            "resolutionStatus": ("future_unknown" if obs_future else
                                 ("expired" if obs_expired else "missing")),
            "resolutionReason": ("FIRST_KNOWN_AFTER_CUTOFF" if obs_future else
                                 ("HISTORICAL_REVISION_EXPIRED" if obs_expired
                                  else "NO_EVIDENCE")),
            "futureUnknown": obs_future, "expired": obs_expired,
            "missing": True, "firstKnownFrom": known_from or None,
        }
        classification = grading_evidence.classify(
            None, scoring_weights=weights, source=source or "appearance",
            known_from=known_from or None, known_until=known_until or None,
            missing_context={"game": game_id, "player": player_id,
                             "reason": observation["resolutionReason"]})
    elif obs_corrupt:
        observation = {
            "status": "corrupt", "gameId": game_id,
            "appearance": None, "decodeError": "FINAL_BODY_DECODE_FAILED",
            "knownFrom": known_from or None, "knownUntil": known_until or None,
            "revisionId": (row.get("_revisionId") if isinstance(row, dict)
                           else None),
            "bodySha256": (row.get("_bodySha256") if isinstance(row, dict)
                           else None),
            "rawBodySha256": (row.get("_rawBodySha256") if isinstance(row, dict)
                              else None),
            "date": _date_text(target_date), "source": source or "appearance",
            "verified": False, "legacyBlank": not bool(known_from),
            "backdated": False, "current": False,
            "resolutionStatus": "corrupt",
            "resolutionReason": "FINAL_BODY_DECODE_FAILED",
            "futureUnknown": False, "expired": False, "missing": False,
            "firstKnownFrom": known_from or None,
        }
        classification = result_evidence.classify_result(
            {"actual": None, "invalid": True, "knownFrom": known_from or None,
             "source": source or "appearance"}, scoring_weights=weights,
            source=source or "appearance")
    else:
        revision_id = (row.get("_revisionId") if isinstance(row, dict) else None)
        body_sha = (row.get("_bodySha256") if isinstance(row, dict) else None)
        raw_sha = (row.get("_rawBodySha256") if isinstance(row, dict) else None)
        legacy_blank = bool(isinstance(row, dict) and (
            row.get("_legacyBlank") or not known_from))
        observation = {
            "status": "available", "gameId": game_id,
            "appearance": row,
            "decodeError": None,
            "knownFrom": known_from or None,
            "knownUntil": known_until or None,
            "revisionId": revision_id,
            "bodySha256": body_sha or _record_digest(row),
            "rawBodySha256": raw_sha,
            "date": _date_text(target_date or (row.get("date") if isinstance(row, dict) else None)),
            "source": source or (row.get("statusSource") if isinstance(row, dict)
                                 else None) or (row.get("boxSource") if isinstance(
                                     row, dict) else None) or "appearance",
            "verified": bool(isinstance(row, dict) and row.get("_verified")),
            "legacyBlank": legacy_blank,
            "backdated": False, "current": bool(isinstance(row, dict) and row.get(
                "_current", True)),
            "resolutionStatus": "available", "resolutionReason": None,
            "futureUnknown": obs_future, "expired": obs_expired,
            "missing": False, "firstKnownFrom": known_from or None,
        }
        if obs_future or obs_expired:
            classification = grading_evidence.classify(
                None, scoring_weights=weights, source=observation["source"],
                known_from=known_from or None,
                known_until=known_until or None,
                missing_context={"game": game_id, "player": player_id,
                                 "futureUnknown": obs_future,
                                 "expired": obs_expired})
        else:
            classification = grading_evidence.classify(
                row, scoring_weights=weights, source=observation["source"],
                known_from=(known_from or None),
                known_until=(known_until or None))
    if completion is not None:
        completion_view = normalize_completion_check(
            completion, game_id=game_id, player_id=player_id,
            as_of=cutoff_effective)
    elif isinstance(completion_check, dict):
        completion_view = normalize_completion_check(
            completion_check, game_id=game_id, player_id=player_id,
            as_of=cutoff_effective)
    elif callable(completion_check):
        completion_view = (_call_completion_hook(
            completion_check, game_id, player_id,
            cutoff_effective or datetime.now(timezone.utc).isoformat())
            or _legacy_absent_completion(game_id, player_id, cutoff_effective))
    elif isinstance(row, dict) and isinstance(
            row.get("_completion", row.get("completionCheck")), dict):
        completion_view = normalize_completion_check(
            row.get("_completion", row.get("completionCheck")),
            game_id=game_id, player_id=player_id, as_of=cutoff_effective)
    elif completion_lookup is not None and db is not None:
        completion_view = completion_lookup(
            game_id, player_id,
            cutoff_effective or datetime.now(timezone.utc).isoformat())
    else:
        completion_view = _legacy_absent_completion(
            game_id, player_id, cutoff_effective)
    if case_id is None and game_id and player_id:
        case_id = (f"target:{_iso(prediction_origin) or ''}|"
                   f"{_date_text(target_date) or ''}|{player_id}|{game_id}")
    avail_auth, avail_quality = _availability_authority(
        observation, cutoff_info, known_from, known_until, availability)
    if fixture_markers is None:
        fixture_markers = is_fixture_marked(row) or is_fixture_marked(opportunity)
    return _label_with_observation(
        observation=observation, classification=classification,
        completion=completion_view, cutoff_info=cutoff_info,
        scoring_weights=weights, scoring_version_value=version_value,
        model_version=model_version, case_id=case_id, game_id=game_id,
        requested_game_id=requested_game_id or game_id,
        player_id=player_id, target_date=target_date,
        prediction_origin=prediction_origin,
        availability_authoritative=avail_auth,
        availability_quality=avail_quality,
        record_known_from=known_from, record_known_until=known_until,
        fixture_marker=(str(fixture_markers) if fixture_markers else None),
        opportunity=opportunity, source=source)


def _record_digest(row):
    if not isinstance(row, dict):
        return None
    try:
        payload = json.dumps(row, sort_keys=True, default=str,
                             separators=(",", ":"))
    except (TypeError, ValueError):
        payload = repr(sorted(row.items(), key=lambda item: str(item[0])))
    return hashlib.sha256(payload.encode()).hexdigest()


def _availability_from_observation(observation, cutoff_info):
    known_from = observation.get("knownFrom") or ""
    known_until = observation.get("knownUntil") or ""
    return known_from, known_until


def _availability_authority(observation, cutoff_info, known_from, known_until,
                            availability=None):
    availability = availability if isinstance(availability, dict) else {}
    quality = availability.get("quality") or availability.get("evidenceQuality")
    explicit_auth = availability.get("authoritative")
    if explicit_auth is True and availability.get("availableAt"):
        available_at = _parse_ts_c16a(availability.get("availableAt"))
        cutoff_dt = _parse_ts_c16a(cutoff_info.get("effective"))
        if available_at is not None and cutoff_dt is not None and available_at <= cutoff_dt:
            return True, "recorded_observation"
        return False, "recorded_after_cutoff"
    if observation.get("legacyBlank"):
        return False, "legacy_blank"
    if not known_from:
        return False, (quality or "blank")
    known_dt = _parse_ts_c16a(known_from)
    if known_dt is None:
        return False, "invalid"
    if len(str(known_from).strip()) == 10:
        return False, "date_only"
    cutoff_dt = _parse_ts_c16a(cutoff_info.get("effective"))
    if cutoff_dt is None:
        return False, "unspecified_cutoff"
    if known_dt > cutoff_dt:
        return False, "recorded_after_cutoff"
    if known_until:
        until_dt = _parse_ts_c16a(known_until)
        if until_dt is not None and cutoff_dt >= until_dt:
            return False, "expired_interval"
    if not cutoff_info.get("authoritativeCutoff"):
        return False, "recorded_but_cutoff_not_exact"
    return True, "recorded_observation"


def _label_with_observation(
        *, observation, classification, completion, cutoff_info,
        scoring_weights, scoring_version_value, model_version, case_id,
        game_id, requested_game_id, player_id, target_date, prediction_origin,
        availability_authoritative, availability_quality,
        record_known_from, record_known_until, fixture_marker, opportunity,
        source):
    if case_id is None:
        case_id = (f"target:{_iso(prediction_origin) or ''}|"
                   f"{_date_text(target_date) or ''}|{player_id or ''}|"
                   f"{game_id or ''}")
    label = _base_label(
        case_id=case_id, game_id=game_id, player_id=player_id,
        target_date=target_date, prediction_origin=prediction_origin,
        scoring_weights=scoring_weights,
        scoring_version=scoring_version_value, model_version=model_version,
        cutoff_info=cutoff_info, opportunity=opportunity)
    label["requestedGameId"] = requested_game_id
    # Completion gate: pending/unavailable block even when a row exists.
    blocked = (completion.get("eligibleForGrading") is False
               or completion.get("blockKind") in {"pending", "unavailable"})
    if blocked and observation.get("status") == "available":
        # Keep appearance metadata but force no score through the pending path.
        completion_reason = completion.get("reason") or "FINAL_COMPLETION_PENDING"
        observation = {**observation}
        classification_for_block = grading_evidence.classify(
            None, scoring_weights=scoring_weights, source="final_coverage",
            known_from=record_known_from or None,
            known_until=record_known_until or None,
            missing_context={"reason": completion_reason,
                             "completionState": completion.get("completionState"),
                             "game": game_id, "player": player_id})
        label = _finalize_label(
            label, classification=classification_for_block,
            completion=completion, observation=observation,
            availability_authoritative=availability_authoritative,
            availability_quality=availability_quality,
            fixture_marker=fixture_marker, record_known_from=record_known_from,
            record_known_until=record_known_until)
        label["labelStatus"] = (
            LABEL_UNAVAILABLE if completion.get("blockKind") == "unavailable"
            else LABEL_PENDING)
        label["labelEligibility"] = (
            ELIGIBILITY_COMPLETION_UNAVAILABLE
            if completion.get("blockKind") == "unavailable"
            else ELIGIBILITY_PENDING_COMPLETION)
        label["pending"] = label["labelStatus"] == LABEL_PENDING
        label["authoritative"] = False
        label["diagnosticOnly"] = True
        return label
    return _finalize_label(
        label, classification=classification, completion=completion,
        observation=observation,
        availability_authoritative=availability_authoritative,
        availability_quality=availability_quality,
        fixture_marker=fixture_marker, record_known_from=record_known_from,
        record_known_until=record_known_until)


def score_row_authoritative(row, weights, **kwargs):
    """Return authoritative FPTS for a raw row or ``None``.

    Provisional (unverified discipline), DNP, pending/incomplete, corrupt,
    future/expired, fixture-marked or missing rows never return a value.
    Availability/cutoff authority is handled by :func:`resolve_target_label`.
    """
    classification = grading_evidence.classify(
        row, scoring_weights=weights,
        source=(row.get("statusSource") or row.get("boxSource")
                if isinstance(row, dict) else None) or "appearance")
    if not grading_evidence.is_authoritative_played(classification):
        return None
    value = (classification.get("scoring") or {}).get("authoritativeFpts")
    return _finite(value)


def score_row_diagnostic(row, weights, **kwargs):
    """Classify a raw row without granting authority; retains diagnostic value."""
    label = _resolve_target_label_c16a(
        source_row=row, scoring_weights=weights,
        grade_cutoff=kwargs.get("grade_cutoff"),
        row_known_from=kwargs.get("row_known_from"),
        availability=kwargs.get("availability"),
        completion_check=kwargs.get("completion_check"),
        source=kwargs.get("source"))
    return label


class TargetLabelResolver:
    """Reusable revision-aware label resolver for a DB and declared cutoff."""

    def __init__(self, db, *, scoring_weights, grade_cutoff=None,
                 scoring_version=None, model_version=None,
                 appearance_resolver=None, source="appearance",
                 fixture_markers=None):
        self.db = db
        self.weights = {str(k): float(v) for k, v in (scoring_weights or {}).items()}
        self.cutoff = normalize_grade_cutoff(grade_cutoff)
        self.scoring_version = scoring_version
        self.model_version = model_version
        self.source = source
        self.fixture_markers = fixture_markers
        self._appearance_resolver = appearance_resolver
        if self._appearance_resolver is None and db is not None:
            try:
                from . import revision_store
                self._appearance_resolver = revision_store.RevisionResolver(
                    db, kinds=(revision_store.APPEARANCE,))
            except Exception:  # noqa: BLE001 - minimal schemas fallback
                self._appearance_resolver = None
        self._completion_lookup = CompletionLookup(db)
        self._cache = {}

    def label(self, game_id, player_id, *, requested_game_id=None,
              resolved_game_id=None, target_date=None, prediction_origin=None,
              case_id=None, source_row=None, fixture_markers=None,
              opportunity=None, schedule_resolution=None):
        if source_row is not None:
            return _resolve_target_label_c16a(
                source_row=source_row, game_id=game_id, player_id=player_id,
                target_date=target_date, prediction_origin=prediction_origin,
                grade_cutoff=self.cutoff.get("value"),
                scoring_weights=self.weights,
                scoring_version=self.scoring_version,
                model_version=self.model_version, case_id=case_id,
                fixture_markers=(fixture_markers if fixture_markers is not None
                                 else self.fixture_markers),
                opportunity=opportunity, source=self.source)
        key = (str(game_id), str(player_id), str(requested_game_id or ""),
               str(resolved_game_id or ""))
        if key not in self._cache:
            self._cache[key] = _resolve_target_label_c16a(
                db=self.db, game_id=game_id, player_id=player_id,
                target_date=target_date, prediction_origin=prediction_origin,
                grade_cutoff=self.cutoff.get("value"),
                scoring_weights=self.weights,
                scoring_version=self.scoring_version,
                model_version=self.model_version, case_id=case_id,
                requested_game_id=requested_game_id,
                resolved_game_id=resolved_game_id,
                completion_lookup=self._completion_lookup,
                appearance_resolver=self._appearance_resolver,
                source=self.source,
                fixture_markers=(fixture_markers if fixture_markers is not None
                                 else self.fixture_markers),
                opportunity=opportunity,
                schedule_resolution=schedule_resolution)
        return copy.deepcopy(self._cache[key])

    def clear_cache(self):
        self._cache.clear()

    def __call__(self, *args, **kwargs):
        return self.label(*args, **kwargs)


# ---------------------------------------------------------------------------
# Partitioning / summaries / manifests / opportunities


def partition_labels(labels):
    buckets = {status: [] for status in LABEL_STATUSES}
    items = list(labels or [])
    for item in items:
        if not isinstance(item, dict):
            continue
        status = str(item.get("labelStatus") or LABEL_UNAVAILABLE)
        if status not in buckets:
            buckets[status] = []
        buckets[status].append(item)
    return {
        "contractVersion": REPLAY_TARGET_CONTRACT_VERSION,
        "buckets": buckets,
        "counts": {status: len(buckets[status]) for status in sorted(buckets)},
        "authoritative": list(buckets.get(LABEL_AUTHORITATIVE) or []),
        "diagnostic": (list(buckets.get(LABEL_PROVISIONAL) or [])
                       + list(buckets.get(LABEL_LEGACY_DIAGNOSTIC) or [])),
        "provisional": list(buckets.get(LABEL_PROVISIONAL) or []),
        "legacyDiagnostic": list(buckets.get(LABEL_LEGACY_DIAGNOSTIC) or []),
        "pending": list(buckets.get(LABEL_PENDING) or []),
        "excludedNonappearance": list(
            buckets.get(LABEL_EXCLUDED_NONAPPEARANCE) or []),
        "unavailable": list(buckets.get(LABEL_UNAVAILABLE) or []),
    }


def _values_summary(items):
    values = []
    for item in items:
        value = _finite(item.get("diagnosticValue"))
        if value is None:
            value = _finite(item.get("provisionalFpts"))
        if value is None and item.get("labelStatus") == LABEL_LEGACY_DIAGNOSTIC:
            value = _finite(item.get("labelValue"))
        if value is not None:
            values.append(value)
    if not values:
        return {"count": 0, "valuesAvailable": False}
    return {
        "count": len(values),
        "valuesAvailable": True,
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
        "sampleValues": values[:5],
    }


def summarize_labels(labels, *, include_values=True):
    partitioned = partition_labels(labels)
    items = [item for item in (labels or []) if isinstance(item, dict)]
    status_counts = Counter(str(item.get("labelStatus")) for item in items)
    eligibility_counts = Counter(str(item.get("labelEligibility")) for item in items)
    reason_counts = Counter()
    for item in items:
        for reason in ([item.get("reason")] if item.get("reason") else []) + list(
                item.get("reasons") or []):
            reason_counts[str(reason)] += 1
    value_summary = {}
    if include_values:
        for status in LABEL_STATUSES:
            value_summary[status] = _values_summary(
                partitioned["buckets"].get(status) or [])
    return {
        "contractVersion": REPLAY_TARGET_CONTRACT_VERSION,
        "total": len(items),
        "counts": dict(sorted(status_counts.items())),
        "eligibilityCounts": dict(sorted(eligibility_counts.items())),
        "reasonCounts": dict(sorted(reason_counts.items())),
        "authoritativeCount": status_counts.get(LABEL_AUTHORITATIVE, 0),
        "authoritativeCaseIds": sorted(
            str(item.get("caseId")) for item in partitioned["authoritative"]
            if item.get("caseId") is not None),
        "diagnosticCount": sum(status_counts.get(status, 0) for status in (
            LABEL_PROVISIONAL, LABEL_LEGACY_DIAGNOSTIC)),
        "pendingCount": status_counts.get(LABEL_PENDING, 0),
        "excludedNonappearanceCount": status_counts.get(
            LABEL_EXCLUDED_NONAPPEARANCE, 0),
        "unavailableCount": status_counts.get(LABEL_UNAVAILABLE, 0),
        "diagnosticValues": value_summary,
        "provisionalValues": value_summary.get(LABEL_PROVISIONAL, {}),
        "legacyDiagnosticValues": value_summary.get(LABEL_LEGACY_DIAGNOSTIC, {}),
    }


def compact_label(label):
    if not isinstance(label, dict):
        return None
    keys = (
        "labelContractVersion", "schemaVersion", "caseId", "gameId",
        "playerId", "targetDate", "predictionOrigin", "scoringVersion",
        "modelVersion", "gradeCutoff", "gradeCutoffAuthoritative",
        "labelAvailableAt", "outcomeKnownAt", "labelKnownUntil",
        "labelRevisionId", "labelRevisionHash", "labelRevisionSource",
        "labelStatus", "labelEligibility", "labelAuthority", "authoritative",
        "diagnosticOnly", "provisional", "pending", "excludedNonappearance",
        "authoritativeFpts", "provisionalFpts", "computedFpts", "labelValue",
        "diagnosticValue", "resultState", "gradeAvailability", "gradeStatus",
        "scoringEvidenceStatus", "scoringReason", "reason", "reasons",
        "evidenceKey", "evidenceFingerprint", "verifiedPlayed", "verifiedDnp",
        "minutes", "minutesEvidence", "disciplineRequired",
        "disciplineVerified", "requiredInputs", "missingInputs",
        "invalidInputs", "approximationLabels", "outcomeId", "outcomeKey",
        "outcomeIdentity", "evidenceKind", "fixtureMarker",
        "opportunitySource", "opportunityFixedPregame",
        "opportunityAuthoritative", "opportunityDiagnosticOnly",
        "opportunityApproximationLabels", "requestedGameId",
    )
    compact = {key: copy.deepcopy(label.get(key)) for key in keys if key in label}
    completion = label.get("completionCheck") or {}
    compact["completionState"] = completion.get("completionState")
    compact["completionBlockKind"] = completion.get("blockKind")
    compact["completionEligibleForGrading"] = completion.get("eligibleForGrading")
    compact["completionReason"] = completion.get("reason")
    compact["completionFinalKnownFrom"] = completion.get("finalKnownFrom")
    compact["completionFinalRevision"] = completion.get("finalRevision")
    compact["completionStateRevision"] = completion.get("stateRevision")
    per_stat = label.get("perStat") or {}
    compact["availableStats"] = list(per_stat.get("availableStats") or [])
    return compact


def label_manifest(labels, *, include_labels=False):
    items = [item for item in (labels or []) if isinstance(item, dict)]
    manifest = {
        "contractVersion": REPLAY_TARGET_CONTRACT_VERSION,
        "summary": summarize_labels(items),
        "labels": [compact_label(item) for item in items] if include_labels else [],
        "caseIds": sorted(str(item.get("caseId")) for item in items
                          if item.get("caseId") is not None),
    }
    return manifest


def _latest_stored_timestamp(db, table, column, *, where=None):
    """Return ``(raw_value, invalid_count)`` for a table's newest UTC instant.

    Rows are ordered by the parsed canonical UTC instant through the shared
    ``utc_order`` helper instead of SQL text ordering, so legacy offset
    spellings, ``Z`` aliases, fractional seconds and date-only values compare
    chronologically.  Blank or malformed timestamps are never selected or
    promoted; they are skipped and counted for diagnostics.  Ties on one UTC
    instant use ``utc_order``'s deterministic stored-text ordering and the
    original stored text identity is returned.  Missing tables/columns and
    query errors behave like an empty source.
    """
    query = f"SELECT {column} FROM {table}"
    if where:
        query += " WHERE " + where
    try:
        rows = db.execute(query).fetchall()
    except sqlite3.Error:
        return None, 0
    valid = []
    invalid_count = 0
    for row in rows:
        raw = row[0] if row else None
        if utc_order.parse_instant(raw) is None:
            invalid_count += 1
        else:
            valid.append(raw)
    if not valid:
        return None, invalid_count
    ordered = utc_order.sort_rows_by_timestamp(
        valid, lambda value: value, reverse=True)
    return ordered[0], invalid_count


def default_grade_cutoff(db, schedule=None, *, explicit=None):
    """Deterministic declared grading cutoff from stored evidence vintages.

    Preference: explicit exact cutoff, newest snapshot issuance, newest
    recorded appearance availability, newest appearance revision availability,
    schedule ``knownFrom``, then execution clock (explicitly marked
    non-deterministic/approximate only as last resort).  The selected source
    is returned alongside the normalized cutoff.

    Stored candidates are ordered by parsed canonical UTC instant using the
    shared ``utc_order`` helper, never by raw SQL text ordering.  The original
    stored timestamp identity is preserved in ``rawValue`` while ``value`` is
    the canonical normalized cutoff (date-only values keep their existing
    conservative inclusive end-of-day non-authoritative semantics).  Blank or
    malformed stored timestamps are skipped, never promoted, and counted in
    ``invalidTimestampCounts`` by source; if no valid candidate exists the
    existing execution-clock diagnostic fallback is returned.  Equivalent UTC
    aliases tie deterministically by stored text (descending).
    """
    invalid_counts = {
        "snapshots": 0,
        "appearances": 0,
        "appearance_revisions": 0,
        "schedule": 0,
    }
    if explicit is not None:
        info = normalize_grade_cutoff(explicit)
        info["source"] = "explicit_grade_cutoff"
        info["rawValue"] = (
            explicit.isoformat()
            if isinstance(explicit, (date, datetime)) else explicit)
        info["selectionContractVersion"] = CUTOFF_SELECTION_CONTRACT_VERSION
        info["invalidTimestampCounts"] = invalid_counts
        return info
    value = None
    source = None
    raw_value = None
    if db is not None:
        candidate, invalid = _latest_stored_timestamp(
            db, "snapshots", "issued")
        invalid_counts["snapshots"] = invalid
        if candidate is not None:
            raw_value = str(candidate)
            value = raw_value
            source = "latest_snapshot_issued"
        if value is None:
            candidate, invalid = _latest_stored_timestamp(
                db, "appearances", "known_from", where="known_from<>''")
            invalid_counts["appearances"] = invalid
            if candidate is not None:
                raw_value = str(candidate)
                value = raw_value
                source = "latest_recorded_appearance_known_from"
        if value is None:
            candidate, invalid = _latest_stored_timestamp(
                db, "appearance_revisions", "known_from",
                where="known_from<>''")
            invalid_counts["appearance_revisions"] = invalid
            if candidate is not None:
                raw_value = str(candidate)
                value = raw_value
                source = "latest_appearance_revision_known_from"
    if value is None and isinstance(schedule, dict):
        candidate = schedule.get("knownFrom")
        if not candidate:
            resolution = schedule.get("resolution") or {}
            candidate = (resolution.get("scheduleRevisionKnownFrom")
                         or resolution.get("savedScheduleKnownFrom"))
        if candidate:
            candidate_text = str(candidate)
            if utc_order.parse_instant(candidate_text) is None:
                invalid_counts["schedule"] += 1
            else:
                raw_value = candidate_text
                value = candidate_text
                source = "schedule_known_from"
    if value is None:
        value = datetime.now(timezone.utc).isoformat()
        source = "execution_clock_fallback"
        raw_value = None
    info = normalize_grade_cutoff(value)
    info["source"] = source
    info["rawValue"] = raw_value
    info["selectionContractVersion"] = CUTOFF_SELECTION_CONTRACT_VERSION
    info["invalidTimestampCounts"] = invalid_counts
    return info


def rows_index(final_rows):
    """Index a dict/list of target rows by ``(game, player)``."""
    if isinstance(final_rows, dict):
        indexed = {}
        for key, row in final_rows.items():
            if isinstance(key, tuple) and len(key) == 2:
                indexed[(str(key[0]), str(key[1]))] = row
            elif isinstance(row, dict):
                indexed[(str(row.get("game")), str(row.get("player")))] = row
        return indexed
    indexed = {}
    for row in final_rows or ():
        if isinstance(row, dict):
            indexed[(str(row.get("game")), str(row.get("player")))] = row
    return indexed


def label_lookup_from_rows(rows, *, scoring_weights, grade_cutoff=None,
                           completion_check=None, fixture_markers=None,
                           case_ids=None):
    """Create a row-based label lookup compatible with TargetLabelResolver."""
    index = rows_index(rows)
    cutoff_value = (grade_cutoff.get("value")
                    if isinstance(grade_cutoff, dict)
                    else grade_cutoff)
    default_fixture_markers = fixture_markers
    cache = {}

    def lookup(game_id, player_id, *, target_date=None, prediction_origin=None,
               case_id=None, opportunity=None, requested_game_id=None,
               resolved_game_id=None, schedule_resolution=None,
               fixture_markers=None, **kwargs):
        key = (str(game_id), str(player_id))
        row = index.get(key)
        cache_key = key + (str(case_id or ""), str(prediction_origin or ""),
                           str(cutoff_value or ""), str(target_date or ""))
        if cache_key in cache and fixture_markers is None:
            return copy.deepcopy(cache[cache_key])
        use_case_id = case_id or (
            (case_ids or {}).get(key) if isinstance(case_ids, dict) else None)
        label = _resolve_target_label_c16a(
            source_row=row, game_id=game_id, player_id=player_id,
            target_date=target_date
            or (row.get("date") if isinstance(row, dict) else None),
            prediction_origin=prediction_origin,
            grade_cutoff=cutoff_value,
            scoring_weights=scoring_weights, case_id=use_case_id,
            requested_game_id=requested_game_id or game_id,
            completion_check=completion_check,
            fixture_markers=(fixture_markers if fixture_markers is not None
                             else default_fixture_markers),
            opportunity=opportunity)
        if fixture_markers is None:
            cache[cache_key] = label
        return copy.deepcopy(label)

    class _RowLabelLookup:
        def label(self, *args, **kwargs):
            return lookup(*args, **kwargs)

        def __call__(self, *args, **kwargs):
            return lookup(*args, **kwargs)

        def clear_cache(self):
            cache.clear()

    return _RowLabelLookup()


def make_opportunity(
        *, case_id, scope, player_id, target_date, prediction_origin,
        league=None, season=None, team=None, opponent=None, home=None,
        away=None, game_id=None, game_ids=None, week=None, tipoff=None,
        opportunity_source="pregame_origin_schedule_roster_revision",
        opportunity_evidence=None, fixed_pregame=True, authoritative=False,
        diagnostic_only=True, approximation_labels=(),
        requested_game_ids=None, eligible_game_ids=None,
        schedule_verified=False, schedule_known_after_origin=False,
        team_source=None, team_known_from=None, fixture_marker=None):
    ids = []
    if game_ids is not None:
        ids = sorted({str(item) for item in game_ids if str(item)})
    elif game_id is not None:
        ids = [str(game_id)]
    requested = ([str(item) for item in (requested_game_ids or ids)]
                 if (requested_game_ids is not None or ids) else [])
    eligible = ([str(item) for item in (eligible_game_ids or ids)]
                if (eligible_game_ids is not None or ids) else [])
    labels = list(dict.fromkeys(str(item) for item in approximation_labels if item))
    if fixture_marker and "FIXTURE_DIAGNOSTIC_ONLY" not in labels:
        labels.append("FIXTURE_DIAGNOSTIC_ONLY")
    if diagnostic_only and not authoritative and "DIAGNOSTIC_COHORT_ONLY" not in labels:
        labels.append("DIAGNOSTIC_COHORT_ONLY")
    identity_payload = {
        "caseId": str(case_id),
        "scope": str(scope),
        "playerId": str(player_id),
        "targetDate": _date_text(target_date),
        "predictionOrigin": _iso(prediction_origin),
        "gameIds": ids,
    }
    opportunity_id = "opp:" + hashlib.sha256(json.dumps(
        identity_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:24]
    result = {
        "opportunityContractVersion": REPLAY_TARGET_CONTRACT_VERSION,
        "opportunityId": opportunity_id,
        "caseId": str(case_id),
        "scope": str(scope),
        "league": None if league is None else str(league),
        "season": season,
        "playerId": str(player_id),
        "team": team,
        "opponent": opponent,
        "home": home,
        "away": away,
        "gameId": None if game_id is None else str(game_id),
        "gameIds": ids,
        "requestedGameIds": requested,
        "eligibleGameIds": eligible,
        "week": None if week is None else int(week),
        "targetDate": _date_text(target_date),
        "predictionOrigin": _iso(prediction_origin),
        "issueTime": _iso(prediction_origin),
        "tipoff": _iso(tipoff) if tipoff is not None else None,
        "opportunitySource": opportunity_source,
        "opportunityEvidence": copy.deepcopy(opportunity_evidence or {}),
        "fixedPregame": bool(fixed_pregame),
        "authoritative": bool(authoritative and not fixture_marker),
        "diagnosticOnly": bool(diagnostic_only or fixture_marker
                               or not authoritative),
        "approximationLabels": labels,
        "scheduleVerified": bool(schedule_verified),
        "scheduleKnownAfterOrigin": bool(schedule_known_after_origin),
        "teamSource": team_source,
        "teamKnownFrom": team_known_from,
        "fixtureMarker": fixture_marker,
    }
    if fixture_marker:
        token = str(fixture_marker).lower()
        is_contract = "contract" in token
        result.update({
            "syntheticOnly": True,
            "contractFixtureOnly": is_contract,
            "fixtureOnly": True,
            "notRealEvidence": True,
            "evidenceKind": ("contract_fixture" if is_contract
                             else "diagnostic_fixture"),
        })
    return result


# ---------------------------------------------------------------------------
# Unified public target-label resolver dispatch (C16a form/weekly vs C16c)
# ---------------------------------------------------------------------------
def resolve_target_label(*args, **kwargs):
    """Route to the C16c as-of adapter or C16a form/weekly adapter.

    C16c callers use the as-of signature (``as_of=...``); C16a form/weekly
    callers use ``grade_cutoff``/``prediction_origin``/``source_row``.
    """
    if "as_of" in kwargs:
        return _resolve_target_label_c16c(*args, **kwargs)
    return _resolve_target_label_c16a(*args, **kwargs)
