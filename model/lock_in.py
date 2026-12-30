"""Local Lock-In decision log, immutable odds and append-only finalization.

The first interface is local and CLI-only. Decisions reference one exact saved
forecast snapshot revision for a league and roster, persist the immutable
decision inputs, schedule/model/scoring versions and the saved-draw odds
payload, and never recompute or rewrite saved forecasts. Finalization grades
against official final appearance records by NBA game ID and player ID using
the saved scoring version, appending a new result only when it changes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import sqlite3
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import final_resolution, game_sets, prospective_sample, revision_store, weekly
from . import snapshot_identity
from .model import score
from .service import unpack

RULE = "FPTS > scoreToBeat"
TIE_RULE = "strictly greater; ties do not count as a beat"
SCOPE = "assumed_eligible_if_plays"
DEPENDENCE = "independent_played_game_draws"
SOURCES = ("user_entered", "sleeper_verified")
DNP_STATUSES = {"dnp", "dnd", "inactive", "nwt"}
RELIABILITY_BINS = 5
DEFAULT_RESOLVER = "task4_official_final_appearance_bytes"

# Corrective assignment A18a/B06/C03 decision-evidence contract.  Source labels
# supplied at record time are declarations only.  C03 separates structural
# export validation from independently verified capture provenance: a caller-
# created inline export or caller-chosen artifact path/root plus digest is
# structurally validated but remains self-reported/unverified unless a
# configured verifier or capture registry independently establishes the raw
# source record.  The real Sleeper API has no Lock-In decision-record endpoint,
# so the default disposition for inline/path imports is
# INDEPENDENT_SOURCE_UNAVAILABLE and decisions remain usable as local /
# retrospective evidence.
EVIDENCE_VERSION = "lock-in-decision-evidence-3"
EVIDENCE_RECORD_VERSION = "lock-in-evidence-record-3"
LEGACY_EVIDENCE_RECORD_VERSIONS = (
    "lock-in-evidence-record-2", "lock-in-evidence-record-1",
    "lock-in-evidence-record",
)
EVIDENCE_VERIFICATION_VERSION = "lock-in-evidence-verification-3"
EVIDENCE_EXPORT_VERSION = "sleeper-decision-export-1"
CAPTURE_MANIFEST_VERSION = "lock-in-capture-manifest-1"
VERIFIER_VERSION = "lock-in-source-verifier-1"
CAPTURE_REGISTRY_ENV = "FANTASY_PROJECTIONS_EVIDENCE_CAPTURE_REGISTRY"
ARTIFACT_ROOTS_ENV = "FANTASY_PROJECTIONS_EVIDENCE_ARTIFACT_ROOTS"
EVIDENCE_VERIFICATION_CHANNELS = (
    "sleeper_official_export", "trusted_retained_artifact",
    "configured_capture_registry",
)
EVIDENCE_TIMESTAMP_METHODS = {
    "provider_export_server_timestamp": frozenset({"sleeper_official_export"}),
    "trusted_artifact_capture_timestamp": frozenset({"trusted_retained_artifact"}),
    "provider_export_retained_timestamp": frozenset({"trusted_retained_artifact"}),
}
EVIDENCE_RECORD_VERIFICATION_STATUSES = (
    "independently_verified",
    "self_reported_unverified",
    "legacy_unverified",
)
INDEPENDENT_SOURCE_UNAVAILABLE = "INDEPENDENT_SOURCE_UNAVAILABLE"
STRUCTURAL_ONLY_METHODS = frozenset({
    "claim_only_declaration", "inline_export_structural_only",
    "retained_artifact_path_structural_only",
    "legacy_claim_only", "legacy_claim_only_v1",
    "legacy_declaration_only_v1", "legacy_v2_inline_export_downgraded",
    "legacy_v2_retained_artifact_downgraded",
    "unsupported_evidence_channel", "unverified_timestamp_method",
    "rejected_synthetic_artifact", "unsupported_timestamp_method",
    "configured_capture_registry_unavailable",
})
RECORD_CONFIG_KEYS = frozenset({
    "captureRegistry", "captureRegistryPath", "registryPath", "registryRoot",
    "verifier", "verifierPath", "verificationOverride",
})
CANONICAL_IDENTITY_VERSION = "lock-in-canonical-identity-1"
SELECTION_RULE_VERSION = "lock-in-decision-selection-1"
SELECTION_RULE = (
    "earliest_non_excluded_claimed_decision_at_then_actual_recorded_at_then_decision_id"
)
PROSPECTIVE_ELIGIBILITY_VERSION = "lock-in-prospective-eligibility-2"
CASE_KINDS = ("decision", "fixture", "scheduled_plan")
VERIFIED_FIELDS = (
    "score", "eligibility", "action", "decisionTime", "deadline", "games",
)
AUTHORITATIVE_EVIDENCE_SOURCES = frozenset({
    "sleeper_verified", "sleeper_matchup_calendar", "sleeper_official_export",
    "sleeper_api_archive", "nba_official_record", "nba_official_schedule",
    "nba_official_final",
})
EVIDENCE_CLASSES = (
    "contemporaneous_local",
    "retrospective_local",
    "independently_verified_contemporaneous",
    "independently_verified_retrospective",
    "excluded_fixture",
    "excluded_scheduled_plan",
    "legacy_unverified",
)
EVIDENCE_TIMING_CLASSES = ("contemporaneous", "retrospective", "excluded", "unknown_legacy")
EVIDENCE_VERIFICATION_STATUSES = (
    "self_reported_unverified",
    "independently_verified",
    "partially_verified_authoritative",
    "excluded",
    "legacy_unverified",
)
EVIDENCE_COLUMNS = (
    "decision_id", "evidence_revision", "evidence_version", "evidence_class",
    "verification_status", "authoritative_verified", "excluded_from_evidence",
    "group_key", "selection_rule_version", "canonical_identity", "payload",
    "recorded_at",
)
EVIDENCE_RECORD_COLUMNS = (
    "evidence_id", "source", "source_evidence_id", "observed_at", "imported_at",
    "evidence_type", "payload_hash", "verified", "payload",
    "evidence_version", "verification_contract_version", "verification_status",
    "verification_method", "source_identity", "artifact_digest",
    "verification_blockers", "claimed_source_published_at",
    "verified_source_published_at", "verified_at", "synthetic",
    "retention_expires_at", "structural_status", "verification_result",
    "capture_id", "provider_published_at", "actual_observed_at",
    "fixture_only", "provider_proof", "capture_manifest",
    "verification_disposition",
)

# Corrective assignment B07 result/evidence-cutoff and idempotency contract.
# A result row separates the historical evidence cutoff
# (``finalizationCutoff``) from the actual execution/recording timestamp
# (``recordedAt``) and carries a canonical decision + grade/evidence revision
# identity used to deduplicate exact replays even after later corrections.
RESULT_IDEMPOTENCY_VERSION = "b07-result-idempotency-1"
RESULT_AUDIT_VERSION = "b07-result-audit-1"
RESULT_EXTRA_COLUMNS = (
    "finalization_cutoff", "result_identity", "result_mode", "cutoff_source",
    "result_revision",
)
RESULT_RECORD_METADATA_KEYS = frozenset({
    "recordedAt", "executedAt", "computedAt", "finalizationCutoff",
    "evidenceCutoff", "finalizationCutoffSource", "cutoffSource",
    "resultIdentity", "resultMode", "recordMode", "recordedTimeSemantics",
    "resultRevision", "resultIdempotencyVersion", "resultOrder",
    "supersededByLaterResult", "authoritativeCurrent", "evaluatedCutoff",
    "requestedCutoff", "historicalReplay", "historicalAsOf", "persisted",
    "appended", "changed", "storedResultPresent", "storedResultRecordedAt",
    "storedResultFinalizationCutoff",
})
RESULT_MODE_CURRENT = "current"
RESULT_MODE_HISTORICAL_REPLAY = "historical_replay"
RESULT_MODE_LEGACY = "legacy_unknown"
RESULT_MODE_READ_ONLY = "as_of_read_only"

# Corrective assignment C05: canonical historical as-of decision/evidence
# selection contract shared with C04/C06/C09.  Local availability is the
# decision's recorded_at plus each evidence revision's recorded_at/persistedAt
# and its linked source-record import/verification/retention eligibility.
EVIDENCE_ASOF_CONTRACT_VERSION = "c05-decision-evidence-asof-1"
EVIDENCE_AVAILABILITY_CURRENT = "current_latest"
EVIDENCE_AVAILABILITY_PERSISTED = "persisted_at_cutoff"
EVIDENCE_AVAILABILITY_UNAVAILABLE = "no_evidence_revision_at_cutoff"
EVIDENCE_AVAILABILITY_LEGACY = "legacy_record_without_persisted_evidence"
EVIDENCE_AVAILABILITY_UNKNOWN = "unknown_timing_legacy"
EVIDENCE_AVAILABILITY_LINKED_SOURCE_EXPIRED = "linked_source_expired_at_cutoff"
CURRENT_SAFETY_DOWNGRADED = "CURRENT_SAFETY_DOWNGRADED"
HISTORICAL_EVIDENCE_TIMING_UNKNOWN = "HISTORICAL_EVIDENCE_TIMING_UNKNOWN"
DECISION_RECORDED_AT_UNKNOWN = "DECISION_RECORDED_AT_UNKNOWN"
DECISION_NOT_RECORDED_AT_CUTOFF = "DECISION_NOT_RECORDED_AT_CUTOFF"
EVIDENCE_RETENTION_EXPIRED_AT_CUTOFF = "EVIDENCE_RETENTION_EXPIRED_AT_CUTOFF"


class DecisionEvidenceError(ValueError):
    """Raised when decision evidence metadata is invalid or mismatched."""

    code = "DECISION_EVIDENCE_INVALID"

    def __init__(self, message, *, code=None):
        if code is not None:
            self.code = code
        super().__init__(message)


class EvidenceRecordConflict(DecisionEvidenceError):
    """Raised when an imported authoritative evidence ID conflicts immutably."""

    code = "EVIDENCE_RECORD_CONFLICT"


class EvidenceRecordNotFound(LookupError):
    """Raised when a decision references an unknown imported evidence ID."""

    code = "EVIDENCE_RECORD_NOT_FOUND"


class ForecastRevisionExpired(ValueError):
    """Raised when a decision's exact forecast snapshot is no longer retained."""

    code = "FORECAST_REVISION_EXPIRED"

    def __init__(self, issued_at, *, league=None, roster=None, operation=None, detail=None):
        self.code = "FORECAST_REVISION_EXPIRED"
        self.issued_at = issued_at
        self.issuedAt = issued_at
        self.league_id = league
        self.roster_id = roster
        self.operation = operation
        message = (
            f"FORECAST_REVISION_EXPIRED: forecast revision issued at {issued_at} "
            "is no longer retained"
        )
        if league is not None or roster is not None:
            message += f" for league {league} roster {roster}"
        if detail:
            message += f"; {detail}"
        super().__init__(message)


class ForecastNotPublishedAtDecision(DecisionEvidenceError):
    """Raised when a referenced snapshot was not durably available in time.

    D12 separates a snapshot's model/data cutoff (``issuedAt``) from its first
    durable publication (``publishedAt``).  A revision whose cutoff preceded
    the decision but whose publication followed it must never be selected for
    that decision, implicitly or explicitly.
    """

    code = "FORECAST_NOT_PUBLISHED_AT_DECISION"

    def __init__(self, issued_at, *, available_at=None, decision_at=None,
                 league=None, roster=None, operation="record", detail=None):
        self.code = "FORECAST_NOT_PUBLISHED_AT_DECISION"
        self.issuedAt = issued_at
        self.availableAt = available_at
        self.decisionAt = decision_at
        self.league_id = league
        self.roster_id = roster
        self.operation = operation
        message = (
            f"FORECAST_NOT_PUBLISHED_AT_DECISION: forecast revision issued at "
            f"{issued_at} was not durably published by decisionAt "
            f"{decision_at} (available at {available_at})"
        )
        if league is not None or roster is not None:
            message += f" for league {league} roster {roster}"
        if detail:
            message += f"; {detail}"
        super().__init__(message, code=self.code)


class HistoricalDecisionUnavailable(DecisionEvidenceError):
    """Raised when a requested historical cutoff precedes local availability.

    The decision/evidence existed only later (or its legacy timing is unknown);
    grading must fail explicitly instead of synthesizing a later decision or
    evidence revision at the earlier cutoff.
    """

    code = DECISION_NOT_RECORDED_AT_CUTOFF

    def __init__(self, message, *, code=None, decision_id=None, as_of=None):
        if code is not None:
            self.code = code
        self.decisionId = decision_id
        self.asOf = as_of
        super().__init__(message, code=self.code)


# ---------------------------------------------------------------------------
# Validation helpers


def _parse_ts(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a timezone-qualified ISO 8601 timestamp")
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(
            f"{name} must be a timezone-qualified ISO 8601 timestamp"
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} needs an explicit timezone")
    return parsed.astimezone(timezone.utc)


def _norm_ts(value, name):
    return _parse_ts(value, name).isoformat()


def _now_iso(now=None):
    if now is None:
        value = datetime.now(timezone.utc)
    elif isinstance(now, datetime):
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now needs an explicit timezone")
        value = now
    elif isinstance(now, str):
        value = _parse_ts(now, "now")
    else:
        raise ValueError("now must be a timezone-qualified timestamp")
    return value.astimezone(timezone.utc).isoformat()


def _positive_week(value):
    if isinstance(value, bool):
        raise ValueError("week must be a positive integer")
    if isinstance(value, int):
        week = value
    elif isinstance(value, float):
        if not value.is_integer():
            raise ValueError("week must be a positive integer")
        week = int(value)
    elif isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+", value.strip()):
        week = int(value.strip())
    else:
        raise ValueError("week must be a positive integer")
    if week <= 0:
        raise ValueError("week must be a positive integer")
    return week


def _finite_score(value):
    if isinstance(value, bool):
        raise ValueError("scoreToBeat must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("scoreToBeat must be a finite number") from error
    if not math.isfinite(number):
        raise ValueError("scoreToBeat must be a finite number")
    return number


def _text_id(value, name):
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a non-empty string")
    if not isinstance(value, (str, int)):
        raise ValueError(f"{name} must be a non-empty string")
    text = str(value).strip()
    if not text:
        raise ValueError(f"{name} must be a non-empty string")
    return text


def parse_game_ids(value):
    """Parse comma-separated or iterable game IDs, preserving leading zeros."""
    if isinstance(value, str):
        raw = value.split(",")
    elif isinstance(value, (list, tuple)):
        raw = list(value)
    else:
        raise ValueError("gameIds must be a comma-separated list of NBA game IDs")
    result = []
    seen = set()
    for item in raw:
        if not isinstance(item, str):
            raise ValueError("gameIds must be strings preserving leading zeros")
        token = item.strip()
        if not token:
            raise ValueError("gameIds cannot contain empty entries")
        if any(char.isspace() for char in token):
            raise ValueError("gameIds cannot contain whitespace")
        if token in seen:
            raise ValueError(f"duplicate gameId: {token}")
        seen.add(token)
        result.append(token)
    if not result:
        raise ValueError("at least one game ID is required")
    return result


def _validate_source(value, name):
    if value is None:
        value = "user_entered"
    if value not in SOURCES:
        raise ValueError(f"{name} must be one of: {', '.join(SOURCES)}")
    return value


def _normalize_action(value):
    if value is None or value == "":
        return "unknown"
    if value in {"lock", "pass", "unknown"}:
        return value
    raise ValueError("action must be lock or pass (or omitted for unknown)")


def _probability(value, label):
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{label} must be between 0 and 1")
    return number


# ---------------------------------------------------------------------------
# Decision evidence, canonical identity, verification and authoritative import


def _sha256_canonical(value):
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _normalize_season_value(value, name="season"):
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a season year")
    text = str(value).strip()
    if not text:
        return None
    from . import schedule as schedule_model
    return schedule_model.normalize_season(text)


def _canonical_season(snapshot, game_inputs, decision_dt, explicit_season=None):
    from . import schedule as schedule_model

    candidates = []
    explicit_norm = _normalize_season_value(explicit_season, "season")
    if explicit_norm is not None:
        candidates.append(("explicit", explicit_norm))
    if isinstance(snapshot, dict):
        snapshot_season = snapshot.get("season")
        if snapshot_season not in (None, ""):
            candidates.append((
                "snapshot", schedule_model.normalize_season(snapshot_season)))
        calendar = snapshot.get("scheduleCalendar")
        if isinstance(calendar, dict) and calendar.get("season") not in (None, ""):
            candidates.append((
                "scheduleCalendar",
                schedule_model.normalize_season(calendar.get("season"))))
    if candidates:
        season = candidates[0][1]
        for source, candidate in candidates[1:]:
            if candidate != season:
                raise DecisionEvidenceError(
                    f"season {source} {candidate!r} does not match "
                    f"{candidates[0][0]} season {season!r}",
                    code="SEASON_MISMATCH",
                )
        return season, candidates[0][0]
    for game_input in game_inputs or []:
        for key in ("tipoff", "date"):
            raw = game_input.get(key)
            if raw in (None, ""):
                continue
            try:
                candidate = schedule_model.season_for_timestamp(raw)
            except (TypeError, ValueError):
                candidate = None
            if candidate:
                return str(candidate), f"derived_from_game_{key}"
    try:
        candidate = schedule_model.season_for_timestamp(decision_dt.isoformat())
    except (TypeError, ValueError):
        candidate = None
    return (str(candidate) if candidate else None), "derived_from_decision_at"


def _build_canonical_identity(*, league, roster, player, week, ids, snapshot,
                              game_inputs, decision_dt, scoring_version,
                              model_version, weights, explicit_season=None,
                              explicit_matchup_id=None):
    season, season_source = _canonical_season(
        snapshot, game_inputs, decision_dt, explicit_season)
    if explicit_matchup_id not in (None, ""):
        matchup_id = _text_id(explicit_matchup_id, "matchupId")
        matchup_source = "explicit_input"
    else:
        matchup_id = f"{league}:{season or 'unknown'}:{week}"
        matchup_source = "derived_league_season_week"
    normalized_weights = {str(key): float(value) for key, value in weights.items()}
    weights_hash = _sha256_canonical(normalized_weights)
    sorted_games = sorted(str(game_id) for game_id in ids)
    # Canonical identity follows the corrective contract: league, roster,
    # season, matchup, player and game.  Model/scoring configuration is kept
    # alongside, not folded into the canonical group key, so repeated or
    # revised decisions for the same underlying player-week/game still resolve
    # to one deterministic representative under the frozen selection rule.
    group_payload = {
        "leagueId": league,
        "rosterId": roster,
        "season": season,
        "matchupId": matchup_id,
        "matchupWeek": week,
        "playerId": player,
    }
    event_payload = {
        "leagueId": league,
        "season": season,
        "matchupId": matchup_id,
        "matchupWeek": week,
        "playerId": player,
    }
    group_key = "li_pw_" + _sha256_canonical(group_payload)[:24]
    event_key = "li_ev_" + _sha256_canonical(event_payload)[:24]
    player_game_keys = {
        game_id: "li_pg_" + _sha256_canonical(
            {**group_payload, "gameId": game_id})[:24]
        for game_id in sorted_games
    }
    event_game_keys = {
        game_id: "li_eg_" + _sha256_canonical(
            {**event_payload, "gameId": game_id})[:24]
        for game_id in sorted_games
    }
    scoring_config = {
        "scoringVersion": scoring_version,
        "modelVersion": model_version,
        "scoringWeightsHash": weights_hash,
    }
    scoring_config_key = "li_sc_" + _sha256_canonical(scoring_config)[:24]
    identity = {
        "identityVersion": CANONICAL_IDENTITY_VERSION,
        "leagueId": league,
        "rosterId": roster,
        "season": season,
        "seasonSource": season_source,
        "matchupId": matchup_id,
        "matchupSource": matchup_source,
        "matchupWeek": week,
        "playerId": player,
        "gameIds": sorted_games,
        "gameKeys": [
            {"gameId": game_id, "playerGameKey": player_game_keys[game_id],
             "eventGameKey": event_game_keys[game_id]}
            for game_id in sorted_games
        ],
        "playerWeekKey": group_key,
        "eventWeekKey": event_key,
        "playerGameKeys": player_game_keys,
        "eventGameKeys": event_game_keys,
        "scoringConfiguration": scoring_config,
        "scoringConfigurationKey": scoring_config_key,
    }
    return identity, group_key


def _normalize_case_kind(value):
    if value is None or value == "":
        return "decision"
    if value not in CASE_KINDS:
        raise DecisionEvidenceError(
            f"caseKind must be one of: {', '.join(CASE_KINDS)}",
            code="CASE_KIND_INVALID",
        )
    return value


def _decision_cutoff(game_inputs, deadline_norm):
    game_tipoffs = []
    tipoff_entries = []
    for game_input in game_inputs or []:
        game_id = game_input.get("gameId")
        raw = game_input.get("tipoff")
        if raw in (None, ""):
            continue
        parsed = _safe_parse_ts(raw, f"tipoff for game {game_id}")
        if parsed is None:
            continue
        tipoff_entries.append({"gameId": game_id, "tipoff": parsed.isoformat()})
        game_tipoffs.append((parsed, game_id))
    earliest_tipoff = None
    earliest_game = None
    if game_tipoffs:
        earliest_tipoff, earliest_game = min(game_tipoffs, key=lambda item: item[0])
    deadline_dt = None
    if deadline_norm is not None:
        deadline_dt = _parse_ts(deadline_norm, "deadline")
    candidates = []
    if deadline_dt is not None:
        candidates.append((deadline_dt, "deadline"))
    if earliest_tipoff is not None:
        candidates.append((earliest_tipoff, "earliest_listed_game_tipoff"))
    cutoff_dt = None
    cutoff_basis = None
    if candidates:
        cutoff_dt = min(item[0] for item in candidates)
        parts = sorted(name for when, name in candidates if when == cutoff_dt)
        cutoff_basis = "+".join(parts)
    return {
        "relevantCutoffAt": cutoff_dt.isoformat() if cutoff_dt else None,
        "relevantCutoffBasis": cutoff_basis,
        "earliestTipoffAt": earliest_tipoff.isoformat() if earliest_tipoff else None,
        "earliestTipoffGameId": earliest_game,
        "deadline": deadline_norm,
        "gameTipoffs": tipoff_entries,
        "_cutoffDt": cutoff_dt,
    }


def _require_evidence_text(record, key, *, default=None):
    raw = record.get(key)
    if raw in (None, "") and default is not None:
        raw = default
    if isinstance(raw, bool) or not isinstance(raw, (str, int)):
        raise DecisionEvidenceError(
            f"evidence {key} must be a non-empty string",
            code="EVIDENCE_RECORD_INVALID")
    text = str(raw).strip()
    if not text:
        raise DecisionEvidenceError(
            f"evidence {key} must be a non-empty string",
            code="EVIDENCE_RECORD_INVALID")
    return text


def _require_evidence_timestamp(record, key):
    try:
        return _parse_ts(record.get(key), key)
    except (TypeError, ValueError) as error:
        raise DecisionEvidenceError(
            f"evidence {key} must be a timezone-qualified ISO 8601 timestamp",
            code="EVIDENCE_RECORD_INVALID") from error


_SYNTHETIC_MARKER_KEYS = frozenset({
    "synthetic", "syntheticonly", "notrealevidence", "syntheticrecordsonly",
    "fixture", "fixtureonly", "testonly",
})


def _has_synthetic_marker(value, *, depth=0):
    """Return True when explicit synthetic/fixture markers are present.

    Only boolean/affirmative marker keys are inspected; descriptive string
    values such as ``provider: "test-fixture"`` do not silently taint a real
    export artifact.  Nested ``detail``/``metadata``/``artifact`` groups are
    recursively checked.
    """
    if depth > 6:
        return False
    if isinstance(value, dict):
        for raw_key, item in value.items():
            key = str(raw_key).strip().casefold()
            if key in _SYNTHETIC_MARKER_KEYS:
                if item is True:
                    return True
                if isinstance(item, (int, float)) and not isinstance(item, bool):
                    if int(item) == 1:
                        return True
                if isinstance(item, str) and item.strip().casefold() in {
                        "true", "yes", "1", "synthetic", "fixture"}:
                    return True
            if isinstance(item, (dict, list, tuple)):
                if _has_synthetic_marker(item, depth=depth + 1):
                    return True
    elif isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, (dict, list, tuple)):
                if _has_synthetic_marker(item, depth=depth + 1):
                    return True
    return False


def _normalize_forecast_ids(value):
    entries = {}
    if value is None:
        return None
    if isinstance(value, dict):
        items = [{"gameId": key, "forecastId": val}
                 for key, val in value.items()]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        raise DecisionEvidenceError(
            "forecastIds must be a list of {gameId, forecastId} entries",
            code="EVIDENCE_RECORD_INVALID")
    if not items:
        return []
    for item in items:
        if not isinstance(item, dict):
            raise DecisionEvidenceError(
                "forecastIds entries must be objects",
                code="EVIDENCE_RECORD_INVALID")
        game_id = _require_evidence_text(item, "gameId")
        forecast_id = _require_evidence_text(item, "forecastId")
        if game_id in entries and entries[game_id] != forecast_id:
            raise DecisionEvidenceError(
                f"conflicting forecastId for game {game_id}",
                code="EVIDENCE_RECORD_INVALID")
        entries[game_id] = forecast_id
    return [
        {"gameId": game_id, "forecastId": entries[game_id]}
        for game_id in sorted(entries)
    ]


def _normalize_evidence_timestamp_optional(record, key):
    if record.get(key) in (None, ""):
        return None
    parsed = _require_evidence_timestamp(record, key)
    return parsed.isoformat()


def _require_export_value(export, keys, label, *, base=None):
    for key in keys:
        if key in export and export[key] not in (None, ""):
            return export[key]
    if base is not None:
        return base
    raise DecisionEvidenceError(
        f"evidence artifact is missing required field {label}",
        code="EVIDENCE_ARTIFACT_INVALID")


def _require_export_text(export, keys, label):
    value = _require_export_value(export, keys, label)
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise DecisionEvidenceError(
            f"evidence artifact {label} must be a non-empty string",
            code="EVIDENCE_ARTIFACT_INVALID")
    text = str(value).strip()
    if not text:
        raise DecisionEvidenceError(
            f"evidence artifact {label} must be a non-empty string",
            code="EVIDENCE_ARTIFACT_INVALID")
    return text


def _parse_export_timestamp(export, key, *, required=True):
    raw = export.get(key)
    if raw in (None, ""):
        if required:
            raise DecisionEvidenceError(
                f"evidence artifact is missing {key}",
                code="EVIDENCE_ARTIFACT_INVALID")
        return None
    try:
        return _parse_ts(raw, f"artifact {key}")
    except (TypeError, ValueError) as error:
        raise DecisionEvidenceError(
            f"evidence artifact {key} must be a timezone-qualified ISO 8601 timestamp",
            code="EVIDENCE_ARTIFACT_INVALID") from error


def _artifact_match_error(message):
    return DecisionEvidenceError(
        f"evidence artifact conflicts with the declared evidence: {message}",
        code="EVIDENCE_ARTIFACT_MISMATCH",
    )


def _configured_artifact_roots(trusted_artifact_roots):
    if trusted_artifact_roots is None:
        raw = [item for item in os.environ.get(ARTIFACT_ROOTS_ENV, "").split(os.pathsep)
               if item.strip()]
    elif isinstance(trusted_artifact_roots, (str, os.PathLike)):
        raw = [str(trusted_artifact_roots)]
    else:
        raw = [str(item) for item in trusted_artifact_roots if str(item).strip()]
    roots = []
    for item in raw:
        try:
            roots.append(Path(item).resolve())
        except OSError:
            continue
    return roots


def _configured_capture_registry(capture_registry):
    """Resolve the operator-configured capture registry (never record input)."""
    if capture_registry in (None, ""):
        raw = os.environ.get(CAPTURE_REGISTRY_ENV, "").strip()
        if not raw:
            return None
        capture_registry = raw
    if not isinstance(capture_registry, (str, os.PathLike)):
        raise DecisionEvidenceError(
            "configured capture registry must be a filesystem path",
            code="EVIDENCE_CAPTURE_REGISTRY_INVALID")
    try:
        return Path(capture_registry).resolve()
    except OSError as error:
        raise DecisionEvidenceError(
            f"configured capture registry path invalid: {error}",
            code="EVIDENCE_CAPTURE_REGISTRY_INVALID") from error


_CAPTURE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _normalize_capture_id(value):
    if not isinstance(value, str) or not value.strip():
        raise DecisionEvidenceError(
            "captureId must be a non-empty string",
            code="EVIDENCE_CAPTURE_ID_INVALID")
    text = value.strip()
    if (".." in text or "/" in text or "\\" in text
            or not _CAPTURE_ID_PATTERN.match(text)):
        raise DecisionEvidenceError(
            "captureId is invalid or attempts path traversal",
            code="EVIDENCE_CAPTURE_ID_INVALID")
    return text


def _capture_directory(registry, capture_id):
    capture_id = _normalize_capture_id(capture_id)
    captures_root = (Path(registry) / "captures").resolve()
    target = (captures_root / capture_id).resolve()
    try:
        target.relative_to(captures_root)
    except ValueError as error:
        raise DecisionEvidenceError(
            "captureId resolves outside the configured capture registry",
            code="EVIDENCE_CAPTURE_ID_INVALID") from error
    return target


def capture_evidence_artifact(registry, *, capture_id, content, source,
                              source_record_id, provider="sleeper",
                              captured_at=None, provider_published_at=None,
                              provider_published_at_authenticated=False,
                              fixture_only=True,
                              method="controlled_fixture_capture",
                              provider_proof=None, source_identity=None):
    """Write a raw artifact plus capture manifest into a configured registry.

    The capture operation (not an evidence record) controls the actual
    observation timestamp and content digest.  Ordinary engineering fixtures
    use ``fixture_only=True`` so verified metadata never counts as real
    prospective authority.  A production capture adapter must only pass
    ``provider_published_at_authenticated=True`` with a genuine provider proof.
    """
    registry_path = _configured_capture_registry(registry)
    if registry_path is None:
        raise DecisionEvidenceError(
            "capture registry is required",
            code="EVIDENCE_CAPTURE_REGISTRY_NOT_CONFIGURED")
    capture_id = _normalize_capture_id(capture_id)
    source = _require_evidence_text({"source": source}, "source")
    if source not in AUTHORITATIVE_EVIDENCE_SOURCES:
        raise DecisionEvidenceError(
            f"source {source!r} is not an authoritative evidence source",
            code="EVIDENCE_SOURCE_NOT_AUTHORITATIVE")
    source_record_id = _require_evidence_text(
        {"sourceRecordId": source_record_id}, "sourceRecordId")
    provider_text = _require_evidence_text({"provider": provider}, "provider")
    if source_identity is not None and not isinstance(source_identity, dict):
        raise DecisionEvidenceError(
            "sourceIdentity must be an object when supplied",
            code="EVIDENCE_RECORD_INVALID")
    captured_raw = captured_at if captured_at is not None else _now_iso(None)
    try:
        captured_norm = _parse_ts(captured_raw, "capturedAt").isoformat()
    except (TypeError, ValueError) as error:
        raise DecisionEvidenceError(
            "capturedAt must be a timezone-qualified ISO 8601 timestamp",
            code="EVIDENCE_CAPTURE_MANIFEST_INVALID") from error
    published_norm = None
    if provider_published_at not in (None, ""):
        try:
            published_norm = _parse_ts(
                provider_published_at, "providerPublishedAt").isoformat()
        except (TypeError, ValueError) as error:
            raise DecisionEvidenceError(
                "providerPublishedAt must be a timezone-qualified ISO 8601 timestamp",
                code="EVIDENCE_CAPTURE_MANIFEST_INVALID") from error
    authenticated = bool(provider_published_at_authenticated)
    if authenticated and not provider_proof:
        raise DecisionEvidenceError(
            "provider-authenticated publication time requires provider proof",
            code="EVIDENCE_CAPTURE_MANIFEST_INVALID")
    if isinstance(content, bytes):
        raw_bytes = content
        try:
            parsed_export = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed_export = None
        if not isinstance(parsed_export, dict):
            raise DecisionEvidenceError(
                "captured evidence artifact must contain UTF-8 JSON object bytes",
                code="EVIDENCE_ARTIFACT_INVALID")
    elif isinstance(content, dict):
        raw_bytes = json.dumps(
            content, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False).encode("utf-8")
    else:
        raise DecisionEvidenceError(
            "captured evidence content must be a JSON object or UTF-8 JSON bytes",
            code="EVIDENCE_ARTIFACT_INVALID")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    fixture_only_bool = bool(fixture_only)
    synthetic = bool(
        fixture_only_bool or _has_synthetic_marker(provider_proof or {})
        or _has_synthetic_marker(source_identity or {}))
    manifest = {
        "manifestVersion": CAPTURE_MANIFEST_VERSION,
        "verifierVersion": VERIFIER_VERSION,
        "captureId": capture_id,
        "captureMethod": str(method),
        "source": source,
        "sourceRecordId": source_record_id,
        "provider": provider_text,
        "capturedAt": captured_norm,
        "providerPublishedAt": published_norm,
        "providerPublishedAtAuthenticated": authenticated,
        "timestampMethod": (
            "provider_authenticated_publication" if authenticated
            else "capture_operation_observation_only"),
        "artifactDigest": digest,
        "artifactPath": "artifact.json",
        "fixtureOnly": fixture_only_bool,
        "synthetic": synthetic,
        "providerProof": provider_proof,
        "sourceIdentity": dict(source_identity or {}),
    }
    target = _capture_directory(registry_path, capture_id)
    manifest_path = target / "manifest.json"
    artifact_path = target / "artifact.json"
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise DecisionEvidenceError(
                f"existing capture manifest is unreadable: {error}",
                code="EVIDENCE_CAPTURE_MANIFEST_INVALID") from error
        if existing == manifest and artifact_path.exists() and \
                hashlib.sha256(artifact_path.read_bytes()).hexdigest() == digest:
            return existing
        raise EvidenceRecordConflict(
            f"captureId {capture_id} already exists with different immutable content")
    target.mkdir(parents=True, exist_ok=True)
    artifact_tmp = target / f".artifact.{os.getpid()}.tmp"
    manifest_tmp = target / f".manifest.{os.getpid()}.tmp"
    try:
        artifact_tmp.write_bytes(raw_bytes)
        manifest_tmp.write_text(
            json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False)
            + "\n", encoding="utf-8")
        os.replace(artifact_tmp, artifact_path)
        os.replace(manifest_tmp, manifest_path)
    finally:
        for leftover in (artifact_tmp, manifest_tmp):
            try:
                leftover.unlink()
            except OSError:
                pass
    return manifest


def read_capture_manifest(registry, capture_id):
    """Read a manifest from a configured registry without trusting record input."""
    registry_path = _configured_capture_registry(registry)
    if registry_path is None:
        raise DecisionEvidenceError(
            "capture registry is not configured",
            code="EVIDENCE_CAPTURE_REGISTRY_NOT_CONFIGURED")
    target = _capture_directory(registry_path, capture_id)
    manifest_path = target / "manifest.json"
    if not manifest_path.is_file():
        raise DecisionEvidenceError(
            f"capture manifest not found for {capture_id}",
            code="EVIDENCE_CAPTURE_NOT_FOUND")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DecisionEvidenceError(
            f"capture manifest unreadable: {error}",
            code="EVIDENCE_CAPTURE_MANIFEST_INVALID") from error
    if not isinstance(manifest, dict):
        raise DecisionEvidenceError(
            "capture manifest must be a JSON object",
            code="EVIDENCE_CAPTURE_MANIFEST_INVALID")
    return manifest


def _load_registered_capture(registry_path, capture_id):
    """Return (manifest, raw_bytes, export, blockers) from the registry."""
    blockers = []
    try:
        target = _capture_directory(registry_path, capture_id)
    except DecisionEvidenceError:
        return None, None, None, ["CAPTURE_ID_INVALID"]
    manifest_path = target / "manifest.json"
    if not manifest_path.is_file():
        return None, None, None, ["CAPTURE_NOT_FOUND"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None, None, ["CAPTURE_MANIFEST_INVALID"]
    if not isinstance(manifest, dict):
        return None, None, None, ["CAPTURE_MANIFEST_INVALID"]
    if manifest.get("manifestVersion") != CAPTURE_MANIFEST_VERSION:
        blockers.append("CAPTURE_MANIFEST_INVALID")
    if manifest.get("captureId") != capture_id:
        blockers.append("CAPTURE_IDENTITY_MISMATCH")
    artifact_path_raw = manifest.get("artifactPath")
    if not isinstance(artifact_path_raw, str) or not artifact_path_raw.strip():
        return manifest, None, None, blockers + ["CAPTURE_MANIFEST_INVALID"]
    artifact_path = Path(artifact_path_raw)
    if artifact_path.is_absolute():
        return manifest, None, None, blockers + ["CAPTURE_PATH_INVALID"]
    resolved = (target / artifact_path).resolve()
    try:
        resolved.relative_to(target)
    except ValueError:
        return manifest, None, None, blockers + ["CAPTURE_PATH_TRAVERSAL"]
    if not resolved.is_file():
        return manifest, None, None, blockers + ["CAPTURE_ARTIFACT_MISSING"]
    try:
        raw_bytes = resolved.read_bytes()
    except OSError:
        return manifest, None, None, blockers + ["CAPTURE_ARTIFACT_UNREADABLE"]
    actual_digest = hashlib.sha256(raw_bytes).hexdigest()
    manifest_digest = manifest.get("artifactDigest")
    if not isinstance(manifest_digest, str) or not re.fullmatch(
            r"[0-9a-fA-F]{64}", manifest_digest):
        blockers.append("CAPTURE_MANIFEST_INVALID")
    elif actual_digest.lower() != manifest_digest.lower():
        blockers.append("CAPTURE_DIGEST_MISMATCH")
    try:
        export = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        export = None
        blockers.append("CAPTURE_ARTIFACT_INVALID")
    if export is not None and not isinstance(export, dict):
        export = None
        blockers.append("CAPTURE_ARTIFACT_INVALID")
    return manifest, raw_bytes if not blockers else raw_bytes, export, blockers


def _load_trusted_retained_artifact(artifact, *, record, trusted_artifact_roots):
    path_value = artifact.get("path")
    if not isinstance(path_value, (str, os.PathLike)) or not str(path_value).strip():
        raise DecisionEvidenceError(
            "retained artifact path requires a non-empty path",
            code="EVIDENCE_ARTIFACT_INVALID")
    declared_digest = artifact.get("sha256")
    if not isinstance(declared_digest, str) or not re.fullmatch(
            r"[0-9a-fA-F]{64}", declared_digest.strip()):
        raise DecisionEvidenceError(
            "retained artifact path requires a 64-hex sha256 digest",
            code="EVIDENCE_ARTIFACT_INVALID")
    roots = _configured_artifact_roots(trusted_artifact_roots)
    if not roots:
        raise DecisionEvidenceError(
            "retained artifact path requires a configured artifact root "
            "(path constraint only; does not establish independent verification)",
            code="EVIDENCE_ARTIFACT_UNTRUSTED")
    candidate_raw = Path(str(path_value))
    candidates = []
    if candidate_raw.is_absolute():
        candidates.append(candidate_raw)
    else:
        candidates.extend(root / candidate_raw for root in roots)
    resolved = None
    relative_name = None
    for candidate in candidates:
        try:
            candidate_resolved = candidate.resolve()
        except OSError:
            continue
        for root in roots:
            try:
                relative = candidate_resolved.relative_to(root)
            except ValueError:
                continue
            if candidate_resolved.is_file():
                resolved = candidate_resolved
                relative_name = relative.as_posix()
                break
        if resolved is not None:
            break
    if resolved is None:
        raise DecisionEvidenceError(
            "retained artifact path is missing or outside configured artifact roots",
            code="EVIDENCE_ARTIFACT_UNTRUSTED")
    try:
        raw_bytes = resolved.read_bytes()
    except OSError as error:
        raise DecisionEvidenceError(
            f"retained artifact could not be read: {error}",
            code="EVIDENCE_ARTIFACT_UNTRUSTED") from error
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if digest.lower() != declared_digest.strip().lower():
        raise DecisionEvidenceError(
            "retained artifact sha256 does not match its bytes",
            code="EVIDENCE_ARTIFACT_DIGEST_MISMATCH")
    declared_record_digest = record.get("artifactSha256")
    if declared_record_digest not in (None, ""):
        if not isinstance(declared_record_digest, str) or \
                digest.lower() != declared_record_digest.strip().lower():
            raise DecisionEvidenceError(
                "evidence artifactSha256 does not match the retained artifact",
                code="EVIDENCE_ARTIFACT_DIGEST_MISMATCH")
    try:
        export = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DecisionEvidenceError(
            "retained artifact must contain UTF-8 JSON",
            code="EVIDENCE_ARTIFACT_INVALID") from error
    if not isinstance(export, dict):
        raise DecisionEvidenceError(
            "retained artifact JSON must be an object",
            code="EVIDENCE_ARTIFACT_INVALID")
    return export, digest, relative_name


def _validate_evidence_export(base, export, *, channel, artifact_digest,
                              artifact_path, record, imported_dt):
    """Validate an export/retained artifact structurally against a declaration.

    C03 separates structural validation from independent provenance.  This
    function never grants independent authority: it validates exact identity,
    score, games, original artifact time, snapshot linkage, tipoff and
    retention and reports structural blockers (synthetic marker, unsupported
    provider, unverified timestamp method).  Tamper/conflict/expiry failures
    still raise explicit DecisionEvidenceError codes.
    """
    if not isinstance(export, dict):
        raise DecisionEvidenceError(
            "evidence artifact export must be a JSON object",
            code="EVIDENCE_ARTIFACT_INVALID")
    synthetic = _has_synthetic_marker(export) or _has_synthetic_marker(record)
    source_identity = {
        "source": base["source"],
        "sourceEvidenceId": base["sourceEvidenceId"],
        "channel": channel,
        "provider": export.get("provider"),
        "exportKind": export.get("exportKind"),
        "exportVersion": export.get("exportVersion"),
        "sourceRecordId": export.get("recordId"),
        "artifactSha256": artifact_digest,
        "artifactPath": artifact_path,
    }
    structural_blockers = []
    export_version = export.get("exportVersion")
    if export_version != EVIDENCE_EXPORT_VERSION:
        raise DecisionEvidenceError(
            "evidence artifact exportVersion must be "
            f"{EVIDENCE_EXPORT_VERSION}",
            code="EVIDENCE_ARTIFACT_INVALID")
    provider = _require_export_text(export, ("provider",), "provider")
    export_kind = _require_export_text(export, ("exportKind",), "exportKind")
    if export_kind not in (
            "sleeper_official_export", "sleeper_api_archive",
            "sleeper_decision_export"):
        raise DecisionEvidenceError(
            f"unsupported evidence artifact exportKind {export_kind!r}",
            code="EVIDENCE_ARTIFACT_INVALID")
    record_id = _require_export_text(export, ("recordId",), "recordId")
    if record_id != base["sourceEvidenceId"]:
        raise _artifact_match_error(
            f"sourceEvidenceId {base['sourceEvidenceId']!r} does not match "
            f"artifact recordId {record_id!r}")
    export_source = _require_export_text(export, ("source",), "source")
    if export_source != base["source"]:
        raise _artifact_match_error(
            f"source {base['source']!r} does not match artifact source "
            f"{export_source!r}")
    source_identity.update({
        "provider": provider,
        "exportKind": export_kind,
        "exportVersion": export_version,
        "sourceRecordId": record_id,
    })
    if export_kind.startswith("sleeper") and provider.strip().casefold() != "sleeper":
        structural_blockers.append("UNVERIFIED_PROVIDER_IDENTITY")
    published_dt = _parse_export_timestamp(export, "publishedAt")
    if published_dt.isoformat() != base["observedAt"]:
        raise _artifact_match_error(
            "publishedAt does not match claimed source publication time "
            "(observedAt)")
    timestamp_method = export.get("timestampMethod")
    allowed_channels = (
        EVIDENCE_TIMESTAMP_METHODS.get(timestamp_method)
        if isinstance(timestamp_method, str) else None)
    timestamp_method_supported = bool(
        allowed_channels is not None and channel in allowed_channels)
    if not timestamp_method_supported:
        structural_blockers.append("UNVERIFIED_TIMESTAMP_METHOD")
    if synthetic:
        structural_blockers.append("SYNTHETIC_ARTIFACT")
    source_identity.update({
        "timestampMethod": timestamp_method,
        "sourcePublishedAt": published_dt.isoformat(),
    })

    # Exact identity/choice/available-score fields must come from the artifact.
    if _require_export_text(export, ("leagueId",), "leagueId") != base["leagueId"]:
        raise _artifact_match_error("leagueId")
    if _require_export_text(export, ("rosterId",), "rosterId") != base["rosterId"]:
        raise _artifact_match_error("rosterId")
    if _require_export_text(export, ("playerId",), "playerId") != base["playerId"]:
        raise _artifact_match_error("playerId")
    try:
        export_week = _positive_week(_require_export_value(export, ("week",), "week"))
    except ValueError as error:
        raise DecisionEvidenceError(
            "evidence artifact week must be a positive integer",
            code="EVIDENCE_ARTIFACT_INVALID") from error
    if export_week != base["week"]:
        raise _artifact_match_error("week")
    try:
        export_games = sorted(parse_game_ids(
            _require_export_value(export, ("gameIds",), "gameIds")))
    except ValueError as error:
        raise DecisionEvidenceError(
            f"evidence artifact gameIds invalid: {error}",
            code="EVIDENCE_ARTIFACT_INVALID") from error
    if export_games != base["gameIds"]:
        raise _artifact_match_error("gameIds")
    action_raw = _require_export_value(
        export, ("action", "choice"), "action/choice")
    try:
        export_action = _normalize_action(action_raw)
    except ValueError as error:
        raise DecisionEvidenceError(
            f"evidence artifact action invalid: {error}",
            code="EVIDENCE_ARTIFACT_INVALID") from error
    if export_action != base["action"]:
        raise _artifact_match_error("action/choice")
    if export.get("availableScore") not in (None, ""):
        if export.get("scoreToBeat") not in (None, ""):
            try:
                if float(export["availableScore"]) != float(export["scoreToBeat"]):
                    raise _artifact_match_error("availableScore vs scoreToBeat")
            except (TypeError, ValueError) as error:
                raise DecisionEvidenceError(
                    "evidence artifact availableScore must be finite",
                    code="EVIDENCE_ARTIFACT_INVALID") from error
        score_raw = export.get("availableScore")
    else:
        score_raw = export.get("scoreToBeat")
    if score_raw in (None, ""):
        raise DecisionEvidenceError(
            "evidence artifact is missing availableScore/scoreToBeat",
            code="EVIDENCE_ARTIFACT_INVALID")
    try:
        export_score = _finite_score(score_raw)
    except ValueError as error:
        raise DecisionEvidenceError(
            "evidence artifact availableScore must be finite",
            code="EVIDENCE_ARTIFACT_INVALID") from error
    if export_score != base["scoreToBeat"]:
        raise _artifact_match_error("availableScore/scoreToBeat")

    try:
        export_season_raw = export.get("season")
        export_season = (
            _normalize_season_value(export_season_raw, "season")
            if export_season_raw not in (None, "") else None)
    except ValueError as error:
        raise DecisionEvidenceError(
            f"evidence artifact season invalid: {error}",
            code="EVIDENCE_ARTIFACT_INVALID") from error
    season = base.get("season")
    if export_season is not None:
        if season is not None and season != export_season:
            raise _artifact_match_error("season")
        season = export_season
    matchup_id = base.get("matchupId")
    export_matchup = export.get("matchupId")
    if export_matchup not in (None, ""):
        export_matchup = _require_export_text(export, ("matchupId",), "matchupId")
        if matchup_id is not None and matchup_id != export_matchup:
            raise _artifact_match_error("matchupId")
        matchup_id = export_matchup
    deadline_norm = base.get("deadline")
    export_deadline = _parse_export_timestamp(export, "deadline", required=False)
    if export_deadline is not None:
        if deadline_norm is not None and export_deadline.isoformat() != deadline_norm:
            raise _artifact_match_error("deadline")
        deadline_norm = export_deadline.isoformat()
    if "deadline" in base["verifiedFields"] and export_deadline is None and \
            deadline_norm is not None:
        raise _artifact_match_error("deadline missing from artifact")
    if "decisionTime" in base["verifiedFields"]:
        export_decision = _parse_export_timestamp(
            export, "decisionAt", required=False)
        if export_decision is None or \
                export_decision.isoformat() != base["decisionAt"]:
            raise _artifact_match_error("decisionAt")
    if "eligibility" in base["verifiedFields"]:
        eligible = export.get("eligible")
        if isinstance(eligible, dict):
            eligible = eligible.get("eligible")
        if eligible is not True:
            raise _artifact_match_error("eligibility (artifact does not verify eligible=true)")
        export_eligible_games_raw = export.get("eligibleGameIds")
        if export_eligible_games_raw is None:
            raise _artifact_match_error("eligibleGameIds missing from artifact")
        try:
            export_eligible_games = sorted(parse_game_ids(export_eligible_games_raw))
        except ValueError as error:
            raise DecisionEvidenceError(
                f"evidence artifact eligibleGameIds invalid: {error}",
                code="EVIDENCE_ARTIFACT_INVALID") from error
        if export_eligible_games != base["gameIds"]:
            raise _artifact_match_error("eligibleGameIds")

    snapshot = export.get("snapshot") if isinstance(export.get("snapshot"), dict) else {}
    export_snapshot_issued = export.get("snapshotIssuedAt") or snapshot.get("forecastIssuedAt")
    snapshot_issued = base.get("snapshotIssuedAt")
    if export_snapshot_issued not in (None, ""):
        try:
            export_snapshot_norm = _parse_ts(
                export_snapshot_issued, "artifact snapshotIssuedAt").isoformat()
        except (TypeError, ValueError) as error:
            raise DecisionEvidenceError(
                "evidence artifact snapshotIssuedAt must be a timezone-qualified ISO 8601 timestamp",
                code="EVIDENCE_ARTIFACT_INVALID") from error
        if snapshot_issued is not None and snapshot_issued != export_snapshot_norm:
            raise _artifact_match_error("snapshotIssuedAt")
        snapshot_issued = export_snapshot_norm
    export_forecast_ids_raw = export.get("forecastIds")
    if export_forecast_ids_raw is None:
        export_forecast_ids_raw = snapshot.get("forecastIds")
    forecast_ids = base.get("forecastIds")
    if export_forecast_ids_raw is not None:
        try:
            export_forecast_ids = _normalize_forecast_ids(export_forecast_ids_raw)
        except DecisionEvidenceError as error:
            raise DecisionEvidenceError(
                f"evidence artifact forecastIds invalid: {error}",
                code="EVIDENCE_ARTIFACT_INVALID") from error
        if forecast_ids is not None and forecast_ids != export_forecast_ids:
            raise _artifact_match_error("forecastIds")
        forecast_ids = export_forecast_ids

    tipoff_at = base.get("tipoffAt")
    export_tipoff_raw = export.get("tipoffAt") or snapshot.get("tipoffAt")
    if export_tipoff_raw not in (None, ""):
        try:
            export_tipoff = _parse_ts(
                export_tipoff_raw, "artifact tipoffAt").isoformat()
        except (TypeError, ValueError) as error:
            raise DecisionEvidenceError(
                "evidence artifact tipoffAt must be a timezone-qualified ISO 8601 timestamp",
                code="EVIDENCE_ARTIFACT_INVALID") from error
        if tipoff_at is not None and tipoff_at != export_tipoff:
            raise _artifact_match_error("tipoffAt")
        tipoff_at = export_tipoff
    if tipoff_at is not None:
        decision_dt = _parse_ts(base["decisionAt"], "decisionAt")
        if decision_dt >= _parse_ts(tipoff_at, "tipoffAt"):
            raise DecisionEvidenceError(
                "evidence decisionAt is at or after tipoff; an after-tip "
                "claimed decision cannot be contemporaneous evidence",
                code="EVIDENCE_CLAIMED_AT_OR_AFTER_TIPOFF")

    retention_raw = (export.get("retentionExpiresAt")
                     if export.get("retentionExpiresAt") not in (None, "")
                     else record.get("retentionExpiresAt"))
    retention_norm = None
    if retention_raw not in (None, ""):
        try:
            retention_dt = _parse_ts(retention_raw, "retentionExpiresAt")
        except (TypeError, ValueError) as error:
            raise DecisionEvidenceError(
                "evidence retentionExpiresAt must be a timezone-qualified ISO 8601 timestamp",
                code="EVIDENCE_RECORD_INVALID") from error
        retention_norm = retention_dt.isoformat()
        if retention_dt <= imported_dt:
            raise DecisionEvidenceError(
                f"evidence retention expired at {retention_norm} before "
                f"import time {imported_dt.isoformat()}",
                code="EVIDENCE_RETENTION_EXPIRED")
    return {
        "structurallyValid": True,
        "structuralStatus": "structurally_valid",
        "verified": False,
        "status": "self_reported_unverified",
        "verificationStatus": "self_reported_unverified",
        "method": "inline_export_structural_only",
        "channel": channel,
        "adapter": None,
        "sourceIdentity": source_identity,
        "artifactDigest": artifact_digest,
        "artifactPath": artifact_path,
        "blockers": list(dict.fromkeys(structural_blockers)),
        "synthetic": synthetic,
        "fixtureOnly": bool(synthetic),
        "claimedPublishedAt": published_dt.isoformat(),
        "timestampMethod": timestamp_method,
        "timestampMethodSupported": timestamp_method_supported,
        "verifiedSourcePublishedAt": None,
        "publishedAt": None,
        "observedAt": None,
        "retentionExpiresAt": retention_norm,
        "snapshotIssuedAt": snapshot_issued,
        "forecastIds": forecast_ids,
        "tipoffAt": tipoff_at,
        "season": season,
        "matchupId": matchup_id,
        "deadline": deadline_norm,
        "export": export,
    }


def _disposition_defaults(base, *, channel=None):
    return {
        "contractVersion": EVIDENCE_VERIFICATION_VERSION,
        "verifierVersion": VERIFIER_VERSION,
        "structurallyValid": False,
        "structuralStatus": "not_evaluated",
        "independentVerified": False,
        "metadataVerified": False,
        "verified": False,
        "status": "self_reported_unverified",
        "verificationStatus": "self_reported_unverified",
        "verificationResult": "not_evaluated",
        "sourceRecordId": None,
        "captureId": None,
        "providerProof": None,
        "artifactDigest": None,
        "publishedAt": None,
        "observedAt": None,
        "claimedObservedAt": base.get("observedAt"),
        "claimedPublishedAt": base.get("observedAt"),
        "verifiedAt": None,
        "importedAt": base.get("_importedAt"),
        "method": "claim_only_declaration",
        "channel": channel,
        "adapter": None,
        "blockers": [],
        "fixtureOnly": False,
        "synthetic": False,
        "sourceIdentity": {
            "source": base["source"],
            "sourceEvidenceId": base["sourceEvidenceId"],
            "channel": channel,
        },
        "captureManifest": None,
        "verifiedSourcePublishedAt": None,
        "timestampMethod": None,
        "retentionExpiresAt": base.get("retentionExpiresAt"),
        "snapshotIssuedAt": base.get("snapshotIssuedAt"),
        "forecastIds": base.get("forecastIds"),
        "tipoffAt": base.get("tipoffAt"),
        "season": base.get("season"),
        "matchupId": base.get("matchupId"),
        "deadline": base.get("deadline"),
    }


def _normalize_disposition(result, *, base, imported_at):
    disposition = _disposition_defaults(base)
    disposition.update(result if isinstance(result, dict) else {})
    for key in ("structurallyValid", "independentVerified", "fixtureOnly",
                "synthetic"):
        disposition[key] = bool(disposition.get(key))
    blockers = []
    for code in disposition.get("blockers") or []:
        text = str(code).strip()
        if text and text not in blockers:
            blockers.append(text)
    if disposition["fixtureOnly"]:
        disposition["synthetic"] = True
        if "FIXTURE_ONLY_NOT_AUTHORITATIVE" not in blockers:
            blockers.append("FIXTURE_ONLY_NOT_AUTHORITATIVE")
        if "SYNTHETIC_FIXTURE_MARKER" not in blockers:
            blockers.append("SYNTHETIC_FIXTURE_MARKER")
    disposition["blockers"] = blockers
    if disposition.get("structuralStatus") in (None, ""):
        disposition["structuralStatus"] = (
            "structurally_valid" if disposition["structurallyValid"]
            else "not_evaluated")
    digest = disposition.get("artifactDigest")
    if isinstance(digest, str):
        disposition["artifactDigest"] = digest.lower()
    source_identity = disposition.get("sourceIdentity")
    if not isinstance(source_identity, dict):
        source_identity = {}
    source_identity = dict(source_identity)
    source_identity.setdefault("source", base["source"])
    source_identity.setdefault("sourceEvidenceId", base["sourceEvidenceId"])
    if disposition.get("channel") is not None:
        source_identity.setdefault("channel", disposition.get("channel"))
    if disposition.get("captureId") is not None:
        source_identity.setdefault("captureId", disposition.get("captureId"))
    if disposition.get("sourceRecordId") is not None:
        source_identity.setdefault("sourceRecordId", disposition.get("sourceRecordId"))
    elif source_identity.get("sourceRecordId"):
        disposition["sourceRecordId"] = source_identity.get("sourceRecordId")
    if disposition.get("providerProof") is not None:
        source_identity.setdefault("providerProofPresent", True)
    if disposition.get("captureManifest") is not None:
        source_identity.setdefault("captureManifestVersion",
                                   disposition["captureManifest"].get("manifestVersion")
                                   if isinstance(disposition["captureManifest"], dict)
                                   else None)
    disposition["sourceIdentity"] = source_identity
    published = disposition.get("publishedAt")
    if published not in (None, ""):
        try:
            disposition["publishedAt"] = _parse_ts(
                published, "publishedAt").isoformat()
        except (TypeError, ValueError) as error:
            raise DecisionEvidenceError(
                "verifier disposition publishedAt must be ISO 8601",
                code="EVIDENCE_VERIFIER_INVALID") from error
    observed = disposition.get("observedAt")
    if observed not in (None, ""):
        try:
            disposition["observedAt"] = _parse_ts(
                observed, "observedAt").isoformat()
        except (TypeError, ValueError) as error:
            raise DecisionEvidenceError(
                "verifier disposition observedAt must be ISO 8601",
                code="EVIDENCE_VERIFIER_INVALID") from error
    verified_at = disposition.get("verifiedAt")
    if verified_at not in (None, ""):
        try:
            disposition["verifiedAt"] = _parse_ts(
                verified_at, "verifiedAt").isoformat()
        except (TypeError, ValueError) as error:
            raise DecisionEvidenceError(
                "verifier disposition verifiedAt must be ISO 8601",
                code="EVIDENCE_VERIFIER_INVALID") from error
    elif disposition["independentVerified"]:
        disposition["verifiedAt"] = imported_at
    if "metadataVerified" not in (result or {}):
        disposition["metadataVerified"] = bool(
            disposition.get("independentVerified"))
    if disposition.get("method") in (None, ""):
        disposition["method"] = "claim_only_declaration"
    if disposition.get("adapter") in (None, ""):
        disposition["adapter"] = disposition.get("method")
    digest = disposition.get("artifactDigest")
    if disposition["independentVerified"]:
        if not (isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)):
            disposition["independentVerified"] = False
            if "ARTIFACT_DIGEST_MISSING" not in blockers:
                disposition["blockers"].append("ARTIFACT_DIGEST_MISSING")
        if not disposition.get("sourceRecordId"):
            disposition["independentVerified"] = False
            if "SOURCE_RECORD_IDENTITY_MISSING" not in disposition["blockers"]:
                disposition["blockers"].append("SOURCE_RECORD_IDENTITY_MISSING")
        if not disposition["structurallyValid"]:
            disposition["independentVerified"] = False
    final_verified = bool(
        disposition["independentVerified"]
        and disposition["structurallyValid"]
        and not disposition["blockers"]
        and not disposition["fixtureOnly"]
        and not disposition["synthetic"])
    disposition["verified"] = final_verified
    if final_verified:
        disposition["status"] = "independently_verified"
        disposition["verificationStatus"] = "independently_verified"
        disposition["verificationResult"] = "independently_verified"
    else:
        disposition["status"] = "self_reported_unverified"
        disposition["verificationStatus"] = "self_reported_unverified"
        result_code = disposition.get("verificationResult")
        if result_code in (None, "", "not_evaluated"):
            if disposition["fixtureOnly"]:
                disposition["verificationResult"] = "fixture_only_metadata_verified"
            elif disposition["structurallyValid"]:
                disposition["verificationResult"] = "structurally_valid_self_reported"
            else:
                disposition["verificationResult"] = "unverified"
    if final_verified:
        observed_time = disposition.get("publishedAt") or disposition.get("observedAt")
        disposition["verifiedSourcePublishedAt"] = observed_time
    else:
        disposition["verifiedSourcePublishedAt"] = None
        if not disposition["verificationResult"]:
            disposition["verificationResult"] = "unverified"
    return disposition


def _infer_structural_channel(timestamp_method, export_kind, record, artifact):
    for value in (
            record.get("channel") if isinstance(record, dict) else None,
            artifact.get("channel") if isinstance(artifact, dict) else None,
            export_kind if export_kind in EVIDENCE_VERIFICATION_CHANNELS else None):
        if value in ("sleeper_official_export", "trusted_retained_artifact"):
            return value
    if isinstance(timestamp_method, str):
        for channel in EVIDENCE_VERIFICATION_CHANNELS:
            if channel in (EVIDENCE_TIMESTAMP_METHODS.get(timestamp_method) or ()):
                return channel
    if export_kind and str(export_kind).startswith("sleeper"):
        return "sleeper_official_export"
    return None


def _capture_registry_disposition(base, record, *, capture_id, imported_at,
                                  trusted_artifact_roots, capture_registry,
                                  inline_artifact=None, declared_structural=None):
    disposition = _disposition_defaults(base)
    blockers = []
    registry_path = _configured_capture_registry(capture_registry)
    manifest = None
    raw_bytes = None
    export = None
    if registry_path is None:
        blockers.extend([INDEPENDENT_SOURCE_UNAVAILABLE,
                         "CAPTURE_REGISTRY_NOT_CONFIGURED"])
        manifest = None
        export = None
        raw_bytes = None
    else:
        capture_id_norm = capture_id
        manifest, raw_bytes, export, capture_blockers = _load_registered_capture(
            registry_path, capture_id_norm)
        blockers.extend(capture_blockers)
    structurally_valid = bool(
        declared_structural and declared_structural.get("structurallyValid"))
    structural_result = dict(declared_structural or {})
    if manifest is not None and export is not None:
        if declared_structural is not None and not declared_structural.get(
                "structurallyValid"):
            for code in declared_structural.get("blockers") or []:
                blockers.append(
                    "CAPTURE_CONTENT_MISMATCH"
                    if code == "EVIDENCE_ARTIFACT_MISMATCH"
                    else "CAPTURE_ARTIFACT_INVALID")
        structural_channel = _infer_structural_channel(
            manifest.get("timestampMethod"), export.get("exportKind"),
            record, inline_artifact)
        # Validate manifest identity/time separately from exported content.
        if manifest.get("source") != base["source"]:
            blockers.append("CAPTURE_IDENTITY_MISMATCH")
        if manifest.get("sourceRecordId") != base["sourceEvidenceId"]:
            blockers.append("CAPTURE_IDENTITY_MISMATCH")
        if manifest.get("captureId") != capture_id:
            blockers.append("CAPTURE_IDENTITY_MISMATCH")
        captured_raw = manifest.get("capturedAt")
        try:
            captured_dt = _parse_ts(captured_raw, "capturedAt")
        except (TypeError, ValueError):
            blockers.append("CAPTURE_MANIFEST_INVALID")
            captured_dt = None
        if captured_dt is not None:
            if captured_dt > _parse_ts(imported_at, "now"):
                blockers.append("CAPTURE_OBSERVED_IN_FUTURE")
        provider_published_norm = None
        provider_published_raw = manifest.get("providerPublishedAt")
        if provider_published_raw not in (None, ""):
            try:
                provider_published_norm = _parse_ts(
                    provider_published_raw,
                    "providerPublishedAt").isoformat()
            except (TypeError, ValueError):
                blockers.append("CAPTURE_MANIFEST_INVALID")
        authenticated = bool(manifest.get("providerPublishedAtAuthenticated"))
        provider_proof = manifest.get("providerProof")
        if authenticated and not provider_proof:
            blockers.append("PROVIDER_PROOF_MISSING")
            authenticated = False
        if authenticated and provider_published_norm and captured_dt is not None:
            if _parse_ts(provider_published_norm, "providerPublishedAt") > captured_dt:
                blockers.append("CAPTURE_TIMESTAMP_INVALID")
        manifest_digest = manifest.get("artifactDigest")
        stored_digest = hashlib.sha256(raw_bytes or b"").hexdigest()
        if not isinstance(manifest_digest, str) or \
                stored_digest != str(manifest_digest).lower():
            if "CAPTURE_DIGEST_MISMATCH" not in blockers:
                blockers.append("CAPTURE_DIGEST_MISMATCH")
        manifest_export_digest = stored_digest
        fixture_only = bool(manifest.get("fixtureOnly")) or bool(
            manifest.get("synthetic"))
        if fixture_only:
            blockers.extend(["FIXTURE_ONLY_NOT_AUTHORITATIVE",
                             "SYNTHETIC_FIXTURE_MARKER"])
        try:
            structural_result = _validate_evidence_export(
                base, export, channel=structural_channel or "sleeper_official_export",
                artifact_digest=manifest_export_digest,
                artifact_path=manifest.get("artifactPath"),
                record=record, imported_dt=_parse_ts(imported_at, "now"))
            structurally_valid = True
            blockers.extend(structural_result.get("blockers") or [])
        except DecisionEvidenceError as error:
            code = getattr(error, "code", "EVIDENCE_ARTIFACT_INVALID")
            if code in ("EVIDENCE_CLAIMED_AT_OR_AFTER_TIPOFF",
                        "EVIDENCE_RETENTION_EXPIRED"):
                raise
            structurally_valid = False
            structural_result = {}
            blockers.append(
                "CAPTURE_IDENTITY_MISMATCH"
                if code == "EVIDENCE_ARTIFACT_MISMATCH"
                else "CAPTURE_ARTIFACT_INVALID")
        # Compare any caller-supplied inline/path artifact to the registry
        # stored content; the registry digest is controlled by capture, not the
        # record.  Matching the registry is what enables metadata verification.
        if inline_artifact is not None and structurally_valid:
            inline_digest = structural_result.get("artifactDigest")
            if inline_digest and inline_digest.lower() != manifest_export_digest.lower():
                blockers.append("CAPTURE_CONTENT_MISMATCH")
                structurally_valid = False
            inline_export = structural_result.get("export")
            if isinstance(inline_export, dict):
                if canonical_compare(inline_export) != canonical_compare(export):
                    blockers.append("CAPTURE_CONTENT_MISMATCH")
                    structurally_valid = False
        if not structural_result.get("structurallyValid"):
            structurally_valid = bool(structural_result.get("structurallyValid"))
        published_at = provider_published_norm if authenticated else None
        observed_at = captured_dt.isoformat() if captured_dt is not None else None
        source_identity = {
            **dict(manifest.get("sourceIdentity") or {}),
            "source": base["source"],
            "sourceEvidenceId": base["sourceEvidenceId"],
            "channel": "configured_capture_registry",
            "provider": manifest.get("provider"),
            "sourceRecordId": manifest.get("sourceRecordId"),
            "captureId": capture_id,
            "captureMethod": manifest.get("captureMethod"),
            "manifestVersion": manifest.get("manifestVersion"),
            "verifierVersion": manifest.get("verifierVersion"),
            "artifactDigest": manifest_export_digest,
            "artifactPath": manifest.get("artifactPath"),
            "actualObservedAt": observed_at,
            "providerPublishedAt": published_at,
            "providerPublishedAtAuthenticated": authenticated,
            "timestampMethod": manifest.get("timestampMethod"),
            "fixtureOnly": fixture_only,
            "synthetic": bool(manifest.get("synthetic")) or fixture_only,
        }
        if authenticated:
            source_identity["providerProof"] = provider_proof
        non_fixture_blockers = [
            code for code in blockers if code not in (
                "FIXTURE_ONLY_NOT_AUTHORITATIVE",
                "SYNTHETIC_FIXTURE_MARKER", "SYNTHETIC_ARTIFACT")]
        independent = bool(
            structurally_valid and not non_fixture_blockers)
        disposition.update({
            "structurallyValid": structurally_valid,
            "structuralStatus": (
                "structurally_valid" if structurally_valid
                else "structurally_invalid"),
            "independentVerified": independent,
            "metadataVerified": independent,
            "sourceRecordId": manifest.get("sourceRecordId"),
            "captureId": capture_id,
            "providerProof": provider_proof if authenticated else None,
            "artifactDigest": manifest_export_digest,
            "publishedAt": published_at,
            "observedAt": observed_at,
            "verifiedAt": imported_at if independent else None,
            "method": "configured_capture_registry_adapter",
            "channel": "configured_capture_registry",
            "adapter": "configured_capture_registry_adapter",
            "blockers": list(dict.fromkeys(blockers)),
            "fixtureOnly": fixture_only,
            "synthetic": bool(manifest.get("synthetic")) or fixture_only,
            "sourceIdentity": source_identity,
            "captureManifest": manifest,
            "verificationResult": (
                "fixture_only_metadata_verified"
                if independent and fixture_only
                else "independently_verified"
                if independent else "capture_registry_unverified"),
            "season": structural_result.get("season", base.get("season")),
            "matchupId": structural_result.get("matchupId", base.get("matchupId")),
            "deadline": structural_result.get("deadline", base.get("deadline")),
            "snapshotIssuedAt": structural_result.get("snapshotIssuedAt", base.get("snapshotIssuedAt")),
            "forecastIds": structural_result.get("forecastIds", base.get("forecastIds")),
            "tipoffAt": structural_result.get("tipoffAt", base.get("tipoffAt")),
            "retentionExpiresAt": structural_result.get("retentionExpiresAt", base.get("retentionExpiresAt")),
        })
        return _normalize_disposition(disposition, base=base,
                                      imported_at=imported_at)
    # Registry unavailable or capture missing: still structurally validate any
    # caller-provided inline/path artifact for diagnostics, but never upgrade.
    if declared_structural is not None:
        disposition.update(declared_structural)
        structural_valid = bool(declared_structural.get("structurallyValid"))
        if structural_valid:
            blockers.extend(declared_structural.get("blockers") or [])
            blockers.extend([INDEPENDENT_SOURCE_UNAVAILABLE,
                             "NO_INDEPENDENT_CAPTURE_PROOF"])
        disposition.update({
            "structurallyValid": structural_valid,
            "structuralStatus": (
                "structurally_valid" if structural_valid else "not_evaluated"),
            "independentVerified": False,
            "sourceRecordId": base["sourceEvidenceId"],
            "captureId": capture_id,
            "artifactDigest": declared_structural.get("artifactDigest"),
            "publishedAt": None,
            "observedAt": None,
            "verifiedAt": None,
            "method": "configured_capture_registry_unavailable",
            "channel": "configured_capture_registry",
            "adapter": None,
            "blockers": list(dict.fromkeys(blockers)),
            "fixtureOnly": bool(declared_structural.get("fixtureOnly")),
            "synthetic": bool(declared_structural.get("synthetic")),
            "sourceIdentity": {
                **dict(declared_structural.get("sourceIdentity") or {}),
                "source": base["source"],
                "sourceEvidenceId": base["sourceEvidenceId"],
                "captureId": capture_id,
                "channel": "configured_capture_registry",
            },
            "verificationResult": "capture_registry_unverified",
            "season": declared_structural.get("season", base.get("season")),
            "matchupId": declared_structural.get("matchupId", base.get("matchupId")),
            "deadline": declared_structural.get("deadline", base.get("deadline")),
            "snapshotIssuedAt": declared_structural.get("snapshotIssuedAt", base.get("snapshotIssuedAt")),
            "forecastIds": declared_structural.get("forecastIds", base.get("forecastIds")),
            "tipoffAt": declared_structural.get("tipoffAt", base.get("tipoffAt")),
            "retentionExpiresAt": declared_structural.get("retentionExpiresAt", base.get("retentionExpiresAt")),
        })
        return _normalize_disposition(disposition, base=base,
                                      imported_at=imported_at)
    disposition.update({
        "structurallyValid": False,
        "structuralStatus": "not_evaluated",
        "independentVerified": False,
        "sourceRecordId": base["sourceEvidenceId"],
        "captureId": capture_id,
        "blockers": list(dict.fromkeys(
            blockers + [INDEPENDENT_SOURCE_UNAVAILABLE,
                        "NO_INDEPENDENT_CAPTURE_PROOF"])),
        "verifiedAt": None,
        "method": "configured_capture_registry_unavailable",
        "channel": "configured_capture_registry",
        "sourceIdentity": {
            "source": base["source"],
            "sourceEvidenceId": base["sourceEvidenceId"],
            "captureId": capture_id,
            "channel": "configured_capture_registry",
        },
        "verificationResult": "capture_registry_unverified",
    })
    return _normalize_disposition(disposition, base=base,
                                  imported_at=imported_at)


def canonical_compare(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _verify_evidence_declaration(base, record, *, imported_at,
                                 trusted_artifact_roots=None,
                                 capture_registry=None, verifier=None):
    """Return a C03 structured verification disposition for one record.

    Structural validation is independent from independent source provenance.
    The default verifier has no real Sleeper Lock-In decision endpoint or
    provider signature, so caller-created inline exports and caller-root
    artifacts remain ``self_reported_unverified`` with
    ``INDEPENDENT_SOURCE_UNAVAILABLE``.  Only a configured capture registry or
    an injected application verifier can establish independent provenance, and
    fixture-only captures are explicitly diagnostic.
    """
    if isinstance(record, dict):
        for key in RECORD_CONFIG_KEYS:
            if key in record:
                raise DecisionEvidenceError(
                    f"evidence record must not configure verification source: {key}",
                    code="EVIDENCE_RECORD_INVALID")
    base = dict(base)
    base["_importedAt"] = imported_at
    imported_dt = _parse_ts(imported_at, "now")
    disposition = _disposition_defaults(base)
    capture_id_raw = record.get("captureId") if isinstance(record, dict) else None
    artifact = record.get("artifact") if isinstance(record, dict) else None
    if capture_id_raw in (None, "") and isinstance(artifact, dict):
        capture_id_raw = artifact.get("captureId")
    capture_id = None
    if capture_id_raw not in (None, ""):
        capture_id = _normalize_capture_id(capture_id_raw)
    if verifier is not None:
        target = getattr(verifier, "verify", verifier)
        if not callable(target):
            raise DecisionEvidenceError(
                "verifier must be callable or expose verify()",
                code="EVIDENCE_VERIFIER_INVALID")
        try:
            result = target(
                record, base=dict(base), imported_at=imported_at,
                artifact_roots=_configured_artifact_roots(trusted_artifact_roots),
                capture_registry=_configured_capture_registry(capture_registry))
        except DecisionEvidenceError:
            raise
        except Exception as error:  # noqa: BLE001 - verifier boundary
            raise DecisionEvidenceError(
                f"external evidence verifier failed: {type(error).__name__}: {error}",
                code="EVIDENCE_VERIFIER_FAILED") from error
        if not isinstance(result, dict):
            raise DecisionEvidenceError(
                "external evidence verifier must return a disposition object",
                code="EVIDENCE_VERIFIER_INVALID")
        required = ("structurallyValid", "independentVerified", "method",
                    "blockers")
        missing = [key for key in required if key not in result]
        if missing:
            raise DecisionEvidenceError(
                "external verifier disposition missing keys: "
                + ", ".join(missing),
                code="EVIDENCE_VERIFIER_INVALID")
        return _normalize_disposition(result, base=base,
                                      imported_at=imported_at)

    declared_structural = None
    inline_artifact = None
    channel = record.get("channel") if isinstance(record, dict) else None
    artifact_dict = artifact if isinstance(artifact, dict) else None
    if artifact is not None and not isinstance(artifact, dict):
        raise DecisionEvidenceError(
            "evidence artifact must be a JSON object",
            code="EVIDENCE_ARTIFACT_INVALID")
    if artifact_dict is not None:
        channel = record.get("channel") or artifact_dict.get("channel")
        if channel == "configured_capture_registry" and capture_id is None:
            channel = None
        if channel not in ("sleeper_official_export",
                           "trusted_retained_artifact"):
            if channel == "configured_capture_registry" and capture_id:
                pass
            else:
                disposition.update({
                    "structurallyValid": False,
                    "structuralStatus": "unsupported_channel",
                    "independentVerified": False,
                    "channel": channel,
                    "sourceIdentity": {
                        "source": base["source"],
                        "sourceEvidenceId": base["sourceEvidenceId"],
                        "channel": channel,
                    },
                    "blockers": ["UNSUPPORTED_EVIDENCE_CHANNEL"],
                    "synthetic": bool(_has_synthetic_marker(artifact_dict)
                                      or _has_synthetic_marker(record)),
                    "fixtureOnly": bool(_has_synthetic_marker(artifact_dict)
                                        or _has_synthetic_marker(record)),
                    "method": "unsupported_evidence_channel",
                    "verificationResult": "unsupported_channel",
                })
                return _normalize_disposition(disposition, base=base,
                                              imported_at=imported_at)
        if capture_id is None:
            if channel == "trusted_retained_artifact":
                export, digest, relative_path = _load_trusted_retained_artifact(
                    artifact_dict, record=record,
                    trusted_artifact_roots=trusted_artifact_roots)
            else:
                export = artifact_dict
                canonical_bytes = json.dumps(
                    export, sort_keys=True, separators=(",", ":"),
                    allow_nan=False).encode()
                digest = hashlib.sha256(canonical_bytes).hexdigest()
                declared_digest = record.get("artifactSha256")
                if declared_digest not in (None, ""):
                    if not isinstance(declared_digest, str) or \
                            digest.lower() != declared_digest.strip().lower():
                        raise DecisionEvidenceError(
                            "evidence artifactSha256 does not match the inline artifact",
                            code="EVIDENCE_ARTIFACT_DIGEST_MISMATCH")
                relative_path = None
            declared_structural = _validate_evidence_export(
                base, export, channel=channel, artifact_digest=digest,
                artifact_path=relative_path, record=record,
                imported_dt=imported_dt)
            inline_artifact = (
                {"digest": digest, "path": relative_path,
                 "artifact": artifact_dict, "export": export})
            if capture_id is None:
                structural = dict(declared_structural)
                blockers = list(structural.get("blockers") or [])
                synthetic = bool(structural.get("synthetic"))
                if synthetic:
                    method = "rejected_synthetic_artifact"
                    result_code = "synthetic_artifact_rejected"
                elif channel == "trusted_retained_artifact":
                    method = "retained_artifact_path_structural_only"
                    result_code = "structurally_valid_self_reported"
                    blockers.append("CALLER_CHOSEN_ARTIFACT_ROOT_ONLY")
                else:
                    method = "inline_export_structural_only"
                    result_code = "structurally_valid_self_reported"
                    blockers.append("UNVERIFIED_INLINE_EXPORT")
                    if structural.get("timestampMethodSupported"):
                        blockers.append("PROVIDER_TIMESTAMP_UNVERIFIED")
                blockers.append(INDEPENDENT_SOURCE_UNAVAILABLE)
                disposition.update(structural)
                disposition.update({
                    "independentVerified": False,
                    "verified": False,
                    "status": "self_reported_unverified",
                    "verificationStatus": "self_reported_unverified",
                    "method": method,
                    "adapter": None,
                    "blockers": list(dict.fromkeys(blockers)),
                    "fixtureOnly": bool(synthetic),
                    "synthetic": synthetic,
                    "publishedAt": None,
                    "observedAt": None,
                    "verifiedAt": None,
                    "sourceRecordId": base["sourceEvidenceId"],
                    "sourceIdentity": {
                        **dict(structural.get("sourceIdentity") or {}),
                        "sourceRecordId": base["sourceEvidenceId"],
                        "unverifiedReason": method,
                    },
                    "verificationResult": result_code,
                    "verifiedSourcePublishedAt": None,
                    "season": structural.get("season", base.get("season")),
                    "matchupId": structural.get("matchupId", base.get("matchupId")),
                    "deadline": structural.get("deadline", base.get("deadline")),
                    "snapshotIssuedAt": structural.get("snapshotIssuedAt", base.get("snapshotIssuedAt")),
                    "forecastIds": structural.get("forecastIds", base.get("forecastIds")),
                    "tipoffAt": structural.get("tipoffAt", base.get("tipoffAt")),
                    "retentionExpiresAt": structural.get("retentionExpiresAt", base.get("retentionExpiresAt")),
                })
                return _normalize_disposition(disposition, base=base,
                                              imported_at=imported_at)
        elif capture_id is not None and channel in (
                "sleeper_official_export", "trusted_retained_artifact"):
            # Inline/path artifact plus capture reference: structural validate
            # caller input for diagnostics, then cross-check against registry.
            if channel == "trusted_retained_artifact":
                try:
                    export, digest, relative_path = _load_trusted_retained_artifact(
                        artifact_dict, record=record,
                        trusted_artifact_roots=trusted_artifact_roots)
                    declared_structural = _validate_evidence_export(
                        base, export, channel=channel, artifact_digest=digest,
                        artifact_path=relative_path, record=record,
                        imported_dt=imported_dt)
                    inline_artifact = {"digest": digest, "path": relative_path,
                                       "artifact": artifact_dict,
                                       "export": export}
                except DecisionEvidenceError as error:
                    declared_structural = {
                        "structurallyValid": False,
                        "structuralStatus": "structurally_invalid",
                        "blockers": [getattr(error, "code",
                                             "EVIDENCE_ARTIFACT_INVALID")],
                    }
            else:
                try:
                    export = artifact_dict
                    digest = hashlib.sha256(json.dumps(
                        export, sort_keys=True, separators=(",", ":"),
                        allow_nan=False).encode()).hexdigest()
                    declared_structural = _validate_evidence_export(
                        base, export, channel=channel, artifact_digest=digest,
                        artifact_path=None, record=record,
                        imported_dt=imported_dt)
                    inline_artifact = {"digest": digest, "path": None,
                                       "artifact": artifact_dict,
                                       "export": export}
                except DecisionEvidenceError as error:
                    declared_structural = {
                        "structurallyValid": False,
                        "structuralStatus": "structurally_invalid",
                        "blockers": [getattr(error, "code",
                                             "EVIDENCE_ARTIFACT_INVALID")],
                    }
    if capture_id is not None:
        return _capture_registry_disposition(
            base, record, capture_id=capture_id, imported_at=imported_at,
            trusted_artifact_roots=trusted_artifact_roots,
            capture_registry=capture_registry,
            inline_artifact=inline_artifact,
            declared_structural=declared_structural)

    if artifact_dict is None:
        synthetic = bool(_has_synthetic_marker(record))
        blockers = ["NO_BACKING_ARTIFACT"]
        if synthetic and "SYNTHETIC_FIXTURE_MARKER" not in blockers:
            blockers.append("SYNTHETIC_FIXTURE_MARKER")
        disposition.update({
            "structurallyValid": False,
            "structuralStatus": "no_export_artifact",
            "independentVerified": False,
            "method": "claim_only_declaration",
            "channel": record.get("channel") if isinstance(
                record.get("channel"), str) else None,
            "blockers": blockers,
            "synthetic": synthetic,
            "fixtureOnly": synthetic,
            "sourceIdentity": {
                "source": base["source"],
                "sourceEvidenceId": base["sourceEvidenceId"],
                "channel": record.get("channel") if isinstance(
                    record.get("channel"), str) else None,
                "unverifiedReason": "claim_only_declaration",
            },
            "verificationResult": "claim_only_unverified",
        })
        return _normalize_disposition(disposition, base=base,
                                      imported_at=imported_at)
    raise DecisionEvidenceError(
        "evidence artifact could not be resolved structurally",
        code="EVIDENCE_ARTIFACT_INVALID")


def _normalize_evidence_record(record, *, imported_at=None,
                               trusted_artifact_roots=None,
                               capture_registry=None, verifier=None,
                               disposition_only=False):
    if not isinstance(record, dict):
        raise DecisionEvidenceError(
            "evidence record must be a JSON object", code="EVIDENCE_RECORD_INVALID")
    version = record.get("evidenceVersion") or EVIDENCE_RECORD_VERSION
    if version not in (EVIDENCE_RECORD_VERSION, *LEGACY_EVIDENCE_RECORD_VERSIONS):
        raise DecisionEvidenceError(
            f"evidenceVersion must be {EVIDENCE_RECORD_VERSION}",
            code="EVIDENCE_RECORD_INVALID")
    source = _require_evidence_text(record, "source")
    if source not in AUTHORITATIVE_EVIDENCE_SOURCES:
        raise DecisionEvidenceError(
            f"source {source!r} is not an authoritative evidence source",
            code="EVIDENCE_SOURCE_NOT_AUTHORITATIVE")
    if ":" in source:
        raise DecisionEvidenceError(
            "source cannot contain ':'", code="EVIDENCE_RECORD_INVALID")
    source_id = _require_evidence_text(record, "sourceEvidenceId")
    evidence_type = _require_evidence_text(
        record, "evidenceType", default="lock_in_decision")
    observed_raw = record.get("sourcePublishedAt")
    if observed_raw in (None, ""):
        observed_raw = record.get("observedAt")
    if observed_raw in (None, ""):
        raise DecisionEvidenceError(
            "evidence observedAt must be a timezone-qualified ISO 8601 timestamp",
            code="EVIDENCE_RECORD_INVALID")
    try:
        observed_dt = _parse_ts(observed_raw, "observedAt")
    except (TypeError, ValueError) as error:
        raise DecisionEvidenceError(
            "evidence observedAt must be a timezone-qualified ISO 8601 timestamp",
            code="EVIDENCE_RECORD_INVALID") from error
    observed_norm = observed_dt.isoformat()
    if record.get("observedAt") not in (None, "") and \
            record.get("sourcePublishedAt") not in (None, ""):
        try:
            claimed_observed = _parse_ts(record.get("observedAt"), "observedAt")
        except (TypeError, ValueError) as error:
            raise DecisionEvidenceError(
                "evidence observedAt must be a timezone-qualified ISO 8601 timestamp",
                code="EVIDENCE_RECORD_INVALID") from error
        if claimed_observed.isoformat() != observed_norm:
            raise DecisionEvidenceError(
                "evidence observedAt and sourcePublishedAt disagree",
                code="EVIDENCE_RECORD_INVALID")
    decision_dt = _require_evidence_timestamp(record, "decisionAt")
    decision_norm = decision_dt.isoformat()
    if decision_dt > observed_dt:
        raise DecisionEvidenceError(
            "evidence observedAt cannot precede decisionAt; a source cannot "
            "observe a decision before it was made",
            code="EVIDENCE_OBSERVED_BEFORE_DECISION",
        )
    league = _require_evidence_text(record, "leagueId")
    roster = _require_evidence_text(record, "rosterId")
    player = _require_evidence_text(record, "playerId")
    try:
        week = _positive_week(record.get("week"))
    except ValueError as error:
        raise DecisionEvidenceError(
            "evidence week must be a positive integer",
            code="EVIDENCE_RECORD_INVALID") from error
    try:
        game_ids = sorted(parse_game_ids(record.get("gameIds")))
    except ValueError as error:
        raise DecisionEvidenceError(
            f"evidence gameIds invalid: {error}",
            code="EVIDENCE_RECORD_INVALID") from error
    try:
        score = _finite_score(record.get("scoreToBeat"))
    except ValueError as error:
        raise DecisionEvidenceError(
            "evidence scoreToBeat must be a finite number",
            code="EVIDENCE_RECORD_INVALID") from error
    if record.get("availableScore") not in (None, ""):
        try:
            available = _finite_score(record.get("availableScore"))
        except ValueError as error:
            raise DecisionEvidenceError(
                "evidence availableScore must be a finite number",
                code="EVIDENCE_RECORD_INVALID") from error
        if available != score:
            raise DecisionEvidenceError(
                "evidence availableScore does not match scoreToBeat",
                code="EVIDENCE_RECORD_INVALID")
    try:
        action = _normalize_action(record.get("action"))
    except ValueError as error:
        raise DecisionEvidenceError(
            f"evidence action invalid: {error}",
            code="EVIDENCE_RECORD_INVALID") from error
    if record.get("choice") not in (None, ""):
        try:
            choice = _normalize_action(record.get("choice"))
        except ValueError as error:
            raise DecisionEvidenceError(
                f"evidence choice invalid: {error}",
                code="EVIDENCE_RECORD_INVALID") from error
        if choice != action:
            raise DecisionEvidenceError(
                "evidence choice does not match action",
                code="EVIDENCE_RECORD_INVALID")
    deadline_norm = None
    if record.get("deadline") is not None:
        deadline_dt = _require_evidence_timestamp(record, "deadline")
        deadline_norm = deadline_dt.isoformat()
        if decision_dt > deadline_dt:
            raise DecisionEvidenceError(
                "evidence decisionAt cannot be after deadline",
                code="EVIDENCE_RECORD_INVALID")
    try:
        season = _normalize_season_value(record.get("season"), "season")
    except ValueError as error:
        raise DecisionEvidenceError(
            f"evidence season invalid: {error}",
            code="EVIDENCE_RECORD_INVALID") from error
    matchup_id = None
    if record.get("matchupId") not in (None, ""):
        matchup_id = _require_evidence_text(record, "matchupId")
    score_source = None
    eligibility_source = None
    if record.get("scoreSource") not in (None, ""):
        score_source = _validate_source(record.get("scoreSource"), "scoreSource")
    if record.get("eligibilitySource") not in (None, ""):
        eligibility_source = _validate_source(
            record.get("eligibilitySource"), "eligibilitySource")
    raw_fields = record.get("verifiedFields")
    if raw_fields is None:
        raw_fields = ["score", "eligibility"]
    if not isinstance(raw_fields, (list, tuple)) or not raw_fields:
        raise DecisionEvidenceError(
            "verifiedFields must be a non-empty list",
            code="EVIDENCE_RECORD_INVALID")
    verified_fields = []
    for field in raw_fields:
        if field not in VERIFIED_FIELDS:
            raise DecisionEvidenceError(
                f"verifiedFields entry {field!r} must be one of: "
                f"{', '.join(VERIFIED_FIELDS)}",
                code="EVIDENCE_RECORD_INVALID")
        if field not in verified_fields:
            verified_fields.append(field)
    detail = record.get("detail")
    if detail is not None and not isinstance(detail, dict):
        raise DecisionEvidenceError(
            "detail must be a JSON object when supplied",
            code="EVIDENCE_RECORD_INVALID")
    snapshot_issued_norm = None
    if record.get("snapshotIssuedAt") not in (None, ""):
        try:
            snapshot_issued_norm = _parse_ts(
                record.get("snapshotIssuedAt"), "snapshotIssuedAt").isoformat()
        except (TypeError, ValueError) as error:
            raise DecisionEvidenceError(
                "evidence snapshotIssuedAt must be a timezone-qualified ISO 8601 timestamp",
                code="EVIDENCE_RECORD_INVALID") from error
    forecast_ids = _normalize_forecast_ids(record.get("forecastIds"))
    if record.get("snapshot") is not None and isinstance(record.get("snapshot"), dict):
        snapshot = record["snapshot"]
        if snapshot_issued_norm is None and snapshot.get("forecastIssuedAt") not in (None, ""):
            try:
                snapshot_issued_norm = _parse_ts(
                    snapshot.get("forecastIssuedAt"),
                    "snapshotIssuedAt").isoformat()
            except (TypeError, ValueError) as error:
                raise DecisionEvidenceError(
                    "evidence snapshotIssuedAt must be a timezone-qualified ISO 8601 timestamp",
                    code="EVIDENCE_RECORD_INVALID") from error
        if forecast_ids is None and snapshot.get("forecastIds") is not None:
            forecast_ids = _normalize_forecast_ids(snapshot.get("forecastIds"))
    tipoff_norm = None
    if record.get("tipoffAt") not in (None, ""):
        try:
            tipoff_norm = _parse_ts(record.get("tipoffAt"), "tipoffAt").isoformat()
        except (TypeError, ValueError) as error:
            raise DecisionEvidenceError(
                "evidence tipoffAt must be a timezone-qualified ISO 8601 timestamp",
                code="EVIDENCE_RECORD_INVALID") from error
        if decision_dt >= _parse_ts(tipoff_norm, "tipoffAt"):
            raise DecisionEvidenceError(
                "evidence decisionAt is at or after tipoff; an after-tip "
                "claimed decision cannot be contemporaneous evidence",
                code="EVIDENCE_CLAIMED_AT_OR_AFTER_TIPOFF")
    retention_norm = _normalize_evidence_timestamp_optional(
        record, "retentionExpiresAt")
    base = {
        "evidenceVersion": EVIDENCE_RECORD_VERSION,
        "declaredEvidenceVersion": version,
        "evidenceType": evidence_type,
        "source": source,
        "sourceEvidenceId": source_id,
        "observedAt": observed_norm,
        "claimedSourcePublishedAt": observed_norm,
        "decisionAt": decision_norm,
        "leagueId": league,
        "rosterId": roster,
        "season": season,
        "matchupId": matchup_id,
        "week": week,
        "playerId": player,
        "gameIds": game_ids,
        "scoreToBeat": score,
        "action": action,
        "deadline": deadline_norm,
        "snapshotIssuedAt": snapshot_issued_norm,
        "forecastIds": forecast_ids,
        "tipoffAt": tipoff_norm,
        "retentionExpiresAt": retention_norm,
        "scoreSource": score_source,
        "eligibilitySource": eligibility_source,
        "verifiedFields": verified_fields,
        "detail": detail,
    }
    if imported_at is None:
        imported_at = _now_iso()
    elif not isinstance(imported_at, str):
        imported_at = _now_iso(imported_at)
    verification = _verify_evidence_declaration(
        base, record, imported_at=imported_at,
        trusted_artifact_roots=trusted_artifact_roots,
        capture_registry=capture_registry, verifier=verifier)
    if disposition_only:
        return {
            **verification,
            "evidenceId": f"{source}:{source_id}",
            "source": source,
            "sourceEvidenceId": source_id,
            "claimedSourcePublishedAt": observed_norm,
            "claimedObservedAt": observed_norm,
            "importedAt": imported_at,
        }
    # A captured/export artifact may supply optional identity fields or
    # snapshot binding; unverified declarations still retain any structurally
    # validated binding for provenance/diagnostics.
    for key in ("season", "matchupId", "deadline", "snapshotIssuedAt",
                "forecastIds", "tipoffAt", "retentionExpiresAt"):
        base[key] = verification.get(key, base.get(key)) if key in verification else base.get(key)
    ret_norm = verification.get("retentionExpiresAt")
    if retained := base.get("retentionExpiresAt"):
        if ret_norm is None:
            ret_norm = retained
    if ret_norm is not None and verification.get("verified"):
        if _parse_ts(ret_norm, "retentionExpiresAt") <= _parse_ts(imported_at, "now"):
            raise DecisionEvidenceError(
                f"evidence retention expired at {ret_norm} before import time {imported_at}",
                code="EVIDENCE_RETENTION_EXPIRED")
    verified = bool(verification.get("verified"))
    verification_status = verification.get("status") or (
        "independently_verified" if verified else "self_reported_unverified")
    blockers = list(dict.fromkeys(verification.get("blockers") or []))
    if not verified and "NO_BACKING_ARTIFACT" not in blockers and \
            verification.get("method") == "claim_only_declaration":
        blockers.insert(0, "NO_BACKING_ARTIFACT")
    source_identity = verification.get("sourceIdentity") or {}
    artifact_digest = verification.get("artifactDigest")
    structural_status = verification.get("structuralStatus") or (
        "structurally_valid" if verification.get("structurallyValid")
        else "not_evaluated")
    verification_result = verification.get("verificationResult") or (
        "independently_verified" if verified
        else "structurally_valid_self_reported"
        if verification.get("structurallyValid") else "unverified")
    capture_id = verification.get("captureId")
    provider_published_at = verification.get("publishedAt")
    actual_observed_at = verification.get("observedAt")
    fixture_only = bool(verification.get("fixtureOnly"))
    provider_proof = verification.get("providerProof")
    capture_manifest = verification.get("captureManifest")
    independent_verified = bool(verification.get("independentVerified"))
    verified_at = (
        verification.get("verifiedAt")
        if independent_verified and verification.get("verifiedAt")
        else None)
    normalized_verification = {
        "contractVersion": EVIDENCE_VERIFICATION_VERSION,
        "verifierVersion": verification.get("verifierVersion") or VERIFIER_VERSION,
        "status": verification_status,
        "verified": verified,
        "structurallyValid": bool(verification.get("structurallyValid")),
        "structuralStatus": structural_status,
        "independentVerified": independent_verified,
        "metadataVerified": bool(verification.get("metadataVerified")),
        "verificationResult": verification_result,
        "sourceRecordId": verification.get("sourceRecordId"),
        "captureId": capture_id,
        "providerProof": provider_proof,
        "method": verification.get("method") or (
            "independently_verified" if verified else "claim_only_declaration"),
        "channel": verification.get("channel"),
        "adapter": verification.get("adapter"),
        "importerObservedAt": imported_at,
        "claimedSourcePublishedAt": observed_norm,
        "claimedObservedAt": observed_norm,
        "publishedAt": provider_published_at,
        "observedAt": actual_observed_at,
        "actualObservedAt": actual_observed_at,
        "verifiedAt": verified_at,
        "verifiedSourcePublishedAt": verification.get("verifiedSourcePublishedAt"),
        "sourceIdentity": source_identity,
        "artifactDigest": artifact_digest,
        "synthetic": bool(verification.get("synthetic")),
        "fixtureOnly": fixture_only,
        "retentionExpiresAt": ret_norm,
        "blockers": blockers,
        "verificationBlockers": blockers,
        "captureManifest": capture_manifest,
    }
    normalized = {
        **base,
        "evidenceVersion": EVIDENCE_RECORD_VERSION,
        "evidenceVerificationContractVersion": EVIDENCE_VERIFICATION_VERSION,
        "verificationStatus": verification_status,
        "verificationResult": verification_result,
        "verificationMethod": normalized_verification["method"],
        "structuralStatus": structural_status,
        "structurallyValid": bool(verification.get("structurallyValid")),
        "independentVerified": independent_verified,
        "metadataVerified": bool(verification.get("metadataVerified")),
        "sourceIdentity": source_identity,
        "artifactDigest": artifact_digest,
        "verificationBlockers": blockers,
        "verifiedSourcePublishedAt": verification.get("verifiedSourcePublishedAt"),
        "verifiedAt": verified_at,
        "providerPublishedAt": provider_published_at,
        "actualObservedAt": actual_observed_at,
        "captureId": capture_id,
        "providerProof": provider_proof,
        "captureManifest": capture_manifest,
        "fixtureOnly": fixture_only,
        "synthetic": bool(verification.get("synthetic")),
        "verificationDisposition": verification,
        "verification": normalized_verification,
    }
    declaration_payload = {
        key: normalized.get(key) for key in (
            "evidenceVersion", "evidenceType", "source", "sourceEvidenceId",
            "observedAt", "decisionAt", "leagueId", "rosterId", "season",
            "matchupId", "week", "playerId", "gameIds", "scoreToBeat",
            "action", "deadline", "snapshotIssuedAt", "forecastIds",
            "tipoffAt", "retentionExpiresAt", "scoreSource",
            "eligibilitySource", "verifiedFields", "detail", "channel",
        )
    }
    declaration_payload["channel"] = verification.get("channel")
    declaration_payload["artifactDigest"] = artifact_digest
    declaration_payload["captureId"] = capture_id
    evidence_id = f"{source}:{source_id}"
    return {
        **normalized,
        "evidenceId": evidence_id,
        "payloadHash": _sha256_canonical(declaration_payload),
        "verified": verified,
    }


def verify_evidence_record(record, *, now=None, artifact_roots=None,
                           capture_registry=None, verifier=None):
    """Public C03 verifier interface returning a structured disposition.

    Consumes the same inline/path/capture JSON declarations as
    :func:`import_evidence_batch` without writing to a database.  The record
    never selects the registry/verifier; those come only from trusted caller
    configuration (or environment for the registry).  Required disposition
    keys: ``structurallyValid``, ``independentVerified``, ``sourceRecordId``,
    ``captureId``, ``artifactDigest``, ``publishedAt``, ``observedAt``,
    ``verifiedAt``, ``method``, ``blockers`` and ``fixtureOnly``.
    """
    return _normalize_evidence_record(
        record, imported_at=now, trusted_artifact_roots=artifact_roots,
        capture_registry=capture_registry, verifier=verifier,
        disposition_only=True)


def independent_source_verification_status():
    """Machine-readable C03 source capability/blocker summary for consumers.

    There is no actual Sleepers Lock-In decision-record endpoint or provider
    signature available in this environment; production workflows must keep
    ordinary local decisions usable while reporting precise unavailable
    evidence instead of inventing a provider protocol.
    """
    registry = os.environ.get(CAPTURE_REGISTRY_ENV, "").strip() or None
    return {
        "contractVersion": EVIDENCE_VERIFICATION_VERSION,
        "recordVersion": EVIDENCE_RECORD_VERSION,
        "decisionEvidenceVersion": EVIDENCE_VERSION,
        "verifierVersion": VERIFIER_VERSION,
        "captureManifestVersion": CAPTURE_MANIFEST_VERSION,
        "supportedChannels": list(EVIDENCE_VERIFICATION_CHANNELS),
        "directProviderRetrieval": {
            "sleeper": {
                "available": False,
                "status": "unavailable",
                "blocker": INDEPENDENT_SOURCE_UNAVAILABLE,
                "reason": (
                    "Sleeper API exposes league/roster/matchup state but no "
                    "authenticated Lock-In decision-record retrieval endpoint "
                    "or provider-issued export signature; do not treat "
                    "caller-created export labels/timestamps as proof"),
            },
        },
        "configuredCaptureRegistry": {
            "environment": CAPTURE_REGISTRY_ENV,
            "configured": bool(registry),
            "fixtureOnlyCaptureDiagnostic": True,
        },
        "inlineAndPathImport": {
            "structuralValidationAvailable": True,
            "defaultIndependentVerified": False,
            "defaultDisposition": "self_reported_unverified",
            "blocker": INDEPENDENT_SOURCE_UNAVAILABLE,
        },
        "fixtureOnlyCountsTowardRealGates": False,
        "ordinaryDecisionRecordingUnaffected": True,
    }


def list_evidence_migration_audit(db, *, decision_id=None, evidence_id=None):
    """Return append-only C03 migration audit rows for C04/C05 consumers."""
    try:
        exists = bool(db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='lock_in_evidence_migration_audit'").fetchone())
    except sqlite3.OperationalError:
        exists = False
    if not exists:
        return {"count": 0, "rows": []}
    clauses = []
    args = []
    if decision_id is not None:
        clauses.append("object_type='decision_evidence' AND object_id=?")
        args.append(_text_id(decision_id, "decisionId"))
    if evidence_id is not None:
        clauses.append("object_type='evidence_record' AND object_id=?")
        args.append(_text_id(evidence_id, "evidenceId"))
    query = (
        "SELECT audit_id, object_type, object_id, object_revision, "
        "previous_contract_version, previous_evidence_version, "
        "previous_verification_status, previous_verification_method, "
        "previous_verified, previous_evidence_class, "
        "previous_authoritative_verified, previous_payload, "
        "previous_payload_sha256, previous_source_identity, "
        "previous_artifact_digest, previous_blockers, audit_detail, "
        "migrated_at FROM lock_in_evidence_migration_audit")
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY audit_id"
    try:
        rows = db.execute(query, args).fetchall()
    except sqlite3.OperationalError:
        rows = []
    result = []
    for row in rows:
        result.append({
            "auditId": row[0],
            "objectType": row[1],
            "objectId": row[2],
            "objectRevision": row[3],
            "previousContractVersion": row[4],
            "previousEvidenceVersion": row[5],
            "previousVerificationStatus": row[6],
            "previousVerificationMethod": row[7],
            "previousVerified": (
                None if row[8] is None else bool(row[8])),
            "previousEvidenceClass": row[9],
            "previousAuthoritativeVerified": (
                None if row[10] is None else bool(row[10])),
            "previousPayload": row[11],
            "previousPayloadSha256": row[12],
            "previousSourceIdentity": _loads_json_any(row[13], None),
            "previousArtifactDigest": row[14],
            "previousBlockers": _loads_json_any(row[15], []),
            "auditDetail": _loads_json_any(row[16], {}),
            "migratedAt": row[17],
        })
    return {"count": len(result), "rows": result}


def _evidence_record_select_sql(db):
    try:
        info = db.execute(
            "PRAGMA table_info(lock_in_evidence_records)").fetchall()
    except sqlite3.OperationalError:
        return None
    if not info:
        return None
    available = {row[1] for row in info}
    defaults = {
        "evidence_version": "'lock-in-evidence-record-1'",
        "verification_contract_version": "NULL",
        "verification_status": "'legacy_unverified'",
        "verification_method": "'legacy_claim_only'",
        "source_identity": "'{}'",
        "artifact_digest": "NULL",
        "verification_blockers":
            "'[\"LEGACY_DECLARATION_ONLY_UNVERIFIED\"]'",
        "claimed_source_published_at": "observed_at",
        "verified_source_published_at": "NULL",
        "verified_at": "NULL",
        "synthetic": "0",
        "retention_expires_at": "NULL",
        "structural_status": "'legacy_unvalidated'",
        "verification_result": "'legacy_downgraded'",
        "capture_id": "NULL",
        "provider_published_at": "NULL",
        "actual_observed_at": "NULL",
        "fixture_only": "0",
        "provider_proof": "'null'",
        "capture_manifest": "'null'",
        "verification_disposition": "'{}'",
    }
    expressions = []
    for column in EVIDENCE_RECORD_COLUMNS:
        if column in available:
            expressions.append(column)
        elif column in defaults:
            expressions.append(f"{defaults[column]} AS {column}")
        else:
            expressions.append(f"NULL AS {column}")
    return ",".join(expressions)


def _loads_json_object(value, default):
    if value in (None, ""):
        return copy.deepcopy(default)
    if isinstance(value, (dict, list)):
        return value
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return copy.deepcopy(default)
    return parsed if isinstance(parsed, type(default)) else copy.deepcopy(default)


def _loads_json_any(value, default=None):
    if value in (None, ""):
        return copy.deepcopy(default)
    if isinstance(value, (dict, list, int, float, bool)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return copy.deepcopy(default)


def _evidence_record_dict(row):
    if row is None:
        return None
    values = dict(zip(EVIDENCE_RECORD_COLUMNS, row))
    payload = _loads_json_object(values.get("payload"), {})
    source_identity = _loads_json_object(values.get("source_identity"), {})
    blockers = _loads_json_object(values.get("verification_blockers"), [])
    if not isinstance(blockers, list):
        blockers = []
    disposition = _loads_json_object(
        values.get("verification_disposition"), {})
    provider_proof = _loads_json_any(values.get("provider_proof"), None)
    capture_manifest = _loads_json_any(values.get("capture_manifest"), None)
    contract_version = values.get("verification_contract_version")
    status = values.get("verification_status") or "legacy_unverified"
    method = values.get("verification_method") or "legacy_claim_only"
    structural_status = values.get("structural_status") or "legacy_unvalidated"
    verification_result = values.get("verification_result") or "legacy_downgraded"
    fixture_only = bool(values.get("fixture_only"))
    evidence_version = (
        payload.get("evidenceVersion") or values.get("evidence_version")
        or "lock-in-evidence-record-1")
    declared_claim = payload.get("claimedSourcePublishedAt") or (
        values.get("claimed_source_published_at")
        or values.get("observed_at"))
    verification = {
        "contractVersion": contract_version,
        "verifierVersion": disposition.get("verifierVersion")
        if isinstance(disposition, dict) else None,
        "status": status,
        "verified": bool(values.get("verified")),
        "structurallyValid": bool(
            disposition.get("structurallyValid")
            if isinstance(disposition, dict)
            and "structurallyValid" in disposition
            else structural_status in ("structurally_valid",)),
        "structuralStatus": structural_status,
        "independentVerified": bool(
            disposition.get("independentVerified")
            if isinstance(disposition, dict)
            and "independentVerified" in disposition else False),
        "metadataVerified": bool(
            disposition.get("metadataVerified")
            if isinstance(disposition, dict) else False),
        "verificationResult": verification_result,
        "sourceRecordId": (
            disposition.get("sourceRecordId")
            if isinstance(disposition, dict) else None)
            or source_identity.get("sourceRecordId"),
        "captureId": values.get("capture_id"),
        "providerProof": provider_proof,
        "method": method,
        "channel": (payload.get("verification") or {}).get("channel")
        if isinstance(payload.get("verification"), dict)
        else disposition.get("channel") if isinstance(disposition, dict) else None,
        "adapter": (payload.get("verification") or {}).get("adapter")
        if isinstance(payload.get("verification"), dict)
        else disposition.get("adapter") if isinstance(disposition, dict) else None,
        "importerObservedAt": values.get("imported_at"),
        "claimedSourcePublishedAt": declared_claim,
        "claimedObservedAt": declared_claim,
        "publishedAt": values.get("provider_published_at"),
        "observedAt": values.get("actual_observed_at"),
        "actualObservedAt": values.get("actual_observed_at"),
        "verifiedAt": values.get("verified_at"),
        "verifiedSourcePublishedAt": values.get("verified_source_published_at"),
        "sourceIdentity": source_identity,
        "artifactDigest": values.get("artifact_digest"),
        "synthetic": bool(values.get("synthetic")),
        "fixtureOnly": fixture_only,
        "retentionExpiresAt": values.get("retention_expires_at"),
        "blockers": list(blockers),
        "verificationBlockers": list(blockers),
        "captureManifest": capture_manifest,
    }
    result = {
        **payload,
        "evidenceId": values["evidence_id"],
        "source": values["source"],
        "sourceEvidenceId": values["source_evidence_id"],
        "observedAt": values["observed_at"],
        "importedAt": values["imported_at"],
        "evidenceType": values["evidence_type"],
        "payloadHash": values["payload_hash"],
        "verified": bool(values.get("verified")),
        "evidenceVersion": evidence_version,
        "evidenceVerificationContractVersion": contract_version,
        "verificationStatus": status,
        "verificationResult": verification_result,
        "verificationMethod": method,
        "structuralStatus": structural_status,
        "structurallyValid": verification["structurallyValid"],
        "independentVerified": verification["independentVerified"],
        "metadataVerified": verification["metadataVerified"],
        "sourceIdentity": source_identity,
        "artifactDigest": values.get("artifact_digest"),
        "verificationBlockers": list(blockers),
        "claimedSourcePublishedAt": declared_claim,
        "claimedObservedAt": declared_claim,
        "providerPublishedAt": values.get("provider_published_at"),
        "actualObservedAt": values.get("actual_observed_at"),
        "captureId": values.get("capture_id"),
        "providerProof": provider_proof,
        "captureManifest": capture_manifest,
        "fixtureOnly": fixture_only,
        "verifiedSourcePublishedAt": values.get("verified_source_published_at"),
        "verifiedAt": values.get("verified_at"),
        "synthetic": bool(values.get("synthetic")),
        "retentionExpiresAt": values.get("retention_expires_at"),
        "verificationDisposition": disposition,
        "verification": verification,
    }
    verified = _record_independently_verified(result)
    result["verified"] = verified
    result["verification"]["verified"] = verified
    return result


def _fetch_evidence_record(db, evidence_id):
    evidence_id = _text_id(evidence_id, "evidenceId")
    select_sql = _evidence_record_select_sql(db)
    if select_sql is None:
        return None
    try:
        row = db.execute(
            "SELECT " + select_sql +
            " FROM lock_in_evidence_records WHERE evidence_id=?",
            (evidence_id,),
        ).fetchone()
    except sqlite3.OperationalError:
        row = None
    return _evidence_record_dict(row)


def import_evidence_batch(db, records, *, now=None,
                          trusted_artifact_roots=None,
                          artifact_roots=None, capture_registry=None,
                          verifier=None):
    """Import dated decision evidence records idempotently.

    C03 separates structural validation from independent provenance.  Inline
    exports and caller-root retained artifacts are retained as data import
    formats but default to structurally validated, externally unverified
    records (``verified: false`` with explicit blockers such as
    ``INDEPENDENT_SOURCE_UNAVAILABLE``).  Independent verification requires a
    configured capture registry or an application-supplied verifier; the
    record itself never configures the registry or declares success.  Local
    import/verification time is recorded separately from claimed provider
    publication and actual capture observation time.
    """
    if artifact_roots is not None and trusted_artifact_roots is not None:
        raise DecisionEvidenceError(
            "supply either artifact_roots or trusted_artifact_roots, not both",
            code="EVIDENCE_RECORD_INVALID")
    if artifact_roots is not None:
        trusted_artifact_roots = artifact_roots
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, (list, tuple)):
        raise DecisionEvidenceError(
            "records must be a list of evidence objects",
            code="EVIDENCE_RECORD_INVALID")
    imported_at = _now_iso(now)
    imported_dt = _parse_ts(imported_at, "now")
    normalized = [
        _normalize_evidence_record(
            item, imported_at=imported_at,
            trusted_artifact_roots=trusted_artifact_roots,
            capture_registry=capture_registry, verifier=verifier)
        for item in records
    ]
    for item in normalized:
        observed_dt = _parse_ts(item["observedAt"], "observedAt")
        if observed_dt > imported_dt:
            raise DecisionEvidenceError(
                f"evidence {item['evidenceId']} observedAt {item['observedAt']} "
                "is after the local import time; a source cannot observe future "
                "evidence",
                code="EVIDENCE_OBSERVED_IN_FUTURE",
            )
        retention = item.get("retentionExpiresAt")
        if retention not in (None, ""):
            if _parse_ts(retention, "retentionExpiresAt") <= imported_dt:
                raise DecisionEvidenceError(
                    f"evidence {item['evidenceId']} expired under retention at "
                    f"{retention} before import time {imported_at}",
                    code="EVIDENCE_RETENTION_EXPIRED",
                )
    seen = {}
    seen_artifacts = {}
    for item in normalized:
        key = item["evidenceId"]
        if key in seen:
            if (seen[key]["payloadHash"] != item["payloadHash"]
                    or seen[key]["observedAt"] != item["observedAt"]):
                raise EvidenceRecordConflict(
                    f"conflicting duplicate evidenceId {key} in import batch")
        seen[key] = item
        digest = item.get("artifactDigest")
        if digest:
            if digest in seen_artifacts and seen_artifacts[digest] != key:
                raise EvidenceRecordConflict(
                    f"evidence artifact digest {digest} is bound to multiple "
                    "evidenceIds in import batch")
            seen_artifacts[digest] = key
    select_sql = _evidence_record_select_sql(db)
    results = []
    inserts = []
    for item in normalized:
        existing = _fetch_evidence_record(db, item["evidenceId"])
        if existing is not None:
            if (existing["payloadHash"] != item["payloadHash"]
                    or existing["observedAt"] != item["observedAt"]):
                raise EvidenceRecordConflict(
                    f"evidenceId {item['evidenceId']} already exists with "
                    "different content or observation time; imported evidence "
                    "is immutable",
                )
            results.append({**existing, "idempotentReplay": True})
            continue
        digest = item.get("artifactDigest")
        if digest and select_sql is not None:
            try:
                other = db.execute(
                    "SELECT evidence_id FROM lock_in_evidence_records "
                    "WHERE artifact_digest=? AND evidence_id<>?",
                    (digest, item["evidenceId"]),
                ).fetchone()
            except sqlite3.OperationalError:
                other = None
            if other is not None:
                raise EvidenceRecordConflict(
                    f"evidence artifact digest {digest} is already bound to "
                    f"evidenceId {other[0]}; duplicate/conflicting revisions "
                    "are rejected")
        payload = {
            key: value for key, value in item.items()
            if key not in ("verified", "importedAt", "idempotentReplay")
        }
        inserts.append((
            item["evidenceId"], item["source"], item["sourceEvidenceId"],
            item["observedAt"], imported_at, item["evidenceType"],
            item["payloadHash"], 1 if item["verified"] else 0,
            json.dumps(payload, ensure_ascii=False, sort_keys=True,
                       allow_nan=False),
            item["evidenceVersion"],
            EVIDENCE_VERIFICATION_VERSION,
            item["verificationStatus"],
            item["verificationMethod"],
            json.dumps(item["sourceIdentity"], ensure_ascii=False,
                       sort_keys=True, allow_nan=False),
            item.get("artifactDigest"),
            json.dumps(item.get("verificationBlockers") or [],
                       ensure_ascii=False, sort_keys=True),
            item.get("claimedSourcePublishedAt") or item["observedAt"],
            item.get("verifiedSourcePublishedAt"),
            item.get("verifiedAt"),
            1 if item.get("synthetic") else 0,
            item.get("retentionExpiresAt"),
            item.get("structuralStatus") or "not_evaluated",
            item.get("verificationResult") or "unverified",
            item.get("captureId"),
            item.get("providerPublishedAt"),
            item.get("actualObservedAt"),
            1 if item.get("fixtureOnly") else 0,
            json.dumps(item.get("providerProof"), ensure_ascii=False,
                       sort_keys=True, allow_nan=False)
            if item.get("providerProof") is not None else "null",
            json.dumps(item.get("captureManifest"), ensure_ascii=False,
                       sort_keys=True, allow_nan=False)
            if item.get("captureManifest") is not None else "null",
            json.dumps(item.get("verificationDisposition") or {},
                       ensure_ascii=False, sort_keys=True,
                       allow_nan=False),
        ))
        results.append({
            **item,
            "importedAt": imported_at,
            "idempotentReplay": False,
        })
    if inserts:
        db.executemany(
            "INSERT INTO lock_in_evidence_records (" +
            ",".join(EVIDENCE_RECORD_COLUMNS) + ") VALUES (" +
            ",".join("?" for _ in EVIDENCE_RECORD_COLUMNS) + ")",
            inserts,
        )
        db.commit()
    return results


def import_evidence(db, record, *, now=None, trusted_artifact_roots=None,
                    artifact_roots=None, capture_registry=None, verifier=None):
    """Import one evidence record and return its stored form."""
    results = import_evidence_batch(
        db, [record], now=now,
        trusted_artifact_roots=trusted_artifact_roots,
        artifact_roots=artifact_roots, capture_registry=capture_registry,
        verifier=verifier)
    return results[0]


def list_evidence(db, *, evidence_id=None, source=None):
    """List imported evidence records with conservative verification status."""
    clauses = []
    args = []
    if evidence_id is not None:
        clauses.append("evidence_id=?")
        args.append(_text_id(evidence_id, "evidenceId"))
    if source is not None:
        clauses.append("source=?")
        args.append(_text_id(source, "source"))
    select_sql = _evidence_record_select_sql(db)
    if select_sql is None:
        return {
            "count": 0, "verifiedCount": 0, "unverifiedCount": 0,
            "verificationStatusCounts": {}, "evidenceRecords": [],
        }
    query = ("SELECT " + select_sql +
             " FROM lock_in_evidence_records")
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY observed_at, evidence_id"
    try:
        rows = db.execute(query, args).fetchall()
    except sqlite3.OperationalError:
        rows = []
    records = [_evidence_record_dict(row) for row in rows]
    status_counts = defaultdict(int)
    result_counts = defaultdict(int)
    structural_counts = defaultdict(int)
    for record in records:
        status_counts[record["verificationStatus"]] += 1
        result_counts[record.get("verificationResult") or "unknown"] += 1
        structural_counts[record.get("structuralStatus") or "unknown"] += 1
    return {
        "count": len(records),
        "verifiedCount": sum(1 for record in records if record["verified"]),
        "unverifiedCount": sum(1 for record in records if not record["verified"]),
        "fixtureOnlyCount": sum(
            1 for record in records if record.get("fixtureOnly")),
        "verificationStatusCounts": dict(sorted(status_counts.items())),
        "verificationResultCounts": dict(sorted(result_counts.items())),
        "structuralStatusCounts": dict(sorted(structural_counts.items())),
        "evidenceRecords": records,
    }


def _validate_evidence_match(record, *, league, roster, player, week, ids,
                             decision_norm, deadline_norm, score, action,
                             canonical_identity, forecast_issued_at=None,
                             forecast_ids=None, game_tipoffs=None):
    def mismatch(message):
        raise DecisionEvidenceError(
            f"linked evidence {record['evidenceId']} does not match the "
            f"decision: {message}",
            code="EVIDENCE_RECORD_MISMATCH",
        )

    if record["leagueId"] != league:
        mismatch("leagueId")
    if record["rosterId"] != roster:
        mismatch("rosterId")
    if record["playerId"] != player:
        mismatch("playerId")
    if int(record["week"]) != int(week):
        mismatch("week")
    if sorted(record["gameIds"]) != sorted(str(game_id) for game_id in ids):
        mismatch("gameIds")
    if record["decisionAt"] != decision_norm:
        mismatch("decisionAt")
    if record["deadline"] is not None and record["deadline"] != deadline_norm:
        mismatch("deadline")
    if float(record["scoreToBeat"]) != float(score):
        mismatch("scoreToBeat")
    if record["action"] != action:
        mismatch("action")
    if record["season"] is not None and canonical_identity["season"] is not None:
        if record["season"] != canonical_identity["season"]:
            mismatch("season")
    if record["matchupId"] is not None:
        if record["matchupId"] != canonical_identity["matchupId"]:
            mismatch("matchupId")
    record_snapshot_issued = record.get("snapshotIssuedAt")
    if record_snapshot_issued is not None:
        if forecast_issued_at is None:
            mismatch("snapshotIssuedAt")
        try:
            record_issued = _parse_ts(
                record_snapshot_issued, "snapshotIssuedAt").isoformat()
            actual_issued = _parse_ts(
                forecast_issued_at, "forecastIssuedAt").isoformat()
        except (TypeError, ValueError):
            mismatch("snapshotIssuedAt")
        if record_issued != actual_issued:
            mismatch("snapshotIssuedAt")
    record_forecast_ids = record.get("forecastIds")
    if record_forecast_ids:
        actual_map = {}
        entries = forecast_ids
        if isinstance(entries, dict):
            entries = [
                {"gameId": key, "forecastId": value}
                for key, value in entries.items()
            ]
        for entry in entries or []:
            if isinstance(entry, dict) and entry.get("gameId") is not None:
                actual_map[str(entry["gameId"])] = entry.get("forecastId")
        expected_games = {str(game_id) for game_id in ids}
        record_map = {
            str(entry.get("gameId")): entry.get("forecastId")
            for entry in record_forecast_ids if isinstance(entry, dict)
        }
        if set(record_map) != expected_games:
            mismatch("forecastIds")
        for game_id in expected_games:
            if actual_map.get(game_id) in (None, ""):
                mismatch(f"forecastIds missing actual forecast for {game_id}")
            if str(record_map.get(game_id)) != str(actual_map.get(game_id)):
                mismatch("forecastIds")
    record_tipoff = record.get("tipoffAt")
    if record_tipoff is not None and game_tipoffs:
        parsed_tipoffs = []
        for raw in game_tipoffs:
            if raw in (None, ""):
                continue
            try:
                parsed_tipoffs.append(_parse_ts(raw, "tipoff").isoformat())
            except (TypeError, ValueError):
                continue
        if parsed_tipoffs:
            try:
                record_tipoff_norm = _parse_ts(
                    record_tipoff, "tipoffAt").isoformat()
            except (TypeError, ValueError):
                mismatch("tipoffAt")
            if record_tipoff_norm != min(parsed_tipoffs):
                mismatch("tipoffAt")


def _source_verification(declared, *, verified, evidence_record,
                         observed_before_cutoff, field):
    authoritatively_verified = bool(verified and evidence_record is not None)
    if authoritatively_verified:
        status = "verified_authoritative"
    elif declared == "sleeper_verified":
        status = "declared_label_only"
    elif declared in (None, ""):
        status = "undeclared"
    else:
        status = "self_reported"
    record_verification = (
        evidence_record.get("verification") or {}
        if isinstance(evidence_record, dict) else {})
    return {
        "field": field,
        "declared": declared,
        "verificationStatus": status,
        "authoritativeVerified": authoritatively_verified,
        "sourceLabelOnly": not authoritatively_verified,
        "verifiedSource": (evidence_record["source"]
                           if authoritatively_verified else None),
        "evidenceId": (evidence_record["evidenceId"]
                       if authoritatively_verified else None),
        "sourceEvidenceId": (evidence_record["sourceEvidenceId"]
                             if authoritatively_verified else None),
        "observedAt": (evidence_record["observedAt"]
                       if authoritatively_verified else None),
        "observedBeforeRelevantCutoff": (
            observed_before_cutoff if authoritatively_verified else None),
        "verificationMethod": (
            evidence_record.get("verificationMethod")
            if authoritatively_verified and isinstance(evidence_record, dict)
            else None),
        "sourceIdentity": (
            evidence_record.get("sourceIdentity")
            if authoritatively_verified and isinstance(evidence_record, dict)
            else None),
        "artifactDigest": (
            evidence_record.get("artifactDigest")
            if authoritatively_verified and isinstance(evidence_record, dict)
            else None),
        "verificationBlockers": list(
            evidence_record.get("verificationBlockers") or []
            if isinstance(evidence_record, dict) else []),
        "recordVerificationStatus": (
            record_verification.get("status")
            if isinstance(record_verification, dict) else None),
        "verifiedSourcePublishedAt": (
            evidence_record.get("verifiedSourcePublishedAt")
            if authoritatively_verified and isinstance(evidence_record, dict)
            else None),
        "structuralStatus": (
            evidence_record.get("structuralStatus")
            if isinstance(evidence_record, dict) else None),
        "fixtureOnly": bool(
            evidence_record.get("fixtureOnly")
            if isinstance(evidence_record, dict) else False),
        "captureId": (
            evidence_record.get("captureId")
            if isinstance(evidence_record, dict) else None),
    }


def _record_independently_verified(record):
    """True only for current-contract independently verified provenance.

    Consumes the C03 structured disposition alongside the canonical linked
    record: structural validation alone, caller-created inline exports,
    caller-root path artifacts, fixture-only capture metadata, synthetic
    markers and legacy downgraded records are never authoritative.
    """
    if not isinstance(record, dict):
        return False
    if record.get("verified") is not True:
        return False
    if record.get("verificationStatus") != "independently_verified":
        return False
    if record.get("evidenceVerificationContractVersion") != (
            EVIDENCE_VERIFICATION_VERSION):
        return False
    if record.get("structuralStatus") not in (None, "structurally_valid"):
        return False
    if record.get("structurallyValid") is False:
        return False
    if record.get("fixtureOnly") or record.get("synthetic"):
        return False
    if _has_synthetic_marker(record.get("detail")):
        return False
    verification = record.get("verification")
    if isinstance(verification, dict):
        if verification.get("contractVersion") != EVIDENCE_VERIFICATION_VERSION:
            return False
        if verification.get("fixtureOnly") or verification.get("synthetic"):
            return False
        if verification.get("structuralStatus") not in (
                None, "structurally_valid"):
            return False
    disposition = record.get("verificationDisposition")
    if isinstance(disposition, dict) and disposition:
        if disposition.get("independentVerified") is not True:
            return False
        if disposition.get("fixtureOnly") or disposition.get("synthetic"):
            return False
        if disposition.get("structurallyValid") is not True:
            return False
        if disposition.get("structuralStatus") not in (
                None, "structurally_valid"):
            return False
        if disposition.get("blockers"):
            return False
    method = record.get("verificationMethod") or record.get("method")
    if not method or method in STRUCTURAL_ONLY_METHODS or method in (
            "legacy_claim_only", "legacy_claim_only_v1",
            "legacy_declaration_only_v1", "legacy_v2_inline_export_downgraded",
            "legacy_v2_retained_artifact_downgraded",
            "unsupported_evidence_channel", "unverified_timestamp_method",
            "rejected_synthetic_artifact", "unsupported_timestamp_method",
            "configured_capture_registry_unavailable"):
        return False
    digest = record.get("artifactDigest")
    if not isinstance(digest, str) or not re.fullmatch(
            r"[0-9a-fA-F]{64}", digest):
        return False
    identity = record.get("sourceIdentity")
    if not isinstance(identity, dict) or not identity.get("sourceRecordId"):
        return False
    if record.get("verificationBlockers"):
        return False
    capture_id = record.get("captureId") or identity.get("captureId")
    provider_proof = record.get("providerProof") or identity.get("providerProof")
    if not (capture_id or provider_proof):
        return False
    return True


def _evidence_summary(evidence):
    if not isinstance(evidence, dict):
        return None
    classification = evidence.get("classification") or {}
    verification = evidence.get("verification") or {}
    eligibility = evidence.get("prospectiveEligibility") or {}
    return {
        "evidenceVersion": evidence.get("version") or EVIDENCE_VERSION,
        "evidenceClass": classification.get("evidenceClass"),
        "timingClass": classification.get("timingClass"),
        "verificationStatus": verification.get("verificationStatus")
        or verification.get("verificationStatus")
        or verification.get("status")
        or classification.get("verificationClass"),
        "verificationClass": classification.get("verificationClass"),
        "authoritativeVerified": bool(verification.get("authoritativeVerified")),
        "independentSourceVerified": bool(
            verification.get("independentSourceVerified")),
        "verificationMethod": verification.get("verificationMethod"),
        "verificationContractVersion": verification.get("contractVersion")
        or verification.get("verificationContractVersion"),
        "verificationResult": verification.get("verificationResult"),
        "structuralStatus": verification.get("structuralStatus"),
        "structurallyValid": bool(verification.get("structurallyValid")),
        "independentVerified": bool(
            verification.get("independentVerified")),
        "sourceRecordId": verification.get("sourceRecordId"),
        "captureId": verification.get("captureId"),
        "providerProof": verification.get("providerProof"),
        "fixtureOnly": bool(verification.get("fixtureOnly")),
        "providerPublishedAt": verification.get("publishedAt"),
        "actualObservedAt": verification.get("observedAt"),
        "verifiedAt": verification.get("verifiedAt"),
        "verificationBlockers": list(
            verification.get("verificationBlockers")
            or verification.get("blockers") or []),
        "sourceIdentity": verification.get("sourceIdentity"),
        "artifactDigest": verification.get("artifactDigest"),
        "excludedFromEvidence": bool(classification.get("excludedFromEvidence")),
        "exclusionReason": classification.get("exclusionReason"),
        "prospectiveEligible": bool(eligibility.get("eligible")),
        "authoritativeProspectiveEligible": bool(
            eligibility.get("authoritativeEligible")),
        "prospectiveBlockers": list(eligibility.get("blockers") or []),
        "groupKey": evidence.get("groupKey"),
        "selectionRuleVersion": (evidence.get("selectionRule") or {}).get(
            "version", SELECTION_RULE_VERSION),
    }


def evidence_record_verification_disposition(record):
    """Public, stable C03 verification disposition for one evidence record.

    B05/B07/C04/C05 can consume this compact contract without re-implementing
    the verification rules.  Structural validity is reported separately from
    independent provenance; ``verified``/``independentVerified`` are true only
    for current-contract non-fixture independently verified records.
    """
    if not isinstance(record, dict):
        return None
    verified = _record_independently_verified(record)
    disposition = record.get("verificationDisposition")
    disposition = disposition if isinstance(disposition, dict) else {}
    structural_valid = bool(
        record.get("structurallyValid", disposition.get("structurallyValid")))
    return {
        "contractVersion": EVIDENCE_VERIFICATION_VERSION,
        "verifierVersion": (
            disposition.get("verifierVersion")
            or (record.get("verification") or {}).get("verifierVersion")
            or VERIFIER_VERSION),
        "evidenceId": record.get("evidenceId"),
        "source": record.get("source"),
        "sourceEvidenceId": record.get("sourceEvidenceId"),
        "structurallyValid": structural_valid,
        "structuralStatus": (
            record.get("structuralStatus")
            or disposition.get("structuralStatus") or "not_evaluated"),
        "independentVerified": bool(
            verified and disposition.get("independentVerified", True)),
        "metadataVerified": bool(
            disposition.get("metadataVerified",
                            disposition.get("independentVerified", False))),
        "verified": verified,
        "verificationStatus": record.get("verificationStatus"),
        "verificationResult": record.get("verificationResult"),
        "verificationMethod": (
            record.get("verificationMethod") or disposition.get("method")),
        "method": record.get("verificationMethod") or disposition.get("method"),
        "sourceRecordId": (
            disposition.get("sourceRecordId")
            or (record.get("sourceIdentity") or {}).get("sourceRecordId")),
        "captureId": record.get("captureId") or disposition.get("captureId"),
        "providerProof": (
            record.get("providerProof")
            if record.get("providerProof") is not None
            else disposition.get("providerProof")),
        "captureManifest": (
            record.get("captureManifest")
            if record.get("captureManifest") is not None
            else disposition.get("captureManifest")),
        "sourceIdentity": record.get("sourceIdentity"),
        "artifactDigest": record.get("artifactDigest"),
        "publishedAt": (
            record.get("providerPublishedAt")
            or disposition.get("publishedAt")),
        "observedAt": (
            record.get("actualObservedAt")
            or disposition.get("observedAt")),
        "claimedObservedAt": (
            record.get("claimedObservedAt")
            or record.get("claimedSourcePublishedAt")
            or record.get("observedAt")),
        "claimedSourcePublishedAt": (
            record.get("claimedSourcePublishedAt") or record.get("observedAt")),
        "verifiedSourcePublishedAt": record.get("verifiedSourcePublishedAt"),
        "verifiedAt": record.get("verifiedAt"),
        "importedAt": record.get("importedAt"),
        "retentionExpiresAt": record.get("retentionExpiresAt"),
        "fixtureOnly": bool(record.get("fixtureOnly")
                            or disposition.get("fixtureOnly")),
        "synthetic": bool(record.get("synthetic")
                          or disposition.get("synthetic")),
        "blockers": list(record.get("verificationBlockers")
                         or disposition.get("blockers") or []),
        "verificationBlockers": list(
            record.get("verificationBlockers")
            or disposition.get("blockers") or []),
        "legacyMigration": (
            (record.get("migration") or {}) if isinstance(
                record.get("migration"), dict) else None),
    }


def decision_evidence_verification_disposition(decision):
    """Public, stable C03 decision evidence disposition for B05/B07/C04/C05."""
    if not isinstance(decision, dict):
        return None
    evidence = decision.get("evidence")
    if not isinstance(evidence, dict):
        return {
            "contractVersion": EVIDENCE_VERIFICATION_VERSION,
            "decisionId": decision.get("decisionId"),
            "evidenceVersion": None,
            "evidenceClass": "legacy_unverified",
            "timingClass": "unknown_legacy",
            "verificationStatus": "legacy_unverified",
            "verificationResult": "legacy_downgraded",
            "verificationMethod": None,
            "sourceIdentity": None,
            "artifactDigest": None,
            "structurallyValid": False,
            "structuralStatus": "legacy_unvalidated",
            "independentVerified": False,
            "captureId": None,
            "providerProof": None,
            "fixtureOnly": False,
            "publishedAt": None,
            "observedAt": None,
            "verifiedAt": None,
            "method": None,
            "blockers": ["LEGACY_UNVERIFIED_EVIDENCE"],
            "authoritativeVerified": False,
            "independentSourceVerified": False,
            "verificationBlockers": ["LEGACY_UNVERIFIED_EVIDENCE"],
            "prospectiveEligible": False,
            "authoritativeProspectiveEligible": False,
            "prospectiveBlockers": ["LEGACY_UNVERIFIED_EVIDENCE"],
            "evidenceRecordIds": [],
            "evidenceRecordVerification": {
                "recordIds": [], "verifiedRecordIds": [],
                "unverifiedRecordIds": [], "allVerified": False,
                "verificationStatus": "no_linked_records",
            },
        }
    summary = _evidence_summary(evidence) or {}
    verification = evidence.get("verification") or {}
    migration = evidence.get("migration") if isinstance(
        evidence.get("migration"), dict) else None
    return {
        "contractVersion": EVIDENCE_VERIFICATION_VERSION,
        "decisionId": decision.get("decisionId") or evidence.get("decisionId"),
        "evidenceVersion": summary.get("evidenceVersion"),
        "evidenceClass": summary.get("evidenceClass"),
        "timingClass": summary.get("timingClass"),
        "verificationStatus": summary.get("verificationStatus"),
        "verificationResult": summary.get("verificationResult"),
        "verificationMethod": summary.get("verificationMethod"),
        "method": summary.get("verificationMethod"),
        "structurallyValid": bool(summary.get("structurallyValid")),
        "structuralStatus": summary.get("structuralStatus"),
        "independentVerified": bool(summary.get("independentSourceVerified")),
        "sourceRecordId": summary.get("sourceRecordId"),
        "captureId": summary.get("captureId"),
        "providerProof": summary.get("providerProof"),
        "fixtureOnly": bool(summary.get("fixtureOnly")),
        "sourceIdentity": summary.get("sourceIdentity"),
        "artifactDigest": summary.get("artifactDigest"),
        "publishedAt": summary.get("providerPublishedAt"),
        "observedAt": summary.get("actualObservedAt"),
        "verifiedAt": summary.get("verifiedAt"),
        "blockers": list(summary.get("verificationBlockers") or []),
        "authoritativeVerified": bool(summary.get("authoritativeVerified")),
        "independentSourceVerified": bool(
            summary.get("independentSourceVerified")),
        "verificationBlockers": list(
            summary.get("verificationBlockers") or []),
        "prospectiveEligible": bool(summary.get("prospectiveEligible")),
        "authoritativeProspectiveEligible": bool(
            summary.get("authoritativeProspectiveEligible")),
        "prospectiveBlockers": list(summary.get("prospectiveBlockers") or []),
        "migration": migration,
        "migrationDowngraded": bool(
            isinstance(migration, dict) and migration.get("reclassified")),
        "previousEvidenceClass": (
            migration.get("previousEvidenceClass")
            if isinstance(migration, dict) else None),
        "evidenceRecordIds": list(evidence.get("evidenceRecordIds") or []),
        "evidenceRecordVerification": {
            "recordIds": list(evidence.get("evidenceRecordIds") or []),
            "allVerified": bool(
                (evidence.get("verification") or {}).get(
                    "authoritativeVerified")),
            "verificationStatus": summary.get("verificationStatus"),
        },
    }


def _evidence_record_summary(record, *, cutoff_dt):
    if record is None:
        return None
    observed_dt = _parse_ts(record["observedAt"], "observedAt")
    verified = _record_independently_verified(record)
    verified_at_raw = record.get("verifiedSourcePublishedAt")
    verified_dt = (
        _parse_ts(verified_at_raw, "verifiedSourcePublishedAt")
        if verified and verified_at_raw not in (None, "") else None)
    verification = record.get("verification") or {}
    return {
        "evidenceId": record["evidenceId"],
        "source": record["source"],
        "sourceEvidenceId": record["sourceEvidenceId"],
        "evidenceType": record.get("evidenceType"),
        "observedAt": record["observedAt"],
        "claimedSourcePublishedAt": (
            record.get("claimedSourcePublishedAt") or record["observedAt"]),
        "verifiedSourcePublishedAt": record.get("verifiedSourcePublishedAt"),
        "importedAt": record.get("importedAt"),
        "payloadHash": record["payloadHash"],
        "verified": bool(verified),
        "verificationStatus": record.get("verificationStatus"),
        "verificationResult": record.get("verificationResult"),
        "verificationMethod": record.get("verificationMethod"),
        "verificationContractVersion": (
            record.get("evidenceVerificationContractVersion")
            or verification.get("contractVersion")),
        "structuralStatus": record.get("structuralStatus"),
        "structurallyValid": bool(record.get("structurallyValid")),
        "independentVerified": bool(record.get("independentVerified")),
        "captureId": record.get("captureId"),
        "providerProof": record.get("providerProof"),
        "providerPublishedAt": record.get("providerPublishedAt"),
        "actualObservedAt": record.get("actualObservedAt"),
        "verifiedAt": record.get("verifiedAt"),
        "fixtureOnly": bool(record.get("fixtureOnly")),
        "verificationDisposition": record.get("verificationDisposition"),
        "verificationBlockers": list(record.get("verificationBlockers") or []),
        "sourceIdentity": record.get("sourceIdentity"),
        "artifactDigest": record.get("artifactDigest"),
        "synthetic": bool(record.get("synthetic")),
        "retentionExpiresAt": record.get("retentionExpiresAt"),
        "verifiedFields": list(record.get("verifiedFields") or []),
        "observedBeforeRelevantCutoff": (
            verified_dt < cutoff_dt
            if verified_dt is not None and cutoff_dt is not None else None),
        "claimedObservedBeforeRelevantCutoff": (
            observed_dt < cutoff_dt if cutoff_dt is not None else None),
    }


def _build_decision_evidence(*, decision_id, decision_norm, deadline_norm, score,
                             action, ids, requested_ids, score_source,
                             eligibility_source, issued_norm, snapshot,
                             game_inputs, odds, weights, scoring_version,
                             model_version, schedule_version, recorded_at,
                             recorded_dt, decision_dt, case_kind, case_label,
                             evidence_records=None, evidence_record=None,
                             canonical_identity, group_key, revision_of,
                             snapshot_selection, attached_at=None, legacy=False,
                             snapshot_retention=None):
    records = []
    if evidence_records is not None:
        records.extend(evidence_records)
    if evidence_record is not None:
        records.append(evidence_record)
    # Deduplicate by immutable evidenceId while preserving caller order.
    seen_ids = set()
    unique_records = []
    for record in records:
        if record["evidenceId"] in seen_ids:
            continue
        seen_ids.add(record["evidenceId"])
        unique_records.append(record)
    records = unique_records
    verified_records = [
        record for record in records if _record_independently_verified(record)]
    unverified_records = [
        record for record in records if not _record_independently_verified(record)]
    record_verification_blockers = []
    for record in unverified_records:
        record_blockers = list(record.get("verificationBlockers") or [])
        if not record_blockers:
            record_blockers = ["EVIDENCE_RECORD_NOT_VERIFIED"]
        for code in record_blockers:
            if code not in record_verification_blockers:
                record_verification_blockers.append(code)

    timing_info = _decision_cutoff(game_inputs, deadline_norm)
    cutoff_dt = timing_info.pop("_cutoffDt")
    claim_time_status = (
        "consistent" if decision_dt <= recorded_dt else "claimed_after_record")
    excluded = case_kind in ("fixture", "scheduled_plan")
    exclusion_reason = case_kind if excluded else None
    claim_time_exempt = bool(excluded and claim_time_status == "claimed_after_record")
    recorded_before_cutoff = (
        recorded_dt < cutoff_dt if cutoff_dt is not None else None)
    claimed_before_cutoff = (
        decision_dt < cutoff_dt if cutoff_dt is not None else None)
    issued_dt = _parse_ts(issued_norm, "forecastIssuedAt")
    forecast_before_decision = bool(issued_dt <= decision_dt)
    forecast_before_cutoff = (
        issued_dt < cutoff_dt if cutoff_dt is not None else None)

    records_by_field = {field: None for field in VERIFIED_FIELDS}
    verified_fields = set()
    for record in verified_records:
        for field in record.get("verifiedFields") or []:
            if field in VERIFIED_FIELDS:
                verified_fields.add(field)
                if records_by_field[field] is None:
                    records_by_field[field] = record
    observed_before_cutoff = None
    if verified_records:
        observations = [
            _parse_ts(
                record.get("verifiedSourcePublishedAt") or record["observedAt"],
                "verifiedSourcePublishedAt")
            for record in verified_records]
        if cutoff_dt is not None:
            observed_before_cutoff = all(
                observed_dt < cutoff_dt for observed_dt in observations)
        else:
            observed_before_cutoff = None
    score_verified = "score" in verified_fields
    eligibility_verified = "eligibility" in verified_fields
    action_verified = "action" in verified_fields
    decision_time_verified = "decisionTime" in verified_fields
    deadline_verified = "deadline" in verified_fields
    games_verified = "games" in verified_fields
    snapshot_valid = snapshot_retention is not False
    full_authoritative = bool(
        verified_records and score_verified and eligibility_verified
        and not excluded and not legacy and snapshot_valid)
    if legacy:
        evidence_class = "legacy_unverified"
    elif excluded:
        evidence_class = (
            "excluded_fixture" if case_kind == "fixture"
            else "excluded_scheduled_plan")
    elif full_authoritative and observed_before_cutoff:
        evidence_class = "independently_verified_contemporaneous"
    elif claim_time_status == "consistent" and recorded_before_cutoff:
        evidence_class = "contemporaneous_local"
    elif full_authoritative:
        evidence_class = "independently_verified_retrospective"
    else:
        evidence_class = "retrospective_local"

    if evidence_class in ("contemporaneous_local",
                          "independently_verified_contemporaneous"):
        timing_class = "contemporaneous"
    elif evidence_class in ("retrospective_local",
                            "independently_verified_retrospective"):
        timing_class = "retrospective"
    elif evidence_class.startswith("excluded_"):
        timing_class = "excluded"
    else:
        timing_class = "unknown_legacy"

    if legacy:
        verification_status = "legacy_unverified"
        verification_class = "legacy_unverified"
    elif excluded:
        verification_status = "excluded"
        verification_class = "excluded"
    elif full_authoritative:
        verification_status = "independently_verified"
        verification_class = "independently_verified"
    elif verified_fields:
        verification_status = "partially_verified_authoritative"
        verification_class = "self_reported"
    elif records:
        verification_status = "self_reported_unverified"
        verification_class = "self_reported"
    else:
        verification_status = "self_reported_unverified"
        verification_class = "self_reported"
    authoritative_verified = bool(full_authoritative and not legacy)

    evidence_summaries = [
        _evidence_record_summary(record, cutoff_dt=cutoff_dt)
        for record in records
    ]
    evidence_summary = evidence_summaries[0] if evidence_summaries else None

    forecast_ids = [
        {"gameId": entry.get("gameId"), "forecastId": entry.get("forecastId")}
        for entry in game_inputs
    ]
    complete_forecast_ids = bool(forecast_ids) and all(
        entry.get("forecastId") not in (None, "") for entry in forecast_ids)
    selected_ids = list(odds.get("selectedGameIds") or [])
    missing_forecast_ids = list(odds.get("missingGameIds") or [])

    def field_check(field):
        record = records_by_field.get(field)
        observed_before = None
        if record is not None and cutoff_dt is not None:
            observed_before = (
                _parse_ts(
                    record.get("verifiedSourcePublishedAt")
                    or record["observedAt"],
                    "verifiedSourcePublishedAt") < cutoff_dt)
        return record, observed_before

    score_record, score_observed = field_check("score")
    eligibility_record, eligibility_observed = field_check("eligibility")
    action_record, action_observed = field_check("action")
    decision_time_record, decision_time_observed = field_check("decisionTime")
    deadline_record, deadline_observed = field_check("deadline")
    games_record, games_observed = field_check("games")
    component_verification = {
        "score": _source_verification(
            score_source, verified=score_verified,
            evidence_record=score_record,
            observed_before_cutoff=score_observed, field="score"),
        "eligibility": _source_verification(
            eligibility_source, verified=eligibility_verified,
            evidence_record=eligibility_record,
            observed_before_cutoff=eligibility_observed, field="eligibility"),
        "action": _source_verification(
            action, verified=action_verified,
            evidence_record=action_record,
            observed_before_cutoff=action_observed, field="action"),
        "decisionTime": {
            "field": "decisionTime",
            "claimed": decision_norm,
            "verificationStatus": (
                "verified_authoritative" if decision_time_verified
                else "self_reported"),
            "authoritativeVerified": bool(decision_time_verified),
            "sourceLabelOnly": not bool(decision_time_verified),
            "verifiedSource": (decision_time_record["source"]
                               if decision_time_verified and decision_time_record else None),
            "evidenceId": (decision_time_record["evidenceId"]
                           if decision_time_verified and decision_time_record else None),
            "observedAt": (decision_time_record["observedAt"]
                           if decision_time_verified and decision_time_record else None),
            "observedBeforeRelevantCutoff": (
                decision_time_observed if decision_time_verified else None),
        },
        "deadline": _source_verification(
            deadline_norm, verified=deadline_verified and deadline_norm is not None,
            evidence_record=deadline_record,
            observed_before_cutoff=deadline_observed, field="deadline"),
        "games": _source_verification(
            ",".join(sorted(ids)), verified=games_verified,
            evidence_record=games_record,
            observed_before_cutoff=games_observed, field="games"),
    }

    blockers = []
    advisories = []
    if legacy:
        blockers.append("LEGACY_UNVERIFIED_EVIDENCE")
    if excluded:
        blockers.append(
            "EXCLUDED_FIXTURE" if case_kind == "fixture"
            else "EXCLUDED_SCHEDULED_PLAN")
    if claim_time_status != "consistent" and not claim_time_exempt:
        blockers.append("CLAIMED_DECISION_AFTER_ACTUAL_RECORD")
    if not legacy and not excluded and timing_class != "contemporaneous":
        blockers.append("NOT_CONTEMPORANEOUS")
        if recorded_before_cutoff is False:
            blockers.append("RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF")
        if verified_records and observed_before_cutoff is False:
            blockers.append("EVIDENCE_OBSERVED_AT_OR_AFTER_RELEVANT_CUTOFF")
    if snapshot_retention is False:
        blockers.append("SNAPSHOT_RETENTION_EXPIRED")
    if cutoff_dt is None:
        blockers.append("MISSING_RELEVANT_CUTOFF")
    if claimed_before_cutoff is False and not excluded and not legacy:
        blockers.append("CLAIMED_AT_OR_AFTER_RELEVANT_CUTOFF")
    if action == "unknown":
        blockers.append("ACTION_UNDECLARED")
    if not complete_forecast_ids:
        blockers.append("MISSING_PRE_TIP_FORECAST_ID")
    if not forecast_before_decision:
        blockers.append("FORECAST_ISSUED_AFTER_DECISION")
    if forecast_before_cutoff is False:
        blockers.append("FORECAST_ISSUED_AT_OR_AFTER_RELEVANT_CUTOFF")
    if not selected_ids:
        advisories.append("NO_SELECTED_GAMES")
    if not authoritative_verified and not legacy and not excluded:
        if not verified_fields:
            advisories.append(
                "SOURCES_SELF_REPORTED_UNVERIFIED"
                if not records else "UNVERIFIED_EVIDENCE_RECORDS_IGNORED")
        else:
            advisories.append("PARTIAL_AUTHORITATIVE_VERIFICATION")
    if unverified_records and "UNVERIFIED_EVIDENCE_RECORDS_IGNORED" not in advisories:
        advisories.append("UNVERIFIED_EVIDENCE_RECORDS_IGNORED")
    if record_verification_blockers:
        for code in record_verification_blockers:
            if code not in advisories:
                advisories.append(code)
    if evidence_class == "contemporaneous_local":
        advisories.append("TIMESTAMPS_LOCAL_SELF_REPORTED")
    if (verified_records and observed_before_cutoff is False
            and evidence_class == "contemporaneous_local"):
        advisories.append("AUTHORITATIVE_EVIDENCE_OBSERVED_AFTER_CUTOFF")
    boundary_invalid = bool(
        odds.get("boundaryRevisionInvalid")
        or any(gi.get("boundaryRevisionInvalid") is True
               for gi in game_inputs if isinstance(gi, dict)))
    boundary_requested_rejected = bool(
        odds.get("boundaryRevisionRequestedRejected")
        or any(gi.get("boundaryRevisionRequestedRejected") is True
               for gi in game_inputs if isinstance(gi, dict)))
    boundary_fallback_used = bool(
        odds.get("boundaryRevisionFallbackUsed")
        or any(gi.get("boundaryRevisionFallbackUsed") is True
               for gi in game_inputs if isinstance(gi, dict)))
    boundary_reason = (odds.get("boundaryRevisionRejectionReason")
                       or odds.get("boundaryRevisionEvidenceReason"))
    if boundary_reason is None:
        for entry in game_inputs:
            if isinstance(entry, dict):
                boundary_reason = (entry.get("boundaryRevisionRejectionReason")
                                   or entry.get("boundaryRevisionEvidenceReason"))
                if boundary_reason:
                    break
    if boundary_invalid:
        if boundary_reason and boundary_reason not in blockers:
            blockers.append(boundary_reason)
        if "BOUNDARY_REFERENCE_INVALID" not in blockers:
            blockers.append("BOUNDARY_REFERENCE_INVALID")
    elif boundary_requested_rejected and boundary_fallback_used:
        advisories.append("BOUNDARY_REVISION_FALLBACK_USED")
        if boundary_reason and boundary_reason not in advisories:
            advisories.append(boundary_reason)
    prospective_eligible = bool(
        not blockers and not legacy and not excluded and action != "unknown")
    authoritative_prospective_eligible = bool(
        prospective_eligible and authoritative_verified)
    prospective_eligibility = {
        "version": PROSPECTIVE_ELIGIBILITY_VERSION,
        "eligible": prospective_eligible,
        "authoritativeEligible": authoritative_prospective_eligible,
        "requiresAuthoritativeVerification": True,
        "evidenceClass": evidence_class,
        "blockers": blockers,
        "advisories": advisories,
        "verificationBlockers": list(record_verification_blockers),
        "recordsVerified": len(verified_records),
        "recordsUnverified": len(unverified_records),
        "requires": {
            "notExcluded": not excluded,
            "claimBeforeOrAtRecord": claim_time_status == "consistent",
            "contemporaneousEvidence": timing_class == "contemporaneous",
            "authoritativeVerification": authoritative_verified,
            "independentSourceVerification": bool(verified_records and full_authoritative),
            "recordedBeforeRelevantCutoff": recorded_before_cutoff,
            "evidenceObservedBeforeRelevantCutoff": observed_before_cutoff,
            "forecastIssuedBeforeDecision": forecast_before_decision,
            "forecastBeforeRelevantCutoff": forecast_before_cutoff,
            "actionDeclared": action != "unknown",
            "completeForecastIds": complete_forecast_ids,
            "snapshotRetained": snapshot_valid,
            "gradingCoverage": {
                "eligibleGameCount": len(ids),
                "selectedGameCount": len(selected_ids),
                "missingForecastGameIds": missing_forecast_ids,
            },
        },
        "note": (
            "A18c owns authoritative prospective sample gates; this immutable "
            "recording classification keeps self-reported, contemporaneous, "
            "independently verified, retrospective and excluded cases separate."
        ),
    }

    metadata = {
        "scoreSource": score_source,
        "eligibilitySource": eligibility_source,
        "forecastIssuedAt": issued_norm,
        "forecastIds": forecast_ids,
        "scheduleVersion": schedule_version,
        "modelVersion": model_version,
        "scoringVersion": scoring_version,
        "scoringWeightsHash": canonical_identity["scoringConfiguration"][
            "scoringWeightsHash"],
    }
    selection_meta = {
        "version": SELECTION_RULE_VERSION,
        "rule": SELECTION_RULE,
        "groupKey": group_key,
        "groupBasis": "league_roster_season_matchup_player",
        "sortKeys": ["decisionAt", "recordedAt", "decisionId"],
        "excludedClasses": ["excluded_fixture", "excluded_scheduled_plan"],
        "frozen": True,
    }
    actual_record = {
        "recordedAt": recorded_at,
        "evidenceAttachedAt": attached_at or recorded_at,
        "clock": "local_system_utc",
        "caseKind": case_kind,
        "caseLabel": case_label,
        "excludedFromEvidence": excluded,
        "exclusionReason": exclusion_reason,
    }
    timing = {
        **timing_info,
        "forecastIssuedAt": issued_norm,
        "claimedDecisionAt": decision_norm,
        "actualRecordedAt": recorded_at,
        "claimTimeStatus": claim_time_status,
        "claimTimeExempt": claim_time_exempt,
        "recordedBeforeRelevantCutoff": recorded_before_cutoff,
        "claimedBeforeRelevantCutoff": claimed_before_cutoff,
        "forecastBeforeDecision": forecast_before_decision,
        "forecastBeforeRelevantCutoff": forecast_before_cutoff,
        "evidenceObservedBeforeRelevantCutoff": observed_before_cutoff,
    }
    odds_games = {entry["gameId"]: entry for entry in (odds.get("games") or [])}
    selected_set = set(selected_ids)
    game_evidence = []
    for game_input in game_inputs:
        game_id = str(game_input.get("gameId"))
        odds_entry = odds_games.get(game_id, {})
        game_evidence.append({
            "gameId": game_id,
            "canonicalPlayerGameKey": canonical_identity["playerGameKeys"].get(game_id),
            "canonicalEventGameKey": canonical_identity.get("eventGameKeys", {}).get(game_id),
            "forecastId": game_input.get("forecastId"),
            "forecastBasis": game_input.get("forecastBasis"),
            "week": game_input.get("week"),
            "date": game_input.get("date"),
            "tipoff": game_input.get("tipoff"),
            "selectedForOdds": game_id in selected_set,
            "pBeatsScoreIfPlays": odds_entry.get("pBeatsScoreIfPlays"),
        })
    evidence = {
        "version": EVIDENCE_VERSION,
        "decisionId": decision_id,
        "recordedBy": "local_record" if not legacy else "legacy_read_only",
        "evidenceAttachedAt": attached_at or recorded_at,
        "canonicalIdentity": canonical_identity,
        "groupKey": group_key,
        "selectionRule": selection_meta,
        "selection": {
            "groupKey": group_key,
            "decisionAt": decision_norm,
            "recordedAt": recorded_at,
            "decisionId": decision_id,
            "revisionOf": revision_of,
            "sortKey": [decision_norm, recorded_at, decision_id],
            "frozen": True,
        },
        "claimed": {
            "decisionAt": decision_norm,
            "deadline": deadline_norm,
            "scoreToBeat": score,
            "action": action,
            "eligibleGameIds": list(ids),
            "requestedGameIds": list(requested_ids),
            "canonicalGameIds": list(canonical_identity["gameIds"]),
            "selectedGameIds": selected_ids,
            "missingForecastGameIds": missing_forecast_ids,
            "comparisonScope": SCOPE,
            "rule": RULE,
            "tieRule": TIE_RULE,
            "scoreSource": score_source,
            "eligibilitySource": eligibility_source,
            "forecastIssuedAt": issued_norm,
            "forecastIds": forecast_ids,
            **{key: value for key, value in metadata.items()
               if key not in {"forecastIds", "forecastIssuedAt",
                              "scoreSource", "eligibilitySource"}},
        },
        "forecast": {
            "snapshotIssuedAt": issued_norm,
            "snapshotSelection": snapshot_selection,
            "forecastIds": forecast_ids,
            "allGamesHaveForecastId": complete_forecast_ids,
            "forecastBasis": [
                {"gameId": entry.get("gameId"),
                 "forecastBasis": entry.get("forecastBasis")}
                for entry in game_inputs
            ],
            "scheduleVersion": schedule_version,
            "modelVersion": model_version,
            "scoringVersion": scoring_version,
            "scoringWeightsHash": canonical_identity["scoringConfiguration"][
            "scoringWeightsHash"],
        },
        "actualRecord": actual_record,
        "timing": timing,
        "sources": component_verification,
        "evidenceRecord": evidence_summary,
        "evidenceRecords": evidence_summaries,
        "evidenceRecordIds": [record["evidenceId"] for record in records],
        "verification": {
            "contractVersion": EVIDENCE_VERIFICATION_VERSION,
            "verifierVersion": VERIFIER_VERSION,
            "verificationStatus": verification_status,
            "verificationResult": (
                "independently_verified" if authoritative_verified
                else "legacy_downgraded" if legacy
                else (records[0].get("verificationResult")
                      if records else "local_self_reported")),
            "verificationClass": verification_class,
            "structuralStatus": (
                "legacy_unvalidated" if legacy
                else "excluded" if excluded
                else (records[0].get("structuralStatus")
                      if records else "not_applicable_local")),
            "structurallyValid": bool(
                records and all(record.get("structurallyValid")
                                for record in records)),
            "authoritativeVerified": authoritative_verified,
            "independentSourceVerified": bool(
                verified_records and full_authoritative),
            "sourceRecordIds": [
                record.get("sourceIdentity", {}).get("sourceRecordId")
                for record in verified_records
                if isinstance(record.get("sourceIdentity"), dict)
                and record.get("sourceIdentity", {}).get("sourceRecordId")],
            "providerProofs": [
                record.get("providerProof") for record in (
                    verified_records or records)
                if record.get("providerProof") is not None],
            "providerProof": next((
                record.get("providerProof") for record in (
                    verified_records or records)
                if record.get("providerProof") is not None), None),
            "captureIds": [
                record.get("captureId") for record in (
                    verified_records or records)
                if record.get("captureId")],
            "captureId": next((
                record.get("captureId") for record in (
                    verified_records or records)
                if record.get("captureId")), None),
            "fixtureOnly": bool(any(
                record.get("fixtureOnly") for record in records)),
            "publishedAt": next((
                record.get("providerPublishedAt") for record in (
                    verified_records or records)
                if record.get("providerPublishedAt")), None),
            "observedAt": next((
                record.get("actualObservedAt") for record in (
                    verified_records or records)
                if record.get("actualObservedAt")), None),
            "verifiedAt": next((
                record.get("verifiedAt") for record in (
                    verified_records or records)
                if record.get("verifiedAt")), None),
            "verificationDispositions": [
                record.get("verificationDisposition") for record in records
                if record.get("verificationDisposition")],
            "verificationMethod": (
                sorted({
                    record.get("verificationMethod")
                    for record in verified_records
                    if record.get("verificationMethod")})
                or sorted({
                    record.get("verificationMethod")
                    for record in unverified_records
                    if record.get("verificationMethod")})
                or [None])[0],
            "verificationMethods": (
                sorted({
                    record.get("verificationMethod")
                    for record in verified_records
                    if record.get("verificationMethod")})
                or sorted({
                    record.get("verificationMethod")
                    for record in unverified_records
                    if record.get("verificationMethod")})),
            "sourceIdentities": [
                record.get("sourceIdentity") for record in (
                    verified_records or records)
                if record.get("sourceIdentity")],
            "sourceIdentity": next((
                record.get("sourceIdentity") for record in (
                    verified_records or records)
                if record.get("sourceIdentity")), None),
            "artifactDigests": [
                record.get("artifactDigest") for record in (
                    verified_records or records)
                if record.get("artifactDigest")],
            "artifactDigest": next((
                record.get("artifactDigest") for record in (
                    verified_records or records)
                if record.get("artifactDigest")), None),
            "verificationBlockers": list(record_verification_blockers),
            "verifiedRecordCount": len(verified_records),
            "unverifiedRecordCount": len(unverified_records),
            "scoreVerified": bool(score_verified and not excluded),
            "eligibilityVerified": bool(eligibility_verified and not excluded),
            "actionVerified": bool(action_verified and not excluded),
            "decisionTimeVerified": bool(decision_time_verified and not excluded),
            "deadlineVerified": bool(deadline_verified and not excluded),
            "gamesVerified": bool(games_verified and not excluded),
            "verifiedFields": sorted(verified_fields),
            "sourceLabelOnly": not authoritative_verified,
            "observedBeforeRelevantCutoff": observed_before_cutoff,
            "verificationBasis": (
                "legacy_record_without_evidence" if legacy
                else "excluded_case" if excluded
                else "verified_backing_artifact_evidence"
                if verified_records and full_authoritative
                else "partial_verified_backing_artifact_evidence"
                if verified_records
                else "unverified_declaration_or_claim_only"
                if records
                else "local_record_self_reported"),
        },
        "classification": {
            "evidenceClass": evidence_class,
            "timingClass": timing_class,
            "verificationClass": verification_class,
            "excludedFromEvidence": excluded,
            "exclusionReason": exclusion_reason,
        },
        "prospectiveEligibility": prospective_eligibility,
        "gameEvidence": game_evidence,
    }
    if legacy:
        evidence["legacy"] = True
    return {
        "evidence": evidence,
        "evidence_class": evidence_class,
        "verification_status": verification_status,
        "authoritative_verified": authoritative_verified,
        "excluded": excluded,
        "group_key": group_key,
    }


def _next_evidence_revision(db, decision_id):
    try:
        row = db.execute(
            "SELECT COALESCE(MAX(evidence_revision), 0) "
            "FROM lock_in_decision_evidence WHERE decision_id=?",
            (str(decision_id),),
        ).fetchone()
    except sqlite3.OperationalError:
        return 1
    return int(row[0]) + 1 if row else 1


def _insert_decision_evidence(db, decision_id, built, persisted_at):
    evidence = built["evidence"]
    revision = _next_evidence_revision(db, decision_id)
    db.execute(
        "INSERT INTO lock_in_decision_evidence (" +
        ",".join(EVIDENCE_COLUMNS) + ") VALUES (" +
        ",".join("?" for _ in EVIDENCE_COLUMNS) + ")",
        (
            decision_id,
            revision,
            evidence["version"],
            built["evidence_class"],
            built["verification_status"],
            1 if built["authoritative_verified"] else 0,
            1 if built["excluded"] else 0,
            built["group_key"],
            evidence["selectionRule"]["version"],
            json.dumps(evidence["canonicalIdentity"], ensure_ascii=False,
                       sort_keys=True, allow_nan=False),
            json.dumps(evidence, ensure_ascii=False, sort_keys=True,
                       allow_nan=False),
            persisted_at,
        ),
    )
    return revision


def _optional_canonical_ts(value):
    """Parse an optional timezone-qualified timestamp to canonical UTC."""
    if value in (None, ""):
        return None
    try:
        parsed = datetime.fromisoformat(
            str(value).strip().replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _canonical_iso(value):
    return value.astimezone(timezone.utc).isoformat() if value is not None else None


def _decision_recorded_status(decision, cutoff_dt):
    """Return local-record availability of a decision at ``cutoff_dt``."""
    raw = decision.get("recordedAt") if isinstance(decision, dict) else None
    recorded_dt = _optional_canonical_ts(raw)
    timing_known = recorded_dt is not None
    available = None
    if cutoff_dt is not None and timing_known:
        available = bool(recorded_dt <= cutoff_dt)
    return {
        "recordedAt": raw,
        "recordedAtCanonical": _canonical_iso(recorded_dt),
        "timingKnown": timing_known,
        "availableAtCutoff": available,
    }


def _linked_evidence_ids_from_payload(payload):
    if not isinstance(payload, dict):
        return []
    raw_ids = payload.get("evidenceRecordIds")
    if not isinstance(raw_ids, list):
        raw_ids = []
    if not raw_ids and isinstance(payload.get("evidenceRecords"), list):
        raw_ids = [
            item.get("evidenceId") for item in payload["evidenceRecords"]
            if isinstance(item, dict) and item.get("evidenceId")]
    result = []
    for item in raw_ids:
        if item in (None, ""):
            continue
        text = str(item)
        if text not in result:
            result.append(text)
    return result


def _decode_evidence_row(values):
    try:
        payload = json.loads(values["payload"])
    except (TypeError, ValueError, KeyError):
        payload = {}
    return payload if isinstance(payload, dict) else {}


def _evidence_payload_view(values, payload):
    return {
        **payload,
        "persisted": True,
        "persistedRevision": values["evidence_revision"],
        "persistedAt": values["recorded_at"],
    }


def _evidence_record_timing_status(record, cutoff_dt):
    """Assess one canonical linked source record at the requested cutoff."""
    found = isinstance(record, dict)
    if not found:
        return {
            "evidenceId": None,
            "found": False,
            "currentVerified": False,
            "currentBlockers": ["EVIDENCE_RECORD_MISSING"],
            "cutoffBlockers": [],
            "timingUncertain": True,
            "availableAtCutoff": False,
            "verifiedAtCutoff": False,
            "expiredAtCutoff": False,
            "notYetImportedAtCutoff": False,
            "importedAt": None,
            "verifiedAt": None,
            "retentionExpiresAt": None,
            "verifiedSourcePublishedAt": None,
            "providerPublishedAt": None,
            "actualObservedAt": None,
            "recordedClaimObservedAt": None,
            "sourceIdentity": None,
            "artifactDigest": None,
            "captureId": None,
            "providerProof": None,
            "verificationMethod": None,
            "fixtureOnly": False,
            "synthetic": False,
            "verificationDisposition": None,
        }
    current_verified = bool(_record_independently_verified(record))
    current_blockers = list(record.get("verificationBlockers") or [])
    if not current_verified and not current_blockers:
        current_blockers = ["EVIDENCE_RECORD_NOT_VERIFIED"]
    imported_raw = record.get("importedAt")
    verified_raw = record.get("verifiedAt")
    retention_raw = record.get("retentionExpiresAt")
    source_published_raw = record.get("verifiedSourcePublishedAt")
    provider_published_raw = record.get("providerPublishedAt")
    observed_raw = record.get("actualObservedAt")
    claimed_observed_raw = record.get("claimedSourcePublishedAt")
    imported_dt = _optional_canonical_ts(imported_raw)
    verified_dt = _optional_canonical_ts(verified_raw)
    retention_dt = _optional_canonical_ts(retention_raw)
    source_published_dt = _optional_canonical_ts(source_published_raw)
    cutoff_blockers = []
    timing_uncertain = False
    expired = False
    not_yet_imported = False
    available_at_cutoff = None
    verified_at_cutoff = None
    if cutoff_dt is not None:
        if imported_dt is None:
            timing_uncertain = True
            cutoff_blockers.append("EVIDENCE_IMPORT_TIME_UNKNOWN")
            available_at_cutoff = False
        elif imported_dt > cutoff_dt:
            not_yet_imported = True
            available_at_cutoff = False
            cutoff_blockers.append("EVIDENCE_NOT_IMPORTED_AT_CUTOFF")
        else:
            available_at_cutoff = True
        if retention_dt is not None and retention_dt <= cutoff_dt:
            expired = True
            available_at_cutoff = False
            cutoff_blockers.append(EVIDENCE_RETENTION_EXPIRED_AT_CUTOFF)
            cutoff_blockers.append("EVIDENCE_RETENTION_EXPIRED")
        if current_verified:
            if verified_dt is None:
                timing_uncertain = True
                verified_at_cutoff = False
                cutoff_blockers.append(
                    "EVIDENCE_VERIFICATION_TIME_UNKNOWN_AT_CUTOFF")
            elif verified_dt > cutoff_dt:
                verified_at_cutoff = False
                cutoff_blockers.append("EVIDENCE_VERIFIED_AFTER_CUTOFF")
            else:
                verified_at_cutoff = True
            if (source_published_dt is not None
                    and source_published_dt > cutoff_dt):
                verified_at_cutoff = False
                cutoff_blockers.append("EVIDENCE_OBSERVED_AFTER_CUTOFF")
        else:
            verified_at_cutoff = False
    else:
        available_at_cutoff = bool(found)
        verified_at_cutoff = bool(current_verified)
    return {
        "evidenceId": record.get("evidenceId"),
        "found": True,
        "currentVerified": current_verified,
        "currentBlockers": list(dict.fromkeys(current_blockers)),
        "cutoffBlockers": list(dict.fromkeys(cutoff_blockers)),
        "timingUncertain": timing_uncertain,
        "availableAtCutoff": available_at_cutoff,
        "verifiedAtCutoff": verified_at_cutoff,
        "expiredAtCutoff": expired,
        "notYetImportedAtCutoff": not_yet_imported,
        "importedAt": imported_raw,
        "importedAtCanonical": _canonical_iso(imported_dt),
        "verifiedAt": verified_raw,
        "verifiedAtCanonical": _canonical_iso(verified_dt),
        "retentionExpiresAt": retention_raw,
        "retentionExpiresAtCanonical": _canonical_iso(retention_dt),
        "verifiedSourcePublishedAt": source_published_raw,
        "providerPublishedAt": provider_published_raw,
        "actualObservedAt": observed_raw,
        "recordedClaimObservedAt": claimed_observed_raw,
        "sourceIdentity": record.get("sourceIdentity"),
        "artifactDigest": record.get("artifactDigest"),
        "captureId": record.get("captureId"),
        "providerProof": record.get("providerProof"),
        "verificationMethod": (
            record.get("verificationMethod")
            or (record.get("verificationDisposition") or {}).get("method")),
        "fixtureOnly": bool(record.get("fixtureOnly")),
        "synthetic": bool(record.get("synthetic")),
        "verificationDisposition": record.get("verificationDisposition"),
    }


def _evidence_revision_cutoff_status(db, values, payload, cutoff_dt):
    """Assess one local evidence revision and its linked records at cutoff."""
    persisted_raw = values.get("recorded_at")
    persisted_dt = _optional_canonical_ts(persisted_raw)
    attached_raw = payload.get("evidenceAttachedAt")
    actual_record = payload.get("actualRecord")
    if (attached_raw in (None, "") and isinstance(actual_record, dict)):
        attached_raw = actual_record.get("evidenceAttachedAt")
    attached_dt = _optional_canonical_ts(attached_raw)
    linked_ids = _linked_evidence_ids_from_payload(payload)
    records = []
    for evidence_id in linked_ids:
        try:
            record = _fetch_evidence_record(db, evidence_id)
        except Exception:  # noqa: BLE001 - legacy/minimal tables stay safe
            record = None
        if record is None:
            status = _evidence_record_timing_status(None, cutoff_dt)
            status["evidenceId"] = evidence_id
        else:
            status = _evidence_record_timing_status(record, cutoff_dt)
            if not status.get("evidenceId"):
                status["evidenceId"] = evidence_id
        records.append(status)
    blockers = []
    timing_uncertain = persisted_dt is None
    if timing_uncertain:
        blockers.append("EVIDENCE_PERSISTED_AT_UNKNOWN")
    attached_after_cutoff = False
    if attached_dt is None and attached_raw not in (None, ""):
        timing_uncertain = True
        blockers.append("EVIDENCE_ATTACH_TIME_UNKNOWN")
    if (cutoff_dt is not None and attached_dt is not None
            and attached_dt > cutoff_dt):
        attached_after_cutoff = True
        blockers.append("EVIDENCE_ATTACHED_AFTER_CUTOFF")
    for status in records:
        for code in (status.get("currentBlockers") or []) + (
                status.get("cutoffBlockers") or []):
            if code not in blockers:
                blockers.append(code)
        if status.get("timingUncertain"):
            timing_uncertain = True
    visible_at_cutoff = None
    selectable = True
    if persisted_dt is None:
        selectable = False
    if cutoff_dt is not None:
        visible_at_cutoff = bool(
            persisted_dt is not None and persisted_dt <= cutoff_dt)
        if persisted_dt is not None and persisted_dt > cutoff_dt:
            selectable = False
        if attached_after_cutoff:
            selectable = False
        if any(status.get("notYetImportedAtCutoff") for status in records):
            selectable = False
    return {
        "evidenceRevision": int(values.get("evidence_revision") or 0),
        "evidenceVersion": values.get("evidence_version"),
        "evidenceClass": values.get("evidence_class"),
        "verificationStatus": values.get("verification_status"),
        "recordedAuthoritativeVerified": bool(
            values.get("authoritative_verified")),
        "excludedFromEvidence": bool(values.get("excluded_from_evidence")),
        "groupKey": values.get("group_key"),
        "selectionRuleVersion": values.get("selection_rule_version"),
        "canonicalIdentity": _loads_json_object(
            values.get("canonical_identity"), {}),
        "persistedAt": persisted_raw,
        "persistedAtCanonical": _canonical_iso(persisted_dt),
        "persistedDt": persisted_dt,
        "attachedAt": attached_raw,
        "attachedAtCanonical": _canonical_iso(attached_dt),
        "visibleAtCutoff": visible_at_cutoff,
        "selectable": bool(selectable),
        "timingUncertain": bool(timing_uncertain),
        "blockers": list(dict.fromkeys(blockers)),
        "linkedRecordIds": linked_ids,
        "linkedRecords": records,
        "payload": payload,
        "values": values,
    }


def _decision_evidence_selection(db, decision_id, *, as_of=None):
    """Select visible evidence revisions at ``as_of`` with stable ordering."""
    cutoff_dt = _optional_canonical_ts(as_of) if as_of is not None else None
    if as_of is not None and cutoff_dt is None:
        raise ValueError("asOf must be a timezone-qualified ISO 8601 timestamp")
    try:
        rows = db.execute(
            "SELECT " + ",".join(EVIDENCE_COLUMNS) +
            " FROM lock_in_decision_evidence WHERE decision_id=? "
            "ORDER BY evidence_revision",
            (str(decision_id),),
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    infos = []
    for row in rows:
        values = dict(zip(EVIDENCE_COLUMNS, row))
        payload = _decode_evidence_row(values)
        infos.append(_evidence_revision_cutoff_status(
            db, values, payload, cutoff_dt))
    if cutoff_dt is None:
        selected = infos[-1] if infos else None
        history = infos
        availability = (
            EVIDENCE_AVAILABILITY_CURRENT if infos
            else EVIDENCE_AVAILABILITY_LEGACY)
        return {
            "contractVersion": EVIDENCE_ASOF_CONTRACT_VERSION,
            "asOf": None,
            "cutoffDt": None,
            "tableAvailable": bool(rows) or True,
            "hasAnyRows": bool(infos),
            "selected": selected,
            "selectedPayload": (
                _evidence_payload_view(selected["values"], selected["payload"])
                if selected is not None else None),
            "visibleHistory": history,
            "availability": availability,
            "timingUncertain": bool(
                any(info["timingUncertain"] for info in history)),
        }
    visible_history = [
        info for info in infos
        if info["persistedDt"] is None
        or info["persistedDt"] <= cutoff_dt
    ]
    known_selectable = [
        info for info in visible_history
        if info["persistedDt"] is not None and info["selectable"]]
    unknown = [info for info in visible_history if info["persistedDt"] is None]
    selected = None
    if known_selectable:
        # Revisions are append-only: among revisions actually visible by the
        # cutoff, the highest stable revision number is the latest local
        # knowledge (canonical timestamp comparison handles equivalent UTC
        # offsets during visibility filtering).
        selected = max(
            known_selectable, key=lambda info: info["evidenceRevision"])
        availability = EVIDENCE_AVAILABILITY_PERSISTED
    elif unknown:
        selected = max(unknown, key=lambda info: info["evidenceRevision"])
        availability = EVIDENCE_AVAILABILITY_UNKNOWN
    else:
        availability = (
            EVIDENCE_AVAILABILITY_LEGACY if not infos
            else EVIDENCE_AVAILABILITY_UNAVAILABLE)
    if selected is not None and any(
            status.get("expiredAtCutoff")
            for status in selected.get("linkedRecords") or []):
        availability = EVIDENCE_AVAILABILITY_LINKED_SOURCE_EXPIRED
    selected_payload = None
    if selected is not None:
        selected_payload = _evidence_payload_view(
            selected["values"], selected["payload"])
        selected_payload["selectedForAsOf"] = True
        selected_payload["availability"] = availability
    return {
        "contractVersion": EVIDENCE_ASOF_CONTRACT_VERSION,
        "asOf": as_of,
        "cutoffDt": cutoff_dt,
        "tableAvailable": True,
        "hasAnyRows": bool(infos),
        "selected": selected,
        "selectedPayload": selected_payload,
        "visibleHistory": visible_history,
        "availability": availability,
        "timingUncertain": bool(
            any(info["timingUncertain"] for info in visible_history)),
    }


def _history_entry_from_info(info):
    payload = info["payload"] if isinstance(info, dict) else {}
    verification = payload.get("verification") or {}
    migration = payload.get("migration") or {}
    return {
        "evidenceRevision": info["evidenceRevision"],
        "persistedAt": info["persistedAt"],
        "persistedAtCanonical": info.get("persistedAtCanonical"),
        "evidenceClass": info["evidenceClass"],
        "verificationStatus": info["verificationStatus"],
        "authoritativeVerified": bool(info["recordedAuthoritativeVerified"]),
        "verificationMethod": verification.get("verificationMethod"),
        "verificationBlockers": list(
            verification.get("verificationBlockers") or []),
        "migrationReclassified": bool(migration.get("reclassified")),
        "previousEvidenceClass": migration.get("previousEvidenceClass"),
        "evidenceRecordIds": list(info.get("linkedRecordIds") or []),
        "timingUncertain": bool(info.get("timingUncertain")),
        "selectableAtAsOf": bool(info.get("selectable")),
        "visibleAtCutoff": info.get("visibleAtCutoff"),
        "availabilityBlockers": list(info.get("blockers") or []),
        "evidence": payload,
    }


def _fetch_decision_evidence(db, decision_id, *, as_of=None):
    if as_of is not None:
        selection = _decision_evidence_selection(
            db, decision_id, as_of=as_of)
        return selection["selectedPayload"]
    try:
        row = db.execute(
            "SELECT " + ",".join(EVIDENCE_COLUMNS) +
            " FROM lock_in_decision_evidence WHERE decision_id=? "
            "ORDER BY evidence_revision DESC LIMIT 1",
            (str(decision_id),),
        ).fetchone()
    except sqlite3.OperationalError:
        row = None
    if row is None:
        return None
    values = dict(zip(EVIDENCE_COLUMNS, row))
    payload = _decode_evidence_row(values)
    return _evidence_payload_view(values, payload)


def _fetch_decision_evidence_history(db, decision_id, *, as_of=None):
    if as_of is not None:
        selection = _decision_evidence_selection(
            db, decision_id, as_of=as_of)
        return [
            _history_entry_from_info(info)
            for info in selection["visibleHistory"]
        ]
    try:
        rows = db.execute(
            "SELECT " + ",".join(EVIDENCE_COLUMNS) +
            " FROM lock_in_decision_evidence WHERE decision_id=? "
            "ORDER BY evidence_revision",
            (str(decision_id),),
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    history = []
    for row in rows:
        values = dict(zip(EVIDENCE_COLUMNS, row))
        payload = _decode_evidence_row(values)
        info = _evidence_revision_cutoff_status(
            db, values, payload, cutoff_dt=None)
        history.append(_history_entry_from_info(info))
    return history


def _build_evidence_retrospective_validation(
        evidence, decision, selection):
    """Report actual later verification/import/attachment times separately."""
    info = selection.get("selected") if isinstance(selection, dict) else None
    records = list((info or {}).get("linkedRecords") or [])
    if isinstance(evidence, dict):
        claimed = evidence.get("claimed") or {}
        actual = evidence.get("actualRecord") or {}
        decision_at = claimed.get("decisionAt") or decision.get("decisionAt")
        persisted_at = evidence.get("persistedAt")
        attached_at = (
            evidence.get("evidenceAttachedAt")
            or actual.get("evidenceAttachedAt"))
    else:
        decision_at = decision.get("decisionAt")
        persisted_at = None
        attached_at = None
    decision_at_dt = _optional_canonical_ts(decision_at)
    recorded_at_dt = _optional_canonical_ts(decision.get("recordedAt"))
    persisted_dt = _optional_canonical_ts(persisted_at)
    attached_dt = _optional_canonical_ts(attached_at)
    imported_dts = [
        _optional_canonical_ts(item.get("importedAt")) for item in records]
    verified_dts = [
        _optional_canonical_ts(item.get("verifiedAt")) for item in records]
    imported_dts = [item for item in imported_dts if item is not None]
    verified_dts = [item for item in verified_dts if item is not None]
    latest_import = max(imported_dts) if imported_dts else None
    latest_verify = max(verified_dts) if verified_dts else None
    cutoff_dt = selection.get("cutoffDt") if isinstance(selection, dict) else None
    record_summaries = []
    for item in records:
        record_summaries.append({
            "evidenceId": item.get("evidenceId"),
            "found": bool(item.get("found")),
            "method": item.get("verificationMethod"),
            "sourceIdentity": item.get("sourceIdentity"),
            "artifactDigest": item.get("artifactDigest"),
            "captureId": item.get("captureId"),
            "providerProof": item.get("providerProof"),
            "fixtureOnly": bool(item.get("fixtureOnly")),
            "synthetic": bool(item.get("synthetic")),
            "importedAt": item.get("importedAt"),
            "verifiedAt": item.get("verifiedAt"),
            "providerPublishedAt": item.get("providerPublishedAt"),
            "actualObservedAt": item.get("actualObservedAt"),
            "verifiedSourcePublishedAt": item.get("verifiedSourcePublishedAt"),
            "retentionExpiresAt": item.get("retentionExpiresAt"),
            "currentVerified": bool(item.get("currentVerified")),
            "verifiedAtCutoff": item.get("verifiedAtCutoff"),
            "availableAtCutoff": item.get("availableAtCutoff"),
            "expiredAtCutoff": bool(item.get("expiredAtCutoff")),
        })
    return {
        "contractVersion": EVIDENCE_ASOF_CONTRACT_VERSION,
        "decisionAt": decision.get("decisionAt"),
        "recordedAt": decision.get("recordedAt"),
        "sourceEventTime": decision_at,
        "evidencePersistedAt": persisted_at,
        "evidenceAttachedAt": attached_at,
        "importedAt": _canonical_iso(latest_import),
        "verifiedAt": _canonical_iso(latest_verify),
        "providerPublishedAt": next((
            item.get("providerPublishedAt") for item in records
            if item.get("providerPublishedAt")), None),
        "actualObservedAt": next((
            item.get("actualObservedAt") for item in records
            if item.get("actualObservedAt")), None),
        "verifiedLaterThanSourceEvent": bool(
            latest_verify is not None and decision_at_dt is not None
            and latest_verify > decision_at_dt),
        "verifiedLaterThanDecisionRecord": bool(
            latest_verify is not None and recorded_at_dt is not None
            and latest_verify > recorded_at_dt),
        "verifiedLaterThanEvidencePersisted": bool(
            latest_verify is not None and persisted_dt is not None
            and latest_verify > persisted_dt),
        "attachedLaterThanSourceEvent": bool(
            attached_dt is not None and decision_at_dt is not None
            and attached_dt > decision_at_dt),
        "attachedLaterThanDecisionRecord": bool(
            attached_dt is not None and recorded_at_dt is not None
            and attached_dt > recorded_at_dt),
        "verificationAvailableAtAsOf": (
            None if cutoff_dt is None else bool(
                latest_verify is not None and latest_verify <= cutoff_dt)),
        "records": record_summaries,
        "note": (
            "Retrospective validation reports actual later verification/import/"
            "attachment timestamps separately from the historical local state "
            "known at asOf; it never backdates local availability."
        ),
    }


def _current_linked_evidence_safety(db, evidence, *, cutoff_dt=None,
                                    decision=None, selection=None):
    """Apply current C03 safety and cutoff eligibility to selected evidence."""
    summary = _evidence_summary(evidence) or {}
    evidence_class = summary.get("evidenceClass")
    recorded_authority = bool(summary.get("authoritativeVerified"))
    recorded_independent = bool(summary.get("independentSourceVerified"))
    recorded_prospective = bool(summary.get("prospectiveEligible"))
    eligibility = (
        evidence.get("prospectiveEligibility")
        if isinstance(evidence, dict) else {}) or {}
    recorded_authoritative_prospective = bool(
        eligibility.get("authoritativeEligible"))
    linked_ids = _linked_evidence_ids_from_payload(evidence)
    record_statuses = []
    for evidence_id in linked_ids:
        try:
            record = _fetch_evidence_record(db, evidence_id)
        except Exception:  # noqa: BLE001
            record = None
        status = _evidence_record_timing_status(record, cutoff_dt)
        if not status.get("evidenceId"):
            status["evidenceId"] = evidence_id
        record_statuses.append(status)
    blockers = []
    authority_expected = bool(
        recorded_authority or recorded_independent
        or evidence_class in (
            "independently_verified_contemporaneous",
            "independently_verified_retrospective"))
    if authority_expected and not linked_ids:
        blockers.append("NO_LINKED_EVIDENCE_RECORDS")
    for status in record_statuses:
        relevant_codes = []
        if authority_expected:
            relevant_codes.extend(status.get("currentBlockers") or [])
            relevant_codes.extend(status.get("cutoffBlockers") or [])
        elif cutoff_dt is not None:
            # Local/self-reported links remain local evidence; only explicit
            # cutoff unavailability (e.g. expired retention or not yet
            # imported) is surfaced here, while ordinary structural
            # verification blockers stay in verificationBlockers/advisories.
            for code in status.get("cutoffBlockers") or []:
                if code in (
                        "EVIDENCE_RETENTION_EXPIRED",
                        "EVIDENCE_NOT_IMPORTED_AT_CUTOFF",
                        "EVIDENCE_IMPORT_TIME_UNKNOWN"):
                    relevant_codes.append(code)
        cutoff_blockers = list(status.get("cutoffBlockers") or [])
        if authority_expected or cutoff_dt is not None:
            for code in cutoff_blockers:
                if code in (
                        "EVIDENCE_RETENTION_EXPIRED",
                        "EVIDENCE_IMPORT_TIME_UNKNOWN"):
                    relevant_codes.append(code)
        for code in relevant_codes:
            if code and code not in blockers:
                blockers.append(code)
        if (status.get("timingUncertain") and cutoff_dt is not None
                and authority_expected):
            if HISTORICAL_EVIDENCE_TIMING_UNKNOWN not in blockers:
                blockers.append(HISTORICAL_EVIDENCE_TIMING_UNKNOWN)
    all_current_verified = bool(
        linked_ids and all(
            status.get("found") and status.get("currentVerified")
            for status in record_statuses))
    all_cutoff_verified = True
    if cutoff_dt is not None:
        all_cutoff_verified = bool(
            linked_ids and all(
                status.get("availableAtCutoff") is True
                and status.get("verifiedAtCutoff") is True
                and not status.get("timingUncertain")
                for status in record_statuses))
    if authority_expected:
        effective_authority = bool(
            recorded_authority and all_current_verified
            and (cutoff_dt is None or all_cutoff_verified))
        if not effective_authority:
            if CURRENT_SAFETY_DOWNGRADED not in blockers:
                blockers.append(CURRENT_SAFETY_DOWNGRADED)
    else:
        effective_authority = bool(recorded_authority)
    if authority_expected and not effective_authority:
        effective_prospective = False
    else:
        effective_prospective = recorded_prospective
    if decision is not None and decision.get("recordedAt") in (None, ""):
        if DECISION_RECORDED_AT_UNKNOWN not in blockers:
            blockers.append(DECISION_RECORDED_AT_UNKNOWN)
        effective_prospective = False
        effective_authority = False
    if not blockers and authority_expected and not effective_authority:
        blockers.append(CURRENT_SAFETY_DOWNGRADED)
    effective_authoritative_prospective = bool(
        recorded_authoritative_prospective and effective_authority
        and effective_prospective)
    downgraded = bool(
        (recorded_authority or authority_expected) and not effective_authority)
    validation = _build_evidence_retrospective_validation(
        evidence, decision or {}, selection or {})
    source_availability = "available"
    if authority_expected and not effective_authority:
        if any(status.get("expiredAtCutoff") for status in record_statuses):
            source_availability = "expired_at_cutoff"
        elif any(status.get("notYetImportedAtCutoff")
                 for status in record_statuses):
            source_availability = "not_yet_imported_at_cutoff"
        elif any(not status.get("found") for status in record_statuses):
            source_availability = "linked_source_missing"
        elif any(status.get("verifiedAtCutoff") is False
                 for status in record_statuses):
            source_availability = "verification_not_available_at_cutoff"
        elif not all_current_verified:
            source_availability = "current_safety_unverified"
    return {
        "contractVersion": EVIDENCE_ASOF_CONTRACT_VERSION,
        "recordIds": linked_ids,
        "records": record_statuses,
        "blockers": list(dict.fromkeys(blockers)),
        "recordedAuthoritativeVerified": recorded_authority,
        "recordedIndependentSourceVerified": recorded_independent,
        "recordedProspectiveEligible": recorded_prospective,
        "recordedAuthoritativeProspectiveEligible": (
            recorded_authoritative_prospective),
        "effectiveAuthoritativeVerified": effective_authority,
        "effectiveIndependentSourceVerified": bool(
            recorded_independent and effective_authority),
        "effectiveProspectiveEligible": effective_prospective,
        "effectiveAuthoritativeProspectiveEligible": (
            effective_authoritative_prospective),
        "downgradedFromRecordedAuthority": downgraded,
        "sourceAvailability": source_availability,
        "retrospectiveValidation": validation,
    }


def resolve_decision_state(db, decision_id, *, as_of=None):
    """Public canonical C05 historical as-of decision/evidence resolver.

    Returns a contract envelope with decision availability and the selected
    historical evidence state.  When ``as_of`` precedes local decision
    recording, no decision or evidence is exposed (``decisionAvailable`` is
    false and the reason is explicit); when ``as_of`` precedes a later
    attachment, the earlier evidence revision is returned.  With ``as_of=None``
    the current latest view is returned unchanged.
    """
    decision_id = _text_id(decision_id, "decisionId")
    as_of_norm = None
    cutoff_dt = None
    if as_of is not None:
        as_of_norm = _stamp(as_of)
        cutoff_dt = _parse_ts(as_of_norm, "asOf")
    envelope = {
        "contractVersion": EVIDENCE_ASOF_CONTRACT_VERSION,
        "decisionId": decision_id,
        "asOf": as_of_norm,
        "cutoffSource": "requested" if as_of is not None else "current",
        "decisionExists": False,
        "decisionAvailable": False,
        "availability": "not_found",
        "reason": "DECISION_NOT_FOUND",
        "decision": None,
    }
    raw = _fetch_decision_raw(db, decision_id)
    if raw is None:
        return envelope
    envelope["decisionExists"] = True
    recorded_status = _decision_recorded_status(raw, cutoff_dt)
    if cutoff_dt is not None:
        envelope["decisionTimingUncertain"] = not recorded_status["timingKnown"]
        if recorded_status["availableAtCutoff"] is False:
            envelope.update({
                "decisionAvailable": False,
                "availability": "unavailable_at_cutoff",
                "reason": DECISION_NOT_RECORDED_AT_CUTOFF,
            })
            return envelope
    view = _decision_with_evidence(
        db, raw, as_of=as_of_norm, cutoff_dt=cutoff_dt)
    if view is None:
        envelope.update({
            "decisionAvailable": False,
            "availability": "unavailable_at_cutoff",
            "reason": DECISION_NOT_RECORDED_AT_CUTOFF,
        })
        return envelope
    envelope.update({
        "decisionAvailable": True,
        "availability": "available",
        "reason": None,
        "decision": view,
        "evidence": view.get("evidence"),
        "evidenceAvailability": view.get("evidenceAvailability"),
        "evidenceRevision": view.get("evidenceRevision"),
        "evidenceHistory": view.get("evidenceHistory"),
        "historicalClassification": view.get("historicalClassification"),
        "currentSafety": view.get("currentSafety"),
        "retrospectiveValidation": view.get("retrospectiveValidation"),
        "recordedAt": view.get("recordedAt"),
        "decisionAt": view.get("decisionAt"),
    })
    return envelope


def _legacy_decision_evidence(decision):
    """Build explicit read-only legacy evidence without fabricating times."""
    from . import schedule as schedule_model

    league = str(decision["leagueId"])
    roster = str(decision["rosterId"])
    player = str(decision["playerId"])
    week = int(decision["week"])
    ids = [str(game_id) for game_id in decision.get("gameIds") or []]
    game_inputs = list(decision.get("gameInputs") or [])
    for game_id in ids:
        if not any(str(item.get("gameId")) == game_id for item in game_inputs):
            game_inputs.append({"gameId": game_id})
    decision_dt = _parse_ts(decision["decisionAt"], "decisionAt")
    recorded_dt = _parse_ts(decision["recordedAt"], "recordedAt")
    issued_norm = decision["forecastIssuedAt"]
    snapshot = {
        "season": None,
        "scoringVersion": decision.get("scoringVersion"),
    }
    try:
        identity, group_key = _build_canonical_identity(
            league=league, roster=roster, player=player, week=week, ids=ids,
            snapshot=snapshot, game_inputs=game_inputs, decision_dt=decision_dt,
            scoring_version=decision["scoringVersion"],
            model_version=decision.get("modelVersion"),
            weights=decision.get("scoringWeights") or {},
        )
    except (ValueError, DecisionEvidenceError):
        season = schedule_model.season_for_timestamp(decision_dt.isoformat())
        weights_hash = _sha256_canonical(
            {str(k): float(v) for k, v in (decision.get("scoringWeights") or {}).items()})
        season_text = str(season) if season else None
        matchup_id = f"{league}:{season or 'unknown'}:{week}"
        group_payload = {
            "leagueId": league, "rosterId": roster,
            "season": season_text, "matchupId": matchup_id,
            "matchupWeek": week, "playerId": player,
        }
        event_payload = {
            "leagueId": league, "season": season_text,
            "matchupId": matchup_id, "matchupWeek": week, "playerId": player,
        }
        group_key = "li_pw_" + _sha256_canonical(group_payload)[:24]
        event_key = "li_ev_" + _sha256_canonical(event_payload)[:24]
        sorted_ids = sorted(ids)
        player_game_keys = {
            gid: "li_pg_" + _sha256_canonical(
                {**group_payload, "gameId": gid})[:24]
            for gid in sorted_ids
        }
        event_game_keys = {
            gid: "li_eg_" + _sha256_canonical(
                {**event_payload, "gameId": gid})[:24]
            for gid in sorted_ids
        }
        scoring_config = {
            "scoringVersion": decision["scoringVersion"],
            "modelVersion": decision.get("modelVersion"),
            "scoringWeightsHash": weights_hash,
        }
        identity = {
            "identityVersion": CANONICAL_IDENTITY_VERSION,
            "leagueId": league, "rosterId": roster,
            "season": season_text,
            "seasonSource": "derived_from_decision_at",
            "matchupId": matchup_id,
            "matchupSource": "derived_league_season_week",
            "matchupWeek": week, "playerId": player,
            "gameIds": sorted_ids,
            "gameKeys": [
                {"gameId": gid, "playerGameKey": player_game_keys[gid],
                 "eventGameKey": event_game_keys[gid]}
                for gid in sorted_ids
            ],
            "playerWeekKey": group_key,
            "eventWeekKey": event_key,
            "playerGameKeys": player_game_keys,
            "eventGameKeys": event_game_keys,
            "scoringConfiguration": scoring_config,
            "scoringConfigurationKey": "li_sc_" + _sha256_canonical(
                scoring_config)[:24],
        }
    odds = decision.get("odds") or {}
    built = _build_decision_evidence(
        decision_id=decision["decisionId"], decision_norm=decision_dt.isoformat(),
        deadline_norm=decision.get("deadline"), score=decision["scoreToBeat"],
        action=decision.get("action") or "unknown", ids=ids,
        requested_ids=list(ids),
        score_source=decision.get("scoreSource") or "user_entered",
        eligibility_source=decision.get("eligibilitySource") or "user_entered",
        issued_norm=issued_norm, snapshot=snapshot, game_inputs=game_inputs,
        odds=odds, weights=decision.get("scoringWeights") or {},
        scoring_version=decision["scoringVersion"],
        model_version=decision.get("modelVersion"),
        schedule_version=decision.get("scheduleVersion"),
        recorded_at=decision["recordedAt"], recorded_dt=recorded_dt,
        decision_dt=decision_dt, case_kind="legacy_decision",
        case_label=None, evidence_record=None, canonical_identity=identity,
        group_key=group_key, revision_of=None,
        snapshot_selection={"mode": "legacy_record"}, legacy=True,
    )
    evidence = built["evidence"]
    evidence.pop("persisted", None)
    evidence["legacy"] = True
    return evidence


def decision_selection_sort_key(decision):
    """Frozen sort key for repeated/revised decisions in a canonical group.

    Excluded fixture/scheduled-plan records sort last and are never selected
    as representative evidence.  Remaining records use the immutable claimed
    decision time, then the actual local record time, then decision ID.
    """
    evidence = decision.get("evidence") or _legacy_decision_evidence(decision)
    classification = evidence.get("classification") or {}
    selection = evidence.get("selection") or {}
    excluded = bool(classification.get("excludedFromEvidence"))
    return (
        1 if excluded else 0,
        str(selection.get("decisionAt") or decision.get("decisionAt") or ""),
        str(selection.get("recordedAt") or decision.get("recordedAt") or ""),
        str(decision.get("decisionId") or ""),
    )


def decision_group_key(decision):
    """Return the canonical player-week group key for a recorded decision."""
    evidence = decision.get("evidence")
    if not isinstance(evidence, dict):
        evidence = _legacy_decision_evidence(decision)
    group_key = evidence.get("groupKey")
    if not group_key:
        identity = evidence.get("canonicalIdentity") or {}
        group_key = identity.get("playerWeekKey")
    return group_key


def decision_groups(decisions):
    """Group decisions by canonical player-week identity under the frozen rule.

    The rule is deterministic and input-order independent.  Within each group
    the first item from :func:`decision_selection_sort_key` is the
    representative; all remaining items are retained as duplicate revisions
    and excluded fixture/scheduled-plan rows sort last.
    """
    groups = {}
    for decision in decisions:
        key = decision_group_key(decision)
        if key is None:
            key = "li_pw_unknown:" + str(decision.get("decisionId"))
        groups.setdefault(key, []).append(decision)
    result = []
    for key in sorted(groups):
        items = sorted(groups[key], key=decision_selection_sort_key)
        representative = items[0]
        result.append({
            "groupKey": key,
            "representativeDecisionId": representative.get("decisionId"),
            "decisions": [
                {
                    "decisionId": item.get("decisionId"),
                    "sortKey": list(decision_selection_sort_key(item)),
                    "evidenceClass": (
                        (item.get("evidence") or {}).get("classification") or {}
                    ).get("evidenceClass"),
                    "excludedFromEvidence": bool(
                        ((item.get("evidence") or {}).get("classification") or {})
                        .get("excludedFromEvidence")),
                }
                for item in items
            ],
            "duplicateDecisionIds": [
                item.get("decisionId") for item in items[1:]
            ],
        })
    return result


def select_representative_decisions(decisions):
    """Return one deterministically selected decision per canonical group.

    Excluded fixture/scheduled-plan rows remain visible in
    :func:`decision_groups` and in raw listings but are not chosen when a
    non-excluded decision exists for the same group.
    """
    representatives = []
    for group in decision_groups(decisions):
        rep_id = group["representativeDecisionId"]
        representative = next(
            item for item in decisions if item.get("decisionId") == rep_id)
        representatives.append(representative)
    representatives.sort(key=decision_selection_sort_key)
    return representatives


def decision_selection_report(decisions):
    """Summarize canonical deduplication and frozen selection for callers."""
    groups = decision_groups(decisions)
    duplicates = []
    for group in groups:
        rep_id = group["representativeDecisionId"]
        for duplicate_id in group["duplicateDecisionIds"]:
            duplicates.append({
                "groupKey": group["groupKey"],
                "decisionId": duplicate_id,
                "selectedDecisionId": rep_id,
                "reason": "duplicate_player_week_decision",
            })
    return {
        "selectionRule": {
            "version": SELECTION_RULE_VERSION,
            "rule": SELECTION_RULE,
            "groupBasis": "league_roster_season_matchup_player",
            "sortKeys": ["decisionAt", "recordedAt", "decisionId"],
            "excludedClasses": ["excluded_fixture", "excluded_scheduled_plan"],
            "frozen": True,
        },
        "totalDecisions": len(decisions),
        "distinctGroups": len(groups),
        "duplicateDecisionCount": len(duplicates),
        "groups": groups,
        "duplicates": duplicates,
    }


# ---------------------------------------------------------------------------
# Snapshot revision selection and immutable decision storage


def _entry_from_identity(identity, selection=None):
    """Build the Lock-In snapshot entry from one canonical identity."""
    snapshot = identity["payload"]
    payload_issued = (snapshot.get("issuedAt")
                      if isinstance(snapshot, dict) else None)
    resolution = (selection or {}).get("resolution")
    return {
        "rowIssued": identity["representativeStoredIssued"],
        "rowIssuedCanonical": identity["issuedAt"],
        "payloadIssued": payload_issued,
        "issuedAt": identity["issuedAt"],
        "snapshot": snapshot,
        "availability": copy.deepcopy(identity.get("availability") or {}),
        "availableAt": identity.get("availableAt"),
        "publishedAt": (identity.get("availability") or {}).get("publishedAt"),
        "availabilityBasis": (identity.get("availability") or {}).get(
            "availabilityBasis"),
        "availabilityVerified": bool(
            (identity.get("availability") or {}).get("availabilityVerified")),
        "legacyAvailability": bool(
            (identity.get("availability") or {}).get("legacy")),
        "storedKeys": list(identity.get("storedKeys") or []),
        "equivalentStoredKeys": list(
            identity.get("equivalentStoredKeys") or []),
        "resolvedByPublicationIdentity": bool(
            identity.get("resolvedByPublicationIdentity")),
        "rowPayloadTimestampConflictResolved": bool(
            identity.get("rowPayloadTimestampConflictResolved")),
        "resolution": resolution,
        "labels": list(identity.get("labels") or []),
        "skipped": list((selection or {}).get("skipped") or []),
    }


def _snapshots(db, league, roster):
    resolution = snapshot_identity.resolve_snapshot_rows(
        db, league=str(league), roster=str(roster))
    result = []
    for identity in resolution["identities"]:
        selection = {"resolution": snapshot_identity._resolution_metadata(
            identity, purpose="lock_in_snapshot_list", basis="implicit_latest",
            status="available", requested=None, cutoff=None, fallback=False,
            fallback_reason=None, skipped=(), labels=identity.get("labels") or ())}
        result.append(_entry_from_identity(identity, selection))
    return result


def _snapshot_matches_issued(entry, target):
    try:
        target_norm = _parse_ts(str(target), "issuedAt").isoformat()
    except ValueError:
        return False
    keys = {
        item for item in (
            entry.get("rowIssued"), entry.get("rowIssuedCanonical"),
            entry.get("issuedAt")) if item}
    return target_norm in keys


def _revision_expired_evidence(db, league, roster, target):
    for (stored,) in db.execute(
        "SELECT DISTINCT issued_at FROM scorecard_inputs WHERE league=? AND roster=?",
        (str(league), str(roster)),
    ):
        try:
            if _norm_ts(str(stored), "stored issued") == target:
                return True
        except ValueError:
            continue
    for (stored,) in db.execute(
        "SELECT DISTINCT issued FROM snapshots WHERE league=? AND roster=?",
        (str(league), str(roster)),
    ):
        try:
            if _norm_ts(str(stored), "stored issued") == target:
                return True
        except ValueError:
            continue
    try:
        rows = db.execute(
            "SELECT DISTINCT forecast_issued_at FROM lock_in_decisions "
            "WHERE league_id=? AND roster_id=?",
            (str(league), str(roster)),
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    for (stored,) in rows:
        try:
            if _norm_ts(str(stored), "stored issued") == target:
                return True
        except ValueError:
            continue
    return False


def _select_snapshot(db, league, roster, decision_dt, forecast_issued_at):
    """Select one canonical snapshot identity for record or replay.

    Explicit ``forecastIssuedAt`` requests and implicit latest-at-decision
    selection pass the same identity eligibility/conflict rules.  Explicit
    requests never fall back to a different instant; implicit selection may
    fall back to an older valid identity with an explicit resolution label.
    """
    resolution = snapshot_identity.resolve_snapshot_rows(
        db, league=str(league), roster=str(roster))
    if forecast_issued_at is not None:
        requested_dt = _parse_ts(forecast_issued_at, "forecastIssuedAt")
        requested = requested_dt.isoformat()
        selection = snapshot_identity.select_snapshot(
            resolution, requested_issued_at=requested_dt,
            allow_fallback=False, purpose="lock_in_explicit_record")
        if selection["available"]:
            if requested_dt > decision_dt:
                raise ValueError(
                    "forecastIssuedAt cannot be after decisionAt; "
                    "a later forecast cannot be used"
                )
            entry = _entry_from_identity(selection["identity"], selection)
            available, reason = revision_store.snapshot_available_at(
                entry.get("availability"), decision_dt)
            if not available:
                raise ForecastNotPublishedAtDecision(
                    entry["issuedAt"], available_at=entry.get("availableAt"),
                    decision_at=decision_dt.isoformat(), league=str(league),
                    roster=str(roster), operation="record",
                    detail=(f"availability audit: "
                            f"{entry.get('availabilityBasis')} ({reason})"))
            return entry
        if selection["status"] in ("unavailable_conflict",
                                   "unavailable_ineligible"):
            raise snapshot_identity.selection_error(
                selection, league=str(league), roster=str(roster))
        if _revision_expired_evidence(db, league, roster, requested):
            raise ForecastRevisionExpired(
                requested, league=str(league), roster=str(roster), operation="record",
                detail="explicitly requested revision is missing from retained snapshots",
            )
        if any(identity["instant"] > requested_dt
               for identity in resolution["identities"]) or any(
                group["instant"] > requested_dt
                for group in resolution["groups"]):
            raise ForecastRevisionExpired(
                requested, league=str(league), roster=str(roster), operation="record",
                detail="explicitly requested revision is older than retained snapshots",
            )
        raise LookupError(
            f"Requested forecast revision issued at {requested} is not saved for "
            f"league {league} roster {roster}; a later forecast is never substituted"
        )
    selection = snapshot_identity.select_snapshot(
        resolution, as_of=decision_dt, allow_fallback=True,
        purpose="lock_in_implicit_record")
    if selection["available"]:
        return _entry_from_identity(selection["identity"], selection)
    if selection["status"] in ("unavailable_conflict",
                               "unavailable_ineligible"):
        raise snapshot_identity.selection_error(
            selection, league=str(league), roster=str(roster))
    raise LookupError(
        f"No saved forecast revision for league {league} roster {roster} at or "
        f"before decisionAt {decision_dt.isoformat()}; a later forecast is never substituted"
    )


def _load_player_games(snapshot, player, issued_at):
    forecasts = snapshot.get("forecasts") or {}
    games = forecasts.get(player)
    if games is None:
        for key, value in forecasts.items():
            if str(key) == player:
                games = value
                break
    if not isinstance(games, list):
        raise LookupError(
            f"Player {player} has no saved forecast in the selected revision issued at {issued_at}"
        )
    return {str(game.get("gameId")): game for game in games if game.get("gameId") is not None}


def _finite_draws(raw_draws, game_id):
    if raw_draws is None:
        return []
    if not isinstance(raw_draws, (list, tuple, np.ndarray)):
        raise ValueError(f"Saved draws for game {game_id} are invalid")
    draws = []
    for value in raw_draws:
        if isinstance(value, bool):
            raise ValueError(f"Saved draws for game {game_id} must be finite numbers")
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Saved draws for game {game_id} must be finite numbers") from error
        if not math.isfinite(number):
            raise ValueError(f"Saved draws for game {game_id} must be finite numbers")
        draws.append(number)
    return draws


def _snapshot_season_value(snapshot):
    if not isinstance(snapshot, dict):
        return None
    from . import schedule as schedule_model
    for value in (
            snapshot.get("season"),
            (snapshot.get("scheduleCalendar") or {}).get("season")
            if isinstance(snapshot.get("scheduleCalendar"), dict) else None):
        if value in (None, ""):
            continue
        try:
            return schedule_model.normalize_season(value)
        except ValueError:
            return str(value)
    return None


def _calendar_metadata(snapshot, *, db=None, league=None, season=None, cutoff=None):
    """Return validated applicable boundary metadata saved with a snapshot.

    An explicit boundary reference is validated against the snapshot's exact
    historical cutoff using the canonical scope/observed-availability rule.
    Invalid future/foreign/observed-late references never supply verified
    boundary metadata: an earlier eligible same-scope edition may be selected
    with explicit fallback provenance, otherwise boundary evidence is marked
    invalid and the decision cannot confer a prospective grade.
    """
    calendar = snapshot.get("scheduleCalendar")
    calendar = calendar if isinstance(calendar, dict) else {}
    sources_schedule = ((snapshot.get("sources") or {}).get("schedule")
                        if isinstance(snapshot.get("sources"), dict) else {}) or {}
    requested_id = (snapshot.get("boundaryRevisionId")
                    or calendar.get("revisionId")
                    or sources_schedule.get("boundaryRevisionId"))
    if requested_id in (None, ""):
        requested_id = None
    else:
        requested_id = str(requested_id)
    cutoff_value = cutoff or snapshot.get("issuedAt")
    season_value = season if season not in (None, "") else _snapshot_season_value(snapshot)
    selection = None
    selection_provenance = None
    selected = None
    if snapshot and requested_id is not None:
        from . import schedule as schedule_model
        try:
            selection = schedule_model.boundary_revision_selection(
                db, league=(league if league not in (None, "")
                            else snapshot.get("leagueId")),
                season=season_value, boundary_revision_id=requested_id,
                timestamp=cutoff_value, embedded_revision=(calendar or None))
            selection_provenance = schedule_model.boundary_selection_provenance(
                selection)
            selected = selection.get("selectedRevision")
        except (sqlite3.Error, ValueError, KeyError, TypeError):
            selection = None
            selection_provenance = None
            selected = None
    if selection_provenance is not None:
        requested_rejected = bool(selection_provenance.get("requestedRejected"))
        fallback_used = bool(selection_provenance.get("fallbackUsed"))
        selected_id = (selected.get("revisionId")
                       if isinstance(selected, dict) else None)
        boundary_invalid = bool(requested_rejected and selected_id is None)
        if isinstance(selected, dict):
            revision_id = selected_id
            verified = bool(selected.get("verified"))
            week_order = []
            if fallback_used or not (calendar.get("weekOrder")
                                     or snapshot.get("weekOrder")):
                # The validated edition (or fallback edition) supplies the
                # ordered week calendar; a rejected late edition's saved order
                # must not be reused for the fallback edition.
                from . import schedule as schedule_model
                try:
                    week_order = [int(row["week"]) for row in
                                  schedule_model.ordered_boundaries(
                                      selected.get("boundaries") or [])]
                except (ValueError, TypeError, KeyError):
                    week_order = []
            if not week_order:
                week_order = list(calendar.get("weekOrder")
                                  or snapshot.get("weekOrder") or [])
            metadata = {
                "boundaryRevisionId": revision_id,
                "boundaryRevisionKnownFrom": selected.get("knownFrom"),
                "boundaryRevisionSource": (selected.get("source")
                                           or calendar.get("source")
                                           or sources_schedule.get("boundarySource")),
                "boundaryRevisionSourceVersion": (
                    selected.get("sourceVersion")
                    or calendar.get("sourceVersion")
                    or sources_schedule.get("boundarySourceVersion")),
                "boundaryRevisionSourceHash": (
                    selected.get("sourceHash") or selected.get("payloadHash")
                    or calendar.get("sourceHash")
                    or sources_schedule.get("boundarySourceHash")),
                "boundaryRevisionObservedAt": (
                    selected.get("observedAt") or calendar.get("observedAt")
                    or sources_schedule.get("boundaryObservedAt")),
                "boundaryRevisionVerified": verified,
                "boundaryRevisionProvisional": not verified,
                "weekOrder": week_order,
            }
        else:
            metadata = {
                "boundaryRevisionId": None,
                "boundaryRevisionKnownFrom": None,
                "boundaryRevisionSource": None,
                "boundaryRevisionSourceVersion": None,
                "boundaryRevisionSourceHash": None,
                "boundaryRevisionObservedAt": None,
                "boundaryRevisionVerified": False,
                "boundaryRevisionProvisional": True,
                "weekOrder": [],
            }
        metadata.update({
            "boundaryRevisionRequestedId": selection_provenance.get("requestedRevisionId"),
            "boundaryRevisionRequestedRejected": requested_rejected,
            "boundaryRevisionRejectionReason": selection_provenance.get("rejectionReason"),
            "boundaryRevisionFallbackUsed": fallback_used,
            "boundaryRevisionInvalid": boundary_invalid,
            "boundaryRevisionSelectionStatus": selection_provenance.get("status"),
            "boundaryRevisionEffectiveAvailableAt": selection_provenance.get(
                "effectiveAvailableAt"),
            "boundaryRevisionEvidenceReason": selection_provenance.get("reason"),
            "boundarySelection": selection_provenance,
        })
        return metadata
    verified_value = calendar.get("verified")
    if verified_value is None:
        verified_value = sources_schedule.get("boundariesVerified")
    verified = bool(verified_value) if requested_id is not None else False
    return {
        "boundaryRevisionId": requested_id,
        "boundaryRevisionKnownFrom": calendar.get("knownFrom"),
        "boundaryRevisionSource": (calendar.get("source")
                                   or sources_schedule.get("boundarySource")),
        "boundaryRevisionSourceVersion": (calendar.get("sourceVersion")
                                          or sources_schedule.get("boundarySourceVersion")),
        "boundaryRevisionSourceHash": (calendar.get("sourceHash")
                                       or sources_schedule.get("boundarySourceHash")),
        "boundaryRevisionObservedAt": (calendar.get("observedAt")
                                       or sources_schedule.get("boundaryObservedAt")),
        "boundaryRevisionVerified": verified,
        "boundaryRevisionProvisional": (not verified) if requested_id is not None else None,
        "weekOrder": list(calendar.get("weekOrder") or snapshot.get("weekOrder") or []),
    }


def _odds_for_games(game_ids, games, score_to_beat, week, *, calendar_metadata=None):
    ordered_ids = [str(game_id) for game_id in game_ids]
    game_list = [games[game_id] for game_id in game_ids]
    resolution = game_sets.resolve_game_set(
        game_list, week=week, requested_ids=ordered_ids,
        context={"playerGames": game_list})
    coverage = resolution["coverage"]
    odds_games = []
    selected = []
    for entry in resolution["entries"]:
        game_id = entry["gameId"]
        game = games[game_id]
        basis = game.get("forecastBasis")
        reason = entry["reason"]
        if reason == game_sets.REASON_OFFICIAL_STATUS_ZERO:
            draws = []
            probability = 0.0
        elif reason == game_sets.REASON_UNAVAILABLE:
            draws = []
            probability = None
        elif reason == game_sets.REASON_ABSENT_DRAWS:
            draws = []
            probability = None
        elif reason == game_sets.REASON_INVALID_DRAWS:
            # Preserve the existing strict validation error for malformed
            # saved draws in recorded decisions.
            draws = _finite_draws(game.get("_draws"), game_id)
            probability = None
        elif reason == game_sets.REASON_USABLE:
            draws = _finite_draws(game.get("_draws"), game_id)
            probability = round(
                sum(1.0 for value in draws if value > score_to_beat) / len(draws), 5
            )
            selected.append((game_id, draws))
        else:
            draws = []
            probability = None
        probability = _probability(probability, f"pBeatsScoreIfPlays for {game_id}")
        odds_games.append({
            "gameId": game_id,
            "forecastId": game.get("forecastId"),
            "forecastBasis": basis,
            "pBeatsScoreIfPlays": probability,
        })
    path_result = weekly.simulate_weekly_paths(
        [{"gameId": game_id, "draws": draws} for game_id, draws in selected],
        score_to_beat, path_model="independent", week=week)
    weekly_probability = (
        round(float(path_result["pBeats"]), 5)
        if path_result["pBeats"] is not None else None
    )
    weekly_probability = _probability(
        weekly_probability, "pBeatsScoreIfPlaysSelectedGames"
    )
    coverage = dict(coverage)
    coverage["usableGameIds"] = [game_id for game_id, _ in selected]
    coverage["selectedGameIds"] = [game_id for game_id, _ in selected]
    coverage["distributionGameIds"] = [game_id for game_id, _ in selected]
    coverage["probabilityGameIds"] = [game_id for game_id, _ in selected]
    base_odds = {
        "scoreToBeat": score_to_beat,
        "week": week,
        "scope": SCOPE,
        "dependence": DEPENDENCE,
        "rule": RULE,
        "games": odds_games,
        "selectedGameIds": [game_id for game_id, _ in selected],
        "missingGameIds": list(coverage.get("missingGameIds") or []),
        "pBeatsScoreIfPlaysSelectedGames": weekly_probability,
        "weeklyBestIfPlays": path_result["weeklyBest"],
        "pathModelVersion": path_result["pathModelVersion"],
        "probabilityMethod": path_result.get(
            "probabilityMethod", weekly.INDEPENDENT_PROBABILITY_METHOD),
        "weeklyBestQuantileConvention": path_result.get(
            "quantileConvention", weekly.INDEPENDENT_SINGLE_GAME_QUANTILE_CONVENTION),
        **(calendar_metadata or {}),
    }
    base_odds.update(game_sets.coverage_odds_fields(coverage, base_odds))
    return base_odds


def _decision_id(fields):
    canonical = json.dumps(
        fields, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return "li_" + hashlib.sha256(canonical).hexdigest()[:24]


DECISION_COLUMNS = (
    "decision_id", "league_id", "roster_id", "player_id", "week", "decision_at",
    "deadline", "score_to_beat", "game_ids", "action", "score_source",
    "eligibility_source", "forecast_issued_at", "schedule_version", "model_version",
    "scoring_version", "scoring_weights", "comparison_scope", "odds", "game_inputs",
    "recorded_at",
)


def _decision_dict(row):
    if row is None:
        return None
    values = dict(zip(DECISION_COLUMNS, row))
    return {
        "decisionId": values["decision_id"],
        "leagueId": values["league_id"],
        "rosterId": values["roster_id"],
        "playerId": values["player_id"],
        "week": values["week"],
        "decisionAt": values["decision_at"],
        "deadline": values["deadline"],
        "scoreToBeat": values["score_to_beat"],
        "gameIds": json.loads(values["game_ids"]),
        "action": values["action"],
        "scoreSource": values["score_source"],
        "eligibilitySource": values["eligibility_source"],
        "forecastIssuedAt": values["forecast_issued_at"],
        "issuedAt": values["forecast_issued_at"],
        "scheduleVersion": values["schedule_version"],
        "modelVersion": values["model_version"],
        "scoringVersion": values["scoring_version"],
        "scoringWeights": json.loads(values["scoring_weights"]),
        "comparisonScope": values["comparison_scope"],
        "odds": json.loads(values["odds"]),
        "gameInputs": json.loads(values["game_inputs"]),
        "recordedAt": values["recorded_at"],
    }


def _migration_required_read(error):
    from .service import DatabaseMigrationRequiredError
    return DatabaseMigrationRequiredError(
        "Database schema requires an explicit migration or refresh before "
        f"it can be read ({error})",
        details={"sqliteError": str(error)})


def _fetch_decision_raw(db, decision_id):
    try:
        row = db.execute(
            "SELECT " + ",".join(DECISION_COLUMNS) + " FROM lock_in_decisions WHERE decision_id=?",
            (str(decision_id),),
        ).fetchone()
    except sqlite3.OperationalError as error:
        if "no such table" in str(error).lower() or "no such column" in str(error).lower():
            raise _migration_required_read(error) from error
        raise
    return _decision_dict(row)


def _decision_with_evidence(db, decision, *, as_of=None, cutoff_dt=None):
    if decision is None:
        return None
    raw = dict(decision)
    as_of_norm = _stamp(as_of) if as_of is not None else None
    if cutoff_dt is None and as_of_norm is not None:
        cutoff_dt = _parse_ts(as_of_norm, "asOf")
    recorded_status = _decision_recorded_status(raw, cutoff_dt)
    if (cutoff_dt is not None
            and recorded_status["availableAtCutoff"] is False):
        return None
    selection = _decision_evidence_selection(
        db, raw["decisionId"], as_of=as_of_norm)
    history = _fetch_decision_evidence_history(
        db, raw["decisionId"], as_of=as_of_norm)
    persisted = selection.get("selectedPayload")
    evidence_availability = selection.get("availability")
    evidence_timing_uncertain = bool(selection.get("timingUncertain"))
    if persisted is not None:
        evidence = persisted
    else:
        evidence = _legacy_decision_evidence(raw)
        evidence = {**evidence, "persisted": False, "legacy": True}
        if selection.get("hasAnyRows"):
            if evidence_availability in (
                    EVIDENCE_AVAILABILITY_CURRENT,
                    EVIDENCE_AVAILABILITY_PERSISTED):
                evidence_availability = EVIDENCE_AVAILABILITY_UNAVAILABLE
        elif evidence_availability is None:
            evidence_availability = EVIDENCE_AVAILABILITY_LEGACY
    summary = _evidence_summary(evidence) or {}
    verification = evidence.get("verification") or {}
    timing_class = summary.get("timingClass")
    history_summary = [
        {key: value for key, value in item.items() if key != "evidence"}
        for item in history
    ]
    eligibility = evidence.get("prospectiveEligibility") or {}
    recorded_authoritative_prospective = bool(
        eligibility.get("authoritativeEligible"))
    safety_cutoff_dt = cutoff_dt
    if safety_cutoff_dt is None:
        safety_cutoff_dt = _optional_canonical_ts(_utc_now_iso())
    safety = _current_linked_evidence_safety(
        db, evidence, cutoff_dt=safety_cutoff_dt, decision=raw,
        selection=selection)
    decision_timing_uncertain = bool(not recorded_status["timingKnown"])
    if decision_timing_uncertain:
        if DECISION_RECORDED_AT_UNKNOWN not in safety["blockers"]:
            safety["blockers"].append(DECISION_RECORDED_AT_UNKNOWN)
        safety["effectiveAuthoritativeVerified"] = False
        safety["effectiveIndependentSourceVerified"] = False
        safety["effectiveProspectiveEligible"] = False
        safety["effectiveAuthoritativeProspectiveEligible"] = False
        safety["downgradedFromRecordedAuthority"] = bool(
            safety.get("downgradedFromRecordedAuthority")
            or summary.get("authoritativeVerified"))
    if evidence_timing_uncertain:
        if HISTORICAL_EVIDENCE_TIMING_UNKNOWN not in safety["blockers"]:
            safety["blockers"].append(HISTORICAL_EVIDENCE_TIMING_UNKNOWN)
        safety["effectiveAuthoritativeVerified"] = False
        safety["effectiveIndependentSourceVerified"] = False
        safety["effectiveProspectiveEligible"] = False
        safety["effectiveAuthoritativeProspectiveEligible"] = False
        safety["downgradedFromRecordedAuthority"] = bool(
            safety.get("downgradedFromRecordedAuthority")
            or summary.get("authoritativeVerified"))
    safety["decisionTimingUncertain"] = decision_timing_uncertain
    safety["evidenceTimingUncertain"] = evidence_timing_uncertain
    safety["decisionRecordedAt"] = raw.get("recordedAt")
    safety["decisionDecisionAt"] = raw.get("decisionAt")
    effective_authority = bool(
        summary.get("authoritativeVerified")
        and safety.get("effectiveAuthoritativeVerified"))
    effective_prospective = bool(
        safety.get("effectiveProspectiveEligible"))
    if summary.get("excludedFromEvidence") or evidence.get("legacy"):
        effective_prospective = False
        effective_authority = False
    effective_authoritative_prospective = bool(
        recorded_authoritative_prospective
        and effective_authority
        and safety.get("effectiveAuthoritativeProspectiveEligible"))
    prospective_blockers = list(summary.get("prospectiveBlockers") or [])
    for code in safety.get("blockers") or []:
        if code not in prospective_blockers:
            prospective_blockers.append(code)
    verification_blockers = list(
        summary.get("verificationBlockers")
        or eligibility.get("verificationBlockers") or [])
    for code in safety.get("blockers") or []:
        if code not in verification_blockers:
            verification_blockers.append(code)
    historical_classification = {
        "contractVersion": EVIDENCE_ASOF_CONTRACT_VERSION,
        "asOf": as_of_norm,
        "evidenceRevision": (
            persisted.get("persistedRevision")
            if persisted is not None else None),
        "persistedAt": (
            persisted.get("persistedAt") if persisted is not None else None),
        "evidenceClass": summary.get("evidenceClass"),
        "timingClass": summary.get("timingClass"),
        "verificationStatus": summary.get("verificationStatus"),
        "verificationClass": summary.get("verificationClass"),
        "recordedAuthoritativeVerified": bool(
            summary.get("authoritativeVerified")),
        "recordedIndependentSourceVerified": bool(
            summary.get("independentSourceVerified")),
        "recordedProspectiveEligible": bool(
            summary.get("prospectiveEligible")),
        "recordedAuthoritativeProspectiveEligible": (
            recorded_authoritative_prospective),
        "decisionAt": raw.get("decisionAt"),
        "recordedAt": raw.get("recordedAt"),
        "evidenceAttachedAt": evidence.get("evidenceAttachedAt"),
        "note": (
            "Historical recorded classification preserved as metadata; "
            "current/effective authority and prospective eligibility are "
            "reported separately after C03 current-safety and cutoff checks."
        ),
    }
    return {
        **raw,
        "evidence": evidence,
        "evidenceVersion": summary.get("evidenceVersion"),
        "evidenceClass": summary.get("evidenceClass"),
        "timingClass": timing_class,
        "retrospective": timing_class == "retrospective",
        "contemporaneous": timing_class == "contemporaneous",
        "selfReported": summary.get("verificationClass") == "self_reported",
        "verificationStatus": summary.get("verificationStatus"),
        "verificationClass": summary.get("verificationClass"),
        "authoritativeVerified": effective_authority,
        "independentSourceVerified": bool(
            summary.get("independentSourceVerified")
            and safety.get("effectiveIndependentSourceVerified")),
        "evidenceVerificationContractVersion": (
            verification.get("contractVersion") or EVIDENCE_VERIFICATION_VERSION),
        "evidenceVerificationMethod": summary.get("verificationMethod"),
        "evidenceSourceIdentity": summary.get("sourceIdentity"),
        "evidenceArtifactDigest": summary.get("artifactDigest"),
        "evidenceVerificationBlockers": list(
            dict.fromkeys(verification_blockers)),
        "evidenceVerificationResult": summary.get("verificationResult"),
        "evidenceStructuralStatus": summary.get("structuralStatus"),
        "evidenceStructurallyValid": bool(summary.get("structurallyValid")),
        "evidenceIndependentVerified": bool(summary.get("independentVerified")),
        "evidenceCaptureId": summary.get("captureId"),
        "evidenceProviderProof": summary.get("providerProof"),
        "evidenceFixtureOnly": bool(summary.get("fixtureOnly")),
        "evidenceProviderPublishedAt": summary.get("providerPublishedAt"),
        "evidenceActualObservedAt": summary.get("actualObservedAt"),
        "evidenceVerifiedAt": summary.get("verifiedAt"),
        "evidenceVerificationDisposition": verification.get(
            "verificationDispositions") or [],
        "excludedFromEvidence": summary.get("excludedFromEvidence"),
        "exclusionReason": summary.get("exclusionReason"),
        "prospectiveEligible": effective_prospective,
        "authoritativeProspectiveEligible": (
            effective_authoritative_prospective),
        "prospectiveBlockers": list(dict.fromkeys(prospective_blockers)),
        "groupKey": summary.get("groupKey"),
        "selectionRuleVersion": summary.get("selectionRuleVersion"),
        "evidenceRecordIds": list(evidence.get("evidenceRecordIds") or []),
        "evidencePersisted": bool(evidence.get("persisted")),
        "evidenceRevision": (
            persisted.get("persistedRevision")
            if persisted is not None else None),
        "evidenceRevisionCount": len(history),
        "evidenceHistory": history_summary,
        "evidenceAvailability": evidence_availability,
        "evidenceTimingUncertain": evidence_timing_uncertain,
        "decisionTimingUncertain": decision_timing_uncertain,
        "evidenceAsOf": as_of_norm,
        "evidenceRecordedAvailability": recorded_status,
        "historicalClassification": historical_classification,
        "currentSafety": safety,
        "retrospectiveValidation": safety.get("retrospectiveValidation"),
        "evidenceAsOfContractVersion": EVIDENCE_ASOF_CONTRACT_VERSION,
    }


def _fetch_decision(db, decision_id, *, as_of=None):
    return _decision_with_evidence(
        db, _fetch_decision_raw(db, decision_id), as_of=as_of)


def _normalize_evidence_ids(*, evidence_id=None, evidence_ids=None):
    raw = []
    if evidence_id not in (None, ""):
        if isinstance(evidence_id, (list, tuple)):
            raw.extend(evidence_id)
        else:
            raw.append(evidence_id)
    if evidence_ids is not None:
        if isinstance(evidence_ids, str):
            raw.append(evidence_ids)
        elif isinstance(evidence_ids, (list, tuple)):
            raw.extend(evidence_ids)
        else:
            raise DecisionEvidenceError(
                "evidenceIds must be a list of stable evidence IDs",
                code="EVIDENCE_ID_INVALID")
    result = []
    for item in raw:
        text = _text_id(item, "evidenceId")
        if text not in result:
            result.append(text)
    return result


def _load_linked_evidence(db, evidence_ids):
    records = []
    for evidence_id in evidence_ids:
        record = _fetch_evidence_record(db, evidence_id)
        if record is None:
            raise EvidenceRecordNotFound(
                f"Imported authoritative evidence record not found: {evidence_id}")
        records.append(record)
    return records


def record(db, *, league, roster, player, week, decision_at, score_to_beat, game_ids,
           deadline=None, forecast_issued_at=None, action=None,
           score_source="user_entered", eligibility_source="user_entered", now=None,
           season=None, matchup_id=None, case_kind=None, case_label=None,
           evidence_id=None, evidence_ids=None, revision_of=None):
    """Record one immutable Lock-In decision linked to an exact saved revision.

    The claimed decision time, actual local record time, forecast identity,
    score, action, eligible games, declared source labels and authoritative
    verification evidence are persisted independently.  A past decision is
    accepted as retrospective/self-reported evidence; a claimed decision time
    after the actual local record time is rejected unless the caller records an
    explicitly labelled, excluded ``fixture`` or ``scheduled_plan`` case.
    """
    league = _text_id(league, "league")
    roster = _text_id(roster, "roster")
    player = _text_id(player, "player")
    week = _positive_week(week)
    decision_dt = _parse_ts(decision_at, "decisionAt")
    decision_norm = decision_dt.isoformat()
    case_kind = _normalize_case_kind(case_kind)
    if case_label is not None:
        case_label = _text_id(case_label, "caseLabel")
    if case_kind in ("fixture", "scheduled_plan") and not case_label:
        raise DecisionEvidenceError(
            f"caseKind {case_kind} requires an explicit caseLabel; fixture and "
            "scheduled planning cases must be separately labelled and excluded",
            code="CASE_LABEL_REQUIRED",
        )
    explicit_season = _normalize_season_value(season, "season")
    explicit_matchup_id = None
    if matchup_id not in (None, ""):
        explicit_matchup_id = _text_id(matchup_id, "matchupId")
    if revision_of not in (None, ""):
        revision_of = _text_id(revision_of, "revisionOf")
    else:
        revision_of = None
    recorded_at = _now_iso(now)
    recorded_dt = _parse_ts(recorded_at, "now")
    if decision_dt > recorded_dt and case_kind == "decision":
        raise DecisionEvidenceError(
            f"decisionAt {decision_norm} is after actual local record time "
            f"{recorded_at}; retrospective timestamps cannot be later than the "
            "actual local record time (use an explicit labelled fixture or "
            "scheduled_plan case for planning fixtures)",
            code="CLAIMED_DECISION_AFTER_RECORD",
        )
    deadline_norm = None
    if deadline is not None:
        deadline_dt = _parse_ts(deadline, "deadline")
        if decision_dt > deadline_dt:
            raise ValueError("decisionAt cannot be after deadline")
        deadline_norm = deadline_dt.isoformat()
    forecast_raw = forecast_issued_at
    score = _finite_score(score_to_beat)
    ids = parse_game_ids(game_ids)
    action = _normalize_action(action)
    score_source = _validate_source(score_source, "scoreSource")
    eligibility_source = _validate_source(eligibility_source, "eligibilitySource")
    linked_evidence_ids = _normalize_evidence_ids(
        evidence_id=evidence_id, evidence_ids=evidence_ids)

    selected_entry = _select_snapshot(
        db, league, roster, decision_dt, forecast_raw
    )
    snapshot = selected_entry["snapshot"]
    issued_norm = selected_entry["issuedAt"]
    weights = snapshot.get("scoringWeights")
    if not isinstance(weights, dict) or not weights:
        raise ValueError(
            f"Selected forecast revision issued at {issued_norm} has no scoringWeights"
        )
    weights = {str(key): float(value) for key, value in weights.items()}
    if any(not math.isfinite(value) for value in weights.values()):
        raise ValueError("Selected snapshot scoringWeights must be finite numbers")
    scoring = snapshot.get("scoringVersion")
    if not isinstance(scoring, str) or not scoring:
        raise ValueError(
            f"Selected forecast revision issued at {issued_norm} has no scoringVersion"
        )
    model_version = snapshot.get("modelVersion")
    if model_version is not None:
        model_version = str(model_version)
    schedule_version = snapshot.get("scheduleVersion")
    if schedule_version is not None:
        schedule_version = str(schedule_version)

    games_by_id = _load_player_games(snapshot, player, issued_norm)
    calendar_metadata = _calendar_metadata(
        snapshot, db=db, league=league,
        season=(explicit_season if explicit_season is not None else None),
        cutoff=issued_norm)
    game_inputs = []
    for game_id in ids:
        game = games_by_id.get(game_id)
        if game is None:
            raise LookupError(
                f"Game {game_id} is missing from saved forecast revision issued at "
                f"{issued_norm} for player {player}"
            )
        game_week = game.get("week")
        try:
            game_week_int = int(game_week)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Game {game_id} has no valid week in saved forecast revision"
            ) from error
        if game_week_int != week:
            raise ValueError(
                f"Game {game_id} week {game_week_int} does not match decision week {week}"
            )
        raw_tipoff = game.get("tipoff")
        if raw_tipoff is None:
            raise ValueError(f"Game {game_id} has no saved tipoff")
        tipoff_dt = _parse_ts(str(raw_tipoff), f"tipoff for game {game_id}")
        if tipoff_dt <= decision_dt:
            raise ValueError(
                f"decisionAt must be before tipoff for listed game {game_id} "
                f"(tipoff {tipoff_dt.isoformat()})"
            )
        game_input = {
            "gameId": game_id,
            "forecastId": game.get("forecastId"),
            "forecastBasis": game.get("forecastBasis"),
            "week": game_week_int,
            "date": game.get("date"),
            "tipoff": tipoff_dt.isoformat(),
            "weekAssignmentSource": game.get("weekAssignmentSource"),
            "weekAssignmentVerified": bool(game.get("weekAssignmentVerified", False)),
            "boundaryRevisionId": calendar_metadata["boundaryRevisionId"],
            "boundaryRevisionKnownFrom": calendar_metadata["boundaryRevisionKnownFrom"],
            "boundaryRevisionSource": calendar_metadata["boundaryRevisionSource"],
            "boundaryRevisionVerified": calendar_metadata["boundaryRevisionVerified"],
        }
        for boundary_key in (
                "boundaryRevisionRequestedId",
                "boundaryRevisionRequestedRejected",
                "boundaryRevisionRejectionReason",
                "boundaryRevisionFallbackUsed",
                "boundaryRevisionInvalid",
                "boundaryRevisionSelectionStatus",
                "boundaryRevisionEvidenceReason",
                "boundarySelection"):
            if boundary_key in calendar_metadata:
                game_input[boundary_key] = calendar_metadata[boundary_key]
        # Preserve optional explicit weekly-eligibility evidence captured with
        # the saved forecast revision; older snapshots simply omit these keys.
        for evidence_key in (
                "weeklyEligibilityVerified", "weeklyEligibilitySource",
                "weeklyEligibilityEvidence", "authoritativeWeeklyEligibility",
                "weeklyEligibilityConfirmed", "movedGameRemainedEligible",
                "decisionWeekEligible"):
            if evidence_key in game:
                game_input[evidence_key] = game[evidence_key]
        game_inputs.append(game_input)

    canonical_identity, group_key = _build_canonical_identity(
        league=league, roster=roster, player=player, week=week, ids=ids,
        snapshot=snapshot, game_inputs=game_inputs, decision_dt=decision_dt,
        scoring_version=scoring, model_version=model_version, weights=weights,
        explicit_season=explicit_season, explicit_matchup_id=explicit_matchup_id,
    )
    evidence_records = _load_linked_evidence(db, linked_evidence_ids)
    for evidence_record in evidence_records:
        _validate_evidence_match(
            evidence_record, league=league, roster=roster, player=player,
            week=week, ids=ids, decision_norm=decision_norm,
            deadline_norm=deadline_norm, score=score, action=action,
            canonical_identity=canonical_identity,
            forecast_issued_at=issued_norm,
            forecast_ids=[
                {"gameId": entry.get("gameId"),
                 "forecastId": entry.get("forecastId")}
                for entry in game_inputs],
            game_tipoffs=[entry.get("tipoff") for entry in game_inputs])
    odds = _odds_for_games(ids, {game_id: games_by_id[game_id] for game_id in ids},
                           score, week, calendar_metadata=calendar_metadata)
    identity_odds = game_sets.odds_identity_view(odds)
    base_identity_fields = {
        "leagueId": league,
        "rosterId": roster,
        "playerId": player,
        "week": week,
        "decisionAt": decision_norm,
        "deadline": deadline_norm,
        "scoreToBeat": score,
        "gameIds": ids,
        "action": action,
        "scoreSource": score_source,
        "eligibilitySource": eligibility_source,
        "forecastIssuedAt": issued_norm,
        "scheduleVersion": schedule_version,
        "modelVersion": model_version,
        "scoringVersion": scoring,
        "scoringWeights": weights,
        "comparisonScope": SCOPE,
        "odds": identity_odds,
        "gameInputs": game_inputs,
    }
    explicit_identity = bool(
        explicit_season is not None or explicit_matchup_id is not None
        or case_kind != "decision" or case_label is not None
        or revision_of is not None)
    if explicit_identity:
        identity_fields = {
            "leagueId": league,
            "rosterId": roster,
            "playerId": player,
            "week": week,
            "season": canonical_identity["season"],
            "matchupId": canonical_identity["matchupId"],
            "caseKind": case_kind,
            "caseLabel": case_label,
            "revisionOf": revision_of,
            **{key: value for key, value in base_identity_fields.items()
               if key not in ("leagueId", "rosterId", "playerId", "week")},
        }
    else:
        # Default derived-season/matchup decisions keep the baseline-stable
        # identity hash; explicit season/matchup/case/revision identity is
        # reserved for records that opt into those fields.
        identity_fields = base_identity_fields
    decision_id = _decision_id(identity_fields)
    raw_existing = _fetch_decision_raw(db, decision_id)
    if raw_existing is None:
        # Backward-compatible idempotent replay: baseline decisions were keyed
        # without the corrective case/season/matchup identity fields and
        # without additive coverage keys in saved odds.  Check each historic
        # spelling without duplicating the existing immutable row.
        legacy_candidates = [
            {**base_identity_fields, "odds": identity_odds},
            {**base_identity_fields, "odds": odds},
        ]
        if explicit_identity:
            legacy_candidates.append({
                **base_identity_fields,
                "season": canonical_identity["season"],
                "matchupId": canonical_identity["matchupId"],
                "caseKind": case_kind,
                "caseLabel": case_label,
                "revisionOf": revision_of,
            })
        for candidate_fields in legacy_candidates:
            legacy_decision_id = _decision_id(candidate_fields)
            if legacy_decision_id == decision_id:
                continue
            raw_legacy = _fetch_decision_raw(db, legacy_decision_id)
            if raw_legacy is not None:
                decision_id = legacy_decision_id
                raw_existing = raw_legacy
                break
    if raw_existing is not None:
        existing = _fetch_decision(db, decision_id)
        existing_ids = set(existing.get("evidenceRecordIds") or [])
        if (linked_evidence_ids
                and not set(linked_evidence_ids).issubset(existing_ids)):
            attached = attach_evidence(
                db, decision_id, evidence_ids=linked_evidence_ids, now=now)
            attached_view = (_decision_coverage_view(attached)
                             if "gameSetCoverage" not in attached else attached)
            return {**attached_view, "idempotentReplay": True,
                    "evidenceRevisionAppended": True}
        return {**_decision_coverage_view(existing), "idempotentReplay": True}
    for evidence_record in evidence_records:
        if _parse_ts(evidence_record["observedAt"], "observedAt") > recorded_dt:
            raise DecisionEvidenceError(
                f"linked evidence {evidence_record['evidenceId']} was observed at "
                f"{evidence_record['observedAt']}, after the actual local record "
                f"time {recorded_at}",
                code="EVIDENCE_OBSERVED_AFTER_LOCAL_RECORD",
            )
        if evidence_record.get("retentionExpiresAt") not in (None, ""):
            if _parse_ts(
                    evidence_record["retentionExpiresAt"],
                    "retentionExpiresAt") <= recorded_dt:
                raise DecisionEvidenceError(
                    f"linked evidence {evidence_record['evidenceId']} expired "
                    f"under retention at {evidence_record['retentionExpiresAt']}",
                    code="EVIDENCE_RETENTION_EXPIRED",
                )
    requested_forecast = None
    if forecast_raw is not None:
        requested_forecast = _parse_ts(forecast_raw, "forecastIssuedAt").isoformat()
    selected_resolution = selected_entry.get("resolution") or {}
    snapshot_selection = {
        "mode": ("explicit_forecast_issued_at" if forecast_raw is not None
                 else "latest_available_at_or_before_decision"),
        "requestedForecastIssuedAt": requested_forecast,
        "selectedForecastIssuedAt": issued_norm,
        "selectionBoundary": decision_norm,
        "neverSelectsLaterRevision": True,
        "contractVersion": snapshot_identity.CONTRACT_VERSION,
        "resolutionStatus": selected_resolution.get("status"),
        "selectionBasis": selected_resolution.get("selectionBasis"),
        "selectedStoredIssued": selected_resolution.get(
            "selectedStoredIssued", selected_entry.get("rowIssued")),
        "selectedStoredKeys": selected_resolution.get(
            "selectedStoredKeys", selected_entry.get("storedKeys") or []),
        "equivalentStoredKeys": selected_resolution.get(
            "equivalentStoredKeys",
            selected_entry.get("equivalentStoredKeys") or []),
        "fallback": bool(selected_resolution.get("fallback")),
        "fallbackReason": selected_resolution.get("fallbackReason"),
        "resolvedByPublicationIdentity": bool(
            selected_resolution.get("resolvedByPublicationIdentity")),
        "rowPayloadTimestampConflictResolved": bool(
            selected_resolution.get(
                "rowPayloadTimestampConflictResolved")),
        "labels": list(selected_resolution.get("labels") or []),
        "skippedCandidates": list(
            selected_resolution.get("skippedCandidates") or []),
        "publishedAt": selected_entry.get("publishedAt"),
        "availableAt": selected_entry.get("availableAt"),
        "availabilityBasis": selected_entry.get("availabilityBasis"),
        "availabilityVerified": bool(
            selected_entry.get("availabilityVerified")),
        "legacyAvailability": bool(selected_entry.get("legacyAvailability")),
        "publicationAvailability": copy.deepcopy(
            selected_entry.get("availability") or {}),
    }
    built = _build_decision_evidence(
        decision_id=decision_id, decision_norm=decision_norm,
        deadline_norm=deadline_norm, score=score, action=action, ids=ids,
        requested_ids=ids, score_source=score_source,
        eligibility_source=eligibility_source, issued_norm=issued_norm,
        snapshot=snapshot, game_inputs=game_inputs, odds=odds, weights=weights,
        scoring_version=scoring, model_version=model_version,
        schedule_version=schedule_version, recorded_at=recorded_at,
        recorded_dt=recorded_dt, decision_dt=decision_dt, case_kind=case_kind,
        case_label=case_label, evidence_records=evidence_records,
        canonical_identity=canonical_identity, group_key=group_key,
        revision_of=revision_of, snapshot_selection=snapshot_selection,
        attached_at=recorded_at, snapshot_retention=True,
    )
    db.execute(
        "INSERT INTO lock_in_decisions (" + ",".join(DECISION_COLUMNS) + ") "
        "VALUES (" + ",".join("?" for _ in DECISION_COLUMNS) + ")",
        (
            decision_id, league, roster, player, week, decision_norm, deadline_norm,
            score, json.dumps(ids), action, score_source, eligibility_source,
            issued_norm, schedule_version, model_version, scoring,
            json.dumps(weights, sort_keys=True), SCOPE, json.dumps(odds),
            json.dumps(game_inputs), recorded_at,
        ),
    )
    _insert_decision_evidence(db, decision_id, built, recorded_at)
    db.commit()
    saved = _fetch_decision(db, decision_id)
    return {**_decision_coverage_view(saved), "idempotentReplay": False}


def attach_evidence(db, decision_id, evidence_ids=None, *, evidence_id=None, now=None):
    """Append a new immutable evidence revision to an existing decision.

    Original decision rows and prior evidence revisions are never rewritten.
    This supports importing genuinely dated authoritative evidence later (for
    example from assignment A11) while retaining the original local record
    time, claim time and earlier self-reported classification.
    """
    decision_id = _text_id(decision_id, "decisionId")
    raw = _fetch_decision_raw(db, decision_id)
    if raw is None:
        raise LookupError(f"Lock-In decision not found: {decision_id}")
    requested_ids = _normalize_evidence_ids(
        evidence_id=evidence_id, evidence_ids=evidence_ids)
    if not requested_ids:
        raise DecisionEvidenceError(
            "attach_evidence requires at least one stable evidenceId",
            code="EVIDENCE_ID_REQUIRED")
    existing_evidence = _fetch_decision_evidence(db, decision_id)
    if existing_evidence is None:
        existing_evidence = _legacy_decision_evidence(raw)
        existing_evidence = {
            **existing_evidence, "persisted": False, "legacy": True}
    existing_ids = list(existing_evidence.get("evidenceRecordIds") or [])
    if (set(requested_ids).issubset(set(existing_ids))
            and not existing_evidence.get("legacy")):
        return {**_fetch_decision(db, decision_id), "idempotentReplay": True}
    all_ids = list(existing_ids)
    for item in requested_ids:
        if item not in all_ids:
            all_ids.append(item)
    evidence_records = _load_linked_evidence(db, all_ids)
    canonical_identity = existing_evidence.get("canonicalIdentity")
    group_key = existing_evidence.get("groupKey") or (
        canonical_identity or {}).get("playerWeekKey")
    if not canonical_identity or not group_key:
        raise DecisionEvidenceError(
            "Stored decision evidence is missing canonical identity",
            code="EVIDENCE_IDENTITY_MISSING")
    ids = parse_game_ids(raw["gameIds"])
    decision_dt = _parse_ts(raw["decisionAt"], "decisionAt")
    recorded_dt = _parse_ts(raw["recordedAt"], "recordedAt")
    attached_at = _now_iso(now)
    attached_dt = _parse_ts(attached_at, "now")
    raw_game_inputs = list(raw.get("gameInputs") or [])
    for evidence_record in evidence_records:
        _validate_evidence_match(
            evidence_record, league=raw["leagueId"], roster=raw["rosterId"],
            player=raw["playerId"], week=raw["week"], ids=ids,
            decision_norm=decision_dt.isoformat(), deadline_norm=raw.get("deadline"),
            score=raw["scoreToBeat"], action=raw.get("action") or "unknown",
            canonical_identity=canonical_identity,
            forecast_issued_at=raw["forecastIssuedAt"],
            forecast_ids=[
                {"gameId": entry.get("gameId"),
                 "forecastId": entry.get("forecastId")}
                for entry in raw_game_inputs],
            game_tipoffs=[entry.get("tipoff") for entry in raw_game_inputs])
        if _parse_ts(evidence_record["observedAt"], "observedAt") > attached_dt:
            raise DecisionEvidenceError(
                f"linked evidence {evidence_record['evidenceId']} was observed at "
                f"{evidence_record['observedAt']}, after the local attachment time "
                f"{attached_at}",
                code="EVIDENCE_OBSERVED_AFTER_LOCAL_RECORD",
            )
        if evidence_record.get("retentionExpiresAt") not in (None, ""):
            if _parse_ts(
                    evidence_record["retentionExpiresAt"],
                    "retentionExpiresAt") <= attached_dt:
                raise DecisionEvidenceError(
                    f"linked evidence {evidence_record['evidenceId']} expired "
                    f"under retention at {evidence_record['retentionExpiresAt']}",
                    code="EVIDENCE_RETENTION_EXPIRED",
                )
    try:
        _snapshot_for_decision(db, raw)
        snapshot_retention = True
    except (ForecastRevisionExpired, LookupError, ValueError, KeyError):
        snapshot_retention = False
    actual = existing_evidence.get("actualRecord") or {}
    case_kind = actual.get("caseKind")
    if (existing_evidence.get("legacy") or not case_kind
            or case_kind not in CASE_KINDS):
        case_kind = "decision"
    case_label = actual.get("caseLabel") if case_kind != "decision" else None
    snapshot_selection = (
        (existing_evidence.get("forecast") or {}).get("snapshotSelection"))
    if not isinstance(snapshot_selection, dict):
        snapshot_selection = {"mode": str(snapshot_selection or "stored_record")}
    selection = existing_evidence.get("selection") or {}
    built = _build_decision_evidence(
        decision_id=decision_id, decision_norm=decision_dt.isoformat(),
        deadline_norm=raw.get("deadline"), score=raw["scoreToBeat"],
        action=raw.get("action") or "unknown", ids=ids, requested_ids=ids,
        score_source=raw.get("scoreSource") or "user_entered",
        eligibility_source=raw.get("eligibilitySource") or "user_entered",
        issued_norm=raw["forecastIssuedAt"], snapshot={"season": None},
        game_inputs=list(raw.get("gameInputs") or []), odds=raw.get("odds") or {},
        weights=raw.get("scoringWeights") or {},
        scoring_version=raw["scoringVersion"],
        model_version=raw.get("modelVersion"),
        schedule_version=raw.get("scheduleVersion"), recorded_at=raw["recordedAt"],
        recorded_dt=recorded_dt, decision_dt=decision_dt, case_kind=case_kind,
        case_label=case_label, evidence_records=evidence_records,
        canonical_identity=canonical_identity, group_key=group_key,
        revision_of=selection.get("revisionOf"),
        snapshot_selection=snapshot_selection, attached_at=attached_at,
        snapshot_retention=snapshot_retention,
    )
    revision = _insert_decision_evidence(db, decision_id, built, attached_at)
    db.commit()
    saved = _fetch_decision(db, decision_id)
    return {**saved, "idempotentReplay": False, "evidenceAttached": True,
            "evidenceRevision": revision}


# ---------------------------------------------------------------------------
# Finalization against official final appearance records


def _snapshot_for_decision(db, decision):
    target = decision["forecastIssuedAt"]
    target_dt = _parse_ts(str(target), "forecastIssuedAt")
    resolution = snapshot_identity.resolve_snapshot_rows(
        db, league=str(decision["leagueId"]), roster=str(decision["rosterId"]))
    selection = snapshot_identity.select_snapshot(
        resolution, requested_issued_at=target_dt, allow_fallback=False,
        purpose="lock_in_finalize_snapshot")
    if not selection["available"]:
        if selection["status"] in ("unavailable_conflict",
                                   "unavailable_ineligible"):
            raise snapshot_identity.selection_error(
                selection, league=str(decision["leagueId"]),
                roster=str(decision["rosterId"]),
                message=("Saved snapshot revision is not eligible for "
                         "Lock-In finalization"))
        raise ForecastRevisionExpired(
            target, league=decision["leagueId"], roster=decision["rosterId"],
            operation="finalize",
            detail="the original decision and previously appended results remain readable",
        )
    entry = _entry_from_identity(selection["identity"], selection)
    # D12: a snapshot that was published only after the recorded decision
    # instant is not an eligible Lock-In origin.
    decision_at = decision.get("decisionAt")
    if decision_at:
        decision_dt = _parse_ts(decision_at, "decisionAt")
        available, reason = revision_store.snapshot_available_at(
            entry.get("availability"), decision_dt)
        if not available:
            raise ForecastNotPublishedAtDecision(
                entry["issuedAt"], available_at=entry.get("availableAt"),
                decision_at=decision_dt.isoformat(),
                league=decision.get("leagueId"),
                roster=decision.get("rosterId"), operation="finalize",
                detail=f"availability audit: {reason}")
    snapshot = entry["snapshot"]
    if snapshot.get("scoringVersion") != decision["scoringVersion"]:
        raise ValueError(
            "Saved snapshot revision scoringVersion does not match the Lock-In decision"
        )
    if (snapshot.get("modelVersion") is not None
            and decision["modelVersion"] is not None
            and str(snapshot.get("modelVersion")) != str(decision["modelVersion"])):
        raise ValueError(
            "Saved snapshot revision modelVersion does not match the Lock-In decision"
        )
    weights = snapshot.get("scoringWeights")
    if not isinstance(weights, dict):
        raise ValueError(
            "Saved snapshot revision has no scoringWeights for the Lock-In decision"
        )
    normalized_weights = {str(key): float(value) for key, value in weights.items()}
    if normalized_weights != {
            str(key): float(value)
            for key, value in decision["scoringWeights"].items()}:
        raise ValueError(
            "Saved snapshot revision scoringWeights do not match the Lock-In decision"
        )
    games = _load_player_games(snapshot, decision["playerId"], target)
    for game_input in decision["gameInputs"]:
        game_id = game_input["gameId"]
        game = games.get(game_id)
        if game is None:
            raise ValueError(
                f"Listed game {game_id} is missing from the saved forecast revision "
                f"issued at {target}"
            )
        if game.get("forecastId") != game_input.get("forecastId"):
            raise ValueError(
                f"Saved forecastId for game {game_id} does not match the Lock-In decision"
            )
        if game.get("forecastBasis") != game_input.get("forecastBasis"):
            raise ValueError(
                f"Saved forecastBasis for game {game_id} does not match the Lock-In decision"
            )
        try:
            game_week = int(game.get("week"))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Saved week for game {game_id} is invalid in the forecast revision"
            ) from error
        if game_week != int(game_input.get("week")):
            raise ValueError(
                f"Saved week for game {game_id} does not match the Lock-In decision"
            )
        tipoff = game.get("tipoff")
        if tipoff is None:
            raise ValueError(f"Saved tipoff for game {game_id} is missing")
        normalized_tipoff = _parse_ts(str(tipoff), f"tipoff for game {game_id}").isoformat()
        if normalized_tipoff != game_input.get("tipoff"):
            raise ValueError(
                f"Saved tipoff for game {game_id} does not match the Lock-In decision"
            )
    return entry


def _classify_appearance(appearance):
    """Legacy appearance-state helper backed by the shared source mapping.

    Unknown/blank/unrecognized statuses and missing/invalid/zero minutes for a
    played status stay ``unknown`` (pending); only documented nonappearance
    evidence yields ``dnp``.  Full grading consumers use the shared A17a
    classifier, which additionally validates scoring count evidence.
    """
    if not isinstance(appearance, dict):
        return "unknown"
    from . import result_evidence
    raw_status = (appearance.get("statusRaw") if "statusRaw" in appearance
                  else appearance.get("status"))
    source = (appearance.get("statusSource") or appearance.get("boxSource")
              or "appearance")
    played_flag = appearance.get("played")
    if played_flag is None and "playedVerified" in appearance:
        played_flag = appearance.get("playedVerified")
    if played_flag is None and "statusPlayedFlag" in appearance:
        played_flag = appearance.get("statusPlayedFlag")
    in_box = appearance.get("inBoxScore")
    if in_box is None and "statusInBoxScore" in appearance:
        in_box = appearance.get("statusInBoxScore")
    mapping = result_evidence.map_source_status(
        raw_status, source=source, played=played_flag, in_box_score=in_box)
    raw_minutes = appearance.get("min") if "min" in appearance else appearance.get("minutes")
    if raw_minutes is None:
        minutes_state = "missing"
    elif isinstance(raw_minutes, bool):
        minutes_state = "invalid"
    else:
        try:
            minutes_value = float(raw_minutes)
            if not math.isfinite(minutes_value) or minutes_value < 0:
                minutes_state = "invalid"
            elif minutes_value == 0:
                minutes_state = "zero"
            else:
                minutes_state = "positive"
        except (TypeError, ValueError, OverflowError):
            minutes_state = "invalid"
    if minutes_state == "invalid":
        return "unknown"
    if mapping.get("canonicalStatus") == "played":
        return "played" if minutes_state == "positive" else "unknown"
    if mapping.get("canonicalStatus") == "dnp" and mapping.get("documented"):
        return "unknown" if minutes_state == "positive" else "dnp"
    return "unknown"


def _safe_parse_ts(value, label):
    try:
        return _parse_ts(str(value), label)
    except (TypeError, ValueError):
        return None


def resolve_game_final(db, decision, game_input, now_iso):
    """Default resolver: as-of official final over A13a/A17a/A14a evidence.

    Resolves the actual schedule and boundaries with ``as_of=now_iso``, reads
    the appearance revision observable at ``now_iso`` from the A13a revision
    store (never today's bytes when simulating an earlier grade), classifies
    the outcome and scoring evidence with A17a ``result_evidence`` and marks
    pre-completion/missing observations pending.  The original decision week,
    game IDs and saved inputs are never rewritten.  A custom ``resolver=``
    passed to :func:`finalize` still overrides this default.
    """
    return final_resolution.resolve_final_game(
        db, decision, game_input, now_iso)

def _stamp(now=None):
    if now is None:
        value = datetime.now(timezone.utc)
    elif isinstance(now, datetime):
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now needs an explicit timezone")
        value = now
    elif isinstance(now, str):
        value = _parse_ts(now, "now")
    else:
        raise ValueError("now must be a timezone-qualified timestamp")
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _utc_now_iso():
    """Return the actual current execution timestamp in UTC microseconds."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _cutoff_pair(now, execution_start):
    """Separate the evidence cutoff from the actual execution timestamp.

    ``now`` is the historical evidence cutoff.  When omitted it defaults to
    the real execution time; the returned execution timestamp is always the
    actual wall clock, never an invented microsecond offset from ``now``.
    """
    if now is None:
        return execution_start, "execution_time_default"
    return _stamp(now), "requested"


def _result_table_columns(db):
    try:
        return [row[1] for row in db.execute(
            "PRAGMA table_info(lock_in_decision_results)")]
    except sqlite3.Error:
        return []


def _ensure_result_storage(db):
    columns = set(_result_table_columns(db))
    audit_table = False
    try:
        audit_table = bool(db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            ("lock_in_decision_result_audit",)).fetchone())
    except sqlite3.Error:
        audit_table = False
    if not set(RESULT_EXTRA_COLUMNS) <= columns or not audit_table:
        from . import lock_in_migrations
        lock_in_migrations.migrate(db)


def _next_recorded_stamp(db, decision_id, base_iso=None):
    """Resolve a unique true execution timestamp (PK collision only).

    The base is the actual execution clock.  Microsecond increments are used
    only to avoid a primary-key collision for two genuine result writes in the
    same microsecond; historical replay never derives a timestamp from its
    evidence cutoff.
    """
    base = _parse_ts(base_iso or _utc_now_iso(), "recordedAt")
    candidate = base
    while db.execute(
        "SELECT 1 FROM lock_in_decision_results WHERE decision_id=? AND recorded_at=?",
        (str(decision_id), candidate.isoformat(timespec="microseconds")),
    ).fetchone():
        candidate = candidate + timedelta(microseconds=1)
    return candidate.isoformat(timespec="microseconds")


def _result_sort_dt(value):
    if value in (None, ""):
        return datetime.min.replace(tzinfo=timezone.utc)
    try:
        return _parse_ts(str(value), "result timestamp")
    except (TypeError, ValueError):
        return datetime.min.replace(tzinfo=timezone.utc)


def _result_sort_key(view):
    """Stable ordering by evidence availability/cutoff, then revision.

    The evidence cutoff is primary so a historical replay recorded later never
    supersedes a later authoritative correction.  For equal cutoffs, appended
    revision ordinals (with legacy recordedAt ordering when no revision exists)
    provide deterministic supersession even if wall-clock execution timestamps
    fall in the same microsecond or move backwards.
    """
    recorded_text = str(view.get("recordedAt") or "")
    revision = view.get("resultRevision")
    if revision is not None:
        try:
            revision_key = (1, int(revision), recorded_text)
        except (TypeError, ValueError):
            revision_key = (1, 0, recorded_text)
    else:
        revision_key = (0, 0, recorded_text)
    return (
        _result_sort_dt(view.get("finalizationCutoff")),
        revision_key,
        _result_sort_dt(view.get("recordedAt")),
        recorded_text,
    )


def _result_row_dict(recorded_at, payload_text, *, extra=None):
    payload = json.loads(payload_text) if payload_text else {}
    if not isinstance(payload, dict):
        payload = {"payload": payload}
    extra = extra or {}
    stored_cutoff = extra.get("finalization_cutoff")
    stored_identity = extra.get("result_identity")
    stored_mode = extra.get("result_mode")
    stored_source = extra.get("cutoff_source")
    stored_revision = extra.get("result_revision")
    legacy = not any(value is not None for value in (
        stored_cutoff, stored_identity, stored_mode, stored_source,
        stored_revision))
    recorded_at = str(recorded_at)
    if legacy:
        payload_cutoff = payload.get("finalizationCutoff")
        if not isinstance(payload_cutoff, str) or not payload_cutoff:
            payload_cutoff = None
        cutoff = payload_cutoff or recorded_at
        cutoff_source = (
            "legacy_payload_cutoff" if payload_cutoff
            else "legacy_recorded_at_inferred")
        result_mode = payload.get("resultMode") or RESULT_MODE_LEGACY
        recorded_semantics = (
            payload.get("recordedTimeSemantics") or "legacy_recorded_at")
        identity = (
            stored_identity or payload.get("resultIdentity")
            or _result_identity(
                payload, strip_a18b=("resolverVersion" not in payload)))
        revision = (
            stored_revision if stored_revision is not None
            else payload.get("resultRevision"))
        executed_at = (
            recorded_at
            if payload.get("recordedTimeSemantics") == "execution_time"
            else None)
    else:
        cutoff = (
            stored_cutoff or payload.get("finalizationCutoff") or recorded_at)
        cutoff_source = (
            stored_source or payload.get("finalizationCutoffSource")
            or "requested")
        result_mode = (
            stored_mode or payload.get("resultMode") or RESULT_MODE_CURRENT)
        recorded_semantics = (
            payload.get("recordedTimeSemantics") or "execution_time")
        identity = (
            stored_identity or payload.get("resultIdentity")
            or _result_identity(payload))
        revision = (
            stored_revision if stored_revision is not None
            else payload.get("resultRevision"))
        executed_at = (
            recorded_at if recorded_semantics == "execution_time" else None)
    view = dict(payload)
    view["recordedAt"] = recorded_at
    view["executedAt"] = executed_at
    view["finalizationCutoff"] = cutoff
    view["evidenceCutoff"] = cutoff
    view["finalizationCutoffSource"] = cutoff_source
    view["recordedTimeSemantics"] = recorded_semantics
    view["resultIdentity"] = identity
    view["resultMode"] = result_mode
    view["resultRevision"] = revision
    view["resultIdempotencyVersion"] = RESULT_IDEMPOTENCY_VERSION
    return view


def _result_history(db, decision_id):
    columns = _result_table_columns(db)
    if not columns or not {"decision_id", "recorded_at"} <= set(columns):
        return []
    names = [
        "grade_status", "reason", "payload", "finalization_cutoff",
        "result_identity", "result_mode", "cutoff_source",
        "result_revision",
    ]
    select = [
        f'"{name}"' if name in columns else "NULL" for name in names]
    cursor = db.execute(
        "SELECT recorded_at," + ",".join(select) + " "
        "FROM lock_in_decision_results WHERE decision_id=?",
        (str(decision_id),))
    views = []
    for row in cursor.fetchall():
        values = dict(zip(names, row[1:]))
        values["recorded_at"] = row[0]
        extra = {
            "finalization_cutoff": values.get("finalization_cutoff"),
            "result_identity": values.get("result_identity"),
            "result_mode": values.get("result_mode"),
            "cutoff_source": values.get("cutoff_source"),
            "result_revision": values.get("result_revision"),
        }
        views.append(_result_row_dict(
            values["recorded_at"], values.get("payload"), extra=extra))
    views.sort(key=_result_sort_key)
    total = len(views)
    for index, view in enumerate(views):
        view["resultOrder"] = index
        view["supersededByLaterResult"] = index < total - 1
        view["authoritativeCurrent"] = index == total - 1
    return views


def _latest_result(db, decision_id):
    history = _result_history(db, decision_id)
    return history[-1] if history else None


def _find_equivalent_result(history, payload):
    """Return the earliest stored result revision equivalent to ``payload``."""
    for view in history:
        if _results_equivalent(view, payload):
            return view
    return None


def _canonical_result(payload, *, strip_a18b=False):
    view = {
        key: value for key, value in payload.items()
        if key not in RESULT_RECORD_METADATA_KEYS
    }
    # Additive game-set coverage evidence is derived from the immutable
    # decision and its saved odds; it must not make an otherwise unchanged
    # re-finalization look like a new grading result.  Existing baseline
    # fields (selectedGameIds, missingGameIds and per-game evidence) stay in
    # the canonical view.
    for key in game_sets.COVERAGE_ADDITIVE_KEYS:
        view.pop(key, None)
    view.pop("gameSetCoverage", None)
    provenance = view.get("provenance")
    if isinstance(provenance, dict):
        provenance = dict(provenance)
        provenance.pop("gameSet", None)
        view["provenance"] = provenance
    if isinstance(view.get("weekly"), dict):
        weekly = {
            key: value for key, value in view["weekly"].items()
            if key not in game_sets.COVERAGE_ADDITIVE_KEYS
        }
        provenance = weekly.get("provenance")
        if isinstance(provenance, dict):
            provenance = dict(provenance)
            provenance.pop("gameSet", None)
            weekly["provenance"] = provenance
        view["weekly"] = weekly
    # B02's chronological completion revisions expose when an evidence
    # revision became superseded (`availabilityUntil`).  A later correction
    # closing the interval does not change the evidence applicable at the
    # earlier cutoff, so it must not make an exact historical replay look like
    # a new grade/evidence revision.
    for collection in ("games", "singleGame"):
        entries = view.get(collection)
        if not isinstance(entries, list):
            continue
        normalized_entries = []
        for entry in entries:
            if not isinstance(entry, dict):
                normalized_entries.append(entry)
                continue
            entry = dict(entry)
            completion = entry.get("verifiedCompletion")
            if isinstance(completion, dict):
                completion = dict(completion)
                completion.pop("availabilityUntil", None)
                entry["verifiedCompletion"] = completion
            final_revision = entry.get("finalRevision")
            if isinstance(final_revision, dict):
                final_revision = dict(final_revision)
                final_revision.pop("availabilityUntil", None)
                final_revision.pop("selectedKnownUntil", None)
                entry["finalRevision"] = final_revision
            normalized_entries.append(entry)
        view[collection] = normalized_entries
    if strip_a18b:
        view = final_resolution.canonical_result_view(view, strip_a18b=True)
    return json.dumps(
        view, sort_keys=True, separators=(",", ":"), allow_nan=False,
    )


def _result_identity(payload, *, strip_a18b=False):
    """Canonical decision + grade/evidence revision identity (no record time)."""
    canonical_text = _canonical_result(payload, strip_a18b=strip_a18b)
    canonical = json.loads(canonical_text)
    envelope = {
        "idempotencyVersion": RESULT_IDEMPOTENCY_VERSION,
        "cutoffSemantics": "as_of_finalization_cutoff",
        "canonicalResult": canonical,
    }
    digest = hashlib.sha256(
        json.dumps(envelope, sort_keys=True, separators=(",", ":"),
                   allow_nan=False).encode("utf-8")
    ).hexdigest()
    return f"{RESULT_IDEMPOTENCY_VERSION}:{digest}"


def _results_equivalent(stored, payload):
    """Compare stored and computed results without breaking legacy idempotency.

    Pre-A18b stored results lack the additive resolver/scoring/evidence keys;
    re-finalizing an unchanged baseline grade must not append a duplicate row.
    Results written by A18b carry ``resolverVersion`` and compare in full.
    """
    if not isinstance(stored, dict) or not isinstance(payload, dict):
        return False
    if "resolverVersion" in stored:
        return _canonical_result(stored) == _canonical_result(payload)
    return _canonical_result(stored) == _canonical_result(payload, strip_a18b=True)


AUTHORITATIVE_ELIGIBILITY_SOURCES = frozenset({
    "nba_official_record", "nba_official_schedule", "nba_official_final",
    "sleeper_verified", "sleeper_matchup_calendar",
})


def _authoritative_weekly_eligibility(game_input, resolved):
    """Find explicit authoritative evidence that a moved game stayed eligible.

    A bare boolean or a user-entered/synthetic source is never authoritative;
    the evidence must carry a verified source.
    """
    for source_mapping, from_decision in ((resolved or {}, False), (game_input or {}, True)):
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
            if source_text is None or source_text not in AUTHORITATIVE_ELIGIBILITY_SOURCES:
                continue
            return True, source_text, evidence
    return False, None, None


def _finalize_payload(decision, odds, game_results, *, resolver_name=DEFAULT_RESOLVER,
                      resolver_is_default=True):
    game_ids = decision["gameIds"]
    selected_ids = list(odds["selectedGameIds"])
    selected_set = set(selected_ids)
    eligibility_verified = decision["eligibilitySource"] == "sleeper_verified"
    boundary_invalid_ids = [
        str(entry.get("gameId"))
        for entry in (decision.get("gameInputs") or [])
        if isinstance(entry, dict)
        and entry.get("boundaryRevisionInvalid") is True]
    if boundary_invalid_ids:
        # An explicit future/foreign/observed-late boundary reference without
        # an eligible fallback can never confer verified weekly eligibility or
        # a prospective Lock-In grade.
        eligibility_verified = False
    score_to_beat = float(decision["scoreToBeat"])
    decision_week = int(decision["week"])

    for entry in game_results:
        cancelled = bool(entry.get("cancelled") or entry.get("canceled"))
        identity_verified = entry.get("identityVerified") is not False
        if entry.get("resolutionStatus") == "identity_unverified":
            identity_verified = False
        status = entry.get("status")
        forecast_after = bool(entry.get("forecastAfterTipoff"))
        decision_after = bool(entry.get("decisionAfterTipoff"))
        changed_boundary = bool(entry.get("changedBoundaryAssignment"))
        reschedule_pending = bool(entry.get("reschedulePendingVerification")
                                  or entry.get("rescheduleUnresolved")
                                  or entry.get("resolutionStatus") in {
                                      "postponed_unresolved", "missing_tipoff"})
        saved_week = entry.get("savedWeek")
        if saved_week is None:
            saved_week = decision_week
        resolved_week = entry.get("resolvedWeek")
        week_changed = bool(saved_week is not None and resolved_week is not None
                            and int(saved_week) != int(resolved_week))
        timing_verified = bool(entry.get("timingVerified"))
        week_assignment_verified = bool(entry.get("weekAssignmentVerified"))
        disputed = bool(entry.get("disputedMove"))
        appearance_date = entry.get("appearanceDate")
        resolved_date = entry.get("resolvedDate") or entry.get("actualDate")
        date_mismatch = bool(
            appearance_date and resolved_date
            and str(appearance_date)[:10] != str(resolved_date)[:10])
        authoritative, auth_source, auth_evidence = _authoritative_weekly_eligibility(
            next((item for item in decision.get("gameInputs") or []
                  if str(item.get("gameId")) == str(entry["gameId"])), {}),
            entry)
        # Prefer evidence carried in our per-game provenance/entry fields.
        if not authoritative and entry.get("weeklyEligibilityVerified"):
            source_text = entry.get("weeklyEligibilitySource")
            if source_text in AUTHORITATIVE_ELIGIBILITY_SOURCES:
                authoritative = True
                auth_source = str(source_text)
                auth_evidence = entry.get("weeklyEligibilityEvidence")
        entry["authoritativeWeeklyEligibility"] = bool(authoritative)
        entry["weeklyEligibilitySource"] = auth_source
        entry["weeklyEligibilityEvidence"] = auth_evidence
        entry["movedOutsideDecisionWeek"] = bool(week_changed)
        entry["timingEligible"] = not forecast_after and not decision_after
        entry["crossWeekVerified"] = bool(
            week_changed and timing_verified and week_assignment_verified
            and not changed_boundary)
        entry["crossWeekExcluded"] = bool(
            entry["crossWeekVerified"] and not authoritative)
        scoring_authoritative = entry.get("outcomeAuthoritative")
        if scoring_authoritative is None:
            scoring_authoritative = True
        scoring_authoritative = bool(scoring_authoritative)
        scoring_reason_code = None
        if status == "played" and not scoring_authoritative:
            availability = entry.get("gradeAvailability")
            scoring_status = str(entry.get("scoringStatus") or "")
            if scoring_status == "provisional_unverified_discipline":
                scoring_reason_code = "scoring_provisional"
            elif scoring_status.startswith("unavailable") or availability == (
                    "unavailable_scoring_evidence"):
                scoring_reason_code = "scoring_unavailable"
            else:
                scoring_reason_code = "pending_scoring_evidence"
        entry["scoringReasonCode"] = scoring_reason_code
        if not identity_verified:
            resolution_reason = "identity_unverified"
        elif cancelled:
            resolution_reason = "cancelled"
        elif status == "unknown":
            resolution_reason = "pending_final"
        elif entry.get("resolutionStatus") == "postponed_unresolved":
            resolution_reason = "postponed_unresolved"
        elif entry.get("resolutionStatus") == "missing_tipoff":
            resolution_reason = "missing_tipoff"
        elif reschedule_pending:
            if disputed and not timing_verified:
                resolution_reason = "scheduled_time_fallback_move"
            elif date_mismatch:
                resolution_reason = "appearance_date_mismatch"
            elif entry.get("rescheduleUnresolved"):
                resolution_reason = "reschedule_unresolved"
            else:
                resolution_reason = "reschedule_pending_verification"
        elif changed_boundary:
            resolution_reason = "changed_boundary_assignment"
        elif forecast_after:
            resolution_reason = "forecast_after_tipoff"
        elif decision_after:
            resolution_reason = "decision_after_tipoff"
        elif scoring_reason_code:
            resolution_reason = scoring_reason_code
        elif status == "dnp":
            resolution_reason = "non_appearance"
        elif not eligibility_verified:
            resolution_reason = "unverifiable_eligibility"
        else:
            resolution_reason = "graded"
        entry["resolutionReason"] = resolution_reason
        # Per-game single-game grade (independent from weekly aggregation).
        if not identity_verified:
            single_status, single_reason = "pending", "identity_unverified"
        elif cancelled:
            single_status, single_reason = "excluded", "game_cancelled"
        elif status == "unknown":
            single_status, single_reason = "pending", "pending_final"
        elif reschedule_pending:
            single_status, single_reason = "pending", "reschedule_pending_verification"
        elif changed_boundary:
            single_status, single_reason = "pending", "changed_boundary_assignment"
        elif forecast_after:
            single_status, single_reason = "excluded", "forecast_after_tipoff"
        elif decision_after:
            single_status, single_reason = "excluded", "decision_after_tipoff"
        elif scoring_reason_code:
            single_status, single_reason = "pending", scoring_reason_code
        elif status == "dnp":
            single_status, single_reason = "excluded", "non_appearance"
        elif not eligibility_verified:
            single_status, single_reason = "excluded", "unverifiable_eligibility"
        else:
            single_status, single_reason = "graded", "graded"
        entry["singleGameGradeStatus"] = single_status
        entry["singleGameReason"] = single_reason
        entry["singleGameGraded"] = bool(single_status == "graded" and status == "played")

    def _entry_week_changed(entry):
        saved_week = entry.get("savedWeek")
        if saved_week is None:
            saved_week = decision_week
        resolved_week = entry.get("resolvedWeek")
        return bool(saved_week is not None and resolved_week is not None
                    and int(saved_week) != int(resolved_week))

    missing_ids = [
        g["gameId"] for g in game_results
        if g["status"] == "unknown" and not g.get("cancelled")
        and g.get("identityVerified") is not False
        and g.get("forecastBasis") != "official_status_zero"
    ]
    played_ids = [g["gameId"] for g in game_results if g["status"] == "played"]
    dnp_ids = [g["gameId"] for g in game_results if g["status"] == "dnp"]
    selected_games = [g for g in game_results if g["gameId"] in selected_set]
    selected_scoring_pending_ids = [
        g["gameId"] for g in selected_games
        if g["status"] == "played" and g.get("outcomeAuthoritative") is False
        and not g.get("cancelled")
    ]
    selected_scoring_provisional_ids = [
        gid for gid in selected_scoring_pending_ids
        for g in game_results
        if g["gameId"] == gid
        and g.get("scoringStatus") == "provisional_unverified_discipline"
    ]
    selected_dnp_ids = [
        g["gameId"] for g in selected_games
        if g["status"] == "dnp" and not g.get("cancelled")
    ]
    selected_cancelled_ids = [
        g["gameId"] for g in selected_games
        if (g.get("cancelled") or g.get("canceled"))
        and g.get("identityVerified") is not False
    ]
    cancelled_ids = [
        g["gameId"] for g in game_results
        if (g.get("cancelled") or g.get("canceled"))
        and g.get("identityVerified") is not False
    ]
    identity_ids = [
        g["gameId"] for g in game_results
        if g.get("identityVerified") is False
        or g.get("resolutionStatus") == "identity_unverified"
    ]
    boundary_ids = [
        g["gameId"] for g in game_results
        if g.get("changedBoundaryAssignment") and not g.get("cancelled")
        and g.get("identityVerified") is not False
    ]
    reschedule_ids = [
        g["gameId"] for g in game_results
        if not g.get("cancelled") and g.get("identityVerified") is not False
        and (g.get("reschedulePendingVerification") or g.get("rescheduleUnresolved")
             or g.get("resolutionStatus") in {"postponed_unresolved", "missing_tipoff"})
    ]
    forecast_after_tipoff_ids = [
        g["gameId"] for g in game_results
        if g.get("forecastAfterTipoff") and not g.get("cancelled")
    ]
    decision_after_tipoff_ids = [
        g["gameId"] for g in game_results
        if g.get("decisionAfterTipoff") and not g.get("cancelled")
    ]
    cross_week_excluded_ids = [
        g["gameId"] for g in selected_games if g.get("crossWeekExcluded")
    ]
    authoritative_weekly_ids = [
        g["gameId"] for g in selected_games
        if g.get("crossWeekVerified") and g.get("authoritativeWeeklyEligibility")
    ]

    if identity_ids:
        weekly_status = "pending"
        weekly_reason = "identity_unverified"
    elif selected_cancelled_ids:
        weekly_status = "excluded"
        weekly_reason = "game_cancelled"
    elif missing_ids:
        weekly_status = "pending"
        weekly_reason = "pending_final"
    elif reschedule_ids:
        weekly_status = "pending"
        weekly_reason = "reschedule_pending_verification"
    elif boundary_ids:
        weekly_status = "pending"
        weekly_reason = "changed_boundary_assignment"
    elif forecast_after_tipoff_ids:
        weekly_status = "excluded"
        weekly_reason = "forecast_after_tipoff"
    elif decision_after_tipoff_ids:
        weekly_status = "excluded"
        weekly_reason = "decision_after_tipoff"
    elif cross_week_excluded_ids:
        weekly_status = "excluded"
        weekly_reason = "moved_outside_decision_week"
    elif selected_scoring_pending_ids:
        weekly_status = "pending"
        if (len(selected_scoring_provisional_ids)
                == len(selected_scoring_pending_ids)):
            weekly_reason = "scoring_provisional"
        elif any(g["gameId"] in selected_scoring_pending_ids
                 and (str(g.get("scoringStatus") or "").startswith("unavailable")
                      or g.get("gradeAvailability") == "unavailable_scoring_evidence")
                 for g in selected_games):
            weekly_reason = "scoring_unavailable"
        else:
            weekly_reason = "pending_scoring_evidence"
    elif not selected_ids:
        weekly_status = "excluded"
        weekly_reason = "no_selected_games"
    elif selected_dnp_ids:
        weekly_status = "excluded"
        weekly_reason = "non_appearance"
    elif not eligibility_verified:
        weekly_status = "excluded"
        weekly_reason = "unverifiable_eligibility"
    else:
        weekly_status = "graded"
        weekly_reason = "graded"

    weekly_beat = None
    realized_best = None
    if weekly_status == "graded":
        if selected_games:
            beats = [bool(g.get("_rawBeat")) for g in selected_games]
            weekly_beat = any(beats)
            realized_best = round(
                max(float(g["_rawRealized"]) for g in selected_games), 4)
        else:
            weekly_beat = False

    single_game = []
    for entry in game_results:
        if entry["gameId"] not in selected_set:
            continue
        raw_beat = entry.get("beat")
        realized = entry.get("realizedFpts")
        single_status = entry.get("singleGameGradeStatus")
        single_reason = entry.get("singleGameReason")
        single_game.append({
            "gameId": entry["gameId"],
            "status": entry["status"],
            "played": entry["played"],
            "realizedFpts": realized,
            "pBeatsScoreIfPlays": entry.get("pBeatsScoreIfPlays"),
            "beat": raw_beat,
            "graded": bool(single_status == "graded" and entry["status"] == "played"),
            "gradeStatus": single_status,
            "reason": single_reason,
            "reasonCodes": [single_reason],
            "resolutionStatus": entry.get("resolutionStatus"),
            "resolutionReason": entry.get("resolutionReason"),
            "timingVerified": entry.get("timingVerified"),
            "identityVerified": entry.get("identityVerified"),
            "movedOutsideDecisionWeek": entry.get("movedOutsideDecisionWeek"),
            "provenance": entry.get("provenance"),
            "resolverVersion": entry.get("resolverVersion"),
            "resultState": entry.get("resultState"),
            "scoringStatus": entry.get("scoringStatus"),
            "scoringReason": entry.get("scoringReason"),
            "gradeAvailability": entry.get("gradeAvailability"),
            "outcomeAuthoritative": entry.get("outcomeAuthoritative"),
            "authoritativeFpts": entry.get("authoritativeFpts"),
            "provisionalFpts": entry.get("provisionalFpts"),
            "computedFpts": entry.get("computedFpts"),
            "outcomeEvidence": entry.get("outcomeEvidence"),
        })

    flags = {
        "incompleteResults": bool(missing_ids),
        "nonAppearance": bool(selected_dnp_ids),
        "unverifiableEligibility": not eligibility_verified,
        "reschedulePendingVerification": bool(reschedule_ids),
        "forecastAfterTipoff": bool(forecast_after_tipoff_ids),
        "noSelectedGames": not selected_ids,
        "decisionAfterTipoff": bool(decision_after_tipoff_ids),
        "gameCancelled": bool(selected_cancelled_ids),
        "movedOutsideDecisionWeek": bool(cross_week_excluded_ids),
        "identityUnverified": bool(identity_ids),
        "boundaryReferenceInvalid": bool(boundary_invalid_ids),
        "changedBoundaryAssignment": bool(boundary_ids),
        "scoringProvisional": any(
            g.get("scoringStatus") == "provisional_unverified_discipline"
            for g in game_results),
        "scoringUnavailable": any(
            str(g.get("scoringStatus") or "").startswith("unavailable")
            or g.get("gradeAvailability") == "unavailable_scoring_evidence"
            for g in game_results),
        "scoringPending": bool(selected_scoring_pending_ids),
        "outcomeObservationPending": any(
            g.get("observationPending") for g in game_results),
    }
    reason_codes = [weekly_reason]
    for code, active in (
        ("identity_unverified", bool(identity_ids)),
        ("pending_final", bool(missing_ids)),
        ("changed_boundary_assignment", bool(boundary_ids)),
        ("reschedule_pending_verification", bool(reschedule_ids)),
        ("forecast_after_tipoff", bool(forecast_after_tipoff_ids)),
        ("decision_after_tipoff", bool(decision_after_tipoff_ids)),
        ("game_cancelled", bool(selected_cancelled_ids)),
        ("moved_outside_decision_week", bool(cross_week_excluded_ids)),
        ("scoring_provisional", bool(selected_scoring_pending_ids)
         and weekly_reason == "scoring_provisional"),
        ("scoring_unavailable", bool(selected_scoring_pending_ids)
         and weekly_reason == "scoring_unavailable"),
        ("pending_scoring_evidence", bool(selected_scoring_pending_ids)
         and weekly_reason == "pending_scoring_evidence"),
        ("no_selected_games", not selected_ids),
        ("non_appearance", bool(selected_dnp_ids)),
        ("boundary_reference_invalid", bool(boundary_invalid_ids)),
        ("unverifiable_eligibility", not eligibility_verified),
    ):
        if active and code not in reason_codes:
            reason_codes.append(code)

    public_games = []
    for entry in game_results:
        public_entry = {key: value for key, value in entry.items()
                        if not key.startswith("_")}
        public_games.append(public_entry)

    boundary_revisions = []
    for entry in game_results:
        revision_id = entry.get("boundaryRevisionId")
        if revision_id and revision_id not in boundary_revisions:
            boundary_revisions.append(revision_id)
    verification_gaps = []
    for entry in game_results:
        for gap in entry.get("coverageGaps") or []:
            if gap not in verification_gaps:
                verification_gaps.append(gap)
    game_resolutions = []
    for entry in game_results:
        game_resolutions.append({
            "gameId": entry["gameId"],
            "resolutionStatus": entry.get("resolutionStatus"),
            "resolutionReason": entry.get("resolutionReason"),
            "savedDate": entry.get("savedDate"),
            "savedWeek": entry.get("savedWeek"),
            "savedTipoff": entry.get("savedTipoff"),
            "resolvedDate": entry.get("resolvedDate") or entry.get("actualDate"),
            "resolvedWeek": entry.get("resolvedWeek") or entry.get("actualWeek"),
            "resolvedTipoff": entry.get("resolvedTipoff"),
            "timingVerified": bool(entry.get("timingVerified")),
            "weekAssignmentVerified": bool(entry.get("weekAssignmentVerified")),
            "identityVerified": entry.get("identityVerified") is not False,
            "cancelled": bool(entry.get("cancelled")),
            "disputedMove": bool(entry.get("disputedMove")),
            "changedBoundaryAssignment": bool(entry.get("changedBoundaryAssignment")),
            "movedOutsideDecisionWeek": bool(entry.get("movedOutsideDecisionWeek")),
            "authoritativeWeeklyEligibility": bool(
                entry.get("authoritativeWeeklyEligibility")),
            "forecastAfterTipoff": bool(entry.get("forecastAfterTipoff")),
            "decisionAfterTipoff": bool(entry.get("decisionAfterTipoff")),
            "leadHours": entry.get("leadHours"),
            "scheduleProvenance": (entry.get("provenance") or {}).get("schedule"),
            "resultState": entry.get("resultState"),
            "scoringStatus": entry.get("scoringStatus"),
            "gradeAvailability": entry.get("gradeAvailability"),
            "outcomeAuthoritative": entry.get("outcomeAuthoritative"),
            "observationPending": entry.get("observationPending"),
            "appearanceResolutionStatus": entry.get("appearanceResolutionStatus"),
        })
    saved_coverage = game_sets.coverage_from_odds(odds, decision)
    requested_ids = list(saved_coverage.get("requestedGameIds")
                         or decision["gameIds"])
    eligible_ids = list(saved_coverage.get("usableGameIds") or selected_ids)
    coverage_grading = game_sets.grading_coverage(
        saved_coverage, weekly_status=weekly_status, weekly_reason=weekly_reason,
        selected_played_ids=[g["gameId"] for g in selected_games
                             if g["status"] == "played"],
        selected_dnp_ids=selected_dnp_ids,
        selected_pending_ids=[g["gameId"] for g in selected_games
                              if g["status"] == "unknown"],
        selected_missing_ids=[gid for gid in missing_ids
                              if gid in selected_set],
        selected_cancelled_ids=selected_cancelled_ids,
        selected_excluded_ids=[
            g["gameId"] for g in selected_games
            if g.get("singleGameGradeStatus") == "excluded"
            or g.get("crossWeekExcluded")],
        graded_single_game_ids=[item["gameId"] for item in single_game
                                if item.get("graded")],
        result_game_ids=[g["gameId"] for g in game_results],
        result_played_ids=played_ids,
        result_dnp_ids=dnp_ids,
        result_missing_ids=missing_ids,
        result_cancelled_ids=cancelled_ids,
        result_excluded_ids=[
            g["gameId"] for g in game_results
            if g.get("singleGameGradeStatus") == "excluded"],
        saved_probability=odds.get("pBeatsScoreIfPlaysSelectedGames"),
    )
    weekly_provenance = {
        "decisionWeek": decision_week,
        "eligibilitySource": decision["eligibilitySource"],
        "eligibilityVerified": eligibility_verified,
        "crossWeekExcludedGameIds": sorted(cross_week_excluded_ids),
        "authoritativeWeeklyEligibilityGameIds": sorted(authoritative_weekly_ids),
        "gameResolutions": game_resolutions,
        "gameSet": game_sets.decision_game_set_summary(
            saved_coverage, selected_ids=selected_ids),
        "savedProbabilitySource": "saved_decision_odds",
        "savedProbabilityPathVersion": odds.get("pathModelVersion"),
        "savedProbabilityMethod": odds.get("probabilityMethod"),
    }
    coverage_flat = game_sets.decision_coverage_fields(
        saved_coverage, include_selected=False, include_missing=False)
    payload = {
        "decisionId": decision["decisionId"],
        "gradeStatus": weekly_status,
        "reason": weekly_reason,
        "reasonCodes": reason_codes,
        "flags": flags,
        "rule": RULE,
        "tieRule": TIE_RULE,
        "scoreToBeat": score_to_beat,
        "week": decision["week"],
        "playerId": decision["playerId"],
        "leagueId": decision["leagueId"],
        "rosterId": decision["rosterId"],
        "forecastIssuedAt": decision["forecastIssuedAt"],
        "decisionAt": decision["decisionAt"],
        "modelVersion": decision["modelVersion"],
        "scoringVersion": decision["scoringVersion"],
        "scheduleVersion": decision["scheduleVersion"],
        "eligibilitySource": decision["eligibilitySource"],
        "eligibilityVerified": eligibility_verified,
        "scoreSource": decision["scoreSource"],
        "selectedGameIds": selected_ids,
        "requestedGameIds": requested_ids,
        "eligibleGameIds": eligible_ids,
        **coverage_flat,
        "gameSetCoverage": coverage_grading,
        "playedGameIds": played_ids,
        "dnpGameIds": dnp_ids,
        "nonAppearanceGameIds": selected_dnp_ids,
        "missingGameIds": missing_ids,
        "cancelledGameIds": cancelled_ids,
        "movedOutsideDecisionWeekGameIds": sorted(cross_week_excluded_ids),
        "identityUnverifiedGameIds": sorted(identity_ids),
        "changedBoundaryGameIds": sorted(boundary_ids),
        "games": public_games,
        "beat": weekly_beat,
        "weekly": {
            "selectedGameIds": selected_ids,
            "requestedGameIds": requested_ids,
            "eligibleGameIds": eligible_ids,
            "usableGameIds": list(saved_coverage.get("usableGameIds") or []),
            "omittedGameIds": list(saved_coverage.get("omittedGameIds") or []),
            "coverageStatus": saved_coverage.get("status"),
            "probabilityStatus": saved_coverage.get("probabilityStatus"),
            "pBeatsScoreIfPlaysSelectedGames": odds.get("pBeatsScoreIfPlaysSelectedGames"),
            "pathModelVersion": odds.get("pathModelVersion"),
            "probabilityMethod": odds.get("probabilityMethod"),
            "graded": weekly_status == "graded",
            "gradeStatus": weekly_status,
            "reason": weekly_reason,
            "reasonCodes": reason_codes,
            "beat": weekly_beat,
            "realizedBestFpts": realized_best,
            "scope": odds.get("scope", SCOPE),
            "provenance": weekly_provenance,
        },
        "singleGame": single_game,
        "provenance": weekly_provenance,
        "resolverVersion": final_resolution.RESOLVER_VERSION,
        "responseSemantics": dict(final_resolution.AS_OF_SEMANTICS),
        "decisionEvidence": final_resolution.decision_evidence_summary(decision),
        "outcomeEvidenceSummary": final_resolution.scoring_evidence_summary(
            game_results),
        "scoringEvidenceSummary": final_resolution.scoring_evidence_summary(
            game_results),
        "scheduleVerification": {
            "resolver": resolver_name,
            "resolverVersion": final_resolution.RESOLVER_VERSION,
            "asOfSemantics": dict(final_resolution.AS_OF_SEMANTICS),
            "task5ResolverIntegrated": True,
            "pendingVerification": bool(reschedule_ids or boundary_ids or identity_ids),
            "rescheduleGameIds": sorted(set(reschedule_ids)),
            "missingGameIds": missing_ids,
            "cancelledGameIds": sorted(cancelled_ids),
            "identityUnverifiedGameIds": sorted(identity_ids),
            "changedBoundaryGameIds": sorted(boundary_ids),
            "movedOutsideDecisionWeekGameIds": sorted(cross_week_excluded_ids),
            "decisionAfterTipoffGameIds": sorted(decision_after_tipoff_ids),
            "forecastAfterTipoffGameIds": sorted(forecast_after_tipoff_ids),
            "gameResolutions": game_resolutions,
            "boundaryRevisionIds": sorted(boundary_revisions),
            "boundaryRevisionByGame": {
                entry["gameId"]: entry.get("boundaryRevisionId")
                for entry in game_results
            },
            "boundaryReferenceInvalidGameIds": sorted(boundary_invalid_ids),
            "coverageGaps": verification_gaps,
            "discrepancies": {
                entry["gameId"]: entry.get("scheduleDiscrepancies") or []
                for entry in game_results
                if entry.get("scheduleDiscrepancies")
            },
            "note": (
                "Task 5 resolver verifies actual game date/week and tipoff; "
                "the original decision week and game set remain as issued."
            ),
        },
    }
    return payload


def _compute_finalization(db, decision, *, now=None, resolver=None):
    """Compute one as-of finalization payload without writing any rows."""
    execution_start = _utc_now_iso()
    now_iso, cutoff_source = _cutoff_pair(now, execution_start)
    requested = now is not None
    cutoff_dt = _parse_ts(now_iso, "cutoff")
    final_resolution.validate_finalization_cutoff(db, decision, now_iso)
    recorded_status = _decision_recorded_status(decision, cutoff_dt)
    if requested and not recorded_status["timingKnown"]:
        raise HistoricalDecisionUnavailable(
            f"decision {decision.get('decisionId')} local recordedAt timing "
            f"is unknown at historical cutoff {now_iso}; refusing to "
            "synthesize authoritative historical state",
            code=DECISION_RECORDED_AT_UNKNOWN,
            decision_id=decision.get("decisionId"), as_of=now_iso)
    if recorded_status["availableAtCutoff"] is False:
        raise HistoricalDecisionUnavailable(
            f"decision {decision.get('decisionId')} was not recorded by "
            f"requested cutoff {now_iso}; later decision existence/evidence "
            "is not exposed at this cutoff",
            code=DECISION_NOT_RECORDED_AT_CUTOFF,
            decision_id=decision.get("decisionId"), as_of=now_iso)
    resolved_decision = _decision_with_evidence(
        db, decision, as_of=now_iso if requested else None,
        cutoff_dt=cutoff_dt)
    if resolved_decision is None:
        raise HistoricalDecisionUnavailable(
            f"decision {decision.get('decisionId')} is unavailable at "
            f"cutoff {now_iso}",
            code=DECISION_NOT_RECORDED_AT_CUTOFF,
            decision_id=decision.get("decisionId"), as_of=now_iso)
    # The exact snapshot revision is required before grading. If retention has
    # dropped it, fail explicitly while leaving the decision log and any stored
    # results untouched. Task 7 must retain the snapshot at (league, roster,
    # forecastIssuedAt) for decisions whose latest result is pending.
    _snapshot_for_decision(db, resolved_decision)
    decision = resolved_decision
    final_resolution.validate_finalization_cutoff(db, decision, now_iso)
    resolver_is_default = resolver is None
    resolve = resolver or resolve_game_final
    resolver_name = getattr(resolve, "__name__", type(resolve).__name__)
    game_inputs = {entry["gameId"]: entry for entry in decision["gameInputs"]}
    odds = decision["odds"]
    odds_games = {entry["gameId"]: entry for entry in odds["games"]}
    eligibility_verified = decision["eligibilitySource"] == "sleeper_verified"
    issued_dt = _parse_ts(decision["forecastIssuedAt"], "forecastIssuedAt")
    decision_dt = _parse_ts(decision["decisionAt"], "decisionAt")
    game_results = []
    for game_id in decision["gameIds"]:
        game_input = game_inputs.get(game_id, {"gameId": game_id})
        resolved = resolve(db, decision, game_input, now_iso)
        status = resolved.get("status")
        if status not in {"played", "dnp", "unknown"}:
            raise ValueError(f"Resolver returned invalid status for game {game_id}: {status!r}")
        played = resolved.get("played")
        if played is None and status != "unknown":
            played = status == "played"
        odds_entry = odds_games.get(game_id, {})
        beat = resolved.get("beat")
        realized_fpts = resolved.get("realizedFpts")
        if beat is None and status == "played" and realized_fpts is not None:
            beat = float(realized_fpts) > float(decision["scoreToBeat"])
        saved_date = game_input.get("date")
        saved_week = game_input.get("week")
        saved_tipoff_raw = game_input.get("tipoff")
        saved_tipoff = (str(saved_tipoff_raw).strip()
                        if saved_tipoff_raw not in (None, "") else None)
        parsed_saved = _safe_parse_ts(saved_tipoff, "saved tipoff")
        if parsed_saved is not None:
            saved_tipoff = parsed_saved.isoformat()
        resolved_date_raw = (resolved.get("resolvedDate")
                             or resolved.get("actualDate")
                             or resolved.get("date")
                             or saved_date)
        resolved_date = (str(resolved_date_raw)[:10]
                         if resolved_date_raw not in (None, "") else None)
        resolved_week = resolved.get("resolvedWeek")
        if resolved_week is None:
            resolved_week = resolved.get("actualWeek")
        if resolved_week is None:
            resolved_week = saved_week
        if resolved_week is not None:
            try:
                resolved_week = int(resolved_week)
            except (TypeError, ValueError):
                resolved_week = None
        effective_tipoff_raw = resolved.get("resolvedTipoff")
        if effective_tipoff_raw is None:
            effective_tipoff_raw = (resolved.get("verifiedTipoff")
                                    or resolved.get("tipoff")
                                    or resolved.get("scheduledTipoff"))
        if effective_tipoff_raw is None and not resolver_is_default:
            effective_tipoff_raw = saved_tipoff_raw
        parsed_tipoff = _safe_parse_ts(effective_tipoff_raw, "resolved tipoff")
        effective_tipoff = (parsed_tipoff.isoformat() if parsed_tipoff is not None
                            else (str(effective_tipoff_raw)
                                  if effective_tipoff_raw not in (None, "") else None))
        if "timingVerified" in resolved and resolved.get("timingVerified") is not None:
            timing_verified = bool(resolved.get("timingVerified"))
        else:
            timing_verified = bool(resolved.get("verifiedTipoff"))
        resolution_status = resolved.get("resolutionStatus")
        identity_verified = resolved.get("identityVerified")
        if identity_verified is None:
            identity_verified = resolution_status != "identity_unverified"
        identity_verified = bool(identity_verified)
        if resolution_status == "identity_unverified":
            identity_verified = False
        changed_game_id = bool(resolved.get("changedGameId"))
        cancelled = bool(resolved.get("cancelled") or resolved.get("canceled")
                         or resolution_status == "cancelled")
        postponed = bool(resolved.get("postponed"))
        week_assignment_verified = resolved.get("weekAssignmentVerified")
        if week_assignment_verified is None:
            if resolved.get("changedBoundaryAssignment") is not None:
                week_assignment_verified = not bool(resolved.get("changedBoundaryAssignment"))
            elif resolved.get("assignmentVerified") is not None:
                week_assignment_verified = bool(resolved.get("assignmentVerified"))
            else:
                week_assignment_verified = True
        week_assignment_verified = bool(week_assignment_verified)
        week_changed = resolved.get("weekAssignmentChanged")
        if week_changed is None:
            week_changed = bool(
                saved_week is not None and resolved_week is not None
                and int(saved_week) != int(resolved_week))
        week_changed = bool(week_changed)
        changed_boundary = resolved.get("changedBoundaryAssignment")
        if changed_boundary is None:
            changed_boundary = bool(week_changed and not week_assignment_verified)
        changed_boundary = bool(changed_boundary)
        reschedule_unresolved = resolved.get("rescheduleUnresolved")
        if reschedule_unresolved is None:
            reschedule_unresolved = bool(
                resolution_status in {"postponed_unresolved", "missing_tipoff"}
                or (postponed and not resolved.get("verifiedTipoff")))
        reschedule_unresolved = bool(reschedule_unresolved)
        date_changed = bool(
            saved_date and resolved_date
            and str(saved_date)[:10] != str(resolved_date)[:10])
        tipoff_changed = bool(
            saved_tipoff and effective_tipoff and saved_tipoff != effective_tipoff)
        disputed = resolved.get("disputedMove")
        if disputed is None:
            disputed = bool(resolved.get("rescheduled") or date_changed
                            or week_changed or tipoff_changed
                            or bool(resolved.get("reschedulePendingVerification")))
        disputed = bool(disputed)
        if not resolution_status:
            if cancelled:
                resolution_status = "cancelled"
            elif not identity_verified:
                resolution_status = "identity_unverified"
            elif reschedule_unresolved:
                resolution_status = ("postponed_unresolved" if postponed
                                     else "missing_tipoff")
            elif timing_verified:
                resolution_status = "verified"
            elif effective_tipoff:
                resolution_status = "scheduled_time_fallback"
            else:
                resolution_status = "missing_tipoff"
        lead_hours = resolved.get("leadHours")
        if lead_hours is None and parsed_tipoff is not None:
            lead_hours = round(
                (parsed_tipoff - issued_dt).total_seconds() / 3600.0, 4)
        elif lead_hours is not None:
            lead_hours = float(lead_hours)
        computed_forecast_after = bool(
            parsed_tipoff is not None and parsed_tipoff <= issued_dt)
        computed_decision_after = bool(
            parsed_tipoff is not None and parsed_tipoff <= decision_dt)
        forecast_after = bool(
            computed_forecast_after or resolved.get("forecastAfterTipoff"))
        decision_after = bool(
            computed_decision_after or resolved.get("decisionAfterTipoff"))
        appearance_date = resolved.get("appearanceDate")
        appearance_mismatch = bool(
            appearance_date and resolved_date
            and str(appearance_date)[:10] != str(resolved_date)[:10])
        explicit_resched_pending = bool(
            resolved.get("reschedulePendingVerification"))
        reschedule_pending = bool(False if cancelled else (
            explicit_resched_pending or reschedule_unresolved
            or (disputed and not timing_verified) or appearance_mismatch))
        authoritative, auth_source, auth_evidence = _authoritative_weekly_eligibility(
            game_input, resolved)
        if not authoritative and resolved.get("weeklyEligibilityVerified"):
            source_text = resolved.get("weeklyEligibilitySource")
            if source_text in AUTHORITATIVE_ELIGIBILITY_SOURCES:
                authoritative = True
                auth_source = str(source_text)
                auth_evidence = resolved.get("weeklyEligibilityEvidence")
        tipoff_source = resolved.get("tipoffSource")
        if tipoff_source is None:
            if timing_verified and effective_tipoff:
                tipoff_source = "verified_actual_start"
            elif effective_tipoff:
                tipoff_source = "scheduled_time_fallback"
            else:
                tipoff_source = "missing"
        schedule_source = resolved.get("scheduleSource")
        if schedule_source is None:
            provenance_candidate = (resolved.get("scheduleProvenance")
                                    or resolved.get("provenance"))
            if isinstance(provenance_candidate, dict):
                schedule_source = (provenance_candidate.get("revision") or {}).get("source")
            if schedule_source is None and resolver_is_default:
                schedule_source = resolved.get("weekAssignmentSource")
            if schedule_source is None:
                schedule_source = tipoff_source
        resolved_game_id = resolved.get("resolvedGameId", game_id)
        identity_record = {
            "requestedGameId": game_id,
            "resolvedGameId": resolved_game_id,
            "changedGameId": changed_game_id,
            "identityVerified": identity_verified,
            "identitySource": resolved.get("identitySource"),
            "identityEvidence": resolved.get("identityEvidence"),
            "identityStatus": ("verified_alias" if changed_game_id and identity_verified
                               else "unverified_alias" if changed_game_id
                               else "unchanged"),
        }
        schedule_prov = resolved.get("scheduleProvenance")
        if not isinstance(schedule_prov, dict):
            schedule_prov = resolved.get("provenance")
        if not isinstance(schedule_prov, dict):
            schedule_prov = {
                "saved": {"date": saved_date, "week": saved_week,
                          "tipoff": saved_tipoff, "source": "saved_decision_input"},
                "resolved": {"date": resolved_date, "week": resolved_week,
                             "tipoff": effective_tipoff, "source": tipoff_source},
                "timing": {"source": tipoff_source, "verified": timing_verified},
                "identity": identity_record,
                "cancellation": {"cancelled": cancelled, "status": None},
                "postponed": postponed,
                "weekAssignment": {
                    "source": resolved.get("weekAssignmentSource"),
                    "verified": week_assignment_verified,
                },
            }
        provenance = {
            "outcome": {
                "source": resolved.get("source"),
                "appearanceStatus": resolved.get("appearanceStatus"),
                "appearanceDate": appearance_date,
                "resultState": resolved.get("resultState"),
                "scoringStatus": resolved.get("scoringStatus"),
                "gradeAvailability": resolved.get("gradeAvailability"),
                "outcomeAuthoritative": resolved.get("outcomeAuthoritative"),
                "appearanceResolutionStatus": resolved.get(
                    "appearanceResolutionStatus"),
                "appearanceKnownFrom": resolved.get("appearanceKnownFrom"),
                "observationPending": resolved.get("observationPending"),
            },
            "schedule": schedule_prov,
            "timing": {
                "forecastIssuedAt": decision["forecastIssuedAt"],
                "decisionAt": decision["decisionAt"],
                "resolvedTipoff": effective_tipoff,
                "leadHours": lead_hours,
                "forecastAfterTipoff": forecast_after,
                "decisionAfterTipoff": decision_after,
                "timingVerified": timing_verified,
                "tipoffSource": tipoff_source,
                "equalityIneligible": bool(
                    parsed_tipoff is not None
                    and (parsed_tipoff == issued_dt or parsed_tipoff == decision_dt)),
            },
            "identity": identity_record,
            "cancellation": {"cancelled": cancelled},
            "resolutionStatus": resolution_status,
            "eligibility": {
                "decisionSource": decision["eligibilitySource"],
                "verified": eligibility_verified,
                "authoritativeWeeklyEligibility": bool(authoritative),
                "weeklyEligibilitySource": auth_source,
                "weeklyEligibilityEvidence": auth_evidence,
            },
        }
        entry = {
            "gameId": game_id,
            "resolvedGameId": resolved_game_id,
            "forecastId": odds_entry.get("forecastId", game_input.get("forecastId")),
            "forecastBasis": odds_entry.get("forecastBasis", game_input.get("forecastBasis")),
            "selectedForOdds": game_id in set(odds.get("selectedGameIds") or []),
            "pBeatsScoreIfPlays": odds_entry.get("pBeatsScoreIfPlays"),
            "status": status,
            "played": played,
            "appearanceStatus": resolved.get("appearanceStatus"),
            "appearanceDate": appearance_date,
            "realizedFpts": realized_fpts,
            "beat": beat,
            "source": resolved.get("source"),
            "savedDate": saved_date,
            "savedWeek": saved_week,
            "savedTipoff": saved_tipoff,
            "actualDate": resolved_date,
            "resolvedDate": resolved_date,
            "actualWeek": resolved_week,
            "resolvedWeek": resolved_week,
            "resolvedTipoff": effective_tipoff,
            "verifiedTipoff": resolved.get("verifiedTipoff"),
            "timingVerified": timing_verified,
            "leadHours": lead_hours,
            "forecastAfterTipoff": forecast_after,
            "decisionAfterTipoff": decision_after,
            "forecastIssuedAt": decision["forecastIssuedAt"],
            "decisionAt": decision["decisionAt"],
            "scheduledTipoff": resolved.get("scheduledTipoff"),
            "tipoffSource": tipoff_source,
            "scheduleSource": schedule_source,
            "boundaryRevisionId": resolved.get("boundaryRevisionId"),
            "boundaryRevisionKnownFrom": resolved.get("boundaryRevisionKnownFrom"),
            "boundaryRevisionSource": resolved.get("boundaryRevisionSource"),
            "boundaryRevisionObservedAt": resolved.get("boundaryRevisionObservedAt"),
            "boundaryRevisionSourceVersion": resolved.get("boundaryRevisionSourceVersion"),
            "boundaryRevisionVerified": resolved.get("boundaryRevisionVerified"),
            "resolutionStatus": resolution_status,
            "rescheduleUnresolved": reschedule_unresolved,
            "reschedulePendingVerification": reschedule_pending,
            "disputedMove": disputed,
            "weekAssignmentChanged": week_changed,
            "changedBoundaryAssignment": changed_boundary,
            "weekAssignmentVerified": week_assignment_verified,
            "weekAssignmentSource": resolved.get("weekAssignmentSource"),
            "changedGameId": changed_game_id,
            "identityVerified": identity_verified,
            "identitySource": resolved.get("identitySource"),
            "identityEvidence": resolved.get("identityEvidence"),
            "cancelled": cancelled,
            "canceled": cancelled,
            "postponed": postponed,
            "boundarySource": resolved.get("boundarySource"),
            "scheduleDiscrepancies": list(resolved.get("discrepancies") or []),
            "coverageGaps": list(resolved.get("coverageGaps") or []),
            "gradingEligible": bool(resolved.get(
                "gradingEligible",
                not cancelled and not reschedule_unresolved and identity_verified)),
            "authoritativeWeeklyEligibility": bool(authoritative),
            "weeklyEligibilityVerified": bool(
                authoritative or resolved.get("weeklyEligibilityVerified", False)),
            "weeklyEligibilitySource": auth_source or resolved.get("weeklyEligibilitySource"),
            "weeklyEligibilityEvidence": (auth_evidence if auth_evidence is not None
                                          else resolved.get("weeklyEligibilityEvidence")),
            "provenance": provenance,
            "resolverVersion": (resolved.get("resolverVersion")
                                or final_resolution.RESOLVER_VERSION),
            "resultState": resolved.get("resultState") or (
                "verified_played" if status == "played" else
                "verified_dnp" if status == "dnp" else "missing_final"),
            "outcomeEvidence": resolved.get("outcomeEvidence"),
            "scoringEvidence": (resolved.get("scoringEvidence")
                                or resolved.get("outcomeEvidence")),
            "scoringStatus": resolved.get("scoringStatus"),
            "scoringReason": resolved.get("scoringReason"),
            "gradeAvailability": resolved.get("gradeAvailability"),
            "gradeStatus": resolved.get("gradeStatus"),
            "outcomeAuthoritative": (
                resolved.get("outcomeAuthoritative")
                if resolved.get("outcomeAuthoritative") is not None else True),
            "authoritative": bool(resolved.get(
                "authoritative",
                resolved.get("outcomeAuthoritative", True))),
            "authoritativeFpts": resolved.get("authoritativeFpts", realized_fpts),
            "provisionalFpts": resolved.get("provisionalFpts"),
            "computedFpts": resolved.get("computedFpts"),
            "scoringError": (resolved.get("scoringError")
                             or resolved.get("scoringReason")),
            "appearancePresent": bool(resolved.get(
                "appearancePresent", status != "unknown")),
            "appearanceResolutionStatus": resolved.get(
                "appearanceResolutionStatus"),
            "appearanceResolutionReason": resolved.get(
                "appearanceResolutionReason"),
            "appearanceKnownFrom": resolved.get("appearanceKnownFrom"),
            "appearanceKnownUntil": resolved.get("appearanceKnownUntil"),
            "appearanceRevisionId": resolved.get("appearanceRevisionId"),
            "appearanceBodySha256": resolved.get("appearanceBodySha256"),
            "appearanceSource": resolved.get("appearanceSource"),
            "appearanceVerified": resolved.get("appearanceVerified"),
            "observationPending": bool(resolved.get(
                "observationPending", status == "unknown")),
            "verifiedCompletion": resolved.get("verifiedCompletion"),
            "completionPending": bool(resolved.get("completionPending", False)),
            "finalRevision": resolved.get("finalRevision"),
            "dateChanged": bool(resolved.get("dateChanged", False)),
            "weekChanged": bool(resolved.get("weekChanged", False)),
            "tipoffChanged": bool(resolved.get("tipoffChanged", False)),
            "sameWeekVerifiedMove": bool(resolved.get(
                "sameWeekVerifiedMove", False)),
            "crossWeekVerifiedMove": bool(resolved.get(
                "crossWeekVerifiedMove", False)),
            "moveVerified": resolved.get("moveVerified"),
            "ambiguousEligibility": bool(resolved.get(
                "ambiguousEligibility", False)),
            "_rawBeat": resolved.get("beat", beat),
            "_rawRealized": (resolved.get("realizedRawFpts",
                                          resolved.get("realizedFpts"))
                             if resolved.get("outcomeAuthoritative") is not False
                             else None),
        }
        if entry["realizedFpts"] is not None:
            entry["realizedFpts"] = round(float(entry["realizedFpts"]), 4)
        game_results.append(entry)

    payload = _finalize_payload(
        decision, odds, game_results, resolver_name=resolver_name,
        resolver_is_default=resolver_is_default,
    )
    payload = _finalize_payload(
        decision, odds, game_results, resolver_name=resolver_name,
        resolver_is_default=resolver_is_default,
    )
    decision_view = _decision_coverage_view(decision)
    decision_evidence = decision.get("evidence")
    evidence_summary = (
        decision_evidence.get("classification")
        if isinstance(decision_evidence, dict) else None) or {}
    verification_summary = (
        decision_evidence.get("verification")
        if isinstance(decision_evidence, dict) else None) or {}
    eligibility_summary = (
        decision_evidence.get("prospectiveEligibility")
        if isinstance(decision_evidence, dict) else None) or {}
    # Preserve the B06 verification disposition/provenance in the canonical
    # result payload so evidence reclassification/revision changes produce a
    # distinct result revision instead of being hidden behind an equal grade.
    decision_evidence_payload = payload.get("decisionEvidence")
    if isinstance(decision_evidence_payload, dict):
        enriched = dict(decision_evidence_payload)
        for field in (
                "evidenceVersion", "evidenceClass", "timingClass",
                "verificationStatus", "verificationClass", "selfReported",
                "authoritativeVerified", "independentSourceVerified",
                "excludedFromEvidence", "exclusionReason",
                "prospectiveEligible", "authoritativeProspectiveEligible",
                "prospectiveBlockers", "groupKey", "selectionRuleVersion",
                "evidenceRevision", "evidenceRevisionCount",
                "evidencePersisted", "evidenceRecordIds",
                "evidenceVerificationContractVersion",
                "evidenceVerificationMethod", "evidenceSourceIdentity",
                "evidenceArtifactDigest", "evidenceVerificationBlockers"):
            if field in decision and decision.get(field) is not None:
                enriched[field] = copy.deepcopy(decision.get(field))
        payload["decisionEvidence"] = enriched
    disposition_function = globals().get(
        "decision_evidence_verification_disposition")
    verification_disposition = (
        disposition_function(decision)
        if callable(disposition_function) else None)
    evidence_fields = {
        "evidence": decision_evidence,
        "evidenceVersion": (
            decision.get("evidenceVersion")
            or (decision_evidence.get("version")
                if isinstance(decision_evidence, dict) else None)),
        "evidenceClass": decision.get("evidenceClass"),
        "timingClass": decision.get("timingClass"),
        "retrospective": decision.get(
            "retrospective",
            evidence_summary.get("timingClass") == "retrospective"),
        "contemporaneous": decision.get(
            "contemporaneous",
            evidence_summary.get("timingClass") == "contemporaneous"),
        "selfReported": decision.get(
            "selfReported",
            verification_summary.get("verificationClass") == "self_reported"),
        "verificationStatus": decision.get("verificationStatus"),
        "verificationClass": decision.get(
            "verificationClass",
            verification_summary.get("class")
            or verification_summary.get("verificationClass")),
        "authoritativeVerified": decision.get("authoritativeVerified"),
        "independentSourceVerified": decision.get(
            "independentSourceVerified",
            verification_summary.get("independentSourceVerified")),
        "excludedFromEvidence": decision.get(
            "excludedFromEvidence",
            evidence_summary.get("excludedFromEvidence")),
        "exclusionReason": decision.get(
            "exclusionReason", evidence_summary.get("exclusionReason")),
        "prospectiveEligible": decision.get("prospectiveEligible"),
        "authoritativeProspectiveEligible": decision.get(
            "authoritativeProspectiveEligible",
            eligibility_summary.get("authoritativeEligible")),
        "prospectiveBlockers": list(
            decision.get("prospectiveBlockers")
            or eligibility_summary.get("blockers") or []),
        "groupKey": decision.get("groupKey"),
        "selectionRuleVersion": decision.get(
            "selectionRuleVersion") or SELECTION_RULE_VERSION,
        "evidenceRecordIds": list(
            decision.get("evidenceRecordIds")
            or (decision_evidence.get("evidenceRecordIds")
                if isinstance(decision_evidence, dict) else None) or []),
        "evidencePersisted": decision.get("evidencePersisted"),
        "evidenceRevision": decision.get("evidenceRevision"),
        "evidenceRevisionCount": decision.get("evidenceRevisionCount"),
        "evidenceHistory": decision.get("evidenceHistory"),
        "evidenceVerificationContractVersion": decision.get(
            "evidenceVerificationContractVersion"),
        "evidenceVerificationMethod": decision.get(
            "evidenceVerificationMethod"),
        "evidenceSourceIdentity": decision.get("evidenceSourceIdentity"),
        "evidenceArtifactDigest": decision.get("evidenceArtifactDigest"),
        "evidenceVerificationBlockers": list(
            decision.get("evidenceVerificationBlockers") or []),
        "decisionEvidence": payload.get("decisionEvidence"),
        "resolverVersion": payload.get("resolverVersion"),
    }
    if verification_disposition is not None:
        evidence_fields["evidenceVerificationDisposition"] = (
            verification_disposition)
    return {
        "decision": decision,
        "decisionView": decision_view,
        "payload": payload,
        "evidenceFields": evidence_fields,
        "cutoff": now_iso,
        "cutoffSource": cutoff_source,
        "executionStartedAt": execution_start,
    }


def _result_call_fields(*, evaluated_cutoff, computed_at, historical_replay,
                        persisted, appended, changed):
    return {
        "evaluatedCutoff": evaluated_cutoff,
        "requestedCutoff": evaluated_cutoff,
        "computedAt": computed_at,
        "historicalReplay": bool(historical_replay),
        "persisted": bool(persisted),
        "appended": bool(appended),
        "changed": bool(changed),
    }


def _begin_result_transaction(db):
    if db.in_transaction:
        db.execute("SAVEPOINT b07_finalize_result")
        return "savepoint"
    db.execute("BEGIN IMMEDIATE")
    return "transaction"


def _end_result_transaction(db, kind, *, commit):
    if kind == "savepoint":
        if commit:
            db.execute("RELEASE SAVEPOINT b07_finalize_result")
            # Preserve the legacy finalize behaviour of committing the write.
            db.commit()
        else:
            db.execute("ROLLBACK TO SAVEPOINT b07_finalize_result")
            db.execute("RELEASE SAVEPOINT b07_finalize_result")
        return
    if commit:
        db.commit()
    else:
        db.rollback()


def _result_payload_view(payload, *, cutoff, cutoff_source, identity,
                         recorded_at, mode, recorded_semantics,
                         revision=None, executed_at=None):
    view = dict(payload)
    view.update({
        "recordedAt": recorded_at,
        "executedAt": executed_at,
        "finalizationCutoff": cutoff,
        "evidenceCutoff": cutoff,
        "finalizationCutoffSource": cutoff_source,
        "recordedTimeSemantics": recorded_semantics,
        "resultIdentity": identity,
        "resultMode": mode,
        "resultRevision": revision,
        "resultIdempotencyVersion": RESULT_IDEMPOTENCY_VERSION,
    })
    return view


def _abort_result_transaction(db, kind):
    """Best-effort rollback of the scoped finalize result transaction."""
    if kind is None:
        return
    try:
        _end_result_transaction(db, kind, commit=False)
    except sqlite3.Error:
        if kind == "transaction":
            try:
                db.rollback()
            except sqlite3.Error:
                pass


def _result_authoritative_as_of(history, target, cutoff=None):
    """Return cutoff-relative authority for one stored result row.

    ``authoritativeCurrent`` is global over all stored results ordered by the
    canonical ``_result_history`` sort; ``authoritativeAsOf`` is the latest
    stored row whose evidence cutoff is at or before the requested cutoff (or
    the target row's own cutoff when omitted).  Both derive from the same
    sorted history and never from insertion order.
    """
    if not isinstance(target, dict):
        return False
    cutoff_dt = _result_sort_dt(
        cutoff if cutoff is not None else target.get("finalizationCutoff"))
    visible = [
        view for view in (history or [])
        if _result_sort_dt(view.get("finalizationCutoff")) <= cutoff_dt
    ]
    if not visible:
        return False
    latest = visible[-1]
    return (
        str(latest.get("recordedAt") or "")
        == str(target.get("recordedAt") or "")
        and latest.get("resultIdentity") == target.get("resultIdentity")
        and latest.get("resultRevision") == target.get("resultRevision")
    )


def _inserted_result_view(history, *, recorded_at, identity, revision):
    """Locate the exact inserted row in canonical post-write history."""
    matches = [
        view for view in history
        if str(view.get("recordedAt") or "") == str(recorded_at)
        and view.get("resultIdentity") == identity
        and view.get("resultRevision") == revision
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "finalize could not resolve the inserted result row in "
            "canonical result history")
    return matches[0]


def _result_dedup_response(existing, payload, *, decision, decision_view,
                           evidence_fields, identity, cutoff_iso,
                           computed_at, historical_replay, history=None):
    base = _overlay_coverage_view(existing, payload)
    base.update({
        key: payload.get(key)
        for key in final_resolution.ADDITIVE_RESULT_KEYS
        if key in payload
    })
    if existing.get("resultMode") == RESULT_MODE_LEGACY and identity:
        base["storedResultIdentity"] = existing.get("resultIdentity")
        base["resultIdentity"] = identity
    base.update({
        "decisionId": decision["decisionId"],
        "decision": decision_view,
        "authoritativeAsOf": _result_authoritative_as_of(
            history if history is not None else [existing],
            existing, cutoff_iso),
        **evidence_fields,
        **_result_call_fields(
            evaluated_cutoff=cutoff_iso, computed_at=computed_at,
            historical_replay=historical_replay, persisted=True,
            appended=False, changed=False),
    })
    return base


def _historical_or_current(history, requested_dt):
    if not history:
        return False
    latest_dt = _result_sort_dt(history[-1].get("finalizationCutoff"))
    return requested_dt < latest_dt


def finalize(db, decision_id, *, now=None, resolver=None, persist_replay=False):
    """Grade one recorded decision against official finals and append changes.

    ``now`` is the historical evidence cutoff used for appearance, schedule
    and final-completion resolution.  It is stored separately from the true
    execution/recording timestamp.  Exact repeats of any stored canonical
    grade/evidence revision are idempotent even after later corrections.  An
    out-of-order historical replay is read-only unless ``persist_replay=True``;
    when persisted it stores at most one distinct replay revision with its
    true execution time and never replaces the authoritative later result.
    """
    raw_decision = _fetch_decision_raw(db, decision_id)
    if raw_decision is None:
        raise LookupError(f"Lock-In decision not found: {decision_id}")
    _ensure_result_storage(db)
    computed = _compute_finalization(
        db, raw_decision, now=now, resolver=resolver)
    decision = computed["decision"]
    payload = computed["payload"]
    decision_view = computed["decisionView"]
    evidence_fields = computed["evidenceFields"]
    cutoff_iso = computed["cutoff"]
    cutoff_source = computed["cutoffSource"]
    identity = _result_identity(payload)
    requested_dt = _result_sort_dt(cutoff_iso)
    computed_at = _utc_now_iso()
    decision_id_text = decision["decisionId"]

    for attempt in range(5):
        kind = None
        try:
            kind = _begin_result_transaction(db)
            history = _result_history(db, decision_id_text)
            historical_replay = _historical_or_current(history, requested_dt)
            existing = _find_equivalent_result(history, payload)
            if existing is not None:
                response = _result_dedup_response(
                    existing, payload, decision=decision,
                    decision_view=decision_view, evidence_fields=evidence_fields,
                    identity=identity, cutoff_iso=cutoff_iso,
                    computed_at=computed_at,
                    historical_replay=historical_replay, history=history)
                _end_result_transaction(db, kind, commit=False)
                kind = None
                return response
            if historical_replay and not persist_replay:
                output = _result_payload_view(
                    payload, cutoff=cutoff_iso, cutoff_source=cutoff_source,
                    identity=identity, recorded_at=None,
                    mode=RESULT_MODE_READ_ONLY,
                    recorded_semantics="not_recorded_read_only",
                    revision=None, executed_at=None)
                output.update({
                    "decisionId": decision_id_text,
                    "decision": decision_view,
                    "storedResultPresent": False,
                    "resultOrder": None,
                    "supersededByLaterResult": True,
                    "authoritativeCurrent": False,
                    **evidence_fields,
                    **_result_call_fields(
                        evaluated_cutoff=cutoff_iso,
                        computed_at=computed_at,
                        historical_replay=True, persisted=False,
                        appended=False, changed=False),
                })
                _end_result_transaction(db, kind, commit=False)
                kind = None
                return output
            recorded_at = _next_recorded_stamp(
                db, decision_id_text, _utc_now_iso())
            revision = max(
                [int(view.get("resultRevision") or 0) for view in history]
                + [len(history)]) + 1
            mode = (
                RESULT_MODE_HISTORICAL_REPLAY if historical_replay
                else RESULT_MODE_CURRENT)
            stored_payload = _result_payload_view(
                payload, cutoff=cutoff_iso, cutoff_source=cutoff_source,
                identity=identity, recorded_at=recorded_at,
                mode=mode, recorded_semantics="execution_time",
                revision=revision, executed_at=recorded_at)
            db.execute(
                "INSERT INTO lock_in_decision_results "
                "(decision_id,recorded_at,grade_status,reason,payload,"
                "finalization_cutoff,result_identity,result_mode,cutoff_source,"
                "result_revision) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (decision_id_text, recorded_at, payload["gradeStatus"],
                 payload["reason"],
                 json.dumps(stored_payload, ensure_ascii=False, allow_nan=False),
                 cutoff_iso, identity, mode, cutoff_source, revision),
            )
            # Derive ordering/authority from the canonical post-write history
            # inside the same transaction, never from the pre-insert length.
            post_history = _result_history(db, decision_id_text)
            inserted_view = _inserted_result_view(
                post_history, recorded_at=recorded_at, identity=identity,
                revision=revision)
            output = {
                **inserted_view,
                "decisionId": decision_id_text,
                "decision": decision_view,
                "authoritativeAsOf": _result_authoritative_as_of(
                    post_history, inserted_view, cutoff_iso),
                **evidence_fields,
                **_result_call_fields(
                    evaluated_cutoff=cutoff_iso, computed_at=computed_at,
                    historical_replay=historical_replay, persisted=True,
                    appended=True, changed=True),
            }
            _end_result_transaction(db, kind, commit=True)
            kind = None
            return output
        except sqlite3.IntegrityError:
            _abort_result_transaction(db, kind)
            kind = None
            history = _result_history(db, decision_id_text)
            existing = _find_equivalent_result(history, payload)
            if existing is not None:
                return _result_dedup_response(
                    existing, payload, decision=decision,
                    decision_view=decision_view, evidence_fields=evidence_fields,
                    identity=identity, cutoff_iso=cutoff_iso,
                    computed_at=computed_at,
                    historical_replay=_historical_or_current(
                        history, requested_dt),
                    history=history)
            if attempt == 4:
                raise
        except sqlite3.OperationalError as error:
            _abort_result_transaction(db, kind)
            kind = None
            message = str(error).lower()
            if (("locked" in message or "busy" in message)
                    and attempt < 4):
                time.sleep(0.02 * (attempt + 1))
                continue
            raise
        except BaseException:
            _abort_result_transaction(db, kind)
            raise
    raise RuntimeError("finalize result write did not converge")


def grade_as_of(db, decision_id, *, now=None, resolver=None):
    """Read-only historical as-of decision grade with an explicit cutoff.

    Uses the same as-of resolver, snapshot validation and payload builder as
    :func:`finalize` but never writes a result, evidence or audit row.  The
    returned mapping is explicitly labelled with ``gradeMode``,
    ``finalizationCutoff``, ``computedAt`` and ``persisted: False``.
    """
    raw_decision = _fetch_decision_raw(db, decision_id)
    if raw_decision is None:
        raise LookupError(f"Lock-In decision not found: {decision_id}")
    computed = _compute_finalization(
        db, raw_decision, now=now, resolver=resolver)
    decision = computed["decision"]
    payload = computed["payload"]
    decision_view = computed["decisionView"]
    evidence_fields = computed["evidenceFields"]
    cutoff_iso = computed["cutoff"]
    cutoff_source = computed["cutoffSource"]
    identity = _result_identity(payload)
    requested_dt = _result_sort_dt(cutoff_iso)
    computed_at = _utc_now_iso()
    history = _result_history(db, decision["decisionId"])
    historical_replay = _historical_or_current(history, requested_dt)
    existing = _find_equivalent_result(history, payload)
    output = _result_payload_view(
        payload, cutoff=cutoff_iso, cutoff_source=cutoff_source,
        identity=identity, recorded_at=None,
        mode=RESULT_MODE_READ_ONLY,
        recorded_semantics="not_recorded_read_only",
        revision=None, executed_at=None)
    output.update({
        "decisionId": decision["decisionId"],
        "decision": decision_view,
        "gradeMode": "as_of_read_only",
        "storedResultPresent": existing is not None,
        "storedResultRecordedAt": (
            existing.get("recordedAt") if existing is not None else None),
        "storedResultFinalizationCutoff": (
            existing.get("finalizationCutoff")
            if existing is not None else None),
        "storedResultResultIdentity": (
            existing.get("resultIdentity")
            if existing is not None else None),
        "resultOrder": None,
        "supersededByLaterResult": bool(historical_replay),
        "authoritativeCurrent": bool(
            existing is not None
            and existing.get("authoritativeCurrent")
            and not historical_replay),
        **evidence_fields,
        **_result_call_fields(
            evaluated_cutoff=cutoff_iso, computed_at=computed_at,
            historical_replay=historical_replay, persisted=False,
            appended=False, changed=False),
    })
    return output


def result_audit(db, *, decision_id=None):
    """Return retained duplicate/corruption audit rows for decision results."""
    try:
        exists = bool(db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            ("lock_in_decision_result_audit",)).fetchone())
    except sqlite3.Error:
        exists = False
    if not exists:
        return {"auditVersion": RESULT_AUDIT_VERSION, "rows": []}
    query = (
        "SELECT audit_id, decision_id, recorded_at, duplicate_of_recorded_at, "
        "classification, result_identity, payload_sha256, detail, detected_at "
        "FROM lock_in_decision_result_audit")
    args = []
    if decision_id is not None:
        query += " WHERE decision_id=?"
        args.append(_text_id(decision_id, "decisionId"))
    query += " ORDER BY decision_id, recorded_at, audit_id"
    rows = []
    for row in db.execute(query, args):
        rows.append({
            "auditId": row[0],
            "decisionId": row[1],
            "recordedAt": row[2],
            "duplicateOfRecordedAt": row[3],
            "classification": row[4],
            "resultIdentity": row[5],
            "payloadSha256": row[6],
            "detail": json.loads(row[7]) if row[7] else None,
            "detectedAt": row[8],
        })
    return {"auditVersion": RESULT_AUDIT_VERSION, "rows": rows}


# ---------------------------------------------------------------------------
# Listing and local summary


def _reliability(probabilities, outcomes, bins=RELIABILITY_BINS):
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    ece = 0.0
    total = len(probabilities)
    for index in range(bins):
        lower = float(edges[index])
        upper = float(edges[index + 1])
        if index == bins - 1:
            mask = (probabilities >= lower) & (probabilities <= upper)
        else:
            mask = (probabilities >= lower) & (probabilities < upper)
        count = int(mask.sum())
        if count:
            mean_predicted = float(probabilities[mask].mean())
            observed = float(outcomes[mask].mean())
            ece += count / total * abs(mean_predicted - observed)
            rows.append({
                "lower": round(lower, 2), "upper": round(upper, 2), "count": count,
                "meanPredicted": round(mean_predicted, 5),
                "observedRate": round(observed, 5),
            })
        else:
            rows.append({
                "lower": round(lower, 2), "upper": round(upper, 2), "count": 0,
                "meanPredicted": None, "observedRate": None,
            })
    return rows, (float(ece) if total else None)


def _beat_metrics(observations):
    bins = _reliability(np.array([], dtype=float), np.array([], dtype=float))[0]
    if not observations:
        return {
            "n": 0, "brier": None, "ece": None,
            "meanPredictedProbability": None, "observedBeatRate": None,
            "reliability": bins,
        }
    probabilities = np.array([item[0] for item in observations], dtype=float)
    outcomes = np.array([1.0 if item[1] else 0.0 for item in observations], dtype=float)
    reliability, ece = _reliability(probabilities, outcomes)
    return {
        "n": len(observations),
        "brier": round(float(((probabilities - outcomes) ** 2).mean()), 5),
        "ece": round(float(ece), 5),
        "meanPredictedProbability": round(float(probabilities.mean()), 5),
        "observedBeatRate": round(float(outcomes.mean()), 5),
        "reliability": reliability,
    }


def _summary(decisions, *, prospective_summary=None):
    status_counts = {"graded": 0, "pending": 0, "excluded": 0}
    not_finalized = 0
    excluded_reasons = defaultdict(int)
    pending_reasons = defaultdict(int)
    eligibility_sources = defaultdict(int)
    score_sources = defaultdict(int)
    flags_counts = defaultdict(int)
    game_flags_counts = defaultdict(int)
    single_status_counts = defaultdict(int)
    single_excluded_reasons = defaultdict(int)
    single_pending_reasons = defaultdict(int)
    resolution_status_counts = defaultdict(int)
    resolution_reason_counts = defaultdict(int)
    evidence_class_counts = defaultdict(int)
    evidence_timing_counts = defaultdict(int)
    evidence_verification_counts = defaultdict(int)
    evidence_totals = defaultdict(int)
    single_observations = []
    weekly_observations = []
    coverage_status_counts = defaultdict(int)
    coverage_omitted_counts = defaultdict(int)
    scoring_status_counts = defaultdict(int)
    outcome_state_counts = defaultdict(int)
    for item in decisions:
        eligibility_sources[item["eligibilitySource"]] += 1
        score_sources[item["scoreSource"]] += 1
        coverage = item.get("gameSetCoverage")
        if not isinstance(coverage, dict):
            coverage = game_sets.coverage_from_odds(
                item.get("odds") or {}, item)
        coverage_status_counts[coverage.get("status") or "unknown"] += 1
        for omission in coverage.get("omitted") or []:
            if isinstance(omission, dict) and omission.get("reason"):
                coverage_omitted_counts[omission["reason"]] += 1
        for duplicate_id in coverage.get("duplicateGameIds") or []:
            coverage_omitted_counts[game_sets.REASON_DUPLICATE] += 1
            break
        evidence = item.get("evidence")
        if not isinstance(evidence, dict):
            evidence = _legacy_decision_evidence(item)
        evidence_summary = _evidence_summary(evidence) or {}
        evidence_class = (
            item.get("evidenceClass")
            or evidence_summary.get("evidenceClass") or "legacy_unverified")
        timing_class = (
            item.get("timingClass")
            or evidence_summary.get("timingClass") or "unknown_legacy")
        verification_status = (
            item.get("verificationStatus")
            or evidence_summary.get("verificationStatus")
            or "legacy_unverified")
        verification_class = (
            item.get("verificationClass")
            or evidence_summary.get("verificationClass"))
        safety = item.get("currentSafety") if isinstance(
            item.get("currentSafety"), dict) else {}
        effective_authoritative = bool(
            item.get("authoritativeVerified")
            if item.get("authoritativeVerified") is not None
            else evidence_summary.get("authoritativeVerified"))
        effective_prospective = bool(
            item.get("prospectiveEligible")
            if item.get("prospectiveEligible") is not None
            else evidence_summary.get("prospectiveEligible"))
        effective_authoritative_prospective = bool(
            item.get("authoritativeProspectiveEligible")
            if item.get("authoritativeProspectiveEligible") is not None
            else (evidence.get("prospectiveEligibility") or {}).get(
                "authoritativeEligible"))
        evidence_class_counts[evidence_class] += 1
        evidence_timing_counts[timing_class] += 1
        evidence_verification_counts[verification_status] += 1
        if effective_authoritative:
            evidence_totals["authoritativeVerified"] += 1
        if timing_class == "contemporaneous":
            evidence_totals["contemporaneous"] += 1
        elif timing_class == "retrospective":
            evidence_totals["retrospective"] += 1
        elif timing_class == "excluded":
            evidence_totals["excluded"] += 1
        elif timing_class == "unknown_legacy":
            evidence_totals["legacyUnverified"] += 1
        if (item.get("excludedFromEvidence")
                if item.get("excludedFromEvidence") is not None
                else evidence_summary.get("excludedFromEvidence")):
            evidence_totals["excludedFromEvidence"] += 1
        if effective_prospective:
            evidence_totals["prospectiveEligible"] += 1
        if effective_authoritative_prospective:
            evidence_totals["authoritativeProspectiveEligible"] += 1
        if verification_class == "self_reported":
            evidence_totals["selfReported"] += 1
        if safety.get("downgradedFromRecordedAuthority"):
            evidence_totals["sourceLabelOnlyOrUnverified"] += 1
        elif verification_class != "independently_verified":
            evidence_totals["sourceLabelOnlyOrUnverified"] += 1
        latest = item.get("latestResult")
        if latest is None:
            not_finalized += 1
            continue
        status = latest.get("gradeStatus")
        if status in status_counts:
            status_counts[status] += 1
        if status == "excluded":
            excluded_reasons[latest.get("reason") or "unknown"] += 1
        elif status == "pending":
            pending_reasons[latest.get("reason") or "unknown"] += 1
        flags = latest.get("flags") or {}
        for key in ("unverifiableEligibility", "nonAppearance", "incompleteResults",
                    "reschedulePendingVerification", "forecastAfterTipoff",
                    "noSelectedGames"):
            if flags.get(key):
                flags_counts[key] += 1
        for key, value in flags.items():
            if value:
                game_flags_counts[key] += 1
        for game in latest.get("games") or []:
            resolution_status = game.get("resolutionStatus")
            if resolution_status:
                resolution_status_counts[resolution_status] += 1
            resolution_reason = game.get("resolutionReason")
            if resolution_reason:
                resolution_reason_counts[resolution_reason] += 1
            if game.get("scoringStatus"):
                scoring_status_counts[game["scoringStatus"]] += 1
            if game.get("resultState"):
                outcome_state_counts[game["resultState"]] += 1
        if status == "graded":
            weekly = latest.get("weekly") or {}
            predicted = weekly.get("pBeatsScoreIfPlaysSelectedGames")
            outcome = weekly.get("beat")
            if predicted is not None and outcome is not None:
                weekly_observations.append((float(predicted), bool(outcome)))
        # Single-game grades are independent of the weekly/all-selected event:
        # a selected DNP or pending sibling must not discard valid played games.
        for game in latest.get("singleGame") or []:
            single_status = game.get("gradeStatus")
            if single_status is None:
                single_status = "graded" if game.get("graded") else "excluded"
            if single_status in {"graded", "pending", "excluded"}:
                single_status_counts[single_status] += 1
            if single_status == "excluded":
                single_excluded_reasons[game.get("reason") or "unknown"] += 1
            elif single_status == "pending":
                single_pending_reasons[game.get("reason") or "unknown"] += 1
            if not (game.get("graded")
                    or (single_status == "graded" and game.get("played"))):
                continue
            predicted = game.get("pBeatsScoreIfPlays")
            outcome = game.get("beat")
            if predicted is not None and outcome is not None:
                single_observations.append((float(predicted), bool(outcome)))
    total = len(decisions)
    if prospective_summary is None:
        prospective_summary = prospective_sample.summarize_decisions(decisions)
    selection_report = decision_selection_report(decisions)
    weekly_status_counts = {
        "graded": status_counts["graded"],
        "pending": status_counts["pending"],
        "excluded": status_counts["excluded"],
        "notFinalized": not_finalized,
    }
    summary = {
        "decisions": total,
        "gradeStatusCounts": {
            "graded": status_counts["graded"],
            "pending": status_counts["pending"],
            "excluded": status_counts["excluded"],
            "notFinalized": not_finalized,
        },
        "sampleSizes": {
            "decisions": total,
            "graded": status_counts["graded"],
            "pending": status_counts["pending"],
            "excluded": status_counts["excluded"],
            "notFinalized": not_finalized,
            "singleGameGraded": len(single_observations),
            "weeklyGraded": len(weekly_observations),
            "unverifiableEligibility": flags_counts["unverifiableEligibility"],
            "nonAppearances": flags_counts["nonAppearance"],
            "incompleteResults": flags_counts["incompleteResults"],
            "reschedulePendingVerification": flags_counts["reschedulePendingVerification"],
            "forecastAfterTipoff": flags_counts["forecastAfterTipoff"],
            "noSelectedGames": flags_counts["noSelectedGames"],
        },
        "excludedReasons": dict(sorted(excluded_reasons.items())),
        "pendingReasons": dict(sorted(pending_reasons.items())),
        "weeklyGradeStatusCounts": weekly_status_counts,
        "weeklyExcludedReasons": dict(sorted(excluded_reasons.items())),
        "weeklyPendingReasons": dict(sorted(pending_reasons.items())),
        "singleGameGradeStatusCounts": {
            key: single_status_counts.get(key, 0)
            for key in ("graded", "pending", "excluded")
        },
        "singleGameExcludedReasons": dict(sorted(single_excluded_reasons.items())),
        "singleGamePendingReasons": dict(sorted(single_pending_reasons.items())),
        "resolutionStatusCounts": dict(sorted(resolution_status_counts.items())),
        "resolutionReasonCounts": dict(sorted(resolution_reason_counts.items())),
        "flagCounts": dict(sorted(game_flags_counts.items())),
        "eligibilitySourceCounts": {
            key: eligibility_sources.get(key, 0) for key in SOURCES
        },
        "scoreSourceCounts": {
            key: score_sources.get(key, 0) for key in SOURCES
        },
        "evidenceClassCounts": {
            key: evidence_class_counts.get(key, 0) for key in EVIDENCE_CLASSES
        },
        "evidenceTimingCounts": {
            key: evidence_timing_counts.get(key, 0)
            for key in EVIDENCE_TIMING_CLASSES
        },
        "evidenceVerificationStatusCounts": {
            key: evidence_verification_counts.get(key, 0)
            for key in EVIDENCE_VERIFICATION_STATUSES
        },
        "evidenceProvenance": {
            "totalDecisions": total,
            "distinctCanonicalGroups": selection_report["distinctGroups"],
            "duplicateDecisionCount": selection_report["duplicateDecisionCount"],
            "authoritativeVerifiedDecisions": evidence_totals["authoritativeVerified"],
            "contemporaneousDecisions": evidence_totals["contemporaneous"],
            "retrospectiveDecisions": evidence_totals["retrospective"],
            "excludedDecisions": evidence_totals["excluded"],
            "legacyUnverifiedDecisions": evidence_totals["legacyUnverified"],
            "excludedFromEvidenceDecisions": evidence_totals["excludedFromEvidence"],
            "prospectiveEligibleDecisions": evidence_totals["prospectiveEligible"],
            "authoritativeProspectiveEligibleDecisions": evidence_totals[
                "authoritativeProspectiveEligible"],
            "selfReportedDecisions": evidence_totals["selfReported"],
            "sourceLabelOnlyOrUnverifiedDecisions": evidence_totals[
                "sourceLabelOnlyOrUnverified"],
            "selectionRuleVersion": SELECTION_RULE_VERSION,
            "note": (
                "Self-reported source labels are never counted as authoritative "
                "verification; A18c owns authoritative prospective sample gates."
            ),
        },
        "singleGame": _beat_metrics(single_observations),
        "weekly": _beat_metrics(weekly_observations),
        "scoringStatusCounts": dict(sorted(scoring_status_counts.items())),
        "outcomeStateCounts": dict(sorted(outcome_state_counts.items())),
        "gameSetCoverage": {
            "schemaVersion": game_sets.COVERAGE_SCHEMA_VERSION,
            "semanticsVersion": game_sets.SEMANTICS_VERSION,
            "coverageStatusCounts": dict(sorted(coverage_status_counts.items())),
            "omittedByReason": dict(sorted(coverage_omitted_counts.items())),
        },
        "rule": RULE,
        "tieRule": TIE_RULE,
        "scope": (
            "graded weekly decisions satisfy sleeper_verified eligibility, complete "
            "verified finals, no selected-game non-appearance guaranteed by the played "
            "assumption, no unresolved reschedule, no verified cross-week move and no "
            "post-tip issue/decision; single-game grades are reported separately where "
            "their own eligibility, matching and timing are verified"
        ),
        "thresholdScope": (
            "decision scoreToBeat only; the league-scaled scorecard threshold grid is kept "
            "separate and is not modified by Lock-In decisions"
        ),
    }
    return prospective_sample.add_to_lock_in_summary(summary, prospective_summary)


def _decision_coverage_view(decision, *, coverage=None):
    odds = decision.get("odds") or {}
    if coverage is None:
        coverage = game_sets.coverage_from_odds(odds, decision)
    fields = game_sets.decision_coverage_fields(coverage)
    return {
        **decision,
        **fields,
        "eligibleGameIds": list(coverage.get("usableGameIds") or []),
        "omittedGameIds": list(coverage.get("omittedGameIds") or []),
        "coverageStatus": coverage.get("status"),
        "probabilityStatus": coverage.get("probabilityStatus"),
        "gameSetCoverage": coverage,
    }


def _overlay_coverage_view(base, source):
    """Overlay current additive coverage evidence on a stored result view.

    Historical stored result payloads remain untouched in the database; only
    the returned view is enriched with the shared game-set coverage fields.
    """
    output = dict(base or {})
    if not isinstance(source, dict):
        return output
    for key in game_sets.COVERAGE_ADDITIVE_KEYS:
        if key in source:
            output[key] = copy.deepcopy(source[key])
    source_weekly = source.get("weekly")
    if isinstance(source_weekly, dict):
        weekly = dict(output.get("weekly") or {})
        for key in game_sets.COVERAGE_ADDITIVE_KEYS:
            if key in source_weekly:
                weekly[key] = copy.deepcopy(source_weekly[key])
        source_weekly_provenance = source_weekly.get("provenance")
        if (isinstance(source_weekly_provenance, dict)
                and "gameSet" in source_weekly_provenance):
            weekly_provenance = dict(weekly.get("provenance") or {})
            weekly_provenance["gameSet"] = copy.deepcopy(
                source_weekly_provenance["gameSet"])
            weekly["provenance"] = weekly_provenance
        output["weekly"] = weekly
    source_provenance = source.get("provenance")
    if isinstance(source_provenance, dict) and "gameSet" in source_provenance:
        provenance = dict(output.get("provenance") or {})
        provenance["gameSet"] = copy.deepcopy(source_provenance["gameSet"])
        output["provenance"] = provenance
    return output


def _result_coverage_view(result, decision, saved_coverage):
    """Return a stored grading result enriched with additive coverage.

    New results already persist the coverage evidence.  Legacy results created
    before coverage existed stay immutable in storage; this view reconstructs
    the same requested/eligible/omitted evidence from the immutable decision
    odds and the result's existing grading fields.
    """
    if not isinstance(result, dict):
        return result
    view = dict(result)
    if isinstance(view.get("gameSetCoverage"), dict):
        return view
    requested_ids = list(saved_coverage.get("requestedGameIds")
                         or decision.get("gameIds") or [])
    eligible_ids = list(saved_coverage.get("usableGameIds")
                        or view.get("selectedGameIds") or [])
    selected_ids = list(view.get("selectedGameIds") or [])
    selected_set = set(selected_ids)
    games_by_id = {
        str(entry.get("gameId")): entry
        for entry in (view.get("games") or []) if isinstance(entry, dict)
    }
    selected_games = [games_by_id.get(gid) or {"gameId": gid} for gid in selected_ids]
    missing_ids = list(view.get("missingGameIds") or [])
    single_game = list(view.get("singleGame") or [])
    coverage_grading = game_sets.grading_coverage(
        saved_coverage,
        weekly_status=view.get("gradeStatus"),
        weekly_reason=view.get("reason"),
        selected_played_ids=[gid for gid in selected_ids
                             if (games_by_id.get(gid) or {}).get("status") == "played"],
        selected_dnp_ids=list(view.get("nonAppearanceGameIds") or []),
        selected_pending_ids=[gid for gid in selected_ids
                              if (games_by_id.get(gid) or {}).get("status") == "unknown"],
        selected_missing_ids=[gid for gid in missing_ids if gid in selected_set],
        selected_cancelled_ids=[gid for gid in (view.get("cancelledGameIds") or [])
                                if gid in selected_set],
        selected_excluded_ids=[
            gid for gid in selected_ids
            if (games_by_id.get(gid) or {}).get("singleGameGradeStatus") == "excluded"
            or (games_by_id.get(gid) or {}).get("crossWeekExcluded")],
        graded_single_game_ids=[str(item.get("gameId"))
                                for item in single_game
                                if item.get("graded")
                                or item.get("gradeStatus") == "graded"],
        result_game_ids=[str(entry.get("gameId")) for entry in (view.get("games") or [])
                         if isinstance(entry, dict)],
        result_played_ids=list(view.get("playedGameIds") or []),
        result_dnp_ids=list(view.get("dnpGameIds") or []),
        result_missing_ids=missing_ids,
        result_cancelled_ids=list(view.get("cancelledGameIds") or []),
        result_excluded_ids=[str(item.get("gameId")) for item in single_game
                             if item.get("gradeStatus") == "excluded"],
        saved_probability=(decision.get("odds") or {}).get(
            "pBeatsScoreIfPlaysSelectedGames"),
    )
    flat = game_sets.decision_coverage_fields(
        saved_coverage, include_selected=False, include_missing=False)
    for key, value in {
        "requestedGameIds": requested_ids,
        "eligibleGameIds": eligible_ids,
        **flat,
        "gameSetCoverage": coverage_grading,
    }.items():
        view.setdefault(key, value)
    if isinstance(view.get("weekly"), dict):
        weekly = dict(view["weekly"])
        weekly.setdefault("requestedGameIds", requested_ids)
        weekly.setdefault("eligibleGameIds", eligible_ids)
        weekly.setdefault("selectedGameIds", selected_ids)
        weekly.setdefault("usableGameIds", list(saved_coverage.get("usableGameIds") or []))
        weekly.setdefault("omittedGameIds", list(saved_coverage.get("omittedGameIds") or []))
        weekly.setdefault("coverageStatus", saved_coverage.get("status"))
        weekly.setdefault("probabilityStatus", saved_coverage.get("probabilityStatus"))
        weekly_provenance = weekly.get("provenance")
        if isinstance(weekly_provenance, dict) and "gameSet" not in weekly_provenance:
            weekly_provenance = dict(weekly_provenance)
            weekly_provenance["gameSet"] = game_sets.decision_game_set_summary(
                saved_coverage)
            weekly["provenance"] = weekly_provenance
        view["weekly"] = weekly
    provenance = view.get("provenance")
    if isinstance(provenance, dict) and "gameSet" not in provenance:
        provenance = dict(provenance)
        provenance["gameSet"] = game_sets.decision_game_set_summary(
            saved_coverage)
        view["provenance"] = provenance
    return view


def list_decisions(db, *, league=None, roster=None, week=None,
                   decision_id=None, as_of=None):
    """List recorded decisions with latest results, history and local summary.

    When ``as_of`` is supplied, decisions are filtered to those locally
    recorded by that cutoff, each decision's evidence revision/history and
    linked source records are selected with the canonical c05 as-of resolver
    (``resolve_decision_state``), and results are filtered to those whose
    finalization cutoff is known by that cutoff.  ``latestResult`` is selected
    from that visible history.  Stored result execution times (``recordedAt``)
    remain actual execution times and reconstructed results stored later are
    labelled.  The full stored history is retained in the database and remains
    available without ``as_of``.
    """
    as_of_norm = None
    as_of_dt = None
    if as_of is not None:
        as_of_norm = _stamp(as_of)
        as_of_dt = _parse_ts(as_of_norm, "asOf")
    clauses = []
    args = []
    if league is not None:
        league = _text_id(league, "league")
        clauses.append("league_id=?")
        args.append(league)
    if roster is not None:
        roster = _text_id(roster, "roster")
        clauses.append("roster_id=?")
        args.append(roster)
    if week is not None:
        week = _positive_week(week)
        clauses.append("week=?")
        args.append(week)
    if decision_id is not None:
        decision_id = _text_id(decision_id, "decisionId")
        clauses.append("decision_id=?")
        args.append(decision_id)
    query = "SELECT " + ",".join(DECISION_COLUMNS) + " FROM lock_in_decisions"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY decision_at, decision_id"
    decisions = []
    historical_unavailable = []
    try:
        decision_rows = db.execute(query, args).fetchall()
    except sqlite3.OperationalError as error:
        if "no such table" in str(error).lower() or "no such column" in str(error).lower():
            raise _migration_required_read(error) from error
        raise
    for row in decision_rows:
        raw_decision = _decision_dict(row)
        recorded_status = _decision_recorded_status(raw_decision, as_of_dt)
        if as_of_dt is not None:
            if recorded_status["availableAtCutoff"] is False:
                # A decision recorded later than the requested historical
                # cutoff is not visible; direct ID lookup reports explicit
                # historical unavailability without leaking later details.
                if decision_id is not None:
                    historical_unavailable.append({
                        "decisionId": decision_id,
                        "reason": DECISION_NOT_RECORDED_AT_CUTOFF,
                        "asOf": as_of_norm,
                    })
                continue
        decision = _decision_with_evidence(
            db, raw_decision, as_of=as_of_norm, cutoff_dt=as_of_dt)
        if decision is None:
            if decision_id is not None and as_of_dt is not None:
                historical_unavailable.append({
                    "decisionId": decision_id,
                    "reason": DECISION_NOT_RECORDED_AT_CUTOFF,
                    "asOf": as_of_norm,
                })
            continue
        coverage = game_sets.coverage_from_odds(decision.get("odds") or {}, decision)
        decision_evidence = final_resolution.decision_evidence_summary(decision)
        full_history = []
        for result in _result_history(db, decision["decisionId"]):
            result_view = _result_coverage_view(result, decision, coverage)
            if isinstance(result_view, dict):
                if as_of_dt is not None and decision_evidence is not None:
                    # Historical views must not expose stored-result evidence
                    # embedded later than the requested cutoff; use the
                    # cutoff-selected decision evidence summary instead.
                    result_view["decisionEvidence"] = copy.deepcopy(
                        decision_evidence)
                else:
                    result_view.setdefault(
                        "decisionEvidence", decision_evidence)
                result_view.setdefault(
                    "outcomeEvidenceSummary",
                    final_resolution.scoring_evidence_summary(
                        result_view.get("games") or []))
                result_view.setdefault(
                    "scoringEvidenceSummary",
                    result_view.get("outcomeEvidenceSummary"))
                result_view.setdefault(
                    "resolverVersion", final_resolution.RESOLVER_VERSION)
            full_history.append(result_view)
        if as_of_dt is not None:
            visible = [
                dict(item) for item in full_history
                if _result_sort_dt(item.get("finalizationCutoff")) <= as_of_dt
            ]
            for index, item in enumerate(visible):
                recorded_dt = _optional_canonical_ts(item.get("recordedAt"))
                cutoff_dt = _result_sort_dt(item.get("finalizationCutoff"))
                item["authoritativeAsOf"] = index == len(visible) - 1
                item["resultRecordedAt"] = item.get("recordedAt")
                item["resultRecordedAtCanonical"] = _canonical_iso(
                    recorded_dt)
                item["actualExecutionTime"] = (
                    item.get("executedAt") or item.get("recordedAt"))
                item["storedAfterRequestedAsOf"] = bool(
                    recorded_dt is not None and recorded_dt > as_of_dt)
                item["reconstructedStoredLater"] = bool(
                    recorded_dt is not None and cutoff_dt is not None
                    and recorded_dt > cutoff_dt)
            hidden_count = len(full_history) - len(visible)
            history = visible
        else:
            history = []
            for index, item in enumerate(full_history):
                view = dict(item)
                view["authoritativeAsOf"] = index == len(full_history) - 1
                history.append(view)
            hidden_count = 0
        decisions.append({
            **_decision_coverage_view(decision, coverage=coverage),
            "latestResult": history[-1] if history else None,
            "results": history,
            "asOf": as_of_norm,
            "totalResultCount": len(full_history),
            "hiddenFutureResultCount": hidden_count,
        })
    if (as_of_dt is not None and decision_id is not None
            and not decisions and not historical_unavailable):
        raw_decision = _fetch_decision_raw(db, decision_id)
        reason = (
            "DECISION_NOT_FOUND" if raw_decision is None
            else DECISION_NOT_RECORDED_AT_CUTOFF)
        historical_unavailable.append({
            "decisionId": decision_id,
            "reason": reason,
            "asOf": as_of_norm,
        })
    annotated, prospective_summary = prospective_sample.annotate_decisions(
        decisions, db=db, as_of=as_of_norm)
    return {
        "leagueId": league,
        "rosterId": roster,
        "week": week,
        "decisionId": decision_id,
        "asOf": as_of_norm,
        "evidenceAsOfContractVersion": EVIDENCE_ASOF_CONTRACT_VERSION,
        "historicalUnavailable": historical_unavailable,
        "decisions": annotated,
        "summary": _summary(
            annotated, prospective_summary=prospective_summary),
        "prospectiveSample": prospective_summary,
        "decisionSelection": decision_selection_report(annotated),
    }
