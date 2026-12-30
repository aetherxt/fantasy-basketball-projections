"""Durable NBA injury-report edition history and as-of readers (A14b).

Compact, append-only report editions retain published/observed timestamps,
source provenance, per-game team submission slots (``submitted``,
``not_yet_submitted``, ``missing``, ``conflict``, ``unknown``) and matched
player statuses.  A newer *confirmed* team submission that omits a previously
listed player creates explicit ``not_listed`` clearing evidence; a missing,
NOT YET SUBMITTED, conflicting or archive-only slot never clears a player.

The normal refresh/archive paths persist editions alongside the existing
latest-report flow.  The latest flow, Doubtful/Out zero gating and forecasts
are intentionally unchanged; this module is the shared historical as-of read
surface for A01/A12 and the Part I absence validation handoff.

B08 disposition/result contract: ``ingest_edition`` results and classified
exceptions expose ``disposition`` (``accepted``, ``duplicate``, ``conflict``,
``future_rejected``, ``unavailable``, ``transient_failure`` or
``explicit_error``), ``persistenceStatus``, ``failureClass``, ``retryable``,
``retryableWhen``, ``requiresNewerVerifiedCorrection``,
``durableEditionStored``, canonical/incoming edition identity and conflict/
rejection identifiers.  Service refresh diagnostics consume this contract so
source fetch/parse success is reported separately from history persistence;
live-only status after a failed persistence is never verified historical
evidence, and a conflict keeps the accepted edition until a genuine later
report supersedes it.
"""
from __future__ import annotations

import argparse
import difflib
import gzip
import hashlib
import json
import sqlite3
import sys
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

CONTRACT_VERSION = "a14b-injury-report-history-1"
SCHEMA_VERSION = 1
MIGRATION_NAME = "a14b_injury_report_history_v1"
A11B_EDITION_PREFIX = "source_coverage:a11b:report_edition:"
SLOT_STATUSES = ("submitted", "not_yet_submitted", "missing", "conflict", "unknown")
AVAILABILITY_BASES = ("strict", "published_only")
CONFLICT_POLICIES = ("raise", "record_and_keep", "record_and_append")
FUTURE_POLICIES = ("raise", "record")
HISTORY_DISPOSITIONS = (
    "accepted", "duplicate", "conflict", "future_rejected", "unavailable",
    "transient_failure", "explicit_error",
)
CLEAR_STATUS = "not_listed"
CLEAR_BASIS = "newer_confirmed_team_submission_omits_prior_listing"
AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS = "AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS"
AMBIGUOUS_INTRA_EDITION_CONFLICTING_REPORTS = "AMBIGUOUS_INTRA_EDITION_CONFLICTING_REPORTS"


class InjuryReportHistoryError(ValueError):
    """Base error for invalid or conflicting report-edition ingestion."""


class ReportEditionConflictError(InjuryReportHistoryError):
    """Two differing report editions claim the same publication instant."""

    def __init__(self, message, *, published_at=None, existing_edition_id=None,
                 incoming_edition_id=None, existing_sha256=None,
                 incoming_sha256=None, conflict_id=None):
        super().__init__(message)
        self.published_at = published_at
        self.existing_edition_id = existing_edition_id
        self.incoming_edition_id = incoming_edition_id
        self.existing_sha256 = existing_sha256
        self.incoming_sha256 = incoming_sha256
        self.conflict_id = conflict_id


class FutureReportError(InjuryReportHistoryError):
    """A report publication timestamp is after the explicit refresh cutoff."""

    def __init__(self, message, *, published_at=None, refresh_cutoff=None,
                 future_by_seconds=None, rejection_id=None):
        super().__init__(message)
        self.published_at = published_at
        self.refresh_cutoff = refresh_cutoff
        self.future_by_seconds = future_by_seconds
        self.rejection_id = rejection_id


# ---------------------------------------------------------------------------
# Serialization, UTC timestamp and canonical identity helpers

def _pack(value):
    return gzip.compress(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                   allow_nan=False, sort_keys=True).encode(),
        compresslevel=4, mtime=0)


def _unpack(blob):
    if isinstance(blob, (bytes, bytearray, memoryview)):
        try:
            return json.loads(gzip.decompress(bytes(blob)).decode("utf-8"))
        except Exception:
            return json.loads(bytes(blob).decode("utf-8"))
    return json.loads(blob)


def _parse_ts(value, label="timestamp"):
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    else:
        text = str(value).strip() if value is not None else ""
        if not text:
            raise ValueError(f"{label} needs an explicit timestamp")
        if len(text) == 10:
            dt = datetime.fromisoformat(text + "T00:00:00+00:00")
        else:
            if text.endswith(("Z", "z")):
                text = text[:-1] + "+00:00"
            dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _canon_ts(value, label="timestamp"):
    return _parse_ts(value, label).isoformat()


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _bool_int(value):
    return 1 if bool(value) else 0


def _rows(db, sql, params=()):
    try:
        cursor = db.execute(sql, params)
    except sqlite3.OperationalError:
        return []
    columns = [item[0] for item in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


# ---------------------------------------------------------------------------
# Append-only schema and idempotent migration

_TABLES = (
    ("injury_report_history_migrations", """
      CREATE TABLE IF NOT EXISTS injury_report_history_migrations (
        version INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        applied_at TEXT NOT NULL,
        details TEXT NOT NULL
      )"""),
    ("injury_report_editions", """
      CREATE TABLE IF NOT EXISTS injury_report_editions (
        edition_id TEXT PRIMARY KEY,
        schema_version TEXT NOT NULL,
        parser_version TEXT,
        source TEXT NOT NULL,
        source_edition_id TEXT NOT NULL DEFAULT '',
        published_at TEXT NOT NULL,
        published_text TEXT,
        observed_at TEXT NOT NULL,
        observed_at_source TEXT,
        content_sha256 TEXT NOT NULL,
        payload_sha256 TEXT,
        report_date TEXT,
        report_dates TEXT NOT NULL DEFAULT '[]',
        game_count INTEGER NOT NULL DEFAULT 0,
        team_slot_count INTEGER NOT NULL DEFAULT 0,
        submitted_count INTEGER NOT NULL DEFAULT 0,
        not_yet_submitted_count INTEGER NOT NULL DEFAULT 0,
        missing_count INTEGER NOT NULL DEFAULT 0,
        conflict_slot_count INTEGER NOT NULL DEFAULT 0,
        unknown_slot_count INTEGER NOT NULL DEFAULT 0,
        matched_status_count INTEGER NOT NULL DEFAULT 0,
        unmatched_status_count INTEGER NOT NULL DEFAULT 0,
        source_files TEXT NOT NULL DEFAULT '{}',
        anomalies TEXT NOT NULL DEFAULT '[]',
        gaps TEXT NOT NULL DEFAULT '{}',
        content BLOB NOT NULL,
        imported_at TEXT NOT NULL,
        recorded_at TEXT NOT NULL
      )"""),
    ("injury_report_edition_observations", """
      CREATE TABLE IF NOT EXISTS injury_report_edition_observations (
        observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
        edition_id TEXT NOT NULL,
        source TEXT NOT NULL,
        source_edition_id TEXT NOT NULL DEFAULT '',
        observed_at TEXT NOT NULL,
        observed_at_source TEXT,
        published_at TEXT NOT NULL,
        content_sha256 TEXT NOT NULL,
        payload_sha256 TEXT,
        source_files TEXT NOT NULL DEFAULT '{}',
        source_payload_key TEXT NOT NULL DEFAULT '',
        recorded_at TEXT NOT NULL,
        UNIQUE(edition_id, source, source_edition_id, observed_at,
               content_sha256)
      )"""),
    ("injury_report_edition_games", """
      CREATE TABLE IF NOT EXISTS injury_report_edition_games (
        edition_id TEXT NOT NULL,
        game_id TEXT NOT NULL,
        date TEXT,
        matchup TEXT,
        home TEXT,
        away TEXT,
        tipoff TEXT,
        PRIMARY KEY(edition_id, game_id)
      ) WITHOUT ROWID"""),
    ("injury_report_team_submissions", """
      CREATE TABLE IF NOT EXISTS injury_report_team_submissions (
        edition_id TEXT NOT NULL,
        game_id TEXT NOT NULL,
        team TEXT NOT NULL,
        opponent TEXT,
        status TEXT NOT NULL CHECK(status IN
          ('submitted','not_yet_submitted','missing','conflict','unknown')),
        explicit_not_yet_submitted INTEGER NOT NULL DEFAULT 0,
        status_row_seen INTEGER NOT NULL DEFAULT 0,
        team_named_in_report INTEGER NOT NULL DEFAULT 0,
        published_at TEXT NOT NULL,
        observed_at TEXT NOT NULL,
        source TEXT NOT NULL,
        source_edition_id TEXT NOT NULL DEFAULT '',
        PRIMARY KEY(edition_id, game_id, team)
      ) WITHOUT ROWID"""),
    ("injury_report_player_statuses", """
      CREATE TABLE IF NOT EXISTS injury_report_player_statuses (
        edition_id TEXT NOT NULL,
        game_id TEXT NOT NULL,
        player_id TEXT NOT NULL,
        team TEXT,
        raw_player TEXT,
        raw_status TEXT NOT NULL,
        normalized_status TEXT NOT NULL,
        detail TEXT,
        status_source TEXT,
        published_at TEXT NOT NULL,
        observed_at TEXT NOT NULL,
        source TEXT NOT NULL,
        source_edition_id TEXT NOT NULL DEFAULT '',
        match_status TEXT NOT NULL DEFAULT 'matched',
        line_number INTEGER,
        PRIMARY KEY(edition_id, game_id, player_id)
      ) WITHOUT ROWID"""),
    ("injury_report_unmatched_statuses", """
      CREATE TABLE IF NOT EXISTS injury_report_unmatched_statuses (
        edition_id TEXT NOT NULL,
        row_index INTEGER NOT NULL,
        game_id TEXT,
        team TEXT,
        raw_player TEXT,
        raw_status TEXT,
        detail TEXT,
        match_status TEXT,
        matched_player_ids TEXT NOT NULL DEFAULT '[]',
        line_number INTEGER,
        published_at TEXT NOT NULL,
        observed_at TEXT NOT NULL,
        source TEXT NOT NULL,
        source_edition_id TEXT NOT NULL DEFAULT '',
        PRIMARY KEY(edition_id, row_index)
      ) WITHOUT ROWID"""),
    ("injury_report_clears", """
      CREATE TABLE IF NOT EXISTS injury_report_clears (
        clear_id INTEGER PRIMARY KEY AUTOINCREMENT,
        game_id TEXT NOT NULL,
        player_id TEXT NOT NULL,
        team TEXT NOT NULL,
        basis TEXT NOT NULL,
        clearing_edition_id TEXT NOT NULL,
        clearing_published_at TEXT NOT NULL,
        clearing_observed_at TEXT NOT NULL,
        prior_edition_id TEXT NOT NULL,
        prior_status TEXT,
        prior_published_at TEXT NOT NULL,
        prior_player_team TEXT,
        derived_status TEXT NOT NULL DEFAULT 'not_listed',
        source TEXT NOT NULL,
        recorded_at TEXT NOT NULL,
        UNIQUE(game_id, player_id, clearing_edition_id, prior_edition_id)
      )"""),
    ("injury_report_edition_conflicts", """
      CREATE TABLE IF NOT EXISTS injury_report_edition_conflicts (
        conflict_id INTEGER PRIMARY KEY AUTOINCREMENT,
        published_at TEXT NOT NULL,
        existing_edition_id TEXT NOT NULL,
        incoming_edition_id TEXT NOT NULL,
        existing_sha256 TEXT NOT NULL,
        incoming_sha256 TEXT NOT NULL,
        existing_source TEXT,
        incoming_source TEXT,
        existing_observed_at TEXT,
        incoming_observed_at TEXT,
        existing_content BLOB NOT NULL,
        incoming_content BLOB NOT NULL,
        resolution TEXT NOT NULL,
        detail TEXT,
        recorded_at TEXT NOT NULL,
        UNIQUE(existing_edition_id, incoming_edition_id)
      )"""),
    ("injury_report_edition_rejections", """
      CREATE TABLE IF NOT EXISTS injury_report_edition_rejections (
        rejection_id INTEGER PRIMARY KEY AUTOINCREMENT,
        source TEXT,
        source_edition_id TEXT NOT NULL DEFAULT '',
        published_at TEXT,
        observed_at TEXT,
        refresh_cutoff TEXT,
        future_by_seconds REAL,
        reason TEXT NOT NULL,
        detail TEXT,
        content_sha256 TEXT,
        payload_sha256 TEXT,
        payload BLOB,
        recorded_at TEXT NOT NULL
      )"""),
)

_INDEXES = (
    "CREATE INDEX IF NOT EXISTS injury_edition_published ON injury_report_editions(published_at)",
    "CREATE INDEX IF NOT EXISTS injury_edition_source ON injury_report_editions(source)",
    "CREATE INDEX IF NOT EXISTS injury_obs_edition ON injury_report_edition_observations(edition_id, observed_at)",
    "CREATE INDEX IF NOT EXISTS injury_slot_game_team ON injury_report_team_submissions(game_id, team)",
    "CREATE INDEX IF NOT EXISTS injury_status_game_player ON injury_report_player_statuses(game_id, player_id)",
    "CREATE INDEX IF NOT EXISTS injury_status_edition ON injury_report_player_statuses(edition_id, game_id)",
    "CREATE INDEX IF NOT EXISTS injury_clear_game_player ON injury_report_clears(game_id, player_id)",
    "CREATE INDEX IF NOT EXISTS injury_clear_edition ON injury_report_clears(clearing_edition_id)",
    "CREATE INDEX IF NOT EXISTS injury_conflict_published ON injury_report_edition_conflicts(published_at)",
    "CREATE INDEX IF NOT EXISTS injury_rejection_published ON injury_report_edition_rejections(published_at)",
)

_APPEND_ONLY_TABLES = (
    "injury_report_history_migrations",
    "injury_report_editions",
    "injury_report_edition_observations",
    "injury_report_edition_games",
    "injury_report_team_submissions",
    "injury_report_player_statuses",
    "injury_report_unmatched_statuses",
    "injury_report_clears",
    "injury_report_edition_conflicts",
    "injury_report_edition_rejections",
)


def _create_schema(db):
    for _, sql in _TABLES:
        db.execute(sql)
    for sql in _INDEXES:
        db.execute(sql)
    for table in _APPEND_ONLY_TABLES:
        for operation in ("UPDATE", "DELETE"):
            db.execute(f"""
              CREATE TRIGGER IF NOT EXISTS {table}_no_{operation.lower()}
              BEFORE {operation} ON {table}
              BEGIN
                SELECT RAISE(ABORT, '{table} is append-only');
              END
            """)


def _count(db, table):
    try:
        return int(db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    except sqlite3.OperationalError:
        return 0


def _sync_a11b_editions(db, now=None):
    """Adopt saved A11b report-edition payloads from ``inputs`` idempotently."""
    try:
        stored = list(db.execute(
            "SELECT name, body FROM inputs WHERE name LIKE ? ORDER BY name",
            (A11B_EDITION_PREFIX + "%",)))
    except sqlite3.OperationalError:
        stored = []
    summary = {
        "payloadsSeen": len(stored), "editionsCreated": 0, "duplicates": 0,
        "conflictsRecorded": 0, "rejectionsRecorded": 0, "invalidPayloads": 0,
        "changed": False, "editionIds": [],
    }
    for name, body in stored:
        try:
            payload = _unpack(body)
        except Exception:
            summary["invalidPayloads"] += 1
            continue
        if not isinstance(payload, dict):
            summary["invalidPayloads"] += 1
            continue
        try:
            result = ingest_edition(
                db, payload, source="A11B_REPORT_EDITION",
                source_edition_id=str(payload.get("editionId") or ""),
                source_payload_key=str(name), on_conflict="record_and_append",
                future_policy="record", ensure_schema=False, recorded_at=now)
        except (ValueError, TypeError, KeyError) as error:
            summary["invalidPayloads"] += 1
            source_edition_id = str(payload.get("editionId") or "")
            detail = str(error)
            try:
                already = db.execute(
                    """SELECT 1 FROM injury_report_edition_rejections
                       WHERE source='A11B_REPORT_EDITION'
                         AND source_edition_id=? AND reason='invalid_stored_payload'
                         AND detail=? LIMIT 1""",
                    (source_edition_id, detail)).fetchone()
                if already is None:
                    db.execute(
                        """INSERT INTO injury_report_edition_rejections
                           (source, source_edition_id, reason, detail, recorded_at)
                           VALUES (?,?,?,?,?)""",
                        ("A11B_REPORT_EDITION", source_edition_id,
                         "invalid_stored_payload", detail, now or _utc_now()))
                    summary["rejectionsRecorded"] += 1
                    summary["changed"] = True
            except sqlite3.OperationalError:
                pass
            continue
        status = result.get("status")
        if result.get("conflict"):
            summary["conflictsRecorded"] += 1
            summary["changed"] = True
        if status == "created":
            summary["editionsCreated"] += 1
            summary["changed"] = True
        elif status in ("duplicate", "duplicate_compatible_archive"):
            summary["duplicates"] += 1
        elif status == "conflict_kept_existing":
            if result.get("conflictRecorded"):
                summary["changed"] = True
        elif status == "rejected_future":
            summary["rejectionsRecorded"] += 1
            summary["changed"] = True
        if result.get("editionId"):
            summary["editionIds"].append(result["editionId"])
        if result.get("observationAdded"):
            summary["changed"] = True
    summary["editionIds"] = sorted(set(summary["editionIds"]))
    return summary


def migrate(db, *, now=None, a11b=True):
    """Create the append-only edition history schema and adopt stored editions.

    Idempotent: the second call on an unchanged database inserts no rows.
    Missing historical editions are never fabricated; legacy ``future_injuries``
    rows remain input evidence readable with explicit legacy provenance.
    """
    recorded = now or _utc_now()
    _create_schema(db)
    existing = db.execute(
        "SELECT version, name, applied_at, details FROM injury_report_history_migrations WHERE version=?",
        (SCHEMA_VERSION,)).fetchone()
    sync = (_sync_a11b_editions(db, now=recorded) if a11b
            else {"payloadsSeen": 0, "editionsCreated": 0, "duplicates": 0,
                  "conflictsRecorded": 0, "rejectionsRecorded": 0,
                  "invalidPayloads": 0, "changed": False, "editionIds": []})
    legacy_rows, legacy_keys = _legacy_inventory(db)
    applied = []
    if existing is None:
        details = {
            "schemaVersion": SCHEMA_VERSION,
            "contractVersion": CONTRACT_VERSION,
            "a11bPayloadsSeen": sync["payloadsSeen"],
            "a11bEditionsCreated": sync["editionsCreated"],
            "a11bDuplicates": sync["duplicates"],
            "a11bConflicts": sync["conflictsRecorded"],
            "legacyFutureInjuryRows": legacy_rows,
            "legacyInjuryInputKeys": legacy_keys,
            "editionCount": _count(db, "injury_report_editions"),
            "observationCount": _count(db, "injury_report_edition_observations"),
            "teamSlotCount": _count(db, "injury_report_team_submissions"),
            "statusCount": _count(db, "injury_report_player_statuses"),
            "clearCount": _count(db, "injury_report_clears"),
            "conflictCount": _count(db, "injury_report_edition_conflicts"),
            "rejectionCount": _count(db, "injury_report_edition_rejections"),
        }
        db.execute(
            """INSERT INTO injury_report_history_migrations
               (version, name, applied_at, details) VALUES (?,?,?,?)""",
            (SCHEMA_VERSION, MIGRATION_NAME, recorded,
             json.dumps(details, sort_keys=True, separators=(",", ":"))))
        applied.append(SCHEMA_VERSION)
    counts = {
        "migrations": _count(db, "injury_report_history_migrations"),
        "editions": _count(db, "injury_report_editions"),
        "observations": _count(db, "injury_report_edition_observations"),
        "games": _count(db, "injury_report_edition_games"),
        "teamSubmissions": _count(db, "injury_report_team_submissions"),
        "playerStatuses": _count(db, "injury_report_player_statuses"),
        "unmatchedStatuses": _count(db, "injury_report_unmatched_statuses"),
        "clears": _count(db, "injury_report_clears"),
        "conflicts": _count(db, "injury_report_edition_conflicts"),
        "rejections": _count(db, "injury_report_edition_rejections"),
        "legacyFutureInjuryRows": legacy_rows,
        "legacyInjuryInputKeys": legacy_keys,
    }
    return {
        "contractVersion": CONTRACT_VERSION,
        "schemaVersion": SCHEMA_VERSION,
        "migrationName": MIGRATION_NAME,
        "applied": applied,
        "alreadyApplied": existing is not None,
        "ledger": ([{"version": existing[0], "name": existing[1],
                     "appliedAt": existing[2]}] if existing is not None else
                   [{"version": SCHEMA_VERSION, "name": MIGRATION_NAME,
                     "appliedAt": recorded}]),
        "a11b": sync,
        "counts": counts,
        "changed": bool(applied) or sync.get("changed", False),
    }


# ---------------------------------------------------------------------------
# Edition normalization

def _text_or_none(value):
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _line_or_none(value):
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_slot_status(value):
    status = str(value or "unknown").strip().lower()
    return status if status in SLOT_STATUSES else "unknown"


def _normalize_status(raw):
    text = str(raw if raw is not None else "").strip()
    folded = " ".join(text.casefold().split())
    return text, folded


def _team_key(value):
    text = _text_or_none(value)
    return text.casefold() if text else None


def _history_candidate_key(candidate):
    return (
        candidate.get("normalizedStatus") or "",
        _team_key(candidate.get("team")) or "",
        _text_or_none(candidate.get("detail")) or "",
        _text_or_none(candidate.get("rawPlayer")) or "",
        candidate.get("rawStatus") or "",
        candidate.get("statusSource") or "",
    )


def _history_candidate_choice_key(candidate):
    has_team = 0 if _team_key(candidate.get("team")) else 1
    return (has_team, _history_candidate_key(candidate))


def _resolve_history_candidates(candidates, player_id=None, player_teams=None):
    """Order-independent resolution for status records sharing one key."""
    unique = {}
    for candidate in candidates:
        key = _history_candidate_key(candidate)
        current = unique.get(key)
        if current is None or (
                candidate.get("lineNumber") is not None and
                current.get("lineNumber") is not None and
                candidate["lineNumber"] < current["lineNumber"]):
            unique[key] = candidate
    ordered = sorted(unique.values(), key=_history_candidate_key)
    if not ordered:
        return {"resolution": "empty", "selected": None, "candidates": [],
                "confirmedTeam": None}
    statuses = {candidate.get("normalizedStatus") or ""
                for candidate in ordered}
    teams = {_team_key(candidate.get("team")) for candidate in ordered
             if _team_key(candidate.get("team"))}
    confirmed_team = None
    if player_teams and player_id is not None:
        try:
            if callable(player_teams):
                raw_team = player_teams(player_id)
            elif isinstance(player_teams, dict):
                raw_team = player_teams.get(player_id)
                if raw_team is None:
                    raw_team = player_teams.get(str(player_id))
            else:
                raw_team = None
            confirmed_team = _team_key(raw_team)
        except Exception:
            confirmed_team = None
    conflict = len(statuses) > 1 or len(teams) > 1
    if not conflict:
        selected = min(ordered, key=_history_candidate_choice_key)
        return {
            "resolution": "single" if len(ordered) == 1 else "equivalent",
            "selected": selected, "candidates": ordered,
            "confirmedTeam": confirmed_team,
        }
    if confirmed_team:
        matching = [candidate for candidate in ordered
                    if _team_key(candidate.get("team")) == confirmed_team]
        matching_statuses = {candidate.get("normalizedStatus") or ""
                             for candidate in matching}
        matching_teams = {_team_key(candidate.get("team"))
                          for candidate in matching
                          if _team_key(candidate.get("team"))}
        if (matching and len(matching_statuses) == 1
                and len(matching_teams) <= 1):
            selected = min(matching, key=_history_candidate_choice_key)
            return {
                "resolution": "resolved_by_team_identity",
                "selected": selected, "candidates": matching,
                "confirmedTeam": confirmed_team,
            }
    return {
        "resolution": "ambiguous", "selected": None,
        "candidates": ordered, "confirmedTeam": confirmed_team,
    }


def _name_tokens(value):
    text = _text_or_none(value) or ""
    if "," in text:
        last, first = text.split(",", 1)
        tokens = first.split() + last.split()
    else:
        tokens = text.split()
    normalized = []
    for token in tokens:
        cleaned = "".join(ch for ch in token.casefold() if ch.isalnum())
        if cleaned and cleaned not in {"jr", "sr", "ii", "iii", "iv"}:
            normalized.append(cleaned)
    return normalized


def _names_plausibly_same(left, right):
    left_tokens = _name_tokens(left)
    right_tokens = _name_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    if sorted(left_tokens) == sorted(right_tokens):
        return True
    left_joined = "".join(sorted(left_tokens))
    right_joined = "".join(sorted(right_tokens))
    if left_joined == right_joined:
        return True
    ratio = difflib.SequenceMatcher(None, left_joined, right_joined).ratio()
    if ratio >= 0.8:
        return True
    if len(left_tokens) == len(right_tokens):
        pairs = list(zip(sorted(left_tokens), sorted(right_tokens)))
        exact = sum(1 for a, b in pairs if a == b)
        similarities = [
            difflib.SequenceMatcher(None, a, b).ratio() for a, b in pairs]
        if exact >= 1 and similarities and min(similarities) >= 0.6:
            return True
    return False


def clearance_blocked(content, game_id, team, player_id, *,
                      prior_raw_player=None, prior_detail=None,
                      prior_names=()):
    """Return ``(blocked, evidence)`` for omission-based clearing evidence.

    A confirmed team submission cannot clear a previously listed player when
    the edition records a contradictory team submission, or when an unresolved
    listing for the same game/team plausibly continues that player's listing.
    Unrelated unmatched rows never block a clear.
    """
    content = content if isinstance(content, dict) else {}
    game_key = str(game_id) if game_id is not None else None
    team_key = _team_key(team)
    anomalies = content.get("anomalies")
    if not isinstance(anomalies, list):
        anomalies = []
    for anomaly in anomalies:
        if not isinstance(anomaly, dict):
            continue
        anomaly_type = anomaly.get("type")
        pairs = anomaly.get("pairs") or []
        if anomaly_type not in {
                "team_both_submitted_and_not_yet",
                "team_no_injuries_and_explicit_listing",
                "team_slot_conflict_in_edition"}:
            continue
        for pair in pairs:
            if (isinstance(pair, (list, tuple)) and len(pair) >= 2
                    and str(pair[0]) == game_key
                    and _team_key(pair[1]) == team_key):
                return True, [{
                    "type": anomaly_type,
                    "gameId": game_key,
                    "team": pair[1],
                }]
    raw_unmatched = content.get("unmatchedStatuses")
    if raw_unmatched is None:
        raw_unmatched = content.get("unmatchedStatusRows") or []
    names = [name for name in [prior_raw_player, *list(prior_names or ())]
             if _text_or_none(name)]
    unresolved = []
    for item in raw_unmatched or ():
        if not isinstance(item, dict):
            continue
        row_game = _text_or_none(item.get("gameId") or item.get("game_id"))
        if row_game and game_key and str(row_game) != game_key:
            continue
        row_team = _text_or_none(item.get("team") or item.get("team_id"))
        if row_team and team_key and _team_key(row_team) != team_key:
            continue
        raw_player = _text_or_none(item.get("rawPlayer") or
                                   item.get("raw_player"))
        candidate_ids = [
            str(value) for value in
            (item.get("matchedPlayerIds") or item.get("matched_player_ids")
             or [])]
        status = item.get("rawStatus")
        if status is None:
            status = item.get("status")
        detail = _text_or_none(item.get("detail"))
        plausible = False
        if player_id is not None and str(player_id) in candidate_ids:
            plausible = True
        if not plausible and raw_player:
            plausible = any(_names_plausibly_same(raw_player, name)
                            for name in names)
        if (not plausible and not names and prior_detail and detail
                and detail.casefold() == str(prior_detail).strip().casefold()):
            plausible = True
        if not plausible:
            continue
        unresolved.append({
            "gameId": row_game,
            "team": row_team,
            "rawPlayer": raw_player,
            "status": _text_or_none(status),
            "detail": detail,
            "matchStatus": (_text_or_none(item.get("matchStatus")) or
                            "unmatched"),
            "matchedPlayerIds": sorted(set(candidate_ids)),
        })
    if unresolved:
        unresolved.sort(key=lambda item: (
            item.get("gameId") or "", item.get("team") or "",
            item.get("rawPlayer") or "", item.get("status") or "",
            tuple(item.get("matchedPlayerIds") or [])))
        return True, unresolved
    return False, []


def _normalize_games(raw_games):
    collected = {}
    for item in raw_games or ():
        if not isinstance(item, dict):
            continue
        game_id = _text_or_none(item.get("gameId") or item.get("game_id") or item.get("id"))
        if not game_id:
            continue
        entry = collected.setdefault(game_id, {"meta": {}, "slots": {}})
        metadata = {
            "date": item.get("date") or item.get("gameDate"),
            "matchup": item.get("matchup"),
            "home": item.get("home"),
            "away": item.get("away"),
            "tipoff": item.get("tipoff"),
        }
        for field, value in metadata.items():
            text = _text_or_none(value)
            if text is not None:
                entry["meta"].setdefault(field, []).append(text)
        for slot in item.get("slots") or ():
            if not isinstance(slot, dict):
                continue
            team = _text_or_none(slot.get("team") or slot.get("teamId") or
                                 slot.get("team_id"))
            if not team:
                continue
            status = _normalize_slot_status(slot.get("status"))
            raw_candidates = (slot.get("ambiguousSlotStatuses")
                              or slot.get("ambiguous_slot_statuses"))
            candidates = []
            if isinstance(raw_candidates, (list, tuple)):
                candidates.extend(
                    _normalize_slot_status(value)
                    for value in raw_candidates
                    if _text_or_none(value))
            if status != "conflict" or not candidates:
                candidates.append(status)
            bucket = entry["slots"].setdefault(team, {
                "candidates": set(), "opponents": [], "explicit": [],
                "row": [], "named": [],
            })
            bucket["candidates"].update(candidates)
            opponent = _text_or_none(slot.get("opponent"))
            if opponent is not None:
                bucket["opponents"].append(opponent)
            bucket["explicit"].append(bool(
                slot.get("explicitNotYetSubmitted",
                         slot.get("explicit_not_yet_submitted", False))))
            bucket["row"].append(bool(
                slot.get("statusRowSeen",
                         slot.get("status_row_seen", False))))
            bucket["named"].append(bool(
                slot.get("teamNamedInReport",
                         slot.get("team_named_in_report", False))))
    games = {}
    for game_id, entry in collected.items():
        def canonical(field):
            values = sorted(set(entry["meta"].get(field) or []))
            return values[0] if values else None

        slots = []
        for team in sorted(entry["slots"]):
            bucket = entry["slots"][team]
            candidates = sorted(bucket["candidates"])
            status = candidates[0] if len(candidates) == 1 else "conflict"
            slot = {
                "team": team,
                "opponent": (sorted(set(bucket["opponents"]))[0]
                             if bucket["opponents"] else None),
                "status": status,
                "explicitNotYetSubmitted": any(bucket["explicit"]),
                "statusRowSeen": any(bucket["row"]),
                "teamNamedInReport": any(bucket["named"]),
            }
            if status == "conflict":
                slot["ambiguousSlotStatuses"] = candidates or ["conflict"]
            slots.append(slot)
        games[game_id] = {
            "gameId": game_id,
            "date": canonical("date"),
            "matchup": canonical("matchup"),
            "home": canonical("home"),
            "away": canonical("away"),
            "tipoff": canonical("tipoff"),
            "slots": slots,
        }
    return [games[key] for key in sorted(games)]


def _normalize_statuses(payload, published_iso, fallback_source,
                        player_teams=None):
    raw_rows = payload.get("matchedReports")
    if raw_rows is None:
        raw_rows = payload.get("statuses")
    if raw_rows is None and isinstance(payload.get("playerReports"), list):
        raw_rows = [item for item in payload["playerReports"]
                    if isinstance(item, dict) and
                    (item.get("matchStatus") == "matched" or
                     item.get("playerId") or item.get("player_id"))]
    if isinstance(raw_rows, dict):
        converted = []
        for key, value in raw_rows.items():
            if isinstance(value, dict):
                entry = dict(value)
                if isinstance(key, (list, tuple)) and len(key) >= 2:
                    entry.setdefault("gameId", key[0])
                    entry.setdefault("playerId", key[1])
                converted.append(entry)
        raw_rows = converted
    grouped = defaultdict(list)
    for item in raw_rows or ():
        if not isinstance(item, dict):
            continue
        game_id = _text_or_none(item.get("gameId") or item.get("game_id") or
                                item.get("game"))
        player_id = _text_or_none(item.get("playerId") or item.get("player_id") or
                                  item.get("player"))
        if not game_id or not player_id:
            continue
        raw_status_value = item.get("status")
        if raw_status_value is None:
            raw_status_value = item.get("rawStatus", item.get("raw_status"))
        raw_status, normalized = _normalize_status(raw_status_value)
        grouped[(game_id, player_id)].append({
            "gameId": game_id,
            "playerId": player_id,
            "team": _text_or_none(item.get("team") or item.get("team_id")),
            "rawPlayer": _text_or_none(item.get("rawPlayer") or
                                       item.get("raw_player")),
            "rawStatus": raw_status,
            "normalizedStatus": normalized,
            "detail": _text_or_none(item.get("detail")),
            "statusSource": _text_or_none(item.get("statusSource") or
                                          item.get("status_source")) or
                            "NBA_INJURY_REPORT",
            "publishedAt": published_iso,
            "source": fallback_source,
            "lineNumber": _line_or_none(item.get("line") or
                                        item.get("lineNumber")),
            "matchStatus": "matched",
        })
    statuses = []
    for key in sorted(grouped):
        resolution = _resolve_history_candidates(
            grouped[key], key[1], player_teams)
        if resolution["resolution"] == "ambiguous":
            candidates = []
            for candidate in resolution["candidates"]:
                candidates.append({
                    "rawStatus": candidate.get("rawStatus"),
                    "normalizedStatus": candidate.get("normalizedStatus"),
                    "team": candidate.get("team"),
                    "detail": candidate.get("detail"),
                    "rawPlayer": candidate.get("rawPlayer"),
                    "statusSource": candidate.get("statusSource"),
                })
            candidates.sort(key=lambda item: (
                str(item.get("normalizedStatus") or ""),
                _team_key(item.get("team")) or "",
                str(item.get("detail") or ""),
                str(item.get("rawPlayer") or ""),
                str(item.get("rawStatus") or ""),
                str(item.get("statusSource") or ""),
            ))
            team_keys = {_team_key(candidate.get("team"))
                         for candidate in candidates
                         if _team_key(candidate.get("team"))}
            common_team = None
            if len(team_keys) == 1:
                for candidate in candidates:
                    if candidate.get("team") not in (None, ""):
                        common_team = candidate.get("team")
                        break
            statuses.append({
                "gameId": key[0],
                "playerId": key[1],
                "team": common_team,
                "rawPlayer": None,
                "rawStatus": "",
                "normalizedStatus": "",
                "detail": None,
                "statusSource": AMBIGUOUS_INTRA_EDITION_CONFLICTING_REPORTS,
                "publishedAt": published_iso,
                "source": fallback_source,
                "lineNumber": None,
                "matchStatus": "conflict",
                "ambiguous": True,
                "intraEditionConflict": True,
                "ambiguousStatuses": candidates,
            })
            continue
        selected = resolution["selected"]
        statuses.append({
            "gameId": selected["gameId"],
            "playerId": selected["playerId"],
            "team": selected["team"],
            "rawPlayer": selected["rawPlayer"],
            "rawStatus": selected["rawStatus"],
            "normalizedStatus": selected["normalizedStatus"],
            "detail": selected["detail"],
            "statusSource": selected["statusSource"],
            "publishedAt": published_iso,
            "source": fallback_source,
            "lineNumber": selected["lineNumber"],
            "matchStatus": "matched",
        })
    return statuses


def _normalize_unmatched(payload):
    entries = []
    for item in payload.get("unmatchedStatusRows") or ():
        if not isinstance(item, dict):
            continue
        raw_status, normalized = _normalize_status(
            item.get("status", item.get("rawStatus")))
        entries.append({
            "gameId": _text_or_none(item.get("gameId") or item.get("game_id")),
            "team": _text_or_none(item.get("team") or item.get("team_id")),
            "rawPlayer": _text_or_none(item.get("rawPlayer") or
                                       item.get("raw_player")),
            "rawStatus": raw_status,
            "normalizedStatus": normalized,
            "detail": _text_or_none(item.get("detail")),
            "matchStatus": _text_or_none(item.get("matchStatus")) or "unmatched",
            "matchedPlayerIds": sorted(
                {str(pid) for pid in (item.get("matchedPlayerIds") or [])}),
            "lineNumber": _line_or_none(item.get("line") or
                                        item.get("lineNumber")),
        })
    entries.sort(key=lambda item: (
        item["gameId"] or "", item["lineNumber"] or 0,
        item["rawPlayer"] or "", item["rawStatus"] or ""))
    return entries


def _normalize_edition(edition, *, source=None, observed_at=None,
                       observed_at_source=None, source_edition_id=None,
                       source_files=None, source_payload_key=None,
                       player_teams=None):
    if not isinstance(edition, dict):
        raise ValueError("report edition payload must be an object")
    issued_text = edition.get("issued")
    issued_utc_text = edition.get("issuedUtc") or edition.get("publishedAt") or \
        edition.get("published_at")
    if issued_utc_text is None and issued_text is None:
        raise ValueError("report edition needs published/issued timestamp")
    if issued_utc_text is not None:
        published_dt = _parse_ts(issued_utc_text, "publishedAt")
    else:
        published_dt = _parse_ts(issued_text, "issued")
    if issued_text is not None:
        try:
            issued_dt = _parse_ts(issued_text, "issued")
        except ValueError:
            issued_dt = None
        if issued_dt is not None and issued_dt != published_dt:
            raise ValueError("report edition issued and issuedUtc differ")
    published_iso = published_dt.isoformat()
    observed_raw = observed_at if observed_at is not None else \
        (edition.get("observedAt") or edition.get("observed_at"))
    if observed_raw is None:
        raise ValueError("report edition needs an observedAt/observed_at timestamp")
    observed_dt = _parse_ts(observed_raw, "observedAt")
    observed_iso = observed_dt.isoformat()
    observed_source_text = (
        observed_at_source if observed_at_source is not None else
        (edition.get("observedAtSource") or edition.get("observed_at_source")))
    schema_version = str(edition.get("schemaVersion") or "report-edition-a14b-1")
    parser_version = edition.get("parserVersion") or edition.get("parser_version")
    resolved_source = (
        source or edition.get("source") or
        ("A11B_REPORT_EDITION" if schema_version == "report-edition-a11b-1" else
         ("NBA_INJURY_REPORT_ARCHIVE"
          if "archive" in schema_version.lower() else "NBA_INJURY_REPORT")))
    resolved_source_edition_id = str(
        source_edition_id if source_edition_id is not None else
        (edition.get("sourceEditionId") or edition.get("editionId") or ""))
    resolved_source_files = (
        source_files if source_files is not None else
        (edition.get("sourceFiles") or edition.get("source_files") or {}))
    games = _normalize_games(edition.get("games"))
    statuses = _normalize_statuses(edition, published_iso, resolved_source,
                                   player_teams=player_teams)
    unmatched = _normalize_unmatched(edition)
    report_date = _text_or_none(edition.get("reportDate")) or \
        published_dt.date().isoformat()
    report_dates_raw = edition.get("reportDates")
    if not report_dates_raw:
        report_dates_raw = [report_date] + [g["date"] for g in games if g.get("date")]
    report_dates = sorted({str(day) for day in report_dates_raw if day})
    player_counts = edition.get("playerReportCounts")
    if not isinstance(player_counts, dict):
        player_counts = {
            "totalStatusRows": len(statuses) + len(unmatched),
            "matched": len(statuses),
            "unmatched": sum(1 for entry in unmatched
                             if entry["matchStatus"] == "unmatched"),
            "ambiguous": sum(1 for entry in unmatched
                             if entry["matchStatus"] == "ambiguous"),
            "uniqueMatchedGamePlayerPairs": len(statuses),
        }
    anomalies_raw = edition.get("anomalies")
    anomalies = list(anomalies_raw) if isinstance(anomalies_raw, list) else []
    # Deterministic conflict diagnostics for direct ingest callers, so a
    # contradictory intra-edition status or duplicated slot is explicit in
    # storage as well as in the resolved reader state.
    for game in games:
        for slot in game.get("slots") or ():
            if slot.get("status") == "conflict":
                anomalies.append({
                    "type": "team_slot_conflict_in_edition",
                    "gameId": game["gameId"], "team": slot["team"],
                    "statuses": list(slot.get("ambiguousSlotStatuses") or
                                     ["conflict"]),
                })
    for status in statuses:
        if status.get("ambiguous"):
            anomalies.append({
                "type": "intra_edition_player_status_conflict",
                "gameId": status["gameId"], "playerId": status["playerId"],
                "statuses": sorted({
                    str(item.get("normalizedStatus") or "")
                    for item in status.get("ambiguousStatuses") or []
                    if item.get("normalizedStatus")}),
            })
    gaps_raw = edition.get("gaps")
    gaps = gaps_raw if isinstance(gaps_raw, dict) else {}
    unreported = edition.get("unreportedScheduleGames")
    if not isinstance(unreported, list):
        unreported = []
    unreported = [item for item in unreported if isinstance(item, dict)]

    def _semantic_status(item):
        basis = {
            "gameId": item["gameId"], "playerId": item["playerId"],
            "team": item["team"], "rawPlayer": item["rawPlayer"],
            "rawStatus": item["rawStatus"],
            "normalizedStatus": item["normalizedStatus"],
            "detail": item["detail"],
        }
        if item.get("ambiguous"):
            basis["ambiguous"] = True
            basis["statusSource"] = item.get("statusSource")
            basis["ambiguousStatuses"] = [{
                "rawStatus": candidate.get("rawStatus"),
                "normalizedStatus": candidate.get("normalizedStatus"),
                "team": candidate.get("team"),
                "detail": candidate.get("detail"),
                "rawPlayer": candidate.get("rawPlayer"),
                "statusSource": candidate.get("statusSource"),
            } for candidate in sorted(
                item.get("ambiguousStatuses") or [],
                key=lambda candidate: (
                    str(candidate.get("normalizedStatus") or ""),
                    _team_key(candidate.get("team")) or "",
                    str(candidate.get("detail") or ""),
                    str(candidate.get("rawPlayer") or ""),
                    str(candidate.get("rawStatus") or ""),
                    str(candidate.get("statusSource") or ""),
                ))]
        return basis

    semantic_basis = {
        "publishedAt": published_iso,
        "games": games,
        "statuses": [_semantic_status(item) for item in statuses],
        "unmatchedStatuses": [{
            "gameId": item["gameId"], "team": item["team"],
            "rawPlayer": item["rawPlayer"], "rawStatus": item["rawStatus"],
            "detail": item["detail"], "matchStatus": item["matchStatus"],
        } for item in unmatched],
    }
    semantic_sha = _digest(semantic_basis)
    edition_id = "ire-" + hashlib.sha256(
        f"{published_iso}|{semantic_sha}".encode()).hexdigest()[:24]
    try:
        payload_sha = _digest(edition)
    except (TypeError, ValueError):
        payload_sha = _digest({"repr": repr(edition)})
    content = {
        "editionId": edition_id,
        "schemaVersion": schema_version,
        "parserVersion": parser_version,
        "source": resolved_source,
        "sourceEditionId": resolved_source_edition_id,
        "publishedAt": published_iso,
        "publishedText": issued_text,
        "observedAt": observed_iso,
        "observedAtSource": observed_source_text,
        "reportDate": report_date,
        "reportDates": report_dates,
        "games": games,
        "statuses": statuses,
        "unmatchedStatuses": unmatched,
        "unreportedScheduleGames": unreported,
        "playerReportCounts": player_counts,
        "sourceFiles": resolved_source_files or {},
        "sourcePayloadKey": source_payload_key or "",
        "anomalies": anomalies,
        "gaps": gaps,
        "semanticSha256": semantic_sha,
    }
    slot_counts = defaultdict(int)
    for game in games:
        for slot in game["slots"]:
            slot_counts[slot["status"]] += 1
    recorded_at = _utc_now()
    return {
        "editionId": edition_id,
        "schemaVersion": schema_version,
        "parserVersion": parser_version,
        "source": resolved_source,
        "sourceEditionId": resolved_source_edition_id,
        "publishedAt": published_iso,
        "publishedDt": published_dt,
        "publishedText": issued_text,
        "observedAt": observed_iso,
        "observedDt": observed_dt,
        "observedAtSource": observed_source_text,
        "reportDate": report_date,
        "reportDates": report_dates,
        "contentSha256": semantic_sha,
        "payloadSha256": payload_sha,
        "games": games,
        "statuses": statuses,
        "unmatchedStatuses": unmatched,
        "crossSchemaDigest": semantic_sha,
        "playerReportCounts": player_counts,
        "sourceFiles": resolved_source_files or {},
        "sourcePayloadKey": source_payload_key or "",
        "anomalies": anomalies,
        "gaps": gaps,
        "slotCounts": {
            "submitted": slot_counts.get("submitted", 0),
            "not_yet_submitted": slot_counts.get("not_yet_submitted", 0),
            "missing": slot_counts.get("missing", 0),
            "conflict": slot_counts.get("conflict", 0),
            "unknown": slot_counts.get("unknown", 0),
            "total": sum(slot_counts.values()),
        },
        "gameCount": len(games),
        "matchedStatusCount": len(statuses),
        "unmatchedStatusCount": len(unmatched),
        "recordedAt": recorded_at,
        "content": content,
    }


# ---------------------------------------------------------------------------
# Ingestion

def _edition_row_to_content(row):
    try:
        content = _unpack(row["content"])
        return content if isinstance(content, dict) else {}
    except Exception:
        return {}


def _status_compatible(existing_content, incoming_content):
    """Archive rows are lower fidelity; matching statuses corroborate existing."""
    def keyed(content):
        return {
            (str(item.get("gameId")), str(item.get("playerId"))):
            (str(item.get("normalizedStatus") or "").casefold(),
             item.get("team"), item.get("detail"))
            for item in (content.get("statuses") or [])
            if isinstance(item, dict)
        }
    existing = keyed(existing_content)
    incoming = keyed(incoming_content)
    return bool(incoming) and existing == incoming


def _insert_observation(db, norm, edition_id=None, content_sha=None, recorded_at=None):
    if edition_id is None:
        edition_id = norm["editionId"]
    if content_sha is None:
        content_sha = norm["contentSha256"]
    cursor = db.execute(
        """INSERT OR IGNORE INTO injury_report_edition_observations
           (edition_id, source, source_edition_id, observed_at,
            observed_at_source, published_at, content_sha256, payload_sha256,
            source_files, source_payload_key, recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (edition_id, norm["source"], norm["sourceEditionId"],
         norm["observedAt"], norm["observedAtSource"], norm["publishedAt"],
         content_sha, norm["payloadSha256"],
         json.dumps(norm["sourceFiles"] or {}, sort_keys=True,
                    separators=(",", ":")),
         norm["sourcePayloadKey"], recorded_at or norm["recordedAt"]))
    return cursor.rowcount > 0


def _record_rejection(db, norm, refresh_cutoff, reason, future_by, detail=None):
    cutoff_iso = _canon_ts(refresh_cutoff) if refresh_cutoff is not None else None
    cursor = db.execute(
        """INSERT INTO injury_report_edition_rejections
           (source, source_edition_id, published_at, observed_at,
            refresh_cutoff, future_by_seconds, reason, detail,
            content_sha256, payload_sha256, payload, recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (norm["source"], norm["sourceEditionId"], norm["publishedAt"],
         norm["observedAt"], cutoff_iso, future_by, reason, detail,
         norm["contentSha256"], norm["payloadSha256"],
         _pack(norm["content"]), norm["recordedAt"]))
    return cursor.lastrowid


def _derive_and_store_clears(db, recorded_at=None):
    """Append canonical explicit-clear rows for all stored editions.

    Only a newer edition whose slot for the player's team is explicitly
    ``submitted`` and omits a previously listed player produces evidence.
    ``not_yet_submitted``, ``missing``, ``conflict`` and ``unknown`` slots
    never clear.  Re-running is append-only/idempotent via the unique key; a
    late-arriving earlier edition can add a newly discovered adjacency while
    older audit rows remain.
    """
    editions = _rows(
        db,
        """SELECT edition_id, published_at, observed_at, source,
                  source_edition_id, content
           FROM injury_report_editions ORDER BY published_at, edition_id""")
    if not editions:
        return 0
    by_id = {}
    for row in editions:
        try:
            row["publishedDt"] = _parse_ts(row["published_at"])
        except ValueError:
            continue
        row["observedAt"] = row["observed_at"]
        row["contentObj"] = _edition_row_to_content(row)
        by_id[row["edition_id"]] = row
    slot_rows = _rows(
        db,
        """SELECT edition_id, game_id, team, status
           FROM injury_report_team_submissions""")
    slots_by_edition = defaultdict(dict)
    for row in slot_rows:
        if row["edition_id"] in by_id:
            slots_by_edition[row["edition_id"]][(row["game_id"], row["team"])] = row
    status_rows = _rows(
        db,
        """SELECT edition_id, game_id, player_id, team, raw_status,
                  normalized_status, published_at, observed_at,
                  raw_player, detail
           FROM injury_report_player_statuses""")
    listings_by_edition = defaultdict(dict)
    for row in status_rows:
        if row["edition_id"] in by_id:
            listings_by_edition[row["edition_id"]][
                (row["game_id"], row["player_id"])] = row
    ordered = sorted(by_id.values(), key=lambda row: (
        row["publishedDt"], row["edition_id"]))
    prior_by_game_team = defaultdict(dict)
    added = 0
    index = 0
    stamp = recorded_at or _utc_now()
    while index < len(ordered):
        start = index
        group_dt = ordered[index]["publishedDt"]
        while index < len(ordered) and ordered[index]["publishedDt"] == group_dt:
            index += 1
        group = ordered[start:index]
        # Derive clears for every edition in this publication group using
        # listings strictly from earlier publication instants.
        for ed in group:
            ed_listings = listings_by_edition.get(ed["edition_id"], {})
            for (game_id, team), slot in slots_by_edition.get(
                    ed["edition_id"], {}).items():
                if slot["status"] != "submitted":
                    continue
                for player_id, prior in sorted(
                        prior_by_game_team.get((game_id, team), {}).items()):
                    if (game_id, player_id) in ed_listings:
                        continue
                    _, prior_ed_id, prior_row = prior
                    blocked, _evidence = clearance_blocked(
                        ed.get("contentObj") or {}, game_id, team, player_id,
                        prior_raw_player=prior_row.get("raw_player"),
                        prior_detail=prior_row.get("detail"))
                    if blocked:
                        continue
                    cursor = db.execute(
                        """INSERT OR IGNORE INTO injury_report_clears
                           (game_id, player_id, team, basis,
                            clearing_edition_id, clearing_published_at,
                            clearing_observed_at, prior_edition_id,
                            prior_status, prior_published_at,
                            prior_player_team, derived_status, source,
                            recorded_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (game_id, player_id, team, CLEAR_BASIS,
                         ed["edition_id"], ed["published_at"],
                         ed["observedAt"], prior_ed_id,
                         prior_row.get("raw_status"),
                         prior_row.get("published_at"),
                         prior_row.get("team"), CLEAR_STATUS,
                         ed["source"], stamp))
                    added += cursor.rowcount
        # Now make this group's listings available to later publication times.
        for ed in group:
            for (game_id, player_id), row in listings_by_edition.get(
                    ed["edition_id"], {}).items():
                team = row.get("team")
                if not team:
                    continue
                key = (game_id, team)
                current = prior_by_game_team[key].get(player_id)
                candidate_rank = (ed["publishedDt"], ed["edition_id"])
                if current is None or candidate_rank >= current[0]:
                    prior_by_game_team[key][player_id] = (
                        candidate_rank, ed["edition_id"], row)
    return added


def ingest_edition(db, edition, *, source=None, observed_at=None,
                   observed_at_source=None, source_edition_id=None,
                   source_files=None, source_payload_key=None,
                   refresh_cutoff=None, future_policy="raise",
                   on_conflict="raise", ensure_schema=True, recorded_at=None,
                   player_teams=None):
    """Persist one report edition idempotently with strict audit semantics.

    - Identical semantic content (same canonical published instant) is a
      duplicate and records only a new observation when source/observedAt
      differ.
    - Differing content at the same canonical published instant records an
      append-only conflict.  Default policy ``raise`` raises
      :class:`ReportEditionConflictError`; ``record_and_keep`` keeps the
      existing edition; ``record_and_append`` also stores the incoming
      edition for explicit same-time ambiguity.
    - A publication time after ``refresh_cutoff`` records a rejection and
      stores no edition (``raise`` by default or ``record`` to return).
    """
    if future_policy not in FUTURE_POLICIES:
        raise ValueError(f"unknown future_policy: {future_policy}")
    if on_conflict not in CONFLICT_POLICIES:
        raise ValueError(f"unknown on_conflict policy: {on_conflict}")
    if ensure_schema:
        _create_schema(db)
    norm = _normalize_edition(
        edition, source=source, observed_at=observed_at,
        observed_at_source=observed_at_source,
        source_edition_id=source_edition_id, source_files=source_files,
        source_payload_key=source_payload_key, player_teams=player_teams)
    if recorded_at is not None:
        norm["recordedAt"] = recorded_at
    cutoff_iso = _canon_ts(refresh_cutoff) if refresh_cutoff is not None else None
    if cutoff_iso is not None:
        cutoff_dt = _parse_ts(cutoff_iso)
        if norm["publishedDt"] > cutoff_dt:
            future_by = (norm["publishedDt"] - cutoff_dt).total_seconds()
            rejection_id = _record_rejection(
                db, norm, cutoff_iso, "future_report_edition", future_by,
                detail="publishedAt exceeds the explicit refresh cutoff")
            if future_policy == "raise":
                raise FutureReportError(
                    "Injury report is newer than the refresh cutoff",
                    published_at=norm["publishedAt"], refresh_cutoff=cutoff_iso,
                    future_by_seconds=future_by, rejection_id=rejection_id)
            return {
                "accepted": False, "status": "rejected_future",
                "reason": "future_report_edition", "future": True,
                "rejectionId": rejection_id, "editionId": norm["editionId"],
                "incomingEditionId": norm["editionId"],
                "publishedAt": norm["publishedAt"],
                "observedAt": norm["observedAt"],
                "contentSha256": norm["contentSha256"],
                "conflict": False, "observationAdded": False,
                "clearingRowsAdded": 0,
                "disposition": "future_rejected",
                "persistenceStatus": "rejected_future",
                "failureClass": "future_report_edition",
                "retryable": True,
                "retryableWhen": "after_refresh_cutoff",
                "requiresNewerVerifiedCorrection": False,
                "durableEditionStored": False,
                "canonicalEditionId": None,
                "source": norm["source"],
                "sourceEditionId": norm["sourceEditionId"],
            }
    existing_same = _rows(
        db, "SELECT * FROM injury_report_editions WHERE edition_id=?",
        (norm["editionId"],))
    if existing_same:
        observation_added = _insert_observation(db, norm)
        return {
            "accepted": False, "status": "duplicate", "duplicate": True,
            "editionId": norm["editionId"],
            "incomingEditionId": norm["editionId"],
            "publishedAt": norm["publishedAt"],
            "observedAt": norm["observedAt"],
            "contentSha256": norm["contentSha256"],
            "conflict": False, "observationAdded": observation_added,
            "clearingRowsAdded": 0,
            "disposition": "duplicate",
            "persistenceStatus": "duplicate",
            "failureClass": None,
            "retryable": False,
            "retryableWhen": None,
            "requiresNewerVerifiedCorrection": False,
            "durableEditionStored": True,
            "canonicalEditionId": norm["editionId"],
            "source": norm["source"],
            "sourceEditionId": norm["sourceEditionId"],
        }
    same_time = _rows(
        db,
        """SELECT * FROM injury_report_editions
           WHERE published_at=? AND edition_id<>? ORDER BY edition_id""",
        (norm["publishedAt"], norm["editionId"]))
    if same_time:
        existing = same_time[0]
        existing_content = _edition_row_to_content(existing)
        if (norm["source"] == "NBA_INJURY_REPORT_ARCHIVE" and
                _status_compatible(existing_content, norm["content"])):
            observation_added = _insert_observation(
                db, norm, edition_id=existing["edition_id"],
                content_sha=existing["content_sha256"])
            return {
                "accepted": False, "status": "duplicate_compatible_archive",
                "duplicate": True, "compatibleArchiveObservation": True,
                "editionId": existing["edition_id"],
                "incomingEditionId": norm["editionId"],
                "publishedAt": norm["publishedAt"],
                "observedAt": norm["observedAt"],
                "contentSha256": existing["content_sha256"],
                "conflict": False, "observationAdded": observation_added,
                "clearingRowsAdded": 0,
                "disposition": "duplicate",
                "persistenceStatus": "duplicate_compatible_archive",
                "failureClass": None,
                "retryable": False,
                "retryableWhen": None,
                "requiresNewerVerifiedCorrection": False,
                "durableEditionStored": True,
                "canonicalEditionId": existing["edition_id"],
                "source": norm["source"],
                "sourceEditionId": norm["sourceEditionId"],
            }
        existing_obs = _rows(
            db,
            """SELECT MIN(observed_at) AS observed_at
               FROM injury_report_edition_observations WHERE edition_id=?""",
            (existing["edition_id"],))
        existing_observed = (existing_obs[0]["observed_at"]
                             if existing_obs and existing_obs[0]["observed_at"]
                             else existing["observed_at"])
        resolution = {
            "raise": "rejected_same_publication_instant_conflict",
            "record_and_keep": "recorded_conflict_kept_existing",
            "record_and_append": "recorded_conflict_appended_ambiguous",
        }[on_conflict]
        cursor = db.execute(
            """INSERT OR IGNORE INTO injury_report_edition_conflicts
               (published_at, existing_edition_id, incoming_edition_id,
                existing_sha256, incoming_sha256, existing_source,
                incoming_source, existing_observed_at, incoming_observed_at,
                existing_content, incoming_content, resolution, detail,
                recorded_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (norm["publishedAt"], existing["edition_id"], norm["editionId"],
             existing["content_sha256"], norm["contentSha256"],
             existing["source"], norm["source"], existing_observed,
             norm["observedAt"], existing["content"], _pack(norm["content"]),
             resolution,
             f"differing content at publication instant; policy={on_conflict}",
             norm["recordedAt"]))
        conflict_added = cursor.rowcount > 0
        conflicts = _rows(
            db,
            """SELECT conflict_id FROM injury_report_edition_conflicts
               WHERE existing_edition_id=? AND incoming_edition_id=?""",
            (existing["edition_id"], norm["editionId"]))
        conflict_id = conflicts[0]["conflict_id"] if conflicts else None
        if on_conflict == "raise":
            raise ReportEditionConflictError(
                "Differing injury report editions claim the same publication instant",
                published_at=norm["publishedAt"],
                existing_edition_id=existing["edition_id"],
                incoming_edition_id=norm["editionId"],
                existing_sha256=existing["content_sha256"],
                incoming_sha256=norm["contentSha256"],
                conflict_id=conflict_id)
        if on_conflict == "record_and_keep":
            return {
                "accepted": False, "status": "conflict_kept_existing",
                "editionId": existing["edition_id"],
                "existingEditionId": existing["edition_id"],
                "incomingEditionId": norm["editionId"],
                "publishedAt": norm["publishedAt"],
                "observedAt": norm["observedAt"],
                "contentSha256": existing["content_sha256"],
                "incomingContentSha256": norm["contentSha256"],
                "conflict": True, "conflictRecorded": conflict_added,
                "conflictId": conflict_id, "observationAdded": False,
                "clearingRowsAdded": 0,
                "disposition": "conflict",
                "persistenceStatus": "conflict_kept_existing",
                "failureClass": "same_publication_conflict",
                "retryable": False,
                "retryableWhen": None,
                "requiresNewerVerifiedCorrection": True,
                "durableEditionStored": True,
                "canonicalEditionId": existing["edition_id"],
                "source": norm["source"],
                "sourceEditionId": norm["sourceEditionId"],
            }
    # New edition path (or record_and_append after a conflict).
    db.execute("SAVEPOINT a14b_ingest")
    try:
        db.execute(
            """INSERT INTO injury_report_editions
               (edition_id, schema_version, parser_version, source,
                source_edition_id, published_at, published_text, observed_at,
                observed_at_source, content_sha256, payload_sha256, report_date,
                report_dates, game_count, team_slot_count, submitted_count,
                not_yet_submitted_count, missing_count, conflict_slot_count,
                unknown_slot_count, matched_status_count, unmatched_status_count,
                source_files, anomalies, gaps, content, imported_at,
                recorded_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (norm["editionId"], norm["schemaVersion"], norm["parserVersion"],
             norm["source"], norm["sourceEditionId"], norm["publishedAt"],
             norm["publishedText"], norm["observedAt"],
             norm["observedAtSource"], norm["contentSha256"],
             norm["payloadSha256"], norm["reportDate"],
             json.dumps(norm["reportDates"], separators=(",", ":")),
             norm["gameCount"], norm["slotCounts"]["total"],
             norm["slotCounts"]["submitted"],
             norm["slotCounts"]["not_yet_submitted"],
             norm["slotCounts"]["missing"], norm["slotCounts"]["conflict"],
             norm["slotCounts"]["unknown"], norm["matchedStatusCount"],
             norm["unmatchedStatusCount"],
             json.dumps(norm["sourceFiles"] or {}, sort_keys=True,
                        separators=(",", ":")),
             json.dumps(norm["anomalies"], sort_keys=True, separators=(",", ":")),
             json.dumps(norm["gaps"], sort_keys=True, separators=(",", ":")),
             _pack(norm["content"]), norm["recordedAt"], norm["recordedAt"]))
        for game in norm["games"]:
            db.execute(
                """INSERT OR IGNORE INTO injury_report_edition_games
                   (edition_id, game_id, date, matchup, home, away, tipoff)
                   VALUES (?,?,?,?,?,?,?)""",
                (norm["editionId"], game["gameId"], game.get("date"),
                 game.get("matchup"), game.get("home"), game.get("away"),
                 game.get("tipoff")))
            for slot in game["slots"]:
                db.execute(
                    """INSERT OR IGNORE INTO injury_report_team_submissions
                       (edition_id, game_id, team, opponent, status,
                        explicit_not_yet_submitted, status_row_seen,
                        team_named_in_report, published_at, observed_at,
                        source, source_edition_id)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (norm["editionId"], game["gameId"], slot["team"],
                     slot.get("opponent"), slot["status"],
                     _bool_int(slot.get("explicitNotYetSubmitted")),
                     _bool_int(slot.get("statusRowSeen")),
                     _bool_int(slot.get("teamNamedInReport")),
                     norm["publishedAt"], norm["observedAt"], norm["source"],
                     norm["sourceEditionId"]))
        for item in norm["statuses"]:
            db.execute(
                """INSERT OR IGNORE INTO injury_report_player_statuses
                   (edition_id, game_id, player_id, team, raw_player,
                    raw_status, normalized_status, detail, status_source,
                    published_at, observed_at, source, source_edition_id,
                    match_status, line_number)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (norm["editionId"], item["gameId"], item["playerId"],
                 item.get("team"), item.get("rawPlayer"), item["rawStatus"],
                 item["normalizedStatus"], item.get("detail"),
                 item.get("statusSource"), norm["publishedAt"],
                 norm["observedAt"], norm["source"], norm["sourceEditionId"],
                 "matched", item.get("lineNumber")))
        for row_index, item in enumerate(norm["unmatchedStatuses"], start=1):
            db.execute(
                """INSERT OR IGNORE INTO injury_report_unmatched_statuses
                   (edition_id, row_index, game_id, team, raw_player,
                    raw_status, detail, match_status, matched_player_ids,
                    line_number, published_at, observed_at, source,
                    source_edition_id)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (norm["editionId"], row_index, item.get("gameId"),
                 item.get("team"), item.get("rawPlayer"), item["rawStatus"],
                 item.get("detail"), item.get("matchStatus"),
                 json.dumps(item.get("matchedPlayerIds") or []),
                 item.get("lineNumber"), norm["publishedAt"],
                 norm["observedAt"], norm["source"], norm["sourceEditionId"]))
        observation_added = _insert_observation(db, norm)
        added_clears = _derive_and_store_clears(db, recorded_at=norm["recordedAt"])
        db.execute("RELEASE SAVEPOINT a14b_ingest")
    except Exception:
        try:
            db.execute("ROLLBACK TO SAVEPOINT a14b_ingest")
            db.execute("RELEASE SAVEPOINT a14b_ingest")
        except sqlite3.Error:
            pass
        raise
    return {
        "accepted": True, "status": "created", "editionId": norm["editionId"],
        "incomingEditionId": norm["editionId"],
        "publishedAt": norm["publishedAt"], "observedAt": norm["observedAt"],
        "contentSha256": norm["contentSha256"],
        "semanticSha256": norm["contentSha256"],
        "source": norm["source"],
        "sourceEditionId": norm["sourceEditionId"],
        "conflict": bool(same_time), "conflictRecorded": bool(same_time),
        "observationAdded": observation_added,
        "clearingRowsAdded": added_clears,
        "disposition": ("conflict" if same_time else "accepted"),
        "persistenceStatus": ("conflict_appended_ambiguous" if same_time
                              else "stored"),
        "failureClass": ("same_publication_conflict" if same_time else None),
        "retryable": False,
        "retryableWhen": None,
        "requiresNewerVerifiedCorrection": bool(same_time),
        "durableEditionStored": True,
        "canonicalEditionId": norm["editionId"],
        "edition": {
            "editionId": norm["editionId"],
            "publishedAt": norm["publishedAt"],
            "observedAt": norm["observedAt"],
            "source": norm["source"],
            "sourceEditionId": norm["sourceEditionId"],
            "reportDate": norm["reportDate"],
            "reportDates": norm["reportDates"],
            "gameCount": norm["gameCount"],
            "matchedStatusCount": norm["matchedStatusCount"],
            "unmatchedStatusCount": norm["unmatchedStatusCount"],
            "slotCounts": norm["slotCounts"],
        },
    }


_DISPOSITION_BY_STATUS = {
    "created": "conflict",
    "duplicate": "duplicate",
    "duplicate_compatible_archive": "duplicate",
    "conflict_kept_existing": "conflict",
    "rejected_future": "future_rejected",
}


def summarize_ingest_result(result):
    """Normalize an ``ingest_edition`` result into the B08 outcome contract.

    Preserves the original ingest fields while returning a stable dict for
    refresh diagnostics: disposition, persistence/conflict class, retryability,
    canonical/durable edition identity and whether historical evidence exists.
    """
    result = dict(result) if isinstance(result, dict) else {}
    raw_status = result.get("status")
    disposition = result.get("disposition")
    if disposition not in HISTORY_DISPOSITIONS:
        if raw_status in _DISPOSITION_BY_STATUS:
            disposition = _DISPOSITION_BY_STATUS[raw_status]
            if raw_status == "created" and not result.get("conflict"):
                disposition = "accepted"
        else:
            disposition = result.get("disposition")
            if disposition not in HISTORY_DISPOSITIONS:
                disposition = "explicit_error"
    if disposition in ("accepted", "duplicate", "conflict"):
        canonical_default = result.get("editionId")
    else:
        canonical_default = None
    canonical_id = (result.get("canonicalEditionId")
                    if "canonicalEditionId" in result else canonical_default)
    if disposition == "conflict" and result.get("existingEditionId"):
        canonical_id = result.get("existingEditionId")
    if disposition == "future_rejected":
        canonical_id = None
    incoming_id = result.get("incomingEditionId")
    if incoming_id is None:
        incoming_id = (result.get("incomingEditionId")
                       if "incomingEditionId" in result else None)
    if incoming_id is None and disposition in ("accepted", "duplicate",
                                               "future_rejected"):
        incoming_id = result.get("editionId")
    if "durableEditionStored" in result:
        durable = bool(result.get("durableEditionStored"))
    else:
        durable = (disposition in ("accepted", "duplicate", "conflict")
                   and canonical_id is not None)
    failure_default = {
        "conflict": "same_publication_conflict",
        "future_rejected": "future_report_edition",
        "unavailable": "history_unavailable",
        "transient_failure": "persistence_failure",
        "explicit_error": "invalid_report_edition",
    }.get(disposition)
    retryable_default = disposition in ("transient_failure",
                                        "future_rejected")
    retryable_when = result.get("retryableWhen")
    if retryable_when is None and disposition == "future_rejected":
        retryable_when = "after_refresh_cutoff"
    persistence_default = {
        "accepted": "stored",
        "duplicate": "duplicate",
        "conflict": "conflict_kept_existing",
        "future_rejected": "rejected_future",
        "unavailable": "unavailable",
        "transient_failure": "failed",
        "explicit_error": "failed",
    }.get(disposition, "failed")
    return {
        "disposition": disposition,
        "ingestStatus": raw_status,
        "persistenceStatus": (result.get("persistenceStatus")
                              or persistence_default),
        "failureClass": (result.get("failureClass")
                         if "failureClass" in result else failure_default),
        "retryable": (bool(result.get("retryable"))
                      if "retryable" in result else retryable_default),
        "retryableWhen": retryable_when,
        "requiresNewerVerifiedCorrection": bool(
            result.get("requiresNewerVerifiedCorrection",
                       disposition in ("conflict",))),
        "accepted": bool(result.get("accepted")),
        "durableEditionStored": durable,
        "canonicalEditionId": canonical_id,
        "incomingEditionId": incoming_id,
        "publishedAt": result.get("publishedAt"),
        "observedAt": result.get("observedAt"),
        "conflict": bool(result.get("conflict")),
        "conflictRecorded": bool(result.get("conflictRecorded")),
        "conflictId": result.get("conflictId"),
        "rejectionId": result.get("rejectionId"),
        "future": bool(result.get("future")) or disposition == "future_rejected",
        "duplicate": bool(result.get("duplicate")) or disposition == "duplicate",
        "observationAdded": bool(result.get("observationAdded")),
        "clearingRowsAdded": int(result.get("clearingRowsAdded") or 0),
        "contentSha256": result.get("contentSha256"),
        "incomingContentSha256": result.get("incomingContentSha256"),
        "error": result.get("error"),
        "errorType": result.get("errorType"),
        "source": result.get("source"),
        "sourceEditionId": result.get("sourceEditionId"),
    }


def summarize_ingest_exception(error):
    """Classify a durable-ingestion exception into the B08 outcome contract."""
    error_type = type(error).__name__
    base = {
        "disposition": "explicit_error",
        "ingestStatus": "error",
        "persistenceStatus": "failed",
        "failureClass": "unexpected_persistence_error",
        "retryable": False,
        "retryableWhen": None,
        "requiresNewerVerifiedCorrection": False,
        "accepted": False,
        "durableEditionStored": False,
        "canonicalEditionId": None,
        "incomingEditionId": getattr(error, "incoming_edition_id", None),
        "publishedAt": getattr(error, "published_at", None),
        "observedAt": None,
        "conflict": False,
        "conflictRecorded": False,
        "conflictId": getattr(error, "conflict_id", None),
        "rejectionId": getattr(error, "rejection_id", None),
        "future": False,
        "duplicate": False,
        "observationAdded": False,
        "clearingRowsAdded": 0,
        "contentSha256": getattr(error, "existing_sha256", None),
        "incomingContentSha256": getattr(error, "incoming_sha256", None),
        "error": str(error),
        "errorType": error_type,
        "source": None,
        "sourceEditionId": None,
    }
    if isinstance(error, ReportEditionConflictError):
        base.update({
            "disposition": "conflict",
            "persistenceStatus": "conflict_rejected",
            "failureClass": "same_publication_conflict",
            "retryable": False,
            "retryableWhen": None,
            "requiresNewerVerifiedCorrection": True,
            "durableEditionStored": bool(error.existing_edition_id),
            "canonicalEditionId": error.existing_edition_id,
            "incomingEditionId": error.incoming_edition_id,
            "conflict": True,
            "conflictRecorded": bool(error.conflict_id),
            "conflictId": error.conflict_id,
            "contentSha256": error.existing_sha256,
            "incomingContentSha256": error.incoming_sha256,
        })
        return base
    if isinstance(error, FutureReportError):
        base.update({
            "disposition": "future_rejected",
            "persistenceStatus": "rejected_future",
            "failureClass": "future_report_edition",
            "retryable": True,
            "retryableWhen": "after_refresh_cutoff",
            "future": True,
            "rejectionId": error.rejection_id,
        })
        return base
    if isinstance(error, sqlite3.OperationalError):
        detail = str(error).casefold()
        if "no such table" in detail or "no such column" in detail:
            base.update({
                "disposition": "unavailable",
                "persistenceStatus": "unavailable",
                "failureClass": "history_schema_unavailable",
                "retryable": False,
                "error": str(error),
                "errorType": error_type,
            })
            return base
        base.update({
            "disposition": "transient_failure",
            "failureClass": "storage_error",
            "retryable": True,
        })
        return base
    if isinstance(error, sqlite3.Error):
        base.update({
            "disposition": "transient_failure",
            "failureClass": "storage_error",
            "retryable": True,
        })
        return base
    if isinstance(error, OSError):
        base.update({
            "disposition": "transient_failure",
            "failureClass": "storage_io_error",
            "retryable": True,
        })
        return base
    if isinstance(error, RuntimeError):
        base.update({
            "disposition": "transient_failure",
            "failureClass": "persistence_failure",
            "retryable": True,
        })
        return base
    if isinstance(error, (ValueError, TypeError, KeyError,
                          InjuryReportHistoryError)):
        base.update({
            "disposition": "explicit_error",
            "failureClass": "invalid_report_edition",
            "retryable": False,
        })
        return base
    return base


def edition_identity(edition, *, source=None, observed_at=None,
                     observed_at_source=None, source_edition_id=None,
                     source_files=None, source_payload_key=None,
                     player_teams=None):
    """Preview canonical identity for an edition payload without persisting."""
    norm = _normalize_edition(
        edition, source=source, observed_at=observed_at,
        observed_at_source=observed_at_source,
        source_edition_id=source_edition_id, source_files=source_files,
        source_payload_key=source_payload_key, player_teams=player_teams)
    return {
        "editionId": norm["editionId"],
        "publishedAt": norm["publishedAt"],
        "observedAt": norm["observedAt"],
        "contentSha256": norm["contentSha256"],
        "source": norm["source"],
        "sourceEditionId": norm["sourceEditionId"],
    }


def live_report_view(db, edition_id):
    """Return the canonical live status/submission view of a stored edition.

    Only accepted stored editions are returned.  A live refresh can therefore
    rebuild its latest-status/slots view from exactly the edition that durable
    history accepted (for example after a same-publication conflict kept the
    existing edition) instead of using rejected incoming content.
    """
    if not edition_id:
        return None
    rows = _rows(db, "SELECT * FROM injury_report_editions WHERE edition_id=?",
                 (str(edition_id),))
    if not rows:
        return None
    row = rows[0]
    content = _edition_row_to_content(row)
    statuses = []
    for item in content.get("statuses") or ():
        if not isinstance(item, dict):
            continue
        game_id = _text_or_none(item.get("gameId") or item.get("game_id"))
        player_id = _text_or_none(item.get("playerId") or item.get("player_id"))
        if not game_id or not player_id:
            continue
        raw_status = item.get("rawStatus")
        if raw_status is None:
            raw_status = item.get("normalizedStatus")
        entry = {
            "gameId": game_id,
            "playerId": player_id,
            "status": raw_status,
            "rawStatus": item.get("rawStatus"),
            "normalizedStatus": item.get("normalizedStatus"),
            "team": _text_or_none(item.get("team")),
            "rawPlayer": item.get("rawPlayer"),
            "detail": item.get("detail"),
            "statusSource": (item.get("statusSource")
                             or row.get("source") or "NBA_INJURY_REPORT"),
            "statusPublishedAt": row["published_at"],
        }
        if item.get("ambiguous"):
            entry["status"] = None
            entry["ambiguous"] = True
            entry["intraEditionConflict"] = bool(
                item.get("intraEditionConflict"))
            entry["ambiguousStatuses"] = [
                dict(candidate) for candidate in
                (item.get("ambiguousStatuses") or [])
                if isinstance(candidate, dict)]
        statuses.append(entry)
    submitted_pairs = set()
    for game in content.get("games") or ():
        if not isinstance(game, dict):
            continue
        game_id = _text_or_none(game.get("gameId") or game.get("game_id"))
        if not game_id:
            continue
        for slot in game.get("slots") or ():
            if not isinstance(slot, dict):
                continue
            team = _text_or_none(slot.get("team"))
            if team and _normalize_slot_status(slot.get("status")) == "submitted":
                submitted_pairs.add((game_id, team))
    return {
        "editionId": row["edition_id"],
        "source": row.get("source"),
        "publishedAt": row["published_at"],
        "observedAt": row["observed_at"],
        "contentSha256": row.get("content_sha256"),
        "statuses": sorted(statuses, key=lambda item: (
            item["gameId"], item["playerId"])),
        "submittedPairs": [list(pair) for pair in sorted(submitted_pairs)],
        "clearingEligibleSubmissionPairs": [
            list(pair) for pair in sorted(submitted_pairs)],
        "unmatchedStatuses": [dict(item) for item in
                              (content.get("unmatchedStatuses") or [])
                              if isinstance(item, dict)],
        "anomalies": [dict(item) for item in
                      (content.get("anomalies") or [])
                      if isinstance(item, dict)],
        "games": [dict(item) for item in (content.get("games") or [])
                  if isinstance(item, dict)],
    }


def edition_history_summary(db, *, as_of=None):
    """Compact durable-edition counts and latest fallback revision identity."""
    origin_dt = _parse_ts(as_of, "as_of") if as_of is not None else None
    try:
        editions = _load_all_editions(db)
    except Exception:
        editions = []
    visible = []
    for edition in editions:
        if origin_dt is not None:
            if edition["published_dt"] > origin_dt:
                continue
            if edition.get("observed_dt") is not None and \
                    edition["observed_dt"] > origin_dt:
                continue
        visible.append(edition)
    latest = None
    if visible:
        ordered = sorted(visible, key=lambda item: (
            item["published_dt"], item["edition_id"]))
        chosen = ordered[-1]
        latest = {
            "editionId": chosen["edition_id"],
            "source": chosen.get("source"),
            "publishedAt": chosen["published_at"],
            "observedAt": chosen.get("observed_at"),
            "observedAtSource": chosen.get("observed_at_source"),
            "contentSha256": chosen.get("content_sha256"),
            "reportDate": chosen.get("report_date"),
        }
    return {
        "editionsKnown": len(editions),
        "editionsAvailableAtOrigin": len(visible),
        "latest": latest,
    }


# ---------------------------------------------------------------------------
# Legacy input rows (explicit provenance, never edition/clearing evidence)

def _legacy_inventory(db):
    try:
        rows = list(db.execute("SELECT name, body FROM inputs"))
    except sqlite3.OperationalError:
        return 0, []
    count = 0
    keys = []
    for name, body in rows:
        name = str(name)
        if name == "future_injuries":
            try:
                payload = _unpack(body)
                if isinstance(payload, list):
                    count += len(payload)
                    keys.append(name)
            except Exception:
                keys.append(name)
        elif name == "injuries" or name.startswith("injuries:") or \
                name.startswith("injury_reports:"):
            try:
                payload = _unpack(body)
                if isinstance(payload, list):
                    count += len(payload)
                elif isinstance(payload, dict) and isinstance(payload.get("rows"), list):
                    count += len(payload["rows"])
                keys.append(name)
            except Exception:
                keys.append(name)
    return count, sorted(keys)


def _legacy_rows(db):
    """Yield legacy row triples/dicts from known pre-edition input keys."""
    try:
        stored = list(db.execute("SELECT name, body FROM inputs ORDER BY name"))
    except sqlite3.OperationalError:
        return []
    output = []
    for name, body in stored:
        name = str(name)
        if name == "future_injuries":
            try:
                payload = _unpack(body)
            except Exception:
                continue
            if not isinstance(payload, list):
                continue
            for entry in payload:
                if isinstance(entry, (list, tuple)) and len(entry) >= 3 and \
                        isinstance(entry[2], dict):
                    output.append({
                        "inputKey": name, "gameId": str(entry[0]),
                        "playerId": str(entry[1]), "injury": dict(entry[2]),
                    })
        elif name == "injuries" or name.startswith("injuries:") or \
                name.startswith("injury_reports:"):
            try:
                payload = _unpack(body)
            except Exception:
                continue
            rows = payload if isinstance(payload, list) else (
                payload.get("rows") if isinstance(payload, dict) else None)
            if not isinstance(rows, list):
                continue
            for entry in rows:
                if isinstance(entry, (list, tuple)) and len(entry) >= 3 and \
                        isinstance(entry[2], dict):
                    output.append({
                        "inputKey": name, "gameId": str(entry[0]),
                        "playerId": str(entry[1]), "injury": dict(entry[2]),
                    })
                elif isinstance(entry, dict):
                    game = entry.get("gameId") or entry.get("game") or entry.get("game_id")
                    player = entry.get("playerId") or entry.get("player") or entry.get("player_id")
                    if game is not None and player is not None:
                        output.append({
                            "inputKey": name, "gameId": str(game),
                            "playerId": str(player), "injury": dict(entry),
                        })
    return output


# ---------------------------------------------------------------------------
# As-of readers

def _load_all_editions(db):
    rows = _rows(db, "SELECT * FROM injury_report_editions ORDER BY published_at, edition_id")
    observations = _rows(
        db,
        """SELECT edition_id, source, source_edition_id, observed_at,
                  observed_at_source, source_payload_key
           FROM injury_report_edition_observations ORDER BY observation_id""")
    obs_by_edition = defaultdict(list)
    for item in observations:
        try:
            item["observedDt"] = _parse_ts(item["observed_at"])
        except ValueError:
            continue
        obs_by_edition[item["edition_id"]].append(item)
    editions = []
    for row in rows:
        try:
            published_dt = _parse_ts(row["published_at"])
        except ValueError:
            continue
        observations_for = sorted(
            obs_by_edition.get(row["edition_id"], []),
            key=lambda item: item["observedDt"])
        if observations_for:
            effective = observations_for[0]["observedDt"].isoformat()
            effective_source = observations_for[0].get("observed_at_source")
            observation_count = len(observations_for)
        else:
            try:
                effective = _parse_ts(row["observed_at"]).isoformat()
            except ValueError:
                effective = row["observed_at"]
            effective_source = row.get("observed_at_source")
            observation_count = 0
        content = _edition_row_to_content(row)
        editions.append({
            "edition_id": row["edition_id"],
            "schema_version": row.get("schema_version"),
            "parser_version": row.get("parser_version"),
            "source": row.get("source"),
            "source_edition_id": row.get("source_edition_id") or "",
            "published_at": row["published_at"],
            "published_dt": published_dt,
            "observed_at": effective,
            "observed_dt": _parse_ts(effective),
            "observed_at_source": effective_source,
            "observation_count": observation_count,
            "report_date": row.get("report_date"),
            "report_dates": json.loads(row.get("report_dates") or "[]"),
            "content_sha256": row.get("content_sha256"),
            "payload_sha256": row.get("payload_sha256"),
            "source_files": json.loads(row.get("source_files") or "{}"),
            "anomalies": json.loads(row.get("anomalies") or "[]"),
            "gaps": json.loads(row.get("gaps") or "{}"),
            "content": content,
            "from_conflict": False,
            "conflict_id": None,
            "slotCounts": {
                "submitted": row.get("submitted_count", 0),
                "notYetSubmitted": row.get("not_yet_submitted_count", 0),
                "missing": row.get("missing_count", 0),
                "conflict": row.get("conflict_slot_count", 0),
                "unknown": row.get("unknown_slot_count", 0),
                "total": row.get("team_slot_count", 0),
            },
        })
    return editions


def _load_origin_editions(db, origin_dt, availability="strict"):
    if availability not in AVAILABILITY_BASES:
        raise ValueError(f"unknown availability basis: {availability}")
    all_editions = _load_all_editions(db)
    available = []
    excluded_future_published = 0
    excluded_observed_after = 0
    excluded_future_rows = 0
    excluded_observed_rows = 0
    conflict_rows = _rows(
        db,
        "SELECT * FROM injury_report_edition_conflicts ORDER BY conflict_id")
    conflicts_known = 0
    for edition in all_editions:
        row_count = len(edition["content"].get("statuses") or [])
        if edition["published_dt"] > origin_dt:
            excluded_future_published += 1
            excluded_future_rows += row_count
            continue
        if availability == "strict" and edition["observed_dt"] > origin_dt:
            excluded_observed_after += 1
            excluded_observed_rows += row_count
            continue
        available.append(edition)
    available_ids = {item["edition_id"] for item in available}
    stored_ids = {item["edition_id"] for item in all_editions}
    virtual = []
    for conflict in conflict_rows:
        try:
            published_dt = _parse_ts(conflict["published_at"])
        except ValueError:
            continue
        if published_dt > origin_dt:
            continue
        incoming_observed_raw = conflict.get("incoming_observed_at")
        if availability == "strict":
            if incoming_observed_raw is None:
                continue
            try:
                incoming_observed_dt = _parse_ts(incoming_observed_raw)
            except ValueError:
                continue
            if incoming_observed_dt > origin_dt:
                continue
        else:
            try:
                incoming_observed_dt = _parse_ts(incoming_observed_raw)
            except (ValueError, TypeError):
                incoming_observed_dt = None
        incoming_id = conflict["incoming_edition_id"]
        if incoming_id in stored_ids or incoming_id in available_ids:
            conflicts_known += 1
            continue
        try:
            content = _unpack(conflict["incoming_content"])
        except Exception:
            continue
        if not isinstance(content, dict):
            continue
        source = content.get("source") or conflict.get("incoming_source") or "UNKNOWN"
        virtual.append({
            "edition_id": incoming_id,
            "schema_version": content.get("schemaVersion"),
            "parser_version": content.get("parserVersion"),
            "source": source,
            "source_edition_id": str(content.get("sourceEditionId") or ""),
            "published_at": conflict["published_at"],
            "published_dt": published_dt,
            "observed_at": (incoming_observed_dt.isoformat()
                            if incoming_observed_dt is not None else None),
            "observed_dt": incoming_observed_dt,
            "observed_at_source": "conflict_incoming_observation",
            "observation_count": 0,
            "report_date": content.get("reportDate"),
            "report_dates": content.get("reportDates") or [],
            "content_sha256": conflict["incoming_sha256"],
            "payload_sha256": None,
            "source_files": content.get("sourceFiles") or {},
            "anomalies": content.get("anomalies") or [],
            "gaps": content.get("gaps") or {},
            "content": content,
            "from_conflict": True,
            "conflict_id": conflict["conflict_id"],
            "slotCounts": {},
        })
        available.append(virtual[-1])
        conflicts_known += 1
    available.sort(key=lambda item: (item["published_dt"], item["edition_id"]))
    return {
        "editions": available,
        "excludedFuturePublished": excluded_future_published,
        "excludedObservedAfterOrigin": excluded_observed_after,
        "excludedFutureRows": excluded_future_rows,
        "excludedObservedRows": excluded_observed_rows,
        "conflictsKnown": conflicts_known,
    }


def _edition_maps(edition):
    slots = {}
    for game in edition["content"].get("games") or ():
        if not isinstance(game, dict):
            continue
        game_id = str(game.get("gameId") or game.get("game_id") or "")
        for slot in game.get("slots") or ():
            if not isinstance(slot, dict):
                continue
            team = _text_or_none(slot.get("team"))
            if game_id and team:
                item = {
                    "gameId": game_id, "team": team,
                    "opponent": _text_or_none(slot.get("opponent")),
                    "status": _normalize_slot_status(slot.get("status")),
                    "explicitNotYetSubmitted": bool(
                        slot.get("explicitNotYetSubmitted")),
                    "statusRowSeen": bool(slot.get("statusRowSeen")),
                    "teamNamedInReport": bool(slot.get("teamNamedInReport")),
                }
                if slot.get("ambiguousSlotStatuses"):
                    item["ambiguousSlotStatuses"] = [
                        _normalize_slot_status(value) for value in
                        slot.get("ambiguousSlotStatuses") or []]
                slots[(game_id, team)] = item
    listings = {}
    for item in edition["content"].get("statuses") or ():
        if not isinstance(item, dict):
            continue
        game_id = _text_or_none(item.get("gameId") or item.get("game_id"))
        player_id = _text_or_none(item.get("playerId") or item.get("player_id"))
        if not game_id or not player_id:
            continue
        if item.get("ambiguous"):
            listings[(game_id, player_id)] = {
                "gameId": game_id, "playerId": player_id,
                "team": _text_or_none(item.get("team")),
                "rawPlayer": None,
                "rawStatus": "",
                "normalizedStatus": "",
                "detail": None,
                "statusSource": (item.get("statusSource") or
                                 AMBIGUOUS_INTRA_EDITION_CONFLICTING_REPORTS),
                "ambiguous": True,
                "intraEditionConflict": bool(
                    item.get("intraEditionConflict")),
                "ambiguousStatuses": [
                    {
                        "rawStatus": candidate.get("rawStatus"),
                        "normalizedStatus": (candidate.get("normalizedStatus")
                                             or ""),
                        "team": candidate.get("team"),
                        "detail": candidate.get("detail"),
                        "rawPlayer": candidate.get("rawPlayer"),
                        "statusSource": candidate.get("statusSource"),
                    }
                    for candidate in (item.get("ambiguousStatuses") or [])
                    if isinstance(candidate, dict)],
            }
            continue
        raw_status, normalized = _normalize_status(
            item.get("rawStatus", item.get("status")))
        listings[(game_id, player_id)] = {
            "gameId": game_id, "playerId": player_id,
            "team": _text_or_none(item.get("team")),
            "rawPlayer": item.get("rawPlayer"),
            "rawStatus": raw_status,
            "normalizedStatus": normalized or item.get("normalizedStatus") or "",
            "detail": item.get("detail"),
            "statusSource": item.get("statusSource") or "NBA_INJURY_REPORT",
        }
    return slots, listings


def _selected_availability(edition, availability="strict"):
    """Earliest origin time when every required edition observation is known.

    Strict origin eligibility requires both publication and the earliest
    recorded observation at or before the origin; the selected availability is
    the maximum of those required timestamps.  ``published_only`` intentionally
    ignores observation timing for eligibility, so only publication is
    required.  Legacy rows without a durable edition have no observation and
    return ``None``.
    """
    if not edition:
        return None
    published = edition.get("published_dt") or edition.get("published_at")
    if published is None:
        return None
    try:
        published_dt = _parse_ts(published, "publishedAt")
    except ValueError:
        return None
    if availability == "strict":
        observed = edition.get("observed_dt") or edition.get("observed_at")
        if observed in (None, ""):
            return None
        try:
            observed_dt = _parse_ts(observed, "observedAt")
        except ValueError:
            return None
        return max(published_dt, observed_dt).isoformat()
    return published_dt.isoformat()


def _resolve_statuses(editions, availability="strict"):
    edition_data = []
    for edition in editions:
        slots, listings = _edition_maps(edition)
        edition_data.append((edition, slots, listings))
    groups = []
    for edition, slots, listings in sorted(
            edition_data, key=lambda item: (item[0]["published_dt"],
                                            item[0]["edition_id"])):
        if not groups or groups[-1][0] != edition["published_dt"]:
            groups.append((edition["published_dt"], []))
        groups[-1][1].append((edition, slots, listings))
    all_keys = set()
    for _, _, listings in edition_data:
        all_keys.update(listings)
    blocked_clearances = defaultdict(list)
    results = []
    for key in sorted(all_keys):
        game_id, player_id = key
        last_listing = None
        latest_event = None
        for published_dt, group in groups:
            events = []
            for edition, slots, listings in group:
                row = listings.get(key)
                if row is not None:
                    if row.get("ambiguous"):
                        events.append({
                            "kind": "ambiguous", "edition": edition,
                            "row": row, "status": None,
                        })
                    else:
                        events.append({
                            "kind": "listing", "edition": edition,
                            "row": row, "status": row["normalizedStatus"],
                        })
                    continue
                if last_listing is not None:
                    prior_edition, prior_row = last_listing
                    team = prior_row.get("team")
                    if team:
                        slot = slots.get((game_id, team))
                        if slot and slot["status"] == "submitted":
                            blocked, evidence = clearance_blocked(
                                edition.get("content") or {}, game_id, team,
                                player_id,
                                prior_raw_player=prior_row.get("rawPlayer"),
                                prior_detail=prior_row.get("detail"))
                            if blocked:
                                blocked_clearances[key].append({
                                    "editionId": edition["edition_id"],
                                    "publishedAt": edition["published_at"],
                                    "team": team,
                                    "reason": "unresolved_continuing_listing",
                                    "unresolvedListings": evidence,
                                })
                            else:
                                events.append({
                                    "kind": "clear", "edition": edition,
                                    "row": prior_row, "slot": slot,
                                    "status": CLEAR_STATUS,
                                    "priorListing": last_listing,
                                })
            if not events:
                continue
            ambiguous_events = [event for event in events
                                if event["kind"] == "ambiguous"]
            distinct = sorted({(event["kind"], event["status"])
                               for event in events})
            event_edition_ids = sorted({
                event["edition"]["edition_id"] for event in events})
            if len(distinct) > 1 or ambiguous_events:
                candidates = []
                for event in sorted(events, key=lambda item: (
                        item["edition"]["edition_id"], item["kind"])):
                    ed = event["edition"]
                    if event["kind"] == "ambiguous":
                        row = event["row"]
                        for candidate in row.get("ambiguousStatuses") or ():
                            candidates.append({
                                "editionId": ed["edition_id"],
                                "source": ed["source"],
                                "kind": "listing",
                                "status": (candidate.get("normalizedStatus")
                                           or ""),
                                "rawStatus": candidate.get("rawStatus"),
                                "team": candidate.get("team"),
                                "detail": candidate.get("detail"),
                                "rawPlayer": candidate.get("rawPlayer"),
                                "publishedAt": ed["published_at"],
                                "observedAt": ed["observed_at"],
                                "selectedAvailability": _selected_availability(
                                    ed, availability),
                                "contentSha256": ed.get("content_sha256"),
                            })
                        continue
                    candidates.append({
                        "editionId": ed["edition_id"],
                        "source": ed["source"],
                        "kind": event["kind"],
                        "status": (event["status"] if event["kind"] == "listing"
                                   else CLEAR_STATUS),
                        "rawStatus": (event["row"].get("rawStatus")
                                      if event["kind"] == "listing" else CLEAR_STATUS),
                        "team": (event["row"].get("team")),
                        "detail": (event["row"].get("detail")
                                   if event["kind"] == "listing" else None),
                        "rawPlayer": (event["row"].get("rawPlayer")
                                      if event["kind"] == "listing" else None),
                        "publishedAt": ed["published_at"],
                        "observedAt": ed["observed_at"],
                        "selectedAvailability": _selected_availability(
                            ed, availability),
                        "contentSha256": ed.get("content_sha256"),
                    })
                candidates.sort(key=lambda item: (
                    str(item.get("editionId") or ""),
                    str(item.get("kind") or ""),
                    str(item.get("status") or ""),
                    _team_key(item.get("team")) or "",
                    str(item.get("rawStatus") or ""),
                    str(item.get("team") or ""),
                    str(item.get("rawPlayer") or ""),
                    str(item.get("detail") or ""),
                ))
                deduped = []
                seen = set()
                for candidate in candidates:
                    candidate_key = (
                        candidate.get("editionId"), candidate.get("kind"),
                        candidate.get("status"),
                        _team_key(candidate.get("team")),
                        candidate.get("rawStatus"), candidate.get("detail"),
                        candidate.get("rawPlayer"))
                    if candidate_key in seen:
                        continue
                    seen.add(candidate_key)
                    deduped.append(candidate)
                candidates = deduped
                intra = bool(ambiguous_events)
                if intra and len(event_edition_ids) == 1:
                    source_token = AMBIGUOUS_INTRA_EDITION_CONFLICTING_REPORTS
                    provenance = "ambiguous_intra_edition_report_listing_conflict"
                else:
                    source_token = AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS
                    provenance = "ambiguous_same_time_report_edition_conflict"
                latest_event = {
                    "kind": "ambiguous", "status": None,
                    "publishedAt": published_dt.isoformat(),
                    "published_dt": published_dt,
                    "editions": [item[0] for item in group],
                    "editionIds": sorted({item[0]["edition_id"]
                                          for item in group}),
                    "eventEditionIds": event_edition_ids,
                    "candidates": candidates,
                    "sameTimeConflict": bool(len(group) > 1 or intra),
                    "intraEditionConflict": intra,
                    "sourceToken": source_token,
                    "provenance": provenance,
                }
                listing_events = [event for event in events
                                  if event["kind"] == "listing"]
                if listing_events:
                    chosen = sorted(listing_events,
                                    key=lambda item: item["edition"]["edition_id"])[-1]
                    last_listing = (chosen["edition"], chosen["row"])
                continue
            event = sorted(events, key=lambda item: (
                item["edition"]["edition_id"], item["kind"]))[0]
            if event["kind"] == "listing":
                last_listing = (event["edition"], event["row"])
                latest_event = {
                    **event,
                    "publishedAt": published_dt.isoformat(),
                    "editionIds": sorted({item["edition"]["edition_id"]
                                          for item in events}),
                    "sameTimeConflict": len(group) > 1,
                }
            else:
                latest_event = {
                    **event,
                    "publishedAt": published_dt.isoformat(),
                    "editionIds": sorted({item["edition"]["edition_id"]
                                          for item in events}),
                    "sameTimeConflict": len(group) > 1,
                }
        if latest_event is None:
            continue
        base = {
            "gameId": game_id, "playerId": player_id,
            "ambiguous": latest_event["kind"] == "ambiguous",
            "sameTimeConflict": bool(latest_event.get("sameTimeConflict")),
            "editionIds": latest_event.get("editionIds") or [],
            "cleared": latest_event["kind"] == "clear",
            "derived": latest_event["kind"] in {"clear", "ambiguous"},
        }
        if latest_event["kind"] == "listing":
            edition = latest_event["edition"]
            row = latest_event["row"]
            base.update({
                "team": row.get("team"),
                "status": row["normalizedStatus"],
                "rawStatus": row["rawStatus"],
                "normalizedStatus": row["normalizedStatus"],
                "detail": row.get("detail"),
                "rawPlayer": row.get("rawPlayer"),
                "statusSource": row.get("statusSource") or "NBA_INJURY_REPORT",
                "statusPublishedAt": edition["published_at"],
                "publishedAt": edition["published_at"],
                "observedAt": edition["observed_at"],
                "editionId": edition["edition_id"],
                "source": edition["source"],
                "sourceEditionId": edition["source_edition_id"],
                "contentSha256": edition.get("content_sha256"),
                "observationCount": edition.get("observation_count", 0),
                "selectedAvailability": _selected_availability(
                    edition, availability),
                "provenance": "report_edition_listing",
                "legacy": False,
                "clearingEditionId": None,
                "clearingEligibleSubmission": False,
                "derivedFrom": None,
                "submissionStatus": None,
                "priorEditionId": None, "priorStatus": None,
                "priorNormalizedStatus": None, "priorPublishedAt": None,
                "priorPlayerTeam": None,
                "priorContentSha256": None,
            })
            blocks = [
                block for block in blocked_clearances.get(key, [])
                if _parse_ts(block["publishedAt"]) >= _parse_ts(
                    edition["published_at"])]
            if blocks:
                base.update({
                    "clearanceBlocked": True,
                    "clearanceBlockedReason": "unresolved_continuing_listing",
                    "clearanceBlockedEditions": sorted({
                        block["editionId"] for block in blocks}),
                    "unresolvedContinuingListings": sorted(
                        [item for block in blocks
                         for item in block.get("unresolvedListings") or []],
                        key=lambda item: (
                            item.get("gameId") or "",
                            item.get("team") or "",
                            item.get("rawPlayer") or "",
                            item.get("status") or "",
                            tuple(item.get("matchedPlayerIds") or []))),
                })
        elif latest_event["kind"] == "clear":
            edition = latest_event["edition"]
            prior_edition, prior_row = latest_event["priorListing"]
            base.update({
                "team": prior_row.get("team"),
                "status": CLEAR_STATUS,
                "rawStatus": CLEAR_STATUS,
                "normalizedStatus": CLEAR_STATUS,
                "detail": None,
                "rawPlayer": None,
                "statusSource": edition["source"],
                "statusPublishedAt": edition["published_at"],
                "publishedAt": edition["published_at"],
                "observedAt": edition["observed_at"],
                "editionId": edition["edition_id"],
                "clearingEditionId": edition["edition_id"],
                "source": edition["source"],
                "sourceEditionId": edition["source_edition_id"],
                "contentSha256": edition.get("content_sha256"),
                "observationCount": edition.get("observation_count", 0),
                "selectedAvailability": _selected_availability(
                    edition, availability),
                "provenance": "derived_clear_newer_confirmed_team_submission",
                "legacy": False,
                "derivedFrom": CLEAR_BASIS,
                "clearingEligibleSubmission": True,
                "submissionStatus": "submitted",
                "priorEditionId": prior_edition["edition_id"],
                "priorStatus": prior_row.get("rawStatus"),
                "priorNormalizedStatus": prior_row.get("normalizedStatus"),
                "priorPublishedAt": prior_edition["published_at"],
                "priorPlayerTeam": prior_row.get("team"),
                "priorContentSha256": prior_edition.get("content_sha256"),
            })
        else:
            group_editions = latest_event["editions"]
            observed_values = [item["observed_at"] for item in group_editions
                               if item.get("observed_at")]
            group_availability = [
                _selected_availability(item, availability)
                for item in group_editions]
            group_availability = [value for value in group_availability
                                  if value not in (None, "")]
            status_source = (latest_event.get("sourceToken") or
                             AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS)
            candidates = latest_event["candidates"]
            team_values = {
                _team_key(candidate.get("team"))
                for candidate in candidates
                if _team_key(candidate.get("team"))}
            common_team = None
            if len(team_values) == 1:
                for candidate in candidates:
                    if candidate.get("team") not in (None, ""):
                        common_team = candidate.get("team")
                        break
            base.update({
                "team": common_team,
                "status": None, "rawStatus": None, "normalizedStatus": None,
                "detail": None, "rawPlayer": None,
                "statusSource": status_source,
                "statusPublishedAt": latest_event["publishedAt"],
                "publishedAt": latest_event["publishedAt"],
                "observedAt": min(observed_values) if observed_values else None,
                "editionId": None,
                "source": status_source,
                "sourceEditionId": "",
                "contentSha256": None,
                "observationCount": sum(
                    int(item.get("observation_count") or 0)
                    for item in group_editions),
                "selectedAvailability": (
                    max(group_availability, key=lambda value: _parse_ts(value))
                    if group_availability else None),
                "candidateContentSha256s": sorted(
                    str(item.get("content_sha256"))
                    for item in group_editions
                    if item.get("content_sha256") is not None),
                "provenance": (latest_event.get("provenance") or
                               "ambiguous_same_time_report_edition_conflict"),
                "legacy": False,
                "clearingEditionId": None,
                "ambiguousStatuses": candidates,
                "intraEditionConflict": bool(
                    latest_event.get("intraEditionConflict")),
                "clearingEligibleSubmission": False,
                "derivedFrom": None,
                "submissionStatus": None,
                "priorEditionId": None, "priorStatus": None,
                "priorNormalizedStatus": None, "priorPublishedAt": None,
                "priorPlayerTeam": None, "priorContentSha256": None,
            })
        results.append(base)
    results.sort(key=lambda item: (item["gameId"], item["playerId"]))
    return results


def _resolve_team_submissions(editions, availability="strict"):
    edition_slots = []
    for edition in editions:
        slots, _ = _edition_maps(edition)
        edition_slots.append((edition, slots))
    groups = []
    for edition, slots in sorted(
            edition_slots, key=lambda item: (item[0]["published_dt"],
                                             item[0]["edition_id"])):
        if not groups or groups[-1][0] != edition["published_dt"]:
            groups.append((edition["published_dt"], []))
        groups[-1][1].append((edition, slots))
    all_keys = set()
    for _, slots in edition_slots:
        all_keys.update(slots)
    resolved = {}
    for key in sorted(all_keys):
        game_id, team = key
        latest = None
        for published_dt, group in groups:
            entries = []
            for edition, slots in group:
                slot = slots.get(key)
                if slot is not None:
                    entries.append((edition, slot))
            if not entries:
                continue
            candidate_statuses = set()
            intra_conflict = False
            for _, slot in entries:
                slot_status = _normalize_slot_status(slot.get("status"))
                slot_candidates = slot.get("ambiguousSlotStatuses") or []
                if slot_status == "conflict":
                    intra_conflict = True
                    if slot_candidates:
                        candidate_statuses.update(
                            _normalize_slot_status(value)
                            for value in slot_candidates)
                    else:
                        candidate_statuses.add("conflict")
                else:
                    candidate_statuses.add(slot_status)
            statuses = sorted(candidate_statuses)
            edition_ids = sorted({edition["edition_id"] for edition, _ in entries})
            observed_values = [edition["observed_at"] for edition, _ in entries
                               if edition.get("observed_at")]
            has_conflict = (
                len(statuses) > 1 or
                any(_normalize_slot_status(slot.get("status")) == "conflict"
                    for _, slot in entries))
            if has_conflict:
                first_edition, first_slot = sorted(
                    entries, key=lambda item: item[0]["edition_id"])[0]
                source_token = (
                    AMBIGUOUS_INTRA_EDITION_CONFLICTING_REPORTS
                    if intra_conflict and len(entries) == 1
                    else AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS)
                latest = {
                    "gameId": game_id, "team": team,
                    "opponent": first_slot.get("opponent"),
                    "status": "conflict",
                    "slotStatus": "conflict",
                    "ambiguous": True,
                    "ambiguousSlotStatuses": statuses,
                    "sameTimeConflict": True,
                    "intraEditionConflict": bool(intra_conflict),
                    "multipleSameTimeEditions": len(entries) > 1,
                    "clearingEligible": False,
                    "explicitNotYetSubmitted": any(
                        slot.get("explicitNotYetSubmitted")
                        for _, slot in entries),
                    "statusRowSeen": any(slot.get("statusRowSeen")
                                         for _, slot in entries),
                    "teamNamedInReport": any(slot.get("teamNamedInReport")
                                             for _, slot in entries),
                    "publishedAt": published_dt.isoformat(),
                    "observedAt": min(observed_values) if observed_values else None,
                    "editionId": None,
                    "editionIds": edition_ids,
                    "source": source_token,
                    "sourceEditionId": "",
                    "contentSha256": None,
                    "selectedAvailability": None,
                    "candidateContentSha256s": sorted(
                        str(item[0].get("content_sha256"))
                        for item in entries
                        if item[0].get("content_sha256") is not None),
                }
            else:
                edition, slot = sorted(
                    entries, key=lambda item: item[0]["edition_id"])[0]
                status = statuses[0] if statuses else slot["status"]
                latest = {
                    "gameId": game_id, "team": team,
                    "opponent": slot.get("opponent"),
                    "status": status,
                    "slotStatus": status,
                    "ambiguous": False,
                    "ambiguousSlotStatuses": [],
                    "sameTimeConflict": False,
                    "multipleSameTimeEditions": len(entries) > 1,
                    "clearingEligible": status == "submitted",
                    "explicitNotYetSubmitted": bool(
                        slot.get("explicitNotYetSubmitted")),
                    "statusRowSeen": bool(slot.get("statusRowSeen")),
                    "teamNamedInReport": bool(slot.get("teamNamedInReport")),
                    "publishedAt": published_dt.isoformat(),
                    "observedAt": (min(observed_values) if observed_values
                                   else edition.get("observed_at")),
                    "editionId": edition["edition_id"],
                    "editionIds": edition_ids,
                    "source": edition["source"],
                    "sourceEditionId": edition["source_edition_id"],
                    "contentSha256": edition.get("content_sha256"),
                    "observationCount": edition.get("observation_count", 0),
                    "selectedAvailability": _selected_availability(
                        edition, availability),
                }
        if latest is not None:
            resolved[key] = latest
    return resolved


def _edition_summary(edition):
    content = edition["content"]
    slots, listings = _edition_maps(edition)
    slot_counts = defaultdict(int)
    for slot in slots.values():
        slot_counts[slot["status"]] += 1
    return {
        "editionId": edition["edition_id"],
        "schemaVersion": edition.get("schema_version"),
        "parserVersion": edition.get("parser_version"),
        "source": edition.get("source"),
        "sourceEditionId": edition.get("source_edition_id") or "",
        "publishedAt": edition["published_at"],
        "observedAt": edition.get("observed_at"),
        "observedAtSource": edition.get("observed_at_source"),
        "observationCount": edition.get("observation_count", 0),
        "reportDate": edition.get("report_date"),
        "reportDates": list(edition.get("report_dates") or []),
        "gameCount": len(content.get("games") or []),
        "matchedStatusCount": len(listings),
        "unmatchedStatusCount": len(content.get("unmatchedStatuses") or []),
        "slotCounts": {
            "submitted": slot_counts.get("submitted", 0),
            "notYetSubmitted": slot_counts.get("not_yet_submitted", 0),
            "missing": slot_counts.get("missing", 0),
            "conflict": slot_counts.get("conflict", 0),
            "unknown": slot_counts.get("unknown", 0),
            "total": sum(slot_counts.values()),
        },
        "fromConflict": bool(edition.get("from_conflict")),
        "conflictId": edition.get("conflict_id"),
        "contentSha256": edition.get("content_sha256"),
        "selectedAvailability": _selected_availability(edition, "strict"),
    }


def _legacy_status_entry(row, parsed_dt):
    injury = row["injury"]
    raw = injury.get("rawStatus") if injury.get("rawStatus") is not None \
        else injury.get("status")
    raw_text = str(raw).strip()
    normalized = " ".join(raw_text.casefold().split())
    return {
        "gameId": row["gameId"],
        "playerId": row["playerId"],
        "team": _text_or_none(injury.get("team")),
        "status": normalized,
        "rawStatus": raw_text,
        "normalizedStatus": normalized,
        "detail": _text_or_none(injury.get("detail")),
        "rawPlayer": None,
        "statusSource": (injury.get("statusSource") or
                         injury.get("publishedSource") or row["inputKey"]),
        "statusPublishedAt": parsed_dt.isoformat(),
        "publishedAt": parsed_dt.isoformat(),
        "observedAt": None,
        "editionId": None,
        "clearingEditionId": None,
        "editionIds": [],
        "contentSha256": None,
        "observationCount": 0,
        "selectedAvailability": None,
        "source": "LEGACY_INPUT:" + row["inputKey"],
        "sourceEditionId": "",
        "provenance": "legacy_input_status_no_observation_history",
        "legacy": True,
        "clearingEvidence": False,
        "clearingEligibleSubmission": False,
        "derivedFrom": None,
        "submissionStatus": None,
        "ambiguous": False,
        "sameTimeConflict": False,
        "cleared": False,
        "derived": False,
        "legacyInputKey": row["inputKey"],
        "priorEditionId": None,
        "priorStatus": None,
        "priorNormalizedStatus": None,
        "priorPublishedAt": None,
        "priorPlayerTeam": None,
        "priorContentSha256": None,
    }


def _merge_legacy_statuses(db, statuses, origin_dt, include_legacy):
    rows = _legacy_rows(db) if include_legacy else []
    input_keys = sorted({row["inputKey"] for row in rows})
    info = {
        "requested": bool(include_legacy),
        "rowsKnown": len(rows),
        "rowsUsed": 0,
        "futureRowsExcluded": 0,
        "undatedRowsExcluded": 0,
        "invalidRowsExcluded": 0,
        "inputKeys": input_keys,
        "legacyRowsAreClearingEvidence": False,
        "strictPointInTime": False if include_legacy else None,
        "note": ("legacy inputs are read only with explicit provenance; they "
                 "are never converted to report editions and never clear players"),
    }
    if not include_legacy:
        return list(statuses), info
    merged = {f"{item['gameId']}|{item['playerId']}": dict(item)
              for item in statuses}
    for row in rows:
        injury = row["injury"]
        published_raw = (injury.get("statusPublishedAt") or
                         injury.get("publishedAt"))
        if not published_raw:
            info["undatedRowsExcluded"] += 1
            continue
        try:
            parsed_dt = _parse_ts(published_raw, "legacy statusPublishedAt")
        except ValueError:
            info["invalidRowsExcluded"] += 1
            continue
        status_raw = (injury.get("rawStatus") if injury.get("rawStatus")
                      is not None else injury.get("status"))
        if status_raw is None or str(status_raw).strip() == "":
            info["invalidRowsExcluded"] += 1
            continue
        if parsed_dt > origin_dt:
            info["futureRowsExcluded"] += 1
            continue
        key = f"{row['gameId']}|{row['playerId']}"
        existing = merged.get(key)
        if existing is not None:
            try:
                existing_dt = _parse_ts(
                    existing.get("publishedAt") or
                    existing.get("statusPublishedAt"))
            except (ValueError, TypeError):
                existing_dt = None
            if existing_dt is not None:
                if existing_dt > parsed_dt:
                    continue
                if existing_dt == parsed_dt and not existing.get("legacy"):
                    # Edition statuses win equal publication instants.
                    continue
                if existing_dt == parsed_dt and existing.get("legacy"):
                    current_key = existing.get("legacyInputKey") or ""
                    if current_key <= row["inputKey"]:
                        continue
        merged[key] = _legacy_status_entry(row, parsed_dt)
    ordered = sorted(merged.values(),
                     key=lambda item: (item["gameId"], item["playerId"]))
    info["rowsUsed"] = sum(1 for item in ordered if item.get("legacy"))
    return ordered, info


def status_as_of(db, origin, *, availability="strict", include_legacy=False,
                 game_id=None):
    """Resolve report-edition statuses and team slots known at ``origin``.

    Strict availability requires both ``published_at <= origin`` and the
    earliest recorded observation of the edition ``<= origin``.  The
    ``published_only`` basis ignores observation time and says so explicitly
    via ``strictPointInTime=False`` and ``availabilityBasis``.
    """
    if availability not in AVAILABILITY_BASES:
        raise ValueError(f"unknown availability basis: {availability}")
    origin_dt = _parse_ts(origin, "origin")
    origin_iso = origin_dt.isoformat()
    load = _load_origin_editions(db, origin_dt, availability)
    all_available = load["editions"]
    if game_id is not None:
        game_key = str(game_id)
        editions = []
        for edition in all_available:
            games = edition["content"].get("games") or []
            if any(str(item.get("gameId") or item.get("game_id") or "") ==
                   game_key for item in games if isinstance(item, dict)):
                editions.append(edition)
    else:
        editions = all_available
    statuses = _resolve_statuses(editions, availability)
    if game_id is not None:
        game_key = str(game_id)
        statuses = [item for item in statuses if item["gameId"] == game_key]
    submissions = _resolve_team_submissions(editions, availability)
    if game_id is not None:
        game_key = str(game_id)
        submissions = {key: value for key, value in submissions.items()
                       if value["gameId"] == game_key}
    clears = []
    for item in statuses:
        if item.get("cleared"):
            clears.append({
                "gameId": item["gameId"],
                "playerId": item["playerId"],
                "team": item.get("team"),
                "basis": CLEAR_BASIS,
                "clearingEditionId": item.get("clearingEditionId"),
                "clearingPublishedAt": item.get("publishedAt"),
                "clearingObservedAt": item.get("observedAt"),
                "priorEditionId": item.get("priorEditionId"),
                "priorStatus": item.get("priorStatus"),
                "priorPublishedAt": item.get("priorPublishedAt"),
                "priorPlayerTeam": item.get("priorPlayerTeam"),
                "derivedStatus": CLEAR_STATUS,
                "source": item.get("source"),
                "legacy": False,
            })
    statuses, legacy_info = _merge_legacy_statuses(
        db, statuses, origin_dt, include_legacy)
    if game_id is not None:
        game_key = str(game_id)
        statuses = [item for item in statuses if item["gameId"] == game_key]
    status_index = {f"{item['gameId']}|{item['playerId']}": item
                    for item in statuses}
    submission_index = {f"{item['gameId']}|{item['team']}": item
                        for item in submissions.values()}
    gaps_by_edition = {
        edition["edition_id"]: edition["gaps"]
        for edition in editions if edition.get("gaps")
    }
    unmatched_count = sum(
        len(edition["content"].get("unmatchedStatuses") or [])
        for edition in editions)
    anomalies_by_edition = {
        edition["edition_id"]: edition["anomalies"]
        for edition in editions if edition.get("anomalies")
    }
    editions_with_unknown_slots = sorted({
        edition["edition_id"] for edition in editions
        for game in (edition["content"].get("games") or [])
        for slot in (game.get("slots") or [])
        if _normalize_slot_status(slot.get("status")) == "unknown"
    })
    gaps = {
        "byEdition": gaps_by_edition,
        "editionsWithGaps": sorted(gaps_by_edition),
        "anomaliesByEdition": anomalies_by_edition,
        "editionsWithAnomalies": sorted(anomalies_by_edition),
        "unmatchedStatusRowCount": unmatched_count,
        "editionsWithUnknownSubmissionSlots": editions_with_unknown_slots,
        "note": ("gaps are edition-declared; schedule-wide missing report dates "
                 "are reported by coverage_report and are never inferred away"),
    }
    basis = (
        "strict: published_at <= origin and earliest observed_at <= origin"
        if availability == "strict" else
        "published_only: published_at <= origin; observation time ignored")
    strict_pit = availability == "strict" and not include_legacy
    editions_known = _count(db, "injury_report_editions")
    have_data = bool(editions or any(item.get("legacy") for item in statuses))
    selected_availability_values = [
        item.get("selectedAvailability") for item in statuses
        if item.get("selectedAvailability") not in (None, "")]
    provenance = {
        "status": ("available" if have_data else
                   "unavailable_no_report_editions"),
        "origin": origin_iso,
        "availability": availability,
        "availabilityBasis": basis + (
            "; legacy input rows merged with explicit provenance" if include_legacy
            else ""),
        "selectedAvailability": (
            max(selected_availability_values,
                key=lambda value: _parse_ts(value))
            if selected_availability_values else None),
        "selectionSemantics": (
            "strict requires publishedAt <= origin and earliest observedAt <= "
            "origin; selectedAvailability=max(publishedAt, earliestObservedAt)"
            if availability == "strict" else
            "published_only ignores observation timing; selectedAvailability="
            "publishedAt"),
        "strictPointInTime": bool(strict_pit and have_data),
        "editionsKnown": editions_known,
        "editionsAvailableAtOrigin": len(all_available),
        "editionsUsed": len(editions),
        "excludedFuturePublished": load["excludedFuturePublished"],
        "excludedObservedAfterOrigin": load["excludedObservedAfterOrigin"],
        "excludedFutureRows": load.get("excludedFutureRows", 0),
        "excludedObservedAfterOriginRows": load.get("excludedObservedRows", 0),
        "conflictsKnown": load["conflictsKnown"],
        "conflictVirtualEditionsAvailable": sum(
            1 for edition in all_available if edition.get("from_conflict")),
        "statusRows": len(statuses),
        "ambiguousStatusRows": sum(
            1 for item in statuses if item.get("ambiguous")),
        "clearRows": len(clears),
        "teamSubmissionRows": len(submissions),
        "legacy": legacy_info,
        "note": (
            "strict origin snapshot from report-edition publication and observation "
            "history" if have_data and strict_pit else
            ("published-only snapshot; observation timing not enforced"
             if have_data else
             "no report editions known at origin; status remains unknown")),
    }
    return {
        "contractVersion": CONTRACT_VERSION,
        "origin": origin_iso,
        "originRequested": str(origin),
        "availability": availability,
        "includeLegacy": bool(include_legacy),
        "statuses": statuses,
        "statusIndex": status_index,
        "clears": clears,
        "teamSubmissions": submission_index,
        "editions": [_edition_summary(edition) for edition in editions],
        "gaps": gaps,
        "provenance": provenance,
    }


def player_status_as_of(db, player_id, origin, *, availability="strict",
                        include_legacy=False):
    """Return latest per-game statuses and full listing timeline for a player."""
    pid = str(player_id)
    snapshot = status_as_of(
        db, origin, availability=availability, include_legacy=include_legacy)
    statuses = [item for item in snapshot["statuses"]
                if item["playerId"] == pid]
    origin_dt = _parse_ts(origin, "origin")
    load = _load_origin_editions(db, origin_dt, availability)
    editions = load["editions"]
    timeline = []
    ordered = sorted(editions, key=lambda item: (
        item["published_dt"], item["edition_id"]))
    groups = []
    for edition in ordered:
        if not groups or groups[-1][0] != edition["published_dt"]:
            groups.append((edition["published_dt"], []))
        groups[-1][1].append(edition)
    last_listing = {}
    for published_dt, group in groups:
        group_events = []
        for edition in group:
            slots, listings = _edition_maps(edition)
            listed_keys = [key for key in listings if key[1] == pid]
            for key in sorted(listed_keys):
                game_id, _ = key
                row = listings[key]
                group_events.append({
                    "gameId": game_id,
                    "playerId": pid,
                    "kind": "listing",
                    "status": row["normalizedStatus"],
                    "rawStatus": row["rawStatus"],
                    "team": row.get("team"),
                    "detail": row.get("detail"),
                    "publishedAt": edition["published_at"],
                    "published_dt": published_dt,
                    "observedAt": edition.get("observed_at"),
                    "source": edition["source"],
                    "editionId": edition["edition_id"],
                    "derived": False,
                    "cleared": False,
                    "legacy": False,
                    "priorEditionId": None,
                    "priorStatus": None,
                    "priorPublishedAt": None,
                })
            for (game_id, player_id), prior in sorted(last_listing.items()):
                if player_id != pid:
                    continue
                if (game_id, pid) in listings:
                    continue
                prior_edition, prior_row = prior
                team = prior_row.get("team")
                if not team:
                    continue
                slot = slots.get((game_id, team))
                if not slot or slot["status"] != "submitted":
                    continue
                group_events.append({
                    "gameId": game_id,
                    "playerId": pid,
                    "kind": "clear",
                    "status": CLEAR_STATUS,
                    "rawStatus": CLEAR_STATUS,
                    "team": team,
                    "detail": None,
                    "publishedAt": edition["published_at"],
                    "published_dt": published_dt,
                    "observedAt": edition.get("observed_at"),
                    "source": edition["source"],
                    "editionId": edition["edition_id"],
                    "derived": True,
                    "cleared": True,
                    "legacy": False,
                    "priorEditionId": prior_edition["edition_id"],
                    "priorStatus": prior_row.get("rawStatus"),
                    "priorPublishedAt": prior_edition["published_at"],
                })
        if group_events:
            distinct = {(item["gameId"], item["kind"], item["status"])
                        for item in group_events}
            ambiguous_same_time = len(group_events) > len(distinct)
            for item in group_events:
                item["sameTimeConflict"] = ambiguous_same_time
                item.pop("published_dt", None)
                timeline.append(item)
            # Equal group publication instant: deterministic listing choice.
            for item in sorted(group_events, key=lambda entry: (
                    entry["editionId"] or "", entry.get("kind") or "")):
                if item["kind"] == "listing":
                    edition = next((ed for ed in group
                                    if ed["edition_id"] == item["editionId"]), None)
                    if edition is not None:
                        _, listings = _edition_maps(edition)
                        row = listings.get((item["gameId"], pid))
                        if row is not None:
                            last_listing[(item["gameId"], pid)] = (
                                edition, row)
    if include_legacy:
        for row in _legacy_rows(db):
            if row["playerId"] != pid:
                continue
            injury = row["injury"]
            published_raw = (injury.get("statusPublishedAt") or
                             injury.get("publishedAt"))
            if not published_raw:
                continue
            try:
                parsed_dt = _parse_ts(published_raw)
            except ValueError:
                continue
            if parsed_dt > origin_dt:
                continue
            raw = (injury.get("rawStatus") if injury.get("rawStatus")
                   is not None else injury.get("status"))
            raw_text = str(raw or "").strip()
            timeline.append({
                "gameId": row["gameId"],
                "playerId": pid,
                "kind": "listing",
                "status": " ".join(raw_text.casefold().split()),
                "rawStatus": raw_text,
                "team": _text_or_none(injury.get("team")),
                "detail": _text_or_none(injury.get("detail")),
                "publishedAt": parsed_dt.isoformat(),
                "observedAt": None,
                "source": "LEGACY_INPUT:" + row["inputKey"],
                "editionId": None,
                "derived": False,
                "cleared": False,
                "legacy": True,
                "legacyInputKey": row["inputKey"],
                "priorEditionId": None,
                "priorStatus": None,
                "priorPublishedAt": None,
                "sameTimeConflict": False,
            })
        timeline.sort(key=lambda item: (item["publishedAt"] or "",
                                        item.get("editionId") or "",
                                        item["gameId"]))
    return {
        "contractVersion": CONTRACT_VERSION,
        "playerId": pid,
        "origin": snapshot["origin"],
        "availability": availability,
        "includeLegacy": bool(include_legacy),
        "statuses": statuses,
        "statusIndex": {f"{item['gameId']}|{pid}": item
                        for item in statuses},
        "timeline": timeline,
        "provenance": snapshot["provenance"],
        "gaps": snapshot["gaps"],
    }


def team_submission_as_of(db, game_id, team, origin, *,
                          availability="strict"):
    """Latest explicit team submission slot known at ``origin``."""
    game_key = str(game_id)
    team_key = str(team)
    snapshot = status_as_of(
        db, origin, availability=availability, game_id=game_key)
    item = snapshot["teamSubmissions"].get(f"{game_key}|{team_key}")
    if item is None:
        upper = team_key.upper()
        for key, value in snapshot["teamSubmissions"].items():
            if value["gameId"] == game_key and str(value["team"]).upper() == upper:
                item = value
                break
    if item is None:
        return {
            "gameId": game_key,
            "team": team_key,
            "opponent": None,
            "status": "no_edition",
            "slotStatus": "no_edition",
            "ambiguous": False,
            "ambiguousSlotStatuses": [],
            "sameTimeConflict": False,
            "multipleSameTimeEditions": False,
            "clearingEligible": False,
            "explicitNotYetSubmitted": False,
            "statusRowSeen": False,
            "teamNamedInReport": False,
            "publishedAt": None,
            "observedAt": None,
            "editionId": None,
            "editionIds": [],
            "source": None,
            "sourceEditionId": "",
            "available": False,
            "origin": snapshot["origin"],
            "availability": availability,
            "provenance": snapshot["provenance"],
        }
    result = dict(item)
    result["clearingEligible"] = result.get("status") == "submitted"
    result["available"] = True
    result["origin"] = snapshot["origin"]
    result["availability"] = availability
    result["provenance"] = snapshot["provenance"]
    return result


def replay_injuries_at(db, origin, *, availability="strict",
                       include_legacy=False, game_id=None):
    """Replay A01 injury map as of ``origin`` plus replay-style provenance.

    Returns ``(injuries, provenance)`` where ``injuries`` maps
    ``(game_id, player_id)`` to a dict carrying ``status``, ``statusSource``,
    ``statusPublishedAt``, ``team``, ``detail`` and explicit edition/clear
    provenance.  Derived clears surface with ``status="not_listed"``,
    ``rawStatus="not_listed"``, ``availabilityStatus="available"`` and
    ``derived=True``; same-time conflicting
    editions surface with ``status=None`` and ``ambiguous=True``.

    Each entry carries the exact durable provenance: ``editionId`` (or
    ``clearingEditionId``/``priorEditionId`` for derived clears),
    ``publishedAt``, ``observedAt``, ``selectedAvailability`` (the maximum of
    the required publication and earliest observation timestamps),
    ``observationCount``, ``source``/``sourceEditionId``, ``contentSha256``,
    ambiguity/conflict detail and clear proof.  Legacy rows (only with
    ``include_legacy=True``) are explicitly marked ``legacy=True`` with no
    edition/observation identity.
    """
    snapshot = status_as_of(
        db, origin, availability=availability, include_legacy=include_legacy,
        game_id=game_id)
    injuries = {}
    for item in snapshot["statuses"]:
        key = (item["gameId"], item["playerId"])
        if item.get("ambiguous"):
            injuries[key] = {
                "status": None,
                "statusSource": item.get("statusSource"),
                "statusPublishedAt": item.get("publishedAt"),
                "publishedAt": item.get("publishedAt"),
                "team": item.get("team"),
                "detail": None,
                "ambiguous": True,
                "ambiguousStatuses": item.get("ambiguousStatuses") or [],
                "sameTimeConflict": bool(item.get("sameTimeConflict")),
                "intraEditionConflict": bool(
                    item.get("intraEditionConflict")),
                "editionId": None,
                "editionIds": item.get("editionIds") or [],
                "source": item.get("source"),
                "sourceEditionId": item.get("sourceEditionId") or "",
                "contentSha256": item.get("contentSha256"),
                "candidateContentSha256s": item.get(
                    "candidateContentSha256s") or [],
                "observationCount": item.get("observationCount", 0),
                "selectedAvailability": item.get("selectedAvailability"),
                "observedAt": item.get("observedAt"),
                "provenance": item.get("provenance"),
                "cleared": False,
                "derived": True,
                "derivedFrom": None,
                "clearingEditionId": None,
                "clearingEligibleSubmission": False,
                "submissionStatus": None,
                "priorEditionId": None,
                "priorStatus": None,
                "priorNormalizedStatus": None,
                "priorPublishedAt": None,
                "priorPlayerTeam": None,
                "priorContentSha256": None,
                "legacy": False,
            }
        elif item.get("cleared"):
            injuries[key] = {
                "status": CLEAR_STATUS,
                "availabilityStatus": "available",
                "rawStatus": CLEAR_STATUS,
                "reportedStatus": CLEAR_STATUS,
                "derivedStatus": CLEAR_STATUS,
                "statusSource": item.get("statusSource") or item.get("source"),
                "statusPublishedAt": item.get("publishedAt"),
                "publishedAt": item.get("publishedAt"),
                "team": item.get("team"),
                "detail": None,
                "cleared": True,
                "derived": True,
                "derivedFrom": item.get("derivedFrom") or CLEAR_BASIS,
                "clearingEditionId": item.get("clearingEditionId"),
                "clearingEligibleSubmission": bool(
                    item.get("clearingEligibleSubmission", True)),
                "submissionStatus": item.get("submissionStatus") or "submitted",
                "priorEditionId": item.get("priorEditionId"),
                "priorStatus": item.get("priorStatus"),
                "priorNormalizedStatus": item.get("priorNormalizedStatus"),
                "priorPublishedAt": item.get("priorPublishedAt"),
                "priorPlayerTeam": item.get("priorPlayerTeam"),
                "priorContentSha256": item.get("priorContentSha256"),
                "editionId": item.get("editionId"),
                "editionIds": item.get("editionIds") or [],
                "source": item.get("source"),
                "sourceEditionId": item.get("sourceEditionId") or "",
                "contentSha256": item.get("contentSha256"),
                "observationCount": item.get("observationCount", 0),
                "selectedAvailability": item.get("selectedAvailability"),
                "observedAt": item.get("observedAt"),
                "ambiguous": False,
                "sameTimeConflict": bool(item.get("sameTimeConflict")),
                "provenance": item.get("provenance"),
                "legacy": False,
            }
        else:
            entry = {
                "status": item.get("status"),
                "rawStatus": item.get("rawStatus"),
                "normalizedStatus": item.get("normalizedStatus"),
                "statusSource": item.get("statusSource"),
                "statusPublishedAt": item.get("publishedAt"),
                "publishedAt": item.get("publishedAt"),
                "team": item.get("team"),
                "detail": item.get("detail"),
                "rawPlayer": item.get("rawPlayer"),
                "cleared": False,
                "derived": False,
                "derivedFrom": item.get("derivedFrom"),
                "editionId": item.get("editionId"),
                "editionIds": item.get("editionIds") or [],
                "source": item.get("source"),
                "sourceEditionId": item.get("sourceEditionId") or "",
                "contentSha256": item.get("contentSha256"),
                "observationCount": item.get("observationCount", 0),
                "selectedAvailability": item.get("selectedAvailability"),
                "observedAt": item.get("observedAt"),
                "ambiguous": False,
                "sameTimeConflict": bool(item.get("sameTimeConflict")),
                "provenance": item.get("provenance"),
                "legacy": bool(item.get("legacy")),
                "clearingEvidence": bool(item.get("clearingEvidence", False)),
                "clearingEditionId": item.get("clearingEditionId"),
                "clearingEligibleSubmission": bool(
                    item.get("clearingEligibleSubmission", False)),
                "submissionStatus": item.get("submissionStatus"),
                "priorEditionId": item.get("priorEditionId"),
                "priorStatus": item.get("priorStatus"),
                "priorNormalizedStatus": item.get("priorNormalizedStatus"),
                "priorPublishedAt": item.get("priorPublishedAt"),
                "priorPlayerTeam": item.get("priorPlayerTeam"),
                "priorContentSha256": item.get("priorContentSha256"),
            }
            if item.get("legacy"):
                entry["legacyInputKey"] = item.get("legacyInputKey")
            injuries[key] = entry
    provenance = dict(snapshot["provenance"])
    provenance.update({
        "rowsKnown": len(injuries),
        "derivedClearsKnown": sum(1 for item in injuries.values()
                                  if item.get("cleared")),
        "clearRowsKnown": sum(1 for item in injuries.values()
                              if item.get("cleared")),
        "ambiguousRowsKnown": sum(1 for item in injuries.values()
                                  if item.get("ambiguous")),
        "legacyRowsKnown": sum(1 for item in injuries.values()
                               if item.get("legacy")),
        "source": "injury_report_history.status_as_of",
    })
    return injuries, provenance

def injuries_as_of(db, origin, **kwargs):
    """Alias for :func:`replay_injuries_at` for A01/A12 callers."""
    return replay_injuries_at(db, origin, **kwargs)


# ---------------------------------------------------------------------------
# Absence-pilot / Part I report provider


def _get_input_value(db, name):
    try:
        row = db.execute("SELECT body FROM inputs WHERE name=?", (name,)).fetchone()
    except sqlite3.OperationalError:
        return None
    if row is None:
        return None
    try:
        return _unpack(row[0])
    except Exception:
        return None


def saved_schedule_games(db, *, include_all=False):
    """Return normalized saved NBA schedule games for coverage checks."""
    payload = _get_input_value(db, "schedule")
    if payload is None:
        return []
    if isinstance(payload, (list, tuple)) and payload:
        raw = payload[0]
    else:
        raw = payload
    games = []
    if isinstance(raw, dict) and "leagueSchedule" in raw:
        try:
            from . import schedule as schedule_model
        except ImportError:
            return []
        try:
            parsed = schedule_model.parse_nba_schedule(raw)
        except (KeyError, TypeError, ValueError):
            return []
        if include_all:
            source_games = parsed.get("games") or []
            games = [{
                "id": str(game.get("gameId")),
                "date": game.get("date"),
                "home": game.get("home"),
                "away": game.get("away"),
                "homeName": game.get("homeName"),
                "awayName": game.get("awayName"),
                "tipoff": game.get("tipoff"),
                "status": game.get("status"),
            } for game in source_games if game.get("gameId")]
        else:
            games = schedule_model.forecastable_games(parsed)
    elif isinstance(raw, dict) and isinstance(raw.get("games"), list):
        source_games = raw["games"]
        games = [{
            "id": str(game.get("id") or game.get("gameId") or game.get("game_id")),
            "date": game.get("date"),
            "home": game.get("home"),
            "away": game.get("away"),
            "homeName": game.get("homeName"),
            "awayName": game.get("awayName"),
            "tipoff": game.get("tipoff"),
        } for game in source_games
            if isinstance(game, dict) and
            (game.get("id") or game.get("gameId") or game.get("game_id"))]
    elif isinstance(raw, list):
        games = [{
            "id": str(game.get("id") or game.get("gameId") or game.get("game_id")),
            "date": game.get("date"),
            "home": game.get("home"),
            "away": game.get("away"),
            "homeName": game.get("homeName"),
            "awayName": game.get("awayName"),
            "tipoff": game.get("tipoff"),
        } for game in raw
            if isinstance(game, dict) and
            (game.get("id") or game.get("gameId") or game.get("game_id"))]
    normalized = []
    for game in games:
        normalized.append({
            "id": str(game.get("id") or game.get("gameId") or ""),
            "date": _text_or_none(game.get("date")),
            "home": _text_or_none(game.get("home")),
            "away": _text_or_none(game.get("away")),
            "homeName": _text_or_none(game.get("homeName") or
                                     game.get("home_name")),
            "awayName": _text_or_none(game.get("awayName") or
                                     game.get("away_name")),
            "tipoff": _text_or_none(game.get("tipoff")),
        })
    return [game for game in normalized if game["id"]]


def _team_id_for(team, lookup=None):
    if team is None:
        return None
    text = str(team).strip()
    if not text:
        return None
    upper = text.upper()
    if lookup is not None:
        try:
            if callable(lookup):
                value = lookup(text)
                if value is not None:
                    return str(value)
                value = lookup(upper)
                if value is not None:
                    return str(value)
            else:
                for key in (text, upper, text.lower()):
                    if key in lookup and lookup[key] is not None:
                        return str(lookup[key])
        except (KeyError, TypeError, AttributeError):
            pass
    try:
        from . import advanced_stats
        mapping = getattr(advanced_stats, "TEAM_ABBR_TO_ID", {}) or {}
        if upper in mapping:
            return str(mapping[upper])
    except Exception:
        pass
    return text if text.isdigit() else text


def report_rows_as_of(db, origin, *, availability="strict",
                      team_id_lookup=None, clear_status="available",
                      include_legacy=False, game_id=None):
    """Emit absence-pilot report rows for every edition known at ``origin``.

    Every listing row from each available edition is emitted (so an earlier
    Out followed by a later non-Out is observable as withdrawal), together
    with explicit derived clear rows for newer confirmed team submissions that
    omit a previously listed player.  Missing/NOT YET/missing/conflict/unknown
    slots never emit a clear row.  Same-time conflicting editions emit all
    variants at the same ``report_time`` and remain ambiguous to the caller.
    """
    origin_dt = _parse_ts(origin, "origin")
    if availability not in AVAILABILITY_BASES:
        raise ValueError(f"unknown availability basis: {availability}")
    load = _load_origin_editions(db, origin_dt, availability)
    editions = load["editions"]
    if game_id is not None:
        game_key = str(game_id)
        filtered = []
        for edition in editions:
            games = edition["content"].get("games") or []
            if any(str(item.get("gameId") or item.get("game_id") or "") ==
                   game_key for item in games if isinstance(item, dict)):
                filtered.append(edition)
        editions = filtered
    rows = []
    ordered = sorted(editions, key=lambda item: (
        item["published_dt"], item["edition_id"]))
    groups = []
    for edition in ordered:
        if not groups or groups[-1][0] != edition["published_dt"]:
            groups.append((edition["published_dt"], []))
        groups[-1][1].append(edition)
    # Track prior listings strictly by publication instant for derived clears.
    prior_by_game_team = defaultdict(dict)
    for published_dt, group in groups:
        group_events = []
        for edition in group:
            slots, listings = _edition_maps(edition)
            for (gid, pid), item in sorted(listings.items()):
                if game_id is not None and gid != str(game_id):
                    continue
                if item.get("ambiguous"):
                    for candidate in item.get("ambiguousStatuses") or ():
                        team = candidate.get("team")
                        status_text = candidate.get("rawStatus")
                        if status_text is None:
                            status_text = candidate.get("normalizedStatus")
                        group_events.append({
                            "game_id": gid,
                            "player_id": pid,
                            "team_id": _team_id_for(team, team_id_lookup),
                            "team": team,
                            "status": str(status_text or "").strip(),
                            "rawStatus": str(status_text or "").strip(),
                            "report_time": edition["published_at"],
                            "reason": "report_edition_listing",
                            "detail": candidate.get("detail"),
                            "edition_id": edition["edition_id"],
                            "source": edition["source"],
                            "source_edition_id": edition["source_edition_id"],
                            "observed_at": edition["observed_at"],
                            "derived": False,
                            "cleared": False,
                            "ambiguous": True,
                            "intraEditionConflict": True,
                            "provenance": "report_edition_listing",
                            "published_dt": published_dt,
                        })
                    continue
                team = item.get("team")
                status_text = item.get("rawStatus")
                if status_text is None:
                    status_text = item.get("normalizedStatus")
                group_events.append({
                    "game_id": gid,
                    "player_id": pid,
                    "team_id": _team_id_for(team, team_id_lookup),
                    "team": team,
                    "status": str(status_text or "").strip(),
                    "rawStatus": str(status_text or "").strip(),
                    "report_time": edition["published_at"],
                    "reason": "report_edition_listing",
                    "detail": item.get("detail"),
                    "edition_id": edition["edition_id"],
                    "source": edition["source"],
                    "source_edition_id": edition["source_edition_id"],
                    "observed_at": edition["observed_at"],
                    "derived": False,
                    "cleared": False,
                    "ambiguous": len(group) > 1,
                    "provenance": "report_edition_listing",
                    "published_dt": published_dt,
                })
            for (gid, team), slot in sorted(slots.items()):
                if game_id is not None and gid != str(game_id):
                    continue
                if slot["status"] != "submitted":
                    continue
                for pid, prior in sorted(
                        prior_by_game_team.get((gid, team), {}).items()):
                    if (gid, pid) in listings:
                        continue
                    _, prior_edition_id, prior_row = prior
                    blocked, _evidence = clearance_blocked(
                        edition.get("content") or {}, gid, team, pid,
                        prior_raw_player=prior_row.get("rawPlayer"),
                        prior_detail=prior_row.get("detail"))
                    if blocked:
                        continue
                    group_events.append({
                        "game_id": gid,
                        "player_id": pid,
                        "team_id": _team_id_for(team, team_id_lookup),
                        "team": team,
                        "status": clear_status,
                        "rawStatus": CLEAR_STATUS,
                        "report_time": edition["published_at"],
                        "reason": CLEAR_BASIS,
                        "detail": None,
                        "edition_id": edition["edition_id"],
                        "source": edition["source"],
                        "source_edition_id": edition["source_edition_id"],
                        "observed_at": edition["observed_at"],
                        "derived": True,
                        "cleared": True,
                        "ambiguous": len(group) > 1,
                        "clearingEditionId": edition["edition_id"],
                        "priorEditionId": prior_edition_id,
                        "priorStatus": prior_row.get("rawStatus"),
                        "priorPublishedAt": prior_row.get("published_at"),
                        "provenance": "derived_clear_newer_confirmed_team_submission",
                        "published_dt": published_dt,
                    })
        if group_events:
            distinct = {(item["game_id"], item["player_id"], item["status"])
                        for item in group_events}
            ambiguous_same_time = len(group_events) > len(distinct)
            for item in group_events:
                if item.get("intraEditionConflict"):
                    item["ambiguous"] = True
                else:
                    item["ambiguous"] = (item["ambiguous"] and
                                         ambiguous_same_time)
                item.pop("published_dt", None)
                rows.append(item)
        for edition in group:
            _, listings = _edition_maps(edition)
            for (gid, pid), item in listings.items():
                if item.get("ambiguous"):
                    continue
                team = item.get("team")
                if not team:
                    continue
                key = (gid, team)
                current = prior_by_game_team[key].get(pid)
                rank = (edition["published_dt"], edition["edition_id"])
                if current is None or rank >= current[0]:
                    prior_by_game_team[key][pid] = (
                        rank, edition["edition_id"], {
                            **item, "published_at": edition["published_at"]})
    if include_legacy:
        # Legacy rows carry no team-submission/observation provenance.  They
        # are emitted with legacy flags only when explicitly requested.
        for row in _legacy_rows(db):
            injury = row["injury"]
            published_raw = (injury.get("statusPublishedAt") or
                             injury.get("publishedAt"))
            if not published_raw:
                continue
            try:
                parsed_dt = _parse_ts(published_raw)
            except ValueError:
                continue
            if parsed_dt > origin_dt:
                continue
            if game_id is not None and row["gameId"] != str(game_id):
                continue
            raw = (injury.get("rawStatus") if injury.get("rawStatus")
                   is not None else injury.get("status"))
            team = _text_or_none(injury.get("team"))
            rows.append({
                "game_id": row["gameId"],
                "player_id": row["playerId"],
                "team_id": _team_id_for(team, team_id_lookup),
                "team": team,
                "status": str(raw or "").strip(),
                "rawStatus": str(raw or "").strip(),
                "report_time": parsed_dt.isoformat(),
                "reason": "legacy_input_status",
                "detail": _text_or_none(injury.get("detail")),
                "edition_id": None,
                "source": "LEGACY_INPUT:" + row["inputKey"],
                "source_edition_id": "",
                "observed_at": None,
                "derived": False,
                "cleared": False,
                "ambiguous": False,
                "provenance": "legacy_input_status_no_observation_history",
                "legacy": True,
                "legacyInputKey": row["inputKey"],
            })
        rows.sort(key=lambda item: (item["report_time"] or "",
                                    item["game_id"], item["player_id"]))
    return rows


def absence_report_provider(db, *, availability="strict",
                            team_id_lookup=None, clear_status="available"):
    """Build a ``collect_pregame_absence_cases`` report_provider callable.

    The provider reads only report editions known at the supplied origin
    (strict by default: published and observed at/before origin).  Rows
    returned to absence validation retain ``report_time`` = report publication
    instant so the consumer's own origin filter is also satisfied.
    """
    def provider(game, origin):
        if isinstance(game, dict):
            game_key = game.get("id") or game.get("gameId") or game.get("game_id")
            if game_key is None:
                game_key = game.get("game")
        else:
            game_key = game
        return report_rows_as_of(
            db, origin, availability=availability,
            team_id_lookup=team_id_lookup, clear_status=clear_status,
            game_id=(str(game_key) if game_key is not None else None))
    return provider


# ---------------------------------------------------------------------------
# Coverage / gaps report


def _game_date_map(edition):
    dates = set(str(day) for day in (edition.get("report_dates") or [])
                if day)
    games = edition["content"].get("games") or []
    for game in games:
        if isinstance(game, dict) and game.get("date"):
            dates.add(str(game["date"]))
    return dates


def coverage_report(db, *, as_of=None, games=None, availability="strict"):
    """Summarize edition coverage, schedule gaps, conflicts and rejections."""
    if availability not in AVAILABILITY_BASES:
        raise ValueError(f"unknown availability basis: {availability}")
    as_of_dt = _parse_ts(as_of, "as_of") if as_of is not None else None
    as_of_iso = as_of_dt.isoformat() if as_of_dt is not None else None
    all_editions = _load_all_editions(db)
    excluded_future = 0
    excluded_observed = 0
    selected = []
    for edition in all_editions:
        if as_of_dt is not None:
            if edition["published_dt"] > as_of_dt:
                excluded_future += 1
                continue
            if availability == "strict" and edition["observed_dt"] > as_of_dt:
                excluded_observed += 1
                continue
        selected.append(edition)
    selected_ids = {edition["edition_id"] for edition in selected}

    observation_rows = _rows(
        db,
        """SELECT edition_id, source, source_edition_id, observed_at,
                  observed_at_source, source_payload_key
           FROM injury_report_edition_observations ORDER BY observation_id""")
    observations_by_source = {}
    observations_total = 0
    for row in observation_rows:
        if row["edition_id"] not in selected_ids:
            continue
        try:
            observed_dt = _parse_ts(row["observed_at"])
        except (ValueError, TypeError):
            continue
        if as_of_dt is not None and availability == "strict" and \
                observed_dt > as_of_dt:
            continue
        observations_total += 1
        bucket = observations_by_source.setdefault(row["source"] or "UNKNOWN", {
            "observations": 0, "earliestObservedAt": None,
            "latestObservedAt": None, "editionIds": set(),
        })
        bucket["observations"] += 1
        bucket["editionIds"].add(row["edition_id"])
        observed_iso = observed_dt.isoformat()
        if bucket["earliestObservedAt"] is None or \
                observed_iso < bucket["earliestObservedAt"]:
            bucket["earliestObservedAt"] = observed_iso
        if bucket["latestObservedAt"] is None or \
                observed_iso > bucket["latestObservedAt"]:
            bucket["latestObservedAt"] = observed_iso
    observations_by_source_out = {
        source: {
            "observations": bucket["observations"],
            "distinctEditions": len(bucket["editionIds"]),
            "earliestObservedAt": bucket["earliestObservedAt"],
            "latestObservedAt": bucket["latestObservedAt"],
        }
        for source, bucket in sorted(observations_by_source.items())
    }

    by_source = {}
    slot_totals = defaultdict(int)
    matched_total = 0
    unmatched_total = 0
    unmatched_by_status = defaultdict(int)
    published_values = []
    observed_values = []
    covered_game_ids = set()
    submitted_game_ids = set()
    date_to_editions = defaultdict(set)
    date_to_issue_editions = defaultdict(set)
    game_ids_by_date = defaultdict(set)
    edition_summaries = []
    for edition in selected:
        summary = _edition_summary(edition)
        edition_summaries.append(summary)
        content = edition["content"]
        games_in_edition = [game for game in (content.get("games") or [])
                            if isinstance(game, dict)]
        game_ids = {str(game.get("gameId") or game.get("game_id") or "")
                    for game in games_in_edition}
        game_ids.discard("")
        covered_game_ids.update(game_ids)
        for game in games_in_edition:
            game_id = str(game.get("gameId") or game.get("game_id") or "")
            if game_id and any(
                    _normalize_slot_status(slot.get("status")) == "submitted"
                    for slot in (game.get("slots") or [])
                    if isinstance(slot, dict)):
                submitted_game_ids.add(game_id)
        issue_date = (edition.get("report_date") or
                      edition["published_dt"].date().isoformat())
        date_to_issue_editions[str(issue_date)].add(edition["edition_id"])
        for day in _game_date_map(edition):
            date_to_editions[day].add(edition["edition_id"])
        for game in games_in_edition:
            game_id = str(game.get("gameId") or game.get("game_id") or "")
            if game.get("date") and game_id:
                game_ids_by_date[str(game["date"])].add(game_id)
        published_values.append(edition["published_at"])
        if edition.get("observed_at"):
            observed_values.append(edition["observed_at"])
        source = edition.get("source") or "UNKNOWN"
        bucket = by_source.setdefault(source, {
            "editions": 0, "sourceEditionIds": set(),
            "firstPublishedAt": None, "lastPublishedAt": None,
            "firstObservedAt": None, "lastObservedAt": None,
            "gameCount": 0, "slotCounts": {
                "submitted": 0, "notYetSubmitted": 0, "missing": 0,
                "conflict": 0, "unknown": 0, "total": 0,
            },
            "matchedStatusCount": 0, "unmatchedStatusCount": 0,
            "clearRows": 0, "conflictVirtualEditions": 0,
        })
        bucket["editions"] += 1
        if edition.get("source_edition_id"):
            bucket["sourceEditionIds"].add(str(edition["source_edition_id"]))
        if bucket["firstPublishedAt"] is None or \
                edition["published_at"] < bucket["firstPublishedAt"]:
            bucket["firstPublishedAt"] = edition["published_at"]
        if bucket["lastPublishedAt"] is None or \
                edition["published_at"] > bucket["lastPublishedAt"]:
            bucket["lastPublishedAt"] = edition["published_at"]
        if edition.get("observed_at"):
            if bucket["firstObservedAt"] is None or \
                    edition["observed_at"] < bucket["firstObservedAt"]:
                bucket["firstObservedAt"] = edition["observed_at"]
            if bucket["lastObservedAt"] is None or \
                    edition["observed_at"] > bucket["lastObservedAt"]:
                bucket["lastObservedAt"] = edition["observed_at"]
        bucket["gameCount"] += summary["gameCount"]
        slots = summary["slotCounts"]
        for key in ("submitted", "notYetSubmitted", "missing", "conflict",
                    "unknown", "total"):
            bucket["slotCounts"][key] += slots.get(key, 0)
            slot_totals[key] += slots.get(key, 0)
        bucket["matchedStatusCount"] += summary["matchedStatusCount"]
        bucket["unmatchedStatusCount"] += summary["unmatchedStatusCount"]
        if edition.get("from_conflict"):
            bucket["conflictVirtualEditions"] += 1
        matched_total += summary["matchedStatusCount"]
        unmatched_total += summary["unmatchedStatusCount"]
        for item in content.get("unmatchedStatuses") or []:
            if isinstance(item, dict):
                unmatched_by_status[item.get("matchStatus") or "unmatched"] += 1

    clear_rows = _rows(
        db,
        """SELECT clear_id, game_id, player_id, team, basis,
                  clearing_edition_id, clearing_published_at,
                  clearing_observed_at, prior_edition_id, prior_status,
                  prior_published_at, derived_status, source
           FROM injury_report_clears ORDER BY clear_id""")
    eligible_clears = [row for row in clear_rows
                       if row["clearing_edition_id"] in selected_ids]
    for row in eligible_clears:
        source = row.get("source") or "UNKNOWN"
        if source in by_source:
            by_source[source]["clearRows"] += 1
    clears_summary = {
        "rowCount": len(eligible_clears),
        "distinctGamePlayerPairs": len({
            (row["game_id"], row["player_id"]) for row in eligible_clears}),
        "clearingEditionCount": len({
            row["clearing_edition_id"] for row in eligible_clears}),
        "priorEditionCount": len({
            row["prior_edition_id"] for row in eligible_clears}),
        "basis": CLEAR_BASIS,
        "derivedStatus": CLEAR_STATUS,
        "explicitSubmissionRequired": True,
        "missingOrNotYetSubmissionNeverClears": True,
        "neverInferredFromAbsentRow": True,
        "note": ("clear evidence is recorded only when a newer edition has an "
                 "explicit submitted team slot that omits a prior listing"),
    }

    conflict_rows = _rows(
        db,
        """SELECT conflict_id, published_at, existing_edition_id,
                  incoming_edition_id, existing_sha256, incoming_sha256,
                  existing_source, incoming_source, existing_observed_at,
                  incoming_observed_at, resolution, detail, recorded_at
           FROM injury_report_edition_conflicts ORDER BY conflict_id""")
    conflict_entries = []
    conflicts_by_resolution = defaultdict(int)
    for row in conflict_rows:
        if as_of_dt is not None:
            try:
                if _parse_ts(row["published_at"]) > as_of_dt:
                    continue
            except (ValueError, TypeError):
                continue
            if availability == "strict" and row.get("incoming_observed_at"):
                try:
                    if _parse_ts(row["incoming_observed_at"]) > as_of_dt:
                        continue
                except (ValueError, TypeError):
                    continue
        conflicts_by_resolution[row["resolution"]] += 1
        conflict_entries.append({
            "conflictId": row["conflict_id"],
            "publishedAt": row["published_at"],
            "existingEditionId": row["existing_edition_id"],
            "incomingEditionId": row["incoming_edition_id"],
            "existingSha256": row["existing_sha256"],
            "incomingSha256": row["incoming_sha256"],
            "existingSource": row["existing_source"],
            "incomingSource": row["incoming_source"],
            "existingObservedAt": row["existing_observed_at"],
            "incomingObservedAt": row["incoming_observed_at"],
            "resolution": row["resolution"],
            "detail": row["detail"],
            "recordedAt": row["recorded_at"],
        })
    conflicts_summary = {
        "count": len(conflict_entries),
        "byResolution": dict(sorted(conflicts_by_resolution.items())),
        "entries": conflict_entries,
    }

    rejection_rows = _rows(
        db,
        """SELECT rejection_id, source, source_edition_id, published_at,
                  observed_at, refresh_cutoff, future_by_seconds, reason,
                  detail, content_sha256, recorded_at
           FROM injury_report_edition_rejections ORDER BY rejection_id""")
    rejections_by_reason = defaultdict(int)
    rejection_entries = []
    for row in rejection_rows:
        rejections_by_reason[row["reason"]] += 1
        rejection_entries.append({
            "rejectionId": row["rejection_id"],
            "source": row["source"],
            "sourceEditionId": row["source_edition_id"],
            "publishedAt": row["published_at"],
            "observedAt": row["observed_at"],
            "refreshCutoff": row["refresh_cutoff"],
            "futureBySeconds": row["future_by_seconds"],
            "reason": row["reason"],
            "detail": row["detail"],
            "contentSha256": row["content_sha256"],
            "recordedAt": row["recorded_at"],
        })
    rejections_summary = {
        "count": len(rejection_entries),
        "byReason": dict(sorted(rejections_by_reason.items())),
        "entries": rejection_entries,
        "note": ("future-dated editions are rejected and audited without being "
                 "inserted as status editions"),
    }

    legacy_rows_known, legacy_keys = _legacy_inventory(db)
    legacy_summary = {
        "futureInjuryRowsKnown": legacy_rows_known,
        "inputKeys": legacy_keys,
        "convertedToEditions": False,
        "usedAsClearingEvidence": False,
        "note": ("legacy inputs are inventoried but never converted to report "
                 "editions or treated as clearing evidence"),
    }

    if games is not None:
        schedule_games = []
        for item in games:
            if not isinstance(item, dict):
                continue
            gid = item.get("id") or item.get("gameId") or item.get("game_id")
            if gid is None:
                continue
            schedule_games.append({
                "id": str(gid),
                "date": _text_or_none(item.get("date")),
                "home": _text_or_none(item.get("home")),
                "away": _text_or_none(item.get("away")),
            })
        schedule_source = "explicit_games_argument"
    else:
        schedule_games = saved_schedule_games(db)
        schedule_source = ("saved_schedule_input" if schedule_games
                           else "unavailable_no_saved_schedule")
    schedule_dates = sorted({game["date"] for game in schedule_games
                             if game.get("date")})
    schedule_by_date = defaultdict(list)
    for game in schedule_games:
        if game.get("date"):
            schedule_by_date[game["date"]].append(game)
    report_dates = sorted(date_to_editions)
    issue_report_dates = sorted(date_to_issue_editions)
    all_dates = sorted(set(schedule_dates) | set(report_dates) |
                       set(issue_report_dates))
    by_report_date = []
    covered_dates = []
    missing_dates = []
    unscheduled_dates = []
    for day in all_dates:
        schedule_day = schedule_by_date.get(day, [])
        issue_edition_ids = sorted(date_to_issue_editions.get(day, set()))
        covering_edition_ids = sorted(date_to_editions.get(day, set()))
        scheduled_listed_ids = sorted(game_ids_by_date.get(day, set()))
        covered_games = [game["id"] for game in schedule_day
                         if game["id"] in covered_game_ids]
        submitted_games = [game["id"] for game in schedule_day
                           if game["id"] in submitted_game_ids]
        unreported_games = [game["id"] for game in schedule_day
                            if game["id"] not in covered_game_ids]
        has_schedule = bool(schedule_day)
        has_issue_edition = bool(issue_edition_ids)
        has_covering_edition = bool(covering_edition_ids)
        missing = has_schedule and not has_issue_edition
        if has_schedule and has_issue_edition:
            covered_dates.append(day)
        if missing:
            missing_dates.append(day)
        if has_issue_edition and not has_schedule:
            unscheduled_dates.append(day)
        by_report_date.append({
            "date": day,
            "hasScheduleGames": has_schedule,
            "scheduleGameCount": len(schedule_day),
            "hasReportEdition": has_issue_edition,
            "reportEditionCount": len(issue_edition_ids),
            "reportEditionIds": issue_edition_ids,
            "hasCoveringEdition": has_covering_edition,
            "coveringEditionCount": len(covering_edition_ids),
            "coveringEditionIds": covering_edition_ids,
            "hasEditionGames": bool(scheduled_listed_ids),
            "listedGameIdsInEditions": scheduled_listed_ids,
            "listedScheduleGameCount": len(set(scheduled_listed_ids) &
                                           {game["id"] for game in schedule_day}),
            "coveredScheduleGameCount": len(covered_games),
            "submittedScheduleGameCount": len(submitted_games),
            "unreportedScheduleGameCount": len(unreported_games),
            "missingReportDate": missing,
        })
    schedule_game_ids = {game["id"] for game in schedule_games}
    unreported_schedule_games = [
        game["id"] for game in schedule_games
        if game["id"] not in covered_game_ids
    ]
    schedule_summary = {
        "available": bool(schedule_games),
        "source": schedule_source,
        "gameCount": len(schedule_games),
        "dateCount": len(schedule_dates),
        "coveredScheduleGameCount": len(schedule_game_ids & covered_game_ids),
        "submittedScheduleGameCount": len(schedule_game_ids & submitted_game_ids),
        "unreportedScheduleGameCount": len(unreported_schedule_games),
        "scheduleReportDateCount": len(schedule_dates),
        "coveredReportDateCount": len(covered_dates),
        "missingReportDateCount": len(missing_dates),
        "missingReportDates": missing_dates,
        "coveredReportDates": covered_dates,
        "unscheduledReportDates": unscheduled_dates,
        "editionIssueDatesCovered": issue_report_dates,
        "gameDatesWithReportedGames": sorted(game_ids_by_date),
        "scheduleDatesWithCoveringEditionCount": len(
            set(schedule_dates) & set(date_to_editions)),
        "reportDateCoverageFraction": (
            round(len(covered_dates) / len(schedule_dates), 6)
            if schedule_dates else None),
        "coverageBasis": ("report date coverage counts schedule game dates "
                          "that have a report edition issued on that date; "
                          "an edition issued on an earlier date can list next-"
                          "day games (often NOT YET SUBMITTED) without making "
                          "that next date's report edition present"),
    }
    gaps = {
        "missingReportDates": missing_dates,
        "missingReportDateCount": len(missing_dates),
        "unreportedScheduleGameCount": len(unreported_schedule_games),
        "scheduleSource": schedule_source,
        "note": ("missing report dates are schedule dates with games but no "
                 "stored report edition; they are reported explicitly and never "
                 "filled with fabricated editions"),
    }
    by_source_out = {}
    for source, bucket in sorted(by_source.items()):
        by_source_out[source] = {
            **{key: value for key, value in bucket.items()
               if key != "sourceEditionIds"},
            "sourceEditionIds": sorted(bucket["sourceEditionIds"]),
            "observationCount": observations_by_source_out.get(
                source, {}).get("observations", 0),
        }
    return {
        "contractVersion": CONTRACT_VERSION,
        "generatedAt": _utc_now(),
        "asOf": as_of_iso,
        "availability": availability,
        "scope": ("available_as_of_origin" if as_of_dt is not None
                  else "all_stored_editions"),
        "editions": {
            "total": len(selected),
            "storedTotal": len(all_editions),
            "bySource": by_source_out,
            "publishedRange": {
                "earliest": min(published_values) if published_values else None,
                "latest": max(published_values) if published_values else None,
            },
            "observedRange": {
                "earliest": min(observed_values) if observed_values else None,
                "latest": max(observed_values) if observed_values else None,
            },
            "excluded": {
                "futurePublished": excluded_future,
                "observedAfterOrigin": excluded_observed,
            },
            "conflictVirtualEditions": sum(
                1 for edition in selected if edition.get("from_conflict")),
            "summaries": edition_summaries,
        },
        "observations": {
            "total": observations_total,
            "bySource": observations_by_source_out,
        },
        "teamSubmissions": {
            "totalSlots": slot_totals.get("total", 0),
            "submitted": slot_totals.get("submitted", 0),
            "notYetSubmitted": slot_totals.get("notYetSubmitted", 0),
            "missing": slot_totals.get("missing", 0),
            "conflict": slot_totals.get("conflict", 0),
            "unknown": slot_totals.get("unknown", 0),
        },
        "playerStatuses": {
            "matched": matched_total,
            "unmatched": unmatched_total,
            "unmatchedByMatchStatus": dict(sorted(unmatched_by_status.items())),
        },
        "clears": clears_summary,
        "conflicts": conflicts_summary,
        "rejections": rejections_summary,
        "legacy": legacy_summary,
        "schedule": schedule_summary,
        "byReportDate": by_report_date,
        "reportDates": {
            "schedule": schedule_dates,
            "editionIssueDates": issue_report_dates,
            "reportedPayloadDates": report_dates,
            "covered": covered_dates,
            "missing": missing_dates,
            "unscheduled": unscheduled_dates,
            "gameDatesWithReportedGames": sorted(game_ids_by_date),
        },
        "gaps": gaps,
    }


# ---------------------------------------------------------------------------
# CLI


def _json_default(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, set):
        return sorted(value)
    return str(value)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="NBA injury-report edition history (A14b) coverage/as-of queries")
    parser.add_argument(
        "--db",
        default=str(Path(__file__).resolve().parent.parent / "data" /
                    "player-projections.sqlite3"),
        help="SQLite store path")
    subparsers = parser.add_subparsers(dest="command", required=True)
    coverage_parser = subparsers.add_parser("coverage")
    coverage_parser.add_argument("--as-of", default=None)
    coverage_parser.add_argument(
        "--availability", choices=AVAILABILITY_BASES, default="strict")
    asof_parser = subparsers.add_parser("as-of")
    asof_parser.add_argument("--origin", required=True)
    asof_parser.add_argument("--availability", choices=AVAILABILITY_BASES,
                             default="strict")
    asof_parser.add_argument("--include-legacy", action="store_true")
    asof_parser.add_argument("--player", default=None)
    asof_parser.add_argument("--game", default=None)
    asof_parser.add_argument("--team", default=None)
    subparsers.add_parser("migrate")
    args = parser.parse_args(argv)
    db = sqlite3.connect(args.db, timeout=60)
    try:
        if args.command == "coverage":
            result = coverage_report(db, as_of=args.as_of,
                                     availability=args.availability)
        elif args.command == "as-of":
            if args.player:
                result = player_status_as_of(
                    db, args.player, args.origin,
                    availability=args.availability,
                    include_legacy=args.include_legacy)
            elif args.game and args.team:
                result = team_submission_as_of(
                    db, args.game, args.team, args.origin,
                    availability=args.availability)
            else:
                result = status_as_of(
                    db, args.origin, availability=args.availability,
                    include_legacy=args.include_legacy,
                    game_id=args.game)
        else:
            result = migrate(db)
            db.commit()
    finally:
        db.close()
    print(json.dumps(result, indent=2, sort_keys=True, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
