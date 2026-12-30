"""Final-game coverage, reconciliation and persistent retry backlog (A14a).

This module owns the coverage contract that sits beside the durable
appearance/team revision writer (A13a), the additive quarter/closing merge
(A02a) and the shared result/status classifier (A17a).  Core completeness is
tracked per game and per player as three independent facts:

* ``verified_final`` -- an accepted official final/archive observation for the
  game identity in the latest schedule revision;
* ``box_complete`` -- every appeared player row has complete, reconcilable box
  counts;
* ``dnp_status_complete`` -- every required player has a documented status
  (played or documented DNP/nonappearance) and both teams have status rows.

Period, closing, team-context and discipline evidence are recorded as optional
evidence groups.  Missing optional evidence never makes a game incomplete, but
is surfaced explicitly as optional gaps.  A richer archive row is preserved
when a later box-only official final supplies compatible totals; only a group
whose authoritative totals contradict the old evidence is invalidated.

The persistent backlog stores every incomplete/stale/failed/past-due game and
normal refresh processes a bounded batch (default 12) per call, reporting
truthful pending counts.  Each official-final ingest and each archive season
is committed as one atomic unit (savepoint), with failure provenance persisted
outside the rolled-back unit.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import re
import sqlite3
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from . import closing as closing_model
from . import periods as period_model
from . import result_evidence
from . import revision_store
from . import sources
from . import utc_order

CONTRACT_VERSION = "b02-final-coverage-history-2"
LEGACY_CONTRACT_VERSION = "a14a-final-coverage-1"
LEGACY_SCHEMA_VERSION = 1
LEGACY_MIGRATION_NAME = "a14a_final_coverage"
SCHEMA_VERSION = 2
MIGRATION_NAME = "b02_final_coverage_history"
DEFAULT_BATCH_LIMIT = 12
RECHECK_WINDOW_DAYS = None  # optional age bound for complete-final revalidation

OFFICIAL_FINAL_SOURCE = "nba_final_box"
ARCHIVE_SOURCE = "billmill-nba-archive"
FINAL_SOURCE_ARCHIVE = "archive"
VERIFIED_FINAL_SOURCES = frozenset({OFFICIAL_FINAL_SOURCE, FINAL_SOURCE_ARCHIVE})

# D31 physical participation and starter-evidence contract.  Official NBA box
# scores record exact minutes/seconds and real saved team-games sum to
# 240/265/290 (regulation/1OT/2OT); the tolerance below only absorbs rounded
# minute reporting rather than missing players.  Each team fields five players
# at all times, so a regulation game has 5 * 48 = 240 player-minutes per team
# and each additional overtime period adds 5 * 5 = 25.
PARTICIPATION_POLICY_VERSION = "d31-team-participation-1"
GAME_REGULATION_PERIODS = 4
GAME_REGULATION_MINUTES = 48.0
GAME_OVERTIME_MINUTES = 5.0
TEAM_PLAYERS_ON_COURT = 5
NBA_STARTERS_PER_TEAM = 5
PLAYER_MINUTES_TOLERANCE = 0.5
TEAM_MINUTES_TOLERANCE = 2.0
STARTER_STATUS_VERIFIED = "verified"
STARTER_STATUS_PARTIAL = "partial"
STARTER_STATUS_MISSING = "missing"
STARTER_STATUS_MALFORMED = "malformed"
STARTER_STATUS_CONFLICT = "conflict"
STARTER_STATUS_NOT_APPLICABLE = "not_applicable"
_MISSING = object()

COVERAGE_COMPLETE = "complete"
COVERAGE_INCOMPLETE = "incomplete"
COVERAGE_STALE = "stale"
COVERAGE_FAILED = "failed"
COVERAGE_POSTPONED = "postponed"
COVERAGE_CANCELLED = "cancelled"
COVERAGE_SCHEDULED = "scheduled"

BACKLOG_PENDING = "pending"
BACKLOG_RESOLVED = "resolved"
BACKLOG_POSTPONED = "postponed"
BACKLOG_CANCELLED = "cancelled"
BACKLOG_NOT_DUE = "not_due"

CORE_BOX_FIELDS = ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                   "oreb", "dreb", "ast", "stl", "blk", "tov", "pf")


class FinalCoverageError(ValueError):
    """Explicit validation/ingest failure with a stable machine code."""

    def __init__(self, code, message, *, details=None):
        super().__init__(message)
        self.code = str(code)
        self.details = details or {}


# ---------------------------------------------------------------------------
# Small serialization/timestamp helpers
# ---------------------------------------------------------------------------

def _timestamp(value, label="now"):
    if value is None:
        parsed = datetime.now(timezone.utc).replace(microsecond=0)
    elif isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _now_pair(value):
    parsed = _timestamp(value)
    return parsed, parsed.isoformat()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str)


def _payload_hash(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _json_list(value):
    if isinstance(value, list):
        return list(value)
    if isinstance(value, tuple):
        return list(value)
    if value is None:
        return []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except Exception:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def _json_dict(value):
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except Exception:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def _unique(items):
    result = []
    for item in items or ():
        if item is None:
            continue
        text = str(item)
        if text and text not in result:
            result.append(text)
    return result


def _unpack_body(body):
    if isinstance(body, dict):
        return dict(body)
    if isinstance(body, (bytes, bytearray, memoryview)):
        raw = bytes(body)
        try:
            raw = gzip.decompress(raw)
        except Exception:
            pass
        return json.loads(raw.decode())
    if isinstance(body, str):
        try:
            return json.loads(body)
        except Exception:
            return json.loads(gzip.decompress(body.encode()).decode())
    return None


def _number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _integer(value):
    number = _number(value)
    if number is None or number != int(number):
        return None
    return int(number)


def _commit(db):
    try:
        db.commit()
    except sqlite3.Error:
        pass


def _rows_as_dicts(cursor):
    columns = [description[0] for description in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def _one_dict(cursor):
    columns = [description[0] for description in cursor.description]
    row = cursor.fetchone()
    return dict(zip(columns, row)) if row is not None else None


def _replace_row(db, table, data):
    columns = list(data)
    db.execute(
        f"INSERT OR REPLACE INTO {table} ({','.join(columns)}) "
        f"VALUES ({','.join('?' for _ in columns)})",
        [data[column] for column in columns])


@contextmanager
def _unit_savepoint(db, name):
    db.execute(f"SAVEPOINT {name}")
    try:
        yield
    except BaseException:
        try:
            db.execute(f"ROLLBACK TO SAVEPOINT {name}")
            db.execute(f"RELEASE SAVEPOINT {name}")
        except sqlite3.Error:
            pass
        raise
    else:
        db.execute(f"RELEASE SAVEPOINT {name}")


# ---------------------------------------------------------------------------
# Idempotent migration
# ---------------------------------------------------------------------------

SCHEMA_STATEMENTS = (
    """CREATE TABLE IF NOT EXISTS final_coverage_migrations (
        version INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        applied_at TEXT NOT NULL,
        details TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS final_game_coverage (
        game TEXT PRIMARY KEY,
        season TEXT,
        date TEXT,
        tipoff TEXT,
        week INTEGER,
        home_team TEXT,
        away_team TEXT,
        teams_inferred INTEGER NOT NULL DEFAULT 0,
        scheduled_status INTEGER NOT NULL DEFAULT 0,
        schedule_state TEXT,
        schedule_status_text TEXT,
        schedule_revision_id TEXT,
        schedule_source TEXT,
        schedule_known_from TEXT,
        finalized INTEGER NOT NULL DEFAULT 0,
        final_status TEXT,
        verified_final INTEGER NOT NULL DEFAULT 0,
        box_complete INTEGER NOT NULL DEFAULT 0,
        dnp_status_complete INTEGER NOT NULL DEFAULT 0,
        player_coverage_complete INTEGER NOT NULL DEFAULT 0,
        coverage_status TEXT NOT NULL DEFAULT 'scheduled',
        stale INTEGER NOT NULL DEFAULT 0,
        stale_reason TEXT,
        required_players TEXT NOT NULL DEFAULT '[]',
        available_players TEXT NOT NULL DEFAULT '[]',
        missing_players TEXT NOT NULL DEFAULT '[]',
        unresolved_reasons TEXT NOT NULL DEFAULT '[]',
        final_source TEXT,
        final_revision TEXT,
        final_known_from TEXT,
        final_observed_at TEXT,
        final_payload_hash TEXT,
        period_status TEXT,
        closing_status TEXT,
        discipline_status TEXT,
        team_evidence_status TEXT,
        optional_gaps TEXT NOT NULL DEFAULT '[]',
        evidence_summary TEXT NOT NULL DEFAULT '{}',
        attempts INTEGER NOT NULL DEFAULT 0,
        last_attempt_at TEXT,
        last_success_at TEXT,
        last_error TEXT,
        first_observed_at TEXT,
        updated_at TEXT
    )""",
    """CREATE INDEX IF NOT EXISTS final_game_coverage_status
        ON final_game_coverage(coverage_status, final_source, date)""",
    """CREATE TABLE IF NOT EXISTS final_player_coverage (
        game TEXT NOT NULL,
        player TEXT NOT NULL,
        team TEXT,
        opponent TEXT,
        required INTEGER NOT NULL DEFAULT 1,
        available INTEGER NOT NULL DEFAULT 0,
        status TEXT,
        status_source TEXT,
        status_raw TEXT,
        status_canonical TEXT,
        status_documented INTEGER NOT NULL DEFAULT 0,
        status_complete INTEGER NOT NULL DEFAULT 0,
        result_state TEXT,
        appearance_revision TEXT,
        box_complete INTEGER NOT NULL DEFAULT 0,
        box_source TEXT,
        box_known_from TEXT,
        period_status TEXT,
        closing_status TEXT,
        discipline_status TEXT,
        unresolved_reason TEXT,
        evidence_fingerprint TEXT,
        observed_at TEXT,
        updated_at TEXT,
        PRIMARY KEY(game, player)
    ) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS final_player_coverage_player
        ON final_player_coverage(player)""",
    """CREATE TABLE IF NOT EXISTS final_source_observations (
        unit_id TEXT PRIMARY KEY,
        game TEXT,
        season TEXT,
        kind TEXT NOT NULL,
        source TEXT NOT NULL,
        status TEXT NOT NULL,
        observation_state TEXT,
        source_revision TEXT,
        payload_hash TEXT,
        observed_at TEXT,
        known_from TEXT,
        available_at TEXT,
        required_partitions TEXT NOT NULL DEFAULT '[]',
        available_partitions TEXT NOT NULL DEFAULT '[]',
        missing_partitions TEXT NOT NULL DEFAULT '[]',
        row_count INTEGER,
        attempts INTEGER NOT NULL DEFAULT 0,
        error TEXT,
        details TEXT,
        last_success_revision TEXT,
        last_success_payload_hash TEXT,
        last_success_known_from TEXT,
        last_success_at TEXT,
        first_attempt_at TEXT,
        last_attempt_at TEXT,
        updated_at TEXT
    )""",
    """CREATE INDEX IF NOT EXISTS final_source_observations_game
        ON final_source_observations(game, status)""",
    """CREATE TABLE IF NOT EXISTS final_retry_backlog (
        game TEXT PRIMARY KEY,
        season TEXT,
        date TEXT,
        state TEXT NOT NULL DEFAULT 'pending',
        reason TEXT,
        reasons TEXT NOT NULL DEFAULT '[]',
        priority INTEGER NOT NULL DEFAULT 0,
        priority_class TEXT,
        requires_official_final INTEGER NOT NULL DEFAULT 1,
        required_players TEXT NOT NULL DEFAULT '[]',
        available_players TEXT NOT NULL DEFAULT '[]',
        attempts INTEGER NOT NULL DEFAULT 0,
        first_pending_at TEXT,
        last_attempt_at TEXT,
        last_error TEXT,
        updated_at TEXT,
        resolved_at TEXT,
        resolution TEXT
    )""",
    """CREATE INDEX IF NOT EXISTS final_retry_backlog_state_priority
        ON final_retry_backlog(state, priority DESC, date DESC)""",
    """CREATE TABLE IF NOT EXISTS final_game_coverage_revisions (
        game TEXT NOT NULL,
        available_from TEXT NOT NULL,
        available_until TEXT,
        state_revision TEXT NOT NULL,
        state_digest TEXT NOT NULL,
        player_manifest_digest TEXT,
        change_reason TEXT,
        change_details TEXT NOT NULL DEFAULT '{}',
        season TEXT,
        date TEXT,
        tipoff TEXT,
        week INTEGER,
        home_team TEXT,
        away_team TEXT,
        teams_inferred INTEGER NOT NULL DEFAULT 0,
        scheduled_status INTEGER NOT NULL DEFAULT 0,
        schedule_state TEXT,
        schedule_status_text TEXT,
        finalized INTEGER NOT NULL DEFAULT 0,
        final_status TEXT,
        verified_final INTEGER NOT NULL DEFAULT 0,
        stale INTEGER NOT NULL DEFAULT 0,
        stale_reason TEXT,
        box_complete INTEGER NOT NULL DEFAULT 0,
        dnp_status_complete INTEGER NOT NULL DEFAULT 0,
        player_coverage_complete INTEGER NOT NULL DEFAULT 0,
        coverage_status TEXT,
        required_players TEXT NOT NULL DEFAULT '[]',
        available_players TEXT NOT NULL DEFAULT '[]',
        missing_players TEXT NOT NULL DEFAULT '[]',
        unresolved_reasons TEXT NOT NULL DEFAULT '[]',
        final_source TEXT,
        final_revision TEXT,
        final_known_from TEXT,
        final_observed_at TEXT,
        final_payload_hash TEXT,
        period_status TEXT,
        closing_status TEXT,
        discipline_status TEXT,
        team_evidence_status TEXT,
        optional_gaps TEXT NOT NULL DEFAULT '[]',
        source TEXT,
        source_revision TEXT,
        payload_hash TEXT,
        observed_at TEXT,
        legacy INTEGER NOT NULL DEFAULT 0,
        availability_known INTEGER NOT NULL DEFAULT 1,
        availability_basis TEXT,
        recorded_at TEXT,
        PRIMARY KEY (game, available_from)
    ) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS final_game_coverage_revisions_until
        ON final_game_coverage_revisions(game, available_until)""",
    """CREATE TABLE IF NOT EXISTS final_player_coverage_revisions (
        game TEXT NOT NULL,
        player TEXT NOT NULL,
        available_from TEXT NOT NULL,
        available_until TEXT,
        state_revision TEXT NOT NULL,
        state_digest TEXT NOT NULL,
        change_reason TEXT,
        change_details TEXT NOT NULL DEFAULT '{}',
        team TEXT,
        opponent TEXT,
        required INTEGER NOT NULL DEFAULT 1,
        available INTEGER NOT NULL DEFAULT 0,
        status TEXT,
        status_source TEXT,
        status_raw TEXT,
        status_canonical TEXT,
        status_documented INTEGER NOT NULL DEFAULT 0,
        status_complete INTEGER NOT NULL DEFAULT 0,
        result_state TEXT,
        appearance_revision TEXT,
        box_complete INTEGER NOT NULL DEFAULT 0,
        box_source TEXT,
        box_known_from TEXT,
        period_status TEXT,
        closing_status TEXT,
        discipline_status TEXT,
        unresolved_reason TEXT,
        evidence_fingerprint TEXT,
        row_manifest_hash TEXT,
        verified_final INTEGER NOT NULL DEFAULT 0,
        source TEXT,
        source_revision TEXT,
        payload_hash TEXT,
        observed_at TEXT,
        legacy INTEGER NOT NULL DEFAULT 0,
        availability_known INTEGER NOT NULL DEFAULT 1,
        availability_basis TEXT,
        recorded_at TEXT,
        PRIMARY KEY (game, player, available_from)
    ) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS final_player_coverage_revisions_player
        ON final_player_coverage_revisions(player, available_from)""",
    """CREATE TABLE IF NOT EXISTS final_coverage_conflicts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        kind TEXT NOT NULL,
        game TEXT,
        player TEXT,
        available_from TEXT,
        existing_state_revision TEXT,
        existing_digest TEXT,
        incoming_digest TEXT,
        source TEXT,
        source_revision TEXT,
        payload_hash TEXT,
        detail TEXT,
        recorded_at TEXT
    )""",
)


def migrate(db, *, applied_at=None):
    """Create the coverage tables/indexes idempotently, preserving rows.

    Version 2 adds chronological game/player coverage-state revisions with
    half-open availability intervals.  Legacy version-1 rows are backfilled
    once with explicit legacy/unknown availability flags; repeated migration
    never duplicates or rewrites history.
    """
    for statement in SCHEMA_STATEMENTS:
        db.execute(statement)
    stamp = _now_pair(applied_at)[1]
    legacy_row = db.execute(
        "SELECT version FROM final_coverage_migrations WHERE version=?",
        (LEGACY_SCHEMA_VERSION,)).fetchone()
    if legacy_row is None:
        db.execute(
            """INSERT INTO final_coverage_migrations
               (version,name,applied_at,details) VALUES (?,?,?,?)""",
            (LEGACY_SCHEMA_VERSION, LEGACY_MIGRATION_NAME, stamp,
             _dumps({"contractVersion": LEGACY_CONTRACT_VERSION,
                     "tables": ["final_game_coverage",
                                "final_player_coverage",
                                "final_source_observations",
                                "final_retry_backlog"]})))
    existing = db.execute(
        "SELECT version FROM final_coverage_migrations WHERE version=?",
        (SCHEMA_VERSION,)).fetchone()
    if existing is not None:
        return {"applied": False, "version": SCHEMA_VERSION,
                "name": MIGRATION_NAME}
    backfill = _backfill_legacy_coverage_revisions(db, applied_stamp=stamp)
    db.execute(
        """INSERT INTO final_coverage_migrations
           (version,name,applied_at,details) VALUES (?,?,?,?)""",
        (SCHEMA_VERSION, MIGRATION_NAME, stamp,
         _dumps({"contractVersion": CONTRACT_VERSION,
                 "tables": ["final_game_coverage",
                            "final_player_coverage",
                            "final_source_observations",
                            "final_retry_backlog",
                            "final_game_coverage_revisions",
                            "final_player_coverage_revisions",
                            "final_coverage_conflicts"],
                 "backfill": backfill})))
    return {"applied": True, "version": SCHEMA_VERSION,
            "name": MIGRATION_NAME, "appliedAt": stamp,
            "backfilled": backfill}


def _table_exists(db, name):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,)).fetchone() is not None


# ---------------------------------------------------------------------------
# Public row templates / loaders
# ---------------------------------------------------------------------------

GAME_COVERAGE_COLUMNS = (
    "game", "season", "date", "tipoff", "week", "home_team", "away_team",
    "teams_inferred", "scheduled_status", "schedule_state", "schedule_status_text",
    "schedule_revision_id", "schedule_source", "schedule_known_from",
    "finalized", "final_status", "verified_final", "box_complete",
    "dnp_status_complete", "player_coverage_complete", "coverage_status",
    "stale", "stale_reason", "required_players", "available_players",
    "missing_players", "unresolved_reasons", "final_source", "final_revision",
    "final_known_from", "final_observed_at", "final_payload_hash",
    "period_status", "closing_status", "discipline_status",
    "team_evidence_status", "optional_gaps", "evidence_summary", "attempts",
    "last_attempt_at", "last_success_at", "last_error", "first_observed_at",
    "updated_at",
)


def _coverage_row(**overrides):
    row = {
        "game": None, "season": None, "date": None, "tipoff": None, "week": None,
        "home_team": None, "away_team": None, "teams_inferred": 0,
        "scheduled_status": 0, "schedule_state": None, "schedule_status_text": None,
        "schedule_revision_id": None, "schedule_source": None,
        "schedule_known_from": None, "finalized": 0, "final_status": None,
        "verified_final": 0, "box_complete": 0, "dnp_status_complete": 0,
        "player_coverage_complete": 0, "coverage_status": COVERAGE_SCHEDULED,
        "stale": 0, "stale_reason": None, "required_players": "[]",
        "available_players": "[]", "missing_players": "[]",
        "unresolved_reasons": "[]", "final_source": None, "final_revision": None,
        "final_known_from": None, "final_observed_at": None,
        "final_payload_hash": None, "period_status": None, "closing_status": None,
        "discipline_status": None, "team_evidence_status": None,
        "optional_gaps": "[]", "evidence_summary": "{}", "attempts": 0,
        "last_attempt_at": None, "last_success_at": None, "last_error": None,
        "first_observed_at": None, "updated_at": None,
    }
    row.update(overrides)
    return row


def _coverage_from_existing(existing):
    row = _coverage_row()
    if existing:
        for key in GAME_COVERAGE_COLUMNS:
            if key in existing:
                row[key] = existing[key]
    return row


PLAYER_COVERAGE_COLUMNS = (
    "game", "player", "team", "opponent", "required", "available", "status",
    "status_source", "status_raw", "status_canonical", "status_documented",
    "status_complete", "result_state", "appearance_revision", "box_complete",
    "box_source", "box_known_from", "period_status", "closing_status",
    "discipline_status", "unresolved_reason", "evidence_fingerprint",
    "observed_at", "updated_at",
)


def _observation_row(**overrides):
    row = {
        "unit_id": None, "game": None, "season": None, "kind": None,
        "source": None, "status": "failed", "observation_state": None,
        "source_revision": None, "payload_hash": None, "observed_at": None,
        "known_from": None, "available_at": None, "required_partitions": "[]",
        "available_partitions": "[]", "missing_partitions": "[]",
        "row_count": None, "attempts": 0, "error": None, "details": None,
        "last_success_revision": None, "last_success_payload_hash": None,
        "last_success_known_from": None, "last_success_at": None,
        "first_attempt_at": None, "last_attempt_at": None, "updated_at": None,
    }
    row.update(overrides)
    return row


def _backlog_row(**overrides):
    row = {
        "game": None, "season": None, "date": None, "state": BACKLOG_PENDING,
        "reason": None, "reasons": "[]", "priority": 0, "priority_class": None,
        "requires_official_final": 1, "required_players": "[]",
        "available_players": "[]", "attempts": 0, "first_pending_at": None,
        "last_attempt_at": None, "last_error": None, "updated_at": None,
        "resolved_at": None, "resolution": None,
    }
    row.update(overrides)
    return row


def load_coverage(db, game_id):
    if not _table_exists(db, "final_game_coverage"):
        return None
    return _one_dict(db.execute(
        "SELECT * FROM final_game_coverage WHERE game=?", (str(game_id),)))


def load_backlog(db, game_id):
    if not _table_exists(db, "final_retry_backlog"):
        return None
    return _one_dict(db.execute(
        "SELECT * FROM final_retry_backlog WHERE game=?", (str(game_id),)))


def load_observation(db, unit_id):
    if not _table_exists(db, "final_source_observations"):
        return None
    return _one_dict(db.execute(
        "SELECT * FROM final_source_observations WHERE unit_id=?",
        (str(unit_id),)))


def _load_all_coverage(db):
    if not _table_exists(db, "final_game_coverage"):
        return {}
    return {row["game"]: row for row in _rows_as_dicts(db.execute(
        "SELECT * FROM final_game_coverage ORDER BY game"))}


def _load_all_player_coverage(db):
    if not _table_exists(db, "final_player_coverage"):
        return {}
    grouped = defaultdict(dict)
    for row in _rows_as_dicts(db.execute(
            "SELECT * FROM final_player_coverage ORDER BY game, player")):
        grouped[row["game"]][row["player"]] = row
    return grouped


def _load_all_backlog(db):
    if not _table_exists(db, "final_retry_backlog"):
        return {}
    return {row["game"]: row for row in _rows_as_dicts(db.execute(
        "SELECT * FROM final_retry_backlog ORDER BY game"))}


def _load_game_rows(db, game_id):
    """Return current appearance rows for one game keyed by player."""
    rows = {}
    known = {}
    for player, body in db.execute(
            "SELECT player, body FROM appearances WHERE game=? ORDER BY player",
            (str(game_id),)):
        try:
            row = _unpack_body(body)
        except Exception:
            continue
        if not isinstance(row, dict):
            continue
        row = dict(row)
        row.setdefault("game", str(game_id))
        row.setdefault("player", str(player))
        rows[str(player)] = row
    for player, known_from in db.execute(
            "SELECT player, known_from FROM appearances WHERE game=?",
            (str(game_id),)):
        known[str(player)] = known_from
    return rows, known


# ---------------------------------------------------------------------------
# Schedule identity / status normalization
# ---------------------------------------------------------------------------

def _flag(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "p",
                                         "postponed", "cancelled", "canceled"}
    return bool(value)


def normalize_schedule_game(game):
    """Normalize parsed schedule or forecastable game dicts stably."""
    if not isinstance(game, dict):
        raise ValueError("schedule game must be a mapping")
    raw_id = game.get("gameId", game.get("id", game.get("game_id")))
    if raw_id is None or str(raw_id).strip() == "":
        raise ValueError("schedule game lacks gameId/id")
    game_id = str(raw_id)
    home_team = game.get("homeTeamId")
    away_team = game.get("awayTeamId")
    if home_team is None and isinstance(game.get("homeTeam"), dict):
        home_team = game["homeTeam"].get("teamId")
    if away_team is None and isinstance(game.get("awayTeam"), dict):
        away_team = game["awayTeam"].get("teamId")
    home = game.get("home")
    away = game.get("away")
    if home is None and isinstance(game.get("homeTeam"), dict):
        home = game["homeTeam"].get("teamTricode")
    if away is None and isinstance(game.get("awayTeam"), dict):
        away = game["awayTeam"].get("teamTricode")
    raw_tipoff = (game.get("tipoff") or game.get("scheduledTipoff")
                  or game.get("gameDateTimeUTC") or game.get("verifiedTipoff"))
    tipoff = None
    if raw_tipoff:
        try:
            tipoff = _timestamp(raw_tipoff).isoformat()
        except Exception:
            tipoff = str(raw_tipoff)
    date_text = game.get("date")
    if not date_text:
        est = str(game.get("gameDateEst") or "")
        date_text = est[:10] if est else None
    if not date_text and tipoff:
        date_text = _timestamp(tipoff).date().isoformat()
    marker = str(game.get("postponedStatus") or "").strip().upper()
    status_text = str(
        game.get("statusText") or game.get("status_text") or "").strip()
    label = status_text.casefold()
    postponed = (bool(game.get("postponed")) or marker in {"P", "POSTPONED"}
                 or label in {"postponed", "postponed game"})
    cancelled = (bool(game.get("cancelled") or game.get("canceled"))
                 or marker in {"C", "CANC", "CANCELLED", "CANCELED"}
                 or "CANCEL" in status_text.upper()
                 or label in {"cancelled", "canceled"})
    try:
        status = int(game.get("status", game.get("gameStatus")) or 0)
    except (TypeError, ValueError):
        status = 0
    if cancelled:
        state = COVERAGE_CANCELLED
    elif postponed:
        state = COVERAGE_POSTPONED
    elif status == 3:
        state = "final"
    elif status == 2:
        state = "in_progress"
    elif status == 1:
        state = COVERAGE_SCHEDULED
    else:
        state = "unknown"
    return {
        "id": game_id,
        "date": str(date_text)[:10] if date_text else None,
        "tipoff": tipoff,
        "week": game.get("week", game.get("weekNumber")),
        "status": status,
        "status_text": status_text or None,
        "state": state,
        "home_team": str(home_team) if home_team not in (None, "") else None,
        "away_team": str(away_team) if away_team not in (None, "") else None,
        "home": str(home) if home not in (None, "") else None,
        "away": str(away) if away not in (None, "") else None,
        "postponed": postponed,
        "cancelled": cancelled,
        "rescheduled": bool(game.get("rescheduled")),
        "replaces_game": (str(game.get("replacesGameId"))
                          if game.get("replacesGameId") is not None else None),
        "source": game.get("source") or "nba_official_schedule",
        "season": (str(game.get("season")) if game.get("season") is not None
                   else None),
    }


def _schedule_games_from_db(db, season=None, cutoff=None):
    try:
        from . import schedule as schedule_model
        revision = schedule_model.latest_schedule_revision(
            db, season=season, cutoff=cutoff)
    except Exception:
        revision = None
    if not revision:
        return []
    return list((revision.get("payload") or {}).get("games") or [])


# ---------------------------------------------------------------------------
# Row/status/evidence evaluation
# ---------------------------------------------------------------------------

def _duration_summary(periods, *, status, source, period=None, reason=None):
    periods = int(periods)
    duration = (GAME_REGULATION_MINUTES
                + (periods - GAME_REGULATION_PERIODS) * GAME_OVERTIME_MINUTES)
    return {
        "policyVersion": PARTICIPATION_POLICY_VERSION,
        "periods": periods,
        "period": periods if period is None else period,
        "overtimePeriods": max(0, periods - GAME_REGULATION_PERIODS),
        "durationMinutes": duration,
        "maxPlayerMinutes": duration + PLAYER_MINUTES_TOLERANCE,
        "expectedTeamMinutes": TEAM_PLAYERS_ON_COURT * duration,
        "teamMinutesTolerance": TEAM_MINUTES_TOLERANCE,
        "playerMinutesTolerance": PLAYER_MINUTES_TOLERANCE,
        "expectedStartersPerTeam": NBA_STARTERS_PER_TEAM,
        "status": status,
        "source": source,
        "reason": reason,
    }


def _parse_game_period(value):
    """Parse verified game period evidence; never infer periods from totals."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, "missing", "period_missing"
    if isinstance(value, bool):
        return None, "invalid", "period_malformed"
    if isinstance(value, int):
        period = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None, "invalid", "period_malformed"
        period = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not re.fullmatch(r"\d+", text):
            return None, "invalid", "period_malformed"
        period = int(text)
    else:
        return None, "invalid", "period_malformed"
    if period < GAME_REGULATION_PERIODS:
        return None, "invalid", "period_malformed"
    return period, "verified", None


def _duration_from_official_game(game):
    raw = None
    if isinstance(game, dict):
        for key in ("period", "gamePeriod", "currentPeriod"):
            if key in game and game.get(key) not in (None, ""):
                raw = game.get(key)
                break
    period, status, reason = _parse_game_period(raw)
    if status == "missing":
        return _duration_summary(
            GAME_REGULATION_PERIODS, status="assumed_regulation",
            source="official_default_regulation", reason="period_missing")
    if status == "invalid":
        return _duration_summary(
            GAME_REGULATION_PERIODS, status="invalid",
            source="official_period", reason=reason)
    return _duration_summary(
        period, status="verified", source="official_period", period=period)


def _duration_from_rows(rows):
    """Derive duration evidence from stored/official/archive row evidence."""
    values = list(rows.values()) if isinstance(rows, dict) else list(rows or ())
    periods_values = []
    quarter_ot = False
    quarter_regulation = False
    for row in values:
        if not isinstance(row, dict):
            continue
        for key in ("gamePeriods", "gamePeriod"):
            if key in row and row.get(key) not in (None, ""):
                parsed, status, _ = _parse_game_period(row.get(key))
                if status == "verified":
                    periods_values.append(parsed)
        closing = row.get("closing")
        if isinstance(closing, dict) and closing.get("reconciled") is True:
            periods = closing.get("periods")
            if (isinstance(periods, int) and not isinstance(periods, bool)
                    and periods >= GAME_REGULATION_PERIODS):
                periods_values.append(periods)
            else:
                overtime = closing.get("overtimePeriods")
                if isinstance(overtime, list) and all(
                        isinstance(item, int) and not isinstance(item, bool)
                        for item in overtime):
                    periods_values.append(
                        GAME_REGULATION_PERIODS + len(overtime))
        quarter = row.get("quarter")
        if isinstance(quarter, list) and len(quarter) >= GAME_REGULATION_PERIODS:
            try:
                reg_seconds = sum(
                    float(cell.get("seconds") or 0)
                    for cell in quarter[:GAME_REGULATION_PERIODS]
                    if isinstance(cell, dict))
                ot_seconds = sum(
                    float(cell.get("seconds") or 0)
                    for cell in quarter[GAME_REGULATION_PERIODS:]
                    if isinstance(cell, dict))
            except (TypeError, ValueError):
                reg_seconds = ot_seconds = 0.0
            if ot_seconds > 0:
                quarter_ot = True
            if reg_seconds > 0:
                quarter_regulation = True
    if periods_values:
        periods = max(periods_values)
        return _duration_summary(
            periods, status="verified", source="row_duration_evidence")
    if quarter_ot:
        return _duration_summary(
            GAME_REGULATION_PERIODS + 1, status="verified",
            source="verified_quarter_overtime_exposure")
    if quarter_regulation:
        return _duration_summary(
            GAME_REGULATION_PERIODS, status="verified",
            source="verified_quarter_regulation")
    return _duration_summary(
        GAME_REGULATION_PERIODS, status="assumed_regulation",
        source="default_regulation", reason="duration_evidence_missing")


def _row_is_played(row):
    """Best-effort played predicate used before full row classification."""
    if not isinstance(row, dict):
        return False
    canonical = str(row.get("statusCanonical") or "").strip().lower()
    if canonical == "played":
        return True
    if canonical == "dnp":
        return False
    raw = row.get("statusRaw")
    if raw is None:
        raw = row.get("status")
    if str(raw).strip().lower() in {"dnp", "0", "false"}:
        return False
    if str(raw).strip().lower() in {"played", "1", "true"}:
        return True
    played = row.get("played")
    if played is None:
        played = row.get("statusPlayedFlag")
    if played is True:
        return True
    if played is False:
        return False
    return False


_STARTER_ROW_KEYS = (
    "starter", "starterSource", "starterRaw", "starterFallback",
    "starterCurrentSource", "starterWithheld", "starterConflict",
    "starterMalformed", "starterInheritedFromKnownFrom",
    "starterPriorEvidenceWithheld")


def _starter_flag_for_row(row):
    """Return (evidence status, boolean value or None) for one played row.

    A plain boolean ``starter`` value is a verified current-source flag.
    Withheld/conflict/fallback/malformed states are explicit markers; an
    absent key is missing evidence (never a negative flag); a populated
    non-boolean value is a malformed flag.
    """
    if not isinstance(row, dict):
        return STARTER_STATUS_MISSING, None
    marker = str(row.get("starterEvidenceStatus") or "").strip().lower()
    if row.get("starterConflict") or marker == STARTER_STATUS_CONFLICT:
        return STARTER_STATUS_CONFLICT, None
    if row.get("starterMalformed") or marker == STARTER_STATUS_MALFORMED:
        return STARTER_STATUS_MALFORMED, None
    if (row.get("starterFallback") or marker == "fallback"
            or row.get("starterCurrentSource") is False):
        value = row.get("starter") if isinstance(row.get("starter"), bool) else None
        if value is None:
            return STARTER_STATUS_MISSING, None
        return "fallback", value
    if isinstance(row.get("starter"), bool):
        return STARTER_STATUS_VERIFIED, row["starter"]
    if "starter" in row and row.get("starter") is not None:
        return STARTER_STATUS_MALFORMED, None
    return STARTER_STATUS_MISSING, None


def _team_starter_entry(team, entries):
    """Evaluate starter flags for one team's played rows."""
    verified_players = []
    fallback_players = []
    missing_players = []
    malformed_players = []
    conflict_players = []
    true_values = []
    for player, row in entries:
        status, value = _starter_flag_for_row(row)
        if status == STARTER_STATUS_CONFLICT:
            conflict_players.append(player)
            if isinstance(row.get("starterRaw"), bool) and row["starterRaw"]:
                true_values.append(player)
        elif status == STARTER_STATUS_MALFORMED:
            malformed_players.append(player)
        elif status == "fallback":
            fallback_players.append(player)
            if value is True:
                true_values.append(player)
        elif status == STARTER_STATUS_VERIFIED:
            verified_players.append(player)
            if value is True:
                true_values.append(player)
        else:
            missing_players.append(player)
    count = len(true_values)
    if conflict_players:
        status = STARTER_STATUS_CONFLICT
        conflict = True
        current_complete = False
        withheld = sorted(conflict_players)
    elif malformed_players:
        status = STARTER_STATUS_MALFORMED
        conflict = False
        current_complete = False
        withheld = sorted(malformed_players)
    elif fallback_players or missing_players:
        status = (STARTER_STATUS_PARTIAL
                  if (verified_players or fallback_players)
                  else STARTER_STATUS_MISSING)
        conflict = False
        current_complete = False
        withheld = []
    elif entries and len(verified_players) == len(entries):
        if count == NBA_STARTERS_PER_TEAM:
            status = STARTER_STATUS_VERIFIED
            conflict = False
            current_complete = True
            withheld = []
        else:
            status = STARTER_STATUS_CONFLICT
            conflict = True
            current_complete = False
            withheld = sorted(verified_players)
    else:
        status = STARTER_STATUS_MISSING
        conflict = False
        current_complete = False
        withheld = []
    return {
        "team": str(team),
        "status": status,
        "conflict": bool(conflict),
        "starterCount": count,
        "expectedStarters": NBA_STARTERS_PER_TEAM,
        "playedPlayers": len(entries),
        "verifiedFlagPlayers": sorted(verified_players),
        "fallbackPlayers": sorted(fallback_players),
        "missingPlayers": sorted(missing_players),
        "malformedPlayers": sorted(malformed_players),
        "withheldPlayers": withheld,
        "currentSourceComplete": bool(current_complete),
        "currentSourceStarterCount": (
            sum(1 for player, row in entries
                if player in verified_players and row.get("starter") is True)
            if verified_players else 0),
        "source": None,
    }


def _aggregate_starter_status(entries_by_team):
    statuses = [entry.get("status") for entry in entries_by_team.values()]
    if not statuses:
        return STARTER_STATUS_MISSING
    if STARTER_STATUS_CONFLICT in statuses:
        return STARTER_STATUS_CONFLICT
    if STARTER_STATUS_MALFORMED in statuses:
        return STARTER_STATUS_MALFORMED
    if all(status == STARTER_STATUS_VERIFIED for status in statuses):
        return STARTER_STATUS_VERIFIED
    if all(status == STARTER_STATUS_MISSING for status in statuses):
        return STARTER_STATUS_MISSING
    return STARTER_STATUS_PARTIAL


def _starter_summary_from_items(players, rows, teams, *, source=None):
    """Compact starter evidence diagnostic for coverage rows."""
    entries_by_team = {}
    for team in teams or ():
        team_key = str(team)
        entries = []
        for item in players:
            if (item.get("team") == team_key
                    and item.get("status_canonical") == "played"):
                player = str(item.get("player"))
                entries.append((player, rows.get(player) or {}))
        entry = _team_starter_entry(team_key, entries)
        entry["source"] = source
        entries_by_team[team_key] = entry
    status = _aggregate_starter_status(entries_by_team)
    conflicts = sorted(
        team for team, entry in entries_by_team.items()
        if entry.get("conflict"))
    malformed = sorted(
        team for team, entry in entries_by_team.items()
        if entry.get("status") == STARTER_STATUS_MALFORMED)
    fallback = sorted(
        team for team, entry in entries_by_team.items()
        if entry.get("fallbackPlayers"))
    return {
        "policyVersion": PARTICIPATION_POLICY_VERSION,
        "status": status,
        "expectedStarters": NBA_STARTERS_PER_TEAM,
        "conflict": bool(conflicts),
        "conflictTeams": conflicts,
        "malformedTeams": malformed,
        "fallbackTeams": fallback,
        "currentSourceComplete": bool(
            entries_by_team
            and all(entry.get("currentSourceComplete")
                    for entry in entries_by_team.values())),
        "teams": entries_by_team,
    }


def apply_starter_evidence_policy(rows, expected_teams=None, *, source=None):
    """Apply D31 team starter-count and malformed-flag policy to row copies.

    Valid affirmative/negative flags remain on played rows.  Missing flags are
    not invented; inherited predecessor evidence carries fallback provenance
    and is never counted as complete current-source starter coverage.
    Malformed flags withhold that player's starter role evidence.  A team with
    complete current-source flags whose count differs from five is an explicit
    conflict: all starter flags for that team are withheld while box and
    participation evidence are preserved.  DNP rows never carry starter
    evidence.
    """
    rows = list(rows or ())
    for row in rows:
        if not isinstance(row, dict):
            continue
        if not _row_is_played(row):
            stale_keys = [key for key in _STARTER_ROW_KEYS if key in row]
            had_evidence = bool(
                stale_keys or row.get("starterEvidenceStatus")
                not in (None, STARTER_STATUS_NOT_APPLICABLE))
            for key in stale_keys:
                row.pop(key, None)
            if had_evidence:
                row["starterEvidenceStatus"] = STARTER_STATUS_NOT_APPLICABLE
            continue
        status, _value = _starter_flag_for_row(row)
        if status == STARTER_STATUS_MALFORMED:
            if "starterRaw" not in row and "starter" in row:
                row["starterRaw"] = row.get("starter")
            row.pop("starter", None)
            row["starterMalformed"] = True
            row["starterEvidenceStatus"] = STARTER_STATUS_MALFORMED
        elif status == "fallback":
            row["starterFallback"] = True
            row["starterEvidenceStatus"] = "fallback"
            if not row.get("starterSource"):
                row["starterSource"] = "predecessor"
        elif status == STARTER_STATUS_CONFLICT:
            if "starterRaw" not in row and "starter" in row:
                row["starterRaw"] = row.get("starter")
            row.pop("starter", None)
            row["starterWithheld"] = True
            row["starterConflict"] = True
            row["starterEvidenceStatus"] = STARTER_STATUS_CONFLICT
        # Verified flags and absent flags keep ordinary row bodies unchanged;
        # only genuine conflicts are annotated by the team count below.
    teams = []
    if expected_teams:
        teams = [str(team) for team in expected_teams if team not in (None, "")]
    if not teams:
        derived = []
        for row in rows:
            if not isinstance(row, dict) or not _row_is_played(row):
                continue
            for key in ("team", "opponent"):
                value = row.get(key)
                if value not in (None, "") and str(value) not in derived:
                    derived.append(str(value))
        if len(derived) == 2:
            teams = sorted(derived)
    entries_by_team = {}
    for team in teams:
        entries = []
        for row in rows:
            if not isinstance(row, dict) or not _row_is_played(row):
                continue
            if str(row.get("team")) == team:
                entries.append((str(row.get("player")), row))
        entries_by_team[team] = entries
    summary_teams = {}
    for team, entries in entries_by_team.items():
        entry = _team_starter_entry(team, entries)
        if entry["conflict"]:
            for _player, row in entries:
                if isinstance(row, dict):
                    if "starterRaw" not in row and "starter" in row:
                        row["starterRaw"] = row.get("starter")
                    row.pop("starter", None)
                    row["starterWithheld"] = True
                    row["starterConflict"] = True
                    row["starterEvidenceStatus"] = STARTER_STATUS_CONFLICT
            entry = _team_starter_entry(team, entries)
            entry["status"] = STARTER_STATUS_CONFLICT
            entry["conflict"] = True
        entry["source"] = source
        summary_teams[team] = entry
    status = _aggregate_starter_status(summary_teams)
    conflicts = sorted(team for team, entry in summary_teams.items()
                       if entry.get("conflict"))
    malformed = sorted(team for team, entry in summary_teams.items()
                       if entry.get("status") == STARTER_STATUS_MALFORMED)
    fallback = sorted(team for team, entry in summary_teams.items()
                      if entry.get("fallbackPlayers"))
    return rows, {
        "policyVersion": PARTICIPATION_POLICY_VERSION,
        "status": status,
        "expectedStarters": NBA_STARTERS_PER_TEAM,
        "conflict": bool(conflicts),
        "conflictTeams": conflicts,
        "malformedTeams": malformed,
        "fallbackTeams": fallback,
        "currentSourceComplete": bool(
            summary_teams
            and all(entry.get("currentSourceComplete")
                    for entry in summary_teams.values())),
        "teams": summary_teams,
    }


def _box_counts_complete(row):
    if not isinstance(row, dict):
        return False
    minutes = result_evidence.minutes_evidence(row)
    if minutes.get("evidence") != "positive":
        return False
    counts = result_evidence.inspect_counts(row, CORE_BOX_FIELDS)
    if counts["missingFields"] or counts["invalidFields"]:
        return False
    return not result_evidence.box_consistency_reasons(
        counts["normalizedCounts"])


def _source_for_row(row):
    return (row.get("statusSource") or row.get("boxSource")
            or row.get("source") or "appearance")


def _classify_row(row):
    try:
        return result_evidence.classify_result(
            row, scoring_weights={}, source=_source_for_row(row))
    except Exception as error:
        return {
            "resultState": "corrupt_contradictory",
            "status": {"canonicalStatus": "unknown", "documented": False,
                       "rawStatus": row.get("statusRaw", row.get("status")),
                       "mappingRule": "classification_error"},
            "reasons": [type(error).__name__],
            "evidenceFingerprint": None,
        }


def _period_evidence_status(row):
    evidence = row.get("periodEvidence") if isinstance(row, dict) else None
    if isinstance(evidence, dict) and evidence:
        quarter = evidence.get("quarter")
        counts = evidence.get("periodCounts")
        q_status = quarter.get("status") if isinstance(quarter, dict) else None
        c_status = counts.get("status") if isinstance(counts, dict) else None
        statuses = {str(value or "missing") for value in (q_status, c_status)}
        if statuses == {"verified"}:
            return "verified"
        if "verified" in statuses or "partial" in statuses:
            return "partial"
        if "rejected" in statuses:
            return "rejected"
        return "missing"
    if isinstance(row, dict):
        q_present = isinstance(row.get("quarter"), list)
        c_present = isinstance(row.get("periodCounts"), dict)
        if q_present or c_present:
            return "partial"
    return "missing"


def _closing_evidence_status(row):
    if not isinstance(row, dict):
        return "missing"
    closing = row.get("closing")
    if closing is None:
        return "missing"
    return "verified" if closing_model.is_usable_closing(closing) else "rejected"


def _discipline_evidence_status(row):
    if not isinstance(row, dict):
        return "missing"
    value = row.get("disciplineVerified")
    if value is True:
        return "verified"
    if value is False:
        return "unverified"
    return "missing"


def _aggregate_optional(played_values):
    if not played_values:
        return "missing"
    if all(value == "verified" for value in played_values):
        return "verified"
    if any(value in {"verified", "partial"} for value in played_values):
        return "partial"
    if any(value == "rejected" for value in played_values):
        return "rejected"
    if any(value == "unverified" for value in played_values):
        return "unverified"
    return "missing"


def _optional_gaps_for(period_status, closing_status, discipline_status,
                       team_evidence_status):
    gaps = []
    if period_status != "verified":
        gaps.append(f"period:{period_status}")
    if closing_status != "verified":
        gaps.append(f"closing:{closing_status}")
    if discipline_status != "verified":
        gaps.append(f"discipline:{discipline_status}")
    if team_evidence_status != "verified":
        gaps.append(f"team:{team_evidence_status}")
    return gaps


def _player_evaluation(player, row, *, known_from):
    classification = _classify_row(row)
    mapping = classification.get("status") or {}
    canonical = mapping.get("canonicalStatus") or "unknown"
    documented = bool(mapping.get("documented"))
    result_state = classification.get("resultState") or "unknown_incomplete"
    status_known = canonical in {"played", "dnp"} and documented
    corrupt = result_state == "corrupt_contradictory"
    available = 1 if (status_known and not corrupt) else 0
    box_complete = (1 if (result_state == "verified_played"
                          and _box_counts_complete(row)) else 0)
    status_complete = 1 if available else 0
    reason = None
    if not status_known:
        reason = f"undocumented_player_status:{player}"
    elif corrupt:
        reason = f"corrupt_player_evidence:{player}"
    elif canonical == "played" and not box_complete:
        reason = f"incomplete_box_counts:{player}"
    elif (canonical == "dnp"
          and result_evidence.minutes_evidence(row)["evidence"]
          in {"positive", "invalid"}):
        reason = f"corrupt_player_evidence:{player}"
        available = 0
        status_complete = 0
    if canonical == "played" and available:
        period_status = _period_evidence_status(row)
        closing_status = _closing_evidence_status(row)
        discipline_status = _discipline_evidence_status(row)
    elif canonical == "dnp" and available:
        period_status = closing_status = discipline_status = "not_applicable"
    else:
        period_status = closing_status = discipline_status = "missing"
    team = row.get("team") if isinstance(row, dict) else None
    opponent = row.get("opponent") if isinstance(row, dict) else None
    box_source = None
    if isinstance(row, dict):
        box_source = (row.get("boxSource") or row.get("statusSource")
                      or _source_for_row(row))
    return {
        "player": str(player),
        "team": str(team) if team not in (None, "") else None,
        "opponent": str(opponent) if opponent not in (None, "") else None,
        "required": 1,
        "available": available,
        "status": canonical if available else None,
        "status_source": mapping.get("rawSource") or mapping.get("source"),
        "status_raw": mapping.get("rawStatus"),
        "status_canonical": canonical,
        "status_documented": 1 if documented else 0,
        "status_complete": status_complete,
        "result_state": result_state,
        "appearance_revision": known_from,
        "box_complete": box_complete,
        "box_source": box_source,
        "box_known_from": known_from,
        "period_status": period_status,
        "closing_status": closing_status,
        "discipline_status": discipline_status,
        "unresolved_reason": reason,
        "evidence_fingerprint": classification.get("evidenceFingerprint"),
    }


def _missing_player_evaluation(player):
    return {
        "player": str(player),
        "team": None,
        "opponent": None,
        "required": 1,
        "available": 0,
        "status": None,
        "status_source": None,
        "status_raw": None,
        "status_canonical": None,
        "status_documented": 0,
        "status_complete": 0,
        "result_state": "missing_player_row",
        "appearance_revision": None,
        "box_complete": 0,
        "box_source": None,
        "box_known_from": None,
        "period_status": "missing",
        "closing_status": "missing",
        "discipline_status": "missing",
        "unresolved_reason": f"missing_player_status:{player}",
        "evidence_fingerprint": None,
    }


def evaluate_game(game, rows, known_from_map=None, *,
                  existing_coverage=None, prior_players=None,
                  required_players_extra=None, expected_teams=None,
                  team_evidence_teams=None, include_missing_reasons=True,
                  game_duration=None, verified_team_identity=None):
    """Evaluate core, participation, starter and optional coverage for a game."""
    rows = rows if isinstance(rows, dict) else {}
    rows_eval = {str(key): value for key, value in rows.items()
                 if isinstance(value, dict)}
    known_from_map = known_from_map or {}
    prior_players = prior_players or {}
    existing_coverage = existing_coverage or {}
    duration = (copy.deepcopy(game_duration)
                if isinstance(game_duration, dict)
                else _duration_from_rows(rows_eval))
    for key, value in _duration_summary(
            GAME_REGULATION_PERIODS, status="assumed_regulation",
            source="default_regulation", reason="duration_evidence_missing").items():
        duration.setdefault(key, value)
    required_prior = {str(key) for key in prior_players}
    if existing_coverage:
        required_prior.update(str(item) for item in _json_list(
            existing_coverage.get("required_players")))
    if required_players_extra:
        required_prior.update(str(item) for item in required_players_extra)

    teams = []
    if expected_teams:
        teams = [str(team) for team in expected_teams if team not in (None, "")]
    if not teams:
        for source in (game.get("home_team"), game.get("away_team")):
            if source not in (None, "") and str(source) not in teams:
                teams.append(str(source))
    if not teams:
        for key in ("home_team", "away_team"):
            value = existing_coverage.get(key)
            if value not in (None, "") and str(value) not in teams:
                teams.append(str(value))
    if not teams:
        derived = set()
        for row in rows_eval.values():
            for key in ("team", "opponent"):
                value = row.get(key)
                if value not in (None, ""):
                    derived.add(str(value))
        teams = sorted(derived)
    teams = _unique(teams)
    identity_verified = bool(verified_team_identity) if (
        verified_team_identity is not None) else bool(expected_teams)
    row_team_ids = set()
    for row in rows_eval.values():
        for key in ("team", "opponent"):
            value = row.get(key)
            if value not in (None, ""):
                row_team_ids.add(str(value))
    all_team_ids = sorted(set(teams) | row_team_ids)
    extra_team_ids = sorted(row_team_ids - set(teams)) if teams else []
    participation = {
        "policyVersion": PARTICIPATION_POLICY_VERSION,
        "duration": duration,
        "status": "pending",
        "identityVerified": bool(identity_verified),
        "expectedTeams": list(teams),
        "observedTeams": all_team_ids,
        "rejectedPlayers": [],
        "issues": [],
        "teams": {},
    }
    team_identity_block = False
    if len(all_team_ids) > 2:
        if identity_verified and len(teams) == 2:
            # Verified two-team identity explicitly resolves which teams
            # played; reject contradictory third-team participation before
            # using it.  Previously required players remain required and
            # therefore stay visibly missing rather than silently dropped.
            kept = {}
            for player, row in rows_eval.items():
                team = (str(row.get("team"))
                        if row.get("team") not in (None, "") else None)
                opponent = (str(row.get("opponent"))
                            if row.get("opponent") not in (None, "") else None)
                if team in teams and (opponent is None or opponent in teams):
                    kept[player] = row
                else:
                    participation["rejectedPlayers"].append({
                        "player": player, "team": team,
                        "opponent": opponent,
                        "reason": "extra_team_participation",
                    })
            rows_eval = kept
            extra_team_ids = sorted(set(extra_team_ids) | {
                str(item.get("team")) for item in
                participation["rejectedPlayers"]
                if item.get("team") not in (None, "")})
        else:
            team_identity_block = True
            participation["status"] = "ambiguous_team_identity"
            participation["issues"].append("ambiguous_team_identity")
            participation["issues"].append(
                "extra_team_participation:" + ",".join(all_team_ids))
    required = set(rows_eval)
    required.update(required_prior)
    required = sorted(required)
    players = []
    for player in required:
        row = rows_eval.get(player)
        if row is None:
            players.append(_missing_player_evaluation(player))
        else:
            players.append(_player_evaluation(
                player, row, known_from=known_from_map.get(player)))

    duration_issues = []
    for item in players:
        player = str(item["player"])
        row = rows_eval.get(player) or {}
        if item["status_canonical"] == "played":
            minutes = _number(row.get("min"))
            if minutes is not None and minutes > duration["maxPlayerMinutes"]:
                item.update(
                    available=0, status=None, status_complete=0,
                    box_complete=0, result_state="invalid_participation",
                    unresolved_reason=f"implausible_player_minutes:{player}")
                duration_issues.append(
                    {"player": player, "reason": "implausible_player_minutes",
                     "minutes": minutes,
                     "maxPlayerMinutes": duration["maxPlayerMinutes"]})
        if team_identity_block:
            item.update(
                available=0, status=None, status_complete=0, box_complete=0,
                result_state="invalid_participation",
                unresolved_reason=(
                    f"ambiguous_team_identity:{player}" if not item.get(
                        "unresolved_reason") else item.get("unresolved_reason")))
    if team_identity_block:
        participation["status"] = "ambiguous_team_identity"

    reasons = []
    team_available = defaultdict(int)
    team_played_box = defaultdict(int)
    for item in players:
        team = item.get("team")
        if team:
            team_available[team] += int(bool(item["available"]))
        if item["status_canonical"] == "played" and team and item["box_complete"]:
            team_played_box[team] += 1
        if item["unresolved_reason"]:
            reasons.append(item["unresolved_reason"])
    if team_identity_block:
        reasons.append("ambiguous_team_identity")
        if len(all_team_ids) > 2:
            reasons.append("extra_team_participation:" + ",".join(all_team_ids))

    team_status_ok = True
    team_box_ok = True
    participation_ok = True
    if include_missing_reasons:
        if len(teams) < 2:
            reasons.append("missing_team_identity")
            team_status_ok = False
            team_box_ok = False
            participation_ok = False
        elif team_identity_block:
            team_status_ok = False
            team_box_ok = False
            participation_ok = False
        for team in teams:
            issues = []
            if team_available.get(team, 0) < 1:
                reasons.append(f"missing_team_coverage:{team}")
                team_status_ok = False
                team_box_ok = False
                participation_ok = False
                issues.append("missing_team_coverage")
            if any(item.get("team") == team
                   and item["status_canonical"] == "played"
                   and item["available"] and not item["box_complete"]
                   for item in players):
                reasons.append(f"incomplete_team_box:{team}")
                team_box_ok = False
                issues.append("incomplete_team_box")
            played_team = [item for item in players
                           if item.get("team") == team
                           and item["status_canonical"] == "played"]
            team_minutes = 0.0
            for item in played_team:
                row = rows_eval.get(str(item["player"])) or {}
                minutes = _number(row.get("min"))
                if minutes is not None and minutes > 0:
                    team_minutes += minutes
            expected_minutes = float(duration["expectedTeamMinutes"])
            if not played_team:
                reasons.append(f"missing_team_participation:{team}")
                team_box_ok = False
                team_status_ok = False
                participation_ok = False
                issues.append("missing_team_participation")
            else:
                if len(played_team) < TEAM_PLAYERS_ON_COURT:
                    reasons.append(f"insufficient_team_players:{team}")
                    team_box_ok = False
                    team_status_ok = False
                    participation_ok = False
                    issues.append("insufficient_team_players")
                if abs(team_minutes - expected_minutes) > float(
                        duration["teamMinutesTolerance"]):
                    reasons.append(f"team_minutes_mismatch:{team}")
                    team_box_ok = False
                    team_status_ok = False
                    participation_ok = False
                    issues.append("team_minutes_mismatch")
            participation["teams"][team] = {
                "team": team,
                "status": "complete" if not issues else "incomplete",
                "playedPlayers": len(played_team),
                "teamMinutes": round(team_minutes, 4),
                "expectedTeamMinutes": expected_minutes,
                "durationMinutes": duration["durationMinutes"],
                "periods": duration["periods"],
                "issues": issues,
            }
            for issue in issues:
                participation["issues"].append(f"{issue}:{team}")
        if extra_team_ids and identity_verified and \
                participation["rejectedPlayers"]:
            participation["issues"].append(
                "extra_team_participation:" + ",".join(extra_team_ids))
        if duration_issues:
            participation["issues"].extend(
                f"{item['reason']}:{item['player']}" for item in duration_issues)
        participation["durationIssues"] = duration_issues
        blocking_issues = [
            issue for issue in participation["issues"]
            if not issue.startswith("extra_team_participation:")]
        if team_identity_block:
            participation["status"] = "ambiguous_team_identity"
        elif not participation_ok or blocking_issues:
            participation["status"] = "invalid"
        elif teams and all(entry.get("status") == "complete"
                           for entry in participation["teams"].values()):
            participation["status"] = (
                "complete_with_rejected_participation"
                if participation.get("rejectedPlayers") else "complete")
        elif not participation["teams"]:
            participation["status"] = "missing"
    else:
        team_status_ok = False
        team_box_ok = False
        participation_ok = False
        participation["status"] = "unverified"
    if duration["status"] == "invalid":
        reasons.append("invalid_game_duration")
        team_status_ok = False
        team_box_ok = False
        participation_ok = False
        participation["status"] = "invalid_game_duration"

    status_complete = bool(
        team_status_ok and all(item["available"] for item in players)
        and required)
    box_complete = bool(
        team_box_ok and participation_ok
        and any(item["status_canonical"] == "played" for item in players)
        and all(item["box_complete"] for item in players
                if item["status_canonical"] == "played"))
    if len(teams) < 2:
        box_complete = False

    starter_summary = _starter_summary_from_items(
        players, rows_eval, teams, source=None)
    played_items = [item for item in players
                    if item["available"] and item["status_canonical"] == "played"]
    period_status = _aggregate_optional(
        [item["period_status"] for item in played_items])
    closing_status = _aggregate_optional(
        [item["closing_status"] for item in played_items])
    discipline_status = _aggregate_optional(
        [item["discipline_status"] for item in played_items])
    evidence_teams = set(str(team) for team in (team_evidence_teams or ()))
    if teams:
        present = [team for team in teams if team in evidence_teams]
        if len(present) == len(teams):
            team_evidence_status = "verified"
        elif present:
            team_evidence_status = "partial"
        else:
            team_evidence_status = "missing"
    else:
        team_evidence_status = "missing"
    optional_gaps = (_optional_gaps_for(period_status, closing_status,
                                        discipline_status, team_evidence_status)
                     if include_missing_reasons else [])
    if include_missing_reasons and teams:
        optional_gaps.append(f"starter:{starter_summary['status']}")
        if participation.get("rejectedPlayers"):
            optional_gaps.append("participation:rejected_extra_team")
        if duration.get("status") == "assumed_regulation":
            optional_gaps.append("participation:duration_assumed_regulation")
    optional_gaps = _unique(optional_gaps)
    return {
        "players": sorted(players, key=lambda item: item["player"]),
        "required_players": required,
        "available_players": available_players(players),
        "missing_players": missing_players(players),
        "box_complete": box_complete,
        "dnp_status_complete": status_complete,
        "player_coverage_complete": all(item["available"] for item in players)
        and bool(players),
        "reasons": sorted(set(reasons)),
        "optional_gaps": optional_gaps,
        "period_status": period_status,
        "closing_status": closing_status,
        "discipline_status": discipline_status,
        "team_evidence_status": team_evidence_status,
        "teams": teams,
        "duration": duration,
        "team_participation": participation,
        "starter_evidence": starter_summary,
        "evidence_summary": {
            "teams": teams,
            "teamAvailable": dict(sorted(team_available.items())),
            "teamPlayedBox": dict(sorted(team_played_box.items())),
            "playedPlayers": len(played_items),
            "verifiedPlayed": sum(
                1 for item in players
                if item["result_state"] == "verified_played"),
            "verifiedDnp": sum(
                1 for item in players
                if item["result_state"] == "verified_dnp"),
            "duration": duration,
            "participation": participation,
            "starter": starter_summary,
            "optional": {
                "period": period_status,
                "closing": closing_status,
                "discipline": discipline_status,
                "team": team_evidence_status,
                "starter": starter_summary["status"],
            },
        },
    }


def available_players(players):
    return sorted(item["player"] for item in players if item["available"])


def missing_players(players):
    return sorted(item["player"] for item in players if not item["available"])


# ---------------------------------------------------------------------------
# Player/coverage persistence
# ---------------------------------------------------------------------------

def _replace_player_coverage(db, game_id, player_rows, *, observed_at):
    db.execute("DELETE FROM final_player_coverage WHERE game=?", (str(game_id),))
    payload = []
    for item in player_rows:
        row = {
            "game": str(game_id), "player": str(item["player"]),
            "team": item.get("team"), "opponent": item.get("opponent"),
            "required": int(item.get("required", 1)),
            "available": int(item.get("available", 0)),
            "status": item.get("status"),
            "status_source": item.get("status_source"),
            "status_raw": item.get("status_raw"),
            "status_canonical": item.get("status_canonical"),
            "status_documented": int(item.get("status_documented", 0)),
            "status_complete": int(item.get("status_complete", 0)),
            "result_state": item.get("result_state"),
            "appearance_revision": item.get("appearance_revision"),
            "box_complete": int(item.get("box_complete", 0)),
            "box_source": item.get("box_source"),
            "box_known_from": item.get("box_known_from"),
            "period_status": item.get("period_status"),
            "closing_status": item.get("closing_status"),
            "discipline_status": item.get("discipline_status"),
            "unresolved_reason": item.get("unresolved_reason"),
            "evidence_fingerprint": item.get("evidence_fingerprint"),
            "observed_at": observed_at, "updated_at": observed_at,
        }
        payload.append([row[column] for column in PLAYER_COVERAGE_COLUMNS])
    if payload:
        db.executemany(
            f"INSERT OR REPLACE INTO final_player_coverage "
            f"({','.join(PLAYER_COVERAGE_COLUMNS)}) "
            f"VALUES ({','.join('?' for _ in PLAYER_COVERAGE_COLUMNS)})",
            payload)


def _team_evidence_for(db, game_id):
    try:
        return {str(row[0]) for row in db.execute(
            "SELECT DISTINCT team FROM team_games WHERE game=?", (str(game_id),))}
    except sqlite3.Error:
        return set()


# ---------------------------------------------------------------------------
# B02 chronological coverage state revisions and as-of resolver
# ---------------------------------------------------------------------------

GAME_REVISION_STATE_FIELDS = (
    "season", "date", "tipoff", "week", "home_team", "away_team",
    "teams_inferred", "scheduled_status", "schedule_state",
    "schedule_status_text", "finalized", "final_status", "verified_final",
    "stale", "stale_reason", "box_complete", "dnp_status_complete",
    "player_coverage_complete", "coverage_status", "required_players",
    "available_players", "missing_players", "unresolved_reasons",
    "final_source", "final_revision", "final_known_from", "final_observed_at",
    "final_payload_hash", "period_status", "closing_status",
    "discipline_status", "team_evidence_status", "optional_gaps",
)
GAME_REVISION_LIST_FIELDS = (
    "required_players", "available_players", "missing_players",
    "unresolved_reasons", "optional_gaps",
)
GAME_REVISION_COLUMNS = (
    "game", "available_from", "available_until", "state_revision",
    "state_digest", "player_manifest_digest", "change_reason",
    "change_details",
) + GAME_REVISION_STATE_FIELDS + (
    "source", "source_revision", "payload_hash", "observed_at", "legacy",
    "availability_known", "availability_basis", "recorded_at",
)
GAME_MATERIAL_FIELDS = tuple(
    field for field in GAME_REVISION_STATE_FIELDS
    if field not in {"final_known_from", "final_observed_at",
                     "final_revision", "final_payload_hash"}
) + ("source",)

PLAYER_REVISION_STATE_FIELDS = (
    "team", "opponent", "required", "available", "status",
    "status_source", "status_raw", "status_canonical", "status_documented",
    "status_complete", "result_state", "appearance_revision", "box_complete",
    "box_source", "box_known_from", "period_status", "closing_status",
    "discipline_status", "unresolved_reason", "evidence_fingerprint",
    "row_manifest_hash", "verified_final",
)
PLAYER_REVISION_COLUMNS = (
    "game", "player", "available_from", "available_until", "state_revision",
    "state_digest", "change_reason", "change_details",
) + PLAYER_REVISION_STATE_FIELDS + (
    "source", "source_revision", "payload_hash", "observed_at", "legacy",
    "availability_known", "availability_basis", "recorded_at",
)
PLAYER_MATERIAL_FIELDS = PLAYER_REVISION_STATE_FIELDS + ("source",)

MAX_TS_TEXT = "9999-12-31T23:59:59+00:00"


def _canonical_iso(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        return _timestamp(value).isoformat()
    except Exception:
        return None


def _int_flag(value):
    return int(bool(value)) if not isinstance(value, (int, float)) or isinstance(value, bool) else int(value)


def _row_manifest_hash(row):
    """Stable semantic hash of one merged appearance/box row."""
    if not isinstance(row, dict):
        return None
    ignored = {
        "knownFrom", "known_from", "knownUntil", "known_until",
        "revisionKnownFrom", "observed_at", "updated_at",
        "_historyAsOf", "revisionId", "bodySha256",
    }
    clean = {key: value for key, value in row.items() if key not in ignored}
    return _payload_hash(clean)


def _normalize_game_material(raw, *, source=None):
    raw = raw if isinstance(raw, dict) else {}
    state = {}
    for field in GAME_REVISION_STATE_FIELDS:
        value = raw.get(field)
        if field in GAME_REVISION_LIST_FIELDS:
            state[field] = _unique(_json_list(value))
        elif field in ("teams_inferred", "scheduled_status", "finalized",
                       "verified_final", "stale", "box_complete",
                       "dnp_status_complete", "player_coverage_complete"):
            state[field] = int(value or 0)
        elif field == "week":
            state[field] = value if value in (None, "") else (int(value) if str(value).lstrip("-").isdigit() else value)
        else:
            state[field] = value if value not in ("",) else None
    state["source"] = source if source is not None else (
        raw.get("source") or raw.get("final_source"))
    return state


def _normalize_player_material(raw, *, source=None, verified_final=None,
                               row_manifest_hash=None):
    raw = raw if isinstance(raw, dict) else {}
    state = {}
    for field in PLAYER_REVISION_STATE_FIELDS:
        if field == "row_manifest_hash":
            value = row_manifest_hash if row_manifest_hash is not None else raw.get(field)
        elif field == "verified_final":
            value = verified_final if verified_final is not None else raw.get(field)
        else:
            value = raw.get(field)
        if field in ("required", "available", "status_documented",
                     "status_complete", "box_complete", "verified_final"):
            state[field] = int(value or 0)
        else:
            state[field] = value if value not in ("",) else None
    state["source"] = source if source is not None else raw.get("source")
    return state


def _game_state_digest(state, player_digests=None,
                       player_manifest_digest=None):
    if player_manifest_digest is None:
        player_manifest_digest = _payload_hash(
            sorted((str(player), digest)
                   for player, digest in (player_digests or ())))
    material = {field: state.get(field) for field in GAME_MATERIAL_FIELDS}
    material["player_manifest_digest"] = player_manifest_digest
    return _payload_hash(material)


def _player_state_digest(state):
    # Appearance/box observation timestamps are provenance and freshness, not
    # part of the material player completion state.  An identical re-fetch
    # with a newer checked-at time must not create a new revision.
    ignored = {"appearance_revision", "box_known_from"}
    return _payload_hash({field: state.get(field)
                          for field in PLAYER_MATERIAL_FIELDS
                          if field not in ignored})


def _state_revision_id(kind, key, available_from, digest):
    prefix = "final_game_state" if kind == "game" else "final_player_state"
    raw = f"{kind}|{key}|{available_from}|{digest}"
    return f"{prefix}:{hashlib.sha256(raw.encode()).hexdigest()[:16]}"


def _revision_table_exists(db, table):
    return _table_exists(db, table)


def _load_game_revision_rows(db, game_id):
    if not _table_exists(db, "final_game_coverage_revisions"):
        return []
    rows = _rows_as_dicts(db.execute(
        "SELECT * FROM final_game_coverage_revisions WHERE game=? "
        "ORDER BY available_from", (str(game_id),)))
    return rows


def _load_player_revision_rows(db, game_id, player_id=None):
    if not _table_exists(db, "final_player_coverage_revisions"):
        return []
    if player_id is not None:
        return _rows_as_dicts(db.execute(
            "SELECT * FROM final_player_coverage_revisions "
            "WHERE game=? AND player=? ORDER BY available_from",
            (str(game_id), str(player_id))))
    return _rows_as_dicts(db.execute(
        "SELECT * FROM final_player_coverage_revisions WHERE game=? "
        "ORDER BY player, available_from", (str(game_id),)))


def _decode_revision_row(row):
    if row is None:
        return None
    result = dict(row)
    for field in GAME_REVISION_LIST_FIELDS:
        if field in result and isinstance(result[field], str):
            result[field] = _json_list(result[field])
    if "change_details" in result and isinstance(result["change_details"], str):
        result["change_details"] = _json_dict(result["change_details"])
    return result


def _game_revision_material(row):
    decoded = _decode_revision_row(row)
    return _normalize_game_material(decoded, source=decoded.get("source"))


def _player_revision_material(row):
    decoded = _decode_revision_row(row)
    return _normalize_player_material(decoded, source=decoded.get("source"))


def _record_coverage_conflict(db, *, kind, game, player=None,
                              available_from=None, existing=None,
                              incoming_digest=None, source=None,
                              source_revision=None, payload_hash=None,
                              detail=None, recorded_at=None):
    if not _table_exists(db, "final_coverage_conflicts"):
        return
    try:
        db.execute(
            """INSERT INTO final_coverage_conflicts
               (kind,game,player,available_from,existing_state_revision,
                existing_digest,incoming_digest,source,source_revision,
                payload_hash,detail,recorded_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (kind, str(game) if game is not None else None,
             str(player) if player is not None else None,
             available_from,
             (existing or {}).get("state_revision"),
             (existing or {}).get("state_digest"),
             incoming_digest, source, source_revision, payload_hash,
             detail, recorded_at or _timestamp(None).isoformat()))
    except sqlite3.Error:
        pass


def _insert_revision_row(db, table, columns, record):
    vals = []
    for column in columns:
        value = record.get(column)
        if isinstance(value, (list, dict)):
            value = _dumps(value)
        vals.append(value)
    db.execute(
        f"INSERT INTO {table} ({','.join(columns)}) "
        f"VALUES ({','.join('?' for _ in columns)})", vals)


def _game_revision_record(game_id, state, *, available_from,
                          available_until, state_digest,
                          player_manifest_digest, change_reason,
                          change_details, source, source_revision,
                          payload_hash, observed_at, legacy,
                          availability_known, availability_basis,
                          recorded_at):
    record = {
        "game": str(game_id),
        "available_from": available_from,
        "available_until": available_until,
        "state_revision": _state_revision_id(
            "game", str(game_id), available_from, state_digest),
        "state_digest": state_digest,
        "player_manifest_digest": player_manifest_digest,
        "change_reason": change_reason,
        "change_details": change_details or {},
        "source": state.get("source") if state.get("source") is not None else source,
        "source_revision": source_revision,
        "payload_hash": payload_hash,
        "observed_at": observed_at,
        "legacy": int(bool(legacy)),
        "availability_known": int(bool(availability_known)),
        "availability_basis": availability_basis,
        "recorded_at": recorded_at,
    }
    for field in GAME_REVISION_STATE_FIELDS:
        value = state.get(field)
        if field in GAME_REVISION_LIST_FIELDS:
            value = _dumps(_unique(_json_list(value)))
        record[field] = value
    return record


def _player_revision_record(game_id, player_id, state, *, available_from,
                            available_until, state_digest, change_reason,
                            change_details, source, source_revision,
                            payload_hash, observed_at, legacy,
                            availability_known, availability_basis,
                            recorded_at):
    record = {
        "game": str(game_id),
        "player": str(player_id),
        "available_from": available_from,
        "available_until": available_until,
        "state_revision": _state_revision_id(
            "player", f"{game_id}/{player_id}", available_from, state_digest),
        "state_digest": state_digest,
        "change_reason": change_reason,
        "change_details": change_details or {},
        "source": state.get("source") if state.get("source") is not None else source,
        "source_revision": source_revision,
        "payload_hash": payload_hash,
        "observed_at": observed_at,
        "legacy": int(bool(legacy)),
        "availability_known": int(bool(availability_known)),
        "availability_basis": availability_basis,
        "recorded_at": recorded_at,
    }
    for field in PLAYER_REVISION_STATE_FIELDS:
        record[field] = state.get(field)
    return record


def _predecessor_revision(rows, timestamp):
    previous = None
    for row in rows:
        start = _canonical_iso(row.get("available_from"))
        if start is not None and start <= timestamp:
            previous = row
        else:
            break
    return previous


def _changed_state_fields(previous, state, fields,
                          player_manifest_digest=None):
    changed = []
    if previous is None:
        return changed
    prev_decoded = _decode_revision_row(previous)
    prev_norm = (_game_revision_material(previous)
                 if "player_manifest_digest" in previous
                 else _player_revision_material(previous))
    for field in fields:
        if field == "source":
            old = prev_decoded.get("source")
        else:
            old = prev_norm.get(field)
        new = state.get(field)
        if old != new:
            changed.append(field)
    if (player_manifest_digest is not None
            and previous.get("player_manifest_digest") != player_manifest_digest):
        changed.append("playerManifest")
    return changed


def _restore_recurring_completion_timestamp(norm, digest, rows, details,
                                            *, exclude_timestamp=None):
    if not int(norm.get("verified_final") or 0):
        return
    earlier = next((row for row in reversed(rows)
                    if row.get("state_digest") == digest
                    and int(row.get("verified_final") or 0)
                    and row.get("final_known_from")
                    and (exclude_timestamp is None
                         or _canonical_iso(row.get("available_from"))
                         != exclude_timestamp)), None)
    if earlier is not None:
        # Re-verification of the same verified final/player manifest after a
        # stale/failed interval restores the original first-verified
        # completion time instead of resetting it to the retry time.
        norm["final_known_from"] = earlier.get("final_known_from")
        details.setdefault("restoredFinalKnownFrom",
                           earlier.get("final_known_from"))
        details.setdefault("restoredFromStateRevision",
                           earlier.get("state_revision"))


def _write_game_state_revision(
        db, game_id, state, *, available_from, observed_at, source,
        source_revision, payload_hash, change_reason,
        change_details=None, legacy=False, availability_known=True,
        availability_basis=None, player_digests=None,
        player_manifest_digest=None, recorded_at=None):
    timestamp = _canonical_iso(available_from)
    if timestamp is None:
        raise FinalCoverageError("invalid_coverage_timestamp",
                                 "Coverage revision needs a valid availability time")
    norm = _normalize_game_material(state, source=source)
    if player_manifest_digest is None:
        player_manifest_digest = _payload_hash(
            sorted((str(player), digest)
                   for player, digest in (player_digests or ())))
    digest = _game_state_digest(
        norm, player_manifest_digest=player_manifest_digest)
    observed_iso = _canonical_iso(observed_at) or timestamp
    recorded_iso = _canonical_iso(recorded_at) or observed_iso
    basis = availability_basis or (
        "observed" if availability_known else "unknown")
    rows = _load_game_revision_rows(db, game_id)
    same = next((row for row in rows
                 if _canonical_iso(row.get("available_from")) == timestamp), None)
    if same is not None:
        if same.get("state_digest") == digest:
            return {"appended": False, "unchanged": True, "replaced": False,
                    "revision": _decode_revision_row(same),
                    "changedFields": [], "conflict": False}
        if int(same.get("verified_final") or 0):
            _record_coverage_conflict(
                db, kind="game", game=game_id,
                available_from=timestamp, existing=same,
                incoming_digest=digest, source=source,
                source_revision=source_revision, payload_hash=payload_hash,
                detail="differing verified final coverage state at the same availability timestamp",
                recorded_at=recorded_iso)
            raise FinalCoverageError(
                "final_coverage_same_timestamp_conflict",
                f"Conflicting verified coverage state for game {game_id} "
                f"at {timestamp}",
                details={"game": str(game_id), "availableFrom": timestamp,
                         "existingStateRevision": same.get("state_revision"),
                         "existingDigest": same.get("state_digest"),
                         "incomingDigest": digest})
        # Same-instant placeholder/non-final state (for example a schedule
        # sync immediately followed by its verified final): it had no
        # observable duration, so atomically replace it.
        details = dict(change_details or {})
        details.update({"replacedStateRevision": same.get("state_revision"),
                        "replacedDigest": same.get("state_digest"),
                        "replacedReason": same.get("change_reason"),
                        "reason": change_reason})
        _restore_recurring_completion_timestamp(
            norm, digest, rows, details, exclude_timestamp=timestamp)
        record = _game_revision_record(
            game_id, norm, available_from=timestamp,
            available_until=same.get("available_until"), state_digest=digest,
            player_manifest_digest=player_manifest_digest,
            change_reason=change_reason or "same_instant_update",
            change_details=details, source=source,
            source_revision=source_revision, payload_hash=payload_hash,
            observed_at=observed_iso, legacy=legacy,
            availability_known=availability_known, availability_basis=basis,
            recorded_at=recorded_iso)
        db.execute(
            "DELETE FROM final_game_coverage_revisions "
            "WHERE game=? AND available_from=?", (str(game_id), timestamp))
        _insert_revision_row(db, "final_game_coverage_revisions",
                             GAME_REVISION_COLUMNS, record)
        return {"appended": True, "replaced": True, "unchanged": False,
                "revision": _decode_revision_row(record),
                "changedFields": ["sameInstantPlaceholder"],
                "conflict": False}
    if rows:
        latest = rows[-1]
        latest_start = _canonical_iso(latest.get("available_from")) or ""
        if timestamp < latest_start:
            applicable = _predecessor_revision(rows, timestamp)
            if applicable is not None and applicable.get("state_digest") == digest:
                return {"appended": False, "unchanged": True,
                        "replaced": False,
                        "revision": _decode_revision_row(applicable),
                        "changedFields": [], "conflict": False}
            _record_coverage_conflict(
                db, kind="game", game=game_id,
                available_from=timestamp, existing=latest,
                incoming_digest=digest, source=source,
                source_revision=source_revision, payload_hash=payload_hash,
                detail="out-of-order coverage state cannot be placed in a half-open interval",
                recorded_at=recorded_iso)
            raise FinalCoverageError(
                "final_coverage_out_of_order_observation",
                f"Coverage state for game {game_id} at {timestamp} predates "
                f"existing latest state {latest_start}",
                details={"game": str(game_id),
                         "availableFrom": timestamp,
                         "latestAvailableFrom": latest_start})
        if latest.get("state_digest") == digest:
            return {"appended": False, "unchanged": True, "replaced": False,
                    "revision": _decode_revision_row(latest),
                    "changedFields": [], "conflict": False}
    previous = rows[-1] if rows else None
    changed = _changed_state_fields(
        previous, norm, GAME_MATERIAL_FIELDS,
        player_manifest_digest=player_manifest_digest)
    details = dict(change_details or {})
    if previous is not None:
        details.setdefault("previousStateRevision", previous.get("state_revision"))
        details.setdefault("previousDigest", previous.get("state_digest"))
    details.setdefault("changedFields", changed)
    details.setdefault("reason", change_reason or "coverage_state_changed")
    _restore_recurring_completion_timestamp(
        norm, digest, rows, details, exclude_timestamp=timestamp)
    reason = change_reason or "coverage_state_changed"
    if previous is None:
        reason = f"{reason}:first" if ":" not in reason else reason
    elif not reason.endswith(":material_correction") and change_reason and ":" not in reason:
        reason = f"{reason}:material_correction"
    if previous is not None:
        db.execute(
            "UPDATE final_game_coverage_revisions SET available_until=? "
            "WHERE game=? AND available_from=? AND available_until IS NULL",
            (timestamp, str(game_id), previous.get("available_from")))
    record = _game_revision_record(
        game_id, norm, available_from=timestamp, available_until=None,
        state_digest=digest, player_manifest_digest=player_manifest_digest,
        change_reason=reason, change_details=details, source=source,
        source_revision=source_revision, payload_hash=payload_hash,
        observed_at=observed_iso, legacy=legacy,
        availability_known=availability_known, availability_basis=basis,
        recorded_at=recorded_iso)
    _insert_revision_row(db, "final_game_coverage_revisions",
                         GAME_REVISION_COLUMNS, record)
    return {"appended": True, "unchanged": False, "replaced": False,
            "revision": _decode_revision_row(record),
            "changedFields": changed, "conflict": False}


def _write_player_state_revision(
        db, game_id, player_id, state, *, available_from, observed_at,
        source, source_revision, payload_hash, change_reason,
        change_details=None, legacy=False, availability_known=True,
        availability_basis=None, recorded_at=None):
    timestamp = _canonical_iso(available_from)
    if timestamp is None:
        raise FinalCoverageError("invalid_coverage_timestamp",
                                 "Player coverage revision needs a valid availability time")
    norm = _normalize_player_material(state, source=source)
    digest = _player_state_digest(norm)
    observed_iso = _canonical_iso(observed_at) or timestamp
    recorded_iso = _canonical_iso(recorded_at) or observed_iso
    basis = availability_basis or (
        "observed" if availability_known else "unknown")
    rows = _load_player_revision_rows(db, game_id, player_id)
    same = next((row for row in rows
                 if _canonical_iso(row.get("available_from")) == timestamp), None)
    if same is not None:
        if same.get("state_digest") == digest:
            return {"appended": False, "unchanged": True, "replaced": False,
                    "revision": _decode_revision_row(same),
                    "changedFields": [], "conflict": False}
        if int(same.get("verified_final") or 0):
            _record_coverage_conflict(
                db, kind="player", game=game_id, player=player_id,
                available_from=timestamp, existing=same,
                incoming_digest=digest, source=source,
                source_revision=source_revision, payload_hash=payload_hash,
                detail="differing verified player coverage state at the same availability timestamp",
                recorded_at=recorded_iso)
            raise FinalCoverageError(
                "final_coverage_same_timestamp_conflict",
                f"Conflicting verified player coverage for "
                f"{game_id}/{player_id} at {timestamp}",
                details={"game": str(game_id), "player": str(player_id),
                         "availableFrom": timestamp,
                         "existingStateRevision": same.get("state_revision"),
                         "existingDigest": same.get("state_digest"),
                         "incomingDigest": digest})
        details = dict(change_details or {})
        details.update({"replacedStateRevision": same.get("state_revision"),
                        "replacedDigest": same.get("state_digest"),
                        "replacedReason": same.get("change_reason"),
                        "reason": change_reason})
        record = _player_revision_record(
            game_id, player_id, norm, available_from=timestamp,
            available_until=same.get("available_until"), state_digest=digest,
            change_reason=change_reason or "same_instant_update",
            change_details=details, source=source,
            source_revision=source_revision, payload_hash=payload_hash,
            observed_at=observed_iso, legacy=legacy,
            availability_known=availability_known, availability_basis=basis,
            recorded_at=recorded_iso)
        db.execute(
            "DELETE FROM final_player_coverage_revisions "
            "WHERE game=? AND player=? AND available_from=?",
            (str(game_id), str(player_id), timestamp))
        _insert_revision_row(db, "final_player_coverage_revisions",
                             PLAYER_REVISION_COLUMNS, record)
        return {"appended": True, "replaced": True, "unchanged": False,
                "revision": _decode_revision_row(record),
                "changedFields": ["sameInstantPlaceholder"],
                "conflict": False}
    if rows:
        latest = rows[-1]
        latest_start = _canonical_iso(latest.get("available_from")) or ""
        if timestamp < latest_start:
            applicable = _predecessor_revision(rows, timestamp)
            if applicable is not None and applicable.get("state_digest") == digest:
                return {"appended": False, "unchanged": True,
                        "replaced": False,
                        "revision": _decode_revision_row(applicable),
                        "changedFields": [], "conflict": False}
            _record_coverage_conflict(
                db, kind="player", game=game_id, player=player_id,
                available_from=timestamp, existing=latest,
                incoming_digest=digest, source=source,
                source_revision=source_revision, payload_hash=payload_hash,
                detail="out-of-order player coverage state cannot be placed in a half-open interval",
                recorded_at=recorded_iso)
            raise FinalCoverageError(
                "final_coverage_out_of_order_observation",
                f"Player coverage state for {game_id}/{player_id} at "
                f"{timestamp} predates latest state {latest_start}",
                details={"game": str(game_id), "player": str(player_id),
                         "availableFrom": timestamp,
                         "latestAvailableFrom": latest_start})
        if latest.get("state_digest") == digest:
            return {"appended": False, "unchanged": True, "replaced": False,
                    "revision": _decode_revision_row(latest),
                    "changedFields": [], "conflict": False}
    previous = rows[-1] if rows else None
    changed = _changed_state_fields(
        previous, norm, PLAYER_MATERIAL_FIELDS)
    details = dict(change_details or {})
    if previous is not None:
        details.setdefault("previousStateRevision", previous.get("state_revision"))
        details.setdefault("previousDigest", previous.get("state_digest"))
    details.setdefault("changedFields", changed)
    details.setdefault("reason", change_reason or "player_state_changed")
    reason = change_reason or "player_state_changed"
    if previous is None:
        reason = f"{reason}:first" if ":" not in reason else reason
    elif ":" not in reason:
        reason = f"{reason}:material_correction"
    if previous is not None:
        db.execute(
            "UPDATE final_player_coverage_revisions SET available_until=? "
            "WHERE game=? AND player=? AND available_from=? "
            "AND available_until IS NULL",
            (timestamp, str(game_id), str(player_id),
             previous.get("available_from")))
    record = _player_revision_record(
        game_id, player_id, norm, available_from=timestamp,
        available_until=None, state_digest=digest,
        change_reason=reason, change_details=details, source=source,
        source_revision=source_revision, payload_hash=payload_hash,
        observed_at=observed_iso, legacy=legacy,
        availability_known=availability_known, availability_basis=basis,
        recorded_at=recorded_iso)
    _insert_revision_row(db, "final_player_coverage_revisions",
                         PLAYER_REVISION_COLUMNS, record)
    return {"appended": True, "unchanged": False, "replaced": False,
            "revision": _decode_revision_row(record),
            "changedFields": changed, "conflict": False}


def _current_player_coverage_rows(db, game_id):
    if not _table_exists(db, "final_player_coverage"):
        return {}
    return {row["player"]: row for row in _rows_as_dicts(db.execute(
        "SELECT * FROM final_player_coverage WHERE game=? ORDER BY player",
        (str(game_id),)))}


def _seed_legacy_coverage_revisions(
        db, game_id, existing_cov, existing_players, *, now_iso,
        player_row_manifest=None, legacy=True, applied_stamp=None):
    """Backfill one legacy current coverage row into revision tables once."""
    if not existing_cov:
        return {"seeded": False, "reason": "missing_current_row"}
    if _load_game_revision_rows(db, game_id):
        return {"seeded": False, "reason": "revisions_present"}
    declared = (existing_cov.get("final_known_from")
                or existing_cov.get("final_observed_at"))
    timestamp = (_canonical_iso(declared)
                 or _canonical_iso(existing_cov.get("updated_at"))
                 or _canonical_iso(existing_cov.get("first_observed_at"))
                 or _canonical_iso(applied_stamp)
                 or _canonical_iso(now_iso))
    if timestamp is None:
        timestamp = _now_pair(now_iso)[1]
    if existing_cov.get("final_known_from"):
        basis = "legacy_declared_final_known_from"
        availability_known = True
    elif existing_cov.get("final_observed_at"):
        basis = "legacy_declared_final_observed_at"
        availability_known = True
    else:
        basis = "legacy_unknown"
        availability_known = False
    source = existing_cov.get("final_source") or existing_cov.get("source") or (
        "legacy_coverage")
    source_revision = existing_cov.get("final_revision")
    payload_hash = existing_cov.get("final_payload_hash")
    verified = int(bool(existing_cov.get("verified_final")))
    recorded = _canonical_iso(applied_stamp) or timestamp
    player_digests = []
    inserted_players = 0
    for player, prow in sorted((existing_players or {}).items()):
        manifest = (player_row_manifest or {}).get(str(player))
        norm = _normalize_player_material(
            prow, source=source, verified_final=verified,
            row_manifest_hash=manifest)
        if norm.get("appearance_revision") is None:
            norm["appearance_revision"] = prow.get("appearance_revision")
        if norm.get("box_known_from") is None:
            norm["box_known_from"] = prow.get("box_known_from")
        digest = _player_state_digest(norm)
        player_digests.append((str(player), digest))
        p_basis = (basis if (prow.get("observed_at") or prow.get("box_known_from"))
                   else "legacy_unknown")
        p_known = bool(prow.get("observed_at") or prow.get("box_known_from")) or availability_known
        record = _player_revision_record(
            game_id, str(player), norm, available_from=timestamp,
            available_until=None, state_digest=digest,
            change_reason="legacy_coverage_backfill",
            change_details={"legacy": True, "basis": p_basis},
            source=source, source_revision=source_revision,
            payload_hash=payload_hash,
            observed_at=_canonical_iso(prow.get("observed_at")) or timestamp,
            legacy=legacy, availability_known=p_known,
            availability_basis=p_basis, recorded_at=recorded)
        _insert_revision_row(db, "final_player_coverage_revisions",
                             PLAYER_REVISION_COLUMNS, record)
        inserted_players += 1
    norm = _normalize_game_material(existing_cov, source=source)
    manifest_digest = _payload_hash(sorted(player_digests))
    digest = _game_state_digest(
        norm, player_manifest_digest=manifest_digest)
    record = _game_revision_record(
        game_id, norm, available_from=timestamp, available_until=None,
        state_digest=digest, player_manifest_digest=manifest_digest,
        change_reason="legacy_coverage_backfill",
        change_details={"legacy": True, "basis": basis},
        source=source, source_revision=source_revision,
        payload_hash=payload_hash,
        observed_at=_canonical_iso(existing_cov.get("final_observed_at")) or timestamp,
        legacy=legacy, availability_known=availability_known,
        availability_basis=basis, recorded_at=recorded)
    _insert_revision_row(db, "final_game_coverage_revisions",
                         GAME_REVISION_COLUMNS, record)
    return {"seeded": True, "availableFrom": timestamp,
            "availabilityKnown": availability_known,
            "availabilityBasis": basis, "players": inserted_players}


def _backfill_legacy_coverage_revisions(db, applied_stamp):
    """Conservative one-time migration of legacy current coverage rows."""
    result = {"games": 0, "players": 0, "skippedGames": 0}
    if not _table_exists(db, "final_game_coverage"):
        return result
    player_rows = _load_all_player_coverage(db)
    for cov in _rows_as_dicts(db.execute(
            "SELECT * FROM final_game_coverage ORDER BY game")):
        game_id = str(cov.get("game"))
        if _load_game_revision_rows(db, game_id):
            result["skippedGames"] += 1
            continue
        try:
            rows, _known = _load_game_rows(db, game_id)
        except Exception:
            rows = {}
        manifest = {str(player): _row_manifest_hash(row)
                    for player, row in rows.items()}
        seeded = _seed_legacy_coverage_revisions(
            db, game_id, cov, player_rows.get(game_id, {}),
            now_iso=applied_stamp, player_row_manifest=manifest,
            legacy=True, applied_stamp=applied_stamp)
        if seeded.get("seeded"):
            result["games"] += 1
            result["players"] += int(seeded.get("players") or 0)
    return result


def _precheck_same_timestamp_conflict(
        db, game_id, available_from, row, player_items, player_row_manifest,
        *, source, verified_final=1):
    timestamp = _canonical_iso(available_from)
    if timestamp is None:
        return
    rows = _load_game_revision_rows(db, game_id)
    same = next((item for item in rows
                 if _canonical_iso(item.get("available_from")) == timestamp),
                None)
    if same is None or not int(same.get("verified_final") or 0):
        return
    norm = _normalize_game_material(row, source=source)
    digests = []
    for item in player_items or ():
        player = str(item.get("player"))
        manifest = (player_row_manifest or {}).get(player)
        player_norm = _normalize_player_material(
            item, source=source, verified_final=verified_final,
            row_manifest_hash=manifest)
        digests.append((player, _player_state_digest(player_norm)))
    manifest_digest = _payload_hash(sorted(digests))
    digest = _game_state_digest(norm, player_manifest_digest=manifest_digest)
    if digest == same.get("state_digest"):
        return
    _record_coverage_conflict(
        db, kind="game", game=game_id, available_from=timestamp,
        existing=same, incoming_digest=digest, source=source,
        source_revision=row.get("final_revision"),
        payload_hash=row.get("final_payload_hash"),
        detail="differing verified final coverage state at the same availability timestamp",
        recorded_at=timestamp)
    raise FinalCoverageError(
        "final_coverage_same_timestamp_conflict",
        f"Conflicting verified coverage state for game {game_id} at {timestamp}",
        details={"game": str(game_id), "availableFrom": timestamp,
                 "existingStateRevision": same.get("state_revision"),
                 "existingDigest": same.get("state_digest"),
                 "incomingDigest": digest})


def _ensure_legacy_seed_for_existing(db, game_id, existing_cov,
                                     existing_players, *, now_iso,
                                     player_row_manifest=None):
    if not existing_cov:
        return None
    if _load_game_revision_rows(db, game_id):
        return None
    return _seed_legacy_coverage_revisions(
        db, game_id, existing_cov, existing_players, now_iso=now_iso,
        player_row_manifest=player_row_manifest, legacy=True,
        applied_stamp=now_iso)


def _existing_player_manifest_digest(db, game_id):
    rows = _load_game_revision_rows(db, game_id)
    if rows:
        latest = rows[-1]
        if latest.get("player_manifest_digest") is not None:
            return latest.get("player_manifest_digest")
    player_rows = _current_player_coverage_rows(db, game_id)
    if not player_rows:
        return _payload_hash([])
    digests = []
    for player, prow in sorted(player_rows.items()):
        game_verified = 0
        rows = _load_game_revision_rows(db, game_id)
        if rows:
            game_verified = int(rows[-1].get("verified_final") or 0)
        norm = _normalize_player_material(
            prow, source=prow.get("source") or "legacy_coverage",
            verified_final=game_verified,
            row_manifest_hash=prow.get("row_manifest_hash"))
        digests.append((str(player), _player_state_digest(norm)))
    return _payload_hash(sorted(digests))


def _sync_coverage_state(
        db, game_id, row, *, player_items=None, now_iso, source,
        source_revision, payload_hash, change_reason,
        player_row_manifest=None, existing_cov=None, existing_players=None,
        update_players=True, change_details=None):
    """Persist one material coverage state (game + per-player revisions).

    Identical verified final/player manifests return ``unchanged`` and keep
    the original availability timestamp/revision; the caller may still update
    current-row freshness/attempt counters.
    """
    if existing_cov is not None and not _load_game_revision_rows(db, game_id):
        _ensure_legacy_seed_for_existing(
            db, game_id, existing_cov, existing_players or {},
            now_iso=now_iso, player_row_manifest=player_row_manifest)
    verified = int(row.get("verified_final") or 0)
    player_results = []
    player_digests = []
    player_norms = []
    current_items = list(player_items or ())
    if update_players and current_items:
        for item in current_items:
            player = str(item.get("player"))
            manifest = (player_row_manifest or {}).get(player)
            norm = _normalize_player_material(
                item, source=source, verified_final=verified,
                row_manifest_hash=manifest)
            digest = _player_state_digest(norm)
            player_digests.append((player, digest))
            player_norms.append((player, norm))
        manifest_digest = _payload_hash(sorted(player_digests))
        game_result = _write_game_state_revision(
            db, game_id, row, available_from=now_iso, observed_at=now_iso,
            source=source, source_revision=source_revision,
            payload_hash=payload_hash, change_reason=change_reason,
            change_details=change_details, player_digests=player_digests,
            player_manifest_digest=manifest_digest)
        for player, norm in player_norms:
            pres = _write_player_state_revision(
                db, game_id, player, norm, available_from=now_iso,
                observed_at=now_iso, source=source,
                source_revision=source_revision, payload_hash=payload_hash,
                change_reason=change_reason,
                change_details=change_details)
            player_results.append(pres)
    else:
        manifest_digest = _existing_player_manifest_digest(db, game_id)
        game_result = _write_game_state_revision(
            db, game_id, row, available_from=now_iso, observed_at=now_iso,
            source=source, source_revision=source_revision,
            payload_hash=payload_hash, change_reason=change_reason,
            change_details=change_details,
            player_manifest_digest=manifest_digest)
    revision = game_result.get("revision") or {}
    if game_result.get("unchanged"):
        # Identical verified state: preserve original completion availability
        # and completion revision identity; only freshness changes.
        known = revision.get("final_known_from")
        if known is None and row.get("verified_final"):
            known = (existing_cov.get("final_known_from")
                     if existing_cov else None)
        row["final_known_from"] = known
        if revision.get("final_source") is not None:
            row["final_source"] = revision.get("final_source")
        if revision.get("final_revision") is not None:
            row["final_revision"] = revision.get("final_revision")
        if revision.get("final_payload_hash") is not None:
            row["final_payload_hash"] = revision.get("final_payload_hash")
    elif game_result.get("appended"):
        known = revision.get("final_known_from")
        if known is None and row.get("verified_final"):
            known = revision.get("available_from") or now_iso
        row["final_known_from"] = known
        if row.get("final_source") is None:
            row["final_source"] = source
    completion_known = None
    if row.get("verified_final") and not int(row.get("stale") or 0):
        completion_known = (revision.get("final_known_from")
                            or (revision.get("available_from")
                                if not revision.get("legacy") else None))
        if completion_known is None and not revision.get("legacy"):
            completion_known = revision.get("available_from")
    return {
        "row": row,
        "players": current_items,
        "revision": revision,
        "gameResult": game_result,
        "playerResults": player_results,
        "stateChanged": bool(game_result.get("appended")),
        "appended": bool(game_result.get("appended")),
        "unchanged": bool(game_result.get("unchanged")),
        "completionKnownFrom": completion_known,
    }


# ---------------------------------------------------------------------------
# As-of coverage resolver (shared with B07/history consumers)
# ---------------------------------------------------------------------------

def _decode_game_state_output(row):
    decoded = _decode_revision_row(row)
    return decoded


def _selected_interval_row(rows, cutoff_iso):
    selected = None
    future = None
    for row in rows:
        start = _canonical_iso(row.get("available_from"))
        until = _canonical_iso(row.get("available_until"))
        if start is None:
            continue
        if start <= cutoff_iso and (until is None or until > cutoff_iso):
            selected = row
        elif start > cutoff_iso and future is None:
            future = row
    return selected, future


class FinalCoverageResolver:
    """Read-only chronological resolver for game/player final coverage state.

    Half-open availability intervals are ``[available_from, available_until)``.
    Queries select only states known at ``as_of`` and never substitute a later
    completion for an earlier pending observation.  Schema-v1 current rows
    without revision history fall back conservatively with explicit legacy
    availability metadata.
    """

    def __init__(self, db):
        self.db = db

    def _load_current_game(self, game_id):
        if self.db is None or not _table_exists(self.db, "final_game_coverage"):
            return None
        try:
            columns = {row[1] for row in self.db.execute(
                "PRAGMA table_info(final_game_coverage)")}
            if "game" not in columns:
                return None
            return _one_dict(self.db.execute(
                "SELECT * FROM final_game_coverage WHERE game=?",
                (str(game_id),)))
        except sqlite3.Error:
            return None

    def _load_current_player(self, game_id, player_id):
        if self.db is None or not _table_exists(self.db, "final_player_coverage"):
            return None
        try:
            return _one_dict(self.db.execute(
                "SELECT * FROM final_player_coverage WHERE game=? AND player=?",
                (str(game_id), str(player_id))))
        except sqlite3.Error:
            return None

    @staticmethod
    def _game_fields_from_state(state, *, selected, future_known,
                                availability_from, availability_until,
                                state_revision, state_digest, legacy,
                                availability_known, availability_basis,
                                source_table, checked=True, present=True,
                                known_at_cutoff=False):
        state = state or {}
        verified = bool(state.get("verified_final")) and not bool(state.get("stale"))
        return {
            "game": str(state.get("game") or ""),
            "checked": bool(checked),
            "present": bool(present),
            "known": bool(selected),
            "knownAtCutoff": bool(known_at_cutoff),
            "futureKnown": bool(future_known),
            "selected": bool(selected),
            "sourceTable": source_table,
            "state": state,
            "stateRevision": state_revision,
            "stateDigest": state_digest,
            "availabilityFrom": availability_from,
            "availabilityUntil": availability_until,
            "availabilityKnown": bool(availability_known),
            "availabilityBasis": availability_basis,
            "legacy": bool(legacy),
            "verifiedFinal": verified,
            "stale": bool(state.get("stale")),
            "finalKnownFrom": state.get("final_known_from"),
            "finalObservedAt": state.get("final_observed_at"),
            "finalSource": state.get("final_source"),
            "finalRevision": state.get("final_revision"),
            "finalPayloadHash": state.get("final_payload_hash"),
            "coverageStatus": state.get("coverage_status"),
            "finalStatus": state.get("final_status"),
            "boxComplete": bool(state.get("box_complete")),
            "dnpStatusComplete": bool(state.get("dnp_status_complete")),
            "playerCoverageComplete": bool(state.get("player_coverage_complete")),
            "requiredPlayers": _unique(_json_list(state.get("required_players"))),
            "availablePlayers": _unique(_json_list(state.get("available_players"))),
            "missingPlayers": _unique(_json_list(state.get("missing_players"))),
            "unresolvedReasons": _unique(_json_list(state.get("unresolved_reasons"))),
            "optionalGaps": _unique(_json_list(state.get("optional_gaps"))),
            "scheduleState": state.get("schedule_state"),
            "scheduleStatusText": state.get("schedule_status_text"),
            "source": state.get("source"),
            "sourceRevision": state.get("source_revision"),
            "payloadHash": state.get("payload_hash"),
            "changeReason": state.get("change_reason"),
        }

    def resolve_game(self, game_id, as_of):
        cutoff_iso = _canonical_iso(as_of)
        if cutoff_iso is None:
            raise ValueError("as_of needs a valid timestamp")
        game_id = str(game_id)
        rows = _load_game_revision_rows(self.db, game_id) if self.db is not None else []
        if rows:
            selected, future = _selected_interval_row(rows, cutoff_iso)
            if selected is not None:
                state = _decode_game_state_output(selected)
                state["game"] = game_id
                # As-of view: a selected interval's future end boundary is
                # not known at the earlier cutoff and must not leak into a
                # historical grade payload (raw audit uses coverage_history).
                result = self._game_fields_from_state(
                    state, selected=True, future_known=False,
                    availability_from=selected.get("available_from"),
                    availability_until=None,
                    state_revision=selected.get("state_revision"),
                    state_digest=selected.get("state_digest"),
                    legacy=selected.get("legacy"),
                    availability_known=selected.get("availability_known"),
                    availability_basis=selected.get("availability_basis"),
                    source_table="revisions", checked=True, present=True,
                    known_at_cutoff=bool(int(
                        selected.get("availability_known", 1))))
                result["game"] = game_id
                result["asOf"] = cutoff_iso
                return result
            if future is not None:
                state = _decode_game_state_output(future)
                state["game"] = game_id
                result = self._game_fields_from_state(
                    state, selected=False, future_known=True,
                    availability_from=future.get("available_from"),
                    availability_until=None,
                    state_revision=future.get("state_revision"),
                    state_digest=future.get("state_digest"),
                    legacy=future.get("legacy"),
                    availability_known=future.get("availability_known"),
                    availability_basis=future.get("availability_basis"),
                    source_table="revisions", checked=True, present=True,
                    known_at_cutoff=False)
                result["game"] = game_id
                result["asOf"] = cutoff_iso
                result["futureState"] = state
                return result
        current = self._load_current_game(game_id)
        if current is None:
            return {
                **self._game_fields_from_state(
                    {}, selected=False, future_known=False,
                    availability_from=None, availability_until=None,
                    state_revision=None, state_digest=None, legacy=False,
                    availability_known=False, availability_basis=None,
                    source_table=None, checked=False, present=False),
                "game": game_id, "asOf": cutoff_iso,
            }
        state = _decode_revision_row(current)
        state["game"] = game_id
        declared_text = (state.get("final_known_from")
                         or state.get("final_observed_at"))
        declared_iso = _canonical_iso(declared_text)
        if declared_iso is not None:
            if declared_iso <= cutoff_iso:
                selected = True
                future_known = False
                known_at_cutoff = True
                availability_known = False
                basis = ("legacy_declared_final_known_from"
                         if state.get("final_known_from")
                         else "legacy_declared_final_observed_at")
            else:
                selected = False
                future_known = True
                known_at_cutoff = False
                availability_known = False
                basis = ("legacy_declared_final_known_from"
                         if state.get("final_known_from")
                         else "legacy_declared_final_observed_at")
        else:
            # Legacy verified final with no completion timestamp: conservative
            # unknown availability (old resolver blocked forever).
            selected = bool(int(state.get("verified_final") or 0))
            future_known = False
            known_at_cutoff = False
            availability_known = False
            basis = "legacy_unknown"
        result = self._game_fields_from_state(
            state, selected=selected, future_known=future_known,
            availability_from=declared_iso,
            availability_until=None, state_revision=None,
            state_digest=None, legacy=True,
            availability_known=availability_known,
            availability_basis=basis, source_table="current",
            checked=True, present=True, known_at_cutoff=known_at_cutoff)
        result["game"] = game_id
        result["asOf"] = cutoff_iso
        if future_known:
            result["futureState"] = state
        return result

    @staticmethod
    def _player_fields_from_row(row, *, selected, future_known,
                                availability_from, availability_until,
                                state_revision, legacy,
                                availability_known, availability_basis,
                                source_table, known_at_cutoff):
        state = row or {}
        return {
            "present": bool(row),
            "checked": bool(row),
            "known": bool(selected),
            "knownAtCutoff": bool(known_at_cutoff),
            "futureKnown": bool(future_known),
            "selected": bool(selected),
            "sourceTable": source_table,
            "state": state,
            "stateRevision": state_revision,
            "availabilityFrom": availability_from,
            "availabilityUntil": availability_until,
            "availabilityKnown": bool(availability_known),
            "availabilityBasis": availability_basis,
            "legacy": bool(legacy),
            "available": bool(state.get("available")),
            "status": state.get("status") or state.get("status_canonical"),
            "statusCanonical": state.get("status_canonical"),
            "resultState": state.get("result_state"),
            "boxComplete": bool(state.get("box_complete")),
            "statusComplete": bool(state.get("status_complete")),
            "documented": bool(state.get("status_documented")),
            "unresolvedReason": state.get("unresolved_reason"),
            "appearanceRevision": state.get("appearance_revision"),
            "boxKnownFrom": state.get("box_known_from"),
            "source": state.get("source"),
            "verifiedFinal": bool(state.get("verified_final")),
        }

    def resolve_player(self, game_id, player_id, as_of):
        cutoff_iso = _canonical_iso(as_of)
        if cutoff_iso is None:
            raise ValueError("as_of needs a valid timestamp")
        game_id, player_id = str(game_id), str(player_id)
        rows = (_load_player_revision_rows(self.db, game_id, player_id)
                if self.db is not None else [])
        if rows:
            selected, future = _selected_interval_row(rows, cutoff_iso)
            if selected is not None:
                state = _decode_revision_row(selected)
                state["game"] = game_id
                state["player"] = player_id
                return {
                    **self._player_fields_from_row(
                        state, selected=True, future_known=False,
                        availability_from=selected.get("available_from"),
                        availability_until=None,
                        state_revision=selected.get("state_revision"),
                        legacy=selected.get("legacy"),
                        availability_known=selected.get("availability_known"),
                        availability_basis=selected.get("availability_basis"),
                        source_table="revisions",
                        known_at_cutoff=bool(int(
                            selected.get("availability_known", 1)))),
                    "game": game_id, "player": player_id, "asOf": cutoff_iso}
            if future is not None:
                state = _decode_revision_row(future)
                state["game"] = game_id
                state["player"] = player_id
                return {
                    **self._player_fields_from_row(
                        state, selected=False, future_known=True,
                        availability_from=future.get("available_from"),
                        availability_until=None,
                        state_revision=future.get("state_revision"),
                        legacy=future.get("legacy"),
                        availability_known=future.get("availability_known"),
                        availability_basis=future.get("availability_basis"),
                        source_table="revisions", known_at_cutoff=False),
                    "game": game_id, "player": player_id, "asOf": cutoff_iso,
                    "futureState": state}
        current = self._load_current_player(game_id, player_id)
        if current is None:
            return {
                **self._player_fields_from_row(
                    None, selected=False, future_known=False,
                    availability_from=None, availability_until=None,
                    state_revision=None, legacy=False,
                    availability_known=False, availability_basis=None,
                    source_table=None, known_at_cutoff=False),
                "game": game_id, "player": player_id, "asOf": cutoff_iso}
        state = dict(current)
        state["game"] = game_id
        state["player"] = player_id
        declared = (_canonical_iso(state.get("box_known_from"))
                    or _canonical_iso(state.get("observed_at")))
        selected = declared is None or declared <= cutoff_iso
        known_at_cutoff = declared is not None and declared <= cutoff_iso
        return {
            **self._player_fields_from_row(
                state, selected=selected,
                future_known=bool(declared is not None and declared > cutoff_iso),
                availability_from=declared, availability_until=None,
                state_revision=None, legacy=True,
                availability_known=False,
                availability_basis=("legacy_declared_observation"
                                    if declared else "legacy_unknown"),
                source_table="current", known_at_cutoff=known_at_cutoff),
            "game": game_id, "player": player_id, "asOf": cutoff_iso}

    def resolve_players(self, game_id, as_of):
        cutoff_iso = _canonical_iso(as_of)
        if cutoff_iso is None:
            raise ValueError("as_of needs a valid timestamp")
        game_id = str(game_id)
        output = {}
        players = set()
        if self.db is not None:
            if _table_exists(self.db, "final_player_coverage_revisions"):
                try:
                    for (player,) in self.db.execute(
                            "SELECT DISTINCT player FROM "
                            "final_player_coverage_revisions WHERE game=?",
                            (game_id,)):
                        players.add(str(player))
                except sqlite3.Error:
                    pass
            if _table_exists(self.db, "final_player_coverage"):
                try:
                    for (player,) in self.db.execute(
                            "SELECT player FROM final_player_coverage "
                            "WHERE game=?", (game_id,)):
                        players.add(str(player))
                except sqlite3.Error:
                    pass
        for player in sorted(players):
            resolved = self.resolve_player(game_id, player, cutoff_iso)
            if resolved.get("knownAtCutoff"):
                output[player] = {
                    "knownAtCutoff": True,
                    "available": resolved.get("available"),
                    "status": resolved.get("status"),
                    "statusCanonical": resolved.get("statusCanonical"),
                    "resultState": resolved.get("resultState"),
                    "boxComplete": resolved.get("boxComplete"),
                    "statusComplete": resolved.get("statusComplete"),
                    "documented": resolved.get("documented"),
                    "unresolvedReason": resolved.get("unresolvedReason"),
                    "stateRevision": resolved.get("stateRevision"),
                    "availableFrom": resolved.get("availabilityFrom"),
                    "availabilityKnown": resolved.get("availabilityKnown"),
                    "availabilityBasis": resolved.get("availabilityBasis"),
                    "legacy": resolved.get("legacy"),
                    "source": resolved.get("source"),
                }
        return output

    def resolve(self, game_id, player_id, as_of):
        cutoff_iso = _canonical_iso(as_of)
        if cutoff_iso is None:
            raise ValueError("as_of needs a valid timestamp")
        game = self.resolve_game(game_id, cutoff_iso)
        result = {
            **game,
            "checked": game.get("checked"),
            "present": game.get("present"),
            "blocksScoring": False,
            "completionReason": None,
            "playerCoverage": None,
            "player": None,
        }
        future = game.get("futureKnown")
        selected = game.get("selected")
        if not game.get("present"):
            return result
        if future and not selected:
            state = game.get("futureState") or game.get("state") or {}
            verified = bool(state.get("verified_final")) and not bool(state.get("stale"))
            result["verifiedFinal"] = verified
            if verified:
                completion_text = (state.get("final_known_from")
                                   or state.get("final_observed_at"))
                result["blocksScoring"] = True
                result["completionReason"] = "verified_completion_not_yet_observed"
                result["finalKnownFrom"] = completion_text
            return result
        state = game.get("state") or {}
        verified = bool(state.get("verified_final")) and not bool(state.get("stale"))
        result["verifiedFinal"] = verified
        if not verified:
            return result
        completion_text = (state.get("final_known_from")
                           or state.get("final_observed_at"))
        completion_dt = _canonical_iso(completion_text)
        if completion_dt is None or completion_dt > cutoff_iso:
            result["blocksScoring"] = True
            result["completionReason"] = "verified_completion_not_yet_observed"
            return result
        if player_id is not None:
            player_resolved = self.resolve_player(game_id, player_id, cutoff_iso)
            result["player"] = player_resolved
            required = set(game.get("requiredPlayers") or ())
            player_selected = (player_resolved.get("selected")
                               or player_resolved.get("knownAtCutoff"))
            if player_selected and player_resolved.get("sourceTable") == "revisions":
                # Selected player coverage for a revision-backed state.
                state_player = player_resolved
            elif player_selected and player_resolved.get("sourceTable") == "current":
                state_player = player_resolved
            elif (game.get("sourceTable") == "current"
                  and player_resolved.get("present")):
                # Legacy current-row fallback mirrors the pre-B02 behavior;
                # legacy availability remains explicitly marked unknown.
                state_player = player_resolved
            else:
                state_player = None
            if state_player is not None:
                result["playerCoverage"] = {
                    "available": bool(state_player.get("available")),
                    "status": state_player.get("statusCanonical")
                    or state_player.get("status"),
                    "resultState": state_player.get("resultState"),
                    "boxComplete": bool(state_player.get("boxComplete")),
                    "statusComplete": bool(state_player.get("statusComplete")),
                    "stateRevision": state_player.get("stateRevision"),
                    "availableFrom": state_player.get("availabilityFrom"),
                    "legacy": state_player.get("legacy"),
                    "availabilityBasis": state_player.get("availabilityBasis"),
                }
                if not state_player.get("available"):
                    result["blocksScoring"] = True
                    result["completionReason"] = "verified_final_missing_player_status"
                    return result
            elif (game.get("sourceTable") == "revisions"
                  and str(player_id) in required):
                result["blocksScoring"] = True
                result["completionReason"] = "verified_final_missing_player_status"
                return result
            elif player_resolved.get("present"):
                # Legacy current row exists but its declared observation time
                # is after the cutoff: treat as not yet documented.
                if (not player_resolved.get("known")) and str(player_id) in required:
                    result["blocksScoring"] = True
                    result["completionReason"] = "verified_final_missing_player_status"
                    return result
        return result


def resolve_game_coverage_at(db, game_id, as_of, *, resolver=None):
    runtime = resolver or FinalCoverageResolver(db)
    return runtime.resolve_game(game_id, as_of)


def resolve_player_coverage_at(db, game_id, player_id, as_of, *, resolver=None):
    runtime = resolver or FinalCoverageResolver(db)
    return runtime.resolve_player(game_id, player_id, as_of)


def resolve_at(db, game_id, player_id, as_of, *, resolver=None):
    runtime = resolver or FinalCoverageResolver(db)
    return runtime.resolve(game_id, player_id, as_of)


def coverage_history(db, *, game=None, player=None):
    """Return chronological raw state revisions for audit/B07 handoff."""
    output = {"game": [], "player": []}
    if game is not None:
        output["game"] = [_decode_revision_row(row)
                          for row in _load_game_revision_rows(db, game)]
    if game is not None and player is not None:
        output["player"] = [_decode_revision_row(row)
                            for row in _load_player_revision_rows(
                                db, game, player)]
    elif game is not None and player is None:
        output["player"] = [_decode_revision_row(row)
                            for row in _load_player_revision_rows(db, game)]
    elif player is not None and _table_exists(
            db, "final_player_coverage_revisions"):
        output["player"] = [_decode_revision_row(row) for row in
                            _rows_as_dicts(db.execute(
                                "SELECT * FROM final_player_coverage_revisions "
                                "WHERE player=? ORDER BY game, available_from",
                                (str(player),)))]
    return output


# ---------------------------------------------------------------------------
# Source observations
# ---------------------------------------------------------------------------

OBSERVATION_REJECTED_ATTEMPTS_KEY = "rejectedAttempts"
_OBSERVATION_AUDIT_DETAIL_KEYS = frozenset({
    OBSERVATION_REJECTED_ATTEMPTS_KEY,
    "stateConflict",
    "conflictCode",
    "conflictReason",
    "coverageConflict",
    "coverageConflictCode",
    "attemptKey",
    "disposition",
    "currentObservedAt",
    "currentStatus",
    "reason",
})


def _observation_instant(value):
    """Return a canonical UTC instant for observation ordering comparisons."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        parsed = _timestamp(value)
    except Exception:
        return None
    return parsed.astimezone(timezone.utc)


def _observation_rejected_attempts(details):
    parsed = _json_dict(details)
    attempts = parsed.get(OBSERVATION_REJECTED_ATTEMPTS_KEY)
    if not isinstance(attempts, list):
        return []
    return [dict(item) for item in attempts if isinstance(item, dict)]


def _observation_attempt_details(details):
    parsed = _json_dict(details)
    return {key: value for key, value in parsed.items()
            if key not in _OBSERVATION_AUDIT_DETAIL_KEYS}


def _observation_partition_list(value):
    return sorted(_unique(_json_list(value)))


def _observation_attempt_key(*, status, source, source_revision, payload_hash,
                             observed_at, known_from, available_at,
                             required_partitions, available_partitions,
                             missing_partitions, row_count, error, details):
    observed_iso = _canonical_iso(observed_at)
    known_iso = _canonical_iso(known_from) if known_from is not None else None
    available_iso = (_canonical_iso(available_at)
                     if available_at is not None else None)
    return _payload_hash({
        "status": status,
        "source": source,
        "sourceRevision": source_revision,
        "payloadHash": payload_hash,
        "observedAt": (observed_iso if observed_iso is not None
                       else observed_at),
        "knownFrom": known_iso,
        "availableAt": available_iso,
        "requiredPartitions": _observation_partition_list(
            required_partitions),
        "availablePartitions": _observation_partition_list(
            available_partitions),
        "missingPartitions": _observation_partition_list(
            missing_partitions),
        "rowCount": row_count,
        "error": error,
        "details": _observation_attempt_details(details),
    })


def _merge_rejected_attempts(attempts):
    by_key = {}
    for item in attempts or ():
        if not isinstance(item, dict):
            continue
        entry = dict(item)
        key = str(entry.get("attemptKey") or _payload_hash(entry))
        entry.setdefault("attemptKey", key)
        by_key[key] = entry

    def sort_key(item):
        instant = _observation_instant(item.get("observedAt"))
        return (instant or datetime.min.replace(tzinfo=timezone.utc),
                str(item.get("attemptKey") or ""), _canonical(item))

    return sorted(by_key.values(), key=sort_key)


def _observation_attempt_action(
        existing, *, status, source, source_revision, payload_hash,
        observed_at, known_from, available_at, required_partitions,
        available_partitions, missing_partitions, row_count, error,
        details):
    """Classify one incoming source attempt against the current observation."""
    incoming_instant = _observation_instant(observed_at)
    incoming_iso = _canonical_iso(observed_at)
    existing_instant = None
    existing_iso = None
    for key in ("observed_at", "last_attempt_at", "updated_at",
                "first_attempt_at"):
        candidate = _observation_instant(existing.get(key))
        if candidate is not None:
            existing_instant = candidate
            existing_iso = _canonical_iso(existing.get(key))
            break
    success = status in {"ok", "partial"}
    existing_status = existing.get("status")
    existing_success = existing_status in {"ok", "partial"}
    attempt_key = _observation_attempt_key(
        status=status, source=source, source_revision=source_revision,
        payload_hash=payload_hash, observed_at=observed_at,
        known_from=known_from, available_at=available_at,
        required_partitions=required_partitions,
        available_partitions=available_partitions,
        missing_partitions=missing_partitions, row_count=row_count,
        error=error, details=details)
    rejected = _observation_rejected_attempts(existing.get("details"))
    matching_rejection = next(
        (item for item in rejected
         if str(item.get("attemptKey")) == attempt_key), None)
    duplicate_rejection = matching_rejection is not None
    base = {
        "incomingObservedAt": (incoming_iso if incoming_iso is not None
                               else observed_at),
        "currentObservedAt": existing_iso,
        "currentStatus": existing_status,
        "attemptKey": attempt_key,
        "existingRejection": matching_rejection,
    }
    if not existing or existing_instant is None or incoming_instant is None:
        return {**base, "action": "accept", "reason": None,
                "duplicate": False}
    if incoming_instant < existing_instant:
        return {**base, "action": "reject_out_of_order",
                "reason": "observation_out_of_order",
                "duplicate": duplicate_rejection}
    if incoming_instant > existing_instant:
        return {**base, "action": "accept", "reason": None,
                "duplicate": False}
    # Same canonical observation instant: resolve the conflict explicitly.
    if success and existing_success:
        same_content = (
            existing.get("last_success_revision") == source_revision
            and existing.get("last_success_payload_hash") == payload_hash)
        same_known = (
            _canonical_iso(existing.get("known_from"))
            == _canonical_iso(known_from))
        idempotent = (
            same_content and same_known and existing_status == status
            and _canonical_iso(existing.get("observed_at")) == incoming_iso)
        if idempotent:
            return {**base, "action": "idempotent", "reason": None,
                    "duplicate": False}
        if same_content:
            return {**base, "action": "accept", "reason": None,
                    "duplicate": False}
        return {**base, "action": "reject_same_timestamp_conflict",
                "reason": "observation_same_timestamp_conflict",
                "duplicate": duplicate_rejection}
    if not success and not existing_success:
        existing_key = _observation_attempt_key(
            status=existing_status, source=existing.get("source"),
            source_revision=existing.get("source_revision"),
            payload_hash=existing.get("payload_hash"),
            observed_at=existing.get("observed_at"),
            known_from=existing.get("known_from"),
            available_at=existing.get("available_at"),
            required_partitions=existing.get("required_partitions"),
            available_partitions=existing.get("available_partitions"),
            missing_partitions=existing.get("missing_partitions"),
            row_count=existing.get("row_count"),
            error=existing.get("error"),
            details=existing.get("details"))
        if existing_key == attempt_key:
            return {**base, "action": "idempotent", "reason": None,
                    "duplicate": False}
        return {**base, "action": "reject_same_timestamp_conflict",
                "reason": "observation_same_timestamp_conflict",
                "duplicate": duplicate_rejection}
    if success and not existing_success:
        # A same-instant available observation replaces a failed/placeholder
        # observation at the same canonical instant.
        return {**base, "action": "accept", "reason": None,
                "duplicate": False}
    return {**base, "action": "reject_same_timestamp_conflict",
            "reason": "observation_same_timestamp_conflict",
            "duplicate": duplicate_rejection}


def _observation_rejected_entry(
        attempt, *, status, source, source_revision, payload_hash,
        observed_at, known_from, available_at, required_partitions,
        available_partitions, missing_partitions, row_count, error,
        details, conflict_code=None):
    detail_obj = _json_dict(details)
    reason = attempt.get("reason") or "observation_conflict"
    entry = {
        "attemptKey": attempt.get("attemptKey"),
        "disposition": attempt.get("action"),
        "reason": reason,
        "conflictReason": conflict_code or reason,
        "stateConflict": bool(conflict_code or reason),
        "status": status,
        "source": source,
        "sourceRevision": source_revision,
        "payloadHash": payload_hash,
        "observedAt": (attempt.get("incomingObservedAt")
                       if attempt.get("incomingObservedAt") is not None
                       else _canonical_iso(observed_at)),
        "knownFrom": (_canonical_iso(known_from)
                      if known_from is not None else None),
        "availableAt": (_canonical_iso(available_at)
                        if available_at is not None else None),
        "requiredPartitions": _observation_partition_list(
            required_partitions),
        "availablePartitions": _observation_partition_list(
            available_partitions),
        "missingPartitions": _observation_partition_list(
            missing_partitions),
        "rowCount": row_count,
        "error": error,
        "errorCode": detail_obj.get("errorCode"),
        "currentObservedAt": attempt.get("currentObservedAt"),
        "currentStatus": attempt.get("currentStatus"),
    }
    if conflict_code:
        entry["coverageConflict"] = conflict_code
    return entry


def _coverage_conflict_safe(db, game_id, timestamp):
    """True when coverage sync at ``timestamp`` cannot mutate accepted state."""
    rows = _load_game_revision_rows(db, game_id)
    if not rows:
        return False
    latest = rows[-1]
    latest_instant = _observation_instant(latest.get("available_from"))
    incoming_instant = _observation_instant(timestamp)
    if latest_instant is None or incoming_instant is None:
        return False
    if incoming_instant < latest_instant:
        return True
    return (incoming_instant == latest_instant
            and int(latest.get("verified_final") or 0) == 1)


def _upsert_observation(db, *, unit_id, game=None, season=None, kind, source,
                        status, source_revision=None, payload_hash=None,
                        observed_at, known_from=None, available_at=None,
                        required_partitions=None, available_partitions=None,
                        missing_partitions=None, row_count=None, error=None,
                        details=None, conflict_code=None,
                        force_reject=False):
    existing = load_observation(db, unit_id) or {}
    attempt = _observation_attempt_action(
        existing, status=status, source=source,
        source_revision=source_revision, payload_hash=payload_hash,
        observed_at=observed_at, known_from=known_from,
        available_at=available_at,
        required_partitions=required_partitions,
        available_partitions=available_partitions,
        missing_partitions=missing_partitions, row_count=row_count,
        error=error, details=details)
    action = attempt["action"]
    if force_reject and action in {"accept", "idempotent"}:
        action = "reject_conflict"
        attempt = {**attempt, "action": action,
                   "reason": "observation_conflict",
                   "duplicate": False}
    if action == "idempotent":
        return existing
    if action.startswith("reject_"):
        if attempt.get("duplicate"):
            return existing
        existing_details = _json_dict(existing.get("details"))
        rejected = _observation_rejected_attempts(existing.get("details"))
        rejected = _merge_rejected_attempts(rejected + [
            _observation_rejected_entry(
                attempt, status=status, source=source,
                source_revision=source_revision, payload_hash=payload_hash,
                observed_at=observed_at, known_from=known_from,
                available_at=available_at,
                required_partitions=required_partitions,
                available_partitions=available_partitions,
                missing_partitions=missing_partitions, row_count=row_count,
                error=error, details=details,
                conflict_code=conflict_code)])
        updated = dict(existing)
        existing_details[OBSERVATION_REJECTED_ATTEMPTS_KEY] = rejected
        updated["details"] = _dumps(existing_details)
        _replace_row(db, "final_source_observations", updated)
        return updated
    success = status in {"ok", "partial"}
    existing_details = _json_dict(existing.get("details"))
    preserved = _observation_rejected_attempts(existing.get("details"))
    if details is not None:
        merged_details = _json_dict(details)
        incoming_rejected = _observation_rejected_attempts(details)
    else:
        merged_details = dict(existing_details)
        incoming_rejected = []
    merged_rejected = _merge_rejected_attempts(
        preserved + incoming_rejected)
    if merged_rejected:
        merged_details[OBSERVATION_REJECTED_ATTEMPTS_KEY] = merged_rejected
    else:
        merged_details.pop(OBSERVATION_REJECTED_ATTEMPTS_KEY, None)
    if details is not None or merged_rejected:
        details_value = _dumps(merged_details)
    else:
        details_value = existing.get("details")
    attempts = int(existing.get("attempts") or 0) + 1
    row = _observation_row(
        unit_id=str(unit_id), game=(str(game) if game is not None else None),
        season=(str(season) if season is not None else None),
        kind=kind, source=source, status=status,
        observation_state=("available" if success else "failed"),
        source_revision=(source_revision if source_revision is not None
                         else existing.get("source_revision")),
        payload_hash=(payload_hash if payload_hash is not None
                      else existing.get("payload_hash")),
        observed_at=observed_at,
        known_from=(known_from if success and known_from is not None
                    else existing.get("known_from")),
        available_at=(available_at if success and available_at is not None
                      else existing.get("available_at")),
        required_partitions=_dumps(
            _json_list(required_partitions) if required_partitions is not None
            else _json_list(existing.get("required_partitions"))),
        available_partitions=_dumps(
            _json_list(available_partitions) if available_partitions is not None
            else _json_list(existing.get("available_partitions"))),
        missing_partitions=_dumps(
            _json_list(missing_partitions) if missing_partitions is not None
            else _json_list(existing.get("missing_partitions"))),
        row_count=(row_count if row_count is not None
                   else existing.get("row_count")),
        attempts=attempts,
        error=(None if success else (error or existing.get("error"))),
        details=details_value,
        last_success_revision=(
            source_revision if success and source_revision is not None
            else existing.get("last_success_revision")),
        last_success_payload_hash=(
            payload_hash if success and payload_hash is not None
            else existing.get("last_success_payload_hash")),
        last_success_known_from=(
            known_from if success and known_from is not None
            else existing.get("last_success_known_from")),
        last_success_at=(
            observed_at if success else existing.get("last_success_at")),
        first_attempt_at=(existing.get("first_attempt_at") or observed_at),
        last_attempt_at=observed_at, updated_at=observed_at,
    )
    _replace_row(db, "final_source_observations", row)
    return row


# ---------------------------------------------------------------------------
# Priority context / backlog
# ---------------------------------------------------------------------------

def _extract_game_ids(value, known_ids, depth=0, seen=None):
    result = set()
    seen = set() if seen is None else seen
    if depth > 8:
        return result
    if isinstance(value, (bytes, bytearray, memoryview)):
        try:
            value = bytes(value).decode()
        except Exception:
            return result
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return result
        if text in known_ids:
            result.add(text)
        parsed = None
        if text[:1] in "[{\"0-9-":
            try:
                parsed = json.loads(text)
            except Exception:
                parsed = None
        if parsed is not None and parsed is not value:
            result.update(_extract_game_ids(parsed, known_ids, depth + 1, seen))
        for token in re.split(r"[\s,;|]+", text):
            token = token.strip("\"'")
            if token in known_ids:
                result.add(token)
        for match in re.findall(r"\b\d{10}\b", text):
            if match in known_ids:
                result.add(match)
        return result
    if isinstance(value, dict):
        identity = id(value)
        if identity in seen:
            return result
        seen.add(identity)
        selected_present = False
        for key in ("selectedGameIds", "selected_game_ids"):
            if key in value:
                selected_present = True
                result.update(_extract_game_ids(value[key], known_ids,
                                                depth + 1, seen))
        if selected_present:
            return result
        for key in ("gameId", "game_id", "id", "game", "gameIds", "game_ids"):
            if key in value:
                result.update(_extract_game_ids(value[key], known_ids,
                                                depth + 1, seen))
        for key in ("games", "gameInputs", "inputs", "selectedGames"):
            if key in value:
                result.update(_extract_game_ids(value[key], known_ids,
                                                depth + 1, seen))
        for item in value.values():
            if isinstance(item, (dict, list)):
                result.update(_extract_game_ids(item, known_ids, depth + 1, seen))
        return result
    if isinstance(value, (list, tuple)):
        for item in value:
            result.update(_extract_game_ids(item, known_ids, depth + 1, seen))
        return result
    if value is not None:
        text = str(value)
        if text in known_ids:
            result.add(text)
    return result


SNAPSHOT_CONTEXT_LIMIT = 24


def _recent_snapshot_context_rows(db, limit=SNAPSHOT_CONTEXT_LIMIT):
    """Most recent snapshot ``(issued, body)`` rows by actual UTC instant.

    SQL text ordering/limits cannot compare legacy offset timestamp spellings
    chronologically.  Valid rows are ordered by the parsed UTC instant through
    the shared ``utc_order`` helper (deterministic stored-text tie-break) and
    limited after parsing; each body is fetched with the original stored
    ``(league, roster, issued)`` key so timestamp identities are never
    rewritten.  Malformed or blank timestamps are skipped rather than
    promoted, and an all-invalid/empty table yields ``[]`` so priority
    selection continues with its ordinary no-snapshot context.
    """
    key_rows = db.execute(
        "SELECT league, roster, issued FROM snapshots").fetchall()
    valid = [row for row in key_rows
             if len(row) >= 3 and utc_order.parse_instant(row[2]) is not None]
    ordered = utc_order.sort_rows_by_timestamp(
        valid, lambda row: row[2], reverse=True)
    result = []
    for league, roster, issued in ordered[:max(0, int(limit))]:
        body_row = db.execute(
            "SELECT body FROM snapshots WHERE league=? AND roster=? AND issued=?",
            (league, roster, issued)).fetchone()
        if body_row is not None:
            result.append((issued, body_row[0]))
    return result


def _priority_context(db, schedule_games, focus_players=None, priority_games=None):
    known_ids = {str(game["id"]) for game in schedule_games}
    context = {
        "knownIds": known_ids,
        "decisionGames": set(),
        "snapshotGames": set(),
        "focusPlayers": {str(pid) for pid in (focus_players or ()) if pid},
        "focusTeams": defaultdict(set),
        "explicitGames": {str(game) for game in (priority_games or ()) if game},
    }
    if _table_exists(db, "lock_in_decisions"):
        try:
            for row in _rows_as_dicts(db.execute("SELECT * FROM lock_in_decisions")):
                if row.get("player_id"):
                    context["focusPlayers"].add(str(row["player_id"]))
                for column, value in row.items():
                    if column in {"decision_id", "league_id", "roster_id",
                                  "score_to_beat", "week", "deadline",
                                  "decision_at", "recorded_at", "action",
                                  "score_source", "eligibility_source",
                                  "scoring_weights", "comparison_scope"}:
                        continue
                    if value is None:
                        continue
                    context["decisionGames"].update(
                        _extract_game_ids(value, known_ids))
        except sqlite3.Error:
            pass
    if _table_exists(db, "snapshots"):
        try:
            rows = _recent_snapshot_context_rows(db)
            for issued, body in rows:
                try:
                    snapshot = _unpack_body(body)
                except Exception:
                    continue
                if not isinstance(snapshot, dict):
                    continue
                for item in snapshot.get("roster") or []:
                    if isinstance(item, dict) and item.get("playerId"):
                        context["focusPlayers"].add(str(item["playerId"]))
                    elif isinstance(item, str):
                        context["focusPlayers"].add(item)
                forecasts = snapshot.get("forecasts") or {}
                if isinstance(forecasts, dict):
                    for player_id, games in forecasts.items():
                        if player_id:
                            context["focusPlayers"].add(str(player_id))
                        if isinstance(games, list):
                            for game in games:
                                if not isinstance(game, dict):
                                    continue
                                gid = game.get("gameId") or game.get("id")
                                if gid is not None and str(gid) in known_ids:
                                    context["snapshotGames"].add(str(gid))
        except sqlite3.Error:
            pass
    for player in sorted(context["focusPlayers"]):
        try:
            row = db.execute(
                """SELECT body FROM appearances WHERE player=?
                   ORDER BY date DESC LIMIT 1""", (player,)).fetchone()
            if row:
                body = _unpack_body(row[0])
                if isinstance(body, dict) and body.get("team"):
                    context["focusTeams"][player].add(str(body["team"]))
        except sqlite3.Error:
            pass
        try:
            team_row = db.execute(
                """SELECT team FROM final_player_coverage WHERE player=?
                   AND team IS NOT NULL ORDER BY updated_at DESC LIMIT 1""",
                (player,)).fetchone()
            if team_row and team_row[0]:
                context["focusTeams"][player].add(str(team_row[0]))
        except sqlite3.Error:
            pass
    return context


def _priority_for_game(game, coverage, rows_players, required_players, context):
    game_id = str(game["id"])
    if game_id in context["explicitGames"] or game_id in context["decisionGames"]:
        return 400, "saved_decision"
    teams = {str(value) for value in
             (game.get("home_team"), game.get("away_team"))
             if value not in (None, "")}
    if coverage:
        teams.update(str(value) for value in
                     (coverage.get("home_team"), coverage.get("away_team"))
                     if value not in (None, ""))
    if game_id in context["snapshotGames"]:
        return 300, "recent_roster"
    if (set(rows_players) | set(required_players)) & context["focusPlayers"]:
        return 300, "recent_roster"
    focus_team_union = set()
    for player in context["focusPlayers"]:
        focus_team_union.update(context["focusTeams"].get(player, ()))
    if teams & focus_team_union:
        return 300, "recent_roster"
    state = game.get("state")
    verified = bool(coverage and coverage.get("verified_final"))
    stale = bool(coverage and coverage.get("stale"))
    if stale:
        return 220, "stale_changed"
    if state == "final" and not verified:
        return 240, "missing_official_final"
    if (state not in {"final", COVERAGE_POSTPONED, COVERAGE_CANCELLED}
            and not verified and _game_is_due(game, coverage)):
        return 230, "missing_final"
    if coverage and (coverage.get("coverage_status") == COVERAGE_FAILED
                     or coverage.get("last_error")):
        return 200, "previously_failed"
    if coverage and coverage.get("coverage_status") not in {
            COVERAGE_COMPLETE, COVERAGE_POSTPONED, COVERAGE_CANCELLED,
            COVERAGE_SCHEDULED}:
        return 180, "coverage_gap"
    return 50, "recheck"


def _game_is_due(game, coverage=None, now_dt=None):
    state = game.get("state")
    if state in {"final", COVERAGE_POSTPONED, COVERAGE_CANCELLED}:
        return state == "final"
    if coverage and coverage.get("verified_final"):
        return True
    now_dt = now_dt or datetime.now(timezone.utc)
    today = now_dt.astimezone(sources.ET).date().isoformat()
    date_text = game.get("date") or (coverage or {}).get("date")
    if not date_text:
        return False
    if str(date_text)[:10] < today:
        return True
    if str(date_text)[:10] > today:
        return False
    tipoff = game.get("tipoff") or (coverage or {}).get("tipoff")
    if not tipoff:
        return False
    try:
        return _timestamp(tipoff) <= now_dt
    except Exception:
        return False


def _write_backlog(db, game, coverage, *, state, reasons, reason=None,
                   priority=0, priority_class=None, now_iso, existing=None,
                   required_players=None, available_players=None):
    existing = existing or {}
    game_id = str(game["id"]) if isinstance(game, dict) else str(game)
    game = game if isinstance(game, dict) else {}
    if required_players is not None:
        required_list = sorted(set(required_players))
    else:
        required_list = sorted(set(_json_list(
            coverage.get("required_players") if coverage else [])))
    if available_players is not None:
        available_list = sorted(set(available_players))
    else:
        available_list = sorted(set(_json_list(
            coverage.get("available_players") if coverage else [])))
    if coverage is not None:
        needs_final = (state == BACKLOG_PENDING
                       and coverage.get("verified_final") != 1)
    else:
        needs_final = state == BACKLOG_PENDING
    row = _backlog_row(
        game=game_id,
        season=(game.get("season") or
                (coverage.get("season") if coverage else None)),
        date=(game.get("date") or (coverage.get("date") if coverage else None)),
        state=state,
        reason=(reason or (reasons[0] if reasons else state)),
        reasons=_dumps(_unique(reasons or [state])),
        priority=int(priority or existing.get("priority") or 0),
        priority_class=(priority_class or existing.get("priority_class")),
        requires_official_final=int(needs_final),
        required_players=_dumps(required_list),
        available_players=_dumps(available_list),
        attempts=int(existing.get("attempts") or 0),
        first_pending_at=existing.get("first_pending_at"),
        last_attempt_at=existing.get("last_attempt_at"),
        last_error=existing.get("last_error"), updated_at=now_iso,
        resolved_at=existing.get("resolved_at"),
        resolution=existing.get("resolution"),
    )
    if state == BACKLOG_PENDING:
        if existing.get("state") != BACKLOG_PENDING:
            row["attempts"] = 0
            row["first_pending_at"] = now_iso
            row["last_error"] = existing.get("last_error") if existing else None
            row["resolved_at"] = None
            row["resolution"] = None
        else:
            row["first_pending_at"] = existing.get("first_pending_at") or now_iso
    elif state == BACKLOG_RESOLVED:
        row["resolved_at"] = existing.get("resolved_at") or now_iso
        row["resolution"] = "complete"
        row["last_error"] = None
    else:
        row["first_pending_at"] = existing.get("first_pending_at")
        row["resolved_at"] = None
        row["resolution"] = None
        row["last_error"] = None
    _replace_row(db, "final_retry_backlog", row)
    return row


def _pending_backlog_rows(db):
    if not _table_exists(db, "final_retry_backlog"):
        return []
    return _rows_as_dicts(db.execute(
        "SELECT * FROM final_retry_backlog WHERE state=? "
        "ORDER BY priority DESC, date DESC, game", (BACKLOG_PENDING,)))


def _summary_counts(db):
    coverage_counts = defaultdict(int)
    verified = complete = stale = failed = 0
    if _table_exists(db, "final_game_coverage"):
        for row in db.execute(
                "SELECT coverage_status, verified_final, stale FROM final_game_coverage"):
            coverage_counts[row[0] or "unknown"] += 1
            verified += int(bool(row[1]))
            complete += int(row[0] == COVERAGE_COMPLETE)
            stale += int(row[0] == COVERAGE_STALE or bool(row[2]))
            failed += int(row[0] == COVERAGE_FAILED)
    backlog_states = defaultdict(int)
    priority_counts = defaultdict(int)
    pending_dates = []
    backlog_rows = (_rows_as_dicts(db.execute("SELECT * FROM final_retry_backlog"))
                    if _table_exists(db, "final_retry_backlog") else [])
    for row in backlog_rows:
        backlog_states[row["state"]] += 1
        if row["state"] == BACKLOG_PENDING:
            priority_counts[row.get("priority_class") or "unclassified"] += 1
            if row.get("date"):
                pending_dates.append(row["date"])
    recheck = _recheck_count(db)
    return {
        "coverage": {
            "total": int(sum(coverage_counts.values())),
            "byStatus": dict(sorted(coverage_counts.items())),
            "verifiedFinal": verified, "complete": complete,
            "stale": stale, "failed": failed,
        },
        "backlog": {
            "pending": int(backlog_states.get(BACKLOG_PENDING, 0)),
            "resolved": int(backlog_states.get(BACKLOG_RESOLVED, 0)),
            "postponed": int(backlog_states.get(BACKLOG_POSTPONED, 0)),
            "cancelled": int(backlog_states.get(BACKLOG_CANCELLED, 0)),
            "notDue": int(backlog_states.get(BACKLOG_NOT_DUE, 0)),
            "byPriorityClass": dict(sorted(priority_counts.items())),
            "oldestPendingDate": min(pending_dates) if pending_dates else None,
        },
        "recheckPending": int(recheck),
    }


def _recheck_count(db):
    if not _table_exists(db, "final_game_coverage"):
        return 0
    row = db.execute(
        """SELECT COUNT(*) FROM final_game_coverage
           WHERE verified_final=1 AND coverage_status=?
             AND final_source=? AND stale=0""",
        (COVERAGE_COMPLETE, OFFICIAL_FINAL_SOURCE)).fetchone()
    return int(row[0] or 0)


def pending_backlog(db, limit=None):
    if not _table_exists(db, "final_retry_backlog"):
        return []
    query = ("SELECT * FROM final_retry_backlog WHERE state=? "
             "ORDER BY priority DESC, date DESC, game")
    args = [BACKLOG_PENDING]
    if limit is not None:
        query += " LIMIT ?"
        args.append(int(limit))
    return _rows_as_dicts(db.execute(query, args))


def _recheck_candidates(db, now_iso, limit, window_days=None):
    if limit <= 0:
        return []
    query = (
        "SELECT c.*, COALESCE(b.priority, 0) AS priority, "
        "COALESCE(b.priority_class, 'recheck') AS priority_class "
        "FROM final_game_coverage c "
        "LEFT JOIN final_retry_backlog b ON b.game=c.game "
        "WHERE c.verified_final=1 AND c.coverage_status=? AND c.final_source=? "
        "AND c.stale=0 AND c.last_success_at IS NOT NULL AND c.last_success_at < ?")
    args = [COVERAGE_COMPLETE, OFFICIAL_FINAL_SOURCE, now_iso]
    if window_days is not None:
        threshold = (_timestamp(now_iso).astimezone(sources.ET).date()
                     - timedelta(days=int(window_days))).isoformat()
        query += " AND c.date >= ?"
        args.append(threshold)
    query += (" ORDER BY priority DESC, c.last_success_at ASC, c.date DESC, c.game "
              "LIMIT ?")
    args.append(int(limit))
    return _rows_as_dicts(db.execute(query, args))


# ---------------------------------------------------------------------------
# Schedule coverage synchronization
# ---------------------------------------------------------------------------

def sync_schedule_coverage(db, schedule_games, now, *, season=None,
                           focus_players=None, priority_games=None,
                           schedule_revision_id=None, schedule_source=None,
                           schedule_known_from=None):
    """Reconcile schedule metadata into persistent game/player coverage."""
    migrate(db)
    now_dt, now_iso = _now_pair(now)
    normalized = []
    seen = {}
    for raw in schedule_games or ():
        game = normalize_schedule_game(raw)
        if game["id"] in seen:
            normalized[seen[game["id"]]] = game
        else:
            seen[game["id"]] = len(normalized)
            normalized.append(game)
    context = _priority_context(db, normalized, focus_players, priority_games)
    existing_coverage = _load_all_coverage(db)
    existing_players = _load_all_player_coverage(db)
    existing_backlog = _load_all_backlog(db)
    for game in normalized:
        game_id = game["id"]
        cov = existing_coverage.get(game_id)
        backlog_row = existing_backlog.get(game_id)
        player_rows_map = existing_players.get(game_id, {})
        rows, known_from = _load_game_rows(db, game_id)
        prior_players = {str(player): body for player, body in player_rows_map.items()}
        required_extra = set(prior_players)
        if cov:
            required_extra.update(str(item) for item in _json_list(
                cov.get("required_players")))

        state = game["state"]
        stale = bool(cov and cov.get("stale"))
        stale_reason = cov.get("stale_reason") if cov else None
        had_final = bool(cov and (cov.get("verified_final") or cov.get("final_source")
                                  or cov.get("finalized")))
        if cov and had_final and state not in {COVERAGE_POSTPONED,
                                               COVERAGE_CANCELLED}:
            old_teams = {str(value) for value in
                         (cov.get("home_team"), cov.get("away_team"))
                         if value not in (None, "")}
            new_teams = {str(value) for value in
                         (game.get("home_team"), game.get("away_team"))
                         if value not in (None, "")}
            if old_teams and new_teams and old_teams != new_teams:
                stale = True
                stale_reason = stale_reason or "schedule_identity_changed"
            elif (not cov.get("teams_inferred") and old_teams and new_teams
                  and (str(cov.get("home_team") or "") != str(game.get("home_team") or "")
                       or str(cov.get("away_team") or "") != str(game.get("away_team") or ""))):
                stale = True
                stale_reason = stale_reason or "schedule_identity_changed"
            if cov.get("date") and game.get("date") and str(cov["date"]) != str(game["date"]):
                stale = True
                stale_reason = stale_reason or "schedule_date_changed"

        due = _game_is_due(game, cov, now_dt)
        existing_verified = bool(cov and cov.get("verified_final"))
        existing_source = cov.get("final_source") if cov else None
        source_verified = bool(
            existing_verified and not stale
            and existing_source in VERIFIED_FINAL_SOURCES)

        if source_verified and state == "final" and cov:
            # A schedule observation may refresh game metadata, but it must
            # not rewrite player-level coverage already verified by an
            # archive or official final at the same observation instant.
            # Re-deriving the state from schedule-only context can label a
            # missing-player archive final with different team-coverage
            # reasons and produce a same-timestamp conflict.  Preserve the
            # verified final state and update only schedule metadata.
            row = _coverage_from_existing(cov)
            row.update(
                game=game_id,
                season=(str(season) if season is not None
                        else (cov.get("season") if cov else None)),
                date=game.get("date") or (cov.get("date") if cov else None),
                tipoff=game.get("tipoff") or (cov.get("tipoff") if cov else None),
                week=(game.get("week") if game.get("week") is not None
                      else (cov.get("week") if cov else None)),
                home_team=(game.get("home_team") or cov.get("home_team")),
                away_team=(game.get("away_team") or cov.get("away_team")),
                teams_inferred=(0 if game.get("home_team") and game.get("away_team")
                                else cov.get("teams_inferred")),
                scheduled_status=int(game.get("status") or 0),
                schedule_state=state,
                schedule_status_text=(
                    game.get("status_text")
                    if game.get("status_text") is not None
                    else (cov.get("schedule_status_text") if cov else None)),
                schedule_revision_id=(schedule_revision_id
                                      or cov.get("schedule_revision_id")),
                schedule_source=(schedule_source
                                 or cov.get("schedule_source")),
                schedule_known_from=(schedule_known_from
                                     or cov.get("schedule_known_from")),
                updated_at=now_iso)
            if not row.get("first_observed_at"):
                row["first_observed_at"] = now_iso
            sync = _sync_coverage_state(
                db, game_id, row, player_items=None,
                now_iso=now_iso, source=existing_source,
                source_revision=(row.get("final_revision")
                                 or schedule_revision_id),
                payload_hash=row.get("final_payload_hash"),
                change_reason="schedule_sync_preserve_verified_final",
                existing_cov=cov, existing_players=prior_players,
                update_players=False,
                change_details={
                    "scheduleState": state,
                    "scheduleRevisionId": schedule_revision_id,
                    "preservedFinalSource": existing_source,
                    "preservedCoverageStatus": row.get("coverage_status"),
                })
            row = sync["row"]
            _replace_row(db, "final_game_coverage", row)
            if str(row.get("coverage_status")) == COVERAGE_COMPLETE:
                _write_backlog(
                    db, {**game, "season": row.get("season")}, row,
                    state=BACKLOG_RESOLVED, reasons=[], reason="complete",
                    priority=(existing_backlog.get("priority")
                              if existing_backlog else 50),
                    priority_class=(existing_backlog.get("priority_class")
                                    if existing_backlog else "recheck"),
                    now_iso=now_iso, existing=backlog_row,
                    required_players=_json_list(row.get("required_players")),
                    available_players=_json_list(row.get("available_players")))
            else:
                reasons = (_json_list(row.get("unresolved_reasons"))
                           or [row.get("coverage_status") or "coverage_incomplete"])
                _write_backlog(
                    db, {**game, "season": row.get("season")}, row,
                    state=BACKLOG_PENDING, reasons=reasons,
                    reason=reasons[0],
                    priority=(existing_backlog.get("priority")
                              if existing_backlog else 180),
                    priority_class=(existing_backlog.get("priority_class")
                                    if existing_backlog else "coverage_gap"),
                    now_iso=now_iso, existing=backlog_row,
                    required_players=_json_list(row.get("required_players")),
                    available_players=_json_list(row.get("available_players")))
            continue

        if state in {COVERAGE_POSTPONED, COVERAGE_CANCELLED} or (
                not due and not existing_verified):
            row = _coverage_from_existing(cov)
            row.update(
                game=game_id, season=(str(season) if season is not None
                                      else (cov.get("season") if cov else None)),
                date=game.get("date") or (cov.get("date") if cov else None),
                tipoff=game.get("tipoff") or (cov.get("tipoff") if cov else None),
                week=(game.get("week") if game.get("week") is not None
                      else (cov.get("week") if cov else None)),
                scheduled_status=int(game.get("status") or 0),
                schedule_state=state,
                schedule_status_text=game.get("status_text"),
                schedule_revision_id=(schedule_revision_id
                                      or (cov.get("schedule_revision_id") if cov else None)),
                schedule_source=(schedule_source
                                 or (cov.get("schedule_source") if cov else None)),
                schedule_known_from=(schedule_known_from
                                     or (cov.get("schedule_known_from") if cov else None)),
                updated_at=now_iso)
            if game.get("home_team") or game.get("away_team"):
                row["home_team"] = game.get("home_team")
                row["away_team"] = game.get("away_team")
                row["teams_inferred"] = 0
            if not row.get("first_observed_at"):
                row["first_observed_at"] = now_iso
            if state in {COVERAGE_POSTPONED, COVERAGE_CANCELLED}:
                row.update(
                    finalized=0, verified_final=0, box_complete=0,
                    dnp_status_complete=0, player_coverage_complete=0,
                    coverage_status=state, final_status=state, stale=0,
                    stale_reason=None, unresolved_reasons=_dumps([state]),
                    period_status=None, closing_status=None,
                    discipline_status=None, team_evidence_status=None,
                    optional_gaps="[]", evidence_summary="{}")
                sync_source = (row.get("final_source")
                               if row.get("final_source")
                               else (schedule_source or "schedule_sync"))
                sync = _sync_coverage_state(
                    db, game_id, row, player_items=None,
                    now_iso=now_iso, source=sync_source,
                    source_revision=(schedule_revision_id
                                     or row.get("schedule_revision_id")),
                    payload_hash=None,
                    change_reason=f"schedule_state_{state}",
                    existing_cov=cov, existing_players=prior_players,
                    update_players=False,
                    change_details={
                        "scheduleState": state,
                        "scheduleReason": row.get("schedule_status_text"),
                        "scheduleRevisionId": schedule_revision_id,
                    })
                row = sync["row"]
                backlog_state = (BACKLOG_POSTPONED if state == COVERAGE_POSTPONED
                                 else BACKLOG_CANCELLED)
                _replace_row(db, "final_game_coverage", row)
                _write_backlog(
                    db, {**game, "season": row.get("season")}, row,
                    state=backlog_state, reasons=[state], reason=state,
                    priority=0, priority_class=backlog_state, now_iso=now_iso,
                    existing=backlog_row,
                    required_players=_json_list(row["required_players"]),
                    available_players=_json_list(row["available_players"]))
            else:
                row.update(
                    finalized=0, final_status=state, verified_final=0,
                    stale=int(stale), stale_reason=stale_reason,
                    unresolved_reasons=_dumps([]),
                    coverage_status=(state if state in {"scheduled", "in_progress",
                                                        "unknown"}
                                     else COVERAGE_SCHEDULED),
                    evidence_summary="{}")
                sync_source = (row.get("final_source")
                               if row.get("final_source")
                               else (schedule_source or "schedule_sync"))
                sync = _sync_coverage_state(
                    db, game_id, row, player_items=None,
                    now_iso=now_iso, source=sync_source,
                    source_revision=(schedule_revision_id
                                     or row.get("schedule_revision_id")),
                    payload_hash=None,
                    change_reason="schedule_state_transition",
                    existing_cov=cov, existing_players=prior_players,
                    update_players=False,
                    change_details={
                        "scheduleState": state,
                        "staleReason": stale_reason,
                        "scheduleRevisionId": schedule_revision_id,
                        "scheduledStatus": int(game.get("status") or 0),
                    })
                row = sync["row"]
                _replace_row(db, "final_game_coverage", row)
                _write_backlog(
                    db, {**game, "season": row.get("season")}, row,
                    state=BACKLOG_NOT_DUE, reasons=["not_due"], reason="not_due",
                    priority=0, priority_class="not_due", now_iso=now_iso,
                    existing=backlog_row,
                    required_players=_json_list(row["required_players"]),
                    available_players=_json_list(row["available_players"]))
            continue

        expected_teams = []
        if game.get("home_team") and game.get("away_team"):
            expected_teams = [game["home_team"], game["away_team"]]
        elif cov and cov.get("home_team") and cov.get("away_team"):
            expected_teams = [cov["home_team"], cov["away_team"]]
        team_evidence = _team_evidence_for(db, game_id)
        evaluation = evaluate_game(
            game, rows, known_from, existing_coverage=cov,
            prior_players=prior_players, required_players_extra=required_extra,
            expected_teams=expected_teams, team_evidence_teams=team_evidence,
            include_missing_reasons=True)
        rows_complete = bool(evaluation["box_complete"]
                             and evaluation["dnp_status_complete"])
        verified_final = 1 if source_verified else 0
        core_complete = bool(verified_final and rows_complete and not stale)
        reasons = list(evaluation["reasons"])
        if stale:
            if stale_reason:
                reasons.insert(0, stale_reason)
            coverage_status = (COVERAGE_FAILED
                               if stale_reason == "previous_attempt_failed"
                               else COVERAGE_STALE)
            verified_final = 0
        elif verified_final:
            if core_complete:
                coverage_status = COVERAGE_COMPLETE
                reasons = []
            else:
                coverage_status = COVERAGE_INCOMPLETE
                if not reasons:
                    reasons.append("coverage_incomplete")
        else:
            reasons.insert(0, "missing_official_final" if state == "final"
                           else "missing_final")
            if cov and cov.get("coverage_status") == COVERAGE_FAILED:
                coverage_status = COVERAGE_FAILED
                reasons.append("previous_attempt_failed")
            else:
                coverage_status = COVERAGE_INCOMPLETE
        reasons = _unique(reasons)
        finalized = 1 if (state == "final" or verified_final) else 0
        if verified_final:
            final_status = "verified_final"
        elif stale:
            final_status = "stale"
        elif state == "final":
            final_status = "final_pending_verification"
        elif due:
            final_status = "missing_final"
        else:
            final_status = state
        row = _coverage_from_existing(cov)
        teams_for_row = expected_teams or evaluation["teams"]
        if game.get("home_team") and game.get("away_team"):
            home, away = game["home_team"], game["away_team"]
            teams_inferred = 0
        elif cov and cov.get("home_team") and cov.get("away_team"):
            home, away = cov["home_team"], cov["away_team"]
            teams_inferred = int(cov.get("teams_inferred") or 0)
        elif len(teams_for_row) >= 2:
            home, away = teams_for_row[0], teams_for_row[1]
            teams_inferred = 1
        else:
            home = away = None
            teams_inferred = 1
        row.update(
            game=game_id,
            season=(str(season) if season is not None
                    else (cov.get("season") if cov else None)),
            date=game.get("date") or (cov.get("date") if cov else None),
            tipoff=game.get("tipoff") or (cov.get("tipoff") if cov else None),
            week=(game.get("week") if game.get("week") is not None
                  else (cov.get("week") if cov else None)),
            home_team=home, away_team=away, teams_inferred=teams_inferred,
            scheduled_status=int(game.get("status") or 0),
            schedule_state=state, schedule_status_text=game.get("status_text"),
            schedule_revision_id=(schedule_revision_id
                                  or (cov.get("schedule_revision_id") if cov else None)),
            schedule_source=(schedule_source
                             or (cov.get("schedule_source") if cov else None)),
            schedule_known_from=(schedule_known_from
                                 or (cov.get("schedule_known_from") if cov else None)),
            finalized=finalized, final_status=final_status,
            verified_final=verified_final,
            box_complete=int(evaluation["box_complete"]),
            dnp_status_complete=int(evaluation["dnp_status_complete"]),
            player_coverage_complete=int(evaluation["player_coverage_complete"]),
            coverage_status=coverage_status, stale=int(stale),
            stale_reason=stale_reason,
            required_players=_dumps(evaluation["required_players"]),
            available_players=_dumps(evaluation["available_players"]),
            missing_players=_dumps(evaluation["missing_players"]),
            unresolved_reasons=_dumps(reasons),
            period_status=evaluation["period_status"],
            closing_status=evaluation["closing_status"],
            discipline_status=evaluation["discipline_status"],
            team_evidence_status=evaluation["team_evidence_status"],
            optional_gaps=_dumps(evaluation["optional_gaps"]),
            evidence_summary=_dumps(evaluation["evidence_summary"]),
            first_observed_at=(cov.get("first_observed_at") if cov
                               else now_iso) or now_iso,
            updated_at=now_iso)
        sync_source = (row.get("final_source")
                       if row.get("final_source")
                       else (schedule_source or "schedule_sync"))
        sync_reason = (stale_reason if stale and stale_reason
                       else ("schedule_sync_verified_final" if verified_final
                             else "schedule_sync_pending"))
        sync = _sync_coverage_state(
            db, game_id, row, player_items=evaluation["players"],
            now_iso=now_iso, source=sync_source,
            source_revision=(row.get("final_revision")
                             or schedule_revision_id),
            payload_hash=row.get("final_payload_hash"),
            change_reason=sync_reason,
            player_row_manifest={
                player: _row_manifest_hash(body)
                for player, body in rows.items()},
            existing_cov=cov, existing_players=prior_players,
            update_players=True,
            change_details={
                "scheduleState": state,
                "stale": bool(stale),
                "staleReason": stale_reason,
                "scheduleRevisionId": schedule_revision_id,
                "coverageStatus": coverage_status,
            })
        row = sync["row"]
        _replace_row(db, "final_game_coverage", row)
        _replace_player_coverage(db, game_id, sync["players"],
                                 observed_at=now_iso)
        if core_complete:
            _write_backlog(
                db, {**game, "season": row.get("season")}, row,
                state=BACKLOG_RESOLVED, reasons=[], reason="complete",
                priority=50, priority_class="recheck", now_iso=now_iso,
                existing=backlog_row,
                required_players=evaluation["required_players"],
                available_players=evaluation["available_players"])
        else:
            priority, priority_class = _priority_for_game(
                game, row, rows, evaluation["required_players"], context)
            _write_backlog(
                db, {**game, "season": row.get("season")}, row,
                state=BACKLOG_PENDING, reasons=reasons or [coverage_status],
                reason=(reasons[0] if reasons else coverage_status),
                priority=priority, priority_class=priority_class,
                now_iso=now_iso, existing=backlog_row,
                required_players=evaluation["required_players"],
                available_players=evaluation["available_players"])
    return _summary_counts(db)


# ---------------------------------------------------------------------------
# Row reconciliation (official final box vs richer archive row)
# ---------------------------------------------------------------------------

def _closing_compatible(row, closing):
    if not isinstance(row, dict) or not closing_model.is_usable_closing(closing):
        return False
    valid_quarter, _ = period_model.validate_quarter(row)
    if not valid_quarter:
        return False
    quarter = row.get("quarter") or []
    q4 = quarter[3] if len(quarter) >= 4 and isinstance(quarter[3], dict) else None
    if q4 is None:
        return False
    try:
        q4_seconds = float(q4.get("seconds") or 0)
        attempts = [int(value) for value in (q4.get("attempts") or [])]
        makes = [int(value) for value in (q4.get("makes") or [])]
        minutes = float(closing.get("minutes") or 0)
        fg2a = int(closing.get("fg2a") or 0)
        fg3a = int(closing.get("fg3a") or 0)
        fta = int(closing.get("fta") or 0)
        fga = int(closing.get("fga") or 0)
        fg2m = int(closing.get("fg2m") or 0)
        fg3m = int(closing.get("fg3m") or 0)
        ftm = int(closing.get("ftm") or 0)
        pts = int(closing.get("pts") or 0)
        box_min = float(row.get("min"))
        box_pts = int(row.get("pts"))
        box_fga = int(row.get("fga"))
        box_fta = int(row.get("fta"))
        box_fgm = int(row.get("fgm"))
        box_fg3m = int(row.get("fg3m"))
        box_fg3a = int(row.get("fg3a"))
        box_ftm = int(row.get("ftm"))
    except (TypeError, ValueError):
        return False
    if any(value < 0 for value in
           (fg2a, fg3a, fta, fga, fg2m, fg3m, ftm, pts, minutes)):
        return False
    if len(attempts) < 3 or len(makes) < 3:
        return False
    if minutes > q4_seconds / 60.0 + 0.05 or minutes > box_min + 1e-6:
        return False
    if (fg2a > attempts[0] or fg3a > attempts[1] or fta > attempts[2]
            or fga > sum(attempts) or fga != fg2a + fg3a):
        return False
    if fg2m > makes[0] or fg3m > makes[1] or ftm > makes[2]:
        return False
    if fg2m > fg2a or fg3m > fg3a or ftm > fta:
        return False
    if pts != 2 * fg2m + 3 * fg3m + ftm:
        return False
    if (pts > box_pts or fga > box_fga or fta > box_fta or fg3a > box_fg3a
            or fg3m > box_fg3m or ftm > box_ftm
            or fg2a > box_fga - box_fg3a or fg2m > box_fgm - box_fg3m):
        return False
    return True


def _filter_reconcilable_old(old_row):
    """Keep only predecessor fields that carry verified field provenance.

    Legacy unversioned period arrays remain eligible when structurally valid
    and are subsequently labelled ``legacy-unversioned`` by periods.py.  An
    explicit periodEvidence group marked missing/rejected, or a closing
    feature without current-version reconciliation metadata, is never treated
    as verified predecessor evidence.
    """
    old = copy.deepcopy(old_row)
    evidence = old.get("periodEvidence")
    if isinstance(evidence, dict):
        qgroup = evidence.get("quarter")
        qgroup = qgroup if isinstance(qgroup, dict) else {}
        if "quarter" in old:
            valid, _ = period_model.validate_quarter(old)
            if not (valid and qgroup.get("status") == "verified"):
                old.pop("quarter", None)
        pcgroup = evidence.get("periodCounts")
        pcgroup = pcgroup if isinstance(pcgroup, dict) else {}
        values = old.get("periodCounts")
        if isinstance(values, dict):
            exposure = period_model.quarter_exposure(old)
            allowed = set(pcgroup.get("stats") or [])
            filtered = {}
            if pcgroup.get("status") in {"verified", "partial"}:
                for stat in period_model.PERIOD_COUNTS:
                    if stat not in values or (allowed and stat not in allowed):
                        continue
                    valid, _ = period_model.validate_period_stat(
                        old, stat, values[stat], exposure)
                    if valid:
                        filtered[stat] = copy.deepcopy(values[stat])
            if filtered:
                old["periodCounts"] = filtered
            else:
                old.pop("periodCounts", None)
    else:
        if "quarter" in old and not period_model.validate_quarter(old)[0]:
            old.pop("quarter", None)
        values = old.get("periodCounts")
        if isinstance(values, dict):
            exposure = period_model.quarter_exposure(old)
            filtered = {}
            for stat in period_model.PERIOD_COUNTS:
                if stat not in values:
                    continue
                valid, _ = period_model.validate_period_stat(
                    old, stat, values[stat], exposure)
                if valid:
                    filtered[stat] = copy.deepcopy(values[stat])
            if filtered:
                old["periodCounts"] = filtered
            else:
                old.pop("periodCounts", None)
    return old


DISCIPLINE_RECONCILIATION_VERSION = "d35b-discipline-preservation-1"


def _identity_value(value):
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _row_identity(row):
    return (_identity_value(row.get("team")),
            _identity_value(row.get("opponent")))


def _identity_compatible(old_row, incoming_row):
    """True only when both rows carry the same team/opponent identity.

    Missing identity values compare equal to missing values for legacy rows,
    but an explicit identity change (or a missing value on either side when
    the other supplies one) cannot inherit source-attributed evidence.
    """
    return _row_identity(old_row) == _row_identity(incoming_row)


def _participation_state(row):
    if not isinstance(row, dict):
        return None
    classification = _classify_row(row)
    mapping = classification.get("status") or {}
    canonical = mapping.get("canonicalStatus")
    if mapping.get("documented") and canonical in {"played", "dnp"}:
        return canonical
    stored = row.get("statusCanonical")
    if (stored in {"played", "dnp"} and row.get("status") is None
            and row.get("statusRaw") is None):
        return stored
    return None


def _participation_compatible(old_row, incoming_row):
    old_state = _participation_state(old_row)
    new_state = _participation_state(incoming_row)
    if old_state != new_state and (old_state is not None or new_state is not None):
        return False
    old_min = _number(old_row.get("min")) if isinstance(old_row, dict) else None
    new_min = _number(incoming_row.get("min")) if isinstance(incoming_row, dict) else None
    if old_min is not None and new_min is not None:
        if (old_min > 0) != (new_min > 0):
            return False
    return True


def _normalize_discipline_flag(value):
    if value is True:
        return True
    if value is False:
        return False
    return None


def _discipline_evidence_missing_events(evidence):
    """True for a D35 unverified block whose sole signal is absent events."""
    if not isinstance(evidence, dict) or not evidence:
        return False
    reasons = {str(value) for value in (evidence.get("reasons") or ())}
    feed_reasons = {str(value) for value in (evidence.get("feedReasons") or ())}
    if "missing_events" not in (reasons | feed_reasons):
        return False
    event_count = evidence.get("eventCount")
    return event_count in (0, None)


def _has_event_stream_evidence(row):
    """True when an incoming row carries event/rotation-derived evidence."""
    if not isinstance(row, dict):
        return False
    evidence = row.get("periodEvidence")
    if isinstance(evidence, dict) and evidence:
        quarter = evidence.get("quarter")
        counts = evidence.get("periodCounts")
        if isinstance(quarter, dict) and quarter.get("status") in {"verified", "rejected"}:
            return True
        if isinstance(counts, dict) and counts.get("status") in {
                "verified", "partial", "rejected"}:
            return True
    if isinstance(row.get("quarter"), list) and row.get("quarter"):
        return True
    if isinstance(row.get("periodCounts"), dict) and row.get("periodCounts"):
        return True
    if row.get("closing") is not None:
        return True
    discipline_evidence = row.get("disciplineEvidence")
    if isinstance(discipline_evidence, dict) and discipline_evidence:
        if not _discipline_evidence_missing_events(discipline_evidence):
            return True
    reason = row.get("disciplineReason")
    reason_text = str(reason).strip() if isinstance(reason, str) else ""
    if reason_text and reason_text != "missing_events":
        return True
    return False


def _discipline_state(row):
    result = {
        "state": "missing",
        "flag": None,
        "evidence": None,
        "reason": None,
        "authoritative": False,
        "explicitUnverifiedFeed": False,
    }
    if not isinstance(row, dict):
        return result
    flag = _normalize_discipline_flag(row.get("disciplineVerified"))
    evidence_raw = row.get("disciplineEvidence")
    evidence = (copy.deepcopy(evidence_raw)
                if isinstance(evidence_raw, dict) and evidence_raw else None)
    reason_raw = row.get("disciplineReason")
    reason_text = (str(reason_raw).strip()
                   if isinstance(reason_raw, str) and reason_raw.strip() else None)
    result["flag"] = flag
    result["evidence"] = evidence
    result["reason"] = reason_text
    nested = None
    if evidence is not None:
        status_raw = evidence.get("status")
        status_text = (str(status_raw).strip().lower()
                       if isinstance(status_raw, str) else None)
        nested_flag = _normalize_discipline_flag(evidence.get("verified"))
        reasons_value = evidence.get("reasons")
        reasons_present = bool(reasons_value)
        missing_columns = evidence.get("missingColumns")
        missing_columns_present = bool(missing_columns)
        verified_signal = (status_text == "verified" or nested_flag is True)
        unverified_signal = (
            status_text in {"unverified", "ambiguous", "conflicting",
                            "rejected", "partial", "failed", "missing"}
            or nested_flag is False
            or reasons_present
            or missing_columns_present)
        if verified_signal and not unverified_signal:
            nested = True
        elif unverified_signal:
            nested = False
    if nested is None:
        if flag is True:
            result["state"] = "verified"
            result["authoritative"] = True
        elif flag is False:
            result["state"] = "unverified"
        return result
    if flag is True and nested is False:
        result["state"] = "conflicting"
        return result
    if flag is False and nested is True:
        result["state"] = "conflicting"
        return result
    if flag is True and nested is True:
        result["state"] = "verified"
        result["authoritative"] = True
        return result
    if flag is False and nested is False:
        result["state"] = "unverified"
        return result
    # Nested evidence without a top-level verification flag fails closed.
    result["state"] = "unverified"
    return result


def _discipline_feed_explicit(row, state_info):
    """True when incoming explicitly reports unverified/ambiguous discipline evidence."""
    if not isinstance(row, dict):
        return False
    evidence = state_info.get("evidence")
    if evidence is not None and not _discipline_evidence_missing_events(evidence):
        return True
    reason = state_info.get("reason")
    if reason and reason != "missing_events":
        return True
    if state_info.get("state") == "conflicting":
        return True
    if (state_info.get("state") == "unverified"
            and _has_event_stream_evidence(row)):
        return True
    return False


def _discipline_counts(row):
    if not isinstance(row, dict):
        return None
    tf = _integer(row.get("tf"))
    ff = _integer(row.get("ff"))
    if tf is None or ff is None or tf < 0 or ff < 0:
        return None
    return {"tf": tf, "ff": ff}


def _provenance_reference(provenance, old_row=None):
    reference = {}
    if isinstance(provenance, dict):
        for key in ("knownFrom", "knownUntil", "revisionId", "bodySha256",
                    "source", "verified"):
            value = provenance.get(key)
            if value is not None:
                reference[key] = value
    if isinstance(old_row, dict) and "source" not in reference:
        source = (old_row.get("source") or old_row.get("statusSource")
                  or old_row.get("boxSource"))
        if source not in (None, ""):
            reference["source"] = str(source)
    return reference


def _preserved_discipline_evidence(old_row, old_provenance):
    existing = (old_row.get("disciplineEvidence")
                if isinstance(old_row, dict) else None)
    if isinstance(existing, dict) and existing:
        evidence = copy.deepcopy(existing)
    else:
        evidence = {
            "version": DISCIPLINE_RECONCILIATION_VERSION,
            "status": "verified",
            "verified": True,
            "reasons": [],
        }
    evidence["status"] = "verified"
    evidence["verified"] = True
    if not isinstance(evidence.get("reasons"), list) or evidence.get("reasons"):
        evidence["reasons"] = []
    evidence["preserved"] = True
    preserved_from = evidence.get("preservedFrom")
    if not isinstance(preserved_from, dict) or not preserved_from:
        reference = _provenance_reference(old_provenance, old_row)
        if reference:
            evidence["preservedFrom"] = reference
    return evidence


def reconcile_row(old_row, incoming_row, *, old_provenance=None,
                  observed_at=None):
    """Reconcile one incoming observation with its applicable predecessor.

    ``old_row`` must be the version resolved at ``observed_at`` (never a later
    current body).  ``old_provenance`` is the resolver's provenance metadata:
    fields are inherited only when the predecessor is eligible at the
    observation and its provenance is verified (for a backdated historical
    predecessor, legacy/uncertain provenance is classified and skipped rather
    than certified).  Incoming box/status fields always win; explicit absence
    of evidence remains absent.  Direct callers that omit provenance keep the
    legacy forward-merge behaviour for compatibility.

    Inherited play-by-play, rotation/closing, lineup/starter and discipline
    evidence requires a compatible team/opponent identity and compatible
    participation.  Discipline verification is reconciled by evidence
    authority rather than counts alone: a later verified correction remains
    verified, an unverified/ambiguous changed count never inherits prior
    verification, and a box-only identical repeat may retain prior verified
    discipline with explicit predecessor provenance metadata.
    """
    report = {
        "preserved": [], "invalidated": [], "reverified": [],
        "reasons": [], "oldPresent": False, "applied": False,
        "oldProvenance": None, "provenanceStatus": None,
        "compatibility": {"identityCompatible": True,
                          "participationCompatible": True},
        "discipline": {
            "status": "missing", "authority": None, "reason": None,
            "oldStatus": None, "incomingStatus": None,
            "oldCounts": None, "incomingCounts": None, "mergedCounts": None,
            "preservedFrom": None,
        },
    }
    if isinstance(old_provenance, dict):
        provenance = revision_store.version_provenance(old_provenance)
        report["oldProvenance"] = provenance
        report["provenanceStatus"] = provenance["status"]
    else:
        provenance = None
    if not isinstance(old_row, dict):
        if provenance is not None and provenance["status"] == \
                revision_store.PROVENANCE_UNAVAILABLE:
            report["reasons"].append("predecessor_unavailable")
        return copy.deepcopy(incoming_row), report
    report["oldPresent"] = True
    if not isinstance(incoming_row, dict):
        return copy.deepcopy(incoming_row), report
    if provenance is not None:
        status = provenance["status"]
        if status == revision_store.PROVENANCE_UNAVAILABLE:
            report["reasons"].append("predecessor_unavailable")
            return copy.deepcopy(incoming_row), report
        if observed_at is not None:
            try:
                observed_dt = revision_store.parse_timestamp(observed_at)
                start = (old_provenance.get("knownFromInstant")
                         or old_provenance.get("knownFrom"))
                stop = (old_provenance.get("knownUntilInstant")
                        or old_provenance.get("knownUntil"))
                if start not in (None, ""):
                    if revision_store.parse_timestamp(start) > observed_dt:
                        report["reasons"].append(
                            "predecessor_known_after_observation")
                        return copy.deepcopy(incoming_row), report
                if stop not in (None, ""):
                    if revision_store.parse_timestamp(stop) <= observed_dt:
                        report["reasons"].append(
                            "predecessor_interval_expired_before_observation")
                        return copy.deepcopy(incoming_row), report
            except (TypeError, ValueError):
                pass
        is_historical_predecessor = bool(
            old_provenance.get("status", revision_store.STATUS_AVAILABLE)
            == revision_store.STATUS_AVAILABLE
            and not old_provenance.get("current", False))
        if status != revision_store.PROVENANCE_VERIFIED:
            # Legacy/uncertain provenance may still be the current row for an
            # ordinary forward correction, but must never be used to certify
            # an earlier historical body.
            if status != revision_store.PROVENANCE_LEGACY_UNCERTAIN \
                    or is_historical_predecessor:
                report["reasons"].append("predecessor_provenance_uncertain")
                return copy.deepcopy(incoming_row), report
    report["applied"] = True
    old = _filter_reconcilable_old(old_row)
    incoming = copy.deepcopy(incoming_row)

    identity_ok = _identity_compatible(old_row, incoming)
    participation_ok = _participation_compatible(old_row, incoming)
    evidence_compatible = identity_ok and participation_ok
    report["compatibility"] = {
        "identityCompatible": bool(identity_ok),
        "participationCompatible": bool(participation_ok),
    }
    if not identity_ok:
        report["reasons"].append("source_identity_changed")
    if not participation_ok:
        report["reasons"].append("participation_changed")

    old_had_starter = old.get("starter") is not None
    old_had_quarter = old.get("quarter") is not None
    old_period_counts = old.get("periodCounts")
    old_had_period_counts = bool(isinstance(old_period_counts, dict)
                                 and old_period_counts)
    old_had_closing = old.get("closing") is not None
    old_closing = old.get("closing")

    incoming_has_starter = incoming.get("starter") is not None
    incoming_quarter = incoming.get("quarter")
    incoming_has_quarter = bool(isinstance(incoming_quarter, list)
                                and incoming_quarter)
    incoming_period_counts = incoming.get("periodCounts")
    incoming_has_period_counts = bool(isinstance(incoming_period_counts, dict)
                                      and incoming_period_counts)
    incoming_closing = incoming.get("closing")

    old_for_merge = old
    if not evidence_compatible:
        old_for_merge = copy.deepcopy(old)
        for key in ("quarter", "periodCounts", "periodEvidence"):
            old_for_merge.pop(key, None)

    old_played = _row_is_played(old)
    old_starter_status, old_starter_value = (
        _starter_flag_for_row(old) if old_played
        else (STARTER_STATUS_MISSING, None))
    if (not evidence_compatible
            or old_starter_status not in {STARTER_STATUS_VERIFIED, "fallback"}):
        old_starter_value = None
    incoming_marker = str(
        incoming.get("starterEvidenceStatus") or "").strip().lower()
    incoming_conflict = bool(
        incoming.get("starterConflict")
        or incoming_marker == STARTER_STATUS_CONFLICT)
    incoming_malformed = bool(
        incoming.get("starterMalformed")
        or incoming_marker == STARTER_STATUS_MALFORMED)
    incoming_fallback = bool(
        incoming.get("starterFallback") or incoming_marker == "fallback"
        or incoming.get("starterCurrentSource") is False)
    incoming_valid = bool(
        isinstance(incoming.get("starter"), bool)
        and not incoming_malformed and not incoming_conflict
        and not incoming_fallback)
    old_starter_origin = None
    if isinstance(old, dict):
        old_starter_origin = (
            old.get("starterSource") or old.get("boxSource")
            or old.get("statusSource") or old.get("source"))
    old_known_from = None
    if isinstance(old_provenance, dict):
        old_known_from = (old_provenance.get("knownFromInstant")
                          or old_provenance.get("knownFrom"))
    if not _row_is_played(incoming):
        # A documented non-appearance never carries starter role evidence;
        # any stale predecessor label is dropped from the current body and
        # remains observable only on the prior revision.
        for key in _STARTER_ROW_KEYS:
            incoming.pop(key, None)
        had_starter = bool(
            isinstance(old, dict) and (
                old.get("starter") is not None
                or old.get("starterSource") is not None
                or old.get("starterEvidenceStatus") not in
                (None, STARTER_STATUS_NOT_APPLICABLE)))
        if had_starter:
            incoming["starterEvidenceStatus"] = STARTER_STATUS_NOT_APPLICABLE
            report["invalidated"].append("starter")
            report["reasons"].append(
                "starter_evidence_dropped_for_nonappearance")
    elif incoming_conflict:
        if "starter" in incoming:
            if "starterRaw" not in incoming:
                incoming["starterRaw"] = incoming.get("starter")
            incoming.pop("starter", None)
        incoming["starterWithheld"] = True
        incoming["starterConflict"] = True
        incoming["starterEvidenceStatus"] = STARTER_STATUS_CONFLICT
        if old_starter_value is not None:
            report["invalidated"].append("starter")
        if "starter_count_conflict" not in report["reasons"]:
            report["reasons"].append("starter_count_conflict")
    elif incoming_malformed:
        if "starterRaw" not in incoming and "starter" in incoming:
            incoming["starterRaw"] = incoming.get("starter")
        incoming.pop("starter", None)
        incoming["starterMalformed"] = True
        incoming["starterEvidenceStatus"] = STARTER_STATUS_MALFORMED
        if old_starter_value is not None:
            incoming["starterPriorEvidenceWithheld"] = {
                "starter": bool(old_starter_value),
                "source": old_starter_origin,
                "knownFrom": old_known_from,
            }
            report["invalidated"].append("starter")
        report["reasons"].append("starter_evidence_malformed")
    elif incoming_valid:
        if old_had_starter and not evidence_compatible:
            report["reverified"].append("starter")
        # Ordinary verified flag: the incoming body is preserved unchanged.
        if incoming.get("starterEvidenceStatus") not in (None,
                STARTER_STATUS_VERIFIED):
            incoming["starterEvidenceStatus"] = STARTER_STATUS_VERIFIED
    elif incoming_fallback and isinstance(incoming.get("starter"), bool):
        incoming["starterFallback"] = True
        incoming["starterEvidenceStatus"] = "fallback"
    else:
        if old_had_starter and not evidence_compatible:
            report["invalidated"].append("starter")
        # Missing current-source starter evidence never becomes False and is
        # never counted as complete; a verified predecessor value may be
        # retained only with explicit fallback provenance.
        if not isinstance(incoming.get("starter"), bool):
            incoming.pop("starter", None)
        if old_starter_value is not None:
            incoming["starter"] = bool(old_starter_value)
            incoming["starterFallback"] = True
            incoming["starterEvidenceStatus"] = "fallback"
            if old_starter_origin:
                incoming["starterSource"] = old_starter_origin
            if old_known_from:
                inherited_known_from = (
                    old.get("starterInheritedFromKnownFrom")
                    if isinstance(old, dict) else None)
                incoming["starterInheritedFromKnownFrom"] = (
                    inherited_known_from or old_known_from)
            report["preserved"].extend(["starter", "starter_fallback"])
            report["reasons"].append(
                "starter_evidence_missing_inherited_predecessor")
        else:
            had_starter_evidence = bool(
                (isinstance(old, dict) and old.get("starter") is not None)
                or incoming.get("starterEvidenceStatus") not in (None,)
                or incoming.get("starterRaw") is not None)
            if had_starter_evidence:
                incoming["starterEvidenceStatus"] = STARTER_STATUS_MISSING
                report["reasons"].append("starter_evidence_missing")

    merged = period_model.merge_archive_row(old_for_merge, incoming)
    if not isinstance(merged, dict):
        merged = copy.deepcopy(incoming)
    if not evidence_compatible:
        if not incoming_has_quarter:
            merged.pop("quarter", None)
            merged.pop("periodEvidence", None)
        if not incoming_has_period_counts:
            merged.pop("periodCounts", None)
        if not incoming_has_starter:
            merged.pop("starter", None)
        if incoming_closing is None:
            merged.pop("closing", None)

    # Quarter / period-count evidence.
    if old_had_quarter:
        if evidence_compatible:
            if merged.get("quarter") is not None:
                if merged.get("quarter") == old.get("quarter"):
                    report["preserved"].append("quarter")
                else:
                    report["invalidated"].append("quarter")
                    if "quarter_evidence_invalidated" not in report["reasons"]:
                        report["reasons"].append("quarter_evidence_invalidated")
            else:
                report["invalidated"].append("quarter")
                if "quarter_totals_contradicted" not in report["reasons"]:
                    report["reasons"].append("quarter_totals_contradicted")
        else:
            if incoming_has_quarter and merged.get("quarter") is not None:
                report["reverified"].append("quarter")
            else:
                report["invalidated"].append("quarter")
    if old_had_period_counts:
        if evidence_compatible:
            if isinstance(merged.get("periodCounts"), dict) and merged.get("periodCounts"):
                report["preserved"].append("periodCounts")
            else:
                report["invalidated"].append("periodCounts")
                if "period_count_totals_contradicted" not in report["reasons"]:
                    report["reasons"].append("period_count_totals_contradicted")
        else:
            if (incoming_has_period_counts
                    and isinstance(merged.get("periodCounts"), dict)
                    and merged.get("periodCounts")):
                report["reverified"].append("periodCounts")
            else:
                report["invalidated"].append("periodCounts")

    # Closing / rotation evidence.
    if incoming_closing is not None:
        if closing_model.is_usable_closing(incoming_closing):
            merged["closing"] = copy.deepcopy(incoming_closing)
            report["reverified"].append("closing")
        else:
            merged.pop("closing", None)
            report["invalidated"].append("closing")
            if "closing_evidence_rejected" not in report["reasons"]:
                report["reasons"].append("closing_evidence_rejected")
    elif old_had_closing:
        if not evidence_compatible:
            merged.pop("closing", None)
            report["invalidated"].append("closing")
        else:
            incoming_evidence = (
                incoming.get("periodEvidence")
                if isinstance(incoming.get("periodEvidence"), dict) else {})
            incoming_q = incoming_evidence.get("quarter") or {}
            incoming_pc = incoming_evidence.get("periodCounts") or {}
            incoming_has_events = (
                (isinstance(incoming_q, dict)
                 and incoming_q.get("status") in {"verified", "rejected"})
                or (isinstance(incoming_pc, dict)
                    and incoming_pc.get("status") in {"verified", "partial"}))
            if (closing_model.is_usable_closing(old_closing)
                    and not incoming_has_events
                    and _closing_compatible(merged, old_closing)):
                merged["closing"] = copy.deepcopy(old_closing)
                report["preserved"].append("closing")
            else:
                merged.pop("closing", None)
                report["invalidated"].append("closing")
                if "closing_totals_contradicted" not in report["reasons"]:
                    report["reasons"].append("closing_totals_contradicted")

    # Discipline evidence authority.
    old_disc = _discipline_state(old)
    incoming_disc = _discipline_state(incoming)
    old_counts = _discipline_counts(old)
    incoming_counts = _discipline_counts(incoming)
    merged_counts = _discipline_counts(merged)
    predecessor_authoritative = (
        provenance is None
        or provenance.get("status") == revision_store.PROVENANCE_VERIFIED)
    old_claim_authoritative = (
        old_disc["state"] == "verified" and predecessor_authoritative)
    counts_equal = bool(old_counts is not None and merged_counts is not None
                        and old_counts == merged_counts)
    box_only_incoming = not _discipline_feed_explicit(incoming, incoming_disc)
    report["discipline"].update({
        "oldStatus": old_disc["state"],
        "incomingStatus": incoming_disc["state"],
        "oldCounts": copy.deepcopy(old_counts),
        "incomingCounts": copy.deepcopy(incoming_counts),
        "mergedCounts": copy.deepcopy(merged_counts),
    })

    def add_discipline_reason(code):
        if code and code not in report["reasons"]:
            report["reasons"].append(code)

    if incoming_disc["state"] == "verified":
        merged["disciplineVerified"] = True
        if "disciplineReason" in incoming:
            merged["disciplineReason"] = incoming.get("disciplineReason")
        else:
            merged.pop("disciplineReason", None)
        incoming_evidence = incoming.get("disciplineEvidence")
        if isinstance(incoming_evidence, dict) and incoming_evidence:
            merged["disciplineEvidence"] = copy.deepcopy(incoming_evidence)
        elif old_claim_authoritative and counts_equal and evidence_compatible:
            old_evidence = old.get("disciplineEvidence")
            if isinstance(old_evidence, dict) and old_evidence:
                merged["disciplineEvidence"] = copy.deepcopy(old_evidence)
        if old_claim_authoritative and counts_equal and evidence_compatible:
            report["preserved"].append("discipline")
        else:
            report["reverified"].append("discipline")
        report["discipline"].update({
            "status": "verified",
            "authority": "incoming",
            "reason": None,
        })
        if isinstance(merged.get("disciplineEvidence"), dict):
            report["discipline"]["preservedFrom"] = copy.deepcopy(
                merged["disciplineEvidence"].get("preservedFrom"))
    elif incoming_disc["state"] == "conflicting":
        merged["disciplineVerified"] = False
        reason = "discipline_evidence_conflicting"
        add_discipline_reason(reason)
        report["invalidated"].append("discipline")
        report["discipline"].update({
            "status": "unverified",
            "authority": "unverified",
            "reason": reason,
        })
    elif old_claim_authoritative:
        if old_counts is None:
            merged["disciplineVerified"] = False
            report["invalidated"].append("discipline")
            reasons_added = []
            if not identity_ok:
                reasons_added.append("source_identity_changed")
            if not participation_ok:
                reasons_added.append("participation_changed")
            reasons_added.append("discipline_counts_missing")
            for code in reasons_added:
                add_discipline_reason(code)
            report["discipline"].update({
                "status": "unverified",
                "authority": "unverified",
                "reason": reasons_added[0],
            })
        elif evidence_compatible and counts_equal and box_only_incoming:
            merged["disciplineVerified"] = True
            evidence = _preserved_discipline_evidence(old, old_provenance)
            merged["disciplineEvidence"] = evidence
            if "disciplineReason" in old:
                merged["disciplineReason"] = old.get("disciplineReason")
            else:
                merged.pop("disciplineReason", None)
            report["preserved"].append("discipline")
            report["discipline"].update({
                "status": "verified",
                "authority": "predecessor",
                "reason": None,
                "preservedFrom": copy.deepcopy(evidence.get("preservedFrom")),
            })
        else:
            merged["disciplineVerified"] = False
            report["invalidated"].append("discipline")
            reasons_added = []
            if not identity_ok:
                reasons_added.append("source_identity_changed")
            if not participation_ok:
                reasons_added.append("participation_changed")
            if not counts_equal:
                reasons_added.append("discipline_totals_contradicted")
            elif not box_only_incoming:
                reasons_added.append("discipline_correction_unverified")
            if not reasons_added:
                reasons_added.append("discipline_totals_contradicted")
            for code in reasons_added:
                add_discipline_reason(code)
            report["discipline"].update({
                "status": "unverified",
                "authority": "unverified",
                "reason": reasons_added[0],
            })
    else:
        unverified_claim = False
        reason = None
        if old_disc["state"] == "verified" and not predecessor_authoritative:
            unverified_claim = True
            reason = "predecessor_discipline_provenance_unverified"
        elif old_disc["state"] == "conflicting" or old_disc["flag"] is True:
            unverified_claim = True
            reason = "discipline_evidence_conflicting"
        if unverified_claim:
            merged["disciplineVerified"] = False
            report["invalidated"].append("discipline")
            add_discipline_reason(reason)
            report["discipline"].update({
                "status": "unverified",
                "authority": "unverified",
                "reason": reason,
            })
        else:
            report["discipline"].update({
                "status": incoming_disc["state"],
                "authority": ("incoming"
                              if incoming_disc["state"] == "unverified"
                              and "disciplineVerified" in incoming else None),
                "reason": incoming_disc.get("reason"),
            })
    return merged, report


# ---------------------------------------------------------------------------
# Official final validation / ingest
# ---------------------------------------------------------------------------

def _payload_status_roster(payload, scheduled):
    if not isinstance(payload, dict) or not isinstance(payload.get("game"), dict):
        raise FinalCoverageError("invalid_final_payload",
                                 "Official final payload lacks game mapping")
    game = payload["game"]
    raw_game_id = game.get("gameId")
    raw_scheduled_id = scheduled.get("id", scheduled.get("gameId"))
    game_id = result_evidence.normalize_source_identifier(raw_game_id)
    scheduled_id = result_evidence.normalize_source_identifier(raw_scheduled_id)
    if game_id is None or scheduled_id is None or game_id != scheduled_id:
        raise FinalCoverageError(
            "invalid_final_identity",
            "Official final payload is for another game",
            details={"gameId": repr(raw_game_id),
                     "scheduledId": repr(raw_scheduled_id)})
    raw_status = game.get("gameStatus")
    status = result_evidence.parse_exact_game_status(raw_status)
    if status is None or status != 3:
        raise FinalCoverageError(
            "invalid_final_identity",
            "Official final payload is not final",
            details={"field": "gameStatus", "rawValue": repr(raw_status),
                     "gameStatus": status})
    home = game.get("homeTeam")
    away = game.get("awayTeam")
    if not isinstance(home, dict) or not isinstance(away, dict):
        raise FinalCoverageError("incomplete_status_roster",
                                 "Official final payload lacks both teams")
    raw_home_id = home.get("teamId")
    raw_away_id = away.get("teamId")
    home_id = result_evidence.normalize_source_identifier(raw_home_id)
    away_id = result_evidence.normalize_source_identifier(raw_away_id)
    if home_id is None or away_id is None:
        raise FinalCoverageError(
            "incomplete_status_roster",
            "Official final payload lacks valid team identity",
            details={"homeTeamId": repr(raw_home_id),
                     "awayTeamId": repr(raw_away_id)})
    scheduled_home = scheduled.get("home_team")
    scheduled_away = scheduled.get("away_team")
    if scheduled_home not in (None, "") and str(scheduled_home) != home_id:
        raise FinalCoverageError(
            "team_identity_mismatch",
            f"Official final home team {home_id} does not match schedule {scheduled_home}")
    if scheduled_away not in (None, "") and str(scheduled_away) != away_id:
        raise FinalCoverageError(
            "team_identity_mismatch",
            f"Official final away team {away_id} does not match schedule {scheduled_away}")
    if home_id == away_id:
        raise FinalCoverageError("incomplete_status_roster",
                                 "Official final payload has duplicate team identity")
    player_ids = []
    status_by_player = {}
    played_count = 0
    for side, team in (("homeTeam", home), ("awayTeam", away)):
        players = team.get("players")
        if not isinstance(players, list) or not players:
            raise FinalCoverageError(
                "incomplete_status_roster",
                f"Official final payload has no status roster for {side}",
                details={"team": team.get("teamId"), "side": side})
        for player_index, player in enumerate(players):
            if not isinstance(player, dict):
                raise FinalCoverageError("incomplete_status_roster",
                                         "Official final player row is malformed")
            raw_person_id = player.get("personId")
            person_id = result_evidence.normalize_source_identifier(raw_person_id)
            if person_id is None:
                raise FinalCoverageError(
                    "incomplete_status_roster",
                    "Official final player row lacks a valid personId",
                    details={"side": side, "rowIndex": player_index,
                             "field": "personId",
                             "rawValue": repr(raw_person_id)})
            if person_id in status_by_player:
                raise FinalCoverageError("incomplete_status_roster",
                                         f"Duplicate official final player {person_id}")
            reason = (player.get("notPlayingDescription")
                      or player.get("notPlayingReason"))
            mapping = result_evidence.map_source_status(
                player.get("played"), source=OFFICIAL_FINAL_SOURCE,
                played=player.get("played"), reason=reason)
            if (mapping["canonicalStatus"] not in {"played", "dnp"}
                    or not mapping["documented"]):
                raise FinalCoverageError(
                    "incomplete_status_roster",
                    f"Official final status is incomplete for player {person_id}: "
                    f"{mapping['mappingRule']}",
                    details={"player": person_id,
                             "mappingRule": mapping["mappingRule"]})
            status_by_player[person_id] = mapping["canonicalStatus"]
            player_ids.append(person_id)
            played_count += int(mapping["canonicalStatus"] == "played")
    if played_count < 1:
        raise FinalCoverageError("incomplete_status_roster",
                                 "Official final payload has no played box rows")
    return {"game": game, "home_id": home_id, "away_id": away_id,
            "player_ids": player_ids, "status_by_player": status_by_player}


def _official_participation_issues(records, expected_teams, duration):
    """Check per-player duration and per-team aggregate participation."""
    issues = []
    by_team = {str(team): [] for team in expected_teams}
    for record in records:
        player = str(record.get("player"))
        team = (str(record.get("team"))
                if record.get("team") not in (None, "") else None)
        if team not in by_team:
            issues.append({
                "code": "invalid_team_identity",
                "player": player,
                "message": (
                    f"player {player} team {team!r} is not one of the "
                    f"verified game teams {sorted(by_team)}"),
            })
            continue
        minutes = _number(record.get("min"))
        if _row_is_played(record):
            if minutes is None or minutes <= 0:
                issues.append({
                    "code": "invalid_player_minutes",
                    "player": player,
                    "message": f"played player {player} lacks positive minutes",
                })
            elif minutes > float(duration["maxPlayerMinutes"]):
                issues.append({
                    "code": "implausible_player_minutes",
                    "player": player,
                    "team": team,
                    "minutes": minutes,
                    "maxPlayerMinutes": duration["maxPlayerMinutes"],
                    "message": (
                        f"player {player} minutes {minutes} exceed verified "
                        f"{duration['durationMinutes']}-minute game duration "
                        f"tolerance {duration['maxPlayerMinutes']}"),
                })
            by_team[team].append((record, minutes or 0.0))
    for team in expected_teams:
        entries = by_team[str(team)]
        if not entries:
            issues.append({
                "code": "missing_team_participation",
                "team": str(team),
                "message": f"team {team} has no played participation",
            })
            continue
        if len(entries) < TEAM_PLAYERS_ON_COURT:
            issues.append({
                "code": "insufficient_team_players",
                "team": str(team),
                "playedPlayers": len(entries),
                "message": (
                    f"team {team} has only {len(entries)} played players; "
                    f"at least {TEAM_PLAYERS_ON_COURT} are required"),
            })
        total = sum(minutes for _, minutes in entries)
        expected = float(duration["expectedTeamMinutes"])
        if abs(total - expected) > float(duration["teamMinutesTolerance"]):
            issues.append({
                "code": "team_minutes_mismatch",
                "team": str(team),
                "teamMinutes": round(total, 4),
                "expectedTeamMinutes": expected,
                "tolerance": duration["teamMinutesTolerance"],
                "message": (
                    f"team {team} player minutes {round(total, 4)} do not "
                    f"match expected {expected} within tolerance "
                    f"{duration['teamMinutesTolerance']}"),
            })
    return issues


def validate_official_final_payload(db, scheduled, payload):
    game_id = str(scheduled.get("id") or scheduled.get("gameId"))
    info = _payload_status_roster(payload, scheduled)
    duration = _duration_from_official_game(info["game"])
    if duration["status"] == "invalid":
        raise FinalCoverageError(
            "invalid_game_duration",
            "Official final game duration evidence is invalid: "
            + str(duration.get("reason")),
            details={"duration": duration})
    payload_ids = set(info["player_ids"])
    prior_required = set()
    if db is not None:
        try:
            prior_required.update(str(row[0]) for row in db.execute(
                "SELECT player FROM appearances WHERE game=?", (game_id,)))
        except sqlite3.Error:
            pass
    existing = load_coverage(db, game_id) if db is not None else None
    if existing:
        prior_required.update(str(item) for item in _json_list(
            existing.get("required_players")))
    missing_prior = sorted(prior_required - payload_ids)
    if missing_prior:
        raise FinalCoverageError(
            "incomplete_status_roster",
            "Official final payload omits previously required players: "
            + ", ".join(missing_prior),
            details={"missingPlayers": missing_prior})
    final_scheduled = {
        "id": game_id,
        "date": scheduled.get("date") or _timestamp(None).date().isoformat(),
    }
    try:
        records = sources.final_box_records(payload, final_scheduled)
    except (ValueError, KeyError, TypeError) as error:
        structured_code = getattr(error, "code", None)
        structured_details = getattr(error, "details", None)
        if structured_code in {
                "invalid_final_identity", "incomplete_status_roster",
                "missing_box_counts", "corrupt_player_evidence",
                "invalid_box_totals", "invalid_final_payload"}:
            raise FinalCoverageError(
                structured_code, str(error),
                details=(structured_details
                         if isinstance(structured_details, dict) else None)
            ) from error
        message = str(error)
        if "counts" in message or "statistics" in message:
            code = "missing_box_counts"
        elif "status" in message or "no player rows" in message:
            code = "incomplete_status_roster"
        elif "reconcil" in message:
            code = "invalid_box_totals"
        elif "another game" in message or "not final" in message:
            code = "invalid_final_identity"
        else:
            code = "invalid_final_payload"
        raise FinalCoverageError(code, message) from error
    records_by_player = {}
    for record in records:
        player = str(record.get("player"))
        if player in records_by_player:
            raise FinalCoverageError("incomplete_status_roster",
                                     f"Duplicate final box row for {player}")
        records_by_player[player] = record
        classification = _classify_row(record)
        result_state = classification.get("resultState")
        if result_state == "verified_dnp":
            if not classification.get("status", {}).get("documented"):
                raise FinalCoverageError(
                    "incomplete_status_roster",
                    f"Undocumented DNP row for {player}")
        elif result_state == "verified_played":
            if not _box_counts_complete(record):
                raise FinalCoverageError(
                    "missing_box_counts",
                    f"Official final box lacks complete counts for {player}")
        elif result_state == "unknown_incomplete":
            raise FinalCoverageError(
                "missing_box_counts",
                f"Official final box lacks required counts for {player}: "
                + ", ".join(classification.get("reasons") or []))
        else:
            raise FinalCoverageError(
                "corrupt_player_evidence",
                f"Official final player evidence is invalid for {player}: "
                + ", ".join(classification.get("reasons") or []))
    if set(records_by_player) != payload_ids:
        missing = sorted(payload_ids - set(records_by_player))
        extra = sorted(set(records_by_player) - payload_ids)
        raise FinalCoverageError(
            "incomplete_status_roster",
            f"Official final rows do not match status roster "
            f"(missing={missing}, unexpected={extra})")
    ordered_records = [records_by_player[player]
                       for player in sorted(records_by_player)]
    issues = _official_participation_issues(
        ordered_records, [info["home_id"], info["away_id"]], duration)
    if issues:
        team_codes = {"invalid_team_identity", "missing_team_participation",
                      "insufficient_team_players", "team_minutes_mismatch"}
        code = ("invalid_team_participation"
                if any(item["code"] in team_codes for item in issues)
                else "invalid_player_duration")
        raise FinalCoverageError(
            code,
            "Official final participation is invalid: "
            + "; ".join(item["message"] for item in issues),
            details={"duration": duration, "issues": issues,
                     "game": game_id})
    return {
        "records": ordered_records,
        "homeTeam": info["home_id"], "awayTeam": info["away_id"],
        "playerIds": sorted(payload_ids),
        "duration": duration,
        "period": duration["periods"],
        "previousPayloadHash": existing.get("final_payload_hash") if existing else None,
    }


def apply_official_final(db, scheduled, payload, now, *, source_revision=None,
                         writer=None, priority=None, priority_class=None):
    """Validate, reconcile and atomically persist one official final unit."""
    migrate(db)
    _, now_iso = _now_pair(now)
    game = normalize_schedule_game(scheduled)
    game_id = game["id"]
    validation = validate_official_final_payload(db, game, payload)
    records = validation["records"]
    digest = _payload_hash(payload)
    revision = source_revision or f"nba_final_box:{digest[:16]}"
    old_rows, old_known = _load_game_rows(db, game_id)
    resolver = revision_store.RevisionResolver(
        db, kinds=(revision_store.APPEARANCE,))
    merged_rows = []
    reconciliation = {}
    duration = validation["duration"]
    for record in records:
        player = str(record.get("player"))
        record = dict(record)
        record["gamePeriod"] = duration["periods"]
        record["gameDurationMinutes"] = duration["durationMinutes"]
        # Reconcile against the predecessor applicable at this observation
        # time (not today's bytes) so a historical official final cannot
        # inherit later period/closing/discipline/starter/box corrections.
        resolved = revision_store.resolve_observation_predecessor(
            db, revision_store.APPEARANCE, game_id, player, now_iso,
            resolver=resolver)
        predecessor_row = (resolved.get("body")
                           if resolved.get("available") else None)
        merged, report = reconcile_row(
            predecessor_row, record, old_provenance=resolved,
            observed_at=now_iso)
        merged_rows.append(merged)
        reconciliation[player] = {
            "preserved": report.get("preserved", []),
            "invalidated": report.get("invalidated", []),
            "reverified": report.get("reverified", []),
            "reasons": report.get("reasons", []),
            "compatibility": report.get("compatibility"),
            "discipline": report.get("discipline"),
            "changed": old_rows.get(player) != merged,
            "provenanceStatus": report.get("provenanceStatus"),
            "oldProvenance": report.get("oldProvenance"),
        }
    merged_rows, starter_summary = apply_starter_evidence_policy(
        merged_rows, [validation["homeTeam"], validation["awayTeam"]],
        source=OFFICIAL_FINAL_SOURCE)
    for row in merged_rows:
        player = str(row.get("player"))
        if player in reconciliation:
            if row.get("starterConflict"):
                reconciliation[player]["starterWithheld"] = True
                if "starter" not in reconciliation[player]["invalidated"]:
                    reconciliation[player]["invalidated"].append("starter")
                if "starter_count_conflict" not in reconciliation[player][
                        "reasons"]:
                    reconciliation[player]["reasons"].append(
                        "starter_count_conflict")
            elif row.get("starterEvidenceStatus") == STARTER_STATUS_MALFORMED:
                reconciliation[player]["starterWithheld"] = True
                if "starter" not in reconciliation[player]["invalidated"]:
                    reconciliation[player]["invalidated"].append("starter")
    existing_cov = load_coverage(db, game_id)
    existing_backlog = load_backlog(db, game_id)
    existing_player_rows = _current_player_coverage_rows(db, game_id)
    prior_players = {player: body for player, body in old_rows.items()}
    expected_teams = []
    if game.get("home_team") and game.get("away_team"):
        expected_teams = [game["home_team"], game["away_team"]]
        team_inferred = 0
    elif (existing_cov and existing_cov.get("home_team")
          and existing_cov.get("away_team")
          and not existing_cov.get("teams_inferred")
          and {existing_cov["home_team"], existing_cov["away_team"]}
          == {validation["homeTeam"], validation["awayTeam"]}):
        expected_teams = [existing_cov["home_team"], existing_cov["away_team"]]
        team_inferred = 0
    else:
        expected_teams = [validation["homeTeam"], validation["awayTeam"]]
        team_inferred = 1
    team_evidence = _team_evidence_for(db, game_id)
    rows_map = {str(row["player"]): row for row in merged_rows}
    known_map = {}
    for row in records:
        player = str(row["player"])
        changed = old_rows.get(player) != rows_map.get(player)
        known_map[player] = (now_iso if changed
                             else (old_known.get(player) or now_iso))
    final_scheduled = {
        **game, "home_team": expected_teams[0], "away_team": expected_teams[1],
    }
    evaluation = evaluate_game(
        final_scheduled, rows_map, known_map, existing_coverage=existing_cov,
        prior_players=prior_players,
        required_players_extra=set(validation["playerIds"]),
        expected_teams=expected_teams, team_evidence_teams=team_evidence,
        include_missing_reasons=True, game_duration=duration,
        verified_team_identity=True)
    evaluation["starter_evidence"] = starter_summary
    evaluation["evidence_summary"]["starter"] = starter_summary
    evaluation["evidence_summary"]["optional"]["starter"] = (
        starter_summary["status"])
    rows_complete = bool(evaluation["box_complete"]
                         and evaluation["dnp_status_complete"])
    coverage_status = (COVERAGE_COMPLETE if rows_complete
                       else COVERAGE_INCOMPLETE)
    reasons = [] if rows_complete else (evaluation["reasons"]
                                        or ["coverage_incomplete"])

    def default_writer(rows, issued):
        from . import service
        return service._save_appearances(db, rows, issued, merge_periods=False)

    write_rows = writer or default_writer
    needs_write = any(
        old_rows.get(str(row["player"])) != row for row in merged_rows)
    row = _coverage_from_existing(existing_cov)
    row.update(
        game=game_id,
        season=(str(game.get("season")) if game.get("season")
                else (existing_cov.get("season") if existing_cov else None)),
        date=(game.get("date") or (existing_cov.get("date") if existing_cov else None)),
        tipoff=(game.get("tipoff") or (existing_cov.get("tipoff") if existing_cov else None)),
        week=(game.get("week") if game.get("week") is not None
              else (existing_cov.get("week") if existing_cov else None)),
        home_team=expected_teams[0], away_team=expected_teams[1],
        teams_inferred=team_inferred,
        scheduled_status=int(game.get("status") or 0),
        schedule_state=(game.get("state")
                        if game.get("state") != "unknown" else (
                            existing_cov.get("schedule_state")
                            if existing_cov else "final")),
        schedule_status_text=(game.get("status_text")
                              or (existing_cov.get("schedule_status_text")
                                  if existing_cov else None)),
        schedule_revision_id=(existing_cov.get("schedule_revision_id")
                              if existing_cov else None),
        schedule_source=(game.get("source")
                         or (existing_cov.get("schedule_source")
                             if existing_cov else None)),
        schedule_known_from=(existing_cov.get("schedule_known_from")
                             if existing_cov else None),
        finalized=1, final_status="verified_final", verified_final=1,
        box_complete=int(evaluation["box_complete"]),
        dnp_status_complete=int(evaluation["dnp_status_complete"]),
        player_coverage_complete=int(evaluation["player_coverage_complete"]),
        coverage_status=coverage_status, stale=0, stale_reason=None,
        required_players=_dumps(evaluation["required_players"]),
        available_players=_dumps(evaluation["available_players"]),
        missing_players=_dumps(evaluation["missing_players"]),
        unresolved_reasons=_dumps(reasons),
        final_source=OFFICIAL_FINAL_SOURCE, final_revision=revision,
        final_known_from=now_iso, final_observed_at=now_iso,
        final_payload_hash=digest,
        period_status=evaluation["period_status"],
        closing_status=evaluation["closing_status"],
        discipline_status=evaluation["discipline_status"],
        team_evidence_status=evaluation["team_evidence_status"],
        optional_gaps=_dumps(evaluation["optional_gaps"]),
        evidence_summary=_dumps({
            **evaluation["evidence_summary"],
            "reconciliation": {
                player: {key: value for key, value in info.items()
                         if key != "changed"}
                for player, info in reconciliation.items()},
        }),
        attempts=(int(existing_cov.get("attempts") or 0) + 1
                  if existing_cov else 1),
        last_attempt_at=now_iso, last_success_at=now_iso, last_error=None,
        first_observed_at=(existing_cov.get("first_observed_at")
                           if existing_cov else now_iso) or now_iso,
        updated_at=now_iso)
    player_row_manifest = {
        player: _row_manifest_hash(rows_map.get(player))
        for player in rows_map}
    _precheck_same_timestamp_conflict(
        db, game_id, now_iso, row, evaluation["players"],
        player_row_manifest, source=OFFICIAL_FINAL_SOURCE,
        verified_final=1)
    unit = f"a14a_final_{re.sub(r'[^0-9A-Za-z_]', '_', game_id)}"
    with _unit_savepoint(db, unit):
        if needs_write:
            write_rows(merged_rows, now_iso)
        sync = _sync_coverage_state(
            db, game_id, row, player_items=evaluation["players"],
            now_iso=now_iso, source=OFFICIAL_FINAL_SOURCE,
            source_revision=revision, payload_hash=digest,
            change_reason="official_final",
            player_row_manifest=player_row_manifest,
            existing_cov=existing_cov, existing_players=existing_player_rows,
            update_players=True,
            change_details={
                "reconciliationChanged": {
                    player: bool(info.get("changed"))
                    for player, info in reconciliation.items()},
            })
        row = sync["row"]
        _replace_row(db, "final_game_coverage", row)
        _replace_player_coverage(db, game_id, sync["players"],
                                 observed_at=now_iso)
        if coverage_status == COVERAGE_COMPLETE:
            _write_backlog(
                db, {**final_scheduled, "season": row.get("season")}, row,
                state=BACKLOG_RESOLVED, reasons=[], reason="complete",
                priority=(priority if priority is not None
                          else (existing_backlog.get("priority")
                                if existing_backlog else 50)),
                priority_class=(priority_class
                                or (existing_backlog.get("priority_class")
                                    if existing_backlog else "recheck")),
                now_iso=now_iso, existing=existing_backlog,
                required_players=evaluation["required_players"],
                available_players=evaluation["available_players"])
        else:
            _write_backlog(
                db, {**final_scheduled, "season": row.get("season")}, row,
                state=BACKLOG_PENDING, reasons=reasons or [coverage_status],
                reason=(reasons[0] if reasons else coverage_status),
                priority=(priority if priority is not None
                          else (existing_backlog.get("priority")
                                if existing_backlog else 180)),
                priority_class=(priority_class
                                or (existing_backlog.get("priority_class")
                                    if existing_backlog else "coverage_gap")),
                now_iso=now_iso, existing=existing_backlog,
                required_players=evaluation["required_players"],
                available_players=evaluation["available_players"])
        revision_row = sync.get("revision") or {}
        known_for_observation = (sync.get("completionKnownFrom")
                                 or revision_row.get("available_from")
                                 or now_iso)
        _upsert_observation(
            db, unit_id=f"nba_final:{game_id}", game=game_id,
            season=row.get("season"), kind="official_final",
            source=OFFICIAL_FINAL_SOURCE, status="ok",
            source_revision=revision, payload_hash=digest,
            observed_at=now_iso, known_from=known_for_observation,
            available_at=known_for_observation,
            required_partitions=["box", "status_roster"],
            available_partitions=["box", "status_roster"],
            missing_partitions=[], row_count=len(merged_rows), error=None,
            details={
                "requiredPlayers": evaluation["required_players"],
                "availablePlayers": evaluation["available_players"],
                "missingPlayers": evaluation["missing_players"],
                "optionalGaps": evaluation["optional_gaps"],
                "reconciliation": reconciliation,
                "coverageStatus": coverage_status,
                "stateRevision": revision_row.get("state_revision"),
                "stateChanged": sync.get("stateChanged"),
            })
    previous_hash = validation.get("previousPayloadHash")
    return {
        "status": "ok", "game": game_id, "rows": len(merged_rows),
        "sourceRevision": revision, "payloadHash": digest,
        "coverageStatus": coverage_status, "coverage": row,
        "evaluation": evaluation, "reconciliation": reconciliation,
        "changed": bool(previous_hash is not None and previous_hash != digest),
        "previousPayloadHash": previous_hash,
        "needsWrite": needs_write,
        "stateRevision": revision_row.get("state_revision"),
        "coverageRevision": revision_row.get("state_revision"),
        "stateKnownFrom": row.get("final_known_from"),
        "stateChanged": bool(sync.get("stateChanged")),
        "revisionAppended": bool(sync.get("appended")),
    }


def record_game_failure(db, scheduled, error, now, *, code=None,
                        source_revision=None):
    """Persist failure provenance and reopen the retry backlog outside a unit.

    Observation chronology is canonical: a failure observed before the current
    source observation (or conflicting at the same instant) is retained in the
    current observation's audit history without rewinding current success,
    coverage, backlog or partition state.
    """
    migrate(db)
    _, now_iso = _now_pair(now)
    game = normalize_schedule_game(scheduled)
    game_id = game["id"]
    existing_cov = load_coverage(db, game_id)
    existing_backlog = load_backlog(db, game_id)
    unit_id = f"nba_final:{game_id}"
    existing_obs = load_observation(db, unit_id) or {}
    error_code = code or getattr(error, "code", None) or "ingest_failed"
    message = str(error)
    required_partitions = ["box", "status_roster"]
    failure_details = {"errorCode": error_code, "error": message}
    observation_attempt = _observation_attempt_action(
        existing_obs, status="failed", source=OFFICIAL_FINAL_SOURCE,
        source_revision=source_revision, payload_hash=None,
        observed_at=now_iso, known_from=None, available_at=None,
        required_partitions=required_partitions,
        available_partitions=[], missing_partitions=required_partitions,
        row_count=0, error=message, details=failure_details)
    action = observation_attempt["action"]
    if action == "idempotent":
        return {"status": "failed", "game": game_id, "error": message,
                "errorCode": error_code, "stateConflict": False,
                "rejected": False, "idempotent": True,
                "observationUpdated": False}
    if action.startswith("reject_") and observation_attempt.get("duplicate"):
        existing_rejection = observation_attempt.get("existingRejection") or {}
        return {"status": "failed", "game": game_id, "error": message,
                "errorCode": error_code, "stateConflict": True,
                "rejected": True, "idempotent": True,
                "observationUpdated": False,
                "conflictReason": (
                    existing_rejection.get("conflictReason")
                    or observation_attempt.get("reason")),
                "currentObservationStatus": existing_obs.get("status"),
                "currentObservedAt": existing_obs.get("observed_at")}
    row = _coverage_from_existing(existing_cov)
    reasons = _json_list(existing_cov.get("unresolved_reasons")) if existing_cov else []
    if (existing_cov and existing_cov.get("verified_final")
            and existing_cov.get("coverage_status") == COVERAGE_COMPLETE):
        reasons = _unique(reasons + ["previous_attempt_failed", error_code])
        row.update(
            stale=1, stale_reason="previous_attempt_failed",
            coverage_status=COVERAGE_FAILED, verified_final=0,
            final_status="stale", unresolved_reasons=_dumps(reasons),
            attempts=int(existing_cov.get("attempts") or 0) + 1,
            last_attempt_at=now_iso, last_error=message, updated_at=now_iso)
    else:
        reasons = _unique(reasons + [error_code])
        row.update(
            game=game_id,
            season=(existing_cov.get("season") if existing_cov
                    else (str(game.get("season")) if game.get("season") else None)),
            date=(game.get("date") or (existing_cov.get("date") if existing_cov else None)),
            tipoff=(game.get("tipoff") or (existing_cov.get("tipoff") if existing_cov else None)),
            week=(game.get("week") if game.get("week") is not None
                  else (existing_cov.get("week") if existing_cov else None)),
            home_team=(game.get("home_team") or (existing_cov.get("home_team")
                                                 if existing_cov else None)),
            away_team=(game.get("away_team") or (existing_cov.get("away_team")
                                                 if existing_cov else None)),
            teams_inferred=(existing_cov.get("teams_inferred") if existing_cov else 0),
            scheduled_status=int(game.get("status") or 0),
            schedule_state=game.get("state"),
            schedule_status_text=game.get("status_text"),
            stale=int(existing_cov.get("stale") or 0) if existing_cov else 0,
            stale_reason=(existing_cov.get("stale_reason") if existing_cov else None),
            finalized=1 if game.get("state") == "final" else (
                existing_cov.get("finalized") if existing_cov else 0),
            final_status=(existing_cov.get("final_status") if existing_cov
                          else ("final_pending_verification"
                                if game.get("state") == "final" else "missing_final")),
            verified_final=(existing_cov.get("verified_final") if existing_cov else 0),
            coverage_status=COVERAGE_FAILED,
            unresolved_reasons=_dumps(reasons),
            attempts=(int(existing_cov.get("attempts") or 0) + 1
                      if existing_cov else 1),
            first_observed_at=(existing_cov.get("first_observed_at")
                               if existing_cov else now_iso) or now_iso,
            last_attempt_at=now_iso, last_error=message, updated_at=now_iso)
    if row.get("game") is None:
        row["game"] = game_id
    if not row.get("first_observed_at"):
        row["first_observed_at"] = now_iso
    if not row.get("updated_at"):
        row["updated_at"] = now_iso
    existing_players = _current_player_coverage_rows(db, game_id)
    if action.startswith("reject_"):
        # Keep the later current observation, coverage, backlog and partition
        # state intact; record the rejected failure with its conflict reason.
        conflict_code = None
        source = (row.get("final_source")
                  or (source_revision.split(":", 1)[0]
                      if source_revision else "failure"))
        if existing_cov is not None and _coverage_conflict_safe(
                db, game_id, now_iso):
            try:
                with _unit_savepoint(db, "a14a_failure_conflict_audit"):
                    try:
                        _sync_coverage_state(
                            db, game_id, row, player_items=None,
                            now_iso=now_iso, source=source,
                            source_revision=source_revision,
                            payload_hash=None,
                            change_reason=f"attempt_failed:{error_code}",
                            existing_cov=existing_cov,
                            existing_players=existing_players,
                            update_players=False,
                            change_details={
                                "errorCode": error_code,
                                "error": message,
                                "staleReason": row.get("stale_reason"),
                            })
                    except FinalCoverageError as conflict:
                        if conflict.code in {
                                "final_coverage_same_timestamp_conflict",
                                "final_coverage_out_of_order_observation"}:
                            conflict_code = conflict.code
                        else:
                            raise
            except sqlite3.Error:
                conflict_code = None
        observation_updated = False
        if existing_obs:
            before_details = existing_obs.get("details")
            try:
                updated = _upsert_observation(
                    db, unit_id=unit_id, game=game_id,
                    season=row.get("season"), kind="official_final",
                    source=OFFICIAL_FINAL_SOURCE, status="failed",
                    source_revision=source_revision, observed_at=now_iso,
                    required_partitions=required_partitions,
                    available_partitions=[],
                    missing_partitions=required_partitions,
                    row_count=0, error=message,
                    details={
                        **failure_details,
                        "stateConflict": True,
                        "conflictReason": (conflict_code
                                           or observation_attempt.get("reason")),
                    },
                    conflict_code=conflict_code)
                observation_updated = (
                    (updated or {}).get("details") != before_details)
            except sqlite3.Error:
                observation_updated = False
        return {"status": "failed", "game": game_id, "error": message,
                "errorCode": error_code, "stateConflict": True,
                "rejected": True, "idempotent": False,
                "observationUpdated": observation_updated,
                "conflictReason": (conflict_code
                                   or observation_attempt.get("reason")),
                "currentObservationStatus": existing_obs.get("status"),
                "currentObservedAt": existing_obs.get("observed_at")}
    state_conflict = False
    conflict_code = None
    observation_updated = False
    try:
        with _unit_savepoint(db, "a14a_failure_record"):
            source = (row.get("final_source")
                      or (source_revision.split(":", 1)[0]
                          if source_revision else "failure"))
            try:
                sync = _sync_coverage_state(
                    db, game_id, row, player_items=None, now_iso=now_iso,
                    source=source, source_revision=source_revision,
                    payload_hash=None,
                    change_reason=f"attempt_failed:{error_code}",
                    existing_cov=existing_cov,
                    existing_players=existing_players,
                    update_players=False,
                    change_details={
                        "errorCode": error_code,
                        "error": message,
                        "staleReason": row.get("stale_reason"),
                    })
                row = sync["row"]
            except FinalCoverageError as conflict:
                if conflict.code not in {
                        "final_coverage_same_timestamp_conflict",
                        "final_coverage_out_of_order_observation"}:
                    raise
                state_conflict = True
                conflict_code = conflict.code
            if not state_conflict:
                _replace_row(db, "final_game_coverage", row)
            if not (state_conflict and not existing_obs):
                before_details = (
                    load_observation(db, unit_id) or {}).get("details")
                observation_kwargs = {}
                if state_conflict:
                    observation_kwargs = {
                        "conflict_code": conflict_code,
                        "force_reject": True,
                    }
                _upsert_observation(
                    db, unit_id=unit_id, game=game_id,
                    season=row.get("season"), kind="official_final",
                    source=OFFICIAL_FINAL_SOURCE, status="failed",
                    source_revision=source_revision, observed_at=now_iso,
                    required_partitions=required_partitions,
                    available_partitions=[],
                    missing_partitions=required_partitions,
                    row_count=0, error=message,
                    details={**failure_details,
                             "stateConflict": state_conflict},
                    **observation_kwargs)
                observation_updated = (
                    (load_observation(db, unit_id) or {}).get("details")
                    != before_details)
            if not state_conflict:
                priority = max(int(existing_backlog.get("priority") or 0)
                               if existing_backlog else 0,
                               220 if error_code == "fetch_error" else 200)
                priority_class = (existing_backlog.get("priority_class")
                                  if existing_backlog and priority >= 220
                                  else "previously_failed")
                _write_backlog(
                    db, {**game, "season": row.get("season")}, row,
                    state=BACKLOG_PENDING, reasons=reasons,
                    reason=error_code or "failed",
                    priority=priority, priority_class=priority_class,
                    now_iso=now_iso, existing=existing_backlog,
                    required_players=_json_list(row.get("required_players")),
                    available_players=_json_list(row.get("available_players")))
                backlog = load_backlog(db, game_id)
                backlog["attempts"] = (int(existing_backlog.get("attempts") or 0) + 1
                                       if existing_backlog else 1)
                backlog["last_attempt_at"] = now_iso
                backlog["last_error"] = message
                backlog["updated_at"] = now_iso
                _replace_row(db, "final_retry_backlog", backlog)
    except sqlite3.Error:
        pass
    return {"status": "failed", "game": game_id, "error": message,
            "errorCode": error_code, "stateConflict": state_conflict,
            "rejected": bool(state_conflict), "idempotent": False,
            "observationUpdated": observation_updated}


# ---------------------------------------------------------------------------
# Archive validation / coverage integration
# ---------------------------------------------------------------------------

def validate_archive_rows(rows):
    """Validate normalized archive rows before any unit write occurs.

    Applies the same raw box validity contract as ingestion: unsupported
    fractional/Boolean/negative/nonfinite counts, impossible shooting
    relationships, NBA points-identity contradictions, DNP positive counts and
    invalid populated minutes are rejected instead of trusted from callers
    that bypass the raw parser.  Identity/date evidence is validated before
    any key or cutoff use.
    """
    for index, row in enumerate(rows or ()):
        if not isinstance(row, dict):
            raise FinalCoverageError("invalid_archive_row",
                                     f"Archive row {index} is not a mapping")
        raw_game = row.get("game")
        raw_player = row.get("player")
        game = result_evidence.normalize_source_identifier(raw_game)
        player = result_evidence.normalize_source_identifier(raw_player)
        if game is None or player is None:
            field = "game" if game is None else "player"
            raw = raw_game if game is None else raw_player
            raise FinalCoverageError(
                "invalid_archive_row",
                f"Archive row {index} lacks a valid game/player identifier",
                details={"rowIndex": index, "field": field,
                         "rawValue": repr(raw)})
        for field in ("team", "opponent"):
            if field in row and row.get(field) is not None:
                if result_evidence.normalize_source_identifier(
                        row.get(field)) is None:
                    raise FinalCoverageError(
                        "invalid_archive_row",
                        f"Archive row {index} has invalid {field} identifier",
                        details={"rowIndex": index, "field": field,
                                 "rawValue": repr(row.get(field))})
        if "date" in row and row.get("date") is not None:
            if result_evidence.normalize_source_date(row.get("date")) is None:
                raise FinalCoverageError(
                    "invalid_archive_row",
                    f"Archive row {index} has invalid date {row.get('date')!r}",
                    details={"rowIndex": index, "field": "date",
                             "rawValue": repr(row.get("date"))})
        source = row.get("statusSource") or row.get("boxSource") or "appearance"
        raw_status = row.get("statusRaw", row.get("status"))
        played = row.get("statusPlayedFlag")
        if played is None and row.get("played") is not None:
            played = row.get("played")
        mapping = result_evidence.map_source_status(
            raw_status, source=source, played=played,
            in_box_score=row.get("statusInBoxScore"), reason=row.get("reason"))
        canonical = mapping["canonicalStatus"]
        if canonical not in {"played", "dnp"} or not mapping["documented"]:
            raise FinalCoverageError(
                "unverified_archive_player_status",
                f"Archive row {game}/{player} has undocumented status "
                f"{mapping['mappingRule']}",
                details={"game": str(game), "player": str(player)})
        minutes = result_evidence.minutes_evidence(row)
        if minutes["evidence"] == "invalid":
            raise FinalCoverageError(
                "corrupt_player_evidence",
                f"Archive row {game}/{player} has invalid minutes "
                f"{minutes['raw']!r}",
                details={"game": str(game), "player": str(player),
                         "field": "min", "reason": "invalid_minutes",
                         "rawValue": repr(minutes["raw"])})
        if canonical == "played":
            counts = result_evidence.inspect_counts(row, CORE_BOX_FIELDS)
            if minutes["evidence"] != "positive" or counts["missingFields"]:
                raise FinalCoverageError(
                    "missing_box_counts",
                    f"Archive row {game}/{player} lacks complete box counts",
                    details={"game": str(game), "player": str(player),
                             "missingFields": list(counts["missingFields"] or []),
                             "minutesEvidence": minutes["evidence"]})
            if counts["invalidFields"]:
                raise FinalCoverageError(
                    "corrupt_player_evidence",
                    f"Archive row {game}/{player} has invalid count evidence: "
                    + ", ".join(counts["invalidFields"]),
                    details={"game": str(game), "player": str(player),
                             "field": counts["invalidFields"][0],
                             "invalidFields": list(counts["invalidFields"]),
                             "rawCounts": {
                                 key: repr(counts["rawCounts"].get(key))
                                 for key in counts["invalidFields"]}})
            reasons = result_evidence.box_consistency_reasons(
                counts["normalizedCounts"])
            if reasons:
                raise FinalCoverageError(
                    "invalid_box_totals",
                    f"Archive row {game}/{player} has contradictory box totals: "
                    + ", ".join(reasons),
                    details={"game": str(game), "player": str(player),
                             "reasons": reasons,
                             "normalizedCounts": counts["normalizedCounts"]})
        else:
            if minutes["evidence"] == "positive":
                raise FinalCoverageError(
                    "corrupt_player_evidence",
                    f"Archive DNP row {game}/{player} has positive minutes",
                    details={"game": str(game), "player": str(player),
                             "field": "min", "reason": "positive_exposure",
                             "rawValue": repr(minutes["raw"])})
            counts = result_evidence.inspect_counts(row, ())
            if counts["invalidFields"]:
                raise FinalCoverageError(
                    "corrupt_player_evidence",
                    f"Archive DNP row {game}/{player} has invalid count evidence: "
                    + ", ".join(counts["invalidFields"]),
                    details={"game": str(game), "player": str(player),
                             "invalidFields": list(counts["invalidFields"]),
                             "rawCounts": {
                                 key: repr(counts["rawCounts"].get(key))
                                 for key in counts["invalidFields"]}})
            contradictions = result_evidence.dnp_box_contradictions(counts)
            if contradictions["positiveFields"]:
                raise FinalCoverageError(
                    "corrupt_player_evidence",
                    f"Archive DNP row {game}/{player} has positive counts: "
                    + ", ".join(contradictions["positiveFields"]),
                    details={"game": str(game), "player": str(player),
                             "reason": "nonappearance_positive_counts",
                             "positiveFields": contradictions["positiveFields"],
                             "normalizedCounts": counts["normalizedCounts"]})


def _canonical_archive_entry_key(entry, fields):
    if isinstance(entry, dict):
        return tuple("" if entry.get(field) is None else str(entry.get(field))
                     for field in fields)
    return ("",)


ARCHIVE_REVISION_OBSERVATION_FIELDS = frozenset({"observedAt", "availableFrom"})


def _canonical_archive_sequence(entries, fields, *, exclude_fields=()):
    """Order top-level archive entries by stable identity and drop exact repeats.

    Nested values (including genuinely ordered event/timeline lists inside
    closing evidence) are passed through unchanged; JSON object keys are sorted
    by the serializer.  Loader/observation timestamps listed in
    ``exclude_fields`` are re-observation metadata persisted separately by the
    closing writer, never provider evidence, so they cannot change the logical
    revision on a later identical extraction.
    """
    canonical = {}
    for entry in entries or ():
        if exclude_fields and isinstance(entry, dict):
            entry = {key: value for key, value in entry.items()
                     if key not in exclude_fields}
        text = json.dumps(entry, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), default=str)
        canonical[(_canonical_archive_entry_key(entry, fields), text)] = entry
    return [entry for (_key, _text), entry in sorted(canonical.items())]




def archive_source_revision(season, rows, team_rows, closing_evidence=None):
    """Derive the logical archive payload hash from canonical accepted evidence.

    Top-level player rows, team rows and per-game closing evidence use stable
    canonical keys so Parquet row order and equivalent deduplicated copies do
    not change the logical revision.  Loader observation timestamps
    (``observedAt``/``availableFrom``) are excluded from the logical hash;
    exact provider file bytes belong to the separate provider fingerprint,
    never to this revision identity.
    """
    payload = {
        "season": str(season),
        "rows": _canonical_archive_sequence(rows, ("game", "player")),
        "teamRows": _canonical_archive_sequence(team_rows, ("game", "team")),
        "closing": _canonical_archive_sequence(
            closing_evidence, ("game",),
            exclude_fields=ARCHIVE_REVISION_OBSERVATION_FIELDS),
    }
    digest = hashlib.sha256(gzip.compress(
        json.dumps(payload, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":"), default=str).encode(),
        compresslevel=4, mtime=0)).hexdigest()
    return digest, f"archive:{season}:{digest[:16]}"


def _date_text(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if hasattr(value, "isoformat"):
        try:
            text = str(value.isoformat())
        except Exception:
            text = str(value)
    else:
        text = str(value)
    match = re.match(r"^(\d{4}-\d{2}-\d{2})", text.strip())
    return match.group(1) if match else None


def _verified_archive_teams(existing_cov, team_entries, game_schedule=None):
    """Verified two-team identity from schedule/team partition/prior state."""
    if (existing_cov and existing_cov.get("home_team")
            and existing_cov.get("away_team")
            and not int(existing_cov.get("teams_inferred") or 0)):
        return [str(existing_cov["home_team"]),
                str(existing_cov["away_team"])], True
    pairs = []
    teams = set()
    for row in team_entries or ():
        if not isinstance(row, dict):
            continue
        team = (str(row.get("team"))
                if row.get("team") not in (None, "") else None)
        opponent = (str(row.get("opponent"))
                    if row.get("opponent") not in (None, "") else None)
        if team and opponent and team != opponent:
            teams.update([team, opponent])
            pairs.append((team, opponent))
    if len(teams) == 2 and pairs and all(
            set(pair) == teams for pair in pairs):
        return sorted(teams), True
    if isinstance(game_schedule, dict):
        home = game_schedule.get("home_team")
        away = game_schedule.get("away_team")
        if (home not in (None, "") and away not in (None, "")
                and str(home) != str(away)):
            return [str(home), str(away)], True
    return [], False


def _schedule_game_before_archive_cutoff(game, now_dt, cutoff_date):
    if not isinstance(game, dict) or game.get("state") != "final":
        return False
    game_id = str(game.get("id") or "")
    if not game_id.startswith("002"):
        return False
    day = _date_text(game.get("date"))
    if not day or day > cutoff_date:
        return False
    if day < cutoff_date:
        return True
    tipoff = game.get("tipoff")
    if tipoff:
        try:
            return _timestamp(tipoff) <= now_dt
        except (TypeError, ValueError):
            return False
    return False


def prepare_archive_rows(rows, team_rows=None):
    """Pre-save D31 starter policy for archive rows.

    Malformed/conflicting team starter flags are withheld before persistence so
    role consumers never observe contradictory role evidence as current.  Rows
    retain their diagnostic markers for coverage reporting.  The five-starter
    validation is scoped to each canonical game: a repeated opponent set in
    another game never changes this game's expected teams or counts.
    """
    prepared = [copy.deepcopy(row) if isinstance(row, dict) else row
                for row in (rows or ())]
    team_entries_by_game = {}
    for row in team_rows or ():
        if not isinstance(row, dict):
            continue
        team_entries_by_game.setdefault(
            str(row.get("game")), []).append(row)
    indices_by_game = {}
    for index, row in enumerate(prepared):
        if not isinstance(row, dict):
            continue
        game_value = row.get("game")
        key = (str(game_value) if game_value not in (None, "")
               else f"__row_{index}")
        indices_by_game.setdefault(key, []).append(index)
    for game_key, indices in indices_by_game.items():
        game_rows = [prepared[index] for index in indices]
        teams, verified = _verified_archive_teams(
            None, team_entries_by_game.get(game_key, ()))
        expected_teams = teams if verified else None
        gated, _summary = apply_starter_evidence_policy(
            game_rows, expected_teams, source=FINAL_SOURCE_ARCHIVE)
        for index, row in zip(indices, gated):
            prepared[index] = row
    return prepared


ARCHIVE_HISTORY_VERSION = "d32b-archive-observation-history-1"
ARCHIVE_FAILED_EVENT_KINDS = frozenset({"failure", "rejected"})
ARCHIVE_HISTORICAL_DISPOSITIONS = frozenset({
    "historical_disjoint_accepted", "historical_noop", "historical_accepted"})
ARCHIVE_CONFLICT_REASONS = {
    "reject_out_of_order": "observation_out_of_order",
    "reject_same_timestamp_conflict": "observation_same_timestamp_conflict",
}
ARCHIVE_DEFAULT_REQUIRED_PARTITIONS = ("player_game_logs", "team_game_logs")
ARCHIVE_VOLATILE_CLOSING_FIELDS = frozenset({"availableFrom", "observedAt"})

def _archive_content_key(season, rows, team_rows, closing_evidence):
    """Logical content key ignoring observation-time closing metadata.

    Re-observing the same archive payload on a later day changes only the
    closing evidence observation timestamps; those must not make unchanged
    content look like a new revision.  D34 owns canonical logical identity of
    the payload; this key is the availability-binding view used here.
    """
    closing = []
    for item in closing_evidence or ():
        if isinstance(item, dict):
            closing.append({
                key: value for key, value in item.items()
                if key not in ARCHIVE_VOLATILE_CLOSING_FIELDS
            })
        else:
            closing.append(item)
    payload = {
        "season": str(season), "rows": rows or [],
        "teamRows": team_rows or [], "closing": closing,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _archive_error_code(error):
    return (getattr(error, "code", None) or getattr(error, "reason", None)
            or getattr(error, "resolution", None) or "archive_import_failed")


def _archive_partition_list(values):
    if isinstance(values, str):
        return [values]
    return _unique(str(item) for item in (values or ()))


def _archive_attempt_key(payload):
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _archive_event_attempt_key(event):
    return _archive_attempt_key({
        "kind": event.get("kind"),
        "attemptKind": event.get("attemptKind"),
        "status": event.get("status"),
        "observedAt": _canonical_iso(event.get("observedAt"))
        or event.get("observedAt"),
        "sourceRevision": event.get("sourceRevision"),
        "payloadHash": event.get("payloadHash"),
        "attemptedRevision": event.get("attemptedRevision"),
        "knownFrom": _canonical_iso(event.get("knownFrom")),
        "availableAt": _canonical_iso(event.get("availableAt")),
        "requiredPartitions": sorted(_archive_partition_list(
            event.get("requiredPartitions"))),
        "availablePartitions": sorted(_archive_partition_list(
            event.get("availablePartitions"))),
        "missingPartitions": sorted(_archive_partition_list(
            event.get("missingPartitions"))),
        "rowCount": event.get("rowCount"),
        "error": event.get("error"),
        "errorCode": event.get("errorCode"),
        "disposition": event.get("disposition"),
        "gameIds": sorted(str(item) for item in (event.get("gameIds") or ())),
    })


def _archive_sorted_events(events):
    indexed = []
    for index, event in enumerate(events or ()):
        if not isinstance(event, dict):
            continue
        observed = _canonical_iso(event.get("observedAt"))
        if observed is None:
            continue
        item = dict(event)
        item["observedAt"] = observed
        indexed.append((observed, index, item))
    indexed.sort(key=lambda pair: (pair[0], pair[1]))
    return [pair[2] for pair in indexed]


def _archive_events_from_row(row):
    """Return chronological attempt events for an archive observation row.

    New rows persist the chronology in their ``details`` JSON under
    ``history``.  Older rows without that list are projected as legacy events
    so cutoff reads and later writes remain compatible.
    """
    if not isinstance(row, dict) or not row:
        return []
    details = _json_dict(row.get("details"))
    raw = details.get("history")
    events = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and _canonical_iso(item.get("observedAt")):
                events.append(dict(item))
    if events:
        for item in events:
            if not item.get("attemptKey"):
                item["attemptKey"] = _archive_event_attempt_key(item)
        return _archive_sorted_events(events)
    observed = _canonical_iso(row.get("observed_at"))
    if observed is None:
        return []
    status = row.get("status")
    success = status in {"ok", "partial"}
    required = _archive_partition_list(_json_list(row.get("required_partitions")))
    available = _archive_partition_list(_json_list(row.get("available_partitions")))
    missing = _archive_partition_list(_json_list(row.get("missing_partitions")))
    counts = {
        key: details.get(key)
        for key in ("games", "teamRows", "completeGames", "incompleteGames",
                    "incompleteReasons", "optionalGaps")
    }
    synthesized = []
    if not success and (row.get("last_success_at")
                        or row.get("last_success_revision")):
        last_at = (_canonical_iso(row.get("last_success_at"))
                   or _canonical_iso(row.get("last_success_known_from")))
        if last_at is not None:
            last_known = (_canonical_iso(row.get("last_success_known_from"))
                          or last_at)
            event = {
                "kind": "success", "attemptKind": "success",
                "observedAt": last_at,
                "status": "partial" if _json_list(
                    row.get("last_success_missing_partitions")) else "ok",
                "sourceRevision": row.get("last_success_revision"),
                "payloadHash": row.get("last_success_payload_hash"),
                "knownFrom": last_known, "availableAt": last_known,
                "requiredPartitions": required,
                "availablePartitions": available,
                "missingPartitions": missing,
                "rowCount": row.get("row_count"),
                "disposition": "legacy_last_success",
                "attemptsDelta": 0,
            }
            event.update({key: counts.get(key) for key in counts})
            event["attemptKey"] = _archive_event_attempt_key(event)
            synthesized.append(event)
    if success:
        known = _canonical_iso(row.get("known_from")) or observed
        available_at = _canonical_iso(row.get("available_at")) or known
        event = {
            "kind": "success", "attemptKind": "success",
            "observedAt": observed, "status": status,
            "sourceRevision": row.get("source_revision"),
            "payloadHash": row.get("payload_hash"),
            "knownFrom": known, "availableAt": available_at,
            "requiredPartitions": required,
            "availablePartitions": available,
            "missingPartitions": missing,
            "rowCount": row.get("row_count"),
            "disposition": "legacy",
            "attemptsDelta": max(int(row.get("attempts") or 1), 1),
        }
        event.update({key: counts.get(key) for key in counts})
        event["attemptKey"] = _archive_event_attempt_key(event)
        synthesized.append(event)
    else:
        event = {
            "kind": "failure", "attemptKind": "failure",
            "observedAt": observed, "status": status or "failed",
            "error": row.get("error"), "errorCode": details.get("errorCode"),
            "attemptedRevision": row.get("source_revision"),
            "requiredPartitions": required,
            "availablePartitions": available,
            "missingPartitions": missing,
            "disposition": "legacy",
            "attemptsDelta": max(int(row.get("attempts") or 1), 1),
        }
        event["attemptKey"] = _archive_event_attempt_key(event)
        synthesized.append(event)
    return _archive_sorted_events(synthesized)


def _archive_event_matches_content(event, payload_hash, source_revision,
                                   content_key):
    if event.get("kind") not in (None, "success"):
        return False
    if event.get("status") not in {"ok", "partial"}:
        return False
    event_hash = event.get("payloadHash")
    event_revision = event.get("sourceRevision")
    if payload_hash is not None and event_hash is not None:
        same = event_hash == payload_hash
        if source_revision is not None and event_revision is not None:
            same = same and event_revision == source_revision
    elif source_revision is not None and event_revision is not None:
        same = event_revision == source_revision
    else:
        same = False
    if same:
        return True
    return bool(content_key and event.get("contentKey")
                and event.get("contentKey") == content_key)


def _archive_content_identity(events, payload_hash, source_revision,
                              content_key, fallback):
    """Return (payload_hash, source_revision, known_from, matched).

    The earliest accepted success event carrying the same logical content
    fixes the revision availability.  Exact payload-hash/source-revision
    matches and logical content-key matches (observation-timestamp-insensitive)
    are both honored.
    """
    matched = None
    known_from = None
    for event in _archive_sorted_events(events):
        if not _archive_event_matches_content(
                event, payload_hash, source_revision, content_key):
            continue
        if matched is None:
            matched = event
        known = (_canonical_iso(event.get("knownFrom"))
                 or event.get("observedAt"))
        if known and (known_from is None
                      or _timestamp(known) < _timestamp(known_from)):
            known_from = known
    if matched is None:
        return payload_hash, source_revision, fallback, None
    effective_hash = matched.get("payloadHash") or payload_hash
    effective_revision = (matched.get("sourceRevision")
                          or source_revision)
    return (effective_hash, effective_revision,
            known_from or fallback, matched)


def _archive_content_matches(events, payload_hash, source_revision,
                             content_key=None):
    return any(_archive_event_matches_content(
        event, payload_hash, source_revision, content_key)
        for event in events or ())


def _archive_merge_partition_availability(mapping, event, observed):
    required = _archive_partition_list(event.get("requiredPartitions"))
    available = _archive_partition_list(event.get("availablePartitions"))
    missing = _archive_partition_list(event.get("missingPartitions"))
    for name in _unique(required + available + missing):
        entry = mapping.setdefault(name, {
            "partition": name, "required": False, "available": False,
            "missing": False, "knownFrom": None,
            "lastObservedAt": None, "lastAvailableAt": None,
        })
        if name in required:
            entry["required"] = True
        entry["lastObservedAt"] = observed
        if name in available:
            entry["available"] = True
            entry["missing"] = False
            entry["lastAvailableAt"] = observed
            if entry.get("knownFrom") is None:
                entry["knownFrom"] = observed
        elif name in missing:
            entry["available"] = False
            entry["missing"] = True
    return mapping


def _archive_historical_entry(event):
    return {
        "observedAt": event.get("observedAt"),
        "status": event.get("status"),
        "sourceRevision": event.get("sourceRevision"),
        "payloadHash": event.get("payloadHash"),
        "contentKey": event.get("contentKey"),
        "knownFrom": event.get("knownFrom"),
        "availableAt": event.get("availableAt"),
        "gameIds": list(event.get("gameIds") or ()),
        "rowCount": event.get("rowCount"),
        "requiredPartitions": list(event.get("requiredPartitions") or ()),
        "availablePartitions": list(event.get("availablePartitions") or ()),
        "missingPartitions": list(event.get("missingPartitions") or ()),
        "disposition": event.get("disposition"),
        "attemptKey": event.get("attemptKey"),
    }


def _archive_rejected_entry(event):
    disposition = event.get("disposition")
    reason = (event.get("reason")
              or ARCHIVE_CONFLICT_REASONS.get(disposition,
                                              "observation_conflict"))
    return {
        "attemptKey": event.get("attemptKey"),
        "attemptKind": event.get("attemptKind") or event.get("kind"),
        "disposition": disposition or "reject_conflict",
        "reason": reason,
        "conflictReason": event.get("conflictReason") or reason,
        "stateConflict": bool(event.get("stateConflict", True)),
        "status": event.get("status"),
        "source": ARCHIVE_SOURCE,
        "sourceRevision": event.get("sourceRevision"),
        "payloadHash": event.get("payloadHash"),
        "attemptedRevision": event.get("attemptedRevision"),
        "observedAt": event.get("observedAt"),
        "knownFrom": event.get("knownFrom"),
        "availableAt": event.get("availableAt"),
        "requiredPartitions": list(event.get("requiredPartitions") or ()),
        "availablePartitions": list(event.get("availablePartitions") or ()),
        "missingPartitions": list(event.get("missingPartitions") or ()),
        "rowCount": event.get("rowCount"),
        "error": event.get("error"),
        "errorCode": event.get("errorCode"),
        "currentObservedAt": event.get("currentObservedAt"),
        "currentStatus": event.get("currentStatus"),
    }


def _archive_last_success_summary(event):
    if not event:
        return None
    return {
        "observedAt": event.get("observedAt"),
        "status": event.get("status"),
        "sourceRevision": event.get("sourceRevision"),
        "payloadHash": event.get("payloadHash"),
        "knownFrom": event.get("knownFrom"),
        "availableAt": event.get("availableAt"),
        "requiredPartitions": list(event.get("requiredPartitions") or ()),
        "availablePartitions": list(event.get("availablePartitions") or ()),
        "missingPartitions": list(event.get("missingPartitions") or ()),
        "rowCount": event.get("rowCount"),
        "games": event.get("games"),
        "teamRows": event.get("teamRows"),
        "completeGames": event.get("completeGames"),
        "incompleteGames": event.get("incompleteGames"),
        "incompleteReasons": event.get("incompleteReasons"),
        "optionalGaps": event.get("optionalGaps"),
        **{key: event.get(key) for key in ("expectedGames", "partitionSettled", "coverageComplete", "missingCoverageGames", "protectedCompleteGames", "blockedGames", "blockedGamesSkipped", "rejected") if key in event},
    }


def _archive_failure_summary(events, state):
    failures = [event for event in events
                if event.get("kind") in ARCHIVE_FAILED_EVENT_KINDS]
    if not failures:
        return None
    last = failures[-1]
    current_failure = state.get("current_failure_event") or {}
    same = bool(last.get("attemptKey")
                and last.get("attemptKey") == current_failure.get("attemptKey"))
    retry_pending = bool(state.get("status") == "failed" and same)
    return {
        "observedAt": last.get("observedAt"),
        "kind": last.get("kind"),
        "attemptKind": last.get("attemptKind") or last.get("kind"),
        "status": last.get("status"),
        "error": last.get("error"),
        "errorCode": last.get("errorCode"),
        "attemptedRevision": last.get("attemptedRevision"),
        "disposition": last.get("disposition"),
        "reason": last.get("reason"),
        "conflictReason": last.get("conflictReason"),
        "requiredPartitions": list(last.get("requiredPartitions") or ()),
        "availablePartitions": list(last.get("availablePartitions") or ()),
        "missingPartitions": list(last.get("missingPartitions") or ()),
        "superseded": not retry_pending,
        "current": retry_pending,
        "retryPending": retry_pending,
    }


def _archive_replay_events(events, *, as_of=None):
    cutoff = _canonical_iso(as_of) if as_of is not None else None
    cutoff_dt = _timestamp(cutoff) if cutoff is not None else None
    state = {
        "status": None, "observation_state": None,
        "source_revision": None, "payload_hash": None,
        "known_from": None, "available_at": None,
        "required_partitions": [], "available_partitions": [],
        "missing_partitions": [], "row_count": None, "error": None,
        "error_code": None,
        "last_success_revision": None, "last_success_payload_hash": None,
        "last_success_known_from": None, "last_success_at": None,
        "observed_at": None, "first_attempt_at": None,
        "last_attempt_at": None, "attempts": 0,
        "partition_availability": {},
        "counts": None, "last_failure_event": None,
        "current_failure_event": None, "last_success_event": None,
        "historical_imports": [], "rejections": [],
        "events_considered": 0,
    }
    for event in _archive_sorted_events(events):
        observed = event["observedAt"]
        if cutoff_dt is not None and _timestamp(observed) > cutoff_dt:
            break
        state["events_considered"] += 1
        kind = event.get("kind")
        if kind not in {"success", "failure", "rejected"}:
            kind = ("success" if event.get("status") in {"ok", "partial"}
                    else "failure")
        disposition = event.get("disposition")
        if kind == "success" and disposition in ARCHIVE_HISTORICAL_DISPOSITIONS:
            state["historical_imports"].append(_archive_historical_entry(event))
            continue
        if kind == "rejected":
            state["rejections"].append(event)
            state["last_failure_event"] = event
            continue
        try:
            delta = int(1 if event.get("attemptsDelta") is None
                        else event.get("attemptsDelta"))
        except (TypeError, ValueError):
            delta = 1
        delta = max(delta, 0)
        state["attempts"] += delta
        if delta > 0 or state["first_attempt_at"] is None:
            if state["first_attempt_at"] is None:
                state["first_attempt_at"] = observed
        state["last_attempt_at"] = observed
        if kind == "success":
            status = event.get("status")
            if status not in {"ok", "partial"}:
                status = "ok"
            source_revision = event.get("sourceRevision")
            payload_hash = event.get("payloadHash")
            known_from = _canonical_iso(event.get("knownFrom")) or observed
            available_at = (_canonical_iso(event.get("availableAt"))
                            or known_from)
            required = _archive_partition_list(
                event.get("requiredPartitions"))
            available = _archive_partition_list(
                event.get("availablePartitions"))
            missing = _archive_partition_list(
                event.get("missingPartitions"))
            state.update(
                status=status, observation_state="available",
                source_revision=source_revision, payload_hash=payload_hash,
                known_from=known_from, available_at=available_at,
                required_partitions=required,
                available_partitions=available,
                missing_partitions=missing,
                row_count=event.get("rowCount"), error=None, error_code=None,
                observed_at=observed,
                last_success_revision=source_revision,
                last_success_payload_hash=payload_hash,
                last_success_known_from=known_from,
                last_success_at=observed,
                counts={
                    "games": event.get("games"),
                    "teamRows": event.get("teamRows"),
                    "completeGames": event.get("completeGames"),
                    "incompleteGames": event.get("incompleteGames"),
                    "incompleteReasons": event.get("incompleteReasons"),
                    "optionalGaps": event.get("optionalGaps"),
        **{key: event.get(key) for key in ("expectedGames", "partitionSettled", "coverageComplete", "missingCoverageGames", "protectedCompleteGames", "blockedGames", "blockedGamesSkipped", "rejected") if key in event},
                })
            _archive_merge_partition_availability(
                state["partition_availability"], event, observed)
            state["last_success_event"] = event
        else:
            state["status"] = "failed"
            state["observation_state"] = "failed"
            state["error"] = event.get("error")
            state["error_code"] = event.get("errorCode")
            state["observed_at"] = observed
            state["last_failure_event"] = event
            state["current_failure_event"] = event
            if state["last_success_at"] is None \
                    and state["last_success_revision"] is None \
                    and state["payload_hash"] is None:
                state["source_revision"] = event.get("attemptedRevision")
                state["payload_hash"] = None
                state["known_from"] = None
                state["available_at"] = None
                state["required_partitions"] = _archive_partition_list(
                    event.get("requiredPartitions"))
                state["available_partitions"] = _archive_partition_list(
                    event.get("availablePartitions"))
                state["missing_partitions"] = _archive_partition_list(
                    event.get("missingPartitions"))
                state["row_count"] = None
                state["counts"] = None
    return state


def _archive_details_from_projection(existing_details, events, projection):
    details = dict(existing_details or {})
    for key in ("games", "teamRows", "completeGames", "incompleteGames",
                "incompleteReasons", "optionalGaps", "historyVersion",
                "history", "partitionAvailability", "historicalImports",
                "lastFailedAttempt", "lastSuccess", "rejectedAttempts",
                "errorCode", "error"):
        details.pop(key, None)
    details["historyVersion"] = ARCHIVE_HISTORY_VERSION
    counts = projection.get("counts") or {}
    for key in ("games", "teamRows", "completeGames", "incompleteGames",
                "incompleteReasons", "optionalGaps",
                "expectedGames", "partitionSettled", "coverageComplete", "missingCoverageGames", "protectedCompleteGames", "blockedGames", "blockedGamesSkipped", "rejected"):
        if counts.get(key) is not None:
            details[key] = counts[key]
    details["history"] = list(events)
    availability = projection.get("partition_availability") or {}
    details["partitionAvailability"] = {
        str(name): dict(entry)
        for name, entry in sorted(availability.items())
    }
    historical = list(projection.get("historical_imports") or ())
    if historical:
        details["historicalImports"] = historical
    rejected = [_archive_rejected_entry(event) for event in events
                if event.get("kind") == "rejected"]
    if rejected:
        details["rejectedAttempts"] = rejected
    failure = _archive_failure_summary(events, projection)
    if failure:
        details["lastFailedAttempt"] = failure
    last_success = projection.get("last_success_event")
    if last_success:
        details["lastSuccess"] = _archive_last_success_summary(last_success)
    if projection.get("status") == "failed":
        details["errorCode"] = projection.get("error_code")
        details["error"] = projection.get("error")
    return details


def _max_canonical_iso(*values):
    best = None
    best_dt = None
    for value in values:
        iso = _canonical_iso(value)
        if iso is None:
            continue
        parsed = _timestamp(iso)
        if best_dt is None or parsed > best_dt:
            best, best_dt = iso, parsed
    return best


def _min_canonical_iso(*values):
    best = None
    best_dt = None
    for value in values:
        iso = _canonical_iso(value)
        if iso is None:
            continue
        parsed = _timestamp(iso)
        if best_dt is None or parsed < best_dt:
            best, best_dt = iso, parsed
    return best


def _write_archive_observation_row(db, existing, projection, events, details,
                                   now_iso, season):
    existing = existing or {}
    status = projection.get("status") or "failed"
    observation = _observation_row(
        unit_id=f"archive:{season}", game=None, season=str(season),
        kind="archive", source=ARCHIVE_SOURCE, status=status,
        observation_state=(projection.get("observation_state")
                           or ("available" if status in {"ok", "partial"}
                               else "failed")),
        source_revision=projection.get("source_revision"),
        payload_hash=projection.get("payload_hash"),
        observed_at=(projection.get("observed_at")
                     or existing.get("observed_at") or now_iso),
        known_from=projection.get("known_from"),
        available_at=projection.get("available_at"),
        required_partitions=_dumps(
            list(projection.get("required_partitions") or ())),
        available_partitions=_dumps(
            list(projection.get("available_partitions") or ())),
        missing_partitions=_dumps(
            list(projection.get("missing_partitions") or ())),
        row_count=projection.get("row_count"),
        attempts=int(projection.get("attempts") or 0),
        error=projection.get("error"),
        details=_dumps(details),
        last_success_revision=projection.get("last_success_revision"),
        last_success_payload_hash=projection.get("last_success_payload_hash"),
        last_success_known_from=projection.get("last_success_known_from"),
        last_success_at=projection.get("last_success_at"),
        first_attempt_at=(_min_canonical_iso(
            existing.get("first_attempt_at") if existing else None,
            projection.get("first_attempt_at")) or now_iso),
        last_attempt_at=(projection.get("last_attempt_at")
                         or existing.get("last_attempt_at") or now_iso),
        updated_at=_max_canonical_iso(
            existing.get("updated_at"), now_iso) if existing else now_iso,
    )
    _replace_row(db, "final_source_observations", observation)
    return observation


def _archive_current_instant(existing_row, events):
    latest = None
    latest_dt = None
    for event in _archive_sorted_events(events):
        kind = event.get("kind")
        if kind not in {"success", "failure"}:
            continue
        if kind == "success" \
                and event.get("disposition") in ARCHIVE_HISTORICAL_DISPOSITIONS:
            continue
        observed = event.get("observedAt")
        if observed is None:
            continue
        parsed = _timestamp(observed)
        if latest_dt is None or parsed > latest_dt:
            latest, latest_dt = observed, parsed
    if latest is not None:
        return latest
    return _canonical_iso(existing_row.get("observed_at")) if existing_row else None


def _archive_known_game_ids(db, events, season):
    known = set()
    for event in events or ():
        if event.get("kind") not in (None, "success"):
            continue
        if event.get("status") not in {"ok", "partial"}:
            continue
        if event.get("disposition") in ARCHIVE_HISTORICAL_DISPOSITIONS:
            continue
        for game in event.get("gameIds") or ():
            known.add(str(game))
    try:
        rows = db.execute(
            "SELECT game FROM final_game_coverage WHERE final_source=? "
            "AND season=?", (FINAL_SOURCE_ARCHIVE, str(season))).fetchall()
    except sqlite3.Error:
        rows = []
    for row in rows:
        if row and row[0] is not None:
            known.add(str(row[0]))
    return known


def _archive_success_event(*, observed_at, status, source_revision,
                           payload_hash, known_from, available_at, required,
                           available, missing, row_count, game_ids, counts,
                           disposition, attempts_delta, content_key=None):
    event = {
        "kind": "success", "attemptKind": "success",
        "observedAt": observed_at, "status": status,
        "sourceRevision": source_revision, "payloadHash": payload_hash,
        "contentKey": content_key,
        "knownFrom": known_from, "availableAt": available_at,
        "requiredPartitions": list(required),
        "availablePartitions": list(available),
        "missingPartitions": list(missing),
        "rowCount": row_count,
        "gameIds": list(game_ids or ()),
        "games": (counts or {}).get("games"),
        "teamRows": (counts or {}).get("teamRows"),
        "completeGames": (counts or {}).get("completeGames"),
        "incompleteGames": (counts or {}).get("incompleteGames"),
        "incompleteReasons": (counts or {}).get("incompleteReasons"),
        "optionalGaps": (counts or {}).get("optionalGaps"),
        **{key: (counts or {}).get(key) for key in ("expectedGames", "partitionSettled", "coverageComplete", "missingCoverageGames", "protectedCompleteGames", "blockedGames", "blockedGamesSkipped", "rejected") if key in (counts or {})},
        "disposition": disposition,
        "attemptsDelta": attempts_delta,
    }
    event["attemptKey"] = _archive_event_attempt_key(event)
    return event


def _archive_failure_event(*, observed_at, error, error_code,
                           attempted_revision, required, available, missing,
                           disposition, attempts_delta):
    event = {
        "kind": "failure", "attemptKind": "failure",
        "observedAt": observed_at, "status": "failed",
        "error": error, "errorCode": error_code,
        "attemptedRevision": attempted_revision,
        "requiredPartitions": list(required),
        "availablePartitions": list(available),
        "missingPartitions": list(missing),
        "disposition": disposition,
        "attemptsDelta": attempts_delta,
    }
    event["attemptKey"] = _archive_event_attempt_key(event)
    return event


def _archive_rejected_event(*, attempt_kind, observed_at, status,
                            source_revision=None, payload_hash=None,
                            attempted_revision=None, known_from=None,
                            available_at=None, required=(), available=(),
                            missing=(), row_count=None, error=None,
                            error_code=None, disposition,
                            conflict_reason=None, current_observed_at=None,
                            current_status=None):
    reason = ARCHIVE_CONFLICT_REASONS.get(disposition,
                                          "observation_conflict")
    event = {
        "kind": "rejected", "attemptKind": attempt_kind,
        "observedAt": observed_at, "status": status,
        "sourceRevision": source_revision, "payloadHash": payload_hash,
        "attemptedRevision": attempted_revision,
        "knownFrom": known_from, "availableAt": available_at,
        "requiredPartitions": list(required),
        "availablePartitions": list(available),
        "missingPartitions": list(missing),
        "rowCount": row_count, "error": error, "errorCode": error_code,
        "disposition": disposition, "reason": reason,
        "conflictReason": conflict_reason or reason,
        "currentObservedAt": current_observed_at,
        "currentStatus": current_status,
        "attemptsDelta": 0,
    }
    event["attemptKey"] = _archive_event_attempt_key(event)
    return event


def _archive_append_event(db, existing_row, events, event, now_iso, season):
    existing_row = existing_row or {}
    attempt_key = event.get("attemptKey")
    if attempt_key and any(item.get("attemptKey") == attempt_key
                           for item in events or ()):
        projection = _archive_replay_events(events)
        return existing_row, False, projection, _archive_sorted_events(events)
    new_events = _archive_sorted_events(list(events or ()) + [event])
    projection = _archive_replay_events(new_events)
    details = _archive_details_from_projection(
        _json_dict(existing_row.get("details")), new_events, projection)
    row = _write_archive_observation_row(
        db, existing_row, projection, new_events, details, now_iso, season)
    return row, True, projection, new_events


def _archive_record_coverage_games(db, *, season, now_iso, grouped,
                                   team_by_game, team_rows, payload_hash,
                                   source_revision, blocked_set=()):
    now_dt = _timestamp(now_iso)
    cutoff_date = now_dt.astimezone(sources.ET).date().isoformat()
    schedule_games = {}
    try:
        # Archive partitions use the season end year (2027 = 2026-27), while
        # schedule revisions normally use the season start year (2026).
        # Prefer the start-year mapping and fall back to the supplied label for
        # older fixtures.  Do not let a current-season schedule label an
        # earlier archive season: NBA regular-season game ids encode the season
        # end year in the 002YY prefix.
        candidate_schedule_seasons = []
        try:
            candidate_schedule_seasons.append(str(int(season) - 1))
        except (TypeError, ValueError):
            pass
        candidate_schedule_seasons.append(str(season))
        archive_prefix = None
        try:
            archive_prefix = f"002{(int(season) - 1) % 100:02d}"
        except (TypeError, ValueError):
            archive_prefix = None
        raw_schedule_games = []
        for schedule_season in dict.fromkeys(candidate_schedule_seasons):
            raw_schedule_games = _schedule_games_from_db(
                db, season=schedule_season, cutoff=now_iso) or []
            if raw_schedule_games:
                break
        for raw in raw_schedule_games:
            try:
                normalized = normalize_schedule_game(raw)
            except (TypeError, ValueError):
                continue
            if isinstance(normalized.get("season"), str) and normalized.get("season"):
                if str(normalized["season"]) not in set(candidate_schedule_seasons):
                    continue
            game_id = str(normalized["id"])
            if (archive_prefix is not None and game_id.startswith("002")
                    and len(game_id) >= 5 and not game_id.startswith(archive_prefix)):
                continue
            schedule_games[game_id] = normalized
    except Exception:
        schedule_games = {}
    expected_ids = set(grouped)
    for game_id, entries in team_by_game.items():
        if entries:
            expected_ids.add(str(game_id))
    for game_id, game in schedule_games.items():
        if _schedule_game_before_archive_cutoff(game, now_dt, cutoff_date):
            expected_ids.add(str(game_id))
    complete_games = 0
    incomplete_games = 0
    incomplete_reasons = defaultdict(int)
    optional_gap_counts = defaultdict(int)
    missing_coverage_games = []
    protected_complete_games = []
    any_state_changed = False
    expected_ids.update(blocked_set)
    skipped_blocked = 0
    for game_id in sorted(expected_ids):
        if game_id in blocked_set:
            skipped_blocked += 1
            incomplete_games += 1
            incomplete_reasons["archive_conflicting_source_rows"] += 1
            continue
        game_incoming = grouped.get(game_id, [])
        team_entries = team_by_game.get(game_id, ())
        current_rows, known_map = _load_game_rows(db, game_id)
        if not current_rows and game_incoming:
            for row in game_incoming:
                player = str(row["player"])
                current_rows[player] = copy.deepcopy(row)
                known_map[player] = now_iso
        existing_cov = load_coverage(db, game_id)
        existing_backlog = load_backlog(db, game_id)
        prior_players = _current_player_coverage_rows(db, game_id)
        required_extra = {str(player) for player in prior_players}
        if existing_cov:
            required_extra.update(str(item) for item in _json_list(
                existing_cov.get("required_players")))
        game_schedule = schedule_games.get(game_id)
        expected_teams, identity_verified = _verified_archive_teams(
            existing_cov, team_entries, game_schedule)
        derived_teams = set()
        for row in current_rows.values():
            if not isinstance(row, dict):
                continue
            for key in ("team", "opponent"):
                value = row.get(key)
                if value not in (None, ""):
                    derived_teams.add(str(value))
        for row in team_entries:
            if not isinstance(row, dict):
                continue
            for key in ("team", "opponent"):
                value = row.get(key)
                if value not in (None, ""):
                    derived_teams.add(str(value))
        if existing_cov:
            for key in ("home_team", "away_team"):
                value = existing_cov.get(key)
                if value not in (None, ""):
                    derived_teams.add(str(value))
        if not expected_teams:
            ordered_derived = sorted(derived_teams)
            if len(ordered_derived) >= 2:
                expected_teams = ordered_derived
        if (existing_cov and existing_cov.get("verified_final") == 1
                and existing_cov.get("coverage_status") == COVERAGE_COMPLETE
                and not int(existing_cov.get("stale") or 0)
                and not current_rows):
            protected_complete_games.append(game_id)
            complete_games += 1
            continue
        date_value = None
        for row in current_rows.values():
            if row.get("date"):
                date_value = _date_text(row["date"]) or str(row["date"])[:10]
                break
        if date_value is None:
            for row in team_entries:
                if row.get("date"):
                    date_value = _date_text(row["date"]) or str(row["date"])[:10]
                    break
        if date_value is None and game_schedule and game_schedule.get("date"):
            date_value = game_schedule.get("date")
        if not current_rows:
            teams_for_row = expected_teams
            home = teams_for_row[0] if len(teams_for_row) >= 1 else None
            away = teams_for_row[1] if len(teams_for_row) >= 2 else None
            teams_inferred = 0 if identity_verified else (
                1 if len(teams_for_row) >= 2 else 0)
            duration = _duration_from_rows({})
            reasons = ["missing_player_coverage"]
            evidence = {
                "teams": teams_for_row,
                "duration": duration,
                "participation": {
                    "policyVersion": PARTICIPATION_POLICY_VERSION,
                    "duration": duration,
                    "status": "missing_player_coverage",
                    "identityVerified": bool(identity_verified),
                    "expectedTeams": list(teams_for_row),
                    "observedTeams": sorted(derived_teams),
                    "rejectedPlayers": [],
                    "issues": ["missing_player_coverage"],
                    "teams": {},
                },
                "starter": {
                    "policyVersion": PARTICIPATION_POLICY_VERSION,
                    "status": STARTER_STATUS_MISSING,
                    "expectedStarters": NBA_STARTERS_PER_TEAM,
                    "conflict": False,
                    "conflictTeams": [], "malformedTeams": [],
                    "fallbackTeams": [], "currentSourceComplete": False,
                    "teams": {},
                },
                "missingPlayerCoverage": True,
                "missingPlayerCoverageGame": game_id,
            }
            schedule = game_schedule if isinstance(game_schedule, dict) else {}
            missing_schedule_state = schedule.get("state")
            if missing_schedule_state in {
                    None, COVERAGE_POSTPONED, COVERAGE_CANCELLED}:
                missing_schedule_state = (
                    existing_cov.get("schedule_state")
                    if existing_cov and existing_cov.get("schedule_state")
                    not in {None, COVERAGE_POSTPONED, COVERAGE_CANCELLED}
                    else "final")
            row = _coverage_from_existing(existing_cov)
            row.update(
                game=game_id,
                season=(str(season) if season is not None
                        else (existing_cov.get("season")
                              if existing_cov else None)),
                date=(schedule.get("date")
                      or (existing_cov.get("date") if existing_cov
                          and existing_cov.get("date") else date_value)),
                tipoff=(schedule.get("tipoff")
                        or (existing_cov.get("tipoff") if existing_cov else None)),
                week=(schedule.get("week")
                      if schedule.get("week") is not None
                      else (existing_cov.get("week") if existing_cov else None)),
                home_team=home, away_team=away,
                teams_inferred=teams_inferred,
                scheduled_status=(
                    int(schedule.get("status"))
                    if schedule.get("status") is not None
                    else (int(existing_cov.get("scheduled_status") or 0)
                          if existing_cov else (3 if game_schedule else 0))),
                schedule_state=missing_schedule_state,
                schedule_status_text=(
                    schedule.get("status_text")
                    if schedule.get("status_text") is not None
                    else (existing_cov.get("schedule_status_text")
                          if existing_cov else None)),
                schedule_revision_id=(existing_cov.get("schedule_revision_id")
                                      if existing_cov else None),
                schedule_source=(existing_cov.get("schedule_source")
                                 if existing_cov else None),
                schedule_known_from=(existing_cov.get("schedule_known_from")
                                     if existing_cov else None),
                finalized=1, final_status="verified_final",
                verified_final=1, box_complete=0, dnp_status_complete=0,
                player_coverage_complete=0,
                coverage_status=COVERAGE_INCOMPLETE, stale=0,
                stale_reason=None,
                required_players="[]", available_players="[]",
                missing_players="[]",
                unresolved_reasons=_dumps(reasons),
                final_source=FINAL_SOURCE_ARCHIVE,
                final_revision=source_revision,
                final_known_from=now_iso, final_observed_at=now_iso,
                final_payload_hash=payload_hash,
                period_status="missing", closing_status="missing",
                discipline_status="missing", team_evidence_status="missing",
                optional_gaps=_dumps(["participation:missing_player_coverage"]),
                evidence_summary=_dumps(evidence),
                attempts=(int(existing_cov.get("attempts") or 0) + 1
                          if existing_cov else 1),
                last_attempt_at=now_iso, last_success_at=now_iso,
                last_error=None,
                first_observed_at=(existing_cov.get("first_observed_at")
                                   if existing_cov else now_iso) or now_iso,
                updated_at=now_iso)
            sync = _sync_coverage_state(
                db, game_id, row, player_items=[],
                now_iso=now_iso, source=FINAL_SOURCE_ARCHIVE,
                source_revision=source_revision, payload_hash=payload_hash,
                change_reason="archive_missing_player_coverage",
                player_row_manifest={}, existing_cov=existing_cov,
                existing_players=prior_players, update_players=True,
                change_details={"season": str(season),
                                "incompleteReasons": reasons})
            if sync.get("stateChanged"):
                any_state_changed = True
            row = sync["row"]
            _replace_row(db, "final_game_coverage", row)
            _replace_player_coverage(db, game_id, sync["players"],
                                     observed_at=now_iso)
            incomplete_games += 1
            missing_coverage_games.append(game_id)
            incomplete_reasons["missing_player_coverage"] += 1
            pseudo_game = {
                "id": game_id, "date": row.get("date"),
                "state": "final", "home_team": home, "away_team": away,
            }
            _write_backlog(
                db, {**pseudo_game, "season": row.get("season")}, row,
                state=BACKLOG_PENDING, reasons=reasons,
                reason="missing_player_coverage",
                priority=(existing_backlog.get("priority")
                          if existing_backlog else 180),
                priority_class=(existing_backlog.get("priority_class")
                                if existing_backlog else "coverage_gap"),
                now_iso=now_iso, existing=existing_backlog,
                required_players=[], available_players=[])
            for gap in ["participation:missing_player_coverage"]:
                optional_gap_counts[gap] += 1
            continue
        row_list = []
        for player in sorted(current_rows):
            row_copy = copy.deepcopy(current_rows[player])
            row_copy.setdefault("player", player)
            row_copy.setdefault("game", game_id)
            row_list.append(row_copy)
        team_scope = expected_teams if len(expected_teams) == 2 else None
        gated_list, starter_summary = apply_starter_evidence_policy(
            row_list, team_scope, source=FINAL_SOURCE_ARCHIVE)
        gated_rows = {str(row.get("player")): row for row in gated_list}
        known_map = {player: known_map.get(player, now_iso)
                     for player in gated_rows}
        pseudo_game = {
            "id": game_id,
            "date": (existing_cov.get("date")
                     if existing_cov and existing_cov.get("date")
                     else date_value),
            "state": "final",
            "home_team": (expected_teams[0]
                          if len(expected_teams) >= 2 else None),
            "away_team": (expected_teams[1]
                          if len(expected_teams) >= 2 else None),
        }
        team_evidence = _team_evidence_for(db, game_id)
        evaluation = evaluate_game(
            pseudo_game, gated_rows, known_map,
            existing_coverage=existing_cov, prior_players=prior_players,
            required_players_extra=required_extra,
            expected_teams=expected_teams or None,
            team_evidence_teams=team_evidence,
            include_missing_reasons=True,
            verified_team_identity=identity_verified)
        evaluation["starter_evidence"] = starter_summary
        evaluation["evidence_summary"]["starter"] = starter_summary
        evaluation["evidence_summary"]["optional"]["starter"] = (
            starter_summary["status"])
        rows_complete = bool(evaluation["box_complete"]
                             and evaluation["dnp_status_complete"])
        if (existing_cov and existing_cov.get("verified_final") == 1
                and existing_cov.get("coverage_status") == COVERAGE_COMPLETE
                and not int(existing_cov.get("stale") or 0)
                and not rows_complete):
            # Protect a previously certified complete final from a weaker
            # archive observation; keep its coverage/player state intact.
            protected_complete_games.append(game_id)
            complete_games += 1
            continue
        coverage_status = (COVERAGE_COMPLETE if rows_complete
                           else COVERAGE_INCOMPLETE)
        reasons = [] if rows_complete else (evaluation["reasons"]
                                            or ["coverage_incomplete"])
        row = _coverage_from_existing(existing_cov)
        if (existing_cov and existing_cov.get("home_team")
                and existing_cov.get("away_team")):
            teams_inferred = int(existing_cov.get("teams_inferred") or 0)
        elif identity_verified:
            teams_inferred = 0
        else:
            teams_inferred = 1 if len(expected_teams) >= 2 else 0
        schedule = game_schedule if isinstance(game_schedule, dict) else {}
        schedule_state = schedule.get("state")
        if schedule_state in {None, COVERAGE_POSTPONED, COVERAGE_CANCELLED}:
            schedule_state = (existing_cov.get("schedule_state")
                              if existing_cov and existing_cov.get("schedule_state")
                              not in {None, COVERAGE_POSTPONED, COVERAGE_CANCELLED}
                              else "final")
        row.update(
            game=game_id,
            season=(str(season) if season is not None
                    else (existing_cov.get("season") if existing_cov else None)),
            date=(schedule.get("date")
                  or (existing_cov.get("date")
                      if existing_cov and existing_cov.get("date")
                      else date_value)),
            tipoff=(schedule.get("tipoff")
                    or (existing_cov.get("tipoff") if existing_cov else None)),
            week=(schedule.get("week")
                  if schedule.get("week") is not None
                  else (existing_cov.get("week") if existing_cov else None)),
            home_team=(expected_teams[0] if len(expected_teams) >= 1 else None),
            away_team=(expected_teams[1] if len(expected_teams) >= 2 else None),
            teams_inferred=teams_inferred,
            scheduled_status=(
                int(schedule.get("status"))
                if schedule.get("status") is not None
                else (int(existing_cov.get("scheduled_status") or 0)
                      if existing_cov else 0)),
            schedule_state=schedule_state,
            schedule_status_text=(
                schedule.get("status_text")
                if schedule.get("status_text") is not None
                else (existing_cov.get("schedule_status_text")
                      if existing_cov else None)),
            schedule_revision_id=(existing_cov.get("schedule_revision_id")
                                  if existing_cov else None),
            schedule_source=(existing_cov.get("schedule_source")
                             if existing_cov else None),
            schedule_known_from=(existing_cov.get("schedule_known_from")
                                 if existing_cov else None),
            finalized=1, final_status="verified_final", verified_final=1,
            box_complete=int(evaluation["box_complete"]),
            dnp_status_complete=int(evaluation["dnp_status_complete"]),
            player_coverage_complete=int(evaluation["player_coverage_complete"]),
            coverage_status=coverage_status, stale=0, stale_reason=None,
            required_players=_dumps(evaluation["required_players"]),
            available_players=_dumps(evaluation["available_players"]),
            missing_players=_dumps(evaluation["missing_players"]),
            unresolved_reasons=_dumps(reasons),
            final_source=FINAL_SOURCE_ARCHIVE, final_revision=source_revision,
            final_known_from=now_iso, final_observed_at=now_iso,
            final_payload_hash=payload_hash,
            period_status=evaluation["period_status"],
            closing_status=evaluation["closing_status"],
            discipline_status=evaluation["discipline_status"],
            team_evidence_status=evaluation["team_evidence_status"],
            optional_gaps=_dumps(evaluation["optional_gaps"]),
            evidence_summary=_dumps(evaluation["evidence_summary"]),
            attempts=(int(existing_cov.get("attempts") or 0) + 1
                      if existing_cov else 1),
            last_attempt_at=now_iso, last_success_at=now_iso, last_error=None,
            first_observed_at=(existing_cov.get("first_observed_at")
                               if existing_cov else now_iso) or now_iso,
            updated_at=now_iso)
        sync = _sync_coverage_state(
            db, game_id, row, player_items=evaluation["players"],
            now_iso=now_iso, source=FINAL_SOURCE_ARCHIVE,
            source_revision=source_revision, payload_hash=payload_hash,
            change_reason="archive_import",
            player_row_manifest={
                player: _row_manifest_hash(body)
                for player, body in gated_rows.items()},
            existing_cov=existing_cov, existing_players=prior_players,
            update_players=True,
            change_details={"season": str(season),
                            "incompleteReasons": reasons})
        if sync.get("stateChanged"):
            any_state_changed = True
        row = sync["row"]
        _replace_row(db, "final_game_coverage", row)
        _replace_player_coverage(db, game_id, sync["players"],
                                 observed_at=now_iso)
        if coverage_status == COVERAGE_COMPLETE:
            complete_games += 1
            _write_backlog(
                db, {**pseudo_game, "season": row.get("season")}, row,
                state=BACKLOG_RESOLVED, reasons=[], reason="complete",
                priority=(existing_backlog.get("priority")
                          if existing_backlog else 50),
                priority_class=(existing_backlog.get("priority_class")
                                if existing_backlog else "recheck"),
                now_iso=now_iso, existing=existing_backlog,
                required_players=evaluation["required_players"],
                available_players=evaluation["available_players"])
        else:
            incomplete_games += 1
            for reason in reasons:
                incomplete_reasons[reason.split(":", 1)[0]] += 1
            _write_backlog(
                db, {**pseudo_game, "season": row.get("season")}, row,
                state=BACKLOG_PENDING, reasons=reasons,
                reason=(reasons[0] if reasons else coverage_status),
                priority=(existing_backlog.get("priority")
                          if existing_backlog and existing_backlog.get("state")
                          == BACKLOG_PENDING else 180),
                priority_class=(existing_backlog.get("priority_class")
                                if existing_backlog and existing_backlog.get("state")
                                == BACKLOG_PENDING else "coverage_gap"),
                now_iso=now_iso, existing=existing_backlog,
                required_players=evaluation["required_players"],
                available_players=evaluation["available_players"])
        for gap in evaluation["optional_gaps"]:
            optional_gap_counts[gap] += 1
    return {
        "games": len(grouped), "teamRows": len(team_rows or ()),
        "completeGames": complete_games, "incompleteGames": incomplete_games,
        "expectedGames": len(expected_ids),
        "coverageComplete": bool(expected_ids and not incomplete_games
                                 and not missing_coverage_games
                                 and complete_games == len(expected_ids)),
        "missingCoverageGames": sorted(missing_coverage_games),
        "protectedCompleteGames": sorted(protected_complete_games),
        "incompleteReasons": dict(sorted(incomplete_reasons.items())),
        "optionalGaps": dict(sorted(optional_gap_counts.items())),
        "blockedGamesSkipped": skipped_blocked,
    }


def _archive_record_rejected_success_conflict(db, *, season, events,
                                              existing_row, now_iso,
                                              payload_hash, source_revision,
                                              incoming_status, incoming_required,
                                              incoming_available,
                                              incoming_missing, row_count,
                                              incoming_game_ids,
                                              current_state, conflict_code,
                                              disposition):
    reason = ARCHIVE_CONFLICT_REASONS.get(disposition, "observation_conflict")
    conflict_reason = (f"final_coverage_{conflict_code}"
                       if conflict_code in {"out_of_order_observation",
                                           "same_timestamp_conflict"}
                       else "archive_observation_out_of_order")
    if conflict_code == "out_of_order_observation":
        conflict_reason = "final_coverage_out_of_order_observation"
    elif conflict_code == "same_timestamp_conflict":
        conflict_reason = "final_coverage_same_timestamp_conflict"
    event = _archive_rejected_event(
        attempt_kind="success", observed_at=now_iso,
        status=incoming_status, source_revision=source_revision,
        payload_hash=payload_hash, known_from=None, available_at=None,
        required=incoming_required, available=incoming_available,
        missing=incoming_missing, row_count=row_count,
        disposition=disposition, conflict_reason=conflict_reason,
        current_observed_at=(current_state.get("observed_at")
                             or existing_row.get("observed_at")),
        current_status=current_state.get("status"))
    row, appended, projection, new_events = _archive_append_event(
        db, existing_row, events, event, now_iso, season)
    return event


def record_archive_success(db, *, season, rows, team_rows, closing_evidence,
                           now, available_partitions, required_partitions,
                           missing_partitions, diagnostics=None):
    """Record archive coverage, per-game completeness and source metadata.

    Source-revision availability is bound to the first observation of the
    accepted content (payload hash + source revision).  Reordered or
    identical content keeps its first availability; changed content receives
    the new observation instant.  Older attempts are classified against the
    current observation: disjoint historical games follow the existing
    historical-import policy with a separately recorded disposition, while
    overlapping or same-instant conflicting content is rejected explicitly
    without partial coverage updates.
    """
    migrate(db)
    now_iso = _now_pair(now)[1]
    unit_id = f"archive:{season}"
    existing_observation = load_observation(db, unit_id) or {}
    existing_events = _archive_events_from_row(existing_observation)
    raw_payload_hash, raw_source_revision = archive_source_revision(
        season, rows, team_rows, closing_evidence)
    content_key = _archive_content_key(
        season, rows, team_rows, closing_evidence)
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row["game"])].append(row)
    team_by_game = defaultdict(list)
    for row in team_rows or ():
        team_by_game[str(row.get("game"))].append(row)
    rejected = list((diagnostics or {}).get("rejected") or ())
    blocked_set = {str(game) for game in (diagnostics or {}).get("blockedGames", ())}
    incoming_game_ids = sorted(set(grouped) | set(team_by_game) | blocked_set)
    incoming_required = _archive_partition_list(required_partitions)
    incoming_available = _archive_partition_list(available_partitions)
    incoming_missing = _archive_partition_list(missing_partitions)
    missing_required = list(incoming_missing)
    if not team_rows and "team_game_logs" not in missing_required:
        missing_required.append("team_game_logs")
    incoming_status = "partial" if missing_required or rejected or blocked_set else "ok"
    incoming_instant = _canonical_iso(now_iso)
    current_state = _archive_replay_events(existing_events)
    current_instant = _archive_current_instant(
        existing_observation, existing_events)
    has_existing = bool(existing_observation) or bool(existing_events)
    same_content = _archive_content_matches(
        existing_events, raw_payload_hash, raw_source_revision, content_key)
    payload_hash, source_revision, content_known_from, _matched = (
        _archive_content_identity(
            existing_events, raw_payload_hash, raw_source_revision,
            content_key, None))
    current_status = current_state.get("status")
    failure_result_base = {
        "sourceRevision": source_revision,
        "payloadHash": payload_hash,
        "observationStatus": incoming_status,
        "missingPartitions": missing_required,
        "availablePartitions": sorted(
            str(item) for item in (available_partitions or ())),
        "historical": False,
        "rejected": False,
        "idempotent": False,
    }
    if has_existing and incoming_instant is not None \
            and current_instant is not None:
        incoming_dt = _timestamp(incoming_instant)
        current_dt = _timestamp(current_instant)
        if incoming_dt < current_dt:
            if same_content:
                known_from = (content_known_from
                              or current_state.get("known_from")
                              or incoming_instant)
                event = _archive_success_event(
                    observed_at=incoming_instant, status=incoming_status,
                    source_revision=source_revision, payload_hash=payload_hash,
                    known_from=known_from, available_at=known_from,
                    required=incoming_required, available=incoming_available,
                    missing=missing_required, row_count=len(rows),
                    game_ids=incoming_game_ids, counts={},
                    disposition="historical_noop", attempts_delta=0,
                    content_key=content_key)
                row, appended, projection, _ = _archive_append_event(
                    db, existing_observation, existing_events, event,
                    now_iso, season)
                return {**failure_result_base,
                        "completeGames": 0, "incompleteGames": 0,
                        "observation": row,
                        "disposition": "historical_noop",
                        "historical": True, "idempotent": not appended,
                        "knownFrom": known_from, "availableAt": known_from,
                        "currentSourceRevision": projection.get(
                            "source_revision"),
                        "currentPayloadHash": projection.get("payload_hash"),
                        "currentObservedAt": projection.get("observed_at")}
            known_games = _archive_known_game_ids(
                db, existing_events, season)
            if incoming_game_ids and known_games \
                    and set(incoming_game_ids).isdisjoint(known_games):
                tentative = _archive_success_event(
                    observed_at=incoming_instant, status=incoming_status,
                    source_revision=source_revision, payload_hash=payload_hash,
                    known_from=incoming_instant, available_at=incoming_instant,
                    required=incoming_required, available=incoming_available,
                    missing=missing_required, row_count=len(rows),
                    game_ids=incoming_game_ids, counts={},
                    disposition="historical_disjoint_accepted",
                    attempts_delta=0, content_key=content_key)
                if any(item.get("attemptKey") == tentative["attemptKey"]
                       for item in existing_events):
                    row = existing_observation
                    projection = current_state
                    counts = current_state.get("counts") or {}
                else:
                    counts = _archive_record_coverage_games(
                        db, season=season, now_iso=now_iso,
                        grouped=grouped, team_by_game=team_by_game,
                        team_rows=team_rows, payload_hash=payload_hash,
                        source_revision=source_revision, blocked_set=blocked_set)
                    event = _archive_success_event(
                        observed_at=incoming_instant, status=incoming_status,
                        source_revision=source_revision,
                        payload_hash=payload_hash,
                        known_from=incoming_instant,
                        available_at=incoming_instant,
                        required=incoming_required,
                        available=incoming_available,
                        missing=missing_required, row_count=len(rows),
                        game_ids=incoming_game_ids, counts=counts,
                        disposition="historical_disjoint_accepted",
                        attempts_delta=0, content_key=content_key)
                    row, appended, projection, _ = _archive_append_event(
                        db, existing_observation, existing_events, event,
                        now_iso, season)
                return {**failure_result_base,
                        "completeGames": counts.get("completeGames"),
                        "incompleteGames": counts.get("incompleteGames"),
                        "observation": row,
                        "disposition": "historical_disjoint_accepted",
                        "historical": True,
                        "knownFrom": incoming_instant,
                        "availableAt": incoming_instant,
                        "currentSourceRevision": projection.get(
                            "source_revision"),
                        "currentPayloadHash": projection.get("payload_hash"),
                        "currentObservedAt": projection.get("observed_at")}
            _archive_record_rejected_success_conflict(
                db, season=season, events=existing_events,
                existing_row=existing_observation, now_iso=now_iso,
                payload_hash=payload_hash, source_revision=source_revision,
                incoming_status=incoming_status,
                incoming_required=incoming_required,
                incoming_available=incoming_available,
                incoming_missing=missing_required, row_count=len(rows),
                incoming_game_ids=incoming_game_ids,
                current_state=current_state,
                conflict_code="out_of_order_observation",
                disposition="reject_out_of_order")
            known_games = _archive_known_game_ids(
                db, existing_events, season)
            overlap = sorted(set(incoming_game_ids) & known_games) \
                if known_games else sorted(incoming_game_ids)
            conflict_game = overlap[0] if overlap else None
            if conflict_game:
                rows_rev = _load_game_revision_rows(db, conflict_game)
                _record_coverage_conflict(
                    db, kind="game", game=conflict_game,
                    available_from=incoming_instant,
                    existing=rows_rev[-1] if rows_rev else None,
                    incoming_digest=None, source=FINAL_SOURCE_ARCHIVE,
                    source_revision=source_revision,
                    payload_hash=payload_hash,
                    detail=("out-of-order archive content cannot be placed "
                            "in a half-open interval"),
                    recorded_at=incoming_instant)
            raise FinalCoverageError(
                "final_coverage_out_of_order_observation",
                f"Archive content for season {season} at {incoming_instant} "
                f"predates the current archive observation {current_instant}",
                details={"season": str(season),
                         "availableFrom": incoming_instant,
                         "currentObservedAt": current_instant,
                         "game": conflict_game})
        if incoming_dt == current_dt and current_status in {"ok", "partial"}:
            tentative = _archive_success_event(
                observed_at=incoming_instant, status=incoming_status,
                source_revision=source_revision, payload_hash=payload_hash,
                known_from=incoming_instant, available_at=incoming_instant,
                required=incoming_required, available=incoming_available,
                missing=missing_required, row_count=len(rows),
                game_ids=incoming_game_ids, counts={},
                disposition="current", attempts_delta=1,
                content_key=content_key)
            if any(item.get("attemptKey") == tentative["attemptKey"]
                   for item in existing_events):
                return {**failure_result_base,
                        "sourceRevision": existing_observation.get(
                            "source_revision"),
                        "payloadHash": existing_observation.get("payload_hash"),
                        "observationStatus": existing_observation.get("status"),
                        "missingPartitions": _json_list(
                            existing_observation.get("missing_partitions")),
                        "availablePartitions": sorted(
                            str(item) for item in _json_list(
                                existing_observation.get(
                                    "available_partitions"))),
                        "completeGames": (current_state.get("counts")
                                          or {}).get("completeGames"),
                        "incompleteGames": (current_state.get("counts")
                                            or {}).get("incompleteGames"),
                        "observation": existing_observation,
                        "disposition": "current", "idempotent": True,
                        "knownFrom": existing_observation.get("known_from"),
                        "availableAt": existing_observation.get("available_at")}
            if not same_content:
                _archive_record_rejected_success_conflict(
                    db, season=season, events=existing_events,
                    existing_row=existing_observation, now_iso=now_iso,
                    payload_hash=payload_hash,
                    source_revision=source_revision,
                    incoming_status=incoming_status,
                    incoming_required=incoming_required,
                    incoming_available=incoming_available,
                    incoming_missing=missing_required, row_count=len(rows),
                    incoming_game_ids=incoming_game_ids,
                    current_state=current_state,
                    conflict_code="same_timestamp_conflict",
                    disposition="reject_same_timestamp_conflict")
                conflict_game = incoming_game_ids[0] if incoming_game_ids else None
                if conflict_game:
                    rows_rev = _load_game_revision_rows(db, conflict_game)
                    _record_coverage_conflict(
                        db, kind="game", game=conflict_game,
                        available_from=incoming_instant,
                        existing=rows_rev[-1] if rows_rev else None,
                        incoming_digest=None, source=FINAL_SOURCE_ARCHIVE,
                        source_revision=source_revision,
                        payload_hash=payload_hash,
                        detail="differing archive content at the same observation instant",
                        recorded_at=incoming_instant)
                raise FinalCoverageError(
                    "final_coverage_same_timestamp_conflict",
                    f"Conflicting archive content for season {season} at "
                    f"{incoming_instant}",
                    details={"season": str(season),
                             "observedAt": incoming_instant,
                             "existingPayloadHash": current_state.get(
                                 "payload_hash"),
                             "incomingPayloadHash": payload_hash})
    counts = _archive_record_coverage_games(
        db, season=season, now_iso=now_iso, grouped=grouped,
        team_by_game=team_by_game, team_rows=team_rows,
        payload_hash=payload_hash, source_revision=source_revision,
        blocked_set=blocked_set)
    counts["partitionSettled"] = not missing_required
    if rejected or blocked_set:
        counts.update(rejected=rejected, blockedGames=sorted(blocked_set))
    if not counts["coverageComplete"]:
        incoming_status = "partial"
    failure_result_base["observationStatus"] = incoming_status
    known_from = content_known_from or incoming_instant
    event = _archive_success_event(
        observed_at=incoming_instant, status=incoming_status,
        source_revision=source_revision, payload_hash=payload_hash,
        known_from=known_from, available_at=known_from,
        required=incoming_required, available=incoming_available,
        missing=missing_required, row_count=len(rows),
        game_ids=incoming_game_ids, counts=counts,
        disposition="current", attempts_delta=1,
        content_key=content_key)
    observation, appended, projection, _ = _archive_append_event(
        db, existing_observation, existing_events, event, now_iso, season)
    return {**failure_result_base,
            **counts,
            "observation": observation,
            "disposition": "current",
            "idempotent": not appended,
            "knownFrom": known_from, "availableAt": known_from}


def record_archive_failure(db, season, error, now, *, source_revision=None,
                           available_partitions=None, required_partitions=None,
                           missing_partitions=None):
    """Record an archive failure attempt without rewinding current success.

    Failures observed before the current archive observation (or conflicting
    at the same instant) are retained as rejected attempts in the observation
    chronology; current status, availability, partitions and last-success
    identity remain unchanged.  A genuinely later failure becomes the current
    failed status with retry pending while the last-success identity, payload
    hash, availability and partition evidence remain coherent and separately
    available.  A later failure carrying a different attempted revision keeps
    that revision on the failure event only and never joins it to the prior
    success's payload hash, availability or partition evidence.
    """
    migrate(db)
    now_iso = _now_pair(now)[1]
    unit_id = f"archive:{season}"
    existing_row = load_observation(db, unit_id) or {}
    existing_events = _archive_events_from_row(existing_row)
    message = str(error)
    error_code = _archive_error_code(error)
    required = (_archive_partition_list(required_partitions)
                if required_partitions is not None
                else list(ARCHIVE_DEFAULT_REQUIRED_PARTITIONS))
    available = (_archive_partition_list(available_partitions)
                 if available_partitions is not None else [])
    if missing_partitions is not None:
        missing = _archive_partition_list(missing_partitions)
    else:
        missing = [item for item in required if item not in available]
    incoming_instant = _canonical_iso(now_iso)
    current_state = _archive_replay_events(existing_events)
    current_instant = _archive_current_instant(existing_row, existing_events)
    current_status = current_state.get("status")
    has_existing = bool(existing_row) or bool(existing_events)
    failure_event = _archive_failure_event(
        observed_at=incoming_instant, error=message, error_code=error_code,
        attempted_revision=source_revision, required=required,
        available=available, missing=missing,
        disposition="current_failure", attempts_delta=1)
    if has_existing and incoming_instant is not None \
            and current_instant is not None:
        incoming_dt = _timestamp(incoming_instant)
        current_dt = _timestamp(current_instant)
        if incoming_dt < current_dt:
            event = _archive_rejected_event(
                attempt_kind="failure", observed_at=incoming_instant,
                status="failed", attempted_revision=source_revision,
                required=required, available=available, missing=missing,
                error=message, error_code=error_code,
                disposition="reject_out_of_order",
                conflict_reason="archive_observation_out_of_order",
                current_observed_at=(current_state.get("observed_at")
                                     or existing_row.get("observed_at")),
                current_status=current_status)
            row, _appended, _projection, _ = _archive_append_event(
                db, existing_row, existing_events, event, now_iso, season)
            return row
        if incoming_dt == current_dt:
            if any(item.get("attemptKey") == failure_event["attemptKey"]
                   for item in existing_events):
                return existing_row
            event = _archive_rejected_event(
                attempt_kind="failure", observed_at=incoming_instant,
                status="failed", attempted_revision=source_revision,
                required=required, available=available, missing=missing,
                error=message, error_code=error_code,
                disposition="reject_same_timestamp_conflict",
                conflict_reason="archive_observation_same_timestamp_conflict",
                current_observed_at=(current_state.get("observed_at")
                                     or existing_row.get("observed_at")),
                current_status=current_status)
            row, _appended, _projection, _ = _archive_append_event(
                db, existing_row, existing_events, event, now_iso, season)
            return row
    row, _appended, _projection, _ = _archive_append_event(
        db, existing_row, existing_events, failure_event, now_iso, season)
    return row


def archive_source_claim(db, season, *, as_of=None):
    """Return the archive-season source claim visible at ``as_of``.

    Replays the persisted observation chronology up to the cutoff.  Accepted
    content availability and partition readiness are reported as of the
    cutoff; rejected and historical attempts are reported separately and
    never rewrite the accepted content availability visible at the cutoff.
    With ``as_of=None`` returns the current observation projection.
    """
    cutoff = None
    if as_of is not None:
        cutoff = _canonical_iso(as_of)
        if cutoff is None:
            raise ValueError("as_of needs a valid timestamp")
    row = load_observation(db, f"archive:{season}") or {}
    events = _archive_events_from_row(row)
    state = _archive_replay_events(events, as_of=cutoff)
    filtered = _archive_sorted_events(events)
    if cutoff is not None:
        cutoff_dt = _timestamp(cutoff)
        filtered = [event for event in filtered
                    if _timestamp(event["observedAt"]) <= cutoff_dt]
    return {
        "unitId": f"archive:{season}",
        "season": str(season),
        "asOf": cutoff,
        "visible": bool(state.get("events_considered")),
        "status": state.get("status"),
        "observationState": state.get("observation_state"),
        "sourceRevision": state.get("source_revision"),
        "payloadHash": state.get("payload_hash"),
        "knownFrom": state.get("known_from"),
        "availableAt": state.get("available_at"),
        "observedAt": state.get("observed_at"),
        "firstAttemptAt": state.get("first_attempt_at"),
        "lastAttemptAt": state.get("last_attempt_at"),
        "attempts": int(state.get("attempts") or 0),
        "requiredPartitions": list(state.get("required_partitions") or ()),
        "availablePartitions": list(state.get("available_partitions") or ()),
        "missingPartitions": list(state.get("missing_partitions") or ()),
        "partitionAvailability": {
            str(name): dict(entry)
            for name, entry in sorted(
                (state.get("partition_availability") or {}).items())
        },
        "rowCount": state.get("row_count"),
        "error": state.get("error"),
        "errorCode": state.get("error_code"),
        "counts": (dict(state["counts"]) if state.get("counts") else None),
        "lastSuccessRevision": state.get("last_success_revision"),
        "lastSuccessPayloadHash": state.get("last_success_payload_hash"),
        "lastSuccessKnownFrom": state.get("last_success_known_from"),
        "lastSuccessAt": state.get("last_success_at"),
        "lastSuccess": _archive_last_success_summary(
            state.get("last_success_event")),
        "lastFailedAttempt": _archive_failure_summary(filtered, state),
        "historicalImports": list(state.get("historical_imports") or ()),
        "rejectedAttempts": [
            _archive_rejected_entry(event)
            for event in state.get("rejections") or ()
        ],
        "eventsConsidered": state.get("events_considered", 0),
    }


def archive_source_settled(db, season):
    """True only for an observed, partition-settled, coverage-complete archive."""
    row = load_observation(db, f"archive:{season}")
    if row is None:
        return False
    if row.get("status") != "ok":
        return False
    missing = _json_list(row.get("missing_partitions"))
    if missing:
        return False
    required = set(_json_list(row.get("required_partitions")))
    available = set(_json_list(row.get("available_partitions")))
    if required and not required.issubset(available):
        return False
    details = _json_dict(row.get("details"))
    if "coverageComplete" not in details:
        # Legacy/older observation lacks required coverage evidence and must
        # not be treated as settled (and never reused as complete).
        return False
    if not details.get("coverageComplete"):
        return False
    if int(details.get("incompleteGames") or 0) > 0:
        return False
    if details.get("missingCoverageGames"):
        return False
    return True


# ---------------------------------------------------------------------------
# Bounded catch-up / retry orchestration
# ---------------------------------------------------------------------------

def _default_fetch(scheduled):
    return sources.http_json(
        f"{sources.NBA}/liveData/boxscore/boxscore_{scheduled['id']}.json")


def mark_stale(db, game_ids, *, reason="manual_recheck", now=None):
    """Explicitly schedule complete games for source re-verification."""
    migrate(db)
    now_iso = _now_pair(now)[1]
    if isinstance(game_ids, str):
        game_ids = [game_ids]
    updated = []
    for game_id in game_ids or ():
        game_id = str(game_id)
        cov = load_coverage(db, game_id)
        if cov is None:
            continue
        backlog = load_backlog(db, game_id)
        original_cov = dict(cov)
        existing_players = _current_player_coverage_rows(db, game_id)
        if not _load_game_revision_rows(db, game_id):
            _ensure_legacy_seed_for_existing(
                db, game_id, original_cov, existing_players,
                now_iso=now_iso)
        reasons = _unique(_json_list(cov.get("unresolved_reasons")) + [reason])
        cov.update(stale=1, stale_reason=reason, coverage_status=COVERAGE_STALE,
                   verified_final=0, unresolved_reasons=_dumps(reasons),
                   updated_at=now_iso)
        sync = _sync_coverage_state(
            db, game_id, cov, player_items=None, now_iso=now_iso,
            source=(cov.get("final_source") or "manual_recheck"),
            source_revision=cov.get("final_revision"), payload_hash=None,
            change_reason=f"manual_stale:{reason}",
            existing_cov=original_cov, existing_players=existing_players,
            update_players=False,
            change_details={"reason": reason})
        cov = sync["row"]
        _replace_row(db, "final_game_coverage", cov)
        pseudo = {"id": game_id, "date": cov.get("date"),
                  "season": cov.get("season"), "home_team": cov.get("home_team"),
                  "away_team": cov.get("away_team"), "state": "final"}
        _write_backlog(
            db, pseudo, cov, state=BACKLOG_PENDING, reasons=reasons,
            reason=reason,
            priority=max(220, int((backlog or {}).get("priority") or 0)),
            priority_class="stale_changed", now_iso=now_iso, existing=backlog,
            required_players=_json_list(cov.get("required_players")),
            available_players=_json_list(cov.get("available_players")))
        updated.append(game_id)
    return updated


def catch_up_finals(db, schedule_games, now, *, batch_limit=DEFAULT_BATCH_LIMIT,
                    fetch=None, offline=False, focus_players=None,
                    priority_games=None, season=None, recheck=True,
                    recheck_window_days=RECHECK_WINDOW_DAYS,
                    schedule_revision_id=None, schedule_source=None,
                    schedule_known_from=None, force_recheck=None):
    """Synchronize coverage then process a bounded batch of missing finals."""
    migrate(db)
    _, now_iso = _now_pair(now)
    if not schedule_games:
        schedule_games = _schedule_games_from_db(db, season=season)
    normalized = []
    seen = {}
    for raw in schedule_games or ():
        game = normalize_schedule_game(raw)
        if game["id"] in seen:
            normalized[seen[game["id"]]] = game
        else:
            seen[game["id"]] = len(normalized)
            normalized.append(game)
    game_by_id = {game["id"]: game for game in normalized}
    explicit = {str(item) for item in (force_recheck or ())}
    if explicit:
        mark_stale(db, sorted(explicit), reason="manual_recheck", now=now_iso)
    sync_summary = sync_schedule_coverage(
        db, list(game_by_id.values()), now, season=season,
        focus_players=focus_players, priority_games=priority_games,
        schedule_revision_id=schedule_revision_id,
        schedule_source=schedule_source,
        schedule_known_from=schedule_known_from)
    if offline:
        _commit(db)
        return {
            "status": "saved", "offline": True, "games": 0,
            "requested": 0, "processed": 0, "rechecked": 0, "corrections": 0,
            "batchLimit": int(batch_limit), "missing": [],
            "pendingBefore": sync_summary["backlog"]["pending"],
            "pendingAfter": sync_summary["backlog"]["pending"],
            "backlog": sync_summary["backlog"],
            "coverage": sync_summary["coverage"],
            "recheckPending": sync_summary["recheckPending"],
            "session": "offline_no_network",
        }
    _commit(db)
    fetch_fn = fetch or _default_fetch
    pending_before = sync_summary["backlog"]["pending"]
    candidates = pending_backlog(db, limit=max(0, int(batch_limit)))
    errors = []
    success_required = 0
    processed = 0
    corrections = 0
    rechecked = 0

    def _scheduled_for(game_id):
        game = game_by_id.get(game_id)
        cov = load_coverage(db, game_id) or {}
        if game is None:
            game = {
                "id": game_id, "date": cov.get("date"),
                "tipoff": cov.get("tipoff"), "week": cov.get("week"),
                "status": cov.get("scheduled_status") or 0,
                "state": cov.get("schedule_state") or "final",
                "home_team": cov.get("home_team"),
                "away_team": cov.get("away_team"),
                "source": cov.get("schedule_source") or "nba_official_schedule",
            }
        backlog = load_backlog(db, game_id) or {}
        return {
            "id": game_id, "date": game.get("date"),
            "tipoff": game.get("tipoff"), "week": game.get("week"),
            "status": game.get("status") or 0,
            "state": game.get("state") or "final",
            "home_team": game.get("home_team"),
            "away_team": game.get("away_team"),
            "home": game.get("home"), "away": game.get("away"),
            "source": game.get("source") or "nba_official_schedule",
            "_priority": backlog.get("priority"),
            "_priority_class": backlog.get("priority_class"),
        }

    def _attempt(game_id, *, rechecking=False):
        scheduled = _scheduled_for(game_id)
        try:
            payload = fetch_fn(scheduled)
        except Exception as error:
            code = ("fetch_error" if isinstance(error, (OSError, TimeoutError))
                    else "fetch_failed")
            record_game_failure(db, scheduled, error, now_iso, code=code)
            _commit(db)
            errors.append({"gameId": game_id, "error": str(error),
                           "reason": code, "stage": "fetch",
                           "recheck": bool(rechecking)})
            return False, None
        try:
            result = apply_official_final(
                db, scheduled, payload, now_iso,
                priority=(scheduled.get("_priority") if not rechecking else None),
                priority_class=(scheduled.get("_priority_class")
                                if not rechecking else None))
        except Exception as error:
            code = getattr(error, "code", None) or "ingest_failed"
            record_game_failure(db, scheduled, error, now_iso, code=code)
            _commit(db)
            errors.append({"gameId": game_id, "error": str(error),
                           "reason": code, "stage": "ingest",
                           "recheck": bool(rechecking)})
            return False, None
        _commit(db)
        return True, result

    for row in candidates:
        game_id = row["game"]
        processed += 1
        ok, result = _attempt(game_id)
        if ok:
            success_required += 1
            if result and result.get("changed"):
                corrections += 1
    slots = max(0, int(batch_limit) - processed)
    recheck_failures = 0
    recheck_attempted = 0
    if recheck and slots > 0 and pending_before == 0:
        for covrow in _recheck_candidates(
                db, now_iso, slots, window_days=recheck_window_days):
            game_id = covrow["game"]
            recheck_attempted += 1
            ok, result = _attempt(game_id, rechecking=True)
            if ok:
                rechecked += 1
                if result and result.get("changed"):
                    corrections += 1
            else:
                recheck_failures += 1
    _commit(db)
    summary_after = _summary_counts(db)
    pending_after = summary_after["backlog"]["pending"]
    if errors or pending_after > 0:
        status = "partial"
    elif success_required or rechecked:
        status = "ok"
    else:
        status = "not_needed"
    return {
        "status": status, "games": success_required,
        "requested": processed + recheck_attempted,
        "processed": processed, "rechecked": rechecked,
        "corrections": corrections, "batchLimit": int(batch_limit),
        "missing": errors,
        "pendingBefore": pending_before, "pendingAfter": pending_after,
        "backlog": summary_after["backlog"],
        "coverage": summary_after["coverage"],
        "recheckPending": summary_after["recheckPending"],
        "recheckFailed": recheck_failures,
    }


# ---------------------------------------------------------------------------
# Read-only audit
# ---------------------------------------------------------------------------

def _decode_audit_row(row):
    if row is None:
        return None
    result = dict(row)
    for key in ("required_players", "available_players", "missing_players",
                "unresolved_reasons", "optional_gaps", "reasons",
                "required_partitions", "available_partitions",
                "missing_partitions"):
        if key in result and isinstance(result[key], str):
            result[key] = _json_list(result[key])
    for key in ("evidence_summary", "details"):
        if key in result and isinstance(result[key], str):
            result[key] = _json_dict(result[key])
    return result


def _decode_audit_observation(row):
    decoded = _decode_audit_row(row)
    if decoded is None:
        return None
    decoded["rejectedAttempts"] = _observation_rejected_attempts(
        decoded.get("details"))
    return decoded


def audit(db, *, game=None, now=None):
    """Return deterministic coverage, provenance and backlog diagnostics."""
    now_iso = _now_pair(now)[1]
    if game is not None:
        cov = load_coverage(db, game)
        players = (_rows_as_dicts(db.execute(
            "SELECT * FROM final_player_coverage WHERE game=? ORDER BY player",
            (str(game),))) if _table_exists(db, "final_player_coverage") else [])
        observations = (_rows_as_dicts(db.execute(
            "SELECT * FROM final_source_observations WHERE game=? ORDER BY unit_id",
            (str(game),))) if _table_exists(db, "final_source_observations") else [])
        backlog = load_backlog(db, game)
        return {
            "contractVersion": CONTRACT_VERSION,
            "schemaVersion": SCHEMA_VERSION,
            "generatedAt": now_iso, "game": str(game),
            "coverage": _decode_audit_row(cov),
            "players": [_decode_audit_row(row) for row in players],
            "observations": [_decode_audit_observation(row)
                             for row in observations],
            "backlog": _decode_audit_row(backlog),
        }
    summary = _summary_counts(db)
    coverage_rows = (_rows_as_dicts(db.execute(
        "SELECT * FROM final_game_coverage ORDER BY game"))
        if _table_exists(db, "final_game_coverage") else [])
    status_counts = defaultdict(int)
    unresolved_counts = defaultdict(int)
    optional_counts = defaultdict(int)
    for row in coverage_rows:
        status_counts[row["coverage_status"] or "unknown"] += 1
        for reason in _json_list(row.get("unresolved_reasons")):
            unresolved_counts[str(reason).split(":", 1)[0]] += 1
        for gap in _json_list(row.get("optional_gaps")):
            optional_counts[str(gap)] += 1
    player_counts = defaultdict(int)
    player_issues = defaultdict(int)
    player_rows = (db.execute(
        "SELECT status_canonical, available, box_complete, result_state "
        "FROM final_player_coverage")
        if _table_exists(db, "final_player_coverage") else ())
    for row in player_rows:
        player_counts[row[0] or "unknown"] += 1
        if not row[1]:
            player_issues["unavailable"] += 1
        elif row[0] == "played" and not row[2]:
            player_issues["incompleteBox"] += 1
        if row[3]:
            player_issues[str(row[3])] += 1
    pending_rows = []
    for row in _pending_backlog_rows(db):
        decoded = dict(row)
        for key in ("reasons", "required_players", "available_players"):
            decoded[key] = _json_list(decoded.get(key))
        pending_rows.append(decoded)
    observations = (_rows_as_dicts(db.execute(
        "SELECT * FROM final_source_observations ORDER BY unit_id"))
        if _table_exists(db, "final_source_observations") else [])
    observation_counts = defaultdict(int)
    failed_observations = []
    rejected_attempts = []
    units = []
    for row in observations:
        observation_counts[row["status"]] += 1
        row_rejected = _observation_rejected_attempts(row.get("details"))
        for entry in row_rejected:
            rejected_attempts.append({
                "unitId": row["unit_id"], "game": row["game"],
                "season": row["season"], "kind": row["kind"],
                "source": row["source"], **entry,
            })
        if row["status"] in {"failed", "unavailable"}:
            failed_observations.append({
                "unitId": row["unit_id"], "game": row["game"],
                "season": row["season"], "kind": row["kind"],
                "source": row["source"], "status": row["status"],
                "attempts": row["attempts"], "error": row["error"],
                "observedAt": row["observed_at"],
                "lastAttemptAt": row["last_attempt_at"],
                "sourceRevision": row["source_revision"],
                "lastSuccessRevision": row["last_success_revision"],
                "rejectedAttempts": row_rejected,
            })
        units.append({
            "unitId": row["unit_id"], "game": row["game"],
            "season": row["season"], "kind": row["kind"],
            "source": row["source"], "status": row["status"],
            "sourceRevision": row["source_revision"],
            "payloadHash": row["payload_hash"],
            "observedAt": row["observed_at"], "knownFrom": row["known_from"],
            "availableAt": row["available_at"], "attempts": row["attempts"],
            "lastAttemptAt": row["last_attempt_at"],
            "lastSuccessRevision": row["last_success_revision"],
            "lastSuccessPayloadHash": row["last_success_payload_hash"],
            "lastSuccessAt": row["last_success_at"],
            "requiredPartitions": _json_list(row["required_partitions"]),
            "availablePartitions": _json_list(row["available_partitions"]),
            "missingPartitions": _json_list(row["missing_partitions"]),
            "rowCount": row["row_count"],
            "rejectedAttempts": row_rejected,
        })
    rejected_attempts.sort(key=lambda item: (
        _observation_instant(item.get("observedAt"))
        or datetime.min.replace(tzinfo=timezone.utc),
        str(item.get("unitId") or ""),
        str(item.get("attemptKey") or ""),
        _canonical(item)))
    return {
        "contractVersion": CONTRACT_VERSION,
        "schemaVersion": SCHEMA_VERSION,
        "generatedAt": now_iso,
        "coverage": summary["coverage"],
        "coverageStatusCounts": dict(sorted(status_counts.items())),
        "unresolvedReasonCounts": dict(sorted(unresolved_counts.items())),
        "optionalGapCounts": dict(sorted(optional_counts.items())),
        "players": {
            "total": int(sum(player_counts.values())),
            "byStatus": dict(sorted(player_counts.items())),
            "issues": dict(sorted(player_issues.items())),
        },
        "backlog": {**summary["backlog"], "pendingItems": pending_rows},
        "recheckPending": summary["recheckPending"],
        "observations": {
            "total": len(observations),
            "byStatus": dict(sorted(observation_counts.items())),
            "failed": failed_observations,
            "rejectedAttempts": rejected_attempts,
            "rejectedAttemptsTotal": len(rejected_attempts),
            "units": units,
        },
    }
