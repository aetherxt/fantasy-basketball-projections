"""Local compact store, requested refresh and shared API/CLI queries."""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import sqlite3
import subprocess
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

from . import closing as closing_model
from . import final_coverage
from . import form as form_model
from . import game_sets
from . import history_window
from . import import_integrity
from . import injury_report_history
from . import lead_calibration as lead_calibration_model
from . import periods as period_model
from . import player_schedule
from . import revision_store
from . import role_events as role_event_store
from . import snapshot_identity
from . import utc_order
from . import schedule as schedule_model
from . import sources
from . import thresholds as threshold_stats
from . import feature_revisions
from .model import VERSION, SUPPORTED, comparisons, forecast, history, make_profile, score, scoring_version
from .context import TeamHistory, teammate_roles

DEFAULT_DB = sources.PROJECT_ROOT / "data" / "player-projections.sqlite3"


def pack(value):
    return gzip.compress(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                    allow_nan=False).encode(), compresslevel=4, mtime=0)


def unpack(value):
    return json.loads(gzip.decompress(value))


def ts(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def utc():
    return datetime.now(timezone.utc).replace(microsecond=0)


_CLOCK_OVERRIDE = None


def clock_now():
    """Current UTC time for refresh/publication/read availability decisions.

    Production uses the real wall clock.  Offline fixture tests may install a
    controlled clock through :func:`simulated_clock`; the simulated clock
    never affects unrelated default ``utc()`` callers.
    """
    override = _CLOCK_OVERRIDE
    if override is not None:
        value = override() if callable(override) else override
        return revision_store.parse_timestamp(value)
    return datetime.now(timezone.utc)


@contextmanager
def simulated_clock(value):
    """Install a fixed/callable UTC clock for refresh and availability reads.

    ``value`` may be an ISO timestamp, a timezone-aware datetime or a callable
    returning either.  A callable lets a test advance the clock while one
    refresh is in progress (for example crossing a game's tipoff between
    request start and durable publication).
    """
    global _CLOCK_OVERRIDE
    previous = _CLOCK_OVERRIDE
    _CLOCK_OVERRIDE = value
    try:
        yield clock_now
    finally:
        _CLOCK_OVERRIDE = previous


def _clock_is_simulated():
    return _CLOCK_OVERRIDE is not None


def _backfill_appearance_coverage(db):
    """Insert missing coverage rows using canonical earliest known instants.

    Legacy tables can contain equivalent offset spellings; a raw SQL
    ``MIN(known_from)`` compares text, not chronology.  Existing coverage rows
    are preserved (the prior ``INSERT OR IGNORE`` contract); only missing
    entities are initialized from the earliest parseable/blank vintage.
    """
    try:
        existing = {
            (str(game), str(player))
            for game, player in db.execute(
                "SELECT game,player FROM appearance_coverage")}
        rows = list(db.execute(
            """SELECT game,player,known_from FROM appearances
               UNION ALL
               SELECT game,player,known_from FROM appearance_revisions"""))
    except sqlite3.Error:
        return 0
    earliest = {}
    for game, player, known_from in rows:
        key = (str(game), str(player))
        raw = "" if known_from is None else str(known_from)
        text = raw.strip()
        if not text:
            rank = (0, "", "")
            value = ""
        else:
            parsed = utc_order.parse_instant(text)
            if parsed is not None:
                rank = (1, parsed.isoformat(), "")
                value = parsed.isoformat()
            else:
                rank = (2, "", text)
                value = text
        current = earliest.get(key)
        if current is None or rank < current[0]:
            earliest[key] = (rank, value)
    inserts = [(key[0], key[1], value)
               for key, (_rank, value) in sorted(earliest.items())
               if key not in existing]
    if inserts:
        db.executemany(
            """INSERT OR IGNORE INTO appearance_coverage
               (game,player,first_known_from) VALUES (?,?,?)""", inserts)
    return len(inserts)


DATABASE_CONNECTION_CONTRACT_VERSION = "d09-readonly-connection-1"
DATABASE_NOT_FOUND = "DATABASE_NOT_FOUND"
DATABASE_MIGRATION_REQUIRED = "DATABASE_MIGRATION_REQUIRED"
DATABASE_UNREADABLE = "DATABASE_UNREADABLE"

# Minimum readable legacy schema per core table. Newer additive sidecar tables
# and columns are optional for reads and are handled by the read helpers.
_READABLE_SCHEMA_COLUMNS = {
    "snapshots": ("league", "roster", "issued", "body"),
    "appearances": ("game", "player", "date", "body"),
    "appearance_revisions": ("game", "player", "date", "known_from",
                             "known_until", "body"),
    "appearance_coverage": ("game", "player", "first_known_from"),
    "team_games": ("game", "team", "body"),
    "team_game_availability": ("game", "team", "known_from"),
    "team_game_revisions": ("game", "team", "date", "known_from",
                            "known_until", "body"),
    "inputs": ("name", "body"),
    "role_events": ("player", "effective_date", "event_type", "known_from",
                    "body"),
    "form_states": ("player", "as_of", "form_version", "state_hash", "body"),
    "scorecard_inputs": (
        "league", "roster", "player", "game", "date", "week",
        "scoring_version", "model_version", "forecast_id", "issued_at",
        "tipoff", "lead_hours", "forecast_basis", "scoring_weights",
        "quantiles", "draws", "recorded_at"),
    "scorecard_records": (
        "league", "roster", "player", "game", "date", "week",
        "scoring_version", "model_version", "forecast_id", "issued_at",
        "tipoff", "lead_hours", "actual_fpts", "quantiles", "probabilities",
        "crps", "median_abs_error", "recorded_at"),
    "scorecard_thresholds": ("league", "scoring_version", "thresholds",
                             "basis", "based_through", "created_at"),
    "scorecard_grid_evidence": ("league", "scoring_version", "cutoff",
                                "payload", "recorded_at"),
}
_CORE_READ_TABLES = frozenset({
    "snapshots", "appearances", "scorecard_inputs", "scorecard_records"})


class DatabaseReadError(LookupError):
    """Precise failure selecting a database for an ordinary read."""

    def __init__(self, code, message, *, details=None):
        super().__init__(message)
        self.code = str(code)
        self.details = details or {}
        self.cli_details = True


class DatabaseNotFoundError(DatabaseReadError):
    def __init__(self, path):
        super().__init__(
            DATABASE_NOT_FOUND,
            f"Database does not exist: {path}. Request a refresh to create it.",
            details={"path": str(path), "contractVersion":
                     DATABASE_CONNECTION_CONTRACT_VERSION})


class DatabaseMigrationRequiredError(DatabaseReadError):
    def __init__(self, message, *, details=None):
        payload = {
            "contractVersion": DATABASE_CONNECTION_CONTRACT_VERSION,
            "remediation": (
                "Run an explicit writable refresh or migration "
                "(for example the refresh CLI/API or a migration command) "
                "before reading this database."),
        }
        if details:
            payload.update(details)
        super().__init__(DATABASE_MIGRATION_REQUIRED, message, details=payload)


def _read_schema_report(db):
    try:
        tables = {str(row[0]) for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
    except sqlite3.Error as error:
        raise DatabaseReadError(
            DATABASE_UNREADABLE, f"Database cannot be read: {error}",
            details={"error": str(error)}) from error
    core_present = bool(tables & _CORE_READ_TABLES)
    missing_tables = []
    missing_columns = {}
    if not core_present:
        missing_tables = ["snapshots", "appearances"]
    for table in sorted(tables & set(_READABLE_SCHEMA_COLUMNS)):
        try:
            columns = {str(row[1]) for row in db.execute(
                f'PRAGMA table_info("{table}")')}
        except sqlite3.Error:
            columns = set()
        absent = [column for column in _READABLE_SCHEMA_COLUMNS[table]
                  if column not in columns]
        if absent:
            missing_columns[table] = absent
    return {
        "initialized": core_present,
        "missingTables": missing_tables,
        "missingColumns": missing_columns,
        "tables": sorted(tables),
    }


def _open_readonly_connection(path, *, immutable):
    uri = "file:" + quote(str(path))
    uri += "?mode=ro&immutable=1" if immutable else "?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=60)


def connect_readonly(path=DEFAULT_DB):
    """Open an actual read-only connection for ordinary project reads.

    Does not create a missing file or parent directory, change journal mode,
    run schema initialization/migrations, or backfill appearance coverage.
    A clean (no active WAL) database is opened as read-only immutable so even
    SQLite's WAL shared-memory files are not created and file state is
    unchanged; an existing non-empty WAL is read through ``mode=ro`` so
    committed rows in the WAL remain visible.  Missing databases and
    unreadable/unmigrated schemas raise precise LookupError subclasses.
    """
    path = Path(path)
    if not path.exists():
        raise DatabaseNotFoundError(path)
    resolved = path.resolve()
    wal_path = Path(str(resolved) + "-wal")
    live_wal = False
    try:
        live_wal = wal_path.exists() and wal_path.stat().st_size > 0
    except OSError:
        live_wal = False
    db = None
    last_error = None
    attempts = (False, True) if live_wal else (True,)
    try:
        for immutable in attempts:
            try:
                db = _open_readonly_connection(resolved, immutable=immutable)
                db.execute("PRAGMA query_only=ON")
                db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
                break
            except sqlite3.OperationalError as error:
                last_error = error
                if db is not None:
                    try:
                        db.close()
                    except Exception:
                        pass
                    db = None
                continue
            except sqlite3.DatabaseError as error:
                if db is not None:
                    try:
                        db.close()
                    except Exception:
                        pass
                    db = None
                raise DatabaseReadError(
                    DATABASE_UNREADABLE, f"Database cannot be read: {error}",
                    details={"path": str(resolved), "error": str(error)}) from error
        if db is None:
            raise DatabaseReadError(
                DATABASE_UNREADABLE,
                f"Database cannot be read: {last_error}",
                details={"path": str(resolved), "error": str(last_error)})
        report = _read_schema_report(db)
        if not report["initialized"] or report["missingTables"] or report["missingColumns"]:
            try:
                db.close()
            except Exception:
                pass
            db = None
            pieces = []
            if report["missingTables"]:
                pieces.append("missing tables " + ", ".join(report["missingTables"]))
            if report["missingColumns"]:
                pieces.append("missing columns " + ", ".join(
                    f"{table}.{column}"
                    for table, columns in sorted(report["missingColumns"].items())
                    for column in columns))
            detail = "; ".join(pieces) or "no recognized projections schema"
            raise DatabaseMigrationRequiredError(
                "Database schema requires an explicit migration or refresh "
                f"before it can be read ({detail})",
                details={"path": str(resolved),
                         "missingTables": report["missingTables"],
                         "missingColumns": report["missingColumns"]})
        return db
    except BaseException:
        if db is not None:
            try:
                db.close()
            except Exception:
                pass
        raise


def initialize_schema(db):
    """Explicit writable schema/migration/backfill owner for the store.

    Schema creation, idempotent migrations and the legacy appearance-coverage
    backfill run only through this owner (normally via :func:`connect` from
    explicit refresh, migration and write commands), never from ordinary
    read-only connections.  The caller owns the transaction commit.
    """
    db.executescript("""
      CREATE TABLE IF NOT EXISTS appearances (
        game TEXT NOT NULL, player TEXT NOT NULL, date TEXT NOT NULL, body BLOB NOT NULL,
        PRIMARY KEY(game, player)
      ) WITHOUT ROWID;
      CREATE INDEX IF NOT EXISTS appearance_player_date ON appearances(player, date);
      CREATE TABLE IF NOT EXISTS appearance_revisions (
        game TEXT NOT NULL, player TEXT NOT NULL, date TEXT NOT NULL,
        known_from TEXT NOT NULL, known_until TEXT NOT NULL, body BLOB NOT NULL,
        PRIMARY KEY(game, player, known_from)
      ) WITHOUT ROWID;
      CREATE INDEX IF NOT EXISTS revision_player_date ON appearance_revisions(player, date);
      CREATE TABLE IF NOT EXISTS appearance_coverage (
        game TEXT NOT NULL, player TEXT NOT NULL, first_known_from TEXT NOT NULL,
        PRIMARY KEY(game, player)
      ) WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS team_games (
        game TEXT NOT NULL, team TEXT NOT NULL, body BLOB NOT NULL,
        PRIMARY KEY(game, team)
      ) WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS team_game_availability (
        game TEXT NOT NULL, team TEXT NOT NULL, known_from TEXT NOT NULL,
        PRIMARY KEY(game, team)
      ) WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS team_game_revisions (
        game TEXT NOT NULL, team TEXT NOT NULL, date TEXT NOT NULL,
        known_from TEXT NOT NULL, known_until TEXT NOT NULL, body BLOB NOT NULL,
        PRIMARY KEY(game, team, known_from)
      ) WITHOUT ROWID;
      CREATE INDEX IF NOT EXISTS team_game_revision_date
        ON team_game_revisions(team, date);
      CREATE TABLE IF NOT EXISTS snapshots (
        league TEXT NOT NULL, roster TEXT NOT NULL, issued TEXT NOT NULL, body BLOB NOT NULL,
        PRIMARY KEY(league, roster, issued)
      ) WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS inputs (
        name TEXT PRIMARY KEY, body BLOB NOT NULL
      ) WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS role_events (
        player TEXT NOT NULL, effective_date TEXT NOT NULL, event_type TEXT NOT NULL,
        known_from TEXT NOT NULL, body BLOB NOT NULL,
        PRIMARY KEY(player, effective_date, event_type, known_from)
      ) WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS form_states (
        player TEXT NOT NULL, as_of TEXT NOT NULL, form_version TEXT NOT NULL, state_hash TEXT NOT NULL,
        body BLOB NOT NULL, PRIMARY KEY(player, as_of, form_version)
      ) WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS opportunity_features (
        game TEXT NOT NULL, team TEXT NOT NULL, date TEXT NOT NULL,
        feature_version TEXT NOT NULL, available_from TEXT NOT NULL,
        source TEXT NOT NULL, computed_at TEXT NOT NULL, body BLOB NOT NULL,
        PRIMARY KEY(game, team, feature_version)
      ) WITHOUT ROWID;
      CREATE INDEX IF NOT EXISTS opportunity_features_team_available
        ON opportunity_features(team, available_from);
      CREATE INDEX IF NOT EXISTS opportunity_features_date
        ON opportunity_features(date);
      CREATE TABLE IF NOT EXISTS closing_evidence (
        game TEXT NOT NULL, feature_version TEXT NOT NULL, date TEXT, season INTEGER,
        status TEXT NOT NULL, reason TEXT, branch TEXT, available_from TEXT NOT NULL,
        observed_at TEXT NOT NULL, source TEXT NOT NULL, body BLOB NOT NULL,
        PRIMARY KEY(game, feature_version)
      ) WITHOUT ROWID;
      CREATE INDEX IF NOT EXISTS closing_evidence_date ON closing_evidence(date);
      CREATE INDEX IF NOT EXISTS closing_evidence_status
        ON closing_evidence(feature_version, status);
      CREATE TABLE IF NOT EXISTS scorecard_records (
        league TEXT NOT NULL, roster TEXT NOT NULL, player TEXT NOT NULL, game TEXT NOT NULL,
        date TEXT NOT NULL, week INTEGER, scoring_version TEXT NOT NULL, model_version TEXT NOT NULL,
        forecast_id TEXT, issued_at TEXT NOT NULL, tipoff TEXT NOT NULL, lead_hours REAL NOT NULL,
        actual_fpts REAL NOT NULL, quantiles TEXT NOT NULL, probabilities TEXT NOT NULL,
        crps REAL NOT NULL, median_abs_error REAL NOT NULL, recorded_at TEXT NOT NULL,
        PRIMARY KEY(league, roster, player, game, scoring_version, model_version, issued_at)
      ) WITHOUT ROWID;
      CREATE INDEX IF NOT EXISTS scorecard_league_date ON scorecard_records(league, date);
      CREATE TABLE IF NOT EXISTS scorecard_inputs (
        league TEXT NOT NULL, roster TEXT NOT NULL, player TEXT NOT NULL, game TEXT NOT NULL,
        date TEXT, week INTEGER, scoring_version TEXT NOT NULL, model_version TEXT NOT NULL,
        forecast_id TEXT, issued_at TEXT NOT NULL, tipoff TEXT NOT NULL, lead_hours REAL NOT NULL,
        forecast_basis TEXT NOT NULL, scoring_weights TEXT NOT NULL, quantiles TEXT NOT NULL,
        draws BLOB NOT NULL, recorded_at TEXT NOT NULL, calibration_metadata TEXT,
        PRIMARY KEY(league, roster, player, game, scoring_version, model_version, issued_at)
      ) WITHOUT ROWID;
      CREATE INDEX IF NOT EXISTS scorecard_inputs_league_date ON scorecard_inputs(league, date);
      CREATE TABLE IF NOT EXISTS scorecard_thresholds (
        league TEXT NOT NULL, scoring_version TEXT NOT NULL, thresholds TEXT NOT NULL,
        basis TEXT NOT NULL, based_through TEXT, cutoff TEXT,
        incomplete_history INTEGER NOT NULL DEFAULT 0,
        missing_evidence TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL,
        PRIMARY KEY(league, scoring_version)
      ) WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS scorecard_grid_evidence (
        league TEXT NOT NULL, scoring_version TEXT NOT NULL, cutoff TEXT NOT NULL,
        payload BLOB NOT NULL, recorded_at TEXT NOT NULL,
        PRIMARY KEY(league, scoring_version, cutoff)
      ) WITHOUT ROWID;
    """)
    from . import closing_revisions as _closing_revisions
    _closing_revisions.migrate(db)
    if "known_from" not in {column[1] for column in db.execute("PRAGMA table_info(appearances)")}:
        db.execute("ALTER TABLE appearances ADD COLUMN known_from TEXT NOT NULL DEFAULT ''")
    if "calibration_metadata" not in {
            column[1] for column in db.execute("PRAGMA table_info(scorecard_inputs)")}:
        db.execute("ALTER TABLE scorecard_inputs ADD COLUMN calibration_metadata TEXT")
    threshold_columns = {column[1] for column in db.execute("PRAGMA table_info(scorecard_thresholds)")}
    if "cutoff" not in threshold_columns:
        db.execute("ALTER TABLE scorecard_thresholds ADD COLUMN cutoff TEXT")
    if "incomplete_history" not in threshold_columns:
        db.execute("ALTER TABLE scorecard_thresholds ADD COLUMN incomplete_history INTEGER NOT NULL DEFAULT 0")
    if "missing_evidence" not in threshold_columns:
        db.execute("ALTER TABLE scorecard_thresholds ADD COLUMN missing_evidence TEXT NOT NULL DEFAULT '[]'")
    _backfill_appearance_coverage(db)
    record_info = db.execute("PRAGMA table_info(scorecard_records)").fetchall()
    record_pk = [row[1] for row in sorted((row for row in record_info if row[5]), key=lambda row: row[5])]
    if "issued_at" not in record_pk:
        db.executescript("""
          ALTER TABLE scorecard_records RENAME TO scorecard_records_legacy;
          CREATE TABLE scorecard_records (
            league TEXT NOT NULL, roster TEXT NOT NULL, player TEXT NOT NULL, game TEXT NOT NULL,
            date TEXT NOT NULL, week INTEGER, scoring_version TEXT NOT NULL, model_version TEXT NOT NULL,
            forecast_id TEXT, issued_at TEXT NOT NULL, tipoff TEXT NOT NULL, lead_hours REAL NOT NULL,
            actual_fpts REAL NOT NULL, quantiles TEXT NOT NULL, probabilities TEXT NOT NULL,
            crps REAL NOT NULL, median_abs_error REAL NOT NULL, recorded_at TEXT NOT NULL,
            PRIMARY KEY(league, roster, player, game, scoring_version, model_version, issued_at)
          ) WITHOUT ROWID;
          INSERT OR IGNORE INTO scorecard_records
            (league,roster,player,game,date,week,scoring_version,model_version,forecast_id,
             issued_at,tipoff,lead_hours,actual_fpts,quantiles,probabilities,crps,
             median_abs_error,recorded_at)
            SELECT league,roster,player,game,date,week,scoring_version,model_version,forecast_id,
                   issued_at,tipoff,lead_hours,actual_fpts,quantiles,probabilities,crps,
                   median_abs_error,recorded_at FROM scorecard_records_legacy;
          DROP TABLE scorecard_records_legacy;
          CREATE INDEX IF NOT EXISTS scorecard_league_date ON scorecard_records(league, date);
        """)
    schedule_model.migrate(db)
    from .lock_in_migrations import migrate as migrate_lock_in
    migrate_lock_in(db)
    from .injury_report_history import migrate as _migrate_injury_report_history
    _migrate_injury_report_history(db)
    migrate_sleeper_injury_snapshots(db)
    from .retention import ensure_schema as _ensure_retention_schema
    _ensure_retention_schema(db)
    from .advanced_stats import ensure_schema as _ensure_advanced_schema
    _ensure_advanced_schema(db)
    import_integrity.migrate(db)
    final_coverage.migrate(db)
    revision_store.migrate(db)
    role_event_store.migrate(db)
    from . import input_retention as _input_retention
    _input_retention.migrate(db)


def connect(path=DEFAULT_DB):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=60)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        initialize_schema(db)
        db.commit()
    except BaseException:
        try:
            db.close()
        except Exception:
            pass
        raise
    return db


def _put(db, name, value):
    db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)", (name, pack(value)))


def _get(db, name):
    row = db.execute("SELECT body FROM inputs WHERE name=?", (name,)).fetchone()
    return unpack(row[0]) if row else None


ROLE_EVENT_TYPES = set(role_event_store.ROLE_EVENT_TYPES)


def add_role_event(db, *, player, event_type, effective_date, known_from, end_date=None,
                   team=None, note=None, observed_at=None, recorded_at=None,
                   verified_backdated=False, source=None):
    """Store one documented, dated role input for future requested refreshes.

    The legacy ``role_events`` row mirrors the current documented version for
    backward compatibility; the append-only ``role_event_versions`` store keeps
    earlier versions and actual observation-time availability intervals.
    """
    result = role_event_store.record_event(
        db, player=player, event_type=event_type, effective_date=effective_date,
        known_from=known_from, end_date=end_date, team=team, note=note,
        observed_at=observed_at, recorded_at=recorded_at,
        verified_backdated=verified_backdated, source=source)
    db.commit()
    return result


def _derived_trade_known_from(day):
    """Conservative post-game UTC timestamp for a team change on ``day``.

    Appearance dates are Eastern dates. A late West Coast game can finish
    after 04:00 UTC (and occasionally after 06:00 UTC) the next day, so the
    next day at noon UTC is safely after every game on that date while still
    before the following day's games. Date-level replay origins therefore
    cannot see the trade until the day after the first new-team appearance.
    """
    if isinstance(day, date):
        value = day
    else:
        value = datetime.fromisoformat(str(day)[:10]).date()
    return (value + timedelta(days=1)).isoformat() + "T12:00:00+00:00"


def _derived_trade_events(histories, cutoff):
    """Anchor observed team changes without pretending earlier knowledge.

    The event becomes usable only after the first game with the new team has
    been played, using a conservative post-game timestamp bounded below by the
    actual appearance revision availability recorded on the row.
    """
    events = defaultdict(list)
    limit = cutoff.isoformat() if hasattr(cutoff, "isoformat") else str(cutoff)
    for pid, rows in histories.items():
        played = sorted((r for r in rows if r.get("min", 0) > 0 and r.get("date", "") < limit),
                        key=lambda r: (r["date"], r["game"]))
        previous = None
        for row in played:
            team = row.get("team")
            if previous is not None and team and previous != team:
                source_available = (row.get("_known_from")
                                    or row.get("known_from")
                                    or row.get("knownFrom"))
                event = {
                    "player": str(pid), "type": "trade",
                    "effectiveDate": row["date"],
                    "knownFrom": role_event_store.derived_trade_available_from(
                        row["date"], source_available),
                    "endDate": None, "fromTeam": str(previous), "toTeam": str(team),
                    "team": str(team), "source": "derived_from_team_change",
                }
                events[str(pid)].append(
                    role_event_store.decorate_derived_trade(
                        event, source_available_from=source_available,
                        source_revision_id=row.get("_revision_id")))
            if team:
                previous = team
    return events


def snapshot(db, league, roster=None, as_of=None):
    """Return the canonical saved snapshot payload for a league/roster/time.

    D16: identity eligibility and conflict resolution are shared with Lock-In,
    scorecard/replay and retention through ``snapshot_identity``.  An invalid
    or conflicting newest candidate is skipped with an explicit
    ``snapshotResolution`` label when an older valid snapshot exists; without
    a fallback the lookup raises a typed conflict/ineligible error.

    D12: availability is the first durable publication instant (or an
    explicitly labelled legacy issued-time fallback for pre-D12 rows).  Model
    and data cutoff (``issuedAt``) remains the immutable saved identifier and
    is never overwritten by publication timing.
    """
    if as_of is not None:
        value = ts(as_of) if isinstance(as_of, str) else as_of
        if value.tzinfo is None:
            raise ValueError("asOf needs an explicit timezone")
        target = value.astimezone(timezone.utc)
    else:
        target = clock_now()
    try:
        db.execute("SELECT 1 FROM snapshots LIMIT 1").fetchall()
    except sqlite3.OperationalError as error:
        if "no such table" in str(error).lower():
            raise DatabaseMigrationRequiredError(
                "Database schema requires an explicit migration or refresh "
                "before it can be read (missing table snapshots)",
                details={"missingTables": ["snapshots"]}) from error
        raise
    selection = snapshot_identity.lookup_snapshot(
        db, league=league, roster=roster, as_of=target,
        allow_fallback=True, purpose="public_snapshot_lookup")
    if selection["available"]:
        payload = copy.deepcopy(selection["snapshot"])
        if selection["degraded"] and selection.get("resolution") is not None:
            payload["snapshotResolution"] = copy.deepcopy(
                selection["resolution"])
        return payload
    if selection["status"] == "unavailable_missing":
        raise LookupError(
            "No saved forecast for this league, roster and time. "
            "Request a refresh first.")
    if selection["status"] == "unavailable_not_published":
        raise LookupError(
            "No saved forecast for this league, roster and time that was "
            "published by the requested asOf instant. Request a refresh first.")
    raise snapshot_identity.selection_error(
        selection, league=league, roster=roster)

def _source(status, **more):
    return {"status": status, **more}


_INJURY_AMBIGUOUS_MERGE_SOURCE = injury_report_history.AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS
_INJURY_AMBIGUOUS_INTR_EDITION_SOURCE = injury_report_history.AMBIGUOUS_INTRA_EDITION_CONFLICTING_REPORTS
_INJURY_OFFICIAL_SOURCES = {
    "NBA_INJURY_REPORT", "NBA_INJURY_REPORT_ARCHIVE",
    injury_report_history.AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS,
    injury_report_history.AMBIGUOUS_INTRA_EDITION_CONFLICTING_REPORTS,
}


def _injury_merge_instant(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            dt = ts(text)
        except (TypeError, ValueError, AttributeError):
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _injury_merge_status_text(value):
    if value is None:
        return ""
    return " ".join(str(value).strip().casefold().split())


def _injury_merge_team_key(value):
    if value is None:
        return None
    text = str(value).strip()
    return text.casefold() if text else None


def _injury_merge_authority(record):
    if record.get("ambiguous"):
        return 1
    source = str(record.get("statusSource") or "")
    if source in _INJURY_OFFICIAL_SOURCES or source.startswith("NBA_INJURY_REPORT"):
        return 1
    return 0


def _injury_merge_preference_key(record):
    source = str(record.get("statusSource") or "")
    source_rank = {
        "NBA_INJURY_REPORT": 3,
        "NBA_INJURY_REPORT_ARCHIVE": 2,
    }.get(source, 1 if source else 0)
    return (
        _injury_merge_authority(record),
        source_rank,
        1 if record.get("team") not in (None, "") else 0,
        1 if record.get("detail") not in (None, "") else 0,
        json.dumps(record, sort_keys=True, default=str),
    )


def _injury_merge_record_status(record):
    status = record.get("status")
    if status is None or not str(status).strip():
        status = record.get("rawStatus")
    return _injury_merge_status_text(status)


def _injury_merge_equivalent(first, second):
    if first.get("ambiguous") or second.get("ambiguous"):
        return False
    if (_injury_merge_record_status(first) !=
            _injury_merge_record_status(second)):
        return False
    left_team = _injury_merge_team_key(first.get("team"))
    right_team = _injury_merge_team_key(second.get("team"))
    if left_team and right_team and left_team != right_team:
        return False
    return True


def _injury_merge_candidate(record, instant_iso):
    raw_status = record.get("rawStatus")
    status = record.get("status")
    if raw_status is None:
        raw_status = status
    normalized = _injury_merge_status_text(
        status if raw_status is not None else raw_status)
    if raw_status is not None and status is not None:
        # Existing ambiguous candidates may store a normalized lower-case
        # status plus the raw spelling; listing records store the raw status
        # in "status".
        normalized = _injury_merge_status_text(status)
    if not normalized:
        normalized = _injury_merge_status_text(raw_status)
    return {
        "status": normalized,
        "rawStatus": raw_status,
        "team": record.get("team"),
        "detail": record.get("detail"),
        "rawPlayer": record.get("rawPlayer"),
        "statusSource": record.get("statusSource"),
        "statusPublishedAt": (record.get("statusPublishedAt") or instant_iso),
    }


def _injury_merge_normalize_candidate(candidate, instant_iso):
    if not isinstance(candidate, dict):
        return None
    item = dict(candidate)
    raw_status = item.get("rawStatus")
    status = item.get("status")
    if raw_status is None:
        raw_status = status
    normalized = _injury_merge_status_text(status)
    if not normalized or normalized == _injury_merge_status_text(raw_status):
        normalized = _injury_merge_status_text(raw_status)
    item["status"] = normalized
    item["rawStatus"] = raw_status
    item.setdefault("team", None)
    item.setdefault("detail", None)
    item.setdefault("rawPlayer", None)
    item.setdefault("statusSource", None)
    item.setdefault("statusPublishedAt", instant_iso)
    return item


def _injury_merge_candidates(record, instant_iso):
    if record.get("ambiguous"):
        raw_candidates = record.get("ambiguousStatuses") or []
        candidates = []
        for candidate in raw_candidates:
            normalized = _injury_merge_normalize_candidate(
                candidate, instant_iso)
            if normalized is not None:
                candidates.append(normalized)
        if candidates:
            return candidates
        synthesized = _injury_merge_candidate(record, instant_iso)
        synthesized["status"] = ""
        synthesized["rawStatus"] = None
        return [synthesized] if record.get("ambiguous") else []
    return [_injury_merge_candidate(record, instant_iso)]


def _injury_merge_candidate_rank(candidate):
    source = str(candidate.get("statusSource") or "")
    return (
        1 if source in _INJURY_OFFICIAL_SOURCES else 0,
        {"NBA_INJURY_REPORT": 3, "NBA_INJURY_REPORT_ARCHIVE": 2}.get(
            source, 0),
        1 if candidate.get("team") not in (None, "") else 0,
        1 if candidate.get("detail") not in (None, "") else 0,
        len(candidate),
        json.dumps(candidate, sort_keys=True, default=str),
    )


def _injury_merge_canonical_candidates(candidates):
    unique = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        key = (
            candidate.get("status") or "",
            _injury_merge_team_key(candidate.get("team")) or "",
            _injury_merge_status_text(candidate.get("detail")),
            _injury_merge_status_text(candidate.get("rawStatus")),
        )
        current = unique.get(key)
        if current is None or (
                _injury_merge_candidate_rank(candidate) >
                _injury_merge_candidate_rank(current)):
            unique[key] = dict(candidate)
    return sorted(unique.values(), key=lambda candidate: (
        str(candidate.get("status") or ""),
        _injury_merge_team_key(candidate.get("team")) or "",
        _injury_merge_status_text(candidate.get("detail")),
        _injury_merge_status_text(candidate.get("rawStatus")),
        str(candidate.get("rawPlayer") or ""),
        str(candidate.get("statusSource") or ""),
        json.dumps(candidate, sort_keys=True, default=str),
    ))


def _injury_merge_ambiguous_record(candidates, instant_iso, fallback_iso=None):
    team_values = {
        _injury_merge_team_key(candidate.get("team"))
        for candidate in candidates
        if _injury_merge_team_key(candidate.get("team"))}
    team = None
    if len(team_values) == 1:
        for candidate in candidates:
            if candidate.get("team") not in (None, ""):
                team = candidate.get("team")
                break
    published = instant_iso or fallback_iso
    return {
        "status": None,
        "rawStatus": None,
        "statusSource": _INJURY_AMBIGUOUS_MERGE_SOURCE,
        "statusPublishedAt": published,
        "publishedAt": published,
        "team": team,
        "detail": None,
        "ambiguous": True,
        "sameTimeConflict": True,
        "ambiguousStatuses": candidates,
        "provenance": "ambiguous_same_time_report_conflict",
    }


def _merge_injury_reports(first, second):
    first_dt = _injury_merge_instant(
        first.get("statusPublishedAt") or first.get("publishedAt"))
    second_dt = _injury_merge_instant(
        second.get("statusPublishedAt") or second.get("publishedAt"))
    if first_dt is not None and second_dt is not None:
        if first_dt > second_dt:
            return dict(first)
        if second_dt > first_dt:
            return dict(second)
        instant_iso = first_dt.isoformat()
    elif first_dt is not None:
        return dict(first)
    elif second_dt is not None:
        return dict(second)
    else:
        instant_iso = None
    if _injury_merge_equivalent(first, second):
        if (_injury_merge_preference_key(first) >=
                _injury_merge_preference_key(second)):
            return dict(first)
        return dict(second)
    if not first.get("ambiguous") and not second.get("ambiguous"):
        first_authority = _injury_merge_authority(first)
        second_authority = _injury_merge_authority(second)
        if first_authority > second_authority:
            return dict(first)
        if second_authority > first_authority:
            return dict(second)
    candidates = _injury_merge_canonical_candidates(
        _injury_merge_candidates(first, instant_iso) +
        _injury_merge_candidates(second, instant_iso))
    fallback = (first.get("statusPublishedAt") or
                second.get("statusPublishedAt"))
    return _injury_merge_ambiguous_record(
        candidates, instant_iso, fallback_iso=fallback)


def _latest_reports(first, second):
    merged = {}
    for key in set(first) | set(second):
        left = first.get(key)
        right = second.get(key)
        if left is None:
            merged[key] = dict(right)
        elif right is None:
            merged[key] = dict(left)
        else:
            merged[key] = _merge_injury_reports(left, right)
    return merged


# ---------------------------------------------------------------------------
# D15 refresh injury assembly: durable-edition precedence, legacy metadata
# validation, observation/publication cutoff separation and team attribution.

INJURY_REFRESH_SELECTION_POLICY = "d15-durable-injury-edition-selection-1"


SLEEPER_INJURY_SOURCE = sources.SLEEPER_INJURY_SOURCE
SLEEPER_INJURY_SNAPSHOT_TABLE = "sleeper_injury_snapshots"
SLEEPER_AUTHORITY = "SLEEPER_LIVE_PLAYER_DIRECTORY"
NBA_INJURY_AUTHORITY = "NBA_OFFICIAL_INJURY_REPORT"


def migrate_sleeper_injury_snapshots(db):
    """Idempotently create the source-tagged Sleeper snapshot store."""
    db.executescript(f"""
      CREATE TABLE IF NOT EXISTS {SLEEPER_INJURY_SNAPSHOT_TABLE} (
        league TEXT NOT NULL,
        roster TEXT NOT NULL,
        observed_at TEXT NOT NULL,
        source TEXT NOT NULL,
        payload_sha256 TEXT NOT NULL,
        snapshot_id TEXT NOT NULL,
        body BLOB NOT NULL,
        recorded_at TEXT NOT NULL,
        PRIMARY KEY(league, roster, observed_at, payload_sha256)
      ) WITHOUT ROWID;
      CREATE INDEX IF NOT EXISTS sleeper_injury_snapshots_observed
        ON {SLEEPER_INJURY_SNAPSHOT_TABLE}(league, roster, observed_at);
    """)


def _sleeper_snapshot_identity(league, roster, observed_at, payload_sha256):
    raw = "|".join([
        str(league), str(roster), str(observed_at), str(payload_sha256),
    ])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _persist_sleeper_injury_snapshot(db, *, league, roster, observed_at,
                                     adapter, rows, recorded_at):
    """Append one compact source-tagged Sleeper observation idempotently.

    The observation identity is (league, roster, observedAt, payload hash).
    An identical repeat is a no-op; a changed payload at the same instant or a
    later observation appends a new row without rewriting earlier rows.
    """
    payload_sha = adapter.get("payloadSha256")
    snapshot_id = _sleeper_snapshot_identity(
        league, roster, observed_at, payload_sha)
    compact_rows = []
    for row in sorted(rows or (), key=lambda item: (
            str(item.get("gameId")), str(item.get("playerId")))):
        compact_rows.append({
            "gameId": row.get("gameId"),
            "playerId": row.get("playerId"),
            "sleeperId": row.get("sleeperId"),
            "team": row.get("team"),
            "status": row.get("status"),
            "statusRaw": row.get("statusRaw"),
            "gating": bool(row.get("gating")),
            "injury_body_part": row.get("injuryBodyPart"),
            "injury_notes": row.get("injuryNotes"),
            "injury_start_date": row.get("injuryStartDate"),
            "practice_participation": row.get("practiceParticipation"),
            "practice_description": row.get("practiceDescription"),
            "newsUpdated": row.get("newsUpdated"),
            "depthChartOrder": row.get("depthChartOrder"),
            "depthChartPosition": row.get("depthChartPosition"),
            "observedAt": row.get("observedAt"),
            "source": SLEEPER_INJURY_SOURCE,
        })
    body = {
        "schemaVersion": sources.SLEEPER_INJURY_SNAPSHOT_SCHEMA_VERSION,
        "source": SLEEPER_INJURY_SOURCE,
        "leagueId": str(league),
        "rosterId": str(roster),
        "observedAt": str(observed_at),
        "payloadSha256": payload_sha,
        "playersSha256": adapter.get("playersSha256"),
        "snapshotId": snapshot_id,
        "rows": compact_rows,
        "diagnostics": adapter.get("diagnostics") or {},
    }
    packed = pack(body)
    with _savepoint(db, "d36_sleeper_injury_snapshot"):
        existing = db.execute(
            f"""SELECT snapshot_id FROM {SLEEPER_INJURY_SNAPSHOT_TABLE}
                WHERE league=? AND roster=? AND observed_at=?
                  AND payload_sha256=?""",
            (str(league), str(roster), str(observed_at), str(payload_sha))
        ).fetchone()
        inserted = existing is None
        if inserted:
            db.execute(
                f"""INSERT INTO {SLEEPER_INJURY_SNAPSHOT_TABLE}
                    (league, roster, observed_at, source, payload_sha256,
                     snapshot_id, body, recorded_at)
                    VALUES (?,?,?,?,?,?,?,?)""",
                (str(league), str(roster), str(observed_at),
                 SLEEPER_INJURY_SOURCE, str(payload_sha), snapshot_id,
                 packed, str(recorded_at)))
    return {
        "source": SLEEPER_INJURY_SOURCE,
        "persisted": True,
        "inserted": bool(inserted),
        "idempotentRepeat": not inserted,
        "snapshotId": snapshot_id,
        "payloadSha256": payload_sha,
        "playersSha256": adapter.get("playersSha256"),
        "observedAt": str(observed_at),
        "rowsStored": len(compact_rows),
        "liveOnly": False,
        "liveOnlyReason": None,
    }


def sleeper_injury_snapshots(db, *, league=None, roster=None, as_of=None,
                             snapshot_id=None):
    """Read-only inspection of source-tagged Sleeper injury snapshots.

    Never migrates, fetches or writes; older databases without the table
    return an empty list.
    """
    clauses = []
    args = []
    if league is not None:
        clauses.append("league=?")
        args.append(str(league))
    if roster is not None:
        clauses.append("roster=?")
        args.append(str(roster))
    if snapshot_id is not None:
        clauses.append("snapshot_id=?")
        args.append(str(snapshot_id))
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    try:
        rows = db.execute(
            f"""SELECT league, roster, observed_at, source, payload_sha256,
                       snapshot_id, body, recorded_at
                FROM {SLEEPER_INJURY_SNAPSHOT_TABLE} {where}
                ORDER BY observed_at, snapshot_id""", args).fetchall()
    except sqlite3.Error:
        return []
    result = []
    limit = None
    if as_of is not None:
        try:
            limit = ts(as_of)
        except (TypeError, ValueError):
            limit = None
    parsed_rows = []
    for row in rows:
        try:
            observed = ts(row[2])
        except (TypeError, ValueError):
            observed = None
        if limit is not None:
            if observed is None or observed > limit:
                continue
        parsed_rows.append((observed, row))
    parsed_rows.sort(key=lambda item: (
        item[0] or datetime.min.replace(tzinfo=timezone.utc),
        str(item[1][2]), str(item[1][5])))
    for _, row in parsed_rows:
        result.append({
            "league": row[0], "roster": row[1], "observedAt": row[2],
            "source": row[3], "payloadSha256": row[4],
            "snapshotId": row[5], "body": unpack(row[6]),
            "recordedAt": row[7],
        })
    return result


def _sleeper_primary_unavailable(status, reason, *, observed_at=None,
                                 refresh_cutoff=None):
    return {
        "schemaVersion": sources.SLEEPER_INJURY_SCHEMA_VERSION,
        "source": SLEEPER_INJURY_SOURCE,
        "fresh": False,
        "status": status,
        "usable": False,
        "available": False,
        "reason": reason,
        "observedAt": observed_at,
        "refreshCutoff": refresh_cutoff,
        "payloadSha256": None,
        "playersSha256": None,
        "playerCount": 0,
        "matchedPlayerCount": 0,
        "players": {},
        "entries": [],
        "diagnostics": {"fresh": False, "reason": reason},
    }


def _game_team_side(game, team, team_id=None):
    """Return the verified home/away side for a team, or a conflict reason."""
    home = game.get("home")
    away = game.get("away")
    team = str(team) if team is not None else ""
    matches_home = False
    matches_away = False
    if home is not None:
        home_text = str(home)
        matches_home = (
            home_text == team
            or (team_id is not None and home_text == str(team_id)))
    if away is not None:
        away_text = str(away)
        matches_away = (
            away_text == team
            or (team_id is not None and away_text == str(team_id)))
    if matches_home and matches_away:
        return None, "ambiguous_game_team_side"
    if matches_home:
        return "home", None
    if matches_away:
        return "away", None
    return None, "team_not_in_game"


def _sleeper_primary_selection(adapter, *, people, team_ids, future_games, now,
                               known_teams=None):
    """Associate fresh Sleeper player statuses with each player's next game.

    A team-level Sleeper designation applies only to the player's first
    unplayed game for its verified current team inside the forecast window.
    Later games receive no primary entry and remain eligible for PDF secondary
    or unknown/assumes-playing behavior.
    """
    selected = {}
    excluded = []
    counts = {"eligiblePlayers": 0, "selected": 0, "excluded": 0}
    usable = bool(adapter.get("usable"))
    if usable:
        for entry in adapter.get("entries") or ():
            if not isinstance(entry, dict) or entry.get("primaryUsable"):
                continue
            reason = entry.get("reason") or "primary_unusable"
            if (reason == "payload_missing_injury_status_field"
                    or (reason == "missing_injury_status_field"
                        and entry.get("injury_status") in (None, ""))):
                continue
            counts["excluded"] += 1
            excluded.append({
                "playerId": entry.get("playerId"),
                "sleeperId": entry.get("sleeperId"),
                "team": entry.get("team"),
                "rawStatus": entry.get("injury_status"),
                "reason": reason,
                "diagnostics": list(entry.get("diagnostics") or []),
            })
        known = set(known_teams) if known_teams is not None else set(
            team_ids or {})
        ordered_games = sorted(
            future_games or (),
            key=lambda game: (
                str(game.get("tipoff") or ""),
                str(game.get("id") or game.get("gameId") or "")))
        now_dt = ts(now) if not isinstance(now, datetime) else now
        for pid, row in sorted((adapter.get("players") or {}).items()):
            if not row.get("primaryUsable"):
                counts["excluded"] += 1
                excluded.append({
                    "playerId": pid, "sleeperId": row.get("sleeperId"),
                    "team": row.get("team"),
                    "rawStatus": row.get("injury_status"),
                    "reason": row.get("reason") or "primary_unusable",
                })
                continue
            person = (people or {}).get(pid) or {}
            team = row.get("team") or person.get("team")
            person_team = person.get("team")
            if (not person or not team or not person_team
                    or str(team) != str(person_team)):
                counts["excluded"] += 1
                excluded.append({
                    "playerId": pid, "sleeperId": row.get("sleeperId"),
                    "team": team, "rawStatus": row.get("injury_status"),
                    "reason": "team_mapping_mismatch",
                })
                continue
            team_id = (team_ids or {}).get(team)
            if team_id is None or (known and team not in known):
                counts["excluded"] += 1
                excluded.append({
                    "playerId": pid, "sleeperId": row.get("sleeperId"),
                    "team": team, "rawStatus": row.get("injury_status"),
                    "reason": "unverified_team_identity",
                })
                continue
            counts["eligiblePlayers"] += 1
            next_game = None
            conflict_reason = None
            saw_team_game = False
            for game in ordered_games:
                if int(game.get("status") or 0) != 1:
                    continue
                side, issue = _game_team_side(game, team, team_id)
                if issue == "ambiguous_game_team_side":
                    conflict_reason = issue
                    continue
                if side is None:
                    continue
                saw_team_game = True
                tipoff_raw = game.get("tipoff") or game.get("verifiedTipoff")
                if not tipoff_raw:
                    continue
                try:
                    tipoff = ts(tipoff_raw)
                except (TypeError, ValueError):
                    continue
                if tipoff <= now_dt:
                    continue
                next_game = (game, side)
                break
            if next_game is None:
                counts["excluded"] += 1
                excluded.append({
                    "playerId": pid, "sleeperId": row.get("sleeperId"),
                    "team": team, "rawStatus": row.get("injury_status"),
                    "reason": (conflict_reason or
                               ("no_upcoming_game_for_team" if not saw_team_game
                                else "no_unplayed_game_after_observation")),
                })
                continue
            game, side = next_game
            opponent = (game.get("away") if side == "home"
                        else game.get("home"))
            record = {
                "status": row.get("normalizedStatus"),
                "statusRaw": row.get("injury_status"),
                "statusSource": SLEEPER_INJURY_SOURCE,
                "source": SLEEPER_INJURY_SOURCE,
                "sourceAuthority": SLEEPER_AUTHORITY,
                "officialEditionAuthority": False,
                "primary": True,
                "gating": bool(row.get("gating")),
                "gatingBucket": ("gating" if row.get("gating")
                                 else "non_gating"),
                "observedAt": adapter.get("observedAt"),
                "newsUpdated": row.get("newsUpdated"),
                "newsUpdatedStatus": row.get("newsUpdatedStatus"),
                "injuryBodyPart": row.get("injury_body_part"),
                "injuryNotes": row.get("injury_notes"),
                "injuryStartDate": row.get("injury_start_date"),
                "practiceParticipation": row.get("practice_participation"),
                "practiceDescription": row.get("practice_description"),
                "depthChartOrder": row.get("depth_chart_order"),
                "depthChartPosition": row.get("depth_chart_position"),
                "sleeperId": row.get("sleeperId"),
                "playerId": pid,
                "gameId": str(game.get("id") or game.get("gameId")),
                "team": team,
                "teamId": str(team_id),
                "opponent": opponent,
                "date": game.get("date"),
                "tipoff": game.get("tipoff") or game.get("verifiedTipoff"),
                "diagnostics": list(row.get("diagnostics") or []),
            }
            selected[(record["gameId"], str(pid))] = record
            counts["selected"] += 1
    diagnostics = {
        "source": SLEEPER_INJURY_SOURCE,
        "available": usable,
        "usable": usable,
        "status": adapter.get("status"),
        "reason": adapter.get("reason"),
        "observedAt": adapter.get("observedAt"),
        "payloadSha256": adapter.get("payloadSha256"),
        "playersSha256": adapter.get("playersSha256"),
        "counts": counts,
        "adapter": adapter.get("diagnostics") or {},
        "excluded": sorted(
            excluded,
            key=lambda item: (str(item.get("playerId")),
                              str(item.get("sleeperId")),
                              str(item.get("reason")))),
    }
    return {"selected": selected, "diagnostics": diagnostics}


def _injury_gating_bucket(status, ambiguous=False):
    if ambiguous:
        return "ambiguous"
    if status in (None, ""):
        return "non_gating"
    token = str(status).strip().casefold()
    if token in {"out", "doubtful"}:
        return "gating"
    if token in {"gtd", "dtd", "questionable", "probable", "available",
                 "not_listed", "no_designation", "unknown"}:
        return "non_gating"
    return "ambiguous"


def _sleeper_pdf_comparison(sleeper_row, pdf_row, *, pdf_available):
    """Compare Sleeper primary with the secondary official PDF selection."""
    sleeper_bucket = sleeper_row.get("gatingBucket") or (
        "gating" if sleeper_row.get("gating") else "non_gating")
    sleeper_raw = sleeper_row.get("statusRaw")
    if pdf_row is None:
        if not pdf_available:
            return {
                "comparison": "secondary_unavailable",
                "conflict": False,
                "sleeperBucket": sleeper_bucket,
                "pdfBucket": None,
                "sleeperRawStatus": sleeper_raw,
                "pdfRawStatus": None,
                "pdfStatusSource": None,
            }
        pdf_bucket = "non_gating"
        pdf_raw = None
        pdf_source = None
    else:
        pdf_raw = pdf_row.get("status")
        pdf_source = pdf_row.get("statusSource") or "NBA_INJURY_REPORT"
        pdf_bucket = _injury_gating_bucket(
            pdf_row.get("status"), bool(pdf_row.get("ambiguous")))
        if pdf_row.get("ambiguous") or pdf_row.get("status") in (None, ""):
            pdf_bucket = "ambiguous"
    conflict = bool(pdf_bucket != sleeper_bucket)
    return {
        "comparison": "conflict" if conflict else "agrees",
        "conflict": conflict,
        "sleeperBucket": sleeper_bucket,
        "pdfBucket": pdf_bucket,
        "sleeperRawStatus": sleeper_raw,
        "pdfRawStatus": pdf_raw,
        "pdfStatusSource": pdf_source,
    }


def _sleeper_selected_row_with_comparison(row, comparison, persistence):
    merged = dict(row)
    merged.update({
        "pdfComparison": comparison["comparison"],
        "conflict": bool(comparison["conflict"]),
        "pdfStatusRaw": comparison["pdfRawStatus"],
        "pdfStatusSource": comparison["pdfStatusSource"],
        "pdfGatingBucket": comparison["pdfBucket"],
        "sleeperGatingBucket": comparison["sleeperBucket"],
        "snapshotId": persistence.get("snapshotId"),
        "liveOnly": bool(persistence.get("liveOnly")) if persistence else False,
        "snapshotPersistence": (
            "live_only" if persistence and persistence.get("liveOnly")
            else ("persisted" if persistence and persistence.get("persisted")
                  else "unavailable")),
    })
    return merged


def _injury_parse_time(value, label="injury timestamp"):
    """Parse an explicit timezone-aware timestamp into UTC; raise otherwise."""
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip() if value is not None else ""
        if not text:
            raise ValueError(f"{label} is missing")
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{label} needs an explicit timezone")
    return dt.astimezone(timezone.utc)


def _injury_optional_time(value, label="injury timestamp"):
    if value in (None, ""):
        return None
    return _injury_parse_time(value, label)


def _injury_team_attribution(entry, *, game, person, team_ids, legacy=False):
    """Apply D15 verified game-side and effective-player-team eligibility.

    Missing team attribution is accepted only with explicit fallback
    provenance for backwards compatibility with legacy cached/archive rows.
    A present team attribution is rejected when it is not a verified side of
    the game or disagrees with the verified effective player team.
    """
    injury = entry if isinstance(entry, dict) else {}
    raw_team = injury.get("team")
    raw_text = (str(raw_team).strip()
                if raw_team is not None and str(raw_team).strip() else None)
    game = game if isinstance(game, dict) else {}
    sides = sorted({
        str(game.get(side) or "").strip().upper()
        for side in ("home", "away")
        if str(game.get(side) or "").strip()
    })
    id_to_abbr = {}
    for abbr, team_id in (team_ids or {}).items():
        if team_id in (None, ""):
            continue
        id_to_abbr[str(team_id).strip()] = str(abbr).strip().upper()

    def resolve(value):
        if value in (None, ""):
            return None
        text = str(value).strip()
        upper = text.upper()
        if upper in sides:
            return upper
        if text in id_to_abbr:
            return id_to_abbr[text]
        return upper

    resolved_report = resolve(raw_text)
    person = person if isinstance(person, dict) else {}
    player_raw = person.get("team")
    resolved_player = resolve(player_raw)
    player_source = (person.get("teamSource")
                     or ("person_team" if resolved_player else None))
    base = {
        "reportTeam": raw_text,
        "resolvedReportTeam": resolved_report,
        "playerTeam": resolved_player,
        "playerTeamRaw": player_raw,
        "playerTeamSource": player_source,
        "gameSides": sides,
        "gameId": (str(game.get("id") or game.get("gameId"))
                   if (game.get("id") or game.get("gameId")) is not None
                   else None),
    }
    if raw_text is None:
        return {
            **base, "eligible": True,
            "attribution": "missing_fallback",
            "reason": ("legacy_row_without_team_attribution_fallback"
                       if legacy else
                       "report_row_without_team_attribution_fallback"),
            "detail": ("missing team attribution accepted with explicit "
                       "fallback provenance"),
        }
    if sides and resolved_report not in sides:
        return {
            **base, "eligible": False,
            "attribution": "mismatch",
            "reason": "team_not_in_game_sides",
            "detail": (f"report team {raw_text!r} is not a verified side of "
                       f"game {base['gameId']!r} sides {sides!r}"),
        }
    if resolved_player and resolved_report != resolved_player:
        return {
            **base, "eligible": False,
            "attribution": "mismatch",
            "reason": "team_mismatch_effective_player_team",
            "detail": (f"report team {raw_text!r} disagrees with verified "
                       f"player team {player_raw!r} ({player_source})"),
        }
    if sides and resolved_player:
        return {
            **base, "eligible": True,
            "attribution": "verified_game_side_and_player_team",
            "reason": None, "detail": None,
        }
    if sides:
        return {
            **base, "eligible": True,
            "attribution": "verified_game_side_only",
            "reason": "player_team_unavailable_game_side_verified",
            "detail": ("player team identity unavailable; verified game "
                       "side attribution used"),
        }
    if resolved_player:
        return {
            **base, "eligible": True,
            "attribution": "verified_player_team_only",
            "reason": "game_sides_unavailable_player_team_verified",
            "detail": ("game sides unavailable; verified player team "
                       "attribution used"),
        }
    return {
        **base, "eligible": True,
        "attribution": "unverified_fallback",
        "reason": "game_sides_and_player_team_unavailable_fallback",
        "detail": ("neither game sides nor player team available; "
                   "explicit fallback provenance"),
    }


def _legacy_cache_entries(saved):
    entries = []
    malformed = []
    if not isinstance(saved, list):
        if saved not in (None, []):
            malformed.append({
                "source": "future_injuries_cache", "reason": "malformed_cache_payload",
                "detail": f"cached future_injuries payload is {type(saved).__name__}"})
        return entries, malformed
    for index, item in enumerate(saved):
        if (not isinstance(item, (list, tuple)) or len(item) < 3
                or not isinstance(item[2], dict)):
            malformed.append({
                "source": "future_injuries_cache", "reason": "malformed_legacy_row",
                "index": index, "detail": "row must be [game, player, injury_dict]"})
            continue
        entries.append(((str(item[0]), str(item[1])), dict(item[2])))
    return entries, malformed


def _prepare_legacy_injury_rows(entries, *, source_label, now, games_by_id,
                                team_ids, people, default_status_source,
                                malformed=None):
    """Validate cached/archived legacy rows before any merge or selection."""
    excluded = list(malformed or ())
    excluded_by_reason = defaultdict(int)
    for item in excluded:
        excluded_by_reason[item.get("reason") or "malformed_legacy_row"] += 1
    rows_known = len(entries) + len(excluded)
    accepted = {}

    def put_latest(key, entry):
        existing = accepted.get(key)
        if existing is None:
            accepted[key] = entry
            return
        try:
            existing_dt = _injury_parse_time(
                existing.get("statusPublishedAt"), "existing publication")
            new_dt = _injury_parse_time(
                entry.get("statusPublishedAt"), "candidate publication")
        except (TypeError, ValueError):
            accepted[key] = entry
            return
        if new_dt >= existing_dt:
            accepted[key] = entry

    for key, injury in entries:
        game_id, player_id = key

        def reject(reason, **details):
            excluded.append({
                "gameId": game_id, "playerId": player_id,
                "source": source_label, "reason": reason, **details})
            excluded_by_reason[reason] += 1

        publication_fields = [
            field for field in ("statusPublishedAt", "publishedAt")
            if field in injury and injury.get(field) not in (None, "")]
        if not publication_fields:
            reject("missing_publication_time")
            continue
        publication_values = []
        invalid = False
        for field in publication_fields:
            try:
                publication_values.append(_injury_parse_time(
                    injury.get(field), f"{source_label} {field}"))
            except (TypeError, ValueError) as error:
                reject("malformed_publication_time", field=field,
                       value=str(injury.get(field)), error=str(error))
                invalid = True
                break
        if invalid:
            continue
        published_dt = max(publication_values)
        published_text = published_dt.isoformat()

        observed_values = []
        availability_values = []
        invalid = False
        for field in ("observedAt", "observed_at"):
            if field in injury and injury.get(field) not in (None, ""):
                try:
                    parsed = _injury_parse_time(
                        injury.get(field), f"{source_label} {field}")
                except (TypeError, ValueError) as error:
                    reject("malformed_observation_time", field=field,
                           value=str(injury.get(field)), error=str(error))
                    invalid = True
                    break
                if parsed > now:
                    reject("observed_after_cutoff", field=field,
                           value=parsed.isoformat(),
                           cutoff=now.isoformat())
                    invalid = True
                    break
                observed_values.append(parsed)
        if invalid:
            continue
        for field in ("selectedAvailability", "selected_availability"):
            if field in injury and injury.get(field) not in (None, ""):
                try:
                    parsed = _injury_parse_time(
                        injury.get(field), f"{source_label} {field}")
                except (TypeError, ValueError) as error:
                    reject("malformed_selected_availability", field=field,
                           value=str(injury.get(field)), error=str(error))
                    invalid = True
                    break
                if parsed > now:
                    reject("selected_availability_after_cutoff", field=field,
                           value=parsed.isoformat(),
                           cutoff=now.isoformat())
                    invalid = True
                    break
                availability_values.append(parsed)
        if invalid:
            continue
        if published_dt > now:
            reject("future_publication", value=published_text,
                   cutoff=now.isoformat())
            continue

        raw_status = (injury.get("rawStatus")
                      if injury.get("rawStatus") not in (None, "")
                      else injury.get("status"))
        if raw_status is None or not str(raw_status).strip():
            reject("missing_status")
            continue

        attribution = _injury_team_attribution(
            injury, game=games_by_id.get(game_id),
            person=people.get(player_id) or {}, team_ids=team_ids,
            legacy=True)
        if not attribution["eligible"]:
            reject("team_attribution_mismatch",
                   attribution=attribution["attribution"],
                   attributionReason=attribution["reason"],
                   team=injury.get("team"),
                   playerTeam=attribution.get("playerTeam"),
                   playerTeamSource=attribution.get("playerTeamSource"),
                   gameSides=attribution.get("gameSides"),
                   detail=attribution.get("detail"))
            continue

        entry = dict(injury)
        entry["status"] = (injury.get("status")
                           if injury.get("status") not in (None, "")
                           else raw_status)
        if not entry.get("rawStatus"):
            entry["rawStatus"] = str(raw_status)
        entry["statusPublishedAt"] = published_text
        entry["publishedAt"] = published_text
        if observed_values:
            entry["observedAt"] = max(observed_values).isoformat()
        all_availability = [published_dt] + observed_values + availability_values
        if observed_values or availability_values:
            entry["selectedAvailability"] = max(all_availability).isoformat()
        entry["statusSource"] = (injury.get("statusSource")
                                 or default_status_source)
        entry["legacy"] = True
        entry["legacySource"] = source_label
        entry.setdefault(
            "provenance",
            ("legacy_cached_status_observed_at_declared"
             if observed_values else
             "legacy_cached_status_published_only_fallback"))
        entry["teamAttribution"] = attribution["attribution"]
        entry["teamAttributionProvenance"] = (
            attribution["reason"] or attribution["attribution"])
        if attribution.get("detail"):
            entry["teamAttributionDetail"] = attribution["detail"]
        if attribution.get("playerTeamSource"):
            entry["playerTeamSource"] = attribution["playerTeamSource"]
        put_latest(key, entry)

    info = {
        "source": source_label,
        "rowsKnown": rows_known,
        "rowsEligible": len(accepted),
        "rowsExcluded": len(excluded),
        "excludedByReason": dict(sorted(excluded_by_reason.items())),
        "excludedRows": excluded,
    }
    return accepted, info


def _resolve_durable_refresh_injuries(db, now, *, games_by_id, team_ids,
                                      people):
    """Resolve cutoff-visible durable editions with D15 team eligibility."""
    origin_iso = now.astimezone(timezone.utc).isoformat()
    snapshot = injury_report_history.status_as_of(
        db, origin_iso, availability="strict", include_legacy=False)
    replay_map, replay_provenance = injury_report_history.replay_injuries_at(
        db, origin_iso, availability="strict", include_legacy=False)
    raw_status_by_key = {
        (str(item.get("gameId")), str(item.get("playerId"))):
            item.get("rawStatus") or item.get("normalizedStatus")
            or item.get("status")
        for item in snapshot.get("statuses") or ()
        if isinstance(item, dict)
    }
    selected = {}
    excluded = []
    excluded_by_reason = defaultdict(int)
    keys = set()
    for key, entry in (replay_map or {}).items():
        key = (str(key[0]), str(key[1]))
        keys.add(key)
        if not isinstance(entry, dict):
            excluded.append({
                "gameId": key[0], "playerId": key[1],
                "source": "durable_edition", "reason": "malformed_durable_entry"})
            excluded_by_reason["malformed_durable_entry"] += 1
            continue
        item = dict(entry)
        if not item.get("ambiguous") and not item.get("cleared"):
            raw_status = raw_status_by_key.get(key)
            if raw_status not in (None, ""):
                item["status"] = raw_status
            attribution = _injury_team_attribution(
                item, game=games_by_id.get(key[0]),
                person=people.get(key[1]) or {}, team_ids=team_ids,
                legacy=False)
            if not attribution["eligible"]:
                excluded.append({
                    "gameId": key[0], "playerId": key[1],
                    "source": "durable_edition",
                    "reason": "team_attribution_mismatch",
                    "attribution": attribution["attribution"],
                    "attributionReason": attribution["reason"],
                    "team": item.get("team"),
                    "playerTeam": attribution.get("playerTeam"),
                    "playerTeamSource": attribution.get("playerTeamSource"),
                    "gameSides": attribution.get("gameSides"),
                    "detail": attribution.get("detail"),
                })
                excluded_by_reason["team_attribution_mismatch"] += 1
                continue
            item["teamAttribution"] = attribution["attribution"]
            item["teamAttributionProvenance"] = (
                attribution["reason"] or attribution["attribution"])
            if attribution.get("detail"):
                item["teamAttributionDetail"] = attribution["detail"]
            if attribution.get("playerTeamSource"):
                item["playerTeamSource"] = attribution["playerTeamSource"]
        elif item.get("ambiguous"):
            item["teamAttribution"] = "canonical_ambiguity"
        else:
            item["teamAttribution"] = "canonical_clear"
        item["durableSelection"] = True
        selected[key] = item
    provenance = snapshot.get("provenance") or {}
    info = {
        "source": "durable_edition_ledger",
        "available": bool(replay_map or provenance.get("editionsAvailableAtOrigin")),
        "status": provenance.get("status"),
        "strictPointInTime": bool(provenance.get("strictPointInTime")),
        "editionsKnown": provenance.get("editionsKnown", 0),
        "editionsAvailableAtOrigin": provenance.get(
            "editionsAvailableAtOrigin", 0),
        "editionsUsed": provenance.get("editionsUsed", 0),
        "rowsAvailable": len(replay_map or {}),
        "rowsSelected": len(selected),
        "rowsExcluded": len(excluded),
        "excludedByReason": dict(sorted(excluded_by_reason.items())),
        "excludedRows": excluded,
        "selectedKeys": [[game_id, player_id]
                         for game_id, player_id in sorted(selected)],
        "replayProvenance": {
            key: replay_provenance.get(key)
            for key in ("policyVersion", "policy", "mode", "origin",
                        "availability", "status", "strictPointInTime",
                        "authoritative", "legacyInputsIgnored",
                        "latestOnlyInputsUsed", "liveStatusUsed",
                        "rowsKnown", "ambiguousRows", "clearRows")
            if key in (replay_provenance or {})
        },
    }
    return selected, keys, info


def _merge_refresh_injury_layers(durable_selected, durable_keys,
                                 legacy_maps):
    """Merge durable selection with validated legacy fallback per game/player."""
    merged = dict(durable_selected)
    superseded = {}
    legacy_selected = {}
    for source_label, legacy_map in legacy_maps:
        superseded.setdefault(source_label, [])
        for key, entry in (legacy_map or {}).items():
            if key in durable_keys:
                superseded[source_label].append({
                    "gameId": key[0], "playerId": key[1],
                    "source": source_label,
                    "reason": "superseded_by_durable_edition",
                    "status": entry.get("status"),
                    "statusPublishedAt": entry.get("statusPublishedAt"),
                    "durableStatus": (durable_selected.get(key) or {}).get(
                        "status"),
                    "durablePublishedAt": (durable_selected.get(key) or {}).get(
                        "publishedAt"),
                })
                continue
            existing = legacy_selected.get(key)
            if existing is None:
                legacy_selected[key] = entry
                continue
            try:
                existing_dt = _injury_parse_time(
                    existing.get("statusPublishedAt"), "existing legacy")
                new_dt = _injury_parse_time(
                    entry.get("statusPublishedAt"), "candidate legacy")
            except (TypeError, ValueError):
                legacy_selected[key] = entry
                continue
            if new_dt >= existing_dt:
                legacy_selected[key] = entry
    merged.update(legacy_selected)
    return merged, legacy_selected, superseded


def _canonical_live_injury_entry(row, view, *, now):
    published_dt = _injury_parse_time(
        row.get("statusPublishedAt") or view.get("publishedAt"),
        "canonical injury publication")
    observed_raw = view.get("observedAt")
    observed_dt = _injury_optional_time(observed_raw, "canonical observation")
    entry = {
        "status": row.get("status"),
        "rawStatus": row.get("status"),
        "statusSource": (row.get("statusSource")
                         or view.get("source") or "NBA_INJURY_REPORT"),
        "statusPublishedAt": published_dt.isoformat(),
        "publishedAt": published_dt.isoformat(),
        "team": row.get("team"),
        "detail": row.get("detail"),
        "editionId": view.get("editionId"),
        "source": view.get("source"),
        "observedAt": observed_dt.isoformat() if observed_dt else None,
        "selectedAvailability": (
            max(published_dt, observed_dt).isoformat()
            if observed_dt else published_dt.isoformat()),
        "provenance": "report_edition_listing_canonical_live_view",
        "legacy": False,
        "cleared": False,
        "derived": False,
        "ambiguous": bool(row.get("ambiguous")),
        "intraEditionConflict": bool(row.get("intraEditionConflict")),
        "ambiguousStatuses": row.get("ambiguousStatuses") or [],
        "sameTimeConflict": bool(row.get("sameTimeConflict")),
    }
    if observed_dt is None:
        entry.pop("observedAt", None)
    return entry


def _assemble_refresh_injuries(*, now, durable_selected, durable_keys,
                               durable_info, cache_map, cache_info,
                               archive_map, archive_info, games_by_id,
                               team_ids, people, canonical_view=None,
                               live_official=None, live_submitted=None,
                               live_report_dt=None, live_edition=None, live_observed=None, live_source="NBA_INJURY_REPORT",
                               live_provenance=(
                                   "live_only_official_report_persistence_failed")):
    """Combine durable selection, validated legacy fallback and live reports.

    Durable ledger selections supersede cached/archive rows per game/player.
    Cached/archive rows are considered only when no cutoff-visible durable
    selection exists for that key. A freshly fetched official report may gate
    the requested forecast with explicit live-only provenance when persistence
    fails and it is genuinely newer than the selected evidence.
    """
    merged, legacy_selected, superseded = _merge_refresh_injury_layers(
        durable_selected, durable_keys,
        [("future_injuries_cache", cache_map),
         ("archive_reports", archive_map)])
    previous = dict(merged)
    live_stats = {
        "applied": False,
        "canonicalEditionView": False,
        "liveOnly": False,
        "rowsApplied": 0,
        "derivedClears": 0,
        "publishedAt": None,
        "excludedByReason": {},
        "excludedRows": [],
    }

    def reject_live(key, reason, **details):
        record = {
            "gameId": key[0], "playerId": key[1],
            "source": "live_official_report", "reason": reason, **details,
        }
        live_stats["excludedRows"].append(record)
        counts = live_stats["excludedByReason"]
        counts[reason] = counts.get(reason, 0) + 1

    if canonical_view is not None:
        view = canonical_view.get("view") or {}
        edition_id = canonical_view.get("editionId")
        try:
            published_dt = _injury_parse_time(
                canonical_view.get("publishedAt")
                or view.get("publishedAt"), "canonical publication")
        except (TypeError, ValueError):
            published_dt = now.astimezone(timezone.utc)
        published_text = published_dt.isoformat()
        official = {}
        for raw_key, row in (canonical_view.get("official") or {}).items():
            key = (str(raw_key[0]), str(raw_key[1]))
            if not isinstance(row, dict):
                reject_live(key, "malformed_canonical_live_row")
                continue
            attribution = _injury_team_attribution(
                row, game=games_by_id.get(key[0]),
                person=people.get(key[1]) or {}, team_ids=team_ids,
                legacy=False)
            if not attribution["eligible"]:
                reject_live(
                    key, "team_attribution_mismatch",
                    attribution=attribution["attribution"],
                    attributionReason=attribution["reason"],
                    detail=attribution.get("detail"))
                continue
            entry = _canonical_live_injury_entry(row, view, now=now)
            published_dt_row = _injury_parse_time(
                entry.get("statusPublishedAt"), "canonical row publication")
            existing = merged.get(key)
            if existing is not None:
                existing_dt = _injury_optional_time(
                    existing.get("statusPublishedAt")
                    or existing.get("publishedAt"), "existing publication")
                if existing_dt is not None and published_dt_row < existing_dt:
                    reject_live(
                        key, "canonical_edition_older_than_existing_selection",
                        canonicalPublishedAt=published_dt_row.isoformat(),
                        existingPublishedAt=existing_dt.isoformat())
                    continue
            entry["teamAttribution"] = attribution["attribution"]
            entry["teamAttributionProvenance"] = (
                attribution["reason"] or attribution["attribution"])
            if attribution.get("detail"):
                entry["teamAttributionDetail"] = attribution["detail"]
            if attribution.get("playerTeamSource"):
                entry["playerTeamSource"] = attribution["playerTeamSource"]
            entry["canonicalLiveSelection"] = True
            entry["durableSelection"] = True
            official[key] = entry
        submitted_raw = canonical_view.get("submitted") or set()
        # Submitted pairs are (game, team); match team abbreviations by case.
        submitted_pairs = {(str(value[0]), str(value[1]))
                           for value in submitted_raw}
        for key, old in previous.items():
            game, pid = key
            if key in official:
                continue
            old_status = str(old.get("rawStatus") or old.get("status") or "")
            if old_status.strip().casefold() == injury_report_history.CLEAR_STATUS:
                continue
            old_dt = _injury_optional_time(
                old.get("statusPublishedAt") or old.get("publishedAt"),
                "existing publication")
            if old_dt is None or old_dt >= published_dt:
                continue
            team = old.get("team") or (people.get(pid) or {}).get("team")
            if not team:
                continue
            pair = None
            for cand in (str(team), str(team).upper()):
                if (game, cand) in submitted_pairs:
                    pair = cand
                    break
            if pair is None:
                for abbr, tid in (team_ids or {}).items():
                    if (str(tid) == str(team) or str(abbr).upper()
                            == str(team).upper()):
                        for cand in (str(abbr), str(abbr).upper()):
                            if (game, cand) in submitted_pairs:
                                pair = cand
                                break
                    if pair is not None:
                        break
            if pair is None:
                continue
            blocked, reasons = injury_report_history.clearance_blocked(
                canonical_view, game, pair, pid,
                prior_raw_player=old.get("rawPlayer"),
                prior_detail=old.get("detail"),
                prior_names=((people.get(pid) or {}).get("name"),))
            if blocked:
                reject_live(key, "ambiguous_omission_clearance", evidence=reasons)
                continue
            official[key] = {
                "status": injury_report_history.CLEAR_STATUS,
                "rawStatus": injury_report_history.CLEAR_STATUS,
                "normalizedStatus": injury_report_history.CLEAR_STATUS,
                "statusSource": view.get("source") or live_source,
                "statusPublishedAt": published_text,
                "publishedAt": published_text,
                "observedAt": view.get("observedAt"),
                "selectedAvailability": max(
                    published_dt,
                    _injury_optional_time(view.get("observedAt"),
                                          "canonical observation")
                    or published_dt).isoformat(),
                "team": team,
                "detail": None,
                "editionId": None,
                "clearingEditionId": edition_id,
                "clearingEligibleSubmission": True,
                "submissionStatus": "submitted",
                "source": view.get("source") or live_source,
                "sourceEditionId": view.get("sourceEditionId") or "",
                "contentSha256": None,
                "observationCount": 0,
                "cleared": True,
                "derived": True,
                "derivedFrom": injury_report_history.CLEAR_BASIS,
                "ambiguous": False,
                "sameTimeConflict": False,
                "legacy": False,
                "liveOnly": False,
                "canonicalLiveSelection": True,
                "durableSelection": True,
                "provenance": (
                    "canonical_edition_submission_omits_legacy_listing"),
                "priorEditionId": old.get("editionId"),
                "priorStatus": old.get("rawStatus") or old.get("status"),
                "priorNormalizedStatus": old.get("normalizedStatus"),
                "priorPublishedAt": (
                    old_dt.isoformat() if old_dt is not None else None),
                "priorPlayerTeam": old.get("team"),
                "priorContentSha256": old.get("contentSha256"),
            }
            if official[key].get("observedAt") is None:
                official[key].pop("observedAt", None)
        merged.update(official)
        live_stats.update({
            "applied": bool(official) or bool(canonical_view.get("submitted")),
            "canonicalEditionView": True,
            "liveOnly": False,
            "rowsApplied": len(official),
            "derivedClears": sum(
                1 for entry in official.values() if entry.get("derived")),
            "publishedAt": published_text,
        })
    elif live_official is not None and (live_observed is None or live_observed <= now):
        observed = live_observed or now
        try:
            published_dt = _injury_parse_time(
                live_report_dt if live_report_dt is not None else now,
                "live report publication")
        except (TypeError, ValueError):
            published_dt = now.astimezone(timezone.utc)
        published_text = published_dt.isoformat()
        submitted_raw = live_submitted or set()
        submitted_pairs = {(str(value[0]), str(value[1]))
                           for value in submitted_raw}
        applied_keys = set()
        for raw_key, row in (live_official or {}).items():
            key = (str(raw_key[0]), str(raw_key[1]))
            if not isinstance(row, dict):
                reject_live(key, "malformed_live_report_row")
                continue
            try:
                row_published = _injury_parse_time(
                    row.get("statusPublishedAt")
                    or row.get("publishedAt") or published_dt,
                    "live report row publication")
            except (TypeError, ValueError) as error:
                reject_live(key, "malformed_live_report_publication_time",
                            error=str(error))
                continue
            if row_published > now:
                reject_live(key, "live_report_publication_after_cutoff",
                            value=row_published.isoformat(),
                            cutoff=now.isoformat())
                continue
            attribution = _injury_team_attribution(
                row, game=games_by_id.get(key[0]),
                person=people.get(key[1]) or {}, team_ids=team_ids,
                legacy=False)
            if not attribution["eligible"]:
                reject_live(
                    key, "team_attribution_mismatch",
                    attribution=attribution["attribution"],
                    attributionReason=attribution["reason"],
                    detail=attribution.get("detail"))
                continue
            existing = merged.get(key)
            if existing is not None:
                existing_dt = _injury_optional_time(
                    existing.get("statusPublishedAt")
                    or existing.get("publishedAt"), "existing publication")
                if existing_dt is not None and row_published <= existing_dt:
                    reject_live(
                        key, "live_report_not_newer_than_existing_evidence",
                        livePublishedAt=row_published.isoformat(),
                        existingPublishedAt=existing_dt.isoformat())
                    continue
            entry = dict(row)
            entry["statusPublishedAt"] = row_published.isoformat()
            entry["publishedAt"] = row_published.isoformat()
            entry["observedAt"] = observed.astimezone(timezone.utc).isoformat()
            entry["selectedAvailability"] = max(
                row_published, observed.astimezone(timezone.utc)).isoformat()
            entry["statusSource"] = (
                row.get("statusSource") or live_source)
            entry["provenance"] = live_provenance
            entry["legacy"] = False
            entry["liveOnly"] = True
            entry["durableSelection"] = False
            entry["teamAttribution"] = attribution["attribution"]
            entry["teamAttributionProvenance"] = (
                attribution["reason"] or attribution["attribution"])
            if attribution.get("detail"):
                entry["teamAttributionDetail"] = attribution["detail"]
            if attribution.get("playerTeamSource"):
                entry["playerTeamSource"] = attribution["playerTeamSource"]
            merged[key] = entry
            applied_keys.add(key)
        derived_clears = 0
        for key, old in previous.items():
            game, pid = key
            if key in applied_keys:
                continue
            old_status = str(old.get("rawStatus") or old.get("status") or "")
            if old_status.strip().casefold() == injury_report_history.CLEAR_STATUS:
                continue
            old_dt = _injury_optional_time(
                old.get("statusPublishedAt") or old.get("publishedAt"),
                "existing publication")
            if old_dt is None or old_dt >= published_dt:
                continue
            team = old.get("team") or (people.get(pid) or {}).get("team")
            if not team:
                continue
            pair = None
            for cand in (str(team), str(team).upper()):
                if (game, cand) in submitted_pairs:
                    pair = cand
                    break
            if pair is None:
                for abbr, tid in (team_ids or {}).items():
                    if (str(tid) == str(team)
                            or str(abbr).upper() == str(team).upper()):
                        for cand in (str(abbr), str(abbr).upper()):
                            if (game, cand) in submitted_pairs:
                                pair = cand
                                break
                    if pair is not None:
                        break
            if pair is None:
                continue
            blocked, reasons = injury_report_history.clearance_blocked(
                live_edition, game, pair, pid,
                prior_raw_player=old.get("rawPlayer"),
                prior_detail=old.get("detail"),
                prior_names=((people.get(pid) or {}).get("name"),))
            if blocked:
                reject_live(key, "ambiguous_omission_clearance", evidence=reasons)
                continue
            merged[key] = {
                "status": injury_report_history.CLEAR_STATUS,
                "rawStatus": injury_report_history.CLEAR_STATUS,
                "normalizedStatus": injury_report_history.CLEAR_STATUS,
                "statusSource": (live_source or "NBA_INJURY_REPORT"),
                "statusPublishedAt": published_text,
                "publishedAt": published_text,
                "observedAt": observed.astimezone(timezone.utc).isoformat(),
                "selectedAvailability": max(
                    published_dt, observed.astimezone(timezone.utc)).isoformat(),
                "team": team,
                "detail": None,
                "editionId": None,
                "editionIds": [],
                "clearingEditionId": None,
                "clearingEligibleSubmission": True,
                "submissionStatus": "submitted",
                "source": live_source or "NBA_INJURY_REPORT",
                "sourceEditionId": "",
                "contentSha256": None,
                "observationCount": 0,
                "cleared": True,
                "derived": True,
                "derivedFrom": injury_report_history.CLEAR_BASIS,
                "ambiguous": False,
                "sameTimeConflict": False,
                "legacy": False,
                "liveOnly": True,
                "durableSelection": False,
                "provenance": (
                    "live_only_derived_clear_newer_confirmed_team_submission"),
                "priorEditionId": old.get("editionId"),
                "priorStatus": old.get("rawStatus") or old.get("status"),
                "priorNormalizedStatus": old.get("normalizedStatus"),
                "priorPublishedAt": (
                    old_dt.isoformat() if old_dt is not None else None),
                "priorPlayerTeam": old.get("team"),
                "priorContentSha256": old.get("contentSha256"),
            }
            derived_clears += 1
        live_stats.update({
            "applied": bool(applied_keys or derived_clears),
            "canonicalEditionView": False,
            "liveOnly": True,
            "rowsApplied": len(applied_keys),
            "derivedClears": derived_clears,
            "publishedAt": published_text,
        })

    cache_summary = dict(cache_info)
    cache_summary["supersededByDurableCount"] = len(
        superseded.get("future_injuries_cache", []))
    cache_summary["supersededByDurableRows"] = superseded.get(
        "future_injuries_cache", [])
    archive_summary = dict(archive_info)
    archive_summary["supersededByDurableCount"] = len(
        superseded.get("archive_reports", []))
    archive_summary["supersededByDurableRows"] = superseded.get(
        "archive_reports", [])
    selected_rows = []
    for game_id, player_id in sorted(merged):
        entry = merged[(game_id, player_id)]
        if entry.get("liveOnly"):
            source = "live_official_report"
        elif entry.get("legacy"):
            source = entry.get("legacySource") or "legacy_fallback"
        else:
            source = "durable_edition_ledger"
        selected_rows.append({
            "gameId": game_id, "playerId": player_id,
            "status": entry.get("status"),
            "rawStatus": entry.get("rawStatus"),
            "source": source,
            "legacy": bool(entry.get("legacy")),
            "liveOnly": bool(entry.get("liveOnly")),
            "durableSelection": bool(entry.get("durableSelection")),
            "canonicalLiveView": bool(entry.get("canonicalLiveSelection")),
            "editionId": entry.get("editionId"),
            "clearingEditionId": entry.get("clearingEditionId"),
            "statusSource": entry.get("statusSource"),
            "statusPublishedAt": entry.get("statusPublishedAt"),
            "observedAt": entry.get("observedAt"),
            "selectedAvailability": entry.get("selectedAvailability"),
            "team": entry.get("team"),
            "teamAttribution": entry.get("teamAttribution"),
            "teamAttributionProvenance": entry.get(
                "teamAttributionProvenance"),
            "cleared": bool(entry.get("cleared")),
            "ambiguous": bool(entry.get("ambiguous")),
            "provenance": entry.get("provenance"),
        })
    durable_rows = sum(
        1 for row in selected_rows
        if row["source"] == "durable_edition_ledger")
    legacy_rows = sum(1 for row in selected_rows if row["legacy"])
    live_only_rows = sum(1 for row in selected_rows if row["liveOnly"])
    excluded_rows = []
    excluded_rows.extend(durable_info.get("excludedRows") or [])
    excluded_rows.extend(cache_summary.get("excludedRows") or [])
    excluded_rows.extend(archive_summary.get("excludedRows") or [])
    excluded_rows.extend(cache_summary.get("supersededByDurableRows") or [])
    excluded_rows.extend(archive_summary.get("supersededByDurableRows") or [])
    excluded_rows.extend(live_stats.get("excludedRows") or [])
    selection = {
        "policyVersion": INJURY_REFRESH_SELECTION_POLICY,
        "cutoff": now.astimezone(timezone.utc).isoformat(),
        "durableEdition": durable_info,
        "legacyCache": cache_summary,
        "archiveReports": archive_summary,
        "liveOfficial": live_stats,
        "selectedRows": len(selected_rows),
        "durableSelectedRows": durable_rows,
        "legacySelectedRows": legacy_rows,
        "liveOnlySelectedRows": live_only_rows,
        "selected": selected_rows,
        "excludedRows": excluded_rows,
        "exclusionsByReason": {
            reason: sum(1 for row in excluded_rows
                        if row.get("reason") == reason)
            for reason in sorted({row.get("reason")
                                  for row in excluded_rows
                                  if row.get("reason")})
        },
    }
    durable_backed = bool(
        durable_rows > 0 and legacy_rows == 0 and live_only_rows == 0)
    return merged, selection, durable_backed


@contextmanager
def _savepoint(db, name):
    """Nest a transaction savepoint so a failed write leaves no partial rows."""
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


def _save_appearances(db, rows, issued, *, verified_backdated=False, source=None,
                      merge_periods=True):
    """Store appearance observations with durable interval revisions.

    Delegates to the shared revision store: forward corrections close the
    prior current version, exact same-observation duplicates are idempotent,
    unverified backdated imports are rejected with an audit row, verified
    backdated vintages insert or extend a real historical interval, and
    same-timestamp differing bodies are rejected explicitly.

    Before writing, the observation time is canonicalized and the predecessor
    applicable at that instant is resolved with its provenance.  Reconciliation
    inherits only verified fields from that predecessor (never from a later
    current row), so a verified backdated observation cannot acquire future
    discipline, starter, period, closing or box corrections and a first
    historical observation has no invented predecessor.
    """
    if merge_periods and rows:
        rows = list(rows or ())
        if rows:
            issued_canonical = revision_store.canonical_timestamp(
                issued, "issued")
            resolver = revision_store.RevisionResolver(
                db, kinds=(revision_store.APPEARANCE,))
            merged_rows = []
            for row in rows:
                if (not isinstance(row, dict)
                        or "game" not in row or "player" not in row):
                    merged_rows.append(row)
                    continue
                verified_observation = revision_store.is_verified_observation(
                    source, verified_backdated, row)
                resolved = revision_store.resolve_observation_predecessor(
                    db, revision_store.APPEARANCE, str(row.get("game")),
                    str(row.get("player")), issued_canonical, resolver=resolver)
                predecessor = (resolved.get("body")
                               if resolved.get("available") else None)
                if (resolved.get("available")
                        and resolved.get("current") is False
                        and not verified_observation):
                    # Leave raw unverified backdated input intact so the
                    # writer's rejection audit records the exact incoming row.
                    merged_rows.append(row)
                    continue
                if isinstance(predecessor, dict):
                    row, _report = final_coverage.reconcile_row(
                        predecessor, row, old_provenance=resolved,
                        observed_at=issued_canonical)
                merged_rows.append(row)
            rows = merged_rows
    try:
        with _savepoint(db, "save_appearances"):
            return revision_store.save_appearances(
                db, rows, issued, verified_backdated=verified_backdated,
                source=source)
    except (revision_store.RevisionConflictError,
            revision_store.BackdatedRevisionError) as error:
        revision_store.record_exception_audit(db, error)
        raise


def _save_team_games(db, rows, issued, *, verified_backdated=False, source=None):
    """Store team context rows with point-in-time revision history."""
    return revision_store.save_team_games(
        db, rows, issued, verified_backdated=verified_backdated, source=source)


def _period_archive_complete(imported):
    """Return true only for current-version, complete period archive metadata."""
    return period_model.period_archive_complete(imported)


def _closing_archive_complete(imported):
    """Return true only for current-version, non-empty, complete closing metadata."""
    if not isinstance(imported, dict):
        return False
    if imported.get("closingFeatureVersion") != closing_model.CLOSING_FEATURE_VERSION:
        return False
    if imported.get("closingVersion") != closing_model.CLOSING_VERSION:
        return False
    closing_rows = imported.get("closingRows")
    if not isinstance(closing_rows, int) or isinstance(closing_rows, bool) or closing_rows <= 0:
        return False
    coverage = imported.get("closingCoverage")
    if not isinstance(coverage, dict):
        return False
    if coverage.get("featureVersion") != closing_model.CLOSING_FEATURE_VERSION:
        return False
    if not coverage.get("reconciledGames"):
        return False
    if coverage.get("incompleteGames"):
        return False
    return True


def _decode_closing_body(blob):
    if isinstance(blob, dict):
        return blob
    try:
        return json.loads(gzip.decompress(bytes(blob)))
    except Exception:
        try:
            return json.loads(bytes(blob))
        except Exception:
            return {}


def _mirror_closing_error_to_feature_revisions(db, error):
    """Record a matching A13b feature-revision audit row for an A02b error.

    The unified closing store keeps the A02b closing-evidence sidecars as the
    authoritative legacy/current writer and mirrors every accepted version into
    the A13b generic feature_revisions sidecar.  When A02b rejects a conflict or
    backdated observation, its audit row is recorded under closing_evidence_*;
    this helper also records the corresponding feature_revisions audit row so
    consumers of either store see the same rejection.
    """
    from . import closing_revisions
    try:
        feature_revisions.ensure_schema(db)
        if isinstance(error, closing_revisions.ClosingEvidenceConflictError):
            fre = feature_revisions.FeatureRevisionConflictError(
                str(error), kind=feature_revisions.CLOSING,
                game=error.game, subject="",
                feature_version=(error.feature_version
                                 or closing_model.CLOSING_FEATURE_VERSION),
                source=error.incoming_source or closing_model.CLOSING_SOURCE,
                known_from=error.known_from,
                existing_sha256=error.existing_sha256,
                incoming_sha256=error.incoming_sha256,
                existing_body=error.existing_body,
                incoming_body=error.incoming_body,
                existing_source=error.existing_source,
                incoming_source=error.incoming_source,
                resolution=(error.resolution
                            or "rejected_same_timestamp_conflict"),
                detail=error.detail)
            feature_revisions.record_exception_audit(db, fre)
            return fre
        if isinstance(error, closing_revisions.ClosingEvidenceBackdatedError):
            body = error.incoming_body
            digest = (feature_revisions.body_digest(body)
                      if isinstance(body, dict)
                      else error.incoming_sha256)
            fre = feature_revisions.FeatureBackdatedRevisionError(
                str(error), kind=feature_revisions.CLOSING,
                game=error.game, subject="",
                feature_version=(error.feature_version
                                 or closing_model.CLOSING_FEATURE_VERSION),
                source=error.source, known_from=error.known_from,
                current_known_from=error.current_known_from,
                body_sha256=digest, incoming_body=body,
                reason=error.reason or "unverified_backdated_import",
                detail=error.detail)
            feature_revisions.record_exception_audit(db, fre)
            return fre
    except Exception:
        return None
    return None


def _sync_closing_feature_revisions(db, games):
    """Mirror A02b closing versions into the A13b feature_revisions sidecar.

    This keeps both revision stores consistent: A02b owns the compatibility
    closing_evidence table plus closing_evidence_meta/revisions/coverage audit,
    while A13b readers (service.load_closing_evidence/closing_evidence_history)
    resolve the same interval versions from feature_revisions.
    """
    from . import closing_revisions
    if not games:
        return 0
    feature_revisions.ensure_schema(db)
    normalized_games = sorted({str(game) for game in games})
    count = 0
    for game in normalized_games:
        metas = db.execute(
            """SELECT game,feature_version,known_from,known_until,date,season,
                      status,reason,branch,available_from,observed_at,
                      body_sha256,revision_id,source,source_revision,
                      observation_type,availability_assumption,verified,
                      backdated,legacy_blank,denominator,quality,recorded_at
               FROM closing_evidence_meta WHERE game=?""", (game,)).fetchall()
        if not metas:
            continue
        revision_bodies = {}
        for fver, known_from, blob in db.execute(
                """SELECT feature_version,known_from,body
                   FROM closing_evidence_revisions WHERE game=?""", (game,)):
            revision_bodies[(str(fver), closing_revisions.normalize_known_from(known_from))] = blob
        current_rows = {}
        for fver, avail, blob in db.execute(
                """SELECT feature_version,available_from,body
                   FROM closing_evidence WHERE game=?""", (game,)):
            current_rows.setdefault(str(fver), []).append((avail, blob))
        for row in metas:
            (m_game, m_version, known_from, known_until, day, season, status,
             reason, branch, available_from, observed_at, body_sha256,
             revision_id, source, source_revision, observation_type,
             availability_assumption, verified, backdated, legacy_blank,
             denominator, quality, recorded_at) = row
            version = str(m_version)
            normalized_start = closing_revisions.normalize_known_from(known_from)
            normalized_until = (closing_revisions.normalize_known_from(known_until)
                                if known_until else None)
            blob = revision_bodies.get((version, normalized_start))
            if blob is None:
                candidates = current_rows.get(version) or []
                for avail, candidate_blob in candidates:
                    avail_norm = closing_revisions.normalize_known_from(avail)
                    if avail_norm == normalized_start or known_until is None:
                        blob = candidate_blob
                        if avail_norm == normalized_start:
                            break
            if blob is None:
                continue
            body = _decode_closing_body(blob)
            if not isinstance(body, dict):
                continue
            source_name = (source or body.get("source")
                           or closing_model.CLOSING_SOURCE)
            dkey = feature_revisions.definition_key_for(
                feature_revisions.CLOSING, body, None)
            digest = feature_revisions.body_digest(body)
            existing = db.execute(
                """SELECT legacy,available_basis,evidence_quality,
                          retrospective_approximation,observed_at,source_revision,
                          revision_id,recorded_at
                   FROM feature_revisions
                   WHERE kind=? AND game=? AND subject='' AND feature_version=?
                     AND source=? AND definition_key=? AND available_from=?""",
                (feature_revisions.CLOSING, game, version, source_name, dkey,
                 normalized_start)).fetchone()
            try:
                decoded_quality = (json.loads(quality)
                                   if isinstance(quality, str) and quality.strip().startswith(('{', '['))
                                   else quality)
            except Exception:
                decoded_quality = quality
            if decoded_quality is not None and not isinstance(decoded_quality, str):
                decoded_quality = json.dumps(decoded_quality, sort_keys=True,
                                             separators=(",", ":"))
            observed_type = str(observation_type or "observed")
            if existing is not None and int(existing[0] or 0):
                legacy = 1
                basis = existing[1] or availability_assumption or "legacy_observation"
                evidence_quality = existing[2] or "date_level_approximation"
                retro = int(existing[3] if existing[3] is not None else 1)
            else:
                legacy = int(bool(legacy_blank))
                basis = (availability_assumption
                         or ("explicit_revision_availability"
                             if observed_type in {"observed", "observed_archive_import"}
                             else "retrospective_proxy"))
                evidence_quality = (decoded_quality
                                    or ("recorded_observation"
                                        if observed_type in {"observed", "observed_archive_import"}
                                        else "unknown"))
                retro = int(legacy or observed_type == "retrospective_proxy")
            revision = (existing[6] if existing is not None and existing[6]
                        else (revision_id
                              or feature_revisions.revision_identity(
                                  feature_revisions.CLOSING, game, "", version,
                                  source_name, dkey, normalized_start, digest)))
            recorded = (existing[7] if existing is not None and existing[7]
                        else (recorded_at or feature_revisions._utc_now()))
            observed_value = (existing[4] if existing is not None and existing[4]
                              else observed_at)
            source_rev = (existing[5] if existing is not None and existing[5]
                          else source_revision)
            db.execute(
                """INSERT INTO feature_revisions
                   (kind,game,subject,feature_version,source,definition_key,
                    available_from,available_until,date,body_sha256,revision_id,
                    body,observed_at,computed_at,available_basis,
                    evidence_quality,legacy,retrospective_approximation,
                    verified_backdated,source_revision,recorded_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(kind,game,subject,feature_version,source,
                               definition_key,available_from) DO UPDATE SET
                     available_until=excluded.available_until,
                     date=excluded.date, body_sha256=excluded.body_sha256,
                     revision_id=excluded.revision_id, body=excluded.body,
                     observed_at=excluded.observed_at,
                     verified_backdated=excluded.verified_backdated,
                     source_revision=excluded.source_revision,
                     recorded_at=excluded.recorded_at,
                     available_basis=CASE WHEN feature_revisions.legacy=1
                         THEN feature_revisions.available_basis
                         ELSE excluded.available_basis END,
                     evidence_quality=CASE WHEN feature_revisions.legacy=1
                         THEN feature_revisions.evidence_quality
                         ELSE excluded.evidence_quality END,
                     retrospective_approximation=CASE WHEN feature_revisions.legacy=1
                         THEN feature_revisions.retrospective_approximation
                         ELSE excluded.retrospective_approximation END""",
                (feature_revisions.CLOSING, game, "", version, source_name,
                 dkey, normalized_start, normalized_until, day, digest,
                 revision, blob, observed_value, None, basis, evidence_quality,
                 legacy, retro, int(bool(backdated)), source_rev, recorded))
            try:
                feature_revisions._upsert_coverage(
                    db, {
                        "kind": feature_revisions.CLOSING, "game": game,
                        "subject": "", "feature_version": version,
                        "source": source_name, "definition_key": dkey,
                        "available_from": normalized_start,
                        "legacy": legacy,
                        "retrospective_approximation": retro,
                    }, updated_at=recorded)
            except Exception:
                pass
            count += 1
    return count


def _save_closing_evidence(db, evidence, issued, *, source=None,
                           observed_at=None,
                           observation_type="observed_archive_import",
                           verified_backdated=False,
                           availability_assumption=None,
                           expected_feature_version=None,
                           denominator=None, quality=None,
                           dry_run=False,
                           label_unverified_backdated=False,
                           return_details=False,
                           available_basis=None, evidence_quality=None,
                           retrospective_approximation=None,
                           definition_key=None):
    """Persist closing evidence in both coordinated revision stores.

    A02b's closing_revisions store owns the compatibility closing_evidence
    table plus closing_evidence_meta/revisions/coverage/conflict/rejection
    audit.  Accepted versions are mirrored into the A13b feature_revisions
    sidecar (same bodies/intervals) so A13b readers and expiry/provenance
    contracts observe identical as-of history.  A02b conflict/backdated errors
    also record the matching A13b audit row before being re-raised.
    """
    from . import closing_revisions
    expected = (closing_model.CLOSING_FEATURE_VERSION
                if expected_feature_version is None else expected_feature_version)
    # Preserve A13b optional classification parameters when callers provide
    # them; the A02b writer exposes denominator/quality directly.
    if denominator is None and retrospective_approximation is not None:
        pass
    try:
        summary = closing_revisions.save_closing_evidence(
            db, evidence, issued, source=source or closing_model.CLOSING_SOURCE,
            observed_at=observed_at, observation_type=observation_type,
            verified_backdated=verified_backdated,
            availability_assumption=availability_assumption,
            expected_feature_version=expected,
            denominator=denominator, quality=(quality if quality is not None else evidence_quality),
            dry_run=dry_run,
            label_unverified_backdated=label_unverified_backdated,
            return_details=return_details)
    except (closing_revisions.ClosingEvidenceConflictError,
            closing_revisions.ClosingEvidenceBackdatedError) as error:
        mirrored = _mirror_closing_error_to_feature_revisions(db, error)
        if mirrored is not None:
            try:
                error.feature_revision_error = mirrored
            except Exception:
                pass
        raise
    if not dry_run and evidence:
        games = []
        for item in evidence:
            if not isinstance(item, dict):
                continue
            if item.get("featureVersion") != expected:
                continue
            game = item.get("game")
            if game is not None and str(game) != "None":
                games.append(str(game))
        if games:
            _sync_closing_feature_revisions(db, games)
    return summary


def load_closing_evidence(db, *, as_of=None, feature_version=None, game=None,
                          source=None, definition_key=None, all_sources=False):
    """Read closing evidence through the shared point-in-time resolver."""
    version = feature_version or closing_model.CLOSING_FEATURE_VERSION
    resolver = feature_revisions.FeatureRevisionResolver(
        db, kinds=(feature_revisions.CLOSING,), feature_version=version,
        source=source, definition_key=definition_key)
    if game is not None:
        entry = resolver.resolve(feature_revisions.CLOSING, str(game), "",
                                 as_of=as_of, feature_version=version,
                                 source=source, definition_key=definition_key,
                                 all_sources=all_sources)
        return entry
    return resolver.resolved_series(
        feature_revisions.CLOSING, as_of=as_of, feature_version=version,
        source=source, definition_key=definition_key, all_sources=all_sources)


def closing_evidence_history(db, game, *, feature_version=None, source=None,
                             definition_key=None):
    return feature_revisions.feature_history(
        db, feature_revisions.CLOSING, str(game), "",
        feature_version=feature_version or closing_model.CLOSING_FEATURE_VERSION,
        source=source, definition_key=definition_key)


def _record_feature_revision_import_error(db, error):
    """Persist a feature-revision audit row without partial season writes.

    When an outer season savepoint rolled back (the integrated retention
    slice), the audit row is re-recorded here.  Without an outer savepoint the
    writer's audit row is still in the current transaction together with any
    partial appearance/team writes; roll those back before re-recording the
    explicit audit evidence and committing it.
    """
    if not isinstance(error, feature_revisions.FeatureRevisionError):
        return None
    had_audit = feature_revisions.has_exception_audit(db, error)
    if had_audit:
        try:
            db.rollback()
        except Exception:
            pass
    result = feature_revisions.record_exception_audit(db, error)
    if result:
        try:
            db.commit()
        except Exception:
            pass
    return result


def _archive_period_complete(imported):
    """Require A02a period metadata completeness when the module is installed."""
    try:
        from . import periods as period_model
    except ImportError:
        return True
    try:
        return period_model.period_archive_complete(imported)
    except Exception:
        return False


def _archive_coverage_settled(db, season):
    """Use A14a archive source observation when installed."""
    try:
        from . import final_coverage
    except ImportError:
        return True
    try:
        return final_coverage.archive_source_settled(db, season)
    except Exception:
        return True


def _archive_period_metadata(rows, issued):
    try:
        from . import periods as period_model
    except ImportError:
        return {}
    coverage = period_model.period_coverage_summary(rows)
    coverage["availableFrom"] = issued
    return {
        "periodFeatureVersion": period_model.PERIOD_FEATURE_VERSION,
        "periodSource": period_model.PERIOD_SOURCE,
        "periodCoverage": coverage,
    }


def _archive_record_success(db, season, rows, team_rows, closing_evidence, now,
                            available_partitions, required_partitions,
                            missing_partitions, diagnostics=None):
    try:
        from . import final_coverage
    except ImportError:
        return None
    kwargs = {}
    if diagnostics is not None:
        kwargs["diagnostics"] = diagnostics
    return final_coverage.record_archive_success(
        db, season=season, rows=rows, team_rows=team_rows,
        closing_evidence=closing_evidence, now=now,
        available_partitions=available_partitions,
        required_partitions=required_partitions,
        missing_partitions=missing_partitions, **kwargs)


def _import_archive(db, seasons, now, archive_dir, offline, same_day_finals):
    reports = {}
    states = []
    issued = now.isoformat()
    required_partitions = list(import_integrity.DEFAULT_REQUIRED_ARCHIVE_PARTITIONS)
    for season in seasons:
        if offline and archive_dir is None:
            continue
        unit_id = f"archive:{season}"
        imported = _get(db, f"archive:{season}")
        if (archive_dir is None and season != max(seasons) and imported and imported.get("teamRows")
                and imported.get("periodCountRows") and _closing_archive_complete(imported)
                and _archive_period_complete(imported)
                and _archive_coverage_settled(db, season)
                and import_integrity.unit_settled(db, unit_id)):
            states.append({**imported, "status": "saved"})
            continue
        available_partitions = []
        missing_partitions = list(required_partitions)
        unit_started = False
        try:
            with sources.archive_files(season, archive_dir) as paths:
                if not paths.get("player_game_logs"):
                    continue
                available_partitions = sorted(str(key) for key in paths)
                missing_partitions = [item for item in required_partitions
                                      if item not in paths]
                with import_integrity.atomic_import_unit(
                        db, unit_id, "archive_season", subject=str(season),
                        now=now, stage="source",
                        required_partitions=required_partitions,
                        available_partitions=available_partitions,
                        missing_partitions=missing_partitions) as unit:
                    unit_started = True
                    try:
                        loaded = sources.load_archive(
                            paths, now, same_day_finals, return_evidence=True,
                            return_diagnostics=True)
                    except TypeError as error:
                        if "return_diagnostics" not in str(error):
                            raise
                        try:
                            loaded = sources.load_archive(
                                paths, now, same_day_finals, return_evidence=True)
                        except TypeError:
                            loaded = sources.load_archive(paths, now, same_day_finals)
                    diagnostics = {}
                    if len(loaded) == 5:
                        (rows, season_reports, team_rows, closing_evidence,
                         diagnostics) = loaded
                    elif len(loaded) == 4:
                        rows, season_reports, team_rows, closing_evidence = loaded
                    else:
                        rows, season_reports, team_rows = loaded
                        closing_evidence = []
                    diagnostics = diagnostics if isinstance(diagnostics, dict) else {}
                    rejected_diagnostics = list(diagnostics.get("rejected") or [])
                    blocked_games = sorted({str(item) for item in
                                            diagnostics.get("blockedGames") or []})
                    provider_files = diagnostics.get("providerFiles") or {}
                    diagnostics_state = None
                    if rejected_diagnostics or blocked_games:
                        diagnostics_state = {
                            "contractVersion": diagnostics.get("contractVersion"),
                            "rejected": rejected_diagnostics,
                            "blockedGames": blocked_games,
                        }
                    unit.set_stage("validate")
                    import_integrity.validate_archive_rows(rows)
                    rows = final_coverage.prepare_archive_rows(rows, team_rows)
                    import_integrity.require_settled_partitions(
                        unit, required=required_partitions,
                        available=available_partitions,
                        missing=missing_partitions, team_rows=team_rows)
                    unit.set_stage("appearances")
                    _save_appearances(db, rows, issued)
                    unit.set_stage("team_games")
                    _save_team_games(db, team_rows, issued)
                    unit.set_stage("closing")
                    _save_closing_evidence(db, closing_evidence, issued)
                    unit.set_stage("injury")
                    injury_stage = import_integrity.ingest_archive_injury_stage(
                        db, paths, now=now)
                    unit.set_stage("coverage")
                    coverage = closing_model.coverage_summary(closing_evidence)
                    coverage["availableFrom"] = issued
                    archive_result = _archive_record_success(
                        db, season, rows, team_rows, closing_evidence, now,
                        available_partitions, required_partitions,
                        missing_partitions, diagnostics=diagnostics_state)
                    if archive_result is not None:
                        missing_partitions = list(archive_result.get(
                            "missingPartitions") or missing_partitions)
                        unit.set_partitions(required=required_partitions,
                                            available=available_partitions,
                                            missing=missing_partitions)
                        if archive_result.get("observationStatus") == "partial":
                            unit.set_outcome("partial")
                    elif diagnostics_state is not None:
                        unit.set_outcome("partial")
                    status = unit.effective_outcome()
                    unit.set_stage("period")
                    period_metadata = _archive_period_metadata(rows, issued)
                    unit.set_stage("metadata")
                    imported = _source(
                        status, season=season, rows=len(rows),
                        quarterRows=sum("quarter" in r for r in rows),
                        periodCountRows=sum("periodCounts" in r for r in rows),
                        closingRows=sum("closing" in r for r in rows),
                        closingVersion=closing_model.CLOSING_VERSION,
                        closingFeatureVersion=closing_model.CLOSING_FEATURE_VERSION,
                        closingSource=closing_model.CLOSING_SOURCE,
                        closingCoverage=coverage,
                        teamRows=len(team_rows), through=max(r["date"] for r in rows))
                    imported.update(period_metadata)
                    imported["injuryHistory"] = {
                        key: injury_stage.get(key) for key in
                        ("status", "editions", "ingested", "duplicates",
                         "conflicts", "dispositions",
                         "conflictExistingEditionIds", "editionIds")
                    }
                    if archive_result is not None:
                        imported["sourceRevision"] = archive_result.get("sourceRevision")
                        imported["finalCoverage"] = {
                            "completeGames": archive_result.get("completeGames"),
                            "incompleteGames": archive_result.get("incompleteGames"),
                            "missingPartitions": missing_partitions,
                        }
                    if diagnostics_state is not None:
                        imported["diagnostics"] = diagnostics_state
                    if provider_files:
                        imported["providerFiles"] = provider_files
                    _put(db, f"archive:{season}", imported)
                    unit.set_counts(row_count=len(rows))
                    unit_metadata = {
                        "season": season, "status": status,
                        "rows": len(rows), "teamRows": len(team_rows),
                        "closingRows": imported.get("closingRows"),
                        "missingPartitions": missing_partitions,
                        "injury": {k: injury_stage.get(k) for k in
                                   ("editions", "ingested", "duplicates",
                                    "conflicts", "dispositions", "status")},
                        "archiveKeys": sorted(imported.keys())}
                    if diagnostics_state is not None:
                        unit_metadata["diagnostics"] = diagnostics_state
                    if provider_files:
                        unit_metadata["providerFiles"] = provider_files
                    unit.set_metadata(
                        unit_metadata,
                        source_revision=(archive_result or {}).get("sourceRevision"),
                        payload_hash=(archive_result or {}).get("payloadHash"))
                    if diagnostics_state is not None:
                        unit.add_provenance("diagnostics", diagnostics_state)
                    unit.add_provenance("season", season)
            reports = _latest_reports(reports, season_reports)
            states.append(imported)
        except Exception as error:
            # Failure provenance is recorded outside the rolled-back unit.
            if not unit_started:
                import_integrity.record_failed_unit(
                    db, unit_id, "archive_season", error, subject=str(season),
                    now=now, stage="source",
                    required_partitions=required_partitions,
                    available_partitions=available_partitions,
                    missing_partitions=missing_partitions)
            try:
                import_integrity.record_exception_audits(db, error)
                import_integrity.record_archive_failure_if_available(
                    db, season, error, now,
                    available_partitions=available_partitions,
                    missing_partitions=missing_partitions,
                    required_partitions=required_partitions)
                import_integrity.commit_own_transaction(db)
            except Exception:
                pass
            states.append(_source("unavailable", season=season, error=str(error)))
    return reports, states


def import_integrity_audit(db):
    """Read-only import-unit retry/provenance diagnostics (A14c)."""
    return import_integrity.audit(db)


def repair_final_coverage(db, game_ids, *, now=None, fetch=None, schedule_games=None,
                          season=None, batch_limit=None):
    """Targeted official-final repair for known games without full-history import.

    Routes through A14a's bounded catch-up only for the selected game ids; no
    archive partition is downloaded or re-imported for an unrelated source.
    """
    from . import final_coverage
    ids = [str(game_id) for game_id in (game_ids or ())]
    if not ids:
        raise ValueError("game_ids must contain at least one game id")
    target_now = now or utc()
    games = list(schedule_games or ())
    if not games:
        try:
            games = final_coverage._schedule_games_from_db(db, season=season)
        except Exception:
            games = []
    normalized = []
    for raw in games:
        try:
            game = final_coverage.normalize_schedule_game(raw)
        except Exception:
            continue
        if game["id"] in ids:
            normalized.append(raw)
    if not normalized:
        # Fall back to persisted coverage identity when the schedule is absent.
        for game_id in ids:
            cov = final_coverage.load_coverage(db, game_id) or {}
            if not cov:
                continue
            normalized.append({
                "id": game_id, "date": cov.get("date"),
                "tipoff": cov.get("tipoff"), "week": cov.get("week"),
                "status": cov.get("scheduled_status") or 0,
                "state": cov.get("schedule_state") or "final",
                "homeTeamId": cov.get("home_team"),
                "awayTeamId": cov.get("away_team"),
                "source": cov.get("schedule_source") or "nba_official_schedule",
                "season": cov.get("season") or season,
            })
    if not normalized:
        raise LookupError("No saved schedule or coverage identity for requested games")
    return final_coverage.catch_up_finals(
        db, normalized, target_now, batch_limit=batch_limit or len(ids),
        fetch=fetch, recheck=True, force_recheck=ids, season=season)


def repair_archive_season(db, season, *, now=None, archive_dir=None, offline=False,
                          same_day_finals=()):
    """Repair one archive season unit without re-importing other seasons."""
    target_now = now or utc()
    return _import_archive(db, (int(season),), target_now, archive_dir,
                           offline, set(same_day_finals or ()))


def _refresh_focus_players(db, league, roster, chosen, *, as_of=None):
    """Best-known NBA player ids for the selected fantasy roster (priority only)."""
    players = set()
    try:
        previous = snapshot(db, league, roster, as_of=as_of)
    except (LookupError, ValueError):
        previous = None
    sleeper_ids = ({str(key) for key in chosen.get("players") or []}
                   if isinstance(chosen, dict) else set())
    if isinstance(previous, dict):
        for person in (previous.get("people") or {}).values():
            if (isinstance(person, dict)
                    and str(person.get("sleeperId")) in sleeper_ids
                    and person.get("id")):
                players.add(str(person["id"]))
        for item in previous.get("roster") or []:
            if isinstance(item, dict) and item.get("playerId"):
                players.add(str(item["playerId"]))
    return sorted(players)


def _catch_up_finals(db, games, now, *, schedule_games=None, offline=False,
                     batch_limit=final_coverage.DEFAULT_BATCH_LIMIT,
                     focus_players=None, force_games=None, fetch=None,
                     season=None, schedule_revision=None, recheck=True):
    """Coverage-aware bounded final catch-up through the A14a seam."""
    revision = schedule_revision or {}
    selected_games = schedule_games if schedule_games is not None else games
    return final_coverage.catch_up_finals(
        db, selected_games, now, batch_limit=batch_limit, fetch=fetch,
        offline=offline, focus_players=focus_players, season=season,
        recheck=recheck,
        schedule_revision_id=revision.get("revisionId"),
        schedule_source=revision.get("source"),
        schedule_known_from=revision.get("knownFrom"),
        force_recheck=force_games)


def final_coverage_audit(db, *, game=None, now=None):
    """Read-only final coverage, source provenance and retry backlog diagnostics."""
    return final_coverage.audit(db, game=game, now=now)


def mark_final_coverage_stale(db, game_ids, *, reason="manual_recheck", now=None):
    """Request explicit re-verification of persisted official final coverage."""
    return final_coverage.mark_stale(db, game_ids, reason=reason, now=now)


def refresh(db, league, username, *, offline=False, archive_dir=None, pdf=None, roster=None, now=None,
            retention_days=None, refit_calibration=True):
    """Publish one revision. Network is used only for explicitly requested live refreshes."""
    import fcntl
    from . import retention

    # Resolve opt-in retention before doing any work; None keeps pruning off.
    retention_days = retention.resolve_retention_days(retention_days)
    requested_cutoff = (revision_store.parse_timestamp(now)
                        if now is not None else None)
    # D12: request start, model/data cutoff and publication time are distinct.
    # A simulated clock controls request/publication timing; a live refresh
    # uses that clock for actual source observations too.  Deterministic
    # offline fixture refreshes with an explicit cutoff and no simulated clock
    # keep their historical issue-time execution semantics.
    simulated = _clock_is_simulated()
    if simulated:
        request_started = clock_now()
    elif offline and requested_cutoff is not None:
        request_started = requested_cutoff
    else:
        request_started = clock_now()
    model_cutoff = requested_cutoff or request_started
    db_path = Path(db.execute("PRAGMA database_list").fetchone()[2])
    lock_path = db_path.with_suffix(".refresh.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _refresh(db, league, username, offline=offline, archive_dir=archive_dir, pdf=pdf,
                        roster=roster, now=model_cutoff, retention_days=retention_days,
                        request_started_at=request_started, refit_calibration=refit_calibration)


def _cleanup_form_states_for_retained_snapshots(db, snapshot_prune):
    """Delete form states by actual retained snapshot identity/UTC cutoff.

    Form states are global across leagues/rosters, so retained snapshot
    instants are collected across all scopes.  When a protected/conflict or
    otherwise retained snapshot sits outside the rolling window, keep only
    states whose canonical instant matches a retained snapshot (not a raw text
    cutoff), preserving equivalent offset spellings.  Otherwise delete only
    parseable states older than the actual earliest retained snapshot.
    Invalid snapshot or form-state timestamps are retained with warnings.
    """
    from . import retention

    report = {"mode": "none", "deleted": 0, "retained": 0, "warnings": []}
    try:
        form_columns = {
            row[1] for row in db.execute("PRAGMA table_info(form_states)")}
        snapshot_columns = {
            row[1] for row in db.execute("PRAGMA table_info(snapshots)")}
    except sqlite3.Error:
        return report
    if not form_columns or not snapshot_columns:
        return report
    inventory = retention.snapshot_timestamp_inventory(db)
    form_rows = list(db.execute(
        "SELECT player,as_of,form_version FROM form_states"))
    report["retained"] = len(form_rows)
    if not form_rows or not inventory["rows"]:
        return report
    for warning in inventory["warnings"]:
        if warning not in report["warnings"]:
            report["warnings"].append(warning)
    if inventory["invalid"]:
        report["mode"] = "skipped_invalid_snapshot_timestamp"
        report["warnings"].append(
            "form-state cleanup skipped because a retained snapshot has an "
            "unparseable issued timestamp")
        return report
    exact_mode = bool(
        snapshot_prune.get("protected")
        or snapshot_prune.get("retainedBeyondWindow")
        or snapshot_prune.get("conflictingIssued"))
    retained_instants = {item["instant"] for item in inventory["valid"]}
    earliest = inventory["earliest"]
    to_delete = []
    for player, as_of, form_version in form_rows:
        as_of_dt = utc_order.parse_instant(as_of)
        if as_of_dt is None:
            report["warnings"].append(
                f"form state {player!r}/{as_of!r}/{form_version!r} has "
                "unparseable as_of timestamp; retained until resolved")
            continue
        if exact_mode:
            report["mode"] = "exact_retained_snapshot_identity"
            if as_of_dt not in retained_instants:
                to_delete.append((player, as_of, form_version))
        else:
            report["mode"] = "older_than_earliest_retained"
            if earliest is not None and as_of_dt < earliest:
                to_delete.append((player, as_of, form_version))
    if to_delete:
        db.executemany(
            """DELETE FROM form_states
               WHERE player=? AND as_of=? AND form_version=?""", to_delete)
    report["deleted"] = len(to_delete)
    report["retained"] = len(form_rows) - len(to_delete)
    return report


def _apply_refresh_retention(db, league, roster, *, now, retention_days=None):
    """Run opt-in draw expiry, snapshot protection and form-state cleanup.

    Appearance/team source revisions and other compact historical inputs are
    never pruned here: normal refresh retains compact input revisions
    regardless of the rolling snapshot window.  Historical compact-input
    expiry is a separate explicit opt-in maintenance action
    (``input_retention.expire_compact_inputs`` / ``maintenance
    --input-retention-days``, off by default); the legacy explicit
    ``scorecard.prune_appearance_revisions`` helper remains available for
    callers that used it directly.
    """
    from . import retention

    retention_days = retention.resolve_retention_days(retention_days)
    maintenance = None
    if retention_days is not None:
        # Opt-in maintenance runs after grading/persisting inputs so late finals
        # are graded before old full draws expire.
        maintenance = retention.run_maintenance(
            db, retention_days=retention_days, now=now, dry_run=False,
            league=league, roster=roster)
    # One rolling store. Keep recent issued snapshots for as-of/revision checks.
    # Snapshots referenced by pending Lock-In decisions are retained beyond the
    # 24-revision window even when scorecard draw pruning is off.
    snapshot_prune = retention.prune_snapshots(db, league, roster, keep=24)
    form_cleanup = _cleanup_form_states_for_retained_snapshots(
        db, snapshot_prune)
    snapshot_prune["formStateCleanup"] = form_cleanup
    for warning in form_cleanup.get("warnings", ()):
        if warning not in snapshot_prune.setdefault("warnings", []):
            snapshot_prune["warnings"].append(warning)
    if maintenance is not None:
        maintenance["snapshots"] = snapshot_prune
        maintenance["preserved"]["snapshots"] = snapshot_prune["retained"]
    return maintenance


def refresh_week_window(*, league, season, boundaries, boundary_revision, issued,
                        et_day, games):
    """Resolve current/next forecast weeks and calendar metadata for a refresh.

    Uses the ordered boundary calendar known at refresh time when present.
    Without boundaries it retains the provisional numeric NBA-week fallback
    (current week plus one), labelled as unverified.  The returned calendar is
    stored on the snapshot so projections, weekly highs and decision odds can
    reference the same applicable boundary revision.
    """
    current_week = (schedule_model.current_week_for_timestamp(boundaries, issued)
                    if boundaries else None)
    if current_week is None:
        previous = [g for g in games
                    if g["date"] and g["date"] <= et_day.isoformat() and g["week"] > 0]
        if not previous:
            raise ValueError("No active regular-season matchup week in the schedule")
        current_week = previous[-1]["week"]
    week_context = schedule_model.calendar_week_context(
        boundaries, issued, fallback_week=current_week)
    current_week = week_context["currentWeek"]
    next_week = week_context["nextWeek"]
    forecast_weeks = list(week_context["forecastWeeks"])
    if boundary_revision is not None:
        calendar = dict(boundary_revision)
        calendar["available"] = True
        calendar["weekOrder"] = week_context["weekOrder"]
        calendar["weekContext"] = week_context
    else:
        calendar = {
            "available": False, "reason": "NO_MATCHUP_BOUNDARY_REVISION",
            "revisionId": None, "leagueId": str(league), "season": str(season),
            "source": None, "verified": False, "provisional": True,
            "boundaries": [], "gaps": [], "weekOrder": week_context["weekOrder"],
            "weekContext": week_context,
        }
    return {
        "currentWeek": current_week, "nextWeek": next_week,
        "forecastWeeks": forecast_weeks, "weekContext": week_context,
        "currentWeekSource": week_context["currentWeekSource"],
        "currentWeekVerified": week_context["currentWeekVerified"],
        "calendar": calendar,
    }


def _lead_calibration_output(db, scoring_version, issued, validation):
    """Load released selection and research candidate versions; never fit here.

    Only a reviewer-released artifact valid at ``issued`` may be returned as a
    deployable artifact.  Otherwise the latest research/legacy candidate is
    surfaced for diagnostic metadata (never applied by production selection).
    """
    selection = lead_calibration_model.load_release_selection(
        db, scoring_version, VERSION, origin=issued)
    latest = lead_calibration_model.load_latest_artifact(
        db, scoring_version, VERSION)
    versions = lead_calibration_model.list_artifact_versions(
        db, scoring_version, VERSION)
    loaded_versions = sorted({
        str(entry.get("calibrationVersion"))
        for entry in versions if entry.get("calibrationVersion")})
    if selection.get("available"):
        artifact = selection["artifact"]
        summary = lead_calibration_model.public_artifact_summary(
            artifact, origin=issued, model_version=VERSION,
            scoring_version=scoring_version, release=selection.get("release"),
            pooled_calibration=validation,
            latest_candidate_version=(
                latest.get("calibrationVersion")
                if isinstance(latest, dict) else None))
        summary["selectionStatus"] = "released"
        summary["candidateVersionsLoaded"] = loaded_versions
        return artifact, summary
    future = selection.get("futureRelease")
    if isinstance(future, dict) and isinstance(future.get("artifact"), dict):
        candidate = future["artifact"]
        selection_reason = lead_calibration_model.FALLBACK_RELEASE_FUTURE
    else:
        candidate = latest
        selection_reason = selection.get("reason")
        if isinstance(candidate, dict) and candidate.get("_legacyPointer"):
            selection_reason = lead_calibration_model.FALLBACK_LEGACY_POINTER
        elif isinstance(candidate, dict):
            if candidate.get("active"):
                selection_reason = (
                    lead_calibration_model.FALLBACK_RELEASE_REQUIRED)
            elif selection_reason == lead_calibration_model.FALLBACK_NO_ARTIFACT:
                selection_reason = (
                    lead_calibration_model.FALLBACK_CANDIDATE_INACTIVE)
    if isinstance(candidate, dict):
        summary = lead_calibration_model.public_artifact_summary(
            candidate, origin=issued, model_version=VERSION,
            scoring_version=scoring_version, release=None,
            pooled_calibration=validation,
            latest_candidate_version=candidate.get("calibrationVersion"),
            selection_reason=selection_reason)
        summary["selectionStatus"] = selection.get("status")
        summary["candidateVersionsLoaded"] = loaded_versions
        return candidate, summary
    summary = lead_calibration_model.baseline_calibration_summary(
        validation, model_version=VERSION, scoring_version=scoring_version)
    if selection_reason:
        summary["fallbackReason"] = selection_reason
        summary["rejectionReason"] = selection_reason
    summary["selectionStatus"] = selection.get("status")
    summary["candidateVersionsLoaded"] = loaded_versions
    return None, summary


def _injury_ingest_outcome(db, report_edition, now, *, observed_at=None, player_teams=None):
    """Persist one live report edition and classify the durable result.

    The service savepoint guarantees that a transient exception from an
    ingest implementation (including one raised after partial writes) leaves
    no partial edition/evidence rows behind.  The exception is classified and
    returned for explicit source diagnostics; it never silently disappears.
    ``refresh_cutoff`` remains the model/data cutoff while ``observed_at`` is
    the actual refresh observation time (never backdated to the cutoff).
    """
    observed = observed_at if observed_at is not None else now
    recorded = (observed.isoformat() if hasattr(observed, "isoformat")
                else str(observed))
    try:
        with _savepoint(db, "b08_injury_history_ingest"):
            result = injury_report_history.ingest_edition(
                db, report_edition, source="NBA_INJURY_REPORT",
                observed_at=observed, refresh_cutoff=now, player_teams=player_teams,
                future_policy="record", on_conflict="record_and_keep",
                recorded_at=recorded)
    except Exception as error:
        return injury_report_history.summarize_ingest_exception(error)
    return injury_report_history.summarize_ingest_result(result)


def _injury_outcome_identity(outcome, report_edition, now, *, observed_at=None, player_teams=None):
    """Attach canonical incoming identity to a failed/error outcome."""
    if not isinstance(report_edition, dict):
        return outcome
    if outcome.get("incomingEditionId") and outcome.get("publishedAt"):
        return outcome
    observed = observed_at if observed_at is not None else now
    try:
        identity = injury_report_history.edition_identity(
            report_edition, source="NBA_INJURY_REPORT",
            observed_at=observed, player_teams=player_teams)
    except Exception:
        return outcome
    if not outcome.get("incomingEditionId"):
        outcome["incomingEditionId"] = identity.get("editionId")
    if not outcome.get("publishedAt"):
        outcome["publishedAt"] = identity.get("publishedAt")
    if not outcome.get("contentSha256"):
        outcome["contentSha256"] = identity.get("contentSha256")
    if not outcome.get("source"):
        outcome["source"] = identity.get("source")
    return outcome


def _injury_canonical_live_view(db, edition_id):
    """Live official/submitted view derived only from a stored edition."""
    if not edition_id:
        return None
    try:
        view = injury_report_history.live_report_view(db, edition_id)
    except Exception:
        return None
    if not view:
        return None
    official = {}
    for row in view.get("statuses") or ():
        key = (str(row.get("gameId")), str(row.get("playerId")))
        in_view = {
            "status": row.get("status"),
            "rawStatus": row.get("rawStatus"),
            "team": row.get("team"),
            "statusSource": (row.get("statusSource")
                             or view.get("source") or "NBA_INJURY_REPORT"),
            "statusPublishedAt": row.get("statusPublishedAt"),
            "detail": row.get("detail"),
            "rawPlayer": row.get("rawPlayer"),
        }
        if row.get("ambiguous"):
            in_view["ambiguous"] = True
            in_view["intraEditionConflict"] = bool(
                row.get("intraEditionConflict"))
            in_view["ambiguousStatuses"] = [
                dict(candidate) for candidate in
                (row.get("ambiguousStatuses") or [])
                if isinstance(candidate, dict)]
        official[key] = in_view
    submitted = {tuple(pair) for pair in view.get("submittedPairs") or ()}
    return {
        "official": official,
        "submitted": submitted,
        "publishedAt": view.get("publishedAt"),
        "editionId": view.get("editionId"),
        "unmatchedStatuses": view.get("unmatchedStatuses") or [],
        "anomalies": view.get("anomalies") or [],
        "games": view.get("games") or [],
        "view": view,
    }


def _injury_live_matches_history(db, injuries, origin):
    """True only when every live injury row agrees with strict durable history."""
    try:
        snapshot = injury_report_history.status_as_of(
            db, origin, availability="strict")
    except Exception:
        return False
    index = snapshot.get("statusIndex") or {}
    for (game, pid), injury in (injuries or {}).items():
        row = index.get(f"{game}|{pid}")
        if not row:
            return False
        if injury.get("ambiguous"):
            if not row.get("ambiguous"):
                return False
            continue
        live_status = str(injury.get("status") or "").strip().casefold()
        if live_status == injury_report_history.CLEAR_STATUS:
            if not row.get("cleared"):
                return False
            continue
        if injury.get("ambiguous") or row.get("ambiguous"):
            if not (injury.get("ambiguous") and row.get("ambiguous")):
                return False
            live_candidates = {
                _injury_merge_status_text(candidate.get("status") or
                                          candidate.get("rawStatus"))
                for candidate in injury.get("ambiguousStatuses") or []
                if isinstance(candidate, dict)}
            durable_candidates = {
                _injury_merge_status_text(candidate.get("status") or
                                          candidate.get("rawStatus"))
                for candidate in row.get("ambiguousStatuses") or []
                if isinstance(candidate, dict)}
            if live_candidates != durable_candidates:
                return False
            continue
        resolved = str(row.get("normalizedStatus") or row.get("status")
                       or "").strip().casefold()
        if resolved != live_status:
            return False
    return True


def _injury_archive_outcome(states):
    """Aggregate archive-import injury ingestion outcomes for offline status."""
    entries = []
    for state in states or ():
        if not isinstance(state, dict):
            continue
        info = state.get("injuryHistory")
        if not isinstance(info, dict):
            continue
        if info.get("status") == "not_installed":
            continue
        entries.append(info)
    if not entries:
        return None
    totals = {"editions": 0, "ingested": 0, "duplicates": 0, "conflicts": 0}
    dispositions = defaultdict(int)
    edition_ids = []
    conflict_existing_ids = []
    failed = []
    for info in entries:
        for key in totals:
            totals[key] += int(info.get(key) or 0)
        for name, count in (info.get("dispositions") or {}).items():
            dispositions[name] += int(count or 0)
        edition_ids.extend(info.get("editionIds") or [])
        conflict_existing_ids.extend(
            info.get("conflictExistingEditionIds") or [])
        if info.get("status") not in (None, "ok"):
            failed.append(info.get("status"))
    if failed:
        outcome = injury_report_history.summarize_ingest_result({
            "disposition": "explicit_error", "status": "error",
            "persistenceStatus": "failed",
            "failureClass": "archive_injury_stage_failed",
            "retryable": True, "accepted": False,
            "durableEditionStored": False, "canonicalEditionId": None,
            "source": "NBA_INJURY_REPORT_ARCHIVE",
            "error": "archive injury stage did not complete",
        })
    elif dispositions.get("conflict", 0) or totals["conflicts"]:
        outcome = injury_report_history.summarize_ingest_result({
            "disposition": "conflict", "status": "conflict_kept_existing",
            "persistenceStatus": "conflict_kept_existing",
            "failureClass": "same_publication_conflict",
            "retryable": False, "requiresNewerVerifiedCorrection": True,
            "accepted": bool(totals["ingested"]),
            "durableEditionStored": bool(totals["editions"]),
            "conflict": True, "conflictRecorded": True,
            "source": "NBA_INJURY_REPORT_ARCHIVE",
        })
    elif dispositions.get("future_rejected", 0) and not totals["editions"]:
        outcome = injury_report_history.summarize_ingest_result({
            "disposition": "future_rejected", "status": "rejected_future",
            "persistenceStatus": "rejected_future",
            "failureClass": "future_report_edition", "retryable": True,
            "retryableWhen": "after_refresh_cutoff", "future": True,
            "durableEditionStored": False,
            "source": "NBA_INJURY_REPORT_ARCHIVE",
        })
    elif dispositions.get("accepted", 0) or totals["ingested"] or totals["editions"]:
        outcome = injury_report_history.summarize_ingest_result({
            "disposition": "accepted", "status": "archive_created",
            "persistenceStatus": "stored", "failureClass": None,
            "retryable": False, "accepted": bool(totals["ingested"]),
            "durableEditionStored": bool(totals["editions"]),
            "canonicalEditionId": (edition_ids[-1] if edition_ids else None),
            "source": "NBA_INJURY_REPORT_ARCHIVE",
        })
    elif dispositions.get("duplicate", 0) or totals["duplicates"]:
        outcome = injury_report_history.summarize_ingest_result({
            "disposition": "duplicate", "status": "duplicate",
            "persistenceStatus": "duplicate", "failureClass": None,
            "retryable": False, "duplicate": True,
            "durableEditionStored": bool(totals["editions"]),
            "source": "NBA_INJURY_REPORT_ARCHIVE",
        })
    else:
        outcome = injury_report_history.summarize_ingest_result({
            "disposition": "unavailable", "status": "unavailable",
            "persistenceStatus": "unavailable",
            "failureClass": "no_archive_report_editions",
            "retryable": False, "durableEditionStored": False,
            "source": "NBA_INJURY_REPORT_ARCHIVE",
        })
    outcome["archiveHistory"] = {
        **totals,
        "dispositions": dict(sorted(dispositions.items())),
        "editionIds": edition_ids,
        "conflictExistingEditionIds": sorted(set(conflict_existing_ids)),
    }
    return outcome


def _injury_history_diagnostics(db, outcome, *, now, source_fetch,
                                live_status_available, live_gating_applied,
                                live_report_applied, attempted, published_at=None,
                                live_map=None, match_live=False, note=None,
                                selection=None, durable_backed=False):
    """Build stored/returned source diagnostics for durable report history."""
    outcome = dict(outcome or {})
    disposition = outcome.get("disposition")
    if disposition not in injury_report_history.HISTORY_DISPOSITIONS:
        disposition = "explicit_error"
        outcome["disposition"] = disposition
    summary = injury_report_history.edition_history_summary(
        db, as_of=now.isoformat())
    latest = summary.get("latest")
    durable_stored = bool(outcome.get("durableEditionStored"))
    canonical_id = outcome.get("canonicalEditionId")
    if (canonical_id is None and durable_stored and latest is not None
            and disposition in ("accepted", "duplicate", "conflict")):
        canonical_id = latest["editionId"]
        outcome["canonicalEditionId"] = canonical_id
    verified = bool(durable_stored
                    and disposition in ("accepted", "duplicate", "conflict"))
    durable_selection_verified = False
    live_match_failed = False
    if verified and match_live and live_map is not None:
        if not _injury_live_matches_history(db, live_map, now):
            verified = False
            live_match_failed = True
    elif (not verified and durable_backed and match_live
          and live_map is not None and live_map
          and disposition == "unavailable"):
        if _injury_live_matches_history(db, live_map, now):
            verified = True
            durable_selection_verified = True
    live_only = bool(live_status_available and not verified)
    durable_id = (canonical_id if (durable_stored and canonical_id)
                  else (latest["editionId"] if latest else None))
    if durable_stored and canonical_id and outcome.get("publishedAt"):
        durable_published = outcome.get("publishedAt")
    elif latest is not None:
        durable_published = latest.get("publishedAt")
    else:
        durable_published = None
    fallback = {
        "available": bool(latest),
        "editionId": latest.get("editionId") if latest else None,
        "publishedAt": latest.get("publishedAt") if latest else None,
        "observedAt": latest.get("observedAt") if latest else None,
        "source": latest.get("source") if latest else None,
        "contentSha256": latest.get("contentSha256") if latest else None,
        "durableEditions": summary.get("editionsKnown", 0),
        "durableEditionsAvailableAtOrigin": summary.get(
            "editionsAvailableAtOrigin", 0),
    }
    if note is None:
        note = {
            "accepted": ("new canonical report edition stored; live status "
                         "matches the accepted edition"),
            "duplicate": ("identical canonical report edition already stored; "
                          "live status matches accepted canon"),
            "conflict": ("same-publication conflict recorded; previously "
                         "accepted edition preserved and used for live status; "
                         "a genuine later verified correction is required to "
                         "change it"),
            "future_rejected": ("report publication exceeds refresh cutoff; "
                                "no edition stored and the future report is not "
                                "applied to live gating"),
            "unavailable": ("no durable report edition available from this "
                            "refresh path; live-only status is not independently "
                            "verified historical evidence"),
            "transient_failure": ("durable report edition was not stored after "
                                  "a persistence failure; the valid live report "
                                  "may still gate forecasts but is not verified "
                                  "historical evidence; retry is allowed"),
            "explicit_error": ("report-edition ingestion failed explicitly; no "
                               "durable edition was stored; live status is not "
                               "verified historical evidence"),
        }.get(disposition, "report history disposition unavailable")
    if durable_selection_verified:
        note = ("selected durable report-edition evidence matches strict "
                "history; no new live report edition was stored by this "
                "refresh")
    if live_match_failed:
        note = (note + "; live injury status includes rows that strict durable "
                "history does not independently verify")
    source_published = outcome.get("publishedAt") or published_at
    coverage = {
        "sourceFetch": source_fetch,
        "sourceFetchSuccess": source_fetch == "ok",
        "historyDisposition": disposition,
        "failureClass": outcome.get("failureClass"),
        "retryable": bool(outcome.get("retryable")),
        "liveStatusAvailable": bool(live_status_available),
        "liveGatingApplied": bool(live_gating_applied),
        "liveReportApplied": bool(live_report_applied),
        "historicalEvidenceVerified": bool(verified),
        "durableBackedSelection": bool(durable_backed),
        "liveOnly": live_only,
        "durableEditions": summary.get("editionsKnown", 0),
        "durableEditionsAvailableAtOrigin": summary.get(
            "editionsAvailableAtOrigin", 0),
        "durableEditionId": durable_id,
        "durablePublishedAt": durable_published,
        "fallbackAvailable": bool(latest),
        "fallbackEditionId": fallback["editionId"],
        "fallbackPublishedAt": fallback["publishedAt"],
        "selectionPolicyVersion": (
            (selection or {}).get("policyVersion")
            if isinstance(selection, dict) else None),
        "note": note,
    }
    outcome.update({
        "status": disposition,
        "source": outcome.get("source") or "NBA_INJURY_REPORT",
        "attempted": bool(attempted),
        "recordedAt": now.isoformat(),
        "publishedAt": source_published,
        "liveStatusAvailable": bool(live_status_available),
        "liveGatingApplied": bool(live_gating_applied),
        "liveReportApplied": bool(live_report_applied),
        "verifiedHistoricalEvidence": bool(verified),
        "durableBackedSelection": bool(durable_backed),
        "liveOnly": live_only,
        "durableEditions": summary.get("editionsKnown", 0),
        "durableEditionsAvailableAtOrigin": summary.get(
            "editionsAvailableAtOrigin", 0),
        "durableEditionId": durable_id,
        "durablePublishedAt": durable_published,
        "fallback": fallback,
        "coverage": coverage,
    })
    if selection is not None:
        outcome["selection"] = selection
    return outcome


def _injury_source_entry(diagnostics, **fields):
    """Attach the normalized history diagnostics to a source status entry."""
    return _source(
        fields.pop("status"),
        historyStatus=diagnostics["disposition"],
        historyDisposition=diagnostics["disposition"],
        historyPersistenceStatus=diagnostics.get("persistenceStatus"),
        historyFailureClass=diagnostics.get("failureClass"),
        historyRetryable=bool(diagnostics.get("retryable")),
        historicalEvidenceVerified=bool(
            diagnostics.get("verifiedHistoricalEvidence")),
        history=diagnostics,
        coverage=diagnostics.get("coverage"),
        **fields)


def _refresh(db, league, username, *, offline, archive_dir, pdf, roster, now, retention_days=None,
             request_started_at=None, timing_mode=None, refit_calibration=True):
    """Build and atomically publish one refresh revision.

    The build runs inside a commit-suppressed SAVEPOINT.  If a snapshot
    already exists at the candidate issue timestamp, an identical payload is
    an idempotent retry (discard build side effects and return the existing
    snapshot) while a differing payload records a publication conflict, rolls
    back the candidate build and retries at a fresh microsecond issue identity.
    No old snapshot, forecast ID or associated decision can be overwritten.

    D12 keeps the model/data cutoff (``issuedAt``), request start, computed or
    source-observed time and first durable publication separate.  Availability
    metadata is additive and excluded from the immutable publication digest.
    """
    from . import retention

    retention_days = retention.resolve_retention_days(retention_days)
    current_now = revision_store.parse_timestamp(now)
    simulated = _clock_is_simulated()
    mode = timing_mode
    if mode is None:
        if simulated:
            mode = "simulated"
        elif offline and now is not None:
            mode = "offline_cutoff"
        else:
            mode = "wall"
    if request_started_at is not None:
        request_started = revision_store.parse_timestamp(request_started_at)
    elif mode == "offline_cutoff":
        request_started = current_now
    else:
        request_started = clock_now()
    if request_started.tzinfo is None:
        request_started = request_started.replace(tzinfo=timezone.utc)
    request_started = request_started.astimezone(timezone.utc)

    def observation_clock():
        if mode == "offline_cutoff":
            return current_now
        return clock_now()

    maintenance = None
    for attempt in range(32):
        # Explicitly open the outer transaction so RELEASE SAVEPOINT only
        # merges build/publication changes and a commit failure can roll back
        # the whole publication atomically (SQLite commits when the outermost
        # savepoint is released outside a transaction).
        if not db.in_transaction:
            db.execute("BEGIN IMMEDIATE")
        savepoint = f"a13a_refresh_build_{attempt}"
        db.execute(f"SAVEPOINT {savepoint}")
        try:
            built = _refresh_build(
                revision_store.deferred_commit(db), league, username,
                offline=offline, archive_dir=archive_dir, pdf=pdf,
                roster=roster, now=current_now,
                observation_clock=observation_clock,
                visibility_at=request_started, refit_calibration=refit_calibration)
        except Exception:
            try:
                db.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                db.execute(f"RELEASE SAVEPOINT {savepoint}")
            except sqlite3.Error:
                pass
            try:
                db.rollback()
            except sqlite3.Error:
                pass
            raise
        built_league = str(built["league"])
        built_roster = str(built["roster"])
        issued = built["issued"]
        payload = built["payload"]
        incoming_digest = revision_store.publication_digest(payload)
        existing = revision_store.existing_publication(
            db, built_league, built_roster, issued)
        if existing is None:
            identity = None
            try:
                identity = db.execute(
                    """SELECT issued,body_sha256 FROM publication_identity
                       WHERE league=? AND roster=? AND issued_at_canonical=?""",
                    (built_league, built_roster, issued)).fetchone()
            except sqlite3.Error:
                identity = None
            if identity is not None and identity[1] != incoming_digest:
                existing = {
                    "storedIssued": identity[0], "bodySha256": identity[1],
                    "payload": None,
                }
        if existing is None:
            break
        if existing.get("payload") is not None and existing["bodySha256"] == incoming_digest:
            db.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
            db.execute(f"RELEASE SAVEPOINT {savepoint}")
            try:
                db.rollback()
            except sqlite3.Error:
                pass
            response = roster_view(existing["payload"], db=db)
            if maintenance is not None:
                response = {**response, "retention": maintenance}
            return response
        if existing.get("payload") is None and existing["bodySha256"] == incoming_digest:
            # Underlying snapshot was pruned but identity already matches this
            # payload: publishing the same immutable identity is idempotent.
            break
        db.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
        db.execute(f"RELEASE SAVEPOINT {savepoint}")
        allocated = revision_store.allocate_publication_issued(
            db, built_league, built_roster, issued)
        revision_store.record_publication_conflict(
            db, league=built_league, roster=built_roster,
            candidate_issued=issued, existing_issued=existing["storedIssued"],
            existing_sha256=existing["bodySha256"],
            incoming_sha256=incoming_digest,
            resolution="allocated_new_issue_identity",
            allocated_issued=allocated,
            detail="same issue timestamp cannot mutate an immutable payload")
        db.commit()
        current_now = revision_store.parse_timestamp(allocated)
        request_started = min(request_started, current_now) if mode == "offline_cutoff" else request_started
    else:
        raise RuntimeError("could not allocate a free publication issue timestamp")

    # Determine first durable publication timing.  Re-publishing the same
    # immutable identity after snapshot pruning preserves its original first
    # publication metadata from the sidecar instead of inventing a new one.
    existing_identity = revision_store.publication_identity_for(
        db, built_league, built_roster, issued)
    reused_publication = None
    if existing_identity is not None and existing_identity.get("publishedAt"):
        reused_publication = revision_store.normalize_publication_metadata(
            {
                "modelCutoffAt": existing_identity.get("modelCutoffAt")
                or existing_identity.get("issuedAtCanonical"),
                "requestStartedAt": existing_identity.get("requestStartedAt"),
                "computedAt": existing_identity.get("computedAt"),
                "observedAt": existing_identity.get("observedAt"),
                "publishedAt": existing_identity.get("publishedAt"),
                "availabilityBasis": existing_identity.get("availabilityBasis")
                or revision_store.AVAILABILITY_DURABLE,
                "availabilityVerified": bool(
                    existing_identity.get("availabilityVerified")),
                "legacy": bool(existing_identity.get("legacy")),
                "status": existing_identity.get("status"),
                "recordedAt": existing_identity.get("recordedAt"),
                "sourceObservations": existing_identity.get("sourceObservations"),
                "source": "publication_identity",
            },
            issued=issued,
            default_basis=revision_store.AVAILABILITY_LEGACY_FALLBACK,
            source="publication_identity")
    if reused_publication is not None and reused_publication.get("availabilityVerified"):
        computed_at = revision_store.parse_timestamp(
            reused_publication["computedAt"]
            or reused_publication["publishedAt"])
        published_at = revision_store.parse_timestamp(
            reused_publication["publishedAt"])
        observed_at = reused_publication.get("observedAt")
        source_observations = reused_publication.get("sourceObservations") or {}
    else:
        computed_at = observation_clock()
        if computed_at.tzinfo is None:
            computed_at = computed_at.replace(tzinfo=timezone.utc)
        if published_at_clock := observation_clock():
            published_at = published_at_clock
        else:
            published_at = computed_at
        if published_at.tzinfo is None:
            published_at = published_at.replace(tzinfo=timezone.utc)
        if published_at < computed_at:
            published_at = computed_at
        observed_at = built.get("observedAt")
        source_observations = built.get("sourceObservations") or {}
    publication = {
        "contractVersion": revision_store.PUBLICATION_AVAILABILITY_VERSION,
        "modelCutoffAt": revision_store.canonical_timestamp(issued, "issued"),
        "requestStartedAt": request_started.isoformat(),
        "computedAt": computed_at.astimezone(timezone.utc).isoformat(),
        "observedAt": (revision_store.parse_timestamp(observed_at)
                       .astimezone(timezone.utc).isoformat()
                       if observed_at else None),
        "publishedAt": published_at.astimezone(timezone.utc).isoformat(),
        "firstPublishedAt": published_at.astimezone(timezone.utc).isoformat(),
        "availabilityBasis": revision_store.AVAILABILITY_DURABLE,
        "availabilityVerified": True,
        "legacy": False,
        "status": "published",
        "recordedAt": published_at.astimezone(timezone.utc).isoformat(),
        "sourceObservations": source_observations,
    }
    published_payload = {**payload, "publication": publication}
    try:
        db.execute("INSERT INTO snapshots(league,roster,issued,body) VALUES (?,?,?,?)",
                   (built_league, built_roster, issued,
                    revision_store.pack(published_payload)))
        for form_row in built["formRows"]:
            db.execute("INSERT OR IGNORE INTO form_states VALUES (?,?,?,?,?)",
                       form_row)
        revision_store.record_publication_identity(
            db, league=built_league, roster=built_roster, issued=issued,
            payload=published_payload, payload_issued_at=payload.get("issuedAt"),
            recorded_at=publication["recordedAt"], status="published",
            model_cutoff_at=publication["modelCutoffAt"],
            request_started_at=publication["requestStartedAt"],
            computed_at=publication["computedAt"],
            observed_at=publication["observedAt"],
            published_at=publication["publishedAt"],
            availability_basis=revision_store.AVAILABILITY_DURABLE,
            availability_verified=True, source_observations=source_observations,
            legacy=False)
        # Persist compact prospective grades before full snapshots roll out of
        # the 24-revision retention window.  Scorecard availability cutoff is
        # the first durable publication (so a late public refresh is still
        # excluded by its own pretip check, never by the model cutoff).
        from .scorecard import update_scorecard
        update_scorecard(db, built_league, now=current_now,
                         availability_cutoff=publication["publishedAt"])
        maintenance = _apply_refresh_retention(
            db, built_league, built_roster, now=current_now,
            retention_days=retention_days)
        db.execute(f"RELEASE SAVEPOINT {savepoint}")
        db.commit()
    except Exception:
        try:
            db.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
            db.execute(f"RELEASE SAVEPOINT {savepoint}")
        except sqlite3.Error:
            pass
        try:
            db.rollback()
        except sqlite3.Error:
            pass
        raise
    response = roster_view(published_payload, db=db)
    if maintenance is not None:
        response = {**response, "retention": maintenance}
    return response


def _refresh_build(db, league, username, *, offline, archive_dir, pdf, roster, now,
                   observation_clock=None, visibility_at=None, refit_calibration=True):
    from . import replay_origin
    names = sources.player_directory()
    now = revision_store.parse_timestamp(now)
    issued = now.isoformat()
    if observation_clock is None:
        observation_clock = clock_now
    if visibility_at is None:
        visibility_at = now
    source_status = {}
    source_observations = {}

    def _observe(name):
        observed = observation_clock()
        if observed.tzinfo is None:
            observed = observed.replace(tzinfo=timezone.utc)
        observed_utc = observed.astimezone(timezone.utc)
        source_observations[name] = observed_utc.isoformat()
        return observed_utc

    scoring_input_source = {
        "source": "saved_offline_league_settings",
        "sourceClass": "saved_offline_settings",
        "mode": "saved_offline_league_scoring",
        "configurationClass": "saved_offline_league_scoring_at_refresh",
        "availability": "saved_offline",
        "observedAt": None,
        "observedAtSource": "unavailable_saved_offline_file",
        "status": "saved",
        "fetchedAt": None,
        "officialLeagueApiObserved": False,
        "freshAtRefresh": False,
        "verifiedAtObservation": False,
        "verifiedAtRefresh": False,
        "strictPointInTime": False,
        "fallback": False,
        "error": None,
        "sourceIdentity": {},
        "approximationLabels": [],
    }
    try:
        settings, all_rosters, directory, owner = sources.league_inputs(league, username, offline)
        if offline:
            source_status["sleeper"] = _source("saved", fetchedAt=None)
            scoring_input_source.update({
                "source": "saved_offline_league_settings",
                "sourceClass": "saved_offline_settings",
                "mode": "saved_offline_league_scoring",
                "configurationClass": "saved_offline_league_scoring_at_refresh",
                "availability": "saved_offline",
                "observedAt": None,
                "observedAtSource": "unavailable_saved_offline_file",
                "status": "saved",
                "fetchedAt": None,
                "officialLeagueApiObserved": False,
                "freshAtRefresh": False,
                "verifiedAtObservation": False,
                "verifiedAtRefresh": False,
                "strictPointInTime": False,
                "fallback": False,
                "sourceIdentity": {
                    "provider": "sleeper",
                    "savedSettings": (
                        f"data/sleeper/{league}/league-*.json"),
                },
            })
        else:
            sleeper_observed = _observe("sleeper")
            observed_text = sleeper_observed.isoformat()
            source_status["sleeper"] = _source(
                "ok", fetchedAt=observed_text, observedAt=observed_text)
            _put(db, f"sleeper:{league}:{username.casefold()}",
                 [settings, all_rosters, directory, owner, observed_text])
            scoring_input_source.update({
                "source": "sleeper_league_api_league_settings",
                "sourceClass": "fresh_official_league_api",
                "mode": "live_league_api_scoring_observed_at_refresh",
                "configurationClass": "live_league_api_fixed_scoring_at_refresh",
                "availability": "fresh_official_observation",
                "observedAt": observed_text,
                "observedAtSource": "refresh_issue_timestamp",
                "status": "ok",
                "fetchedAt": observed_text,
                "officialLeagueApiObserved": True,
                "freshAtRefresh": True,
                "verifiedAtObservation": True,
                "verifiedAtRefresh": True,
                "strictPointInTime": True,
                "fallback": False,
                "error": None,
                "sourceIdentity": {
                    "provider": "sleeper",
                    "endpoint": f"{sources.SLEEPER}/league/{league}",
                    "cacheKey": f"sleeper:{league}:{username.casefold()}",
                },
            })
    except OSError as error:
        cached = _get(db, f"sleeper:{league}:{username.casefold()}")
        cached_settings = None
        last = None
        if cached:
            try:
                cached_settings, all_rosters, directory, owner, last = cached
                settings = cached_settings
            except (TypeError, ValueError):
                settings = None
        if cached_settings is not None:
            observed_at = replay_origin._canonical_optional_timestamp(last)
            source_status["sleeper"] = _source(
                "stale", fetchedAt=last, error=str(error))
            scoring_input_source.update({
                "source": "cached_previous_league_api_settings",
                "sourceClass": "dated_cached_fallback_settings",
                "mode": "cached_previous_online_league_scoring_fallback",
                "configurationClass": "cached_previous_online_scoring_fallback",
                "availability": "stale_cached_fallback",
                "observedAt": observed_at,
                "observedAtSource": (
                    "cached_previous_refresh_issue_timestamp"
                    if observed_at is not None else
                    "unavailable_cached_observation_timestamp"),
                "status": "stale",
                "fetchedAt": last,
                "officialLeagueApiObserved": observed_at is not None,
                "freshAtRefresh": False,
                "verifiedAtObservation": observed_at is not None,
                "verifiedAtRefresh": False,
                "strictPointInTime": False,
                "fallback": True,
                "error": str(error),
                "sourceIdentity": {
                    "provider": "sleeper",
                    "cacheKey": f"sleeper:{league}:{username.casefold()}",
                    "cachedObservedAt": observed_at,
                    "cachedSource": "sleeper_league_inputs_at_refresh",
                },
            })
        else:
            settings, all_rosters, directory, owner = sources.saved_inputs(
                league, username)
            source_status["sleeper"] = _source(
                "saved", fetchedAt=None, error=str(error))
            scoring_input_source.update({
                "source": "saved_offline_league_settings_fallback",
                "sourceClass": "saved_offline_settings",
                "mode": "saved_offline_league_scoring_fallback",
                "configurationClass": "saved_offline_league_scoring_fallback",
                "availability": "saved_offline_fallback",
                "observedAt": None,
                "observedAtSource": "unavailable_saved_offline_file",
                "status": "saved",
                "fetchedAt": None,
                "officialLeagueApiObserved": False,
                "freshAtRefresh": False,
                "verifiedAtObservation": False,
                "verifiedAtRefresh": False,
                "strictPointInTime": False,
                "fallback": True,
                "error": str(error),
                "sourceIdentity": {
                    "provider": "sleeper",
                    "savedSettings": (
                        f"data/sleeper/{league}/league-*.json"),
                    "fallbackReason": str(error),
                },
            })

    chosen = [row for row in all_rosters if str(row.get("owner_id")) == str(owner)
              or str(owner) in (row.get("co_owners") or [])]
    if roster is not None:
        chosen = [row for row in chosen if str(row["roster_id"]) == roster]
    if len(chosen) != 1:
        raise ValueError("Select one Sleeper roster belonging to this username")
    roster = str(chosen[0]["roster_id"])
    weights = {key: float(value) for key, value in settings["scoring_settings"].items()}
    unsupported = sorted(key for key, value in weights.items() if value and key not in SUPPORTED)
    if unsupported:
        raise ValueError("Unsupported nonzero Sleeper scoring rules: " + ", ".join(unsupported))
    scoring_source_identity = dict(scoring_input_source.get("sourceIdentity") or {})
    scoring_source_identity.update({
        "leagueId": str(league),
        "settingsLeagueId": (str(settings.get("league_id"))
                             if settings.get("league_id") not in (None, "")
                             else None),
        "settingsSeason": (str(settings.get("season"))
                           if settings.get("season") not in (None, "")
                           else None),
        "settingsName": settings.get("name"),
    })
    scoring_source_labels = []
    if scoring_input_source.get("fallback"):
        if scoring_input_source.get("sourceClass") == "saved_offline_settings":
            scoring_source_labels.append(
                "SCORING_FROM_SAVED_OFFLINE_LEAGUE_SETTINGS_FALLBACK")
    scoring_source_provenance = (
        replay_origin.build_scoring_source_provenance(
            weights=weights,
            source=scoring_input_source["source"],
            source_class=scoring_input_source["sourceClass"],
            mode=scoring_input_source["mode"],
            configuration_class=scoring_input_source["configurationClass"],
            availability=scoring_input_source["availability"],
            observed_at=scoring_input_source["observedAt"],
            observed_at_source=scoring_input_source["observedAtSource"],
            available_at=issued,
            fresh_at_refresh=scoring_input_source["freshAtRefresh"],
            official_league_api_observed=scoring_input_source[
                "officialLeagueApiObserved"],
            verified_at_observation=scoring_input_source[
                "verifiedAtObservation"],
            verified_at_refresh=scoring_input_source["verifiedAtRefresh"],
            strict_point_in_time=scoring_input_source["strictPointInTime"],
            league_id=str(league),
            season=str(settings["season"]),
            roster_id=str(roster),
            requested_league=str(league),
            requested_season=str(settings["season"]),
            requested_roster=str(roster),
            source_identity=scoring_source_identity,
            approximation_labels=scoring_source_labels,
            fallback=bool(scoring_input_source.get("fallback")),
            extra={"error": scoring_input_source.get("error")}))
    source_status["scoring"] = {
        key: copy.deepcopy(scoring_source_provenance.get(key))
        for key in (
            "contractVersion", "source", "sourceClass", "mode",
            "configurationClass", "availability", "observedAt",
            "observedAtSource", "availableAt", "freshAtRefresh",
            "officialLeagueApiObserved", "verifiedAtObservation",
            "verifiedAtRefresh", "strictPointInTime",
            "scoringSourceVerified", "scoringVersion",
            "scoringWeightsSha256", "leagueId", "season", "rosterId",
            "requestedLeague", "requestedSeason", "requestedRoster",
            "sourceIdentity", "approximationLabels", "fallback")
    }
    source_status["scoring"].update({
        "status": scoring_input_source["status"],
        "fetchedAt": scoring_input_source["fetchedAt"],
    })
    if scoring_input_source.get("error"):
        source_status["scoring"]["error"] = scoring_input_source["error"]

    try:
        if offline:
            raise OSError("Offline schedule")
        schedule = sources.http_json(f"{sources.NBA}/staticData/scheduleLeagueV2_1.json")
        schedule_observed = _observe("schedule")
        schedule_observed_text = schedule_observed.isoformat()
        parsed_schedule = schedule_model.parse_nba_schedule(schedule)
        _put(db, "schedule", [schedule, schedule_observed_text])
        schedule_known = schedule_observed_text
        source_status["schedule"] = _source(
            "ok", fetchedAt=schedule_observed_text,
            observedAt=schedule_observed_text)
    except (OSError, KeyError, ValueError) as error:
        cached_schedule = _get(db, "schedule")
        schedule, time = cached_schedule or [sources.read_json(sources.WORKSPACE_ROOT / "data" / "schedule.json"), None]
        parsed_schedule = schedule_model.parse_nba_schedule(schedule)
        schedule_known = time or issued
        source_status["schedule"] = _source("saved" if offline else "stale", fetchedAt=time, error=str(error))
    if str(parsed_schedule.get("seasonYear") or "").split("-")[0] != str(settings["season"]):
        raise ValueError("NBA schedule and Sleeper league are from different seasons")
    schedule_revision = schedule_model.store_schedule_revision(
        db, parsed_schedule, source="nba_official_schedule", known_from=schedule_known,
        season=str(settings["season"]))
    boundary_revision = schedule_model.boundary_revision_for_cutoff(
        db, league=league, season=str(settings["season"]), cutoff=issued)
    boundaries = boundary_revision["boundaries"] if boundary_revision else []
    parsed_by_id = {str(game["gameId"]): game for game in parsed_schedule["games"]}
    games = schedule_model.forecastable_games(parsed_schedule)
    for game in games:
        raw_game = parsed_by_id.get(game["id"], {})
        assignment = schedule_model.assign_game_week(raw_game, boundaries)
        if assignment["week"] is not None:
            game["week"] = assignment["week"]
        game["weekAssignmentSource"] = assignment["weekAssignmentSource"]
        game["weekAssignmentVerified"] = assignment["weekAssignmentVerified"]
    source_status["schedule"].update({
        "scheduleVersion": schedule_revision["revisionId"],
        "boundaryRevisionId": boundary_revision["revisionId"] if boundary_revision else None,
        "boundariesVerified": bool(boundary_revision and boundary_revision.get("verified")),
        "boundarySource": boundary_revision.get("source") if boundary_revision else None,
        "boundaryObservedAt": boundary_revision.get("observedAt") if boundary_revision else None,
        "boundaryObservedAtExplicit": (bool(boundary_revision.get("observedAtExplicit"))
                                       if boundary_revision else False),
        "boundaryKnownFrom": boundary_revision.get("knownFrom") if boundary_revision else None,
        "boundaryRecordedAt": boundary_revision.get("recordedAt") if boundary_revision else None,
        "boundaryEffectiveAvailableAt": (boundary_revision.get("effectiveAvailableAt")
                                         if boundary_revision else None),
        "boundaryAvailabilityBasis": (boundary_revision.get("availabilityBasis")
                                      if boundary_revision else None),
        "boundaryAvailabilityReason": (boundary_revision.get("availabilityReason")
                                       if boundary_revision else None),
        "boundaryAvailabilityContractVersion": (
            boundary_revision.get("availabilityContractVersion")
            if boundary_revision else None),
        "boundarySourceVersion": boundary_revision.get("sourceVersion") if boundary_revision else None,
        "boundarySourceHash": boundary_revision.get("sourceHash") if boundary_revision else None,
    })
    teams = parsed_schedule.get("teams") or {}
    et_day = now.astimezone(sources.ET).date()
    window_state = refresh_week_window(
        league=league, season=settings["season"], boundaries=boundaries,
        boundary_revision=boundary_revision, issued=issued, et_day=et_day,
        games=games)
    current_week = window_state["currentWeek"]
    next_week = window_state["nextWeek"]
    forecast_weeks = list(window_state["forecastWeeks"])
    week_context = window_state["weekContext"]
    calendar = window_state["calendar"]
    current_end_year = int(settings["season"]) + 1

    focus_players = _refresh_focus_players(
        db, league, roster, chosen[0], as_of=visibility_at)
    # Sync schedule coverage before archive import so a verified archive final
    # inherits this refresh's schedule identity (tipoff/status/week) at the
    # shared observation instant.  Without this ordering, a rebuild from an
    # empty final-coverage state records an archive final without schedule
    # fields and the subsequent catch-up sync rejects the same-instant state
    # change as a conflicting verified final.  Coverage seasons use the NBA
    # season end year (matching archive partitions) rather than the Sleeper
    # start-year label used by snapshots.
    coverage_season = str(current_end_year)
    schedule_games_for_coverage = parsed_schedule.get("games") or []
    final_coverage.sync_schedule_coverage(
        db, schedule_games_for_coverage, now, season=coverage_season,
        focus_players=focus_players,
        schedule_revision_id=schedule_revision.get("revisionId"),
        schedule_source=schedule_revision.get("source"),
        schedule_known_from=schedule_revision.get("knownFrom"))

    same_day_finals = {g["id"] for g in games if g["date"] == et_day.isoformat()
                       and g["status"] == 3 and ts(g["tipoff"]) < now}
    reports, archives = _import_archive(db, (current_end_year - 1, current_end_year), now, archive_dir, offline,
                                       same_day_finals)
    source_status["archive"] = archives or [_source("saved")]
    source_status["recentFinals"] = _catch_up_finals(
        db, games, now, schedule_games=parsed_schedule.get("games") or [],
        offline=offline, focus_players=focus_players,
        season=coverage_season, schedule_revision=schedule_revision)
    if not db.execute("SELECT 1 FROM appearances LIMIT 1").fetchone():
        raise LookupError("No training history loaded. Refresh with network access or a local --archive-dir.")
    latest = {}
    histories = defaultdict(list)
    season_start = min(game["date"] for game in games)
    fit_hash = hashlib.sha256()
    for (body,) in db.execute("SELECT body FROM appearances WHERE date<=? ORDER BY date,game", (et_day.isoformat(),)):
        row = unpack(body)
        if row["date"] == et_day.isoformat() and row["game"] not in same_day_finals:
            continue
        histories[row["player"]].append(row)
        fit_hash.update(body)
        if row["min"] > 0 and row["date"] >= season_start:
            latest[row["player"]] = row["team"]
        # Official finals can introduce players after the bundled index was built.
        if row.get("boxSource") == "nba_final_box" and row.get("playerName"):
            names[row["player"]] = row["playerName"]
    for (body,) in db.execute("SELECT body FROM team_games ORDER BY game,team"):
        fit_hash.update(body)
    fit_signature = fit_hash.hexdigest()[:24]
    people, by_sleeper = sources.build_identity(directory, names, latest, teams)
    team_ids = {abbr: tid for tid, abbr in teams.items()}
    roster_players = [str(key) for key in chosen[0].get("players") or []]
    owners = {str(pid): str(row["roster_id"]) for row in all_rosters for pid in (row.get("players") or [])}
    for person in people.values():
        person["fantasyRosterId"] = owners.get(person.get("sleeperId"))
        person["nbaTeamId"] = team_ids.get(person.get("team"))
    lookup = {player: people[nba] for player, nba in by_sleeper.items() if nba in people}
    player_teams = {
        str(pid): person.get("team")
        for pid, person in people.items() if person.get("team")}

    saved = [entry for entry in (_get(db, "future_injuries") or [])
             if not (isinstance(entry, (list, tuple)) and len(entry) >= 3
                     and isinstance(entry[2], dict)
                     and entry[2].get("statusSource") == SLEEPER_INJURY_SOURCE)]
    games_by_id = {}
    for raw_game in parsed_schedule.get("games") or []:
        game_id = str(raw_game.get("gameId") or raw_game.get("id") or "")
        if game_id:
            games_by_id[game_id] = {**games_by_id.get(game_id, {}), **raw_game}
    for game in games:
        game_id = str(game.get("id") or "")
        if game_id:
            games_by_id[game_id] = {**games_by_id.get(game_id, {}), **game}

    cache_entries, malformed_cache = _legacy_cache_entries(saved)
    cache_map, cache_info = _prepare_legacy_injury_rows(
        cache_entries, source_label="future_injuries_cache", now=now,
        games_by_id=games_by_id, team_ids=team_ids, people=people,
        default_status_source="NBA_INJURY_REPORT",
        malformed=malformed_cache)
    archive_entries = []
    malformed_archive = []
    if isinstance(reports, dict):
        for raw_key, injury in reports.items():
            if (isinstance(raw_key, (list, tuple)) and len(raw_key) >= 2
                    and isinstance(injury, dict)):
                archive_entries.append(
                    ((str(raw_key[0]), str(raw_key[1])), dict(injury)))
            else:
                malformed_archive.append({
                    "source": "archive_reports",
                    "reason": "malformed_archive_report_row",
                    "detail": f"invalid archive report key/body {raw_key!r}"})
    archive_map, archive_info = _prepare_legacy_injury_rows(
        archive_entries, source_label="archive_reports", now=now,
        games_by_id=games_by_id, team_ids=team_ids, people=people,
        default_status_source="NBA_INJURY_REPORT_ARCHIVE",
        malformed=malformed_archive)

    def durable_layer():
        return _resolve_durable_refresh_injuries(
            db, now, games_by_id=games_by_id, team_ids=team_ids,
            people=people)

    durable_selected, durable_keys, durable_info = durable_layer()
    injuries, selection_summary, durable_backed = _assemble_refresh_injuries(
        now=now, durable_selected=durable_selected,
        durable_keys=durable_keys, durable_info=durable_info,
        cache_map=cache_map, cache_info=cache_info,
        archive_map=archive_map, archive_info=archive_info,
        games_by_id=games_by_id, team_ids=team_ids, people=people)
    if pdf is not None or not offline:
        injury_observed = _observe("injuries")
        injury_observed_source = ("refresh_cutoff" if injury_observed.isoformat() == issued
                                  else "refresh_observation")
        try:
            (report_time, official, submitted,
             report_edition) = sources.latest_injuries(
                names, games, pdf, now, include_edition=True, observed_at=injury_observed,
                observed_at_source=injury_observed_source, player_teams=player_teams)
        except (OSError, ValueError, RuntimeError,
                subprocess.SubprocessError) as error:
            outcome = injury_report_history.summarize_ingest_result({
                "disposition": "unavailable",
                "status": "source_unavailable",
                "persistenceStatus": "unavailable",
                "failureClass": "source_fetch_or_parse_failed",
                "retryable": isinstance(
                    error, (OSError, subprocess.SubprocessError, RuntimeError)),
                "durableEditionStored": False,
                "error": str(error),
                "errorType": type(error).__name__,
            })
            live_available = bool(injuries)
            diagnostics = _injury_history_diagnostics(
                db, outcome, now=now, source_fetch="unavailable",
                live_status_available=live_available,
                live_gating_applied=live_available,
                live_report_applied=False, attempted=False,
                live_map=injuries, match_live=True,
                selection=selection_summary,
                durable_backed=durable_backed,
                note=("official injury report fetch/parse failed; no new "
                      "report applied"))
            source_status["injuries"] = _injury_source_entry(
                diagnostics,
                status=("archived" if reports else "unavailable"),
                error=str(error), selection=selection_summary,
                rows=len(injuries))
        else:
            if report_time > now:
                outcome = _injury_ingest_outcome(
                    db, report_edition, now, observed_at=injury_observed, player_teams=player_teams)
                outcome = _injury_outcome_identity(
                    outcome, report_edition, now, observed_at=injury_observed, player_teams=player_teams)
                live_available = bool(injuries)
                if outcome.get("disposition") == "future_rejected":
                    future_note = ("report publication exceeds refresh cutoff; "
                                   "rejection audited and no edition or live "
                                   "gating was applied")
                else:
                    future_note = ("report publication exceeds refresh cutoff; "
                                   "durable rejection could not be recorded")
                diagnostics = _injury_history_diagnostics(
                    db, outcome, now=now, source_fetch="ok",
                    live_status_available=live_available,
                    live_gating_applied=live_available,
                    live_report_applied=False, attempted=True,
                    published_at=report_time.isoformat(),
                    live_map=injuries, match_live=True,
                    selection=selection_summary,
                    durable_backed=durable_backed,
                    note=future_note)
                source_status["injuries"] = _injury_source_entry(
                    diagnostics,
                    status=("archived" if reports else "unavailable"),
                    error="Injury report is newer than the refresh cutoff",
                    selection=selection_summary, rows=len(injuries))
            else:
                outcome = _injury_ingest_outcome(
                    db, report_edition, now, observed_at=injury_observed, player_teams=player_teams)
                outcome = _injury_outcome_identity(
                    outcome, report_edition, now, observed_at=injury_observed, player_teams=player_teams)
                disposition = outcome.get("disposition")
                canonical = None
                if disposition in ("accepted", "duplicate", "conflict"):
                    canonical = _injury_canonical_live_view(
                        db, outcome.get("canonicalEditionId"))
                canonical_published = (canonical.get("publishedAt")
                                       if canonical is not None else None)
                if canonical is not None:
                    durable_selected, durable_keys, durable_info = durable_layer()
                    injuries, selection_summary, durable_backed = (
                        _assemble_refresh_injuries(
                            now=now, durable_selected=durable_selected,
                            durable_keys=durable_keys,
                            durable_info=durable_info,
                            cache_map=cache_map, cache_info=cache_info,
                            archive_map=archive_map,
                            archive_info=archive_info,
                            games_by_id=games_by_id, team_ids=team_ids,
                            people=people, canonical_view=canonical))
                    if canonical.get("publishedAt"):
                        try:
                            report_time = _injury_parse_time(
                                canonical["publishedAt"],
                                "canonical publication")
                        except (TypeError, ValueError):
                            pass
                    live_report_applied = True
                    live_gating_applied = True
                    match_live = False
                    rows_value = len(canonical["official"])
                elif disposition == "conflict":
                    # Never apply rejected conflicting incoming content: the
                    # previously accepted durable/legacy selection remains.
                    live_report_applied = False
                    live_gating_applied = bool(injuries)
                    match_live = True
                    rows_value = 0
                else:
                    durable_selected, durable_keys, durable_info = durable_layer()
                    report_dt = (report_time if isinstance(report_time, datetime)
                                 else _injury_parse_time(
                                     report_time, "report_time"))
                    report_dt = report_dt.astimezone(timezone.utc)
                    injuries, selection_summary, durable_backed = (
                        _assemble_refresh_injuries(
                            now=now, durable_selected=durable_selected,
                            durable_keys=durable_keys,
                            durable_info=durable_info,
                            cache_map=cache_map, cache_info=cache_info,
                            archive_map=archive_map,
                            archive_info=archive_info,
                            games_by_id=games_by_id, team_ids=team_ids,
                            people=people, live_official=official,
                            live_submitted=submitted,
                            live_report_dt=report_dt, live_edition=report_edition,
                            live_observed=injury_observed,
                            live_source=(report_edition.get("source")
                                         if isinstance(report_edition, dict)
                                         else "NBA_INJURY_REPORT"),
                            live_provenance=(
                                "live_only_official_report_persistence_failed")))
                    live_report_applied = True
                    live_gating_applied = True
                    match_live = False
                    rows_value = len(official)
                published_dt = (report_time if isinstance(report_time, datetime)
                                else _injury_parse_time(
                                    report_time, "report_time"))
                published_text = published_dt.astimezone(timezone.utc).isoformat()
                conflict_note = None
                if canonical is None and disposition == "conflict":
                    conflict_note = (
                        "same-publication conflict recorded; accepted edition "
                        "content could not be loaded, so previous live injury "
                        "evidence was preserved")
                diagnostics = _injury_history_diagnostics(
                    db, outcome, now=now, source_fetch="ok",
                    live_status_available=True,
                    live_gating_applied=live_gating_applied,
                    live_report_applied=live_report_applied, attempted=True,
                    published_at=canonical_published or published_text,
                    live_map=injuries, match_live=match_live,
                    selection=selection_summary,
                    durable_backed=durable_backed,
                    note=conflict_note)
                source_status["injuries"] = _injury_source_entry(
                    diagnostics, status="ok",
                    publishedAt=canonical_published or published_text,
                    rows=rows_value, selection=selection_summary)
    else:
        archive_outcome = _injury_archive_outcome(archives)
        if archive_outcome is not None:
            outcome = archive_outcome
            attempted = True
        else:
            history_summary = injury_report_history.edition_history_summary(
                db, as_of=now.isoformat())
            if history_summary.get("latest") is not None:
                latest = history_summary["latest"]
                outcome = injury_report_history.summarize_ingest_result({
                    "disposition": "accepted",
                    "status": "reused_durable_edition",
                    "persistenceStatus": "stored",
                    "retryable": False,
                    "accepted": False,
                    "durableEditionStored": True,
                    "canonicalEditionId": latest.get("editionId"),
                    "publishedAt": latest.get("publishedAt"),
                    "source": latest.get("source"),
                })
            else:
                outcome = injury_report_history.summarize_ingest_result({
                    "disposition": "unavailable",
                    "status": "unavailable",
                    "persistenceStatus": "unavailable",
                    "failureClass": "no_durable_report_edition",
                    "retryable": False,
                    "durableEditionStored": False,
                })
            attempted = False
        if outcome.get("disposition") == "conflict":
            # Archive-legacy report rows at a conflicting publication instant
            # must not overwrite the accepted canonical edition in live status.
            for edition_id in ((outcome.get("archiveHistory") or {})
                               .get("conflictExistingEditionIds") or ()):
                accepted_view = _injury_canonical_live_view(db, edition_id)
                if accepted_view is None:
                    continue
                try:
                    accepted_dt = _injury_parse_time(
                        accepted_view["publishedAt"],
                        "accepted edition publication")
                except (TypeError, ValueError):
                    continue
                for key, item in list(injuries.items()):
                    if item.get("statusSource") not in (
                            "NBA_INJURY_REPORT_ARCHIVE", "archive_reports"):
                        continue
                    raw_time = (item.get("statusPublishedAt")
                                or item.get("publishedAt"))
                    try:
                        same_instant = bool(
                            raw_time and _injury_parse_time(
                                raw_time, "legacy archive publication")
                            == accepted_dt)
                    except (TypeError, ValueError):
                        same_instant = False
                    if same_instant:
                        injuries.pop(key, None)
                for key, accepted in accepted_view["official"].items():
                    key = (str(key[0]), str(key[1]))
                    existing = injuries.get(key)
                    if existing is None:
                        injuries[key] = accepted
                        continue
                    try:
                        existing_dt = _injury_parse_time(
                            existing.get("statusPublishedAt")
                            or existing.get("publishedAt"),
                            "existing publication")
                    except (TypeError, ValueError):
                        existing_dt = None
                    if existing_dt is None or existing_dt <= accepted_dt:
                        injuries[key] = accepted
        offline_status = "archived" if reports else "saved"
        live_available = bool(injuries)
        diagnostics = _injury_history_diagnostics(
            db, outcome, now=now, source_fetch=offline_status,
            live_status_available=live_available,
            live_gating_applied=live_available,
            live_report_applied=False, attempted=attempted,
            live_map=injuries, match_live=True,
            selection=selection_summary, durable_backed=durable_backed)
        source_status["injuries"] = _injury_source_entry(
            diagnostics, status=offline_status, rows=len(injuries),
            selection=selection_summary)

    window = [g for g in games if g["week"] in set(forecast_weeks)]
    future_games = [g for g in window if g["status"] == 1 and ts(g["tipoff"]) > now]
    future = defaultdict(list)
    for g in future_games:
        future[g["home"]].append(g)
        future[g["away"]].append(g)
    future_ids = {g["id"] for g in future_games}
    final_injuries = {}
    final_excluded = []
    for key, injury in injuries.items():
        if not isinstance(injury, dict):
            final_excluded.append({
                "gameId": key[0], "playerId": key[1],
                "reason": "malformed_selected_injury_row"})
            continue
        if key[0] not in future_ids:
            continue
        try:
            published_dt = _injury_parse_time(
                injury.get("statusPublishedAt") or injury.get("publishedAt"),
                "final injury publication")
        except (TypeError, ValueError) as error:
            final_excluded.append({
                "gameId": key[0], "playerId": key[1],
                "reason": "missing_or_malformed_final_publication_time",
                "error": str(error)})
            continue
        if published_dt > now.astimezone(timezone.utc):
            final_excluded.append({
                "gameId": key[0], "playerId": key[1],
                "reason": "final_publication_after_cutoff",
                "value": published_dt.isoformat(),
                "cutoff": now.astimezone(timezone.utc).isoformat()})
            continue
        try:
            observed_dt = _injury_optional_time(
                injury.get("observedAt"), "final injury observation")
            selected_dt = _injury_optional_time(
                injury.get("selectedAvailability"),
                "final selected availability")
        except (TypeError, ValueError) as error:
            final_excluded.append({
                "gameId": key[0], "playerId": key[1],
                "reason": "missing_or_malformed_final_observation_time",
                "error": str(error)})
            continue
        cutoff = now.astimezone(timezone.utc)
        if observed_dt is not None and observed_dt > cutoff:
            final_excluded.append({
                "gameId": key[0], "playerId": key[1],
                "reason": "final_observation_after_cutoff",
                "value": observed_dt.isoformat(),
                "cutoff": cutoff.isoformat()})
            continue
        if selected_dt is not None and selected_dt > cutoff:
            final_excluded.append({
                "gameId": key[0], "playerId": key[1],
                "reason": "final_selected_availability_after_cutoff",
                "value": selected_dt.isoformat(),
                "cutoff": cutoff.isoformat()})
            continue
        final_injuries[key] = injury
    if final_excluded:
        selection_summary.setdefault(
            "finalEligibilityExcludedRows", []).extend(final_excluded)
        counts = selection_summary.setdefault("exclusionsByReason", {})
        for row in final_excluded:
            reason = row.get("reason") or "final_eligibility_excluded"
            counts[reason] = counts.get(reason, 0) + 1
    injuries = final_injuries
    final_keys = set(injuries)
    selection_summary["selected"] = [
        row for row in selection_summary.get("selected") or []
        if (row.get("gameId"), row.get("playerId")) in final_keys]
    selection_summary["selectedRows"] = len(injuries)
    selection_summary["durableSelectedRows"] = sum(
        1 for row in selection_summary["selected"]
        if row.get("source") == "durable_edition_ledger")
    selection_summary["legacySelectedRows"] = sum(
        1 for row in selection_summary["selected"] if row.get("legacy"))
    selection_summary["liveOnlySelectedRows"] = sum(
        1 for row in selection_summary["selected"] if row.get("liveOnly"))
    pdf_secondary_available = bool(injuries or (source_status.get("injuries") or {}).get("status") == "ok")
    # D36 primary/secondary live availability selection.  A fresh verified
    # Sleeper directory decides the online live gate; the official PDF path
    # remains fetched, parsed, durably ingested and used as secondary
    # verification/fallback.  Offline refresh and strict historical replay
    # never read a Sleeper observation as an official/historical fact.
    sleeper_fresh = (
        not offline
        and source_status.get("sleeper", {}).get("status") == "ok")
    if sleeper_fresh:
        try:
            sleeper_adapter = sources.sleeper_injuries(
                directory, people, by_sleeper, observed_at=sleeper_observed,
                refresh_cutoff=now, fresh=True)
        except Exception as error:
            sleeper_adapter = _sleeper_primary_unavailable(
                "unavailable_adapter_error",
                f"{type(error).__name__}: {error}",
                observed_at=issued, refresh_cutoff=issued)
    elif offline:
        sleeper_adapter = _sleeper_primary_unavailable(
            "unavailable_offline",
            "offline_refresh_has_no_fresh_sleeper_observation",
            refresh_cutoff=issued)
    elif source_status.get("sleeper", {}).get("status") == "stale":
        sleeper_adapter = _sleeper_primary_unavailable(
            "unavailable_stale_cached_directory",
            "cached_sleeper_directory_is_not_a_fresh_observation",
            refresh_cutoff=issued)
    else:
        sleeper_adapter = _sleeper_primary_unavailable(
            f"unavailable_{source_status.get('sleeper', {}).get('status') or 'unknown'}",
            "no_fresh_sleeper_observation", refresh_cutoff=issued)
    sleeper_selection = _sleeper_primary_selection(
        sleeper_adapter, people=people, team_ids=team_ids,
        future_games=future_games, now=now, known_teams=set(team_ids))
    sleeper_selected = sleeper_selection["selected"]
    primary_diag = dict(sleeper_selection["diagnostics"])
    base_persistence = {
        "source": SLEEPER_INJURY_SOURCE,
        "persisted": False,
        "inserted": False,
        "idempotentRepeat": False,
        "snapshotId": _sleeper_snapshot_identity(
            league, roster, issued, sleeper_adapter.get("payloadSha256")),
        "payloadSha256": sleeper_adapter.get("payloadSha256"),
        "playersSha256": sleeper_adapter.get("playersSha256"),
        "observedAt": sleeper_adapter.get("observedAt"),
        "rowsStored": 0,
        "liveOnly": False,
        "liveOnlyReason": None,
        "skipped": True,
    }
    persistence = base_persistence
    if sleeper_fresh and sleeper_adapter.get("usable"):
        try:
            persistence = _persist_sleeper_injury_snapshot(
                db, league=league, roster=roster,
                observed_at=sleeper_adapter.get("observedAt"),
                adapter=sleeper_adapter,
                rows=sleeper_selected.values(),
                recorded_at=issued)
        except Exception as error:
            persistence = {
                **base_persistence,
                "persisted": False,
                "skipped": False,
                "liveOnly": True,
                "liveOnlyReason": "snapshot_persistence_failed",
                "rowsStored": 0,
                "error": str(error),
                "errorType": type(error).__name__,
            }
    else:
        persistence = {
            **base_persistence,
            "skipped": True,
            "liveOnlyReason": (sleeper_adapter.get("reason")
                               or sleeper_adapter.get("status")),
        }
    primary_diag["persistence"] = {
        key: persistence.get(key) for key in (
            "source", "persisted",
            "snapshotId", "payloadSha256", "playersSha256", "observedAt",
            "rowsStored", "liveOnly", "liveOnlyReason", "skipped",
            "error", "errorType")
        if key in persistence and (
            persistence.get(key) is not None
            or key in ("persisted", "liveOnly", "skipped"))
    }
    primary_diag["selectedCount"] = len(sleeper_selected)
    primary_diag["selectedGatingCount"] = sum(
        1 for row in sleeper_selected.values() if row.get("gating"))

    pdf_filtered = dict(injuries)
    selected_injuries = {
        key: dict(value) for key, value in pdf_filtered.items()}
    comparisons = []
    for key, row in sorted(sleeper_selected.items()):
        pdf_row = pdf_filtered.get(key)
        comparison = _sleeper_pdf_comparison(
            row, pdf_row, pdf_available=pdf_secondary_available)
        merged = _sleeper_selected_row_with_comparison(
            row, comparison, persistence)
        selected_injuries[key] = merged
        comparisons.append({
            "gameId": key[0], "playerId": key[1],
            "sleeperId": row.get("sleeperId"),
            "comparison": comparison["comparison"],
            "conflict": bool(comparison["conflict"]),
            "sleeperStatus": row.get("status"),
            "sleeperRawStatus": comparison["sleeperRawStatus"],
            "sleeperGatingBucket": comparison["sleeperBucket"],
            "pdfStatus": (pdf_row.get("status") if pdf_row else None),
            "pdfRawStatus": comparison["pdfRawStatus"],
            "pdfStatusSource": comparison["pdfStatusSource"],
            "pdfGatingBucket": comparison["pdfBucket"],
            "selectedSource": SLEEPER_INJURY_SOURCE,
        })
    for key, value in list(selected_injuries.items()):
        if value.get("statusSource") == SLEEPER_INJURY_SOURCE:
            continue
        value.setdefault("statusRaw", value.get("status"))
        value.setdefault("source",
                         value.get("statusSource") or "NBA_INJURY_REPORT")
        value.setdefault("observedAt",
                         value.get("statusPublishedAt")
                         or value.get("publishedAt"))
        value.setdefault("conflict", False)
    entry = source_status.get("injuries")
    if not isinstance(entry, dict):
        entry = _source("unavailable")
        source_status["injuries"] = entry
    entry["primary"] = primary_diag
    entry["primarySource"] = SLEEPER_INJURY_SOURCE
    entry["primaryAvailable"] = bool(sleeper_adapter.get("usable"))
    entry["primaryStatus"] = sleeper_adapter.get("status")
    entry["primaryObservedAt"] = sleeper_adapter.get("observedAt")
    entry["secondary"] = {
        "source": "NBA_INJURY_REPORT",
        "available": bool(pdf_secondary_available),
        "fetchStatus": entry.get("status"),
        "selectedRows": len(pdf_filtered),
        "historyDisposition": entry.get("historyDisposition"),
        "historicalEvidenceVerified": entry.get("historicalEvidenceVerified"),
        "liveOnly": bool((entry.get("history") or {}).get("liveOnly")),
    }
    entry["comparisons"] = comparisons
    entry["comparisonCounts"] = {
        "agrees": sum(1 for item in comparisons
                      if item["comparison"] == "agrees"),
        "conflict": sum(1 for item in comparisons
                        if item["comparison"] == "conflict"),
        "secondaryUnavailable": sum(
            1 for item in comparisons
            if item["comparison"] == "secondary_unavailable"),
    }
    entry["sleeper"] = {
        "source": SLEEPER_INJURY_SOURCE,
        "available": bool(sleeper_adapter.get("usable")),
        "status": sleeper_adapter.get("status"),
        "observedAt": sleeper_adapter.get("observedAt"),
        "payloadSha256": sleeper_adapter.get("payloadSha256"),
        "selectedCount": len(sleeper_selected),
        "persisted": bool(persistence.get("persisted")),
        "liveOnly": bool(persistence.get("liveOnly")),
        "snapshotId": persistence.get("snapshotId"),
    }
    injuries = selected_injuries
    _put(db, "future_injuries", (
        [(g, p, i) for (g, p), i in pdf_filtered.items()]
        + [(g, p, selected_injuries[(g, p)]) for (g, p) in sorted(
            sleeper_selected, key=lambda key: (key[0], key[1]))]
    ))
    try:
        old = snapshot(db, league, roster, as_of=visibility_at)
    except LookupError:
        old = {"forecasts": {}}
    old_ids = {(pid, g["gameId"]): g.get("forecastId") for pid, projections in old["forecasts"].items()
               for g in projections}

    # Shared point-in-time origin builder.  Live refresh and every replay path
    # consume the same resolved appearance/team revisions, role/closing state,
    # schedule, identity, scoring and calibration configuration.
    forecasts = {}
    results = {}
    week_by_game = {g["id"]: g["week"] for g in window}
    score_version = scoring_version(weights)
    index = replay_origin.EvidenceIndex(db)
    refresh_schedule = {
        "available": True, "source": "refresh_schedule_revision",
        "revisionId": schedule_revision["revisionId"], "knownFrom": schedule_known,
        "season": str(settings["season"]),
        "boundaryRevisionId": boundary_revision["revisionId"] if boundary_revision else None,
        "boundarySource": (boundary_revision.get("source")
                           if boundary_revision else None),
        "boundaryObservedAt": (boundary_revision.get("observedAt")
                               if boundary_revision else None),
        "boundaryObservedAtExplicit": (bool(boundary_revision.get("observedAtExplicit"))
                                       if boundary_revision else False),
        "boundaryObservationMissing": (bool(boundary_revision.get("observationMissing"))
                                       if boundary_revision else None),
        "boundarySourceVersion": (boundary_revision.get("sourceVersion")
                                  if boundary_revision else None),
        "boundarySourceHash": (boundary_revision.get("sourceHash")
                               if boundary_revision else None),
        "boundaryKnownFrom": (boundary_revision.get("knownFrom")
                              if boundary_revision else None),
        "boundaryRecordedAt": (boundary_revision.get("recordedAt")
                               if boundary_revision else None),
        "boundaryEffectiveAvailableAt": (
            boundary_revision.get("effectiveAvailableAt")
            if boundary_revision else None),
        "boundaryAvailabilityBasis": (
            boundary_revision.get("availabilityBasis")
            if boundary_revision else None),
        "boundaryAvailabilityReason": (
            boundary_revision.get("availabilityReason")
            if boundary_revision else None),
        "boundaryAvailabilityBackdatedClaim": (
            bool(boundary_revision.get("availabilityBackdatedClaim"))
            if boundary_revision else False),
        "boundaryEarlierPublicationVerified": (
            bool(boundary_revision.get("earlierPublicationVerified"))
            if boundary_revision else False),
        "boundaryAvailabilityContractVersion": (
            boundary_revision.get("availabilityContractVersion")
            if boundary_revision else None),
        "boundaryVerified": (boundary_revision.get("verified")
                             if boundary_revision else False),
        "boundaryProvisional": (boundary_revision.get("provisional")
                                if boundary_revision else True),
        "boundaryReason": (None if boundary_revision is not None else
                           "NO_MATCHUP_BOUNDARY_REVISION_FOR_REQUESTED_SCOPE"),
        "calendarScope": {
            "requestedLeague": str(league),
            "requestedSeason": str(settings["season"]),
            "resolvedLeagueId": (boundary_revision.get("leagueId")
                                 if boundary_revision else None),
            "resolvedSeason": (boundary_revision.get("season")
                               if boundary_revision else None),
        },
        "games": games, "teams": parsed_schedule.get("teams") or {},
        "boundaries": boundaries, "strictProspective": True, "approximations": [],
    }
    evidence = index.evidence(
        issued, policy="refresh", date_bound_inclusive=et_day,
        include_same_day_finals=True, same_day_date=et_day.isoformat(),
        allowed_same_day_games=same_day_finals,
        scoring_weights=weights,
        scoring_provenance=scoring_source_provenance,
        _trusted_scoring_source=replay_origin._SCORING_PROVENANCE_TRUST,
        model_version=VERSION, scoring_version_value=score_version,
        calibration_mode="artifact_then_uncalibrated",
        include_team=True, include_role_events=True, include_injuries=True,
        include_opportunity=False, include_schedule=True,
        league=league, season=str(settings["season"]), roster=roster,
        schedule_info=refresh_schedule)
    resolved_scoring_provenance = evidence.get("scoringProvenance") or {}
    snapshot_scoring_provenance = {
        key: copy.deepcopy(resolved_scoring_provenance.get(key))
        for key in (
            "provenanceContractVersion", "provenanceAvailable", "source",
            "sourceClass", "scoringSourceClass", "mode", "sourceMode",
            "configurationClass", "sourceConfigurationClass", "availability",
            "scoringAvailability", "observedAt", "observedAtSource",
            "availableAt", "freshAtRefresh", "officialLeagueApiObserved",
            "verifiedAtObservation", "verifiedAtRefresh", "strictPointInTime",
            "scoringSourceVerified", "strictEvidenceBasis",
            "strictClaimRejected", "scoringProvenanceStatus",
            "provenanceConflicts", "scoringVersion", "scoringWeightsSha256",
            "leagueId", "season", "rosterId", "requestedLeague",
            "requestedSeason", "requestedRoster", "sourceIdentity",
            "scoringSourceIdentity", "approximationLabels", "fallback",
            "liveLeagueApiObservation", "error")
        if key in resolved_scoring_provenance}
    snapshot_scoring_provenance["contractVersion"] = (
        replay_origin.SCORING_SOURCE_PROVENANCE_VERSION)
    snapshot_scoring_provenance["snapshotIssuedAt"] = issued
    snapshot_scoring_provenance["fallback"] = bool(
        scoring_source_provenance.get("fallback"))
    snapshot_scoring_provenance["sourceIdentity"] = copy.deepcopy(
        resolved_scoring_provenance.get("scoringSourceIdentity")
        or resolved_scoring_provenance.get("sourceIdentity")
        or scoring_source_provenance.get("sourceIdentity"))
    if scoring_source_provenance.get("error"):
        snapshot_scoring_provenance["error"] = scoring_source_provenance[
            "error"]
    else:
        snapshot_scoring_provenance.pop("error", None)
    source_status["scoring"] = {
        **copy.deepcopy(snapshot_scoring_provenance),
        "status": scoring_input_source["status"],
        "fetchedAt": scoring_input_source["fetchedAt"],
    }
    histories = evidence["histories"]
    team_history = evidence["teamHistory"]
    team_game_rows = evidence["teamRows"]
    pace_by_game = evidence["paceByGame"]
    coverage = max((r["date"] for rows in histories.values() for r in rows), default=None)
    fit_hash = hashlib.sha256()
    for date_key in sorted({r["date"] for rows in histories.values() for r in rows}):
        for pid in sorted(histories):
            for row in histories[pid]:
                if row["date"] == date_key:
                    fit_hash.update(pack(row))
    for row in sorted(team_game_rows, key=lambda r: (str(r.get("game")), str(r.get("team")))):
        fit_hash.update(pack(row))
    fit_signature = fit_hash.hexdigest()[:24]
    # Calibration configuration: prefer an eligible archived artifact, refresh
    # a stale fitted release on the current histories, otherwise keep the
    # explicitly labelled uncalibrated fallback.  D01b: a new fit is installed
    # into serving/cache keys only when its D01a disposition explicitly
    # declares it deployable and its current model/scoring/scope, provenance
    # and applicable real-evidence release gate all pass.  Rejected or
    # malformed attempts are retained separately and never displace an
    # existing eligible artifact or its legacy pointer.
    validation = evidence.get("calibration")
    selection = evidence.get("calibrationSelection") or {}
    selected_payload = selection.get("payload") if selection.get("available") else None
    previous_eligible = bool(
        selection.get("available") and isinstance(validation, dict)
        and validation.get("source") != "uncalibrated_fallback")
    stale = bool(
        not isinstance(validation, dict)
        or validation.get("source") == "uncalibrated_fallback"
        or "boxScoreCountStats" not in validation
        or (selected_payload and coverage and coverage > (
            datetime.fromisoformat(str(validation.get("through") or "1900-01-01")) + timedelta(days=7)
        ).date().isoformat()))
    calibration_fit_attempt = None
    calibration_diagnostic_key = None
    if refit_calibration and stale and coverage:
        from .calibration import fit_release
        calibration_fit_diagnostics = {}
        fitted_validation = fit_release(
            histories, team_history, weights, coverage,
            role_events=evidence.get("roleEvents"),
            pace_by_game=pace_by_game,
            evidence_index=index,
            league=str(league), season=str(settings["season"]),
            roster=str(roster),
            scoring_provenance=evidence.get("scoringProvenance"),
            fit_information_cutoff=issued,
            fit_cutoff_source="refresh_issued",
            label_source=db,
            diagnostics=calibration_fit_diagnostics)
        fit_disposition = None
        if fitted_validation is not None:
            if isinstance(fitted_validation, dict):
                scoring_sha = (
                    (evidence.get("scoringProvenance") or {}).get(
                        "scoringWeightsSha256")
                    if isinstance(evidence.get("scoringProvenance"), dict)
                    else None)
                if scoring_sha is None:
                    scoring_sha = replay_origin._scope_digest(
                        {key: weights[key] for key in sorted(weights)})
                fit_disposition = replay_origin.calibration_result_disposition(
                    fitted_validation, model_version=VERSION,
                    scoring_version_value=score_version,
                    scope={
                        "league": str(league),
                        "season": str(settings["season"]),
                        "roster": str(roster),
                        "scoring_weights_sha256": scoring_sha,
                    },
                    context="refresh_fit")
            else:
                fit_disposition = {
                    "contractVersion":
                        replay_origin.CALIBRATION_SERVING_CONTRACT_VERSION,
                    "deployable": False,
                    "reason": "CALIBRATION_RESULT_MISSING_OR_MALFORMED",
                    "reasons": ["CALIBRATION_RESULT_MISSING_OR_MALFORMED"],
                    "conflicts": [], "context": "refresh_fit",
                }
        if (isinstance(fitted_validation, dict)
                and fit_disposition is not None
                and fit_disposition.get("deployable") is True):
            fitted_validation = dict(fitted_validation)
            fitted_validation["source"] = "refresh_fit_at_origin"
            fit_metadata = fitted_validation.get("fitMetadata") or {}
            artifact_approximation_labels = list(
                fit_metadata.get("approximationLabels") or [])
            artifact_strict = bool(
                fit_metadata.get("authoritativeFitEligible", True)
                and not fit_metadata.get("diagnosticOnly", False)
                and not artifact_approximation_labels)
            # D49: attach the D01b deployment validation before storing the
            # artifact and legacy pointer.  An identical same-origin retry
            # reselects this stored artifact and rebuilds ``validation`` from
            # its payload, so a field present only on the fresh snapshot made
            # the rebuilt body differ by one key and turned an idempotent
            # retry into a spurious publication conflict (D12/A13a).
            fitted_validation["deploymentValidation"] = {
                key: fit_disposition.get(key) for key in (
                    "contractVersion", "deployable", "reason", "reasons",
                    "conflicts", "evidenceClass", "context")}
            artifact_available = issued
            stored = replay_origin.store_artifact(
                db, "calibration", fitted_validation, fit_cutoff=coverage,
                available_at=artifact_available, model_version=VERSION,
                scoring_version_value=score_version, version=VERSION,
                source="refresh", strict_prospective=artifact_strict,
                legacy_key=f"validation:{score_version}:{VERSION}",
                legacy_payload=fitted_validation)
            # Keep the fresh snapshot's ``_artifact`` block identical to the
            # block evidence selection reconstructs from the stored artifact:
            # retrospective strictness is the only eligibility label a newly
            # stored calibration artifact can acquire on selection.
            artifact_selection_labels = (
                [] if artifact_strict
                else ["RETROSPECTIVE_ARTIFACT_NOT_STRICT_PROSPECTIVE"])
            fitted_validation["_artifact"] = {
                "key": stored["key"],
                "fitCutoff": coverage, "availableAt": artifact_available,
                "legacy": False, "strictProspective": artifact_strict,
                "approximationLabels": artifact_selection_labels,
            }
            validation = fitted_validation
            evidence["calibration"] = validation
        else:
            attempt = dict(calibration_fit_diagnostics or {})
            if not attempt:
                attempt = {
                    "fitMetadataVersion": "c10a-fit-metadata-1",
                    "fitStatus": (
                        "UNAVAILABLE_CALIBRATION_FIT_RETURNED_NONE"
                        if fit_disposition is None
                        else "CALIBRATION_FIT_NOT_DEPLOYABLE"),
                    "fitResultAvailable": fit_disposition is not None,
                    "authoritativeFitEligible": False,
                    "diagnosticOnly": True,
                    "fitInformationCutoff": issued,
                    "fitInformationCutoffSource": "refresh_issued",
                    "releasedFallbackRetained": True,
                    "fitReasons": [
                        "CALIBRATION_FIT_RETURNED_NONE"
                        if fit_disposition is None
                        else (fit_disposition.get("reason")
                              or "CALIBRATION_FIT_NOT_DEPLOYABLE")],
                }
            if fit_disposition is not None:
                attempt["fitResultAvailable"] = True
                attempt["fitRejected"] = True
                attempt["fitRejectedReason"] = fit_disposition.get("reason")
                attempt["fitRejectedReasons"] = list(
                    fit_disposition.get("reasons") or [])
                attempt["deploymentValidation"] = {
                    key: fit_disposition.get(key) for key in (
                        "contractVersion", "deployable", "reason", "reasons",
                        "conflicts", "checks", "evidenceClass",
                        "diagnosticOnly", "releasedFallbackRetained",
                        "retainedDefault", "gatePassed", "modelVersion",
                        "scoringVersion", "scope", "manifestSha256",
                        "predeclarationSha256", "source", "context")}
                attempt["diagnosticOnly"] = True
                attempt["releasedFallbackRetained"] = True
                if not attempt.get("fitStatus"):
                    attempt["fitStatus"] = "CALIBRATION_FIT_NOT_DEPLOYABLE"
            if previous_eligible:
                validation = dict(validation)
                validation["fitAttempt"] = attempt
                validation["refitPending"] = True
                validation["refitPendingReason"] = (
                    attempt.get("fitStatus") or attempt.get("fitRejectedReason")
                    or "CALIBRATION_FIT_NOT_DEPLOYABLE")
                if fit_disposition is not None:
                    validation["fitRejectedReason"] = fit_disposition.get("reason")
                    validation["deploymentValidation"] = {
                        key: fit_disposition.get(key) for key in (
                            "contractVersion", "deployable", "reason",
                            "reasons", "conflicts", "evidenceClass",
                            "context")}
            elif isinstance(validation, dict):
                validation = dict(validation)
                validation["fitAttempt"] = attempt
                validation["fitStatus"] = attempt.get("fitStatus")
                validation["refitPending"] = True
                validation["refitPendingReason"] = attempt.get("fitStatus")
                if fit_disposition is not None:
                    validation["fitRejectedReason"] = fit_disposition.get("reason")
                    validation["deploymentValidation"] = {
                        key: fit_disposition.get(key) for key in (
                            "contractVersion", "deployable", "reason",
                            "reasons", "conflicts", "evidenceClass",
                            "context")}
                    if isinstance(validation.get("artifact"), dict):
                        validation["artifact"] = {
                            **validation["artifact"],
                            "fitRejectedReason":
                                fit_disposition.get("reason")}
            else:
                validation = {
                    "source": "uncalibrated_fallback",
                    "calibrated": False,
                    "replayBaselineOnly": True,
                    "fitAttempt": attempt,
                    "fitStatus": attempt.get("fitStatus"),
                    "refitPending": True,
                    "refitPendingReason": attempt.get("fitStatus"),
                    **({
                        "fitRejectedReason": fit_disposition.get("reason"),
                        "deploymentValidation": {
                            key: fit_disposition.get(key) for key in (
                                "contractVersion", "deployable", "reason",
                                "reasons", "conflicts", "evidenceClass",
                                "context")},
                    } if fit_disposition is not None else {}),
                }
            calibration_fit_attempt = attempt
            calibration_diagnostic_key = (
                replay_origin.store_calibration_diagnostic_attempt(
                    db, attempt, origin=issued, league=str(league),
                    season=str(settings["season"]), roster=str(roster),
                    model_version=VERSION,
                    scoring_version_value=score_version))
            calibration_fit_attempt["diagnosticKey"] = calibration_diagnostic_key
            evidence["calibrationFitAttempt"] = calibration_fit_attempt
            evidence["calibrationDiagnosticKey"] = calibration_diagnostic_key
            evidence["calibration"] = validation
    elif isinstance(validation, dict) and selected_payload is not None:
        # Ensure an eligible legacy unversioned cache is also present as a
        # versioned artifact keyed by model/scoring/fit cutoff/availability.
        if selection.get("legacy") or not selection.get("key", "").startswith("artifact:"):
            fit_cutoff = selection.get("fitCutoff") or validation.get("through") or coverage
            if fit_cutoff:
                cleaned = {k: v for k, v in validation.items() if k != "_artifact"}
                # D50: persist the legacy selection's provenance labels on the
                # converted artifact and use that same list on the snapshot.
                # Selection of the converted non-strict artifact reconstructs
                # these stored labels first, so an identical same-origin retry
                # rebuilds the same ``_artifact`` block instead of conflicting
                # on legacy-only labels.
                converted_labels = list(
                    selection.get("approximationLabels") or [])
                if "RETROSPECTIVE_ARTIFACT_NOT_STRICT_PROSPECTIVE" not in (
                        converted_labels):
                    converted_labels.append(
                        "RETROSPECTIVE_ARTIFACT_NOT_STRICT_PROSPECTIVE")
                stored = replay_origin.store_artifact(
                    db, "calibration", cleaned, fit_cutoff=fit_cutoff,
                    available_at=selection.get("availableAt") or issued,
                    model_version=VERSION, scoring_version_value=score_version,
                    version=VERSION, source="refresh_cached_legacy",
                    strict_prospective=False,
                    extra={"approximationLabels": converted_labels},
                    legacy_key=f"validation:{score_version}:{VERSION}",
                    legacy_payload=cleaned)
                validation.pop("_artifact", None)
                validation["_artifact"] = {
                    "key": stored["key"], "fitCutoff": fit_cutoff,
                    "availableAt": selection.get("availableAt") or issued,
                    "legacy": False, "strictProspective": False,
                    "approximationLabels": converted_labels,
                }
                evidence["calibration"] = validation
    if evidence.get("calibration") is None:
        evidence["calibration"] = validation
    # Lead-specific artifacts are only consumed at an explicitly requested
    # refresh.  No refresh or fit is triggered by lookup, and a pointer to a
    # future/invalid artifact is rejected by the forecast-time cutoff check.
    lead_artifact, lead_summary = _lead_calibration_output(
        db, score_version, issued, validation)
    # Role models are fitted from origin-known rows strictly before the origin
    # known-date bound (inclusive latest date = et_day) and stored as versioned
    # artifacts alongside the legacy cache keys.
    form_cutoff = et_day + timedelta(days=1)
    fitted_models = index.fit_prefix_models(
        histories, team_history, pace_by_game, evidence["knownDateBound"],
        include_hmm=True, include_priors=True, include_closing=True)
    form_hmm = fitted_models.get("hmm")
    form_priors = fitted_models.get("rolePriors")
    closing_fit = fitted_models.get("closing")
    for kind, version, payload in (
            ("form_hmm", form_model.HMM_VERSION, form_hmm),
            ("role_priors", form_model.COHORT_VERSION, form_priors),
            ("closing_model", closing_model.CLOSING_VERSION, closing_fit)):
        if payload is None:
            continue
        provenance = fitted_models["provenance"].get(kind) or {}
        provenance = {**provenance, "fitMode": "refresh_fit_at_origin",
                      "strictProspective": True, "retrospective": False,
                      "availableAt": issued,
                      "fitCutoff": et_day.isoformat(),
                      "approximationLabels": []}
        fitted_models["provenance"][kind] = provenance
        if kind == "form_hmm":
            legacy_payload = {**payload, "dataSignature": fit_signature}
            legacy_key = f"form_hmm:{form_model.HMM_VERSION}"
        elif kind == "closing_model":
            legacy_payload = {"through": form_cutoff.isoformat(),
                              "dataSignature": fit_signature, "model": payload}
            legacy_key = f"closing_model:{closing_model.CLOSING_VERSION}"
        else:
            legacy_payload = None
            legacy_key = None
        replay_origin.store_artifact(
            db, kind, payload, fit_cutoff=et_day, available_at=issued,
            model_version=version, scoring_version_value=None, version=version,
            source="refresh", strict_prospective=True,
            legacy_key=legacy_key, legacy_payload=legacy_payload)
    evidence["hmm"] = form_hmm
    evidence["rolePriors"] = form_priors
    evidence["closing"] = closing_fit
    evidence["modelProvenance"] = dict(fitted_models.get("provenance") or {})
    for item in fitted_models.get("unavailable") or []:
        evidence["unavailable"].append(item)
    role_events = evidence["roleEvents"]
    people_known = evidence.get("peopleAtOrigin") or {}
    identity_for_forecast = {**people} if people else people_known
    def _person_for(pid, person):
        # Refresh identity is built from fresh Sleeper/NBA directory inputs;
        # team IDs come from the shared schedule mapping.
        tid = person.get("nbaTeamId") or team_ids.get(person.get("team"))
        candidate = {**person, "id": str(pid)}
        if tid is not None:
            candidate["nbaTeamId"] = str(tid)
        return candidate
    out = defaultdict(list)
    for (game, pid), injury in injuries.items():
        person = people.get(pid)
        raw_injury_status = (injury.get("status")
                             if isinstance(injury, dict) else None)
        injury_status = (str(raw_injury_status).strip().casefold()
                         if raw_injury_status not in (None, "")
                         and not injury.get("ambiguous") else "")
        if person and person.get("nbaTeamId") and injury_status in {"out", "doubtful"}:
            out[game, person["nbaTeamId"]].append((pid, person["name"]))
    starters = {str(key) for key in chosen[0].get("starters") or []}
    roster_nba = {lookup[key]["id"] for key in roster_players if key in lookup}
    issue_timing_cache = {}

    def issue_timing_for(game):
        game_id = str(game["id"])
        if game_id not in issue_timing_cache:
            saved_game = {
                "date": game.get("date"), "week": game.get("week"),
                "tipoff": game.get("tipoff") or game.get("verifiedTipoff"),
                "weekAssignmentSource": game.get("weekAssignmentSource"),
                "weekAssignmentVerified": bool(game.get("weekAssignmentVerified", False)),
            }
            try:
                issue_timing_cache[game_id] = lead_calibration_model.resolve_issue_timing(
                    db, league, game_id, issued, saved=saved_game)
            except ValueError:
                issue_timing_cache[game_id] = {
                    "issuedAt": issued, "tipoff": None, "timingStatus": "unknown",
                    "tipoffSource": "missing", "timingVerified": False,
                    "scheduledFallback": False, "unknown": True,
                    "unresolved": False, "gradingEligible": False,
                    "leadHours": None, "leadBucket": None,
                    "scheduleRevisionId": None, "scheduleRevisionKnownFrom": None,
                }
        return issue_timing_cache[game_id]

    for pid, person in people.items():
        rows = histories.get(pid, [])
        team = person.get("team")
        if team not in future and not any(r["game"] in week_by_game for r in rows):
            continue
        events_for_player = role_events.get(str(pid), [])
        profiles = {}
        profile = None
        projections = []
        forecast_cache = {}
        player_for_model = _person_for(pid, person)
        for game in future[team]:
            target_day = date.fromisoformat(game["date"])
            opponent = game["away"] if team == game["home"] else game["home"]
            player_numeric = str(player_for_model.get("nbaTeamId")) if player_for_model.get("nbaTeamId") else None
            internal = {}
            row = replay_origin.production_forecast(
                evidence, player_id=pid, game=game, team=player_numeric or team,
                opponent=team_ids.get(opponent), player=player_for_model,
                target_date=target_day, injury=injuries.get((game["id"], pid)),
                n=320, seed=replay_origin.deployment_seed(pid),
                use_evidence_injury=True, profile_cache=forecast_cache,
                internal=internal, issued_at=issued,
                lead_calibration=lead_artifact,
                lead_timing=issue_timing_for(game))
            profile = internal.get("profile")
            profiles[target_day] = profile
            if profile is None and pid not in roster_nba:
                continue
            if profile and row["forecastBasis"] == "assumes_playing":
                split = teammate_roles(profile["rows"], person["nbaTeamId"],
                                       out[game["id"], person["nbaTeamId"]], histories)
                if split:
                    row["teammateContext"] = {"observedSplits": split, "appliedToProjection": False}
            row["weekAssignmentSource"] = game.get("weekAssignmentSource")
            row["weekAssignmentVerified"] = bool(game.get("weekAssignmentVerified", False))
            row["tipoff"] = game.get("tipoff") or game.get("verifiedTipoff")
            row["forecastId"] = hashlib.sha256(f"{league}:{pid}:{game['id']}:{issued}:{score_version}".encode()).hexdigest()[:24]
            previous_id = old_ids.get((pid, game["id"]))
            # A rebuild at the exact same immutable issue instant must not
            # claim to supersede itself; otherwise an identical retry would
            # always appear to be a differing payload.
            row["supersedesForecastId"] = previous_id if previous_id != row["forecastId"] else None
            row["issuedAt"] = issued
            projections.append(row)
        forecasts[pid] = projections
        result_rows = []
        for r in rows:
            if r["game"] not in week_by_game:
                continue
            from . import grading_evidence
            classification = grading_evidence.classify(
                r, scoring_weights=weights,
                source=r.get("statusSource") or r.get("boxSource") or "appearance")
            grading_summary = grading_evidence.evidence_summary(classification)
            authoritative = grading_evidence.is_authoritative_played(classification)
            provisional = grading_evidence.is_provisional_played(classification)
            result_rows.append({
                "gameId": r["game"], "date": r["date"],
                "week": week_by_game[r["game"]],
                "fpts": (score(r, weights) if authoritative else None),
                "authoritativeFpts": (grading_summary.get("authoritativeFpts")
                                      if authoritative else None),
                "provisionalFpts": grading_summary.get("provisionalFpts"),
                "computedFpts": grading_summary.get("computedFpts"),
                "provisional": bool(provisional),
                "authoritative": bool(authoritative or
                                      classification.get("resultState") == "verified_dnp"),
                "minutes": r["min"],
                "status": r["status"], "team": r.get("team"),
                "reason": r.get("reason"),
                "prefinalForecastId": old_ids.get((pid, r["game"])),
                "resultState": classification.get("resultState"),
                "gradeAvailability": grading_summary.get("gradeAvailability"),
                "gradeStatus": grading_summary.get("gradeStatus"),
                "scoringEvidenceStatus": grading_summary.get(
                    "scoringEvidenceStatus"),
                "scoringEvidenceReason": grading_summary.get("scoringReason"),
                "scoringStatus": grading_summary.get("scoringEvidenceStatus"),
                "evidence": grading_summary,
            })
        results[pid] = result_rows
    forms = {}
    form_rows = []
    surprise_params_cache = {}

    def surprise_params_for(day):
        # Pooled HMM/priors available strictly before the target game date.
        key = day.isoformat()
        if key not in surprise_params_cache:
            prefix = {player: [row for row in player_rows
                               if str(row.get("date", ""))[:10] < key]
                      for player, player_rows in histories.items()}
            try:
                target_hmm = form_model.fit_hmm(prefix, day, pace_by_game)
            except ValueError:
                target_hmm = None
            try:
                target_priors = form_model.fit_role_priors(prefix, day, pace_by_game)
            except ValueError:
                target_priors = None
            surprise_params_cache[key] = (target_hmm, target_priors)
        return surprise_params_cache[key]

    if form_hmm is not None and form_priors is not None:
        for pid, person in people.items():
            rows = histories.get(pid) or []
            if not rows:
                continue
            upcoming = []
            for row in forecasts.get(pid, []):
                matchup = row.get("matchup") or {}
                pace_factor = (float(matchup["estimatedPace"]) / 100.0
                               if matchup.get("estimatedPace") else 1.0)
                upcoming.append({
                    "gameId": row["gameId"], "date": row["date"], "week": row["week"],
                    "opponent": row["opponent"], "tipoff": row["tipoff"],
                    "forecastBasis": row["forecastBasis"], "availability": row.get("availability"),
                    "forecastId": row.get("forecastId"), "paceFactor": pace_factor,
                })
            played_rows = sorted(
                (row for row in rows if row.get("min", 0) > 0),
                key=lambda row: (str(row.get("date", "")), str(row.get("game", ""))))
            target_hmm = target_priors = None
            surprise_pace = None
            if played_rows:
                latest_row = played_rows[-1]
                latest_day = date.fromisoformat(str(latest_row["date"])[:10])
                target_hmm, target_priors = surprise_params_for(latest_day)
                context = team_history.context(
                    str(latest_row.get("team")), str(latest_row.get("opponent")),
                    latest_day.isoformat())
                if context and context.get("estimatedPace"):
                    surprise_pace = float(context["estimatedPace"]) / 100.0
            summary, scenario_draws = form_model.build_form(
                rows, person, weights, upcoming, hmm_params=form_hmm, role_priors=form_priors,
                pace_by_game=pace_by_game, as_of=issued, data_through=coverage,
                cutoff_date=et_day, events=role_events.get(str(pid)),
                surprise_hmm_params=target_hmm, surprise_role_priors=target_priors,
                surprise_pace_factor=surprise_pace, capture_draws=True)
            for game in forecasts.get(pid, []):
                draws = scenario_draws.get(str(game["gameId"]), {}).get("currentRoleBaselineConversion")
                if draws is not None and len(draws):
                    stride = max(1, math.ceil(len(draws) / 256))
                    game["_roleScenarioDraws"] = [round(float(value), 2) for value in draws[::stride]]
            summary["closing"] = closing_model.closing_summary(histories, str(pid),
                                                               cutoff=form_cutoff)
            forms[str(pid)] = summary
            form_rows.append((str(pid), issued, summary["formVersion"],
                              summary["stateVersion"], pack(summary)))
    directory_map = directory if isinstance(directory, dict) else {}
    roster_rows = [{"playerId": lookup[key]["id"] if key in lookup else None,
                    "sleeperId": key,
                    "name": ((directory_map.get(key) or {}).get("full_name")
                             if isinstance(directory_map.get(key), dict)
                             else None),
                    "snapshotStarter": key in starters}
                   for key in roster_players]
    # Persist a compact copy of the full-week schedule and the team-membership
    # spells known at issue time so later lookups/history reads stay pinned to
    # this snapshot's schedule/boundary revisions.
    snapshot_meta = {
        "leagueId": league, "season": str(settings["season"]),
        "scheduleVersion": schedule_revision["revisionId"], "issuedAt": issued,
    }
    schedule_context = player_schedule.context_from_db(
        db, league=str(league), season=str(settings["season"]), as_of=issued,
        people=people)
    if not schedule_context.get("available"):
        fixture_schedule = {
            "season": str(settings["season"]), "leagueId": str(league),
            "scheduleVersion": schedule_revision["revisionId"],
            "knownFrom": schedule_revision.get("knownFrom") or schedule_known,
            "source": schedule_revision.get("source"),
            "boundaries": boundaries,
            "games": parsed_schedule.get("games") or [],
            "teams": parsed_schedule.get("teams") or {},
            "nbaWeeks": parsed_schedule.get("nbaWeeks") or [],
        }
        schedule_context = player_schedule.context_from_fixture(
            fixture_schedule, as_of=issued, league=str(league),
            season=str(settings["season"]), people=people)
    member_ids = (set(forecasts) | set(results)
                  | {row["playerId"] for row in roster_rows if row["playerId"]})
    memberships = {
        str(member_id): player_schedule.build_player_membership(
            str(member_id), people.get(str(member_id)),
            histories.get(str(member_id), []),
            role_events.get(str(member_id), []),
            schedule_context, as_of=issued)
        for member_id in sorted(member_ids)
    }
    week_schedule = player_schedule.build_snapshot_week_schedule(
        schedule_context, snapshot=snapshot_meta, memberships=memberships)
    payload = {"schemaVersion": 1, "modelVersion": VERSION, "scoringVersion": score_version,
               "scoringProvenance": snapshot_scoring_provenance,
               "scheduleVersion": schedule_revision["revisionId"],
               "scheduleContentHash": schedule_revision.get("payloadHash"),
               "season": str(settings["season"]),
               "scheduleKnownFrom": schedule_known,
               "boundaryRevisionId": (boundary_revision["revisionId"]
                                      if boundary_revision else None),
               "nextWeek": next_week, "forecastWeeks": forecast_weeks,
               "currentWeekSource": week_context["currentWeekSource"],
               "currentWeekVerified": week_context["currentWeekVerified"],
               "weekOrder": week_context["weekOrder"],
               "scheduleCalendar": calendar,
               "issuedAt": issued, "dataThrough": coverage, "leagueId": league, "leagueName": settings["name"],
               "rosterId": roster, "username": username, "currentWeek": current_week, "sources": source_status,
               "scoringWeights": weights, "scheduleWeeksByDate": {g["date"]: g["week"] for g in games if g["week"]},
               "state": ("complete" if all(source_status[k]["status"] == "ok" for k in ("sleeper", "schedule", "injuries"))
                         and any(r.get("status") == "ok" and r.get("season") == current_end_year for r in archives)
                         and source_status["recentFinals"]["status"] in {"ok", "not_needed"}
                         and not (source_status["recentFinals"].get("backlog") or {}).get("pending")
                         else "partial"),
               "validation": ({k: v for k, v in validation.items()
                               if k != "cdf"}
                              if validation else None),
               "leadCalibration": lead_summary,
               "people": people, "forecasts": forecasts, "results": results, "forms": forms,
               "rolePriors": form_priors,
               "weekSchedule": week_schedule,
               "roster": roster_rows}
    if calibration_fit_attempt is not None:
        payload["calibrationFitAttempt"] = calibration_fit_attempt
    if calibration_diagnostic_key is not None:
        payload["calibrationDiagnosticKey"] = calibration_diagnostic_key
    observed_values = [
        revision_store.optional_timestamp(value)
        for value in source_observations.values()]
    observed_values = [value for value in observed_values if value is not None]
    return {"league": str(league), "roster": str(roster),
            "payload": payload, "formRows": form_rows,
            "issued": issued, "now": now,
            "observedAt": (max(observed_values).isoformat()
                           if observed_values else None),
            "sourceObservations": dict(source_observations)}



def period_audit(db):
    """Read-only coverage, provenance and rejection diagnostics for periods."""
    return period_model.period_audit(db)


def backfill_period_evidence(db, *, seasons=None, archive_dir=None, now=None,
                             offline=False, replace_period_fields=False,
                             include_missing=False, dry_run=False):
    """Append observation-time revisions carrying reconciled period evidence.

    Unlike a full archive import this period-only repair preserves unrelated
    row fields (closing, starter, team and box-line values) and only touches
    rows whose source box totals still match the current appearance row. Every
    changed row is written through the same appearance revision writer as a
    full import with ``known_from`` equal to the observation time; earlier
    origins continue to resolve the prior body and never see period evidence
    backdated to the game date.
    """
    if now is None:
        now = utc()
    elif isinstance(now, str):
        now = ts(now)
    if not isinstance(now, datetime):
        raise ValueError("now must be an ISO timestamp with timezone")
    if now.tzinfo is None:
        raise ValueError("now must include a timezone offset")
    observed = now.astimezone(timezone.utc)
    issued = observed.isoformat()
    if seasons:
        selected = sorted({int(season) for season in seasons})
    else:
        selected = []
        for (name,) in db.execute(
                "SELECT name FROM inputs WHERE name LIKE 'archive:%' ORDER BY name"):
            try:
                selected.append(int(name.split(":", 1)[1]))
            except (TypeError, ValueError):
                continue
        selected = sorted(set(selected))
    if not selected:
        raise ValueError("No archive seasons found; pass --season")
    if offline and archive_dir is None:
        raise ValueError("period backfill requires --archive-dir when offline")
    current_index = {
        (game, player): (body, known_from)
        for game, player, body, known_from in db.execute(
            "SELECT game,player,body,known_from FROM appearances")
    }
    entries = []
    count_keys = (
        "archiveRows", "playedRows", "matchedRows", "wouldPatchRows", "patchedRows",
        "unchangedRows", "skippedMissingExisting", "skippedBoxLineMismatch",
        "skippedUnreadable", "skippedMissingEvidence", "skippedOutOfOrder",
        "verifiedQuarterRows", "verifiedPeriodCountRows", "partialPeriodCountRows",
        "missingQuarterRows", "missingPeriodCountRows", "rejectedQuarterRows",
        "rejectedPeriodCountRows",
    )
    for season in selected:
        entry = {"season": season, "status": "ok",
                 **{key: 0 for key in count_keys}}
        try:
            with sources.archive_files(season, archive_dir) as paths:
                if not paths.get("player_game_logs"):
                    raise ValueError("Archive contained no player game logs")
                try:
                    loaded = sources.load_archive(
                        paths, now, set(), return_evidence=True)
                except TypeError:
                    loaded = sources.load_archive(paths, now, set())
                if len(loaded) == 4:
                    rows, season_reports, team_rows, closing_evidence = loaded
                else:
                    rows, season_reports, team_rows = loaded
                    closing_evidence = []
        except (OSError, ValueError, ImportError) as error:
            entry["status"] = "unavailable"
            entry["error"] = str(error)
            entries.append(entry)
            continue
        entry["archiveRows"] = len(rows)
        patch_rows = []
        for incoming in rows:
            if not isinstance(incoming, dict):
                continue
            if float(incoming.get("min") or 0) <= 0:
                continue
            entry["playedRows"] += 1
            key = (incoming.get("game"), incoming.get("player"))
            current = current_index.get(key)
            if current is None:
                entry["skippedMissingExisting"] += 1
                continue
            entry["matchedRows"] += 1
            try:
                old = unpack(current[0])
            except Exception:
                old = None
            if not isinstance(old, dict):
                entry["skippedUnreadable"] += 1
                continue
            if current[1]:
                try:
                    if ts(str(current[1])) > observed:
                        entry["skippedOutOfOrder"] += 1
                        continue
                except (TypeError, ValueError):
                    pass
            if not period_model.box_line_matches(old, incoming):
                entry["skippedBoxLineMismatch"] += 1
                continue
            evidence_in = incoming.get("periodEvidence") or {}
            incoming_verified = (
                (evidence_in.get("quarter") or {}).get("status") == "verified"
                or (evidence_in.get("periodCounts") or {}).get("status")
                in {"verified", "partial"}
            )
            if not include_missing and not incoming_verified:
                entry["skippedMissingEvidence"] += 1
                continue
            merged = period_model.merge_period_patch(
                old, incoming, replace=replace_period_fields)
            if merged == old or pack(merged) == current[0]:
                entry["unchangedRows"] += 1
                continue
            patch_rows.append(merged)
            evidence = merged.get("periodEvidence") or {}
            quarter_status = (evidence.get("quarter") or {}).get("status")
            counts_status = (evidence.get("periodCounts") or {}).get("status")
            if quarter_status == "verified":
                entry["verifiedQuarterRows"] += 1
            elif quarter_status == "missing":
                entry["missingQuarterRows"] += 1
            elif quarter_status == "rejected":
                entry["rejectedQuarterRows"] += 1
            if counts_status == "verified":
                entry["verifiedPeriodCountRows"] += 1
            elif counts_status == "partial":
                entry["partialPeriodCountRows"] += 1
            elif counts_status == "missing":
                entry["missingPeriodCountRows"] += 1
            elif counts_status == "rejected":
                entry["rejectedPeriodCountRows"] += 1
        entry["wouldPatchRows"] = len(patch_rows)
        if patch_rows and not dry_run:
            _save_appearances(db, patch_rows, issued, merge_periods=False)
            db.commit()
            entry["patchedRows"] = len(patch_rows)
            for merged in patch_rows:
                current_index[(merged.get("game"), merged.get("player"))] = (
                    pack(merged), issued)
        entries.append(entry)
    return {
        "status": "ok",
        "issued": issued,
        "dryRun": bool(dry_run),
        "replacePeriodFields": bool(replace_period_fields),
        "includeMissing": bool(include_missing),
        "featureVersion": period_model.PERIOD_FEATURE_VERSION,
        "source": period_model.PERIOD_SOURCE,
        "seasons": entries,
        "totals": {
            key: sum(int(entry.get(key) or 0) for entry in entries)
            for key in count_keys
        },
    }


def closing_audit(db, *, feature_version=None, as_of=None):
    """Read-only coverage, version and rejection diagnostics for closing data.

    ``as_of`` optionally evaluates the evidence section at an explicit UTC
    cutoff through :mod:`closing_revisions`; the default reports the current
    compatibility rows and remains backwards compatible.
    """
    from . import closing_revisions
    version = feature_version or closing_model.CLOSING_FEATURE_VERSION
    as_of_canonical = None
    evidence_source_rows = None
    if as_of is not None:
        as_of_canonical = closing_revisions.canonical_timestamp(as_of, label="asOf")
        evidence_source_rows = []
        for resolved in closing_revisions.closing_evidence_at(
                db, as_of_canonical, feature_version=version):
            item = resolved.get("body") or {}
            evidence_source_rows.append((
                resolved["game"], resolved.get("date"), resolved.get("season"),
                resolved.get("evidenceStatus") or item.get("status"),
                (resolved.get("evidenceReason")
                 if resolved.get("evidenceReason") is not None else item.get("reason")),
                (resolved.get("branch") if resolved.get("branch") is not None
                 else item.get("branch")),
                resolved.get("knownFrom") or item.get("availableFrom"),
                item.get("observedAt") or resolved.get("knownFrom"),
                resolved.get("source"), item))
    archives = []
    try:
        archive_rows = db.execute(
            "SELECT name, body FROM inputs WHERE name LIKE 'archive:%' ORDER BY name").fetchall()
    except sqlite3.Error:
        archive_rows = []
    for name, body in archive_rows:
        meta = unpack(body)
        if not isinstance(meta, dict):
            continue
        archives.append({
            "name": name,
            "status": meta.get("status"),
            "season": meta.get("season"),
            "rows": meta.get("rows"),
            "quarterRows": meta.get("quarterRows"),
            "periodCountRows": meta.get("periodCountRows"),
            "closingRows": meta.get("closingRows"),
            "closingVersion": meta.get("closingVersion"),
            "closingFeatureVersion": meta.get("closingFeatureVersion"),
            "closingCoverage": meta.get("closingCoverage"),
            "teamRows": meta.get("teamRows"),
            "through": meta.get("through"),
            "closingArchiveComplete": _closing_archive_complete(meta),
        })
    status_counts = defaultdict(int)
    reason_counts = defaultdict(int)
    branch_counts = defaultdict(int)
    game_reason_counts = defaultdict(int)
    rejection_reasons = defaultdict(int)
    overtime = 0
    zero_minutes = 0
    evidence_dates = []
    rejected_players = 0
    if evidence_source_rows is None:
        try:
            evidence_rows = db.execute(
                "SELECT game,date,season,status,reason,branch,available_from,"
                "observed_at,source,body FROM closing_evidence "
                "WHERE feature_version=? ORDER BY game", (version,)).fetchall()
        except sqlite3.Error:
            evidence_rows = []
    else:
        evidence_rows = evidence_source_rows
    for game, day, season, status, reason, branch, available_from, observed_at, source, body in evidence_rows:
        item = body if isinstance(body, dict) else unpack(body)
        status_counts[status] += 1
        if reason:
            reason_counts[reason] += 1
        if status == "reconciled" and branch:
            branch_counts[branch] += 1
        for value in item.get("gameReasons") or []:
            game_reason_counts[value] += 1
        for value, count in (item.get("rejectionReasons") or {}).items():
            rejection_reasons[value] += int(count)
        if status == "reconciled" and item.get("overtime"):
            overtime += 1
        zero_minutes += int(item.get("zeroMinutePlayers") or 0)
        rejected_players += len(item.get("rejectedPlayers") or {})
        if day:
            evidence_dates.append(day)
    appearance_stats = {
        "total": 0, "played": 0, "closingRows": 0, "closingGames": 0,
        "closingByVersion": defaultdict(int), "staleClosingRows": 0,
        "closeRows": 0, "lopsidedRows": 0,
        "overtimeRows": 0, "zeroMinuteClosingRows": 0, "unreconciledClosingRows": 0,
    }
    closing_games = set()
    all_games = set()
    try:
        appearance_bodies = db.execute("SELECT body FROM appearances").fetchall()
    except sqlite3.Error:
        appearance_bodies = []
    for (body,) in appearance_bodies:
        row = unpack(body)
        appearance_stats["total"] += 1
        all_games.add(str(row.get("game")))
        if float(row.get("min") or 0) > 0:
            appearance_stats["played"] += 1
        closing = row.get("closing")
        if isinstance(closing, dict):
            all_games.add(str(row.get("game")))
            if closing_model.is_usable_closing(closing):
                appearance_stats["closingRows"] += 1
                closing_games.add(str(row.get("game")))
                fmt = closing.get("featureVersion") or "legacy"
                appearance_stats["closingByVersion"][fmt] += 1
                if closing.get("close"):
                    appearance_stats["closeRows"] += 1
                else:
                    appearance_stats["lopsidedRows"] += 1
                if closing.get("overtime"):
                    appearance_stats["overtimeRows"] += 1
                if float(closing.get("minutes") or 0) <= 0:
                    appearance_stats["zeroMinuteClosingRows"] += 1
            elif closing.get("reconciled"):
                appearance_stats["staleClosingRows"] += 1
                fmt = closing.get("featureVersion") or "legacy"
                appearance_stats["closingByVersion"][fmt] += 1
            else:
                appearance_stats["unreconciledClosingRows"] += 1
    try:
        closing_cache = _get(db, f"closing_model:{closing_model.CLOSING_VERSION}")
    except sqlite3.Error:
        closing_cache = None
    fit = (closing_cache or {}).get("model")
    forecast_application = {
        "snapshots": 0, "forecastRows": 0, "closingOutputRows": 0,
        "noClosingOutputRows": 0, "modelAvailableRows": 0,
        "closingUnavailableRows": 0, "appliedRows": 0, "notAppliedRows": 0,
        "probabilityCloseRows": 0, "usageEstimateRows": 0,
        "structuredDrawShare": {}, "closingReasonCodes": {},
    }
    latest = {}
    try:
        snapshot_rows = db.execute(
            "SELECT league, roster, issued, body FROM snapshots").fetchall()
    except sqlite3.Error:
        snapshot_rows = []
    for league, roster, issued, body in utc_order.sort_rows_by_timestamp(
            snapshot_rows, lambda row: row[2]):
        latest[(league, roster)] = body
    forecast_reason_counts = defaultdict(int)
    share_counts = defaultdict(int)
    for body in latest.values():
        forecast_application["snapshots"] += 1
        snapshot_body = unpack(body)
        for rows in (snapshot_body.get("forecasts") or {}).values():
            for row in rows or ():
                forecast_application["forecastRows"] += 1
                closing_output = row.get("closingScenarios")
                if isinstance(closing_output, dict):
                    forecast_application["closingOutputRows"] += 1
                    if closing_output.get("available"):
                        forecast_application["modelAvailableRows"] += 1
                    else:
                        forecast_application["closingUnavailableRows"] += 1
                    if closing_output.get("appliedToProjection"):
                        forecast_application["appliedRows"] += 1
                    else:
                        forecast_application["notAppliedRows"] += 1
                    if closing_output.get("probabilityClose") is not None:
                        forecast_application["probabilityCloseRows"] += 1
                    if closing_output.get("closingUsage"):
                        forecast_application["usageEstimateRows"] += 1
                    share = closing_output.get("structuredDrawShare")
                    if isinstance(share, (int, float)) and not isinstance(share, bool):
                        share_counts[str(round(float(share), 4))] += 1
                else:
                    forecast_application["noClosingOutputRows"] += 1
                    forecast_application["closingUnavailableRows"] += 1
                for code in row.get("reasonCodes") or ():
                    if isinstance(code, str) and code.startswith("CLOSING_"):
                        forecast_reason_counts[code] += 1
    forecast_application["structuredDrawShare"] = dict(sorted(share_counts.items()))
    forecast_application["closingReasonCodes"] = dict(
        sorted(forecast_reason_counts.items()))
    return {
        "featureVersion": version,
        "closingVersion": closing_model.CLOSING_VERSION,
        "evidenceVersion": "closing-evidence-1",
        "source": closing_model.CLOSING_SOURCE,
        "asOf": as_of_canonical,
        "window": {"startGameSeconds": closing_model.WINDOW_START_SECONDS,
                   "endGameSeconds": closing_model.WINDOW_END_SECONDS,
                   "seconds": closing_model.WINDOW_SECONDS},
        "closeMargin": closing_model.CLOSE_MARGIN,
        "units": {"clock": "elapsed_game_seconds", "minutes": "minutes",
                  "attempts": "FGA + 0.44*FTA", "shots": "counts"},
        "archives": archives,
        "evidenceRevisions": closing_revisions.closing_evidence_report(
            db, feature_version=version),
        "evidence": {
            "rows": sum(status_counts.values()),
            "statusCounts": dict(sorted(status_counts.items())),
            "reasonCounts": dict(sorted(reason_counts.items())),
            "branchCounts": dict(sorted(branch_counts.items())),
            "gameReasonCounts": dict(sorted(game_reason_counts.items())),
            "rejectionReasons": dict(sorted(rejection_reasons.items())),
            "rejectedPlayers": rejected_players,
            "overtimeGames": overtime,
            "zeroMinutePlayers": zero_minutes,
            "dateRange": ({"from": min(evidence_dates), "to": max(evidence_dates)}
                          if evidence_dates else None),
        },
        "appearances": {
            **{k: v for k, v in appearance_stats.items() if k != "closingByVersion"},
            "closingGames": len(closing_games),
            "closingByVersion": dict(sorted(appearance_stats["closingByVersion"].items())),
        },
        "model": {
            "cached": bool(closing_cache),
            "through": (closing_cache or {}).get("through"),
            "fit": fit,
        },
        "forecastApplication": forecast_application,
        "featureRevisions": _closing_feature_revision_report(db, version),
        "periods": period_audit(db),
    }


def _closing_feature_revision_report(db, version):
    try:
        resolver = feature_revisions.FeatureRevisionResolver(
            db, kinds=(feature_revisions.CLOSING,), feature_version=version)
        return resolver.report()["kinds"].get(feature_revisions.CLOSING, {})
    except Exception as error:
        return {"error": str(error)}

def closing_evidence_at(db, *, as_of, game=None, feature_version=None,
                        status=None):
    """Read-only closing evidence resolved at an explicit UTC cutoff."""
    from . import closing_revisions
    version = feature_version or closing_model.CLOSING_FEATURE_VERSION
    canonical = closing_revisions.canonical_timestamp(as_of, label="asOf")
    rows = closing_revisions.closing_evidence_at(
        db, canonical, game=game, feature_version=version, status=status)
    public_rows = []
    for row in rows:
        cleaned = dict(row)
        raw_bytes = cleaned.pop("bodyBytes", None)
        if isinstance(raw_bytes, (bytes, bytearray, memoryview)):
            cleaned["bodyBytesHex"] = bytes(raw_bytes).hex()
        public_rows.append(cleaned)
    return {
        "asOf": canonical,
        "featureVersion": version,
        "source": closing_model.CLOSING_SOURCE,
        "count": len(public_rows),
        "rows": public_rows,
    }


_CLOSING_BOX_FIELDS = (
    "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
    "ast", "stl", "blk", "tov", "pts",
)


def _closing_box_line_matches(old, incoming):
    """Conservative box-line guard for a closing-only appearance backfill."""
    if not isinstance(old, dict) or not isinstance(incoming, dict):
        return False
    try:
        if abs(float(old.get("min") or 0) - float(incoming.get("min") or 0)) > 0.011:
            return False
    except (TypeError, ValueError):
        return False
    for field in _CLOSING_BOX_FIELDS:
        try:
            if int(old.get(field)) != int(incoming.get(field)):
                return False
        except (TypeError, ValueError):
            return False
    if old.get("team") is not None and incoming.get("team") is not None \
            and str(old.get("team")) != str(incoming.get("team")):
        return False
    return True


def _a02b_save_appearance_observation(db, rows, issued, *, source,
                                     verified_backdated):
    """Call the shared appearance writer with supported seam options."""
    import inspect
    parameters = inspect.signature(_save_appearances).parameters
    kwargs = {}
    if "merge_periods" in parameters:
        # The row is already a closing-only merge of the old body; do not
        # re-merge period groups during a closing repair.
        kwargs["merge_periods"] = False
    if "verified_backdated" in parameters:
        kwargs["verified_backdated"] = verified_backdated
        kwargs["source"] = source
    elif verified_backdated:
        raise ValueError(
            "verified backdated appearance vintages require the A13a "
            "revision_store appearance writer")
    return _save_appearances(db, rows, issued, **kwargs)


def backfill_closing_evidence(db, *, seasons=None, archive_dir=None, now=None,
                              offline=False, dry_run=False,
                              replace_closing=False,
                              include_rejected_evidence=True,
                              source=None, verified_backdated=False,
                              label_unverified_backdated=False,
                              observation_type="observed_archive_import",
                              availability_assumption=None):
    """Append observation-time closing revisions and compact evidence.

    This is a targeted repair for existing appearance rows: it merges only the
    reconciled ``closing`` feature into the current appearance body (preserving
    unrelated period, role, team, trade, starter and box-line fields), writes
    the closing evidence revisions and leaves archive input metadata untouched.
    Earlier origins resolve the prior appearance/evidence version; nothing is
    backdated to a game date. ``now`` must carry an explicit timezone offset
    and becomes the observation/known-from timestamp. Use ``dry_run`` to count
    planned changes without writing rows or audit entries.
    """
    from . import closing_revisions
    if now is None:
        now = utc()
    elif isinstance(now, str):
        now = ts(now)
    if not isinstance(now, datetime):
        raise ValueError("now must be an ISO timestamp with timezone")
    if now.tzinfo is None:
        raise ValueError("now must include a timezone offset")
    observed = now.astimezone(timezone.utc)
    issued = observed.isoformat()
    if seasons:
        selected = sorted({int(season) for season in seasons})
    else:
        selected = []
        for (name,) in db.execute(
                "SELECT name FROM inputs WHERE name LIKE 'archive:%' ORDER BY name"):
            try:
                selected.append(int(name.split(":", 1)[1]))
            except (TypeError, ValueError):
                continue
        selected = sorted(set(selected))
    if not selected:
        raise ValueError("No archive seasons found; pass --season")
    if offline and archive_dir is None:
        raise ValueError("closing backfill requires --archive-dir when offline")
    current_index = {
        (str(game), str(player)): (body, known_from)
        for game, player, body, known_from in db.execute(
            "SELECT game,player,body,known_from FROM appearances")
    }
    count_keys = (
        "archiveRows", "playedRows", "matchedRows", "wouldPatchRows",
        "patchedRows", "unchangedRows", "skippedMissingExisting",
        "skippedBoxLineMismatch", "skippedUnreadable", "skippedOutOfOrder",
        "skippedNoClosing", "closingEvidenceRows", "closingEvidenceInserted",
        "closingEvidenceCorrected", "closingEvidenceBackdated",
        "closingEvidenceUnchanged", "closingEvidenceRejected",
        "closingEvidenceConflicts", "closingEvidenceSkipped",
        "skippedMissingEvidence",
    )
    source_name = source or closing_model.CLOSING_SOURCE
    entries = []
    for season in selected:
        entry = {
            "season": season, "status": "ok",
            **{key: 0 for key in count_keys},
        }
        try:
            with sources.archive_files(season, archive_dir) as paths:
                if not paths.get("player_game_logs"):
                    raise ValueError("Archive contained no player game logs")
                try:
                    loaded = sources.load_archive(
                        paths, observed, set(), return_evidence=True)
                except TypeError:
                    loaded = sources.load_archive(paths, observed, set())
                if len(loaded) == 4:
                    rows, season_reports, team_rows, closing_evidence = loaded
                else:
                    rows, season_reports, team_rows = loaded
                    closing_evidence = []
        except (OSError, ValueError, ImportError) as error:
            entry["status"] = "unavailable"
            entry["error"] = str(error)
            entries.append(entry)
            continue
        entry["archiveRows"] = len(rows)
        entry["closingEvidenceRows"] = len(closing_evidence or ())
        patch_rows = []
        for incoming in rows:
            if not isinstance(incoming, dict):
                continue
            if float(incoming.get("min") or 0) <= 0:
                continue
            entry["playedRows"] += 1
            key = (str(incoming.get("game")), str(incoming.get("player")))
            current = current_index.get(key)
            if current is None:
                entry["skippedMissingExisting"] += 1
                continue
            entry["matchedRows"] += 1
            try:
                old = unpack(current[0])
            except Exception:
                old = None
            if not isinstance(old, dict):
                entry["skippedUnreadable"] += 1
                continue
            if current[1]:
                try:
                    if ts(str(current[1])) > observed:
                        entry["skippedOutOfOrder"] += 1
                        continue
                except (TypeError, ValueError):
                    pass
            if not _closing_box_line_matches(old, incoming):
                entry["skippedBoxLineMismatch"] += 1
                continue
            incoming_closing = (
                incoming.get("closing")
                if closing_model.is_usable_closing(incoming.get("closing"))
                else None)
            old_closing = old.get("closing")
            if incoming_closing is None:
                if not replace_closing or old_closing is None:
                    entry["skippedNoClosing"] += 1
                    continue
                merged = dict(old)
                merged.pop("closing", None)
            else:
                if old_closing == incoming_closing:
                    entry["unchangedRows"] += 1
                    continue
                merged = dict(old)
                merged["closing"] = incoming_closing
            # Closing-only patch: every unrelated field keeps its old value.
            if pack(merged) == current[0]:
                entry["unchangedRows"] += 1
                continue
            patch_rows.append(merged)
            entry["wouldPatchRows"] += 1
        evidence_items = list(closing_evidence or ())
        if not include_rejected_evidence:
            evidence_items = [item for item in evidence_items
                              if item.get("status") == "reconciled"]
        savepoint = f"a02b_closing_backfill_{season}"
        try:
            if not dry_run:
                db.execute(f"SAVEPOINT {savepoint}")
            try:
                if patch_rows and not dry_run:
                    _a02b_save_appearance_observation(
                        db, patch_rows, issued, source=source_name,
                        verified_backdated=verified_backdated)
                evidence_summary = _save_closing_evidence(
                    db, evidence_items, issued,
                    source=source_name, observed_at=issued,
                    observation_type=observation_type,
                    verified_backdated=verified_backdated,
                    availability_assumption=availability_assumption,
                    expected_feature_version=closing_model.CLOSING_FEATURE_VERSION,
                    dry_run=dry_run,
                    label_unverified_backdated=label_unverified_backdated)
                if not dry_run:
                    db.execute(f"RELEASE SAVEPOINT {savepoint}")
                    db.commit()
                entry["patchedRows"] = len(patch_rows) if not dry_run else 0
                entry["closingEvidenceInserted"] = int(
                    evidence_summary.get("inserted", 0))
                entry["closingEvidenceCorrected"] = int(
                    evidence_summary.get("corrected", 0))
                entry["closingEvidenceBackdated"] = int(
                    evidence_summary.get("backdated", 0))
                entry["closingEvidenceUnchanged"] = int(
                    evidence_summary.get("unchanged", 0))
                entry["closingEvidenceRejected"] = int(
                    evidence_summary.get("rejected", 0))
                entry["closingEvidenceConflicts"] = int(
                    evidence_summary.get("conflicts", 0))
                entry["closingEvidenceSkipped"] = int(
                    evidence_summary.get("skipped", 0))
                entry["evidenceSummary"] = {
                    key: evidence_summary.get(key) for key in (
                        "inserted", "corrected", "backdated", "unchanged",
                        "duplicates", "rejected", "conflicts", "skipped")}
                if patch_rows and not dry_run:
                    for merged in patch_rows:
                        current_index[(str(merged.get("game")),
                                       str(merged.get("player")))] = (
                            pack(merged), issued)
            except Exception:
                if not dry_run:
                    try:
                        db.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                        db.execute(f"RELEASE SAVEPOINT {savepoint}")
                    except sqlite3.Error:
                        pass
                raise
        except (closing_revisions.ClosingEvidenceConflictError,
                closing_revisions.ClosingEvidenceBackdatedError) as error:
            if not dry_run:
                closing_revisions.record_exception_audit(db, error)
                mirrored = getattr(error, "feature_revision_error", None)
                if mirrored is not None:
                    feature_revisions.record_exception_audit(db, mirrored)
                db.commit()
            entry["status"] = (
                "conflict" if isinstance(error, closing_revisions.ClosingEvidenceConflictError)
                else "rejected")
            entry["error"] = str(error)
            entry["patchedRows"] = 0
            if isinstance(error, closing_revisions.ClosingEvidenceConflictError):
                entry["closingEvidenceConflicts"] += 1
            else:
                entry["closingEvidenceRejected"] += 1
        except (OSError, ValueError, ImportError) as error:
            entry["status"] = "unavailable"
            entry["error"] = str(error)
            entry["patchedRows"] = 0
        entries.append(entry)
    return {
        "status": "ok",
        "issued": issued,
        "dryRun": bool(dry_run),
        "replaceClosing": bool(replace_closing),
        "includeRejectedEvidence": bool(include_rejected_evidence),
        "source": source_name,
        "observationType": observation_type,
        "availabilityAssumption": (availability_assumption
                                   or closing_revisions.DEFAULT_AVAILABILITY_ASSUMPTION),
        "featureVersion": closing_model.CLOSING_FEATURE_VERSION,
        "evidenceVersion": closing_revisions.EVIDENCE_VERSION,
        "storeContractVersion": closing_revisions.CONTRACT_VERSION,
        "seasons": entries,
        "totals": {
            key: sum(int(entry.get(key) or 0) for entry in entries)
            for key in count_keys
        },
    }


def _snapshot_publication_metadata(value):
    value = value if isinstance(value, dict) else {}
    publication = value.get("publication")
    if isinstance(publication, dict):
        return revision_store.normalize_publication_metadata(
            publication, issued=value.get("issuedAt"),
            default_basis=revision_store.AVAILABILITY_LEGACY_FALLBACK,
            source="snapshot_payload_publication")
    return revision_store.legacy_availability_metadata(
        value.get("issuedAt"),
        basis=revision_store.AVAILABILITY_LEGACY_FALLBACK,
        source="legacy_snapshot_payload")


def public_meta(value):
    result = {key: value.get(key) for key in ("schemaVersion", "modelVersion", "scoringVersion", "scheduleVersion",
                                            "season", "scheduleKnownFrom", "boundaryRevisionId",
                                            "nextWeek", "forecastWeeks", "currentWeekSource",
                                            "currentWeekVerified", "weekOrder", "scheduleCalendar",
                                            "issuedAt", "dataThrough",
                                             "leagueId", "leagueName", "rosterId", "currentWeek", "sources", "state",
                                             "validation", "leadCalibration", "scoringProvenance")}
    result["publication"] = _snapshot_publication_metadata(value)
    if isinstance(value.get("snapshotResolution"), dict):
        result["snapshotResolution"] = value["snapshotResolution"]
    return result


def _qualifying_floor(snapshot_data, pid, results):
    """Minutes floor used for qualifying weekly appearances, when derivable."""
    saved_form = (snapshot_data.get("forms") or {}).get(pid)
    median = None
    if isinstance(saved_form, dict):
        minutes = ((saved_form.get("role") or {}).get("minutes") or {})
        for section in ("current", "baseline"):
            candidate = (minutes.get(section) or {}).get("observedMedianMinutes")
            if candidate:
                median = float(candidate)
                break
    if median is None:
        played = [float(row["minutes"]) for row in results
                  if row.get("minutes") is not None and float(row["minutes"]) > 0]
        if played:
            played.sort()
            middle = len(played) // 2
            median = (played[middle] if len(played) % 2 else
                      (played[middle - 1] + played[middle]) / 2)
    if median is None:
        return 10.0
    return min(20.0, max(10.0, median * .60))


def week_counts(snapshot_data, pid, *, db=None, schedule_context=None,
                schedule_override=None, resolution=None):
    """Per-week complete-team-schedule and player-outcome counts.

    Counts come from the shared :mod:`player_schedule` resolver: full-week
    scheduled team games are resolved from the selected league/season schedule
    and boundary revisions known at the snapshot's ``issuedAt`` (or from the
    snapshot's compact ``weekSchedule`` for older revisions).  Verified
    scheduled counts and ``teamScheduledOneGame`` are nullable when coverage is
    missing or provisional; provisional counts are exposed separately.

    - ``teamScheduledOneGame``: verified one-game team week (nullable).
    - ``singleQualifyingAppearance``: one played appearance meets the shared
      prior-games minutes floor and is not excluded by a known restriction.
    - ``oneEligibleGameRemaining``: one usable future forecast remains.
    """
    if resolution is None:
        resolution = player_schedule.resolve_player_schedule(
            snapshot_data, pid, db=db, context=schedule_context,
            schedule_override=schedule_override)
    return resolution["weekList"]


def _advanced_forecast_tipoff(game):
    """Return a parseable timezone-qualified tipoff instant for a forecast row.

    Official ``verifiedTipoff`` wins over ``effectiveTipoff``, scheduled
    ``tipoff`` and legacy ``scheduledTipoff`` spellings.  Date-only or
    timezone-less values are ignored rather than guessed as UTC instants.
    """
    for key in ("verifiedTipoff", "effectiveTipoff", "tipoff", "scheduledTipoff"):
        raw = game.get(key)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        try:
            parsed = schedule_model.parse_timestamp(
                raw, f"forecast game {key}")
        except (TypeError, ValueError):
            continue
        if parsed is not None:
            return parsed
    return None


def _advanced_forecast_game_day(game):
    """Return the ET game-local date for a forecast row, or ``None``.

    Forecast ``date`` values use the shared NBA/Eastern game-local date
    convention.  Date-only values are read directly (never converted as UTC
    midnight); timestamp spellings convert to their ET calendar date.  When
    a date is missing or invalid, the ET date of a parseable tipoff is used.
    """
    raw = game.get("date")
    if isinstance(raw, datetime):
        if raw.tzinfo is not None and raw.utcoffset() is not None:
            return raw.astimezone(sources.ET).date()
        return raw.date()
    if isinstance(raw, date):
        return raw
    if raw not in (None, ""):
        text = str(raw).strip()
        if text:
            if len(text) == 10 and text[4:5] == "-" and text[7:8] == "-":
                try:
                    return date.fromisoformat(text)
                except ValueError:
                    pass
            else:
                try:
                    parsed = schedule_model.parse_timestamp(
                        raw, "forecast game date")
                except (TypeError, ValueError):
                    parsed = None
                if parsed is not None:
                    return parsed.astimezone(sources.ET).date()
                if len(text) >= 10 and text[4:5] == "-" and text[7:8] == "-":
                    try:
                        return date.fromisoformat(text[:10])
                    except ValueError:
                        pass
    tipoff = _advanced_forecast_tipoff(game)
    if tipoff is not None:
        return tipoff.astimezone(sources.ET).date()
    return None


def _advanced_context_issue_day(issued):
    """Return the ET calendar date of the snapshot issue value, or ``None``.

    Full timestamps (including offset/``Z`` spellings) convert to the ET
    calendar date of the actual instant.  A legacy date-only snapshot
    ``issuedAt`` is already a declared calendar date and is read directly
    rather than shifting it back a day as UTC midnight.
    """
    if isinstance(issued, datetime):
        if issued.tzinfo is None or issued.utcoffset() is None:
            return issued.date()
        return issued.astimezone(sources.ET).date()
    if isinstance(issued, date):
        return issued
    text = "" if issued is None else str(issued).strip()
    if not text:
        return None
    if len(text) == 10 and text[4:5] == "-" and text[7:8] == "-":
        try:
            return date.fromisoformat(text)
        except ValueError:
            pass
    try:
        parsed = schedule_model.parse_timestamp(text, "snapshot issuedAt")
    except (TypeError, ValueError):
        parsed = utc_order.parse_instant(text)
    if parsed is not None:
        return parsed.astimezone(sources.ET).date()
    if len(text) >= 10 and text[4:5] == "-" and text[7:8] == "-":
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            pass
    return None


def _select_advanced_forecast_game(games, issued):
    """Select the next forecast game using ET dates and stored ordering.

    Rows are examined in the snapshot's own stored upcoming-game order; the
    first row whose game-local ET date is on or after the ET issue date (and
    whose parseable tipoff, when present, is after the issue instant) wins.
    A row lacking a date qualifies only when a parseable tipoff proves it is
    after the issue instant.  Equivalent to the baseline fallback, when no
    row is provably upcoming (legacy/stale snapshots) the last stored game is
    returned.  Returns ``(game, game_day)`` where ``game_day`` is a
    ``date`` or ``None``.
    """
    if not isinstance(games, list):
        return None, None
    rows = [(index, game) for index, game in enumerate(games)
            if isinstance(game, dict)]
    if not rows:
        return None, None
    issued_dt = utc_order.parse_instant(issued)
    issue_day = _advanced_context_issue_day(issued)
    for _index, game in rows:
        game_day = _advanced_forecast_game_day(game)
        tipoff = _advanced_forecast_tipoff(game)
        if issued_dt is not None and tipoff is not None and tipoff <= issued_dt:
            continue
        if issue_day is not None:
            if game_day is not None:
                if game_day < issue_day:
                    continue
            elif not (issued_dt is not None and tipoff is not None
                      and tipoff > issued_dt):
                continue
        return game, game_day
    target = rows[-1][1]
    return target, _advanced_forecast_game_day(target)


def attach_advanced_context(db, value, pid, response):
    """Attach explanatory-only advanced feature context to a player lookup.

    Looks up rolling features point-in-time at the snapshot ``issuedAt`` for
    the player's next forecast game, selected by game-local ET date and
    available tipoff in the snapshot's stored forecast order.  Returns the
    response unchanged when there is no forecast game, no advanced feature
    rows are available for that origin, or the lookup fails or returns a
    malformed payload.  Explanatory-only: forecasts and default output are
    never modified.
    """
    from . import advanced_stats
    if not isinstance(response, dict):
        return response
    people = value.get("people") if isinstance(value, dict) else None
    person = ((people or {}).get(str(pid))
              if isinstance(people, dict) else None)
    person = person or response.get("player") or {}
    games = response.get("games")
    if games is None and isinstance(value, dict):
        games = (value.get("forecasts") or {}).get(str(pid), [])
    issued = value.get("issuedAt") if isinstance(value, dict) else None
    if not issued:
        return response
    target, target_day = _select_advanced_forecast_game(games, issued)
    if target is None:
        return response
    target_date = target_day.isoformat() if target_day is not None else None
    team = person.get("nbaTeamId") or person.get("team")
    opponent = target.get("opponent")
    try:
        payload = advanced_stats.lookup_player(
            db, pid, as_of=issued, target_date=target_date,
            team=team, opponent=opponent,
            game=target.get("gameId"), recent=5)
        if not isinstance(payload, dict) or not payload.get("available"):
            return response
        rolling = payload.get("rolling")
        if not isinstance(rolling, dict):
            return response
        payload["forecastGameId"] = target.get("gameId")
        payload["forecastDate"] = target_date
        payload["targetDate"] = target_date
        rolling["targetDate"] = target_date
        response["advancedContext"] = payload
    except Exception:
        return response
    return response


def _player_game_set_context(snapshot_data, pid, player_games, resolution,
                             *, start=None, end=None):
    """Build additive game-set resolution context for one player lookup."""
    schedule_ctx = (resolution or {}).get("context") or {}
    aliases = schedule_ctx.get("teamAliases") or {}
    teams_map = schedule_ctx.get("teams") or {}
    people = snapshot_data.get("people") or {}
    person = people.get(pid) or people.get(str(pid)) or {}
    coverage = (resolution or {}).get("coverage") or {}
    raw_teams = [person.get("nbaTeamId"), person.get("team"),
                 person.get("teamId"), person.get("tricode")]
    raw_teams.extend(coverage.get("teams") or [])
    player_teams = set()
    for value in raw_teams:
        if value in (None, ""):
            continue
        text = str(value)
        player_teams.add(text)
        mapped = aliases.get(text) or aliases.get(text.upper()) or aliases.get(text.lower())
        if mapped is not None:
            player_teams.add(str(mapped))
            if teams_map.get(str(mapped)) is not None:
                player_teams.add(str(teams_map[str(mapped)]))
        if teams_map.get(text) is not None:
            player_teams.add(str(teams_map[text]))
    other_player_game_ids = set()
    forecasts = snapshot_data.get("forecasts") or {}
    for other_pid, entries in forecasts.items():
        if str(other_pid) == str(pid):
            continue
        for game in entries or []:
            if isinstance(game, dict) and game.get("gameId") is not None:
                other_player_game_ids.add(str(game["gameId"]))
    date_range = ({"start": start, "end": end}
                  if start or end else None)
    schedule_by_id = schedule_ctx.get("gamesById") or {}
    return game_sets.build_context(
        player_games=player_games,
        date_range=date_range,
        schedule_games_by_id=schedule_by_id,
        schedule_available=(bool(schedule_ctx.get("available"))
                            if schedule_ctx else False),
        other_player_game_ids=other_player_game_ids,
        player_teams=player_teams,
        team_aliases=aliases,
        player_id=pid)


def player_view(snapshot_data, pid, *, threshold=None, week=None, start=None, end=None, selected_ids=None,
                include_form=False, path_model="independent", db=None,
                schedule_context=None, schedule_override=None, fpts_thresholds=None,
                minutes_thresholds=None, include_role_scenario=False, include_matchup_draws=False,
                include_schedule_context=True):
    if pid not in snapshot_data["people"]:
        raise LookupError("NBA player ID not found")
    requested_fpts = threshold_stats.parse_fpts_thresholds(fpts_thresholds)
    requested_minutes = threshold_stats.parse_minutes_thresholds(minutes_thresholds)
    games = snapshot_data["forecasts"].get(pid, [])
    selection = [g for g in games if (not start or g["date"] >= start) and (not end or g["date"] <= end)]
    publication = _snapshot_publication_metadata(snapshot_data)
    publication_dt = revision_store.optional_timestamp(
        publication.get("availableAt") or publication.get("publishedAt"))
    publication_verified = bool(publication.get("availabilityVerified"))
    form = (snapshot_data.get("forms") or {}).get(pid) if include_role_scenario else None
    role_by_game = {}
    if isinstance(form, dict):
        for scenario in form.get("scenarios") or ():
            current = (scenario.get("scenarios") or {}).get("currentRoleBaselineConversion")
            if current and current.get("projectedFpts") and scenario.get("sourceForecastId"):
                key = (scenario.get("gameId"), scenario["sourceForecastId"], scenario.get("forecastBasis"))
                role_by_game[key] = current["projectedFpts"]
    public_games = []
    for game in selection:
        public_game = {k: v for k, v in game.items() if not k.startswith("_")}
        public_game.setdefault("tipoff", game.get("tipoff"))
        public_game.setdefault("weekAssignmentSource", "saved_snapshot_week")
        public_game.setdefault("weekAssignmentVerified", False)
        public_game["thresholdStats"] = threshold_stats.forecast_view_statistics(
            game, scoring_version=snapshot_data.get("scoringVersion"),
            fpts_thresholds=requested_fpts, minutes_thresholds=requested_minutes)
        key = (game.get("gameId"), game.get("forecastId"), game.get("forecastBasis"))
        if key in role_by_game:
            public_game["roleScenarioFpts"] = role_by_game[key]
        # D12 future-display contract: a forecast made available only at/after
        # its game tipoff stays stored and readable as diagnostic state but is
        # labelled unavailable instead of being silently presented as pretip.
        tipoff = game.get("tipoff")
        tipoff_dt = revision_store.optional_timestamp(tipoff)
        model_dt = revision_store.optional_timestamp(
            game.get("issuedAt") or snapshot_data.get("issuedAt"))
        issued_pretip = bool(
            tipoff_dt is not None and model_dt is not None and model_dt < tipoff_dt)
        available_pretip = bool(
            tipoff_dt is not None and publication_dt is not None
            and publication_dt < tipoff_dt)
        if not publication_verified:
            status = "legacy_availability_unverified"
            unavailable_reason = "LEGACY_PUBLICATION_AVAILABILITY_UNVERIFIED"
            display_eligible = True
            pretip_available = (issued_pretip if tipoff_dt is not None else None)
            strict_pretip = False
        elif tipoff_dt is None:
            status = "publication_availability_tipoff_unknown"
            unavailable_reason = "TIPOFF_UNKNOWN"
            display_eligible = False
            pretip_available = False
            strict_pretip = False
        elif not issued_pretip:
            status = "model_cutoff_at_or_after_tipoff"
            unavailable_reason = "MODEL_CUTOFF_AT_OR_AFTER_TIPOFF"
            display_eligible = False
            pretip_available = False
            strict_pretip = False
        elif not available_pretip:
            status = "available_after_tipoff"
            unavailable_reason = "PUBLISHED_AT_OR_AFTER_TIPOFF"
            display_eligible = False
            pretip_available = False
            strict_pretip = False
        else:
            status = "available_pretip"
            unavailable_reason = None
            display_eligible = True
            pretip_available = True
            strict_pretip = True
        publication_lead = None
        if tipoff_dt is not None and publication_dt is not None:
            publication_lead = round(
                (tipoff_dt - publication_dt).total_seconds() / 3600.0, 4)
        public_game["publicationAvailability"] = {
            "contractVersion": publication.get("contractVersion"),
            "modelCutoffAt": publication.get("modelCutoffAt"),
            "requestStartedAt": publication.get("requestStartedAt"),
            "computedAt": publication.get("computedAt"),
            "observedAt": publication.get("observedAt"),
            "publishedAt": publication.get("publishedAt"),
            "firstPublishedAt": publication.get("firstPublishedAt"),
            "availableAt": publication.get("availableAt"),
            "availabilityBasis": publication.get("availabilityBasis"),
            "availabilityVerified": publication_verified,
            "legacy": bool(publication.get("legacy")),
            "tipoff": tipoff,
            "availabilityLeadHours": publication_lead,
            "pretipAvailable": pretip_available,
            "strictPretipEligible": strict_pretip,
            "displayEligible": display_eligible,
            "status": status,
            "unavailableReason": unavailable_reason,
        }
        if include_matchup_draws and display_eligible:
            if game.get("forecastBasis") == "official_status_zero":
                public_game["matchupDraws"] = [0]
                if include_role_scenario:
                    public_game["roleScenarioDraws"] = [0]
            elif game.get("forecastBasis") == "assumes_playing":
                draws = game.get("_draws")
                if isinstance(draws, (list, tuple)) and draws and all(
                        type(value) in (int, float) and math.isfinite(value) for value in draws):
                    public_game["matchupDraws"] = draws
                role_draws = game.get("_roleScenarioDraws")
                if key in role_by_game and isinstance(role_draws, (list, tuple)) and role_draws and all(
                        type(value) in (int, float) and math.isfinite(value) for value in role_draws):
                    public_game["roleScenarioDraws"] = role_draws
        public_games.append(public_game)
    response = {"player": snapshot_data["people"][pid], "games": public_games,
        "coverage": "available" if selection else "no_upcoming_forecast",
        "results": [g for g in snapshot_data["results"].get(pid, [])
                    if (not start or g["date"] >= start) and (not end or g["date"] <= end)]}
    if include_schedule_context or threshold is not None:
        resolution = player_schedule.resolve_player_schedule(
            snapshot_data, pid, db=db, context=schedule_context, schedule_override=schedule_override)
        response.update(weekCounts=resolution["weekList"], weekScheduleCoverage=resolution["coverage"])
    if include_form and pid in snapshot_data.get("forms", {}):
        saved_form = snapshot_data["forms"][pid]
        form = {**saved_form} if isinstance(saved_form, dict) else saved_form
        if isinstance(form, dict) and "scenarios" in form:
            selected_games = {g.get("gameId") for g in selection if g.get("gameId")}
            form["scenarios"] = [
                scenario for scenario in (form.get("scenarios") or [])
                if scenario.get("gameId") in selected_games
            ]
        form = form_model.annotate_saved_form_scoring(form)
        response["form"] = form
    if threshold is not None:
        response["lockInComparisons"] = comparisons(
            selection, threshold, week, selected_ids,
            path_model=path_model,
            game_set_context=_player_game_set_context(
                snapshot_data, pid, games, resolution, start=start, end=end))
    return response


def _snapshot_player_selection(value, sleeper_ids):
    saved_roster = {str(row["sleeperId"]): row for row in value["roster"] if row.get("sleeperId")}
    identities = defaultdict(list)
    for pid, person in value["people"].items():
        if person.get("sleeperId"):
            identities[str(person["sleeperId"])].append((pid, person))
    for sleeper_id in sleeper_ids:
        saved = saved_roster.get(sleeper_id, {})
        matches = identities[sleeper_id]
        if saved.get("playerId") in value["people"]:
            yield saved
        elif len(matches) == 1:
            pid, person = matches[0]
            yield {**saved, "sleeperId": sleeper_id, "playerId": pid, "name": person.get("name")}
        else:
            yield {**saved, "sleeperId": sleeper_id, "playerId": None}


def matchup_replay_scores(db, start, player_ids, weights):
    from . import grading_evidence

    cutoff = date.fromisoformat(start)
    before = datetime.combine(cutoff, datetime.min.time(), tzinfo=sources.ET)
    rows = revision_store.appearance_rows_at(
        db, before, players=player_ids, cutoff_date=cutoff - timedelta(days=1))
    scores = defaultdict(list)
    for row in sorted(rows, key=lambda row: (row["date"], row["game"]), reverse=True):
        player_scores = scores[str(row["player"])]
        if len(player_scores) >= 20:
            continue
        evidence = grading_evidence.evidence_summary(grading_evidence.classify(row, weights))
        score_value = evidence.get("authoritativeFpts")
        if score_value is None:
            score_value = evidence.get("provisionalFpts")
        if score_value is not None:
            player_scores.append(score_value)
    return scores


def roster_view(value, *, sleeper_ids=None, matchup_replay_start=None, **params):
    metadata = public_meta(value)
    rows = value["roster"]
    if sleeper_ids is not None:
        rows = _snapshot_player_selection(value, sleeper_ids)
        weights = value.get("scoringWeights")
        metadata["scoringWeights"] = weights
        metadata["unsupportedScoringKeys"] = sorted(
            key for key, weight in (weights or {}).items() if weight and key not in SUPPORTED)
    players = [
        {**row, **player_view(value, row["playerId"], **params)} if row["playerId"] else
        {**row, "coverage": "unresolved_nba_identity", "games": []} for row in rows]
    if matchup_replay_start and params.get("db") is not None:
        scores = matchup_replay_scores(params["db"], matchup_replay_start,
                                      [row["playerId"] for row in players if row["playerId"]],
                                      value.get("scoringWeights") or {})
        for row in players:
            row["matchupReplayScores"] = scores.get(str(row["playerId"]), [])
    return {**metadata, "players": players}


def search(value, query):
    query = sources.norm(query)
    if len(query) < 2:
        raise ValueError("Use a player name or NBA ID")
    result = [p for p in value["people"].values() if p["id"] == query or query in sources.norm(p["name"])]
    return sorted(result, key=lambda p: (p["id"] != query, sources.norm(p["name"]) != query,
                                         not bool(p.get("team")), p["name"]))[:30]


def _known_player_rows(db, pid, cut, stamp):
    """Point-in-time player rows known at the selected snapshot revision.

    Uses the shared A13a resolver: later corrections are excluded, active
    revisions override the current appearance row, the newest eligible version
    wins, and blank ``known_from`` remains the earliest legacy vintage.
    """
    rows = revision_store.appearance_rows_at(
        db, stamp, player=str(pid), cutoff_date=cut)
    return sorted(rows, key=lambda row: (str(row.get("date", "")),
                                         str(row.get("game", ""))))


def _history_role_priors(db, cut, stamp, today):
    """Reconstruct the pooled role-prior catalog at a snapshot revision.

    Older snapshots predate the saved ``rolePriors`` field.  Reconstructing
    from point-in-time appearance rows is read-only and deterministic and uses
    only rows known at the snapshot's issue time and dated through its cutoff.
    """
    rows = revision_store.appearance_rows_at(
        db, stamp, cutoff_date=cut)
    histories = defaultdict(list)
    for row in rows:
        row = dict(row)
        row["player"] = str(row.get("player"))
        histories[row["player"]].append(row)
    try:
        return form_model.fit_role_priors(histories, today)
    except (ValueError, KeyError, TypeError):
        return None


def player_history(db, value, pid, n, window, *, schedule=None, role_priors=None,
                   restrictions=None, schedule_context=None, fpts_thresholds=None,
                   minutes_thresholds=None):
    """Player history with weekly highs, schedule counts, role comparison and
    inclusive threshold hit rates for appearance and verified team-game windows.

    Reads only stored data: rows and schedule/boundary revisions are resolved
    at the selected snapshot's ``issuedAt`` revision, and pooled role prior
    evidence comes from a caller-supplied catalog or the snapshot's saved
    ``rolePriors`` catalog.  Older snapshots without stored revisions or
    compact ``weekSchedule`` data retain their represented history with
    explicit schedule coverage gaps.  Older snapshots also reconstruct the
    same deterministic pre-cutoff pooled catalog from their point-in-time rows
    without writing to the database.
    """
    if pid not in value["people"]:
        raise LookupError("NBA player ID not found")
    requested_fpts = threshold_stats.parse_fpts_thresholds(fpts_thresholds)
    requested_minutes = threshold_stats.parse_minutes_thresholds(minutes_thresholds)
    cut = ts(value["issuedAt"]).astimezone(sources.ET).date()
    stamp = value["issuedAt"]
    today = cut + timedelta(days=1)
    rows = _known_player_rows(db, pid, cut, stamp)
    # Preserve the selected as-of appearance revision's knownFrom timestamp for
    # C09 completion/revision-mismatch evidence without mutating stored bodies.
    if rows and db is not None:
        try:
            resolver = revision_store.RevisionResolver(
                db, kinds=(revision_store.APPEARANCE,))
            annotated_rows = []
            for row in rows:
                if row.get("knownFrom") is None:
                    resolved = resolver.resolve(
                        revision_store.APPEARANCE,
                        str(row.get("game") or row.get("gameId")),
                        str(row.get("player") or pid), stamp)
                    if resolved.get("available") and resolved.get("knownFrom"):
                        row = {**row, "knownFrom": resolved.get("knownFrom")}
                annotated_rows.append(row)
            rows = annotated_rows
        except (sqlite3.Error, ValueError, KeyError, TypeError):
            pass
    role_event_resolution = role_event_store.resolve_model(
        db, stamp, player=str(pid))
    events = list(role_event_resolution["events"])
    if restrictions:
        events.extend(restrictions)
    explicit_schedule_argument = schedule is not None
    if isinstance(schedule, (str, Path)):
        from . import player_outputs
        schedule = player_outputs.load_schedule_fixture(schedule)
    snapshot_season = value.get("season") or player_schedule.infer_snapshot_season(value)
    snapshot_calendar = value.get("scheduleCalendar")
    snapshot_calendar = dict(snapshot_calendar) if isinstance(snapshot_calendar, dict) else None
    embedded_calendar = (
        snapshot_calendar
        if (isinstance(snapshot_calendar, dict)
            and (snapshot_calendar.get("revisionId") not in (None, "")
                 or snapshot_calendar.get("boundaries")))
        else None)
    boundary_selection = None
    schedule_loaded_from_snapshot = False
    if (not explicit_schedule_argument and db is not None
            and (value.get("scheduleVersion") or value.get("boundaryRevisionId"))):
        try:
            schedule = schedule_model.schedule_fixture_for_snapshot(
                db, league=value.get("leagueId"),
                schedule_version=value.get("scheduleVersion"),
                boundary_revision_id=value.get("boundaryRevisionId"),
                timestamp=stamp, season=snapshot_season)
        except (sqlite3.Error, ValueError, KeyError, TypeError):
            schedule = None
        if isinstance(schedule, dict):
            schedule_loaded_from_snapshot = True
            boundary_selection = schedule.get("boundarySelection")
    calendar = None
    if schedule_loaded_from_snapshot and isinstance(schedule, dict):
        selected_revision = (schedule.get("scheduleCalendar")
                             if isinstance(schedule.get("scheduleCalendar"), dict)
                             else None)
        if selected_revision is not None:
            calendar = dict(selected_revision)
            calendar["available"] = True
        elif embedded_calendar is not None and isinstance(boundary_selection, dict):
            # If no stored boundary was selected, validate any embedded snapshot
            # calendar through the same scope/cutoff rule before rejecting it.
            embedded_selection = schedule_model.boundary_revision_selection(
                db, league=value.get("leagueId"), season=snapshot_season,
                boundary_revision_id=value.get("boundaryRevisionId"),
                timestamp=stamp, embedded_revision=embedded_calendar)
            boundary_selection = schedule_model.boundary_selection_provenance(
                embedded_selection)
            if embedded_selection.get("selectedRevision") is not None:
                calendar = dict(embedded_selection["selectedRevision"])
                calendar["available"] = True
            else:
                calendar = {
                    "available": False,
                    "reason": (boundary_selection.get("reason")
                               or "NO_MATCHUP_BOUNDARY_REVISION"),
                    "revisionId": None, "boundaries": [], "verified": False,
                    "provisional": True,
                }
        else:
            calendar = {
                "available": False,
                "reason": ((boundary_selection or {}).get("reason")
                           or "NO_MATCHUP_BOUNDARY_REVISION"),
                "revisionId": None, "boundaries": [], "verified": False,
                "provisional": True,
            }
    elif embedded_calendar is not None:
        embedded_selection = schedule_model.boundary_revision_selection(
            db, league=value.get("leagueId"), season=snapshot_season,
            boundary_revision_id=value.get("boundaryRevisionId"),
            timestamp=stamp, embedded_revision=embedded_calendar)
        boundary_selection = schedule_model.boundary_selection_provenance(
            embedded_selection)
        if embedded_selection.get("selectedRevision") is not None:
            calendar = dict(embedded_selection["selectedRevision"])
            calendar["available"] = True
        else:
            calendar = {
                "available": False,
                "reason": (boundary_selection.get("reason")
                           or "NO_MATCHUP_BOUNDARY_REVISION"),
                "revisionId": None, "boundaries": [], "verified": False,
                "provisional": True,
            }
    elif snapshot_calendar is not None:
        # Preserve an older snapshot's self-described calendar (for example an
        # explicit unavailable-calendar marker with no boundary identity).
        calendar = dict(snapshot_calendar)
    if calendar is None and isinstance(schedule, dict):
        fixture_boundaries = schedule.get("boundaries") or []
        if fixture_boundaries:
            verified = all(bool(row.get("verified")) for row in fixture_boundaries)
            calendar = {
                "available": True,
                "revisionId": schedule.get("scheduleVersion") or "schedule_fixture",
                "leagueId": schedule.get("leagueId"),
                "season": schedule.get("season"),
                "source": schedule.get("source"),
                "sourceVersion": schedule.get("scheduleVersion"),
                "sourceHash": None,
                "knownFrom": schedule.get("knownFrom"),
                "observedAt": schedule.get("knownFrom"),
                "verified": verified,
                "provisional": not verified,
                "boundaries": fixture_boundaries,
                "gaps": schedule_model.boundary_gaps(fixture_boundaries),
            }
    if calendar is not None:
        calendar_available = bool(calendar.get("available", True))
        boundaries = (calendar.get("boundaries") or []) if calendar_available else []
        try:
            ordered_rows = schedule_model.ordered_boundaries(boundaries)
        except (ValueError, TypeError, KeyError):
            ordered_rows = []
        week_order = [int(row["week"]) for row in ordered_rows]
        current_week = value.get("currentWeek", calendar.get("currentWeek"))
        if current_week is None and boundaries:
            boundary = schedule_model.week_for_timestamp(boundaries, stamp)
            if boundary is not None:
                current_week = int(boundary["week"])
        try:
            current_int = int(current_week) if current_week is not None else None
        except (TypeError, ValueError):
            current_int = None
        if "nextWeek" in value:
            next_week = value.get("nextWeek")
        elif current_int is not None and current_int in week_order:
            index = week_order.index(current_int)
            next_week = week_order[index + 1] if index + 1 < len(week_order) else None
        elif current_int is not None:
            next_week = current_int + 1
        else:
            next_week = calendar.get("nextWeek")
        verified = bool(calendar.get("verified")) if calendar_available else False
        ordered_calendar = bool(
            calendar_available and week_order and current_int in week_order)
        source = value.get("currentWeekSource")
        if not calendar_available:
            source = (calendar.get("reason")
                      or (boundary_selection or {}).get("reason")
                      or "NO_MATCHUP_BOUNDARY_REVISION")
        elif not source:
            if ordered_calendar:
                boundary_source = calendar.get("source")
                if boundaries:
                    matched = schedule_model.week_for_timestamp(boundaries, stamp)
                    source_row = matched or (ordered_rows[0] if ordered_rows else None)
                    if isinstance(source_row, dict) and source_row.get("source"):
                        boundary_source = source_row.get("source")
                source = schedule_model.boundary_assignment_source(
                    boundary_source, verified)
            elif current_int is not None:
                source = "numerical_nba_week_fallback"
        selection_rejected = bool(
            isinstance(boundary_selection, dict)
            and boundary_selection.get("requestedRejected")
            and not boundary_selection.get("selectedRevisionId"))
        current_verified = bool(
            (verified and ordered_calendar) if ordered_calendar
            else value.get("currentWeekVerified", False))
        if not calendar_available or selection_rejected:
            current_verified = False
        calendar = {
            **calendar,
            "available": calendar_available,
            "verified": verified,
            "provisional": (not verified) if calendar_available else True,
            "weekOrder": week_order,
            "currentWeek": current_week,
            "nextWeek": next_week,
            "boundarySelection": boundary_selection,
            "boundaryEvidenceReason": (
                (boundary_selection or {}).get("reason")
                or (None if calendar_available else calendar.get("reason"))),
            "boundaryRequestedRejected": bool(
                (boundary_selection or {}).get("requestedRejected")),
            "boundaryFallbackUsed": bool(
                (boundary_selection or {}).get("fallbackUsed")),
            "boundaryRevisionRequestedId": (
                (boundary_selection or {}).get("requestedRevisionId")),
            "boundaryRejectionReason": (
                (boundary_selection or {}).get("rejectionReason")),
            "weekContext": {
                "currentWeek": current_week,
                "nextWeek": next_week,
                "forecastWeeks": ([current_week] + ([next_week] if next_week is not None else []))
                                 if current_week is not None else [],
                "weekOrder": week_order,
                "orderedCalendar": ordered_calendar,
                "currentWeekSource": source,
                "currentWeekVerified": current_verified,
            },
        }
    else:
        calendar = {
            "available": False, "reason": "NO_MATCHUP_BOUNDARY_REVISION",
            "revisionId": None, "boundaries": [], "verified": False,
            "provisional": True, "weekOrder": [],
            "currentWeek": value.get("currentWeek"),
            "nextWeek": value.get("nextWeek"),
            "boundarySelection": boundary_selection,
        }
    if role_priors is None:
        role_priors = value.get("rolePriors")
    if role_priors is None:
        role_priors = _history_role_priors(db, cut, stamp, today)
    try:
        team_rows_result = history_window.team_game_rows_at(
            db, stamp, cutoff_date=cut)
        team_game_rows = team_rows_result["rows"]
        team_game_coverage = team_rows_result["coverage"]
    except (sqlite3.Error, ValueError):
        team_game_rows = None
        team_game_coverage = {
            "available": False,
            "reason": "TEAM_GAME_ROWS_UNAVAILABLE",
            "asOf": stamp,
            "cutoffDate": cut.isoformat(),
        }
    context = schedule_context
    if context is None:
        if explicit_schedule_argument:
            context = player_schedule.resolve_context(
                value, db=db, schedule_override=schedule, as_of=stamp,
                people=value.get("people"))
        elif schedule_loaded_from_snapshot and isinstance(schedule, dict):
            context = player_schedule.context_from_fixture(
                schedule, as_of=stamp, league=value.get("leagueId"),
                season=snapshot_season, people=value.get("people"),
                source_kind="stored_schedule_revision", fixture_mode=False)
        if context is None and db is not None:
            db_context = player_schedule.resolve_context(
                value, db=db, schedule_override=None, as_of=stamp,
                people=value.get("people"))
            if db_context.get("available"):
                context = db_context
        if context is None:
            context = player_schedule.resolve_context(
                value, db=db, schedule_override=schedule, as_of=stamp,
                people=value.get("people"))
    resolution = player_schedule.weekly_high_resolution(
        value, pid, context=context, db=db, rows=rows, role_events=events,
        restrictions=restrictions, as_of=stamp,
        week_by_date=value.get("scheduleWeeksByDate"),
        current_week=value.get("currentWeek"))
    window_resolution = history_window.resolve_history_window(
        rows, n=n, window=window, weights=value["scoringWeights"],
        score_fn=score, cutoff_date=cut, as_of=stamp, team=None,
        person=value["people"][pid], player_id=str(pid),
        team_game_rows=team_game_rows,
        team_game_coverage=team_game_coverage,
        schedule_context=context,
        membership_resolution=resolution["result"],
        role_events=events, restrictions=restrictions, db=db,
        league=value.get("leagueId"), season=value.get("season"))
    appearance_coverage = revision_store.appearance_coverage_at(
        db, stamp, player=str(pid), cutoff_date=cut)
    appearance_coverage = history_window.sanitize_appearance_coverage(
        appearance_coverage, stamp)
    return {**public_meta(value), "player": value["people"][pid],
            "scheduleCalendar": calendar,
            "boundarySelection": boundary_selection,
            "appearanceCoverage": appearance_coverage,
            "roleEventProvenance": role_event_resolution["provenance"],
            **history(rows, value["scoringWeights"], n, window, today,
                      value.get("scheduleWeeksByDate") or {},
                      value.get("currentWeek"), schedule=schedule, as_of=stamp,
                      role_events=events, role_priors=role_priors,
                      week_schedule=value.get("weekSchedule"),
                      cutoff_date=cut, team_game_rows=team_game_rows,
                      fpts_thresholds=requested_fpts,
                      minutes_thresholds=requested_minutes,
                      week_info=resolution["weekInfo"],
                      resolver_schedule=resolution["weekSchedule"],
                      resolver_coverage=resolution["scheduleCoverage"],
                      resolved_row_weeks=resolution["result"]["rowWeeks"],
                      game_times=resolution["result"]["gameTimes"],
                      history_window=window_resolution, db=db),
            "weekCounts": resolution["result"]["weekList"],
            "weekScheduleCoverage": resolution["result"]["coverage"]}
