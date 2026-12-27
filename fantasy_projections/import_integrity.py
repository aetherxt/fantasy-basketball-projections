"""Atomic import units, retry provenance and savepoint-safe transactions (A14c).

Each archive season and official-final repair is one atomic import unit.  Data
writes (A13a revisions, A02a/b period and closing evidence, A14b injury-report
editions), coverage/source metadata and the retry state recorded here live in a
single SQLite ``SAVEPOINT``.  Validation completes before the savepoint is
released and the surrounding transaction is committed.  On any failure the
unit is rolled back to its pre-unit state (known-good prior rows and metadata
remain intact) and compact failure provenance is recorded *outside* the
rolled-back savepoint in an append-only attempt log plus a per-unit retry
state.

The module is deliberately self-contained (stdlib only) so the transaction
ledger can be migrated before/independently of the source-specific modules.
It is additive: no existing table is altered and repeated migrations are
idempotent.  No network access, automatic refresh, periodic job, pruning or
model default change is introduced.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone

CONTRACT_VERSION = "a14c-import-integrity-1"
SCHEMA_VERSION = 1
MIGRATION_NAME = "a14c_import_integrity_v1"

STATUS_OK = "ok"
STATUS_PARTIAL = "partial"
STATUS_FAILED = "failed"
STATUS_PENDING = "pending"
VALID_OUTCOMES = frozenset({STATUS_OK, STATUS_PARTIAL, STATUS_FAILED})

DEFAULT_REQUIRED_ARCHIVE_PARTITIONS = ("player_game_logs", "team_game_logs")


class ImportUnitError(ValueError):
    """Explicit import-unit failure with a stable machine code and stage."""

    def __init__(self, code, message, *, stage=None, details=None):
        super().__init__(message)
        self.code = str(code)
        self.stage = stage
        self.details = details or {}


def canonical_timestamp(value, label="timestamp"):
    """Normalize an aware timestamp (or datetime) to canonical UTC ISO text."""
    if value is None:
        value = datetime.now(timezone.utc)
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if not text:
            raise ValueError(f"{label} needs an explicit timezone")
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"{label} needs an explicit timezone")
    return parsed.astimezone(timezone.utc).isoformat()


def _now_iso(value=None):
    return canonical_timestamp(value if value is not None else datetime.now(timezone.utc),
                               "now")


def _dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str)


def _json_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    try:
        parsed = json.loads(value)
    except Exception:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed]


def _json_dict(value):
    if isinstance(value, dict):
        return value
    if value is None:
        return {}
    try:
        parsed = json.loads(value)
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _unique(items):
    seen = set()
    result = []
    for item in items or ():
        key = str(item)
        if key not in seen:
            seen.add(key)
            result.append(key)
    return result


def metadata_digest(metadata):
    """Deterministic digest of canonical compact metadata (None -> None)."""
    if metadata is None:
        return None
    return hashlib.sha256(_dumps(metadata).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Idempotent migration
# ---------------------------------------------------------------------------

SCHEMA_STATEMENTS = (
    """CREATE TABLE IF NOT EXISTS import_unit_migrations (
        version INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        applied_at TEXT NOT NULL,
        details TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS import_unit_attempts (
        attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
        unit_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        subject TEXT,
        attempt INTEGER NOT NULL,
        status TEXT NOT NULL,
        outcome TEXT,
        stage TEXT,
        error_code TEXT,
        error TEXT,
        source_revision TEXT,
        payload_hash TEXT,
        required_partitions TEXT NOT NULL DEFAULT '[]',
        available_partitions TEXT NOT NULL DEFAULT '[]',
        missing_partitions TEXT NOT NULL DEFAULT '[]',
        row_count INTEGER,
        expected_row_count INTEGER,
        metadata_sha256 TEXT,
        metadata_json TEXT,
        started_at TEXT NOT NULL,
        finished_at TEXT NOT NULL,
        retry_pending INTEGER NOT NULL DEFAULT 0,
        rolled_back INTEGER NOT NULL DEFAULT 0,
        provenance TEXT NOT NULL DEFAULT '{}',
        UNIQUE(unit_id, attempt)
    )""",
    """CREATE INDEX IF NOT EXISTS import_unit_attempts_kind_time
        ON import_unit_attempts(kind, finished_at)""",
    """CREATE TABLE IF NOT EXISTS import_unit_state (
        unit_id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        subject TEXT,
        status TEXT NOT NULL,
        attempt INTEGER NOT NULL,
        retry_pending INTEGER NOT NULL,
        retry_reason TEXT,
        last_error TEXT,
        last_error_code TEXT,
        last_failed_stage TEXT,
        last_attempt_at TEXT,
        last_success_at TEXT,
        source_revision TEXT,
        payload_hash TEXT,
        required_partitions TEXT NOT NULL DEFAULT '[]',
        available_partitions TEXT NOT NULL DEFAULT '[]',
        missing_partitions TEXT NOT NULL DEFAULT '[]',
        row_count INTEGER,
        expected_row_count INTEGER,
        metadata_sha256 TEXT,
        metadata_json TEXT,
        provenance TEXT NOT NULL DEFAULT '{}',
        updated_at TEXT NOT NULL
    )""",
    """CREATE INDEX IF NOT EXISTS import_unit_state_pending
        ON import_unit_state(retry_pending, status)""",
)


def migrate(db, *, applied_at=None):
    """Create the additive import-unit ledger idempotently (no implicit commit)."""
    stamp = _now_iso(applied_at)
    for statement in SCHEMA_STATEMENTS:
        db.execute(statement)
    existing = db.execute(
        "SELECT version, name, applied_at FROM import_unit_migrations WHERE version=?",
        (SCHEMA_VERSION,)).fetchone()
    if existing is not None:
        return {
            "applied": False,
            "version": SCHEMA_VERSION,
            "name": existing[1],
            "appliedAt": existing[2],
            "contractVersion": CONTRACT_VERSION,
        }
    tables = [name for name in (
        "import_unit_attempts", "import_unit_state")
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                      (name,)).fetchone()]
    db.execute(
        "INSERT INTO import_unit_migrations(version, name, applied_at, details) "
        "VALUES (?,?,?,?)",
        (SCHEMA_VERSION, MIGRATION_NAME, stamp,
         _dumps({"tables": tables, "contractVersion": CONTRACT_VERSION})))
    return {
        "applied": True,
        "version": SCHEMA_VERSION,
        "name": MIGRATION_NAME,
        "appliedAt": stamp,
        "tables": tables,
        "contractVersion": CONTRACT_VERSION,
    }


def migration_status(db):
    try:
        row = db.execute(
            "SELECT version, name, applied_at, details FROM import_unit_migrations "
            "WHERE version=?", (SCHEMA_VERSION,)).fetchone()
    except sqlite3.Error:
        return {"applied": False, "version": SCHEMA_VERSION, "name": MIGRATION_NAME}
    if row is None:
        return {"applied": False, "version": SCHEMA_VERSION, "name": MIGRATION_NAME}
    return {"applied": True, "version": row[0], "name": row[1],
            "appliedAt": row[2], "details": _json_dict(row[3]),
            "contractVersion": CONTRACT_VERSION}


# ---------------------------------------------------------------------------
# Nested-safe savepoints
# ---------------------------------------------------------------------------

_SAVEPOINT_LOCK = threading.Lock()
_SAVEPOINT_COUNTER = itertools.count(1)
_SAVEPOINT_DEPTH = threading.local()


def _depth_map():
    mapping = getattr(_SAVEPOINT_DEPTH, "by_connection", None)
    if mapping is None:
        mapping = {}
        _SAVEPOINT_DEPTH.by_connection = mapping
    return mapping


def _unit_depth(db):
    return int(_depth_map().get(id(db), 0))


def _push_depth(db):
    mapping = _depth_map()
    mapping[id(db)] = int(mapping.get(id(db), 0)) + 1


def _pop_depth(db):
    mapping = _depth_map()
    depth = int(mapping.get(id(db), 0)) - 1
    if depth <= 0:
        mapping.pop(id(db), None)
    else:
        mapping[id(db)] = depth


def _is_deferred_connection(db):
    return not isinstance(db, sqlite3.Connection)


def _next_savepoint(prefix="unit"):
    safe = re.sub(r"[^0-9A-Za-z_]", "_", str(prefix or "unit"))[:40] or "unit"
    with _SAVEPOINT_LOCK:
        serial = next(_SAVEPOINT_COUNTER)
    return f"a14c_{safe}_{serial}"


def commit_own_transaction(db):
    """Commit failure/provenance writes only when this unit owns the transaction.

    Nested ``unit_savepoint``/unit calls and A13a's commit-suppressing refresh
    proxy leave the commit to their outer owner, preserving rollback atomicity.
    """
    if _is_deferred_connection(db) or _unit_depth(db) > 0:
        return False
    db.commit()
    return True


def _rollback_savepoint(db, name):
    try:
        db.execute(f'ROLLBACK TO SAVEPOINT "{name}"')
        db.execute(f'RELEASE SAVEPOINT "{name}"')
        return True
    except sqlite3.Error:
        return False


@contextmanager
def unit_savepoint(db, name="unit"):
    """Nest a uniquely named savepoint; rollback and release on any failure.

    Works with ``sqlite3.Connection`` and A13a's commit-suppressing
    ``DeferredCommitConnection`` proxy because it only uses ``execute``.
    """
    savepoint = _next_savepoint(name)
    db.execute(f'SAVEPOINT "{savepoint}"')
    _push_depth(db)
    try:
        yield savepoint
    except BaseException:
        _rollback_savepoint(db, savepoint)
        raise
    else:
        db.execute(f'RELEASE SAVEPOINT "{savepoint}"')
    finally:
        _pop_depth(db)


# ---------------------------------------------------------------------------
# State / attempt readers
# ---------------------------------------------------------------------------

def _decode_state(row):
    if row is None:
        return None
    keys = ("unit_id", "kind", "subject", "status", "attempt", "retry_pending",
            "retry_reason", "last_error", "last_error_code", "last_failed_stage",
            "last_attempt_at", "last_success_at", "source_revision",
            "payload_hash", "required_partitions", "available_partitions",
            "missing_partitions", "row_count", "expected_row_count",
            "metadata_sha256", "metadata_json", "provenance", "updated_at")
    result = dict(zip(keys, row))
    for key in ("required_partitions", "available_partitions", "missing_partitions"):
        result[key] = _json_list(result.get(key))
    result["metadata"] = _json_dict(result.pop("metadata_json", None))
    result["provenance"] = _json_dict(result.get("provenance"))
    result["retry_pending"] = bool(result.get("retry_pending"))
    return result


_STATE_COLUMNS = ("unit_id, kind, subject, status, attempt, retry_pending, "
                  "retry_reason, last_error, last_error_code, last_failed_stage, "
                  "last_attempt_at, last_success_at, source_revision, "
                  "payload_hash, required_partitions, available_partitions, "
                  "missing_partitions, row_count, expected_row_count, "
                  "metadata_sha256, metadata_json, provenance, updated_at")


def load_state(db, unit_id):
    try:
        row = db.execute(
            f"SELECT {_STATE_COLUMNS} FROM import_unit_state WHERE unit_id=?",
            (str(unit_id),)).fetchone()
    except sqlite3.Error:
        row = None
    return _decode_state(row)


def _decode_attempt(row):
    keys = ("attempt_id", "unit_id", "kind", "subject", "attempt", "status",
            "outcome", "stage", "error_code", "error", "source_revision",
            "payload_hash", "required_partitions", "available_partitions",
            "missing_partitions", "row_count", "expected_row_count",
            "metadata_sha256", "metadata_json", "started_at", "finished_at",
            "retry_pending", "rolled_back", "provenance")
    result = dict(zip(keys, row))
    for key in ("required_partitions", "available_partitions", "missing_partitions"):
        result[key] = _json_list(result.get(key))
    result["metadata"] = _json_dict(result.pop("metadata_json", None))
    result["provenance"] = _json_dict(result.get("provenance"))
    result["retry_pending"] = bool(result.get("retry_pending"))
    result["rolled_back"] = bool(result.get("rolled_back"))
    return result


def unit_attempts(db, unit_id=None, *, kind=None, limit=100):
    query = "SELECT " + ", ".join((
        "attempt_id", "unit_id", "kind", "subject", "attempt", "status",
        "outcome", "stage", "error_code", "error", "source_revision",
        "payload_hash", "required_partitions", "available_partitions",
        "missing_partitions", "row_count", "expected_row_count",
        "metadata_sha256", "metadata_json", "started_at", "finished_at",
        "retry_pending", "rolled_back", "provenance",
    )) + " FROM import_unit_attempts"
    clauses = []
    args = []
    if unit_id is not None:
        clauses.append("unit_id=?")
        args.append(str(unit_id))
    if kind is not None:
        clauses.append("kind=?")
        args.append(str(kind))
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY attempt_id DESC"
    if limit is not None:
        query += " LIMIT ?"
        args.append(int(limit))
    try:
        rows = db.execute(query, args).fetchall()
    except sqlite3.Error:
        rows = []
    return [_decode_attempt(row) for row in rows]


def pending_units(db, *, kind=None):
    """Persistent retry backlog rows (failed or partial units)."""
    query = f"SELECT {_STATE_COLUMNS} FROM import_unit_state WHERE retry_pending=1"
    args = []
    if kind is not None:
        query += " AND kind=?"
        args.append(str(kind))
    query += " ORDER BY updated_at, unit_id"
    try:
        rows = db.execute(query, args).fetchall()
    except sqlite3.Error:
        rows = []
    return [_decode_state(row) for row in rows]


def unit_settled(db, unit_id):
    """True when a unit has no pending/failed retry state (legacy rows included)."""
    state = load_state(db, unit_id)
    if state is None:
        return True
    return state.get("status") == STATUS_OK and not state.get("retry_pending")


def unit_needs_retry(db, unit_id):
    return not unit_settled(db, unit_id)


def audit(db):
    """Read-only summary for diagnostics/CLI/tests."""
    try:
        states = [_decode_state(row) for row in db.execute(
            f"SELECT {_STATE_COLUMNS} FROM import_unit_state ORDER BY unit_id")]
    except sqlite3.Error:
        states = []
    status_counts = {}
    for state in states:
        status_counts[state["status"]] = status_counts.get(state["status"], 0) + 1
    pending = [state for state in states if state.get("retry_pending")]
    try:
        attempt_count = db.execute(
            "SELECT COUNT(*) FROM import_unit_attempts").fetchone()[0]
        rolled_back = db.execute(
            "SELECT COUNT(*) FROM import_unit_attempts WHERE rolled_back=1"
        ).fetchone()[0]
    except sqlite3.Error:
        attempt_count = 0
        rolled_back = 0
    return {
        "contractVersion": CONTRACT_VERSION,
        "schemaVersion": SCHEMA_VERSION,
        "migration": migration_status(db),
        "units": len(states),
        "statusCounts": dict(sorted(status_counts.items())),
        "pending": len(pending),
        "pendingUnits": [state["unit_id"] for state in pending],
        "attempts": int(attempt_count or 0),
        "rolledBackAttempts": int(rolled_back or 0),
        "state": states,
    }


# ---------------------------------------------------------------------------
# Context and atomic unit
# ---------------------------------------------------------------------------

class ImportUnit:
    """Mutable metadata for one in-flight atomic unit (yielded by context)."""

    def __init__(self, unit_id, kind, *, subject=None, now=None, attempt=1,
                 started_at=None):
        self.unit_id = str(unit_id)
        self.kind = str(kind)
        self.subject = None if subject is None else str(subject)
        self.now = _now_iso(now)
        self.started_at = started_at or _now_iso(now)
        self.attempt = int(attempt)
        self.stage = "start"
        self.outcome = STATUS_OK
        self.retry_pending = None
        self.retry_reason = None
        self.error_code = None
        self.error = None
        self.source_revision = None
        self.payload_hash = None
        self.required_partitions = []
        self.available_partitions = []
        self.missing_partitions = []
        self.row_count = None
        self.expected_row_count = None
        self.metadata = {}
        self.provenance = {}

    def set_stage(self, stage):
        self.stage = str(stage or "unknown")
        return self

    def set_partitions(self, *, required=None, available=None, missing=None):
        if required is not None:
            self.required_partitions = _unique(required)
        if available is not None:
            self.available_partitions = _unique(available)
        if missing is not None:
            self.missing_partitions = _unique(missing)
        return self

    def set_counts(self, *, row_count=None, expected_row_count=None):
        if row_count is not None:
            self.row_count = int(row_count)
        if expected_row_count is not None:
            self.expected_row_count = int(expected_row_count)
        return self

    def set_metadata(self, metadata=None, *, source_revision=None, payload_hash=None,
                     **extra):
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise TypeError("unit metadata must be a mapping")
            self.metadata = dict(metadata)
        if extra:
            self.metadata.update(extra)
        if source_revision is not None:
            self.source_revision = str(source_revision)
        if payload_hash is not None:
            self.payload_hash = str(payload_hash)
        return self

    def add_provenance(self, key, value):
        self.provenance[str(key)] = value
        return self

    def set_outcome(self, outcome, *, retry_pending=None, retry_reason=None):
        outcome = str(outcome)
        if outcome not in VALID_OUTCOMES:
            raise ValueError(f"unknown import outcome: {outcome}")
        self.outcome = outcome
        if retry_pending is not None:
            self.retry_pending = bool(retry_pending)
        if retry_reason is not None:
            self.retry_reason = str(retry_reason)
        if outcome == STATUS_PARTIAL and self.retry_pending is None:
            self.retry_pending = True
        return self

    def fail(self, code, message, *, stage=None, **details):
        if stage is not None:
            self.set_stage(stage)
        self.outcome = STATUS_FAILED
        self.error_code = str(code)
        self.error = str(message)
        raise ImportUnitError(code, message, stage=self.stage, details=details)

    def require(self, condition, code, message, **details):
        if not condition:
            self.fail(code, message, **details)
        return True

    def effective_outcome(self):
        """Auto-qualify partial units for missing rows/required partitions."""
        if self.outcome == STATUS_FAILED:
            return STATUS_FAILED
        required = set(self.required_partitions)
        missing = set(self.missing_partitions)
        partial = self.outcome == STATUS_PARTIAL or bool(required & missing)
        if self.expected_row_count is not None and self.row_count is not None:
            if self.row_count < self.expected_row_count:
                partial = True
        return STATUS_PARTIAL if partial else STATUS_OK

    def effective_retry_pending(self, outcome):
        if outcome == STATUS_PARTIAL:
            if self.retry_pending is None:
                return True
            return bool(self.retry_pending)
        if self.retry_pending is not None:
            return bool(self.retry_pending)
        return False


def _upsert_state(db, row):
    db.execute(
        """INSERT INTO import_unit_state(
               unit_id, kind, subject, status, attempt, retry_pending,
               retry_reason, last_error, last_error_code, last_failed_stage,
               last_attempt_at, last_success_at, source_revision, payload_hash,
               required_partitions, available_partitions, missing_partitions,
               row_count, expected_row_count, metadata_sha256, metadata_json,
               provenance, updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(unit_id) DO UPDATE SET
               kind=excluded.kind, subject=excluded.subject,
               status=excluded.status, attempt=excluded.attempt,
               retry_pending=excluded.retry_pending,
               retry_reason=excluded.retry_reason, last_error=excluded.last_error,
               last_error_code=excluded.last_error_code,
               last_failed_stage=excluded.last_failed_stage,
               last_attempt_at=excluded.last_attempt_at,
               last_success_at=excluded.last_success_at,
               source_revision=excluded.source_revision,
               payload_hash=excluded.payload_hash,
               required_partitions=excluded.required_partitions,
               available_partitions=excluded.available_partitions,
               missing_partitions=excluded.missing_partitions,
               row_count=excluded.row_count,
               expected_row_count=excluded.expected_row_count,
               metadata_sha256=excluded.metadata_sha256,
               metadata_json=excluded.metadata_json,
               provenance=excluded.provenance, updated_at=excluded.updated_at""",
        row)


def _insert_attempt(db, *, unit, attempt, status, outcome, stage, error_code,
                    error, finished_at, retry_pending, rolled_back,
                    source_revision=None, payload_hash=None,
                    required=None, available=None, missing=None,
                    row_count=None, expected_row_count=None, metadata=None,
                    provenance=None):
    digest = metadata_digest(metadata)
    db.execute(
        """INSERT INTO import_unit_attempts(
               unit_id, kind, subject, attempt, status, outcome, stage,
               error_code, error, source_revision, payload_hash,
               required_partitions, available_partitions, missing_partitions,
               row_count, expected_row_count, metadata_sha256, metadata_json,
               started_at, finished_at, retry_pending, rolled_back, provenance)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (unit.unit_id, unit.kind, unit.subject, int(attempt), status, outcome,
         stage, error_code, error,
         source_revision if source_revision is not None else unit.source_revision,
         payload_hash if payload_hash is not None else unit.payload_hash,
         _dumps(required if required is not None else unit.required_partitions),
         _dumps(available if available is not None else unit.available_partitions),
         _dumps(missing if missing is not None else unit.missing_partitions),
         row_count, expected_row_count, digest,
         _dumps(metadata if metadata is not None else unit.metadata),
         unit.started_at, finished_at, int(bool(retry_pending)),
         int(bool(rolled_back)),
         _dumps(provenance if provenance is not None else unit.provenance)))


def _record_success(db, unit, attempt, *, outcome, finished_at):
    retry_pending = unit.effective_retry_pending(outcome)
    metadata = dict(unit.metadata)
    metadata.setdefault("attempt", int(attempt))
    metadata.setdefault("outcome", outcome)
    digest = metadata_digest(metadata)
    provenance = {**unit.provenance, "rolledBack": False}
    _insert_attempt(
        db, unit=unit, attempt=attempt, status="committed", outcome=outcome,
        stage=unit.stage, error_code=None, error=None, finished_at=finished_at,
        retry_pending=retry_pending, rolled_back=False,
        metadata=metadata, provenance=provenance)
    prior = load_state(db, unit.unit_id)
    last_success = finished_at if outcome == STATUS_OK else (
        prior.get("last_success_at") if prior else None)
    retry_reason = unit.retry_reason
    if outcome == STATUS_PARTIAL and not retry_reason:
        missing = sorted(set(unit.required_partitions) & set(unit.missing_partitions))
        if missing:
            retry_reason = "missing_partitions:" + ",".join(missing)
        elif (unit.expected_row_count is not None and unit.row_count is not None
              and unit.row_count < unit.expected_row_count):
            retry_reason = "incomplete_rows"
        else:
            retry_reason = "partial_source_coverage"
    _upsert_state(db, (
        unit.unit_id, unit.kind, unit.subject, outcome, int(attempt),
        int(bool(retry_pending)), retry_reason, None, None, None,
        finished_at, last_success, unit.source_revision, unit.payload_hash,
        _dumps(unit.required_partitions), _dumps(unit.available_partitions),
        _dumps(unit.missing_partitions), unit.row_count,
        unit.expected_row_count, digest, _dumps(metadata),
        _dumps(provenance), finished_at))
    return {
        "attempt": int(attempt), "outcome": outcome,
        "retryPending": bool(retry_pending), "retryReason": retry_reason,
        "metadataSha256": digest, "finishedAt": finished_at,
    }


def _record_failure(db, unit, attempt, error, *, finished_at):
    if isinstance(error, ImportUnitError):
        code = error.code
        stage = error.stage or unit.stage
        details = error.details
    else:
        code = type(error).__name__
        stage = unit.stage
        details = {}
    message = str(error)
    prior = load_state(db, unit.unit_id)
    provenance = {**unit.provenance, "rolledBack": True, "errorType": type(error).__name__}
    if details:
        provenance["details"] = details
    # Failure provenance is written outside the rolled-back unit savepoint.
    with unit_savepoint(db, "a14c_record_failure"):
        _insert_attempt(
            db, unit=unit, attempt=attempt, status="rolled_back",
            outcome=STATUS_FAILED, stage=stage, error_code=code, error=message,
            finished_at=finished_at, retry_pending=True, rolled_back=True,
            metadata=dict(unit.metadata),
            provenance=provenance)
        if prior is None:
            state = (
                unit.unit_id, unit.kind, unit.subject, STATUS_FAILED,
                int(attempt), 1, code, message, code, stage, finished_at, None,
                unit.source_revision, unit.payload_hash,
                _dumps(unit.required_partitions),
                _dumps(unit.available_partitions),
                _dumps(unit.missing_partitions), unit.row_count,
                unit.expected_row_count,
                metadata_digest(unit.metadata), _dumps(unit.metadata),
                _dumps(provenance), finished_at)
        else:
            # Keep the last committed (known-good) metadata/source revision.
            state = (
                prior["unit_id"], prior.get("kind") or unit.kind,
                prior.get("subject") if prior.get("subject") is not None
                else unit.subject,
                STATUS_FAILED, int(attempt), 1, code, message, code, stage,
                finished_at, prior.get("last_success_at"),
                prior.get("source_revision"), prior.get("payload_hash"),
                _dumps(prior.get("required_partitions") or unit.required_partitions),
                _dumps(prior.get("available_partitions") or unit.available_partitions),
                _dumps(prior.get("missing_partitions") or unit.missing_partitions),
                prior.get("row_count") if prior.get("row_count") is not None
                else unit.row_count,
                prior.get("expected_row_count"),
                prior.get("metadata_sha256"),
                _dumps(prior.get("metadata") or {}),
                _dumps({**prior.get("provenance", {}), **provenance}),
                finished_at)
        _upsert_state(db, state)
    return {
        "attempt": int(attempt), "outcome": STATUS_FAILED, "errorCode": code,
        "stage": stage, "error": message, "retryPending": True,
        "rolledBack": True,
    }


@contextmanager
def atomic_import_unit(db, unit_id, kind, *, subject=None, now=None,
                       stage="start", defer_commit=False,
                       required_partitions=None, available_partitions=None,
                       missing_partitions=None):
    """Run one import unit inside an atomic savepoint with durable provenance.

    Normal exit validates/finalizes the outcome (``ok`` or ``partial``),
    records attempt/state metadata inside the savepoint (atomic with the data
    and coverage writes), releases the savepoint and commits unless
    ``defer_commit`` is true or the connection is a commit-suppressing proxy.
    Any exception rolls the savepoint back to the pre-unit state, records
    failure provenance outside the rolled-back savepoint, commits that
    provenance when this unit owns the transaction, and re-raises.
    """
    migrate(db)
    started_at = _now_iso(now)
    prior = load_state(db, unit_id)
    attempt = (int(prior.get("attempt") or 0) + 1) if prior else 1
    unit = ImportUnit(unit_id, kind, subject=subject, now=now, attempt=attempt,
                      started_at=started_at)
    unit.stage = str(stage or "start")
    if required_partitions is not None:
        unit.set_partitions(required=required_partitions)
    if available_partitions is not None:
        unit.set_partitions(available=available_partitions)
    if missing_partitions is not None:
        unit.set_partitions(missing=missing_partitions)
    own_transaction = (not defer_commit and not _is_deferred_connection(db)
                       and _unit_depth(db) == 0
                       and not bool(getattr(db, "in_transaction", False)))
    savepoint = _next_savepoint(f"{kind}_{subject or unit_id}")
    db.execute(f'SAVEPOINT "{savepoint}"')
    _push_depth(db)
    released = False
    try:
        yield unit
        outcome = unit.effective_outcome()
        if outcome == STATUS_FAILED:
            raise ImportUnitError(unit.error_code or "unit_failed",
                                  unit.error or "import unit marked failed",
                                  stage=unit.stage)
        unit.outcome = outcome
        finished = _now_iso()
        result = _record_success(db, unit, attempt, outcome=outcome,
                                 finished_at=finished)
        db.execute(f'RELEASE SAVEPOINT "{savepoint}"')
        released = True
        if own_transaction:
            db.commit()
        unit.result = result
    except BaseException as error:
        if not released:
            _rollback_savepoint(db, savepoint)
        else:
            try:
                db.rollback()
            except Exception:
                pass
        finished = _now_iso()
        try:
            _record_failure(db, unit, attempt, error, finished_at=finished)
            if own_transaction:
                db.commit()
        except Exception:
            # Failure provenance is best-effort; never mask the unit error.
            if own_transaction:
                try:
                    db.rollback()
                except Exception:
                    pass
        raise
    finally:
        _pop_depth(db)


def record_failed_unit(db, unit_id, kind, error, *, subject=None, now=None,
                       stage="source", required_partitions=None,
                       available_partitions=None, missing_partitions=None,
                       defer_commit=False):
    """Record failure provenance for a unit that failed outside its context.

    Used for source-download/file failures that occur before the unit
    savepoint is entered.  Writes only in a fresh failure savepoint (never any
    partial data) and commits unless the caller is inside a deferred refresh.
    """
    migrate(db)
    started = _now_iso(now)
    prior = load_state(db, unit_id)
    attempt = (int(prior.get("attempt") or 0) + 1) if prior else 1
    unit = ImportUnit(unit_id, kind, subject=subject, now=now, attempt=attempt,
                      started_at=started)
    unit.stage = str(stage or "source")
    if required_partitions is not None:
        unit.set_partitions(required=required_partitions)
    if available_partitions is not None:
        unit.set_partitions(available=available_partitions)
    if missing_partitions is not None:
        unit.set_partitions(missing=missing_partitions)
    own_transaction = (not defer_commit and not _is_deferred_connection(db)
                       and _unit_depth(db) == 0
                       and not bool(getattr(db, "in_transaction", False)))
    try:
        result = _record_failure(db, unit, attempt, error, finished_at=_now_iso())
        if own_transaction:
            db.commit()
        return result
    except Exception:
        if own_transaction:
            try:
                db.rollback()
            except Exception:
                pass
        return None


def require_settled_partitions(unit, *, required=None, available=None, missing=None,
                               team_rows=None, required_team_partition="team_game_logs"):
    """Update unit partitions and mark partial when required partitions/rows miss."""
    required = list(required or unit.required_partitions or ())
    available = list(available if available is not None else unit.available_partitions)
    missing = list(missing if missing is not None else unit.missing_partitions)
    if team_rows is not None and not team_rows and required_team_partition in required:
        if required_team_partition not in missing:
            missing.append(required_team_partition)
    unit.set_partitions(required=required, available=available, missing=missing)
    if set(required) & set(missing):
        unit.set_outcome(STATUS_PARTIAL)
    return missing


# ---------------------------------------------------------------------------
# Integration seams for period/closing/injury/coverage stages
# ---------------------------------------------------------------------------

def validate_archive_rows(rows):
    """Validate archive rows before writes; delegates to A14a when available."""
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ImportUnitError("empty_archive_rows",
                              "Archive contained no completed regular-season rows",
                              stage="validate")
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ImportUnitError("invalid_archive_row",
                                  f"Archive row {index} is not a mapping",
                                  stage="validate")
        if not row.get("game") or not row.get("player"):
            raise ImportUnitError("invalid_archive_row",
                                  f"Archive row {index} lacks game/player",
                                  stage="validate")
    try:
        from . import final_coverage
    except ImportError:
        return {"validated": len(rows), "validator": "a14c_basic"}
    final_coverage.validate_archive_rows(rows)
    return {"validated": len(rows), "validator": "a14a_final_coverage"}


def ingest_archive_injury_stage(db, paths, *, now, games_by_id=None,
                                stage="injury"):
    """Persist archived injury-report editions inside the caller's unit.

    Does not commit; the caller's unit savepoint rolls all editions back on
    later stage failure.  When A14b is not installed this is an explicit
    additive no-op so baseline/basic imports remain functional.
    """
    try:
        from . import injury_report_history, sources
    except ImportError:
        return {"status": "not_installed", "editions": 0, "ingested": 0,
                "duplicates": 0, "conflicts": 0, "dispositions": {},
                "stage": stage}
    loader = getattr(sources, "load_archive_report_editions", None)
    if loader is None:
        return {"status": "not_installed", "editions": 0, "ingested": 0,
                "duplicates": 0, "conflicts": 0, "dispositions": {},
                "stage": stage}
    if games_by_id is None:
        try:
            games_by_id = {game["id"]: game for game in
                           injury_report_history.saved_schedule_games(db)}
        except Exception:
            games_by_id = {}
    stamp = _now_iso(now)
    editions = loader(paths, cutoff=now, observed_at=now,
                      games_by_id=games_by_id)
    ingested = 0
    duplicates = 0
    conflicts = 0
    dispositions = {}
    ids = []
    conflict_existing_ids = []
    for edition in editions or ():
        result = injury_report_history.ingest_edition(
            db, edition, refresh_cutoff=now, future_policy="record",
            on_conflict="record_and_keep", recorded_at=stamp)
        try:
            outcome = injury_report_history.summarize_ingest_result(result)
            disposition = outcome["disposition"]
        except AttributeError:
            outcome = {}
            disposition = result.get("disposition")
        if disposition not in injury_report_history.HISTORY_DISPOSITIONS:
            if result.get("accepted"):
                disposition = ("conflict" if result.get("conflict")
                               else "accepted")
            elif result.get("conflict"):
                disposition = "conflict"
            elif result.get("future"):
                disposition = "future_rejected"
            else:
                disposition = "duplicate"
        dispositions[disposition] = dispositions.get(disposition, 0) + 1
        if result.get("accepted"):
            ingested += 1
            if result.get("editionId"):
                ids.append(result["editionId"])
        elif result.get("conflict"):
            conflicts += 1
            existing_id = (outcome.get("canonicalEditionId")
                           or result.get("existingEditionId")
                           or result.get("editionId"))
            if existing_id:
                conflict_existing_ids.append(existing_id)
        elif result.get("future"):
            pass
        else:
            duplicates += 1
    return {
        "status": "ok", "editions": len(editions or ()), "ingested": ingested,
        "duplicates": duplicates, "conflicts": conflicts,
        "dispositions": dispositions,
        "conflictExistingEditionIds": sorted(set(conflict_existing_ids)),
        "editionIds": ids, "stage": stage,
    }


def record_archive_failure_if_available(db, season, error, now, *,
                                        available_partitions=None,
                                        missing_partitions=None,
                                        required_partitions=None,
                                        source_revision=None):
    """Best-effort A14a archive failure provenance outside the rolled-back unit.

    The attempted revision ID is optional: the refresh failure path omits it,
    and the archive observation recorder retains it only on the failed attempt
    so a later rejection can never join it to the last success's payload hash,
    availability or partition evidence.  Chronology (out-of-order or
    same-instant failures) is resolved by the recorder; the current archive
    observation is preserved when the failure is historical.
    """
    try:
        from . import final_coverage
    except ImportError:
        return None
    try:
        return final_coverage.record_archive_failure(
            db, season, error, now,
            source_revision=source_revision,
            available_partitions=(list(available_partitions)
                                  if available_partitions is not None else []),
            missing_partitions=(list(missing_partitions)
                                if missing_partitions is not None else []),
            required_partitions=(list(required_partitions)
                                 if required_partitions is not None
                                 else list(DEFAULT_REQUIRED_ARCHIVE_PARTITIONS)))
    except Exception:
        return None


def record_exception_audits(db, error):
    """Re-record dependency conflict/rejection audit rows after unit rollback."""
    recorded = []
    if error is None:
        return recorded
    if getattr(error, "featureError", None) is not None:
        recorded.extend(record_exception_audits(db, error.featureError))
    if getattr(error, "closingError", None) is not None:
        recorded.extend(record_exception_audits(db, error.closingError))
    if getattr(error, "feature_revision_error", None) is not None:
        recorded.extend(record_exception_audits(
            db, error.feature_revision_error))
    try:
        from . import revision_store
    except ImportError:
        revision_store = None
    if revision_store is not None and isinstance(
            error, (revision_store.RevisionConflictError,
                    revision_store.BackdatedRevisionError)):
        revision_store.record_exception_audit(db, error)
        recorded.append("revision_store")
    try:
        from . import closing_revisions
    except ImportError:
        closing_revisions = None
    if closing_revisions is not None:
        recorder = getattr(closing_revisions, "record_exception_audit", None)
        if recorder is not None:
            try:
                result = recorder(db, error)
            except Exception:
                result = None
            if result:
                recorded.append("closing_revisions")
    try:
        from . import feature_revisions
    except ImportError:
        feature_revisions = None
    if feature_revisions is not None:
        recorder = getattr(feature_revisions, "record_exception_audit", None)
        if recorder is not None and getattr(feature_revisions, "is_feature_revision_error",
                                            lambda err: False)(error):
            recorder(db, error)
            recorded.append("feature_revisions")
    return recorded
