"""Durable source revision store, as-of resolver and publication identity.

This module owns the A13a storage contract for observed/corrected player
appearance and team-game source rows.  The legacy tables (``appearances``,
``appearance_revisions``, ``appearance_coverage``, ``team_games``,
``team_game_availability`` and ``team_game_revisions``) remain the source of
truth for row bytes and validity intervals so raw inserts written by existing
tests and older callers stay readable.  Sidecar tables carry immutable
revision metadata (semantic body digest, revision identity, source and
verification), explicit conflict/rejection/expiry audit rows, team-game
coverage, migration provenance and immutable snapshot publication identity.

Contract highlights
-------------------
* Timestamps are normalized to canonical aware UTC ISO-8601 strings with a
  ``+00:00`` offset.  Legacy blank ``known_from`` remains the earliest
  "known from the beginning" vintage.
* Exact duplicate observations are idempotent.  Two differing bodies with the
  same canonical timestamp are rejected with :class:`RevisionConflictError`
  and recorded in ``source_revision_conflicts`` (including both bodies).
* A body observed earlier than the entity's current version is a backdated
  import.  It is rejected with :class:`BackdatedRevisionError` unless
  ``verified_backdated=True`` (or an explicit verified source name is given).
  Verified backdated vintages are inserted into the matching validity
  interval without replacing the newer current version.
* :class:`RevisionResolver` exposes the shared as-of resolver used by replay,
  scorecard and lookup readers.  Results distinguish ``available``,
  ``future_unknown``, ``expired`` and ``missing`` evidence.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
from datetime import date, datetime, timedelta, timezone

REVISION_STORE_VERSION = 1
REVISION_STORE_MIGRATION = "a13a_revision_store_v1"
CONTRACT_VERSION = "a13a-revision-store-1"

# D12: forecast model/data cutoff, request start, computed/observed time and
# first durable publication are distinct.  Only a durable publication record
# written by the refresh transaction is verified; legacy/migrated rows keep
# their rows but are labelled as issued-time fallbacks and never promoted.
PUBLICATION_AVAILABILITY_VERSION = "d12-publication-availability-1"
AVAILABILITY_DURABLE = "durable_publication"
AVAILABILITY_LEGACY_MIGRATION = "legacy_migration_unverified"
AVAILABILITY_LEGACY_FALLBACK = "legacy_issued_fallback"
AVAILABILITY_LEGACY_DIRECT = "legacy_direct_unverified"
AVAILABILITY_DURABLE_INVALID = "durable_publication_invalid_timestamp"
AVAILABILITY_LEGACY_RECORD = "legacy_stored_record_issued_fallback"

APPEARANCE = "appearance"
TEAM_GAME = "team_game"
REVISION_KINDS = (APPEARANCE, TEAM_GAME)

STATUS_AVAILABLE = "available"
STATUS_FUTURE_UNKNOWN = "future_unknown"
STATUS_EXPIRED = "expired"
STATUS_MISSING = "missing"

REASON_FIRST_KNOWN_AFTER_CUTOFF = "first_known_after_as_of"
REASON_HISTORICAL_REVISION_EXPIRED = "historical_revision_expired"
REASON_NO_EVIDENCE = "no_evidence"

VERIFIED_SOURCE_NAMES = {"verified_backdated", "verified_source_vintage",
                         "verified_backdated_source"}

PROVENANCE_VERIFIED = "verified"
PROVENANCE_LEGACY_UNCERTAIN = "legacy_uncertain"
PROVENANCE_UNAVAILABLE = "unavailable"
UNCERTAIN_SOURCE_NAMES = frozenset({
    "legacy_pre_a13a", "legacy_unknown", "legacy_uncertain", "unknown",
})


class RevisionConflictError(ValueError):
    """Two differing bodies claim the same entity and canonical timestamp."""

    def __init__(self, message, *, kind=None, game=None, subject=None,
                 known_from=None, existing_sha256=None, incoming_sha256=None,
                 existing_body=None, incoming_body=None, existing_source=None,
                 incoming_source=None, resolution="rejected_same_timestamp_conflict",
                 detail=None):
        super().__init__(message)
        self.kind = kind
        self.game = game
        self.subject = subject
        self.known_from = known_from
        self.existing_sha256 = existing_sha256
        self.incoming_sha256 = incoming_sha256
        self.existing_body = existing_body
        self.incoming_body = incoming_body
        self.existing_source = existing_source
        self.incoming_source = incoming_source
        self.resolution = resolution
        self.detail = detail


class BackdatedRevisionError(ValueError):
    """An unverified observation is older than the entity's current version."""

    def __init__(self, message, *, kind=None, game=None, subject=None,
                 known_from=None, current_known_from=None, body_sha256=None,
                 incoming_body=None, source=None, reason="unverified_backdated_import",
                 detail=None):
        super().__init__(message)
        self.kind = kind
        self.game = game
        self.subject = subject
        self.known_from = known_from
        self.current_known_from = current_known_from
        self.body_sha256 = body_sha256
        self.incoming_body = incoming_body
        self.source = source
        self.reason = reason
        self.detail = detail


class PublicationConflictError(ValueError):
    """An immutable publication identity was asked to change its payload."""


# ---------------------------------------------------------------------------
# Serialization, timestamp and digest helpers

def pack(value):
    return gzip.compress(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                    allow_nan=False).encode(), compresslevel=4, mtime=0)


def unpack(value):
    return json.loads(gzip.decompress(value))


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def parse_timestamp(value):
    """Parse an explicit timestamp/date into an aware UTC datetime."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    else:
        text = str(value).strip()
        if not text:
            raise ValueError("empty timestamp")
        if len(text) == 10:
            dt = datetime.fromisoformat(text + "T00:00:00+00:00")
        else:
            if text.endswith(("Z", "z")):
                text = text[:-1] + "+00:00"
            dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def canonical_timestamp(value, label="timestamp"):
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{label} needs an explicit timestamp")
    return parse_timestamp(value).isoformat()


def normalize_known_from(value):
    """Return canonical UTC text, or ``''`` for the legacy blank vintage."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    return parse_timestamp(text).isoformat()


def safe_normalize_known_from(value):
    """Canonical UTC text for valid legacy values, else raw stripped text.

    Unparseable legacy timestamps are preserved verbatim for explicit
    diagnostics instead of aborting read-only resolution/retention paths.
    """
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    try:
        return parse_timestamp(text).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return text


def optional_timestamp(value):
    try:
        if value is None or not str(value).strip():
            return None
        return parse_timestamp(value)
    except (TypeError, ValueError):
        return None


def _epoch_key(value):
    """Sortable rank for a known-from value; legacy blank sorts earliest."""
    if value is None or value == "":
        return float("-inf")
    parsed = value if isinstance(value, datetime) else parse_timestamp(value)
    return parsed.timestamp()


def _timestamp_lt(left, right):
    return _epoch_key(left) < _epoch_key(right)


def semantic_body_value(body):
    if isinstance(body, (bytes, bytearray, memoryview)):
        try:
            return unpack(bytes(body))
        except Exception:
            return {"_raw": bytes(body).hex()}
    return body


def body_digest(body):
    """Semantic canonical JSON digest for an unpacked value or packed bytes."""
    value = semantic_body_value(body)
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def revision_identity(kind, game, subject, known_from, digest):
    material = "|".join((str(kind), str(game), str(subject),
                         normalize_known_from(known_from), str(digest)))
    return "rev-" + hashlib.sha256(material.encode()).hexdigest()[:24]


_VOLATILE_SOURCE_OBSERVATION_KEYS = frozenset({
    "fetchedAt", "observedAt", "sourceObservedAt", "observed_at", "primaryObservedAt",
    "availableFrom",
})


def _strip_observation_timing(value):
    if isinstance(value, dict):
        return {key: _strip_observation_timing(item)
                for key, item in value.items()
                if key not in _VOLATILE_SOURCE_OBSERVATION_KEYS}
    if isinstance(value, list):
        return [_strip_observation_timing(item) for item in value]
    return value


def publication_digest(payload):
    """Digest the immutable forecast payload independent of execution timing.

    Publication/availability metadata (request start, computed/observed time,
    first durable publication) and source observation timestamps are recorded
    additively but do not define snapshot content identity.  This preserves
    idempotent retry comparison for the same immutable issued cutoff while the
    original immutable payload identifiers remain unchanged.
    """
    if not isinstance(payload, dict):
        return body_digest(payload)
    normalized = {key: value for key, value in payload.items()
                  if key not in {"publication", "scheduleKnownFrom"}}
    sources_block = normalized.get("sources")
    if isinstance(sources_block, dict):
        normalized["sources"] = _strip_observation_timing(sources_block)
    scoring = normalized.get("scoringProvenance")
    if isinstance(scoring, dict):
        normalized["scoringProvenance"] = _strip_observation_timing(scoring)
    # Re-observing identical schedule content generates a new revision ID.
    # Keep the source pin in the published snapshot while comparing its
    # independently hashed content for same-cutoff publication retries.
    schedule_hash = normalized.get("scheduleContentHash")
    if schedule_hash:
        revision = normalized.pop("scheduleVersion", None)
        if revision is not None:
            week = normalized.get("weekSchedule")
            if isinstance(week, dict) and week.get("scheduleVersion") == revision:
                normalized["weekSchedule"] = {
                    key: value for key, value in week.items()
                    if key not in {"scheduleVersion", "knownFrom"}
                }
            schedule = (normalized.get("sources") or {}).get("schedule")
            if isinstance(schedule, dict) and schedule.get("scheduleVersion") == revision:
                schedule.pop("scheduleVersion", None)
    return body_digest(normalized)


# ---------------------------------------------------------------------------
# Schema

_SIDECAR_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS source_revision_meta (
        kind TEXT NOT NULL, game TEXT NOT NULL, subject TEXT NOT NULL,
        known_from TEXT NOT NULL, known_until TEXT, date TEXT,
        body_sha256 TEXT NOT NULL, revision_id TEXT NOT NULL,
        source TEXT, verified INTEGER NOT NULL DEFAULT 0,
        legacy_blank INTEGER NOT NULL DEFAULT 0,
        backdated INTEGER NOT NULL DEFAULT 0,
        recorded_at TEXT NOT NULL,
        PRIMARY KEY(kind, game, subject, known_from)
      ) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS source_revision_conflicts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        kind TEXT NOT NULL, game TEXT NOT NULL, subject TEXT NOT NULL,
        known_from TEXT NOT NULL,
        existing_sha256 TEXT, incoming_sha256 TEXT,
        existing_body BLOB, incoming_body BLOB,
        existing_source TEXT, incoming_source TEXT,
        resolution TEXT NOT NULL, detail TEXT,
        recorded_at TEXT NOT NULL
      )""",
    """CREATE INDEX IF NOT EXISTS source_revision_conflicts_entity
        ON source_revision_conflicts(kind, game, subject, known_from)""",
    """CREATE TABLE IF NOT EXISTS source_revision_rejections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        kind TEXT NOT NULL, game TEXT NOT NULL, subject TEXT NOT NULL,
        known_from TEXT NOT NULL,
        current_known_from TEXT, incoming_sha256 TEXT, incoming_body BLOB,
        source TEXT, reason TEXT NOT NULL, detail TEXT,
        recorded_at TEXT NOT NULL
      )""",
    """CREATE INDEX IF NOT EXISTS source_revision_rejections_entity
        ON source_revision_rejections(kind, game, subject, known_from)""",
    """CREATE TABLE IF NOT EXISTS source_revision_expirations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        kind TEXT NOT NULL, game TEXT NOT NULL, subject TEXT NOT NULL,
        date TEXT, known_from TEXT NOT NULL, known_until TEXT NOT NULL,
        body_sha256 TEXT, source TEXT, reason TEXT NOT NULL,
        pruned_at TEXT NOT NULL, detail TEXT
      )""",
    """CREATE INDEX IF NOT EXISTS source_revision_expirations_entity
        ON source_revision_expirations(kind, game, subject, known_from)""",
    """CREATE TABLE IF NOT EXISTS team_game_coverage (
        game TEXT NOT NULL, team TEXT NOT NULL, first_known_from TEXT NOT NULL,
        PRIMARY KEY(game, team)
      ) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS revision_store_migrations (
        version INTEGER PRIMARY KEY, name TEXT NOT NULL,
        applied_at TEXT NOT NULL, details TEXT
      )""",
    """CREATE TABLE IF NOT EXISTS publication_identity (
        league TEXT NOT NULL, roster TEXT NOT NULL, issued TEXT NOT NULL,
        body_sha256 TEXT NOT NULL, issued_at_canonical TEXT NOT NULL,
        payload_issued_at TEXT, recorded_at TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'published',
        model_cutoff_at TEXT, request_started_at TEXT, computed_at TEXT,
        observed_at TEXT, published_at TEXT,
        availability_basis TEXT NOT NULL DEFAULT 'legacy_issued_fallback',
        availability_verified INTEGER NOT NULL DEFAULT 0,
        legacy INTEGER NOT NULL DEFAULT 0,
        source_observations TEXT,
        PRIMARY KEY(league, roster, issued)
      ) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS publication_conflicts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        league TEXT NOT NULL, roster TEXT NOT NULL,
        candidate_issued TEXT NOT NULL, existing_issued TEXT NOT NULL,
        existing_sha256 TEXT, incoming_sha256 TEXT,
        resolution TEXT NOT NULL, allocated_issued TEXT,
        recorded_at TEXT NOT NULL, detail TEXT
      )""",
)

_META_INSERT = """INSERT INTO source_revision_meta
    (kind,game,subject,known_from,known_until,date,body_sha256,revision_id,
     source,verified,legacy_blank,backdated,recorded_at)
    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"""

_META_UPSERT = """INSERT INTO source_revision_meta
    (kind,game,subject,known_from,known_until,date,body_sha256,revision_id,
     source,verified,legacy_blank,backdated,recorded_at)
    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
    ON CONFLICT(kind,game,subject,known_from) DO UPDATE SET
      known_until=excluded.known_until
    WHERE source_revision_meta.body_sha256=excluded.body_sha256"""

_META_INSERT_OR_IGNORE = """INSERT OR IGNORE INTO source_revision_meta
    (kind,game,subject,known_from,known_until,date,body_sha256,revision_id,
     source,verified,legacy_blank,backdated,recorded_at)
    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"""


_PUBLICATION_AVAILABILITY_COLUMNS = (
    ("model_cutoff_at", "TEXT"),
    ("request_started_at", "TEXT"),
    ("computed_at", "TEXT"),
    ("observed_at", "TEXT"),
    ("published_at", "TEXT"),
    ("availability_basis", "TEXT NOT NULL DEFAULT 'legacy_issued_fallback'"),
    ("availability_verified", "INTEGER NOT NULL DEFAULT 0"),
    ("legacy", "INTEGER NOT NULL DEFAULT 0"),
    ("source_observations", "TEXT"),
)


def _ensure_publication_availability_columns(db):
    """Idempotently add D12 publication timing columns to older stores."""
    try:
        existing = {row[1] for row in
                    db.execute("PRAGMA table_info(publication_identity)")}
    except sqlite3.Error:
        return
    if not existing:
        return
    for name, declaration in _PUBLICATION_AVAILABILITY_COLUMNS:
        if name not in existing:
            db.execute(
                f"ALTER TABLE publication_identity ADD COLUMN {name} {declaration}")


def ensure_schema(db):
    """Create sidecar tables idempotently."""
    for statement in _SIDECAR_SCHEMA:
        db.execute(statement)
    _ensure_publication_availability_columns(db)


def _meta_tuple(kind, game, subject, known_from, known_until, row_date, digest,
                *, source, verified, legacy_blank, backdated, recorded_at,
                revision_id=None):
    return (
        str(kind), str(game), str(subject), normalize_known_from(known_from),
        (normalize_known_from(known_until) if known_until else None), row_date,
        digest, revision_id or revision_identity(kind, game, subject,
                                                 known_from, digest),
        source, int(bool(verified)), int(bool(legacy_blank)),
        int(bool(backdated)), recorded_at or _utc_now(),
    )


def _record_conflict(db, *, kind, game, subject, known_from, existing_body,
                     incoming_body, existing_source=None, incoming_source=None,
                     resolution, detail=None, recorded_at=None):
    existing_sha = (body_digest(existing_body) if existing_body is not None
                    else None)
    incoming_sha = (body_digest(incoming_body) if incoming_body is not None
                    else None)
    db.execute(
        """INSERT INTO source_revision_conflicts
           (kind,game,subject,known_from,existing_sha256,incoming_sha256,
            existing_body,incoming_body,existing_source,incoming_source,
            resolution,detail,recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (str(kind), str(game), str(subject), str(known_from), existing_sha,
         incoming_sha, existing_body, incoming_body, existing_source,
         incoming_source, str(resolution), detail, recorded_at or _utc_now()))


def _record_rejection(db, *, kind, game, subject, known_from,
                      current_known_from, body, source, reason, detail=None,
                      recorded_at=None):
    db.execute(
        """INSERT INTO source_revision_rejections
           (kind,game,subject,known_from,current_known_from,incoming_sha256,
            incoming_body,source,reason,detail,recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (str(kind), str(game), str(subject), str(known_from),
         current_known_from, body_digest(body), body, source, str(reason),
         detail, recorded_at or _utc_now()))


def record_exception_audit(db, error, *, recorded_at=None):
    """Persist conflict/rejection audit rows for a rolled-back caller batch.

    Writers record audit rows before raising inside the caller's transaction.
    A caller that rolls back a savepoint (for example a per-season archive
    import) loses those rows, so it can call this helper after rollback to
    preserve the explicit conflict/rejection evidence without restoring any
    candidate revision data.
    """
    stamp = recorded_at or _utc_now()
    if isinstance(error, RevisionConflictError):
        if error.existing_body is None and error.incoming_body is None:
            return None
        _record_conflict(
            db, kind=error.kind or "unknown", game=error.game,
            subject=error.subject, known_from=error.known_from,
            existing_body=error.existing_body,
            incoming_body=error.incoming_body,
            existing_source=error.existing_source,
            incoming_source=error.incoming_source,
            resolution=error.resolution or "rejected_same_timestamp_conflict",
            detail=error.detail, recorded_at=stamp)
        return "conflict"
    if isinstance(error, BackdatedRevisionError):
        if error.incoming_body is None:
            return None
        _record_rejection(
            db, kind=error.kind or "unknown", game=error.game,
            subject=error.subject, known_from=error.known_from,
            current_known_from=error.current_known_from,
            body=error.incoming_body, source=error.source,
            reason=error.reason or "unverified_backdated_import",
            detail=error.detail, recorded_at=stamp)
        return "rejection"
    return None


# ---------------------------------------------------------------------------
# Migration

def _migration_already_applied(db):
    try:
        row = db.execute(
            "SELECT version FROM revision_store_migrations WHERE version=?",
            (REVISION_STORE_VERSION,)).fetchone()
    except sqlite3.Error:
        return False
    return row is not None


def _canonicalize_kind_rows(db, kind, applied_at):
    """Migrate appearances or team rows and return migration counts."""
    conflicts = 0
    if kind == APPEARANCE:
        current = {}
        for game, subject, day, body, known_from in list(db.execute(
                "SELECT game,player,date,body,known_from FROM appearances")):
            start = normalize_known_from(known_from)
            if start != (known_from or ""):
                db.execute(
                    "UPDATE appearances SET known_from=? WHERE game=? AND player=?",
                    (start, game, subject))
            current[(str(game), str(subject))] = {
                "date": day, "body": body, "start": start,
                "digest": body_digest(body)}
        revision_rows = list(db.execute(
            """SELECT rowid,game,player,date,known_from,known_until,body
               FROM appearance_revisions""")) if False else None
        # appearance_revisions is WITHOUT ROWID; use natural primary key.
        raw_revisions = list(db.execute(
            """SELECT game,player,date,known_from,known_until,body
               FROM appearance_revisions"""))
        revisions = [{
            "game": str(g), "subject": str(p), "date": day,
            "original_from": kf or "", "original_until": ku or "",
            "start": normalize_known_from(kf),
            "until": normalize_known_from(ku),
            "body": body, "digest": body_digest(body)}
            for g, p, day, kf, ku, body in raw_revisions]
        coverage_table = "appearance_coverage"
        coverage_keys = ("game", "player")
        current_table_pk = "player"
        revision_table = "appearance_revisions"
        revision_subject_col = "player"
    else:
        availability = {}
        for game, team, known_from in list(db.execute(
                "SELECT game,team,known_from FROM team_game_availability")):
            start = normalize_known_from(known_from)
            if start != (known_from or ""):
                db.execute(
                    """UPDATE team_game_availability SET known_from=?
                       WHERE game=? AND team=?""", (start, game, team))
            availability[(str(game), str(team))] = start
        current = {}
        for game, team, body in list(db.execute(
                "SELECT game,team,body FROM team_games")):
            try:
                row = unpack(body)
            except Exception:
                row = {}
            key = (str(game), str(team))
            current[key] = {
                "date": str(row.get("date", ""))[:10] if isinstance(row, dict) else "",
                "body": body, "start": availability.get(key, ""),
                "digest": body_digest(body)}
        raw_revisions = list(db.execute(
            """SELECT game,team,date,known_from,known_until,body
               FROM team_game_revisions"""))
        revisions = [{
            "game": str(g), "subject": str(t), "date": day,
            "original_from": kf or "", "original_until": ku or "",
            "start": normalize_known_from(kf),
            "until": normalize_known_from(ku),
            "body": body, "digest": body_digest(body)}
            for g, t, day, kf, ku, body in raw_revisions]
        coverage_table = "team_game_coverage"
        coverage_keys = ("game", "team")
        current_table_pk = "team"
        revision_table = "team_game_revisions"
        revision_subject_col = "team"

    by_entity = {}
    for item in revisions:
        by_entity.setdefault((item["game"], item["subject"]), []).append(item)

    desired = {}  # (game, subject, canonical_start) -> dict row
    for key, items in by_entity.items():
        game, subject = key
        cur = current.get(key)
        grouped = {}
        for item in sorted(items, key=lambda r: (r["original_from"],
                                                 r["original_until"],
                                                 r["digest"])):
            grouped.setdefault(item["start"], []).append(item)
        chosen_by_start = {}
        for start, group in grouped.items():
            if cur is not None and cur["start"] == start:
                # Current row is authoritative at this start; preserve any
                # differing historical body in the conflict audit.
                for item in group:
                    if item["digest"] != cur["digest"]:
                        conflicts += 1
                        _record_conflict(
                            db, kind=kind, game=game, subject=subject,
                            known_from=start, existing_body=cur["body"],
                            incoming_body=item["body"],
                            existing_source="current_row",
                            incoming_source="revision_row_migration",
                            resolution=("migration_kept_current_and_"
                                        "preserved_conflict_body"),
                            recorded_at=applied_at)
                continue
            chosen = group[0]
            for item in group[1:]:
                if item["digest"] != chosen["digest"]:
                    conflicts += 1
                    _record_conflict(
                        db, kind=kind, game=game, subject=subject,
                        known_from=start, existing_body=chosen["body"],
                        incoming_body=item["body"],
                        existing_source="revision_row_migration",
                        incoming_source="revision_row_migration",
                        resolution=("migration_kept_deterministic_and_"
                                    "preserved_conflict_body"),
                        recorded_at=applied_at)
            chosen_by_start[start] = chosen
        all_starts = sorted(
            set(chosen_by_start) | ({cur["start"]} if cur else set()),
            key=_epoch_key)
        for start in sorted(chosen_by_start, key=_epoch_key):
            item = chosen_by_start[start]
            later = [value for value in all_starts
                     if _timestamp_lt(start, value)]
            until = later[0] if later else item["until"]
            desired[(game, subject, start)] = {
                "date": item["date"], "known_from": start,
                "known_until": until, "body": item["body"],
                "original_from": item["original_from"],
                "original_until": item["original_until"]}

    # Compare desired canonical revision rows against existing raw rows.
    keep = set()
    for item in revisions:
        key3 = (item["game"], item["subject"], item["start"])
        wanted = desired.get(key3)
        if (wanted is not None
                and item["original_from"] == item["start"]
                and item["original_until"] == wanted["known_until"]
                and item["date"] == wanted["date"]
                and item["body"] == wanted["body"]):
            keep.add((item["game"], item["subject"], item["original_from"]))
    for item in revisions:
        pk = (item["game"], item["subject"], item["original_from"])
        if pk not in keep:
            db.execute(
                f"""DELETE FROM {revision_table}
                    WHERE game=? AND {revision_subject_col}=? AND known_from=?""",
                pk)
    for (game, subject, start), row in desired.items():
        if (game, subject, start) in keep:
            continue
        db.execute(
            f"""INSERT OR REPLACE INTO {revision_table}
                (game,{revision_subject_col},date,known_from,known_until,body)
                VALUES (?,?,?,?,?,?)""",
            (game, subject, row["date"], start, row["known_until"], row["body"]))

    # Reload canonical versions for coverage and metadata backfill.
    current_canonical = {}
    if kind == APPEARANCE:
        for game, subject, day, body, known_from in db.execute(
                "SELECT game,player,date,body,known_from FROM appearances"):
            key = (str(game), str(subject))
            current_canonical[key] = {
                "date": day, "body": body,
                "start": normalize_known_from(known_from),
                "digest": body_digest(body)}
        revision_canonical = {}
        for game, subject, day, known_from, known_until, body in db.execute(
                """SELECT game,player,date,known_from,known_until,body
                   FROM appearance_revisions"""):
            revision_canonical.setdefault((str(game), str(subject)), []).append({
                "date": day, "body": body,
                "start": normalize_known_from(known_from),
                "until": normalize_known_from(known_until),
                "digest": body_digest(body)})
        existing_coverage = {
            (str(g), str(p)): kf for g, p, kf in db.execute(
                "SELECT game,player,first_known_from FROM appearance_coverage")}
    else:
        availability = {
            (str(g), str(t)): normalize_known_from(kf)
            for g, t, kf in db.execute(
                "SELECT game,team,known_from FROM team_game_availability")}
        for game, team, body in db.execute("SELECT game,team,body FROM team_games"):
            try:
                row = unpack(body)
            except Exception:
                row = {}
            key = (str(game), str(team))
            current_canonical[key] = {
                "date": str(row.get("date", ""))[:10] if isinstance(row, dict) else "",
                "body": body, "start": availability.get(key, ""),
                "digest": body_digest(body)}
        revision_canonical = {}
        for game, team, day, known_from, known_until, body in db.execute(
                """SELECT game,team,date,known_from,known_until,body
                   FROM team_game_revisions"""):
            revision_canonical.setdefault((str(game), str(team)), []).append({
                "date": day, "body": body,
                "start": normalize_known_from(known_from),
                "until": normalize_known_from(known_until),
                "digest": body_digest(body)})
        try:
            existing_coverage = {
                (str(g), str(t)): kf for g, t, kf in db.execute(
                    "SELECT game,team,first_known_from FROM team_game_coverage")}
        except sqlite3.Error:
            existing_coverage = {}

    all_entities = sorted(set(current_canonical) | set(revision_canonical))
    coverage_updates = []
    for key in all_entities:
        starts = []
        if key in current_canonical:
            starts.append(current_canonical[key]["start"])
        starts.extend(item["start"]
                      for item in revision_canonical.get(key, []))
        earliest = min(starts, key=_epoch_key) if starts else ""
        existing = existing_coverage.get(key)
        if existing is not None:
            existing_norm = normalize_known_from(existing)
            first = existing_norm
            if _timestamp_lt(earliest, first):
                first = earliest
        else:
            first = earliest
        if existing is None or existing != first:
            coverage_updates.append((key[0], key[1], first))
    if coverage_updates:
        db.executemany(
            f"""INSERT INTO {coverage_table}(game,{coverage_keys[1]},first_known_from)
                VALUES (?,?,?)
                ON CONFLICT(game,{coverage_keys[1]})
                DO UPDATE SET first_known_from=excluded.first_known_from""",
            coverage_updates)

    meta_rows = []
    for (game, subject), item in current_canonical.items():
        meta_rows.append(_meta_tuple(
            kind, game, subject, item["start"], None, item["date"],
            item["digest"], source="legacy_pre_a13a", verified=0,
            legacy_blank=item["start"] == "", backdated=0,
            recorded_at=applied_at))
    for (game, subject), items in revision_canonical.items():
        for item in items:
            meta_rows.append(_meta_tuple(
                kind, game, subject, item["start"], item["until"],
                item["date"], item["digest"], source="legacy_pre_a13a",
                verified=0, legacy_blank=item["start"] == "", backdated=0,
                recorded_at=applied_at))
    if meta_rows:
        db.executemany(_META_INSERT_OR_IGNORE, meta_rows)
    if kind == APPEARANCE:
        return {"appearanceCurrent": len(current_canonical),
                "appearanceRevisions": sum(len(v) for v in revision_canonical.values()),
                "appearanceConflictRows": conflicts,
                "appearanceMetadataRows": len(meta_rows)}
    return {"teamCurrent": len(current_canonical),
            "teamRevisions": sum(len(v) for v in revision_canonical.values()),
            "teamConflictRows": conflicts,
            "teamMetadataRows": len(meta_rows)}


def _migrate_snapshots_and_forms(db, applied_at):
    snapshots = list(db.execute(
        "SELECT league,roster,issued,body FROM snapshots"))
    groups = {}
    for league, roster, issued, body in snapshots:
        norm = normalize_known_from(issued)
        groups.setdefault((str(league), str(roster), norm), []).append(
            (issued, body))
    publication_rows = []
    for league, roster, issued, body in snapshots:
        norm = normalize_known_from(issued)
        group = groups[(str(league), str(roster), norm)]
        if len(group) > 1:
            digests = {body_digest(item[1]) for item in group}
            if len(digests) > 1:
                _record_conflict(
                    db, kind="publication", game=league, subject=roster,
                    known_from=norm, existing_body=group[0][1],
                    incoming_body=group[1][1],
                    existing_source="snapshots_migration",
                    incoming_source="snapshots_migration",
                    resolution="migration_preserved_original_snapshot_keys",
                    recorded_at=applied_at)
        try:
            payload = unpack(body)
        except Exception:
            payload = {}
        payload_issued = (payload.get("issuedAt") if isinstance(payload, dict)
                          else None)
        # Existing snapshot rows and primary keys are immutable.  The sidecar
        # publication identity records the canonical UTC instant alongside the
        # historical stored key so old lookups remain compatible.  Legacy rows
        # never acquire a proven publication timestamp: their physical
        # availability remains uncertain and explicitly labelled.
        publication_rows.append((
            str(league), str(roster), issued, publication_digest(payload),
            norm, payload_issued, applied_at, norm, None, None, None, None,
            AVAILABILITY_LEGACY_MIGRATION, 0, 1, None))
    if publication_rows:
        db.executemany(
            """INSERT OR IGNORE INTO publication_identity
               (league,roster,issued,body_sha256,issued_at_canonical,
                payload_issued_at,recorded_at,status,model_cutoff_at,
                request_started_at,computed_at,observed_at,published_at,
                availability_basis,availability_verified,legacy,
                source_observations)
               VALUES (?,?,?,?,?,?,?, 'published', ?,?,?,?,?,?,?,?,?)""",
            publication_rows)

    # Form states: canonicalize noncolliding as_of keys.
    forms = list(db.execute(
        "SELECT player,as_of,form_version,state_hash,body FROM form_states"))
    existing_keys = {
        (str(player), normalize_known_from(as_of), str(form_version))
        for player, as_of, form_version, _, _ in forms}
    for player, as_of, form_version, state_hash, body in forms:
        norm = normalize_known_from(as_of)
        if norm != as_of and (str(player), norm, str(form_version)) not in existing_keys:
            cursor = db.execute(
                """UPDATE form_states SET as_of=?
                   WHERE player=? AND as_of=? AND form_version=?""",
                (norm, player, as_of, form_version))
            if cursor.rowcount:
                existing_keys.discard((str(player), norm, str(form_version)))
                existing_keys.add((str(player), norm, str(form_version)))
    return {"snapshots": len(snapshots),
            "formStates": len(forms)}


def migrate(db, *, applied_at=None):
    """Run the idempotent A13a migration on ``db``.

    The baseline database already uses canonical timestamps; migrating it
    preserves existing appearance/team/snapshot/form rows and only adds the
    sidecar metadata/coverage/audit tables.  Running the migration a second
    time is a no-op recorded by the migration ledger.
    """
    ensure_schema(db)
    if _migration_already_applied(db):
        return {"applied": False, "version": REVISION_STORE_VERSION,
                "name": REVISION_STORE_MIGRATION}
    stamp = applied_at or _utc_now()
    savepoint = "a13a_revision_migration"
    db.execute(f"SAVEPOINT {savepoint}")
    try:
        details = {}
        details.update(_canonicalize_kind_rows(db, APPEARANCE, stamp))
        details.update(_canonicalize_kind_rows(db, TEAM_GAME, stamp))
        details.update(_migrate_snapshots_and_forms(db, stamp))
        db.execute(
            """INSERT INTO revision_store_migrations
               (version,name,applied_at,details) VALUES (?,?,?,?)""",
            (REVISION_STORE_VERSION, REVISION_STORE_MIGRATION, stamp,
             json.dumps(details, sort_keys=True, separators=(",", ":"))))
        db.execute(f"RELEASE SAVEPOINT {savepoint}")
        return {"applied": True, "version": REVISION_STORE_VERSION,
                "name": REVISION_STORE_MIGRATION, "details": details}
    except Exception:
        db.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
        db.execute(f"RELEASE SAVEPOINT {savepoint}")
        raise


def migration_status(db):
    try:
        rows = list(db.execute(
            """SELECT version,name,applied_at,details
               FROM revision_store_migrations ORDER BY version"""))
    except sqlite3.Error:
        rows = []
    return {"contractVersion": CONTRACT_VERSION,
            "currentVersion": max((row[0] for row in rows), default=0),
            "applied": [{"version": row[0], "name": row[1],
                         "appliedAt": row[2],
                         "details": json.loads(row[3] or "{}")} for row in rows]}


# ---------------------------------------------------------------------------
# Writer API

def _load_current(db, kind, keys):
    result = {}
    if kind == APPEARANCE:
        for game, player, day, body, known_from in db.execute(
                "SELECT game,player,date,body,known_from FROM appearances"):
            key = (str(game), str(player))
            if key in keys:
                result[key] = {"date": day, "body": body,
                               "known_from": known_from or "",
                               "digest": body_digest(body)}
    else:
        availability = {
            (str(g), str(t)): (kf or "") for g, t, kf in db.execute(
                "SELECT game,team,known_from FROM team_game_availability")}
        for game, team, body in db.execute("SELECT game,team,body FROM team_games"):
            key = (str(game), str(team))
            if key in keys:
                try:
                    row = unpack(body)
                except Exception:
                    row = {}
                result[key] = {
                    "date": (str(row.get("date", ""))[:10]
                             if isinstance(row, dict) else ""),
                    "body": body, "known_from": availability.get(key, ""),
                    "digest": body_digest(body)}
    return result


def _load_revisions(db, kind, keys):
    result = {key: [] for key in keys}
    if kind == APPEARANCE:
        rows = db.execute(
            """SELECT game,player,date,known_from,known_until,body
               FROM appearance_revisions""")
    else:
        rows = db.execute(
            """SELECT game,team,date,known_from,known_until,body
               FROM team_game_revisions""")
    for game, subject, day, known_from, known_until, body in rows:
        key = (str(game), str(subject))
        if key not in keys:
            continue
        result[key].append({
            "date": day, "body": body,
            "original_from": known_from or "",
            "original_until": known_until or "",
            "start": normalize_known_from(known_from),
            "until": normalize_known_from(known_until),
            "digest": body_digest(body)})
    return result


def _load_coverage(db, kind, keys):
    result = {}
    if kind == APPEARANCE:
        for game, subject, first in db.execute(
                "SELECT game,player,first_known_from FROM appearance_coverage"):
            key = (str(game), str(subject))
            if key in keys:
                result[key] = normalize_known_from(first)
    else:
        try:
            rows = db.execute(
                "SELECT game,team,first_known_from FROM team_game_coverage")
        except sqlite3.Error:
            rows = []
        for game, subject, first in rows:
            key = (str(game), str(subject))
            if key in keys:
                result[key] = normalize_known_from(first)
    return result


def _load_meta(db, kind, keys):
    result = {}
    try:
        rows = db.execute(
            """SELECT game,subject,known_from,body_sha256,source,verified,
                      known_until
               FROM source_revision_meta WHERE kind=?""", (str(kind),))
    except sqlite3.Error:
        return result
    for game, subject, known_from, digest, source, verified, known_until in rows:
        key = (str(game), str(subject))
        if key in keys:
            result[(key, normalize_known_from(known_from))] = {
                "digest": digest, "source": source,
                "verified": bool(verified),
                "known_until": (normalize_known_from(known_until)
                                if known_until else None)}
    return result


def save_appearances(db, rows, issued, *, verified_backdated=False, source=None):
    return _save_versions(db, APPEARANCE, rows, issued,
                          verified_backdated=verified_backdated, source=source)


def save_team_games(db, rows, issued, *, verified_backdated=False, source=None):
    return _save_versions(db, TEAM_GAME, rows, issued,
                          verified_backdated=verified_backdated, source=source)


def _source_name(source, row, *, verified_backdated=False):
    if source:
        return str(source)
    if isinstance(row, dict) and row.get("source"):
        return str(row["source"])
    return "verified_backdated_import" if verified_backdated else "import"


def _is_verified_source(source, verified_backdated):
    if verified_backdated:
        return True
    if source is None:
        return False
    return str(source).strip().lower() in VERIFIED_SOURCE_NAMES


def is_verified_observation(source=None, verified_backdated=False, row=None):
    """Public predicate matching the writer's verified-backdating rule."""
    if _is_verified_source(source, verified_backdated):
        return True
    return (isinstance(row, dict)
            and _is_verified_source(row.get("source"), False))


def provenance_status(record):
    """Classify one resolved/history version's source provenance.

    ``verified`` means the version has accepted source metadata with an
    explicit canonical known-from instant.  ``legacy_uncertain`` covers
    migrated/raw legacy rows (``legacy_pre_a13a``/``legacy_unknown``, blank
    legacy known-from, or unverified metadata) without rewriting them.
    Missing/expired/future versions are ``unavailable``.
    """
    if not isinstance(record, dict):
        return PROVENANCE_UNAVAILABLE
    if "status" in record and record.get("status") != STATUS_AVAILABLE:
        return PROVENANCE_UNAVAILABLE
    source = record.get("source")
    source_text = str(source).strip().lower() if source is not None else ""
    verified = bool(record.get("verified", False))
    legacy_blank = bool(record.get("legacyBlank",
                                   record.get("legacy_blank", False)))
    if (not verified or legacy_blank or not source_text
            or source_text in UNCERTAIN_SOURCE_NAMES):
        return PROVENANCE_LEGACY_UNCERTAIN
    return PROVENANCE_VERIFIED


def version_provenance(record):
    """Return the normalized provenance descriptor for a version/result."""
    if isinstance(record, dict):
        status = provenance_status(record)
        source = record.get("source")
        verified = bool(record.get("verified", False))
        legacy_blank = bool(record.get("legacyBlank",
                                       record.get("legacy_blank", False)))
        backdated = bool(record.get("backdated", False))
        known_from = record.get("knownFrom", record.get("known_from"))
        known_until = record.get("knownUntil", record.get("known_until"))
        revision_id = record.get("revisionId", record.get("revision_id"))
        digest = record.get("bodySha256", record.get("body_sha256"))
        current = bool(record.get("current", False))
    else:
        status = PROVENANCE_UNAVAILABLE
        source = verified = legacy_blank = backdated = current = False
        known_from = known_until = revision_id = digest = None
    return {
        "status": status,
        "source": source,
        "verified": verified,
        "legacyBlank": legacy_blank,
        "backdated": backdated,
        "knownFrom": known_from,
        "knownUntil": known_until,
        "revisionId": revision_id,
        "bodySha256": digest,
        "current": current,
    }


def _apply_actions(db, kind, actions, recorded_at):
    # 1. Current rows.
    for key, item, known_from in actions["currentUpserts"]:
        if kind == APPEARANCE:
            db.execute(
                """INSERT OR REPLACE INTO appearances
                   (game,player,date,body,known_from) VALUES (?,?,?,?,?)""",
                (key[0], key[1], item["date"], item["body"], known_from))
        else:
            db.execute("INSERT OR REPLACE INTO team_games VALUES (?,?,?)",
                       (key[0], key[1], item["body"]))
            db.execute(
                """INSERT OR REPLACE INTO team_game_availability
                   (game,team,known_from) VALUES (?,?,?)""",
                (key[0], key[1], known_from))
    # 2. Revision rows: optional delete of a noncanonical original key, then
    # insert/replace canonical interval.
    for row in actions["revisionUpserts"]:
        if row["delete_original_from"] is not None and (
                row["delete_original_from"] != row["known_from"]):
            if kind == APPEARANCE:
                db.execute(
                    """DELETE FROM appearance_revisions
                       WHERE game=? AND player=? AND known_from=?""",
                    (row["game"], row["subject"], row["delete_original_from"]))
            else:
                db.execute(
                    """DELETE FROM team_game_revisions
                       WHERE game=? AND team=? AND known_from=?""",
                    (row["game"], row["subject"], row["delete_original_from"]))
        if kind == APPEARANCE:
            db.execute(
                """INSERT OR REPLACE INTO appearance_revisions
                   (game,player,date,known_from,known_until,body)
                   VALUES (?,?,?,?,?,?)""",
                (row["game"], row["subject"], row["date"],
                 row["known_from"], row["known_until"], row["body"]))
        else:
            db.execute(
                """INSERT OR REPLACE INTO team_game_revisions
                   (game,team,date,known_from,known_until,body)
                   VALUES (?,?,?,?,?,?)""",
                (row["game"], row["subject"], row["date"],
                 row["known_from"], row["known_until"], row["body"]))
    # 3. Metadata for closed versions.
    for close in actions["metaClose"]:
        legacy = close.get("legacy_meta") or {}
        cursor = db.execute(
            """UPDATE source_revision_meta SET known_until=?
               WHERE kind=? AND game=? AND subject=? AND known_from=?""",
            (close["known_until"], close["kind"], close["game"],
             close["subject"], close["known_from"]))
        if not cursor.rowcount:
            digest = close["digest"]
            db.execute(_META_UPSERT, _meta_tuple(
                close["kind"], close["game"], close["subject"],
                close["known_from"], close["known_until"], close["date"],
                digest,
                source=legacy.get("source") or "legacy_pre_a13a",
                verified=bool(legacy.get("verified", False)),
                legacy_blank=close["known_from"] == "",
                backdated=False, recorded_at=recorded_at))
    # 4. Metadata for new/open versions.
    for meta in actions["metaUpserts"]:
        db.execute(_META_UPSERT, _meta_tuple(
            meta["kind"], meta["game"], meta["subject"], meta["known_from"],
            meta.get("known_until"), meta["date"], meta["digest"],
            source=meta["source"], verified=meta["verified"],
            legacy_blank=meta["legacy_blank"], backdated=meta["backdated"],
            recorded_at=recorded_at))
    # 5. Coverage updates.
    for (game, subject), first in actions["coverageUpserts"].items():
        if kind == APPEARANCE:
            db.execute(
                """INSERT INTO appearance_coverage(game,player,first_known_from)
                   VALUES (?,?,?)
                   ON CONFLICT(game,player)
                   DO UPDATE SET first_known_from=excluded.first_known_from""",
                (game, subject, first))
        else:
            db.execute(
                """INSERT INTO team_game_coverage(game,team,first_known_from)
                   VALUES (?,?,?)
                   ON CONFLICT(game,team)
                   DO UPDATE SET first_known_from=excluded.first_known_from""",
                (game, subject, first))


def _save_versions(db, kind, rows, issued, *, verified_backdated=False, source=None):
    """Shared atomic writer for appearance and team-game revisions."""
    issued_canonical = canonical_timestamp(issued, "issued")
    verified = _is_verified_source(source, verified_backdated)
    recorded_at = _utc_now()

    # Validate and dedupe the incoming batch before touching the database.
    batch = {}
    batch_order = []
    batch_duplicates = 0
    for raw in rows or ():
        row = dict(raw)
        if kind == APPEARANCE:
            if "game" not in row or "player" not in row:
                raise ValueError("appearance row needs game and player")
            subject = str(row["player"])
        else:
            if "game" not in row or "team" not in row:
                raise ValueError("team game row needs game and team")
            subject = str(row["team"])
        key = (str(row["game"]), subject)
        body = pack(row)
        digest = body_digest(row)
        source_name = _source_name(source, row,
                                   verified_backdated=verified_backdated)
        item = {"key": key, "row": row, "body": body, "digest": digest,
                "date": (str(row.get("date", ""))[:10]
                         if isinstance(row, dict) else ""),
                "source": source_name,
                "verified_source": bool(
                    verified or _is_verified_source(source_name, False))}
        if key in batch:
            if batch[key]["digest"] == digest:
                batch_duplicates += 1
                continue
            existing_item = batch[key]
            _record_conflict(
                db, kind=kind, game=key[0], subject=key[1],
                known_from=issued_canonical,
                existing_body=existing_item["body"], incoming_body=body,
                existing_source=existing_item["source"],
                incoming_source=item["source"],
                resolution="rejected_batch_conflict",
                detail="duplicate entity key with differing bodies in one batch",
                recorded_at=recorded_at)
            raise RevisionConflictError(
                f"{kind} batch contains differing bodies for {key} at "
                f"{issued_canonical}", kind=kind, game=key[0], subject=key[1],
                known_from=issued_canonical,
                existing_sha256=existing_item["digest"],
                incoming_sha256=digest,
                existing_body=existing_item["body"],
                incoming_body=body,
                existing_source=existing_item["source"],
                incoming_source=item["source"],
                resolution="rejected_batch_conflict",
                detail="duplicate entity key with differing bodies in one batch")
        batch[key] = item
        batch_order.append(key)

    keys = set(batch)
    currents = _load_current(db, kind, keys)
    revisions = _load_revisions(db, kind, keys)
    coverage = _load_coverage(db, kind, keys)
    metas = _load_meta(db, kind, keys)

    actions = {"currentUpserts": [], "revisionUpserts": [],
               "metaUpserts": [], "metaClose": [],
               "coverageUpserts": {}, "conflicts": [], "rejections": []}
    summary = {"inserted": 0, "corrected": 0, "backdated": 0,
               "unchanged": batch_duplicates, "duplicates": batch_duplicates}

    def earliest_coverage(key, starts):
        """Actual supported availability = earliest version start.

        An existing earlier first-known indicator (including legacy blank or
        expired coverage) is preserved; a missing/later indicator is repaired
        to the earliest canonical start.
        """
        candidates = [start for start in starts if start is not None]
        earliest = (min(candidates, key=_epoch_key) if candidates else None)
        existing = coverage.get(key)
        if existing is not None:
            existing_norm = normalize_known_from(existing)
            if existing_norm == "":
                return ""
            if earliest is None or _timestamp_lt(existing_norm, earliest):
                return existing_norm
            if existing_norm != earliest:
                return earliest
            return existing_norm
        return earliest

    def set_coverage(key, starts, *, force_upsert=False):
        desired = earliest_coverage(key, starts)
        if desired is None:
            return False
        existing = coverage.get(key)
        if existing is None:
            actions["coverageUpserts"][key] = desired
            return True
        existing_norm = normalize_known_from(existing)
        if existing_norm != desired:
            actions["coverageUpserts"][key] = desired
            return True
        if force_upsert:
            actions["coverageUpserts"][key] = desired
            return True
        return False

    def close_meta(key, start, until, row_date, digest, meta_map):
        actions["metaClose"].append({
            "kind": kind, "game": key[0], "subject": key[1],
            "known_from": start, "known_until": until,
            "date": row_date, "digest": digest,
            "legacy_meta": meta_map.get(start)})

    def upsert_predecessor_interval(key, predecessor, pred, new_until):
        pred_rev = pred["record"]
        actions["revisionUpserts"].append({
            "game": key[0], "subject": key[1],
            "date": pred_rev["date"], "known_from": predecessor,
            "known_until": new_until,
            "body": pred_rev["body"],
            "delete_original_from": pred_rev.get("original_from")})
        close_meta(key, predecessor, new_until, pred_rev["date"],
                   pred["digest"], meta_for_key)

    for key in batch_order:
        item = batch[key]
        existing_current = currents.get(key)
        existing_revisions = revisions.get(key, [])
        cur_start = (normalize_known_from(existing_current["known_from"])
                     if existing_current is not None else None)
        versions = {}
        revision_by_start = {}
        for rev in existing_revisions:
            canonical_start = rev["start"]
            if canonical_start in revision_by_start:
                # Unexpected duplicate equivalence from raw inserts; keep the
                # first deterministically (conflict was handled by migration).
                continue
            revision_by_start[canonical_start] = rev
            versions[canonical_start] = {
                "type": "revision", "record": rev, "digest": rev["digest"],
                "body": rev["body"], "date": rev["date"]}
        if existing_current is not None:
            versions[cur_start] = {
                "type": "current", "record": existing_current,
                "digest": existing_current["digest"],
                "body": existing_current["body"],
                "date": existing_current["date"]}
        meta_for_key = {start: value for (mkey, start), value in metas.items()
                        if mkey == key}

        same_start = versions.get(issued_canonical)
        if same_start is not None:
            if same_start["digest"] == item["digest"]:
                summary["unchanged"] += 1
                summary["duplicates"] += 1
                continue
            actions["conflicts"].append({
                "kind": kind, "game": key[0], "subject": key[1],
                "known_from": issued_canonical,
                "existing_body": same_start["body"],
                "incoming_body": item["body"],
                "existing_sha256": same_start["digest"],
                "incoming_sha256": item["digest"],
                "existing_source": (meta_for_key.get(issued_canonical, {})
                                    .get("source") or "existing_evidence"),
                "incoming_source": item["source"],
                "resolution": "rejected_same_timestamp_conflict",
                "detail": "differing body already issued at this timestamp",
            })
            continue

        def reject_unverified(current_start):
            actions["rejections"].append({
                "kind": kind, "game": key[0], "subject": key[1],
                "known_from": issued_canonical,
                "current_known_from": current_start,
                "body": item["body"], "source": item["source"]})

        if existing_current is None and not existing_revisions:
            actions["currentUpserts"].append((key, item, issued_canonical))
            actions["metaUpserts"].append({
                "kind": kind, "game": key[0], "subject": key[1],
                "known_from": issued_canonical, "known_until": None,
                "date": item["date"], "digest": item["digest"],
                "source": item["source"], "verified": True,
                "legacy_blank": False, "backdated": False})
            set_coverage(key, [issued_canonical])
            summary["inserted"] += 1
            continue

        base_starts = list(versions)

        if existing_current is None:
            # Malformed entity with revisions but no current row.
            latest_start = max(versions, key=_epoch_key)
            if _timestamp_lt(latest_start, issued_canonical):
                actions["currentUpserts"].append((key, item, issued_canonical))
                actions["metaUpserts"].append({
                    "kind": kind, "game": key[0], "subject": key[1],
                    "known_from": issued_canonical, "known_until": None,
                    "date": item["date"], "digest": item["digest"],
                    "source": item["source"], "verified": True,
                    "legacy_blank": False, "backdated": False})
                set_coverage(key, base_starts + [issued_canonical])
                summary["inserted"] += 1
                continue
            if not item.get("verified_source", verified):
                reject_unverified(latest_start)
                continue
        else:
            # Normal current row exists: forward observation (or same instant
            # was handled above).
            if _timestamp_lt(cur_start, issued_canonical):
                if existing_current["digest"] == item["digest"]:
                    summary["unchanged"] += 1
                    summary["duplicates"] += 1
                    continue
                existing_same_start_revision = revision_by_start.get(cur_start)
                actions["revisionUpserts"].append({
                    "game": key[0], "subject": key[1],
                    "date": existing_current["date"], "known_from": cur_start,
                    "known_until": issued_canonical,
                    "body": existing_current["body"],
                    "delete_original_from": (
                        existing_same_start_revision["original_from"]
                        if existing_same_start_revision else None)})
                close_meta(key, cur_start, issued_canonical,
                           existing_current["date"],
                           existing_current["digest"], meta_for_key)
                actions["currentUpserts"].append((key, item, issued_canonical))
                actions["metaUpserts"].append({
                    "kind": kind, "game": key[0], "subject": key[1],
                    "known_from": issued_canonical, "known_until": None,
                    "date": item["date"], "digest": item["digest"],
                    "source": item["source"], "verified": True,
                    "legacy_blank": False, "backdated": False})
                set_coverage(key, base_starts + [issued_canonical])
                summary["corrected"] += 1
                continue
            # Strictly earlier than the current version.  Time ordering comes
            # before digest checks so an unverified backdate is always
            # rejected and a verified identical observation creates or extends
            # a real historical interval instead of disappearing as a
            # duplicate of the later current body.
            if not item.get("verified_source", verified):
                reject_unverified(cur_start)
                continue

        predecessor_starts = [start for start in versions
                              if _timestamp_lt(start, issued_canonical)]
        successor_starts = [start for start in versions
                            if _timestamp_lt(issued_canonical, start)]
        predecessor = (max(predecessor_starts, key=_epoch_key)
                       if predecessor_starts else None)
        fallback_successor = (cur_start if existing_current is not None
                              else max(versions, key=_epoch_key))
        successor = (min(successor_starts, key=_epoch_key)
                     if successor_starts else fallback_successor)

        if predecessor is None:
            # First historical observation: no predecessor is invented and
            # the later current/historical evidence is untouched.
            actions["revisionUpserts"].append({
                "game": key[0], "subject": key[1], "date": item["date"],
                "known_from": issued_canonical, "known_until": successor,
                "body": item["body"], "delete_original_from": None})
            actions["metaUpserts"].append({
                "kind": kind, "game": key[0], "subject": key[1],
                "known_from": issued_canonical, "known_until": successor,
                "date": item["date"], "digest": item["digest"],
                "source": item["source"], "verified": True,
                "legacy_blank": False, "backdated": True})
            set_coverage(key, base_starts + [issued_canonical])
            summary["backdated"] += 1
            continue

        pred = versions[predecessor]
        if pred["digest"] == item["digest"]:
            # Identical earlier body: extend the applicable predecessor
            # interval through its successor instead of inserting a duplicate
            # body revision; never modify a later current row.
            if pred["type"] == "revision":
                stored_until = pred["record"].get("until")
                if stored_until != successor:
                    upsert_predecessor_interval(
                        key, predecessor, pred, successor)
                    set_coverage(key, base_starts + [issued_canonical])
                    summary["backdated"] += 1
                    continue
            coverage_changed = set_coverage(
                key, base_starts + [issued_canonical])
            if coverage_changed:
                summary["backdated"] += 1
            else:
                summary["unchanged"] += 1
                summary["duplicates"] += 1
            continue

        # Differing verified historical body between predecessor and successor:
        # split predecessor at this observation and insert the new half-open
        # interval without touching the later current row or intermediate
        # revisions.
        upsert_predecessor_interval(key, predecessor, pred, issued_canonical)
        actions["revisionUpserts"].append({
            "game": key[0], "subject": key[1], "date": item["date"],
            "known_from": issued_canonical, "known_until": successor,
            "body": item["body"], "delete_original_from": None})
        actions["metaUpserts"].append({
            "kind": kind, "game": key[0], "subject": key[1],
            "known_from": issued_canonical, "known_until": successor,
            "date": item["date"], "digest": item["digest"],
            "source": item["source"], "verified": True,
            "legacy_blank": False, "backdated": True})
        set_coverage(key, base_starts + [issued_canonical])
        summary["backdated"] += 1
        continue

    # Conflicts/rejections abort the whole batch without row changes.
    if actions["conflicts"] or actions["rejections"]:
        for conflict in actions["conflicts"]:
            _record_conflict(
                db, kind=conflict["kind"], game=conflict["game"],
                subject=conflict["subject"], known_from=conflict["known_from"],
                existing_body=conflict["existing_body"],
                incoming_body=conflict["incoming_body"],
                existing_source=conflict.get("existing_source"),
                incoming_source=conflict.get("incoming_source"),
                resolution=conflict["resolution"],
                detail=conflict.get("detail"), recorded_at=recorded_at)
        for rejection in actions["rejections"]:
            _record_rejection(
                db, kind=rejection["kind"], game=rejection["game"],
                subject=rejection["subject"], known_from=rejection["known_from"],
                current_known_from=rejection["current_known_from"],
                body=rejection["body"], source=rejection["source"],
                reason="unverified_backdated_import",
                detail=("backdated observation needs verified_backdated=True "
                        "or an explicit verified source"),
                recorded_at=recorded_at)
        if actions["conflicts"]:
            first = actions["conflicts"][0]
            raise RevisionConflictError(
                f"conflicting {first['kind']} bodies for {first['game']}/"
                f"{first['subject']} at {first['known_from']}",
                kind=first["kind"], game=first["game"],
                subject=first["subject"], known_from=first["known_from"],
                existing_sha256=first.get("existing_sha256"),
                incoming_sha256=first.get("incoming_sha256"),
                existing_body=first.get("existing_body"),
                incoming_body=first.get("incoming_body"),
                existing_source=first.get("existing_source"),
                incoming_source=first.get("incoming_source"),
                resolution=first.get("resolution"),
                detail=first.get("detail"))
        first = actions["rejections"][0]
        raise BackdatedRevisionError(
            f"unverified backdated {first['kind']} import for {first['game']}/"
            f"{first['subject']} at {first['known_from']} (current "
            f"{first['current_known_from']})",
            kind=first["kind"], game=first["game"],
            subject=first["subject"], known_from=first["known_from"],
            current_known_from=first["current_known_from"],
            body_sha256=body_digest(first["body"]),
            incoming_body=first["body"], source=first["source"],
            reason="unverified_backdated_import",
            detail=("backdated observation needs verified_backdated=True "
                    "or an explicit verified source"))

    _apply_actions(db, kind, actions, recorded_at)
    return summary


# ---------------------------------------------------------------------------
# Shared as-of resolution

def _record_start(record):
    value = record.get("knownFrom", record.get("known_from"))
    if value is None or value == "":
        return None
    return value if isinstance(value, datetime) else parse_timestamp(value)


def _record_until(record):
    value = record.get("knownUntil", record.get("known_until"))
    if value is None or value == "":
        return None
    return value if isinstance(value, datetime) else parse_timestamp(value)


def version_rank(record):
    start = _record_start(record)
    start_rank = float("-inf") if start is None else start.timestamp()
    return (start_rank, 1 if record.get("current") else 0)


def version_eligible(record, as_of_dt):
    start = _record_start(record)
    stop = _record_until(record)
    if start is not None and start > as_of_dt:
        return False
    if stop is not None and stop <= as_of_dt:
        return False
    return True


def classify_missing(as_of_dt, *, first_known="__absent__", records_present=True):
    """Classify the absence of an eligible version at ``as_of_dt``.

    ``first_known`` may be a datetime, a blank legacy ``''``/``None`` (known
    from the beginning) or ``__absent__`` when coverage is unknown.  Returns a
    status string (``future_unknown``, ``expired`` or ``missing``).
    """
    if not records_present and first_known == "__absent__":
        return STATUS_MISSING
    if first_known == "__absent__":
        return STATUS_MISSING
    if first_known is None or first_known == "":
        return STATUS_EXPIRED
    parsed = (first_known if isinstance(first_known, datetime)
              else parse_timestamp(first_known))
    if parsed > as_of_dt:
        return STATUS_FUTURE_UNKNOWN
    return STATUS_EXPIRED


def select_version(records, as_of_dt):
    eligible = [record for record in records if version_eligible(record, as_of_dt)]
    if not eligible:
        return None
    return max(eligible, key=lambda record: (
        version_rank(record),
        str(record.get("bodySha256") or record.get("digest") or
            record.get("revisionId") or "")))


class RevisionResolver:
    """Single as-of resolver over the appearance and team revision tables."""

    def __init__(self, db, kinds=None):
        self.db = db
        self.kinds = tuple(kinds) if kinds is not None else REVISION_KINDS
        self._records = {}
        self._coverage = {}
        self._coverage_complete = {}
        self._expired = {}
        self._meta = {}
        for kind in self.kinds:
            self._load(kind)

    def _load(self, kind):
        records = {}
        expired = {}
        if kind == APPEARANCE:
            try:
                appearance_rows = self.db.execute(
                    """SELECT game,player,date,body,known_from
                       FROM appearances""")
            except sqlite3.Error:
                try:
                    appearance_rows = (
                        (game, player, day, body, "")
                        for game, player, day, body in self.db.execute(
                            "SELECT game,player,date,body FROM appearances"))
                except sqlite3.Error:
                    appearance_rows = ()
            try:
                for game, player, day, body, known_from in appearance_rows:
                    key = (str(game), str(player))
                    try:
                        row = unpack(body)
                    except Exception:
                        continue
                    if isinstance(row, dict):
                        row = dict(row)
                        row["player"] = str(row.get("player", player))
                    digest = body_digest(row)
                    records.setdefault(key, []).append({
                        "current": True, "game": key[0], "subject": key[1],
                        "date": str(day)[:10], "body": row,
                        "bodyBytes": body, "digest": digest,
                        "knownFrom": optional_timestamp(known_from),
                        "knownUntil": None,
                        "legacyBlank": not bool(known_from and str(known_from).strip()),
                        "knownFromRaw": known_from or ""})
            except sqlite3.Error:
                pass
            try:
                for game, player, day, known_from, known_until, body in self.db.execute(
                        """SELECT game,player,date,known_from,known_until,body
                           FROM appearance_revisions"""):
                    key = (str(game), str(player))
                    try:
                        row = unpack(body)
                    except Exception:
                        continue
                    if isinstance(row, dict):
                        row = dict(row)
                        row["player"] = str(row.get("player", player))
                    digest = body_digest(row)
                    records.setdefault(key, []).append({
                        "current": False, "game": key[0], "subject": key[1],
                        "date": str(day)[:10], "body": row,
                        "bodyBytes": body, "digest": digest,
                        "knownFrom": optional_timestamp(known_from),
                        "knownUntil": optional_timestamp(known_until),
                        "legacyBlank": not bool(known_from and str(known_from).strip()),
                        "knownFromRaw": known_from or ""})
            except sqlite3.Error:
                pass
            coverage = {}
            try:
                for game, player, first in self.db.execute(
                        """SELECT game,player,first_known_from
                           FROM appearance_coverage"""):
                    coverage[(str(game), str(player))] = first or ""
            except sqlite3.Error:
                pass
            expired_table = "source_revision_expirations"
        else:
            availability = {}
            try:
                for game, team, known_from in self.db.execute(
                        """SELECT game,team,known_from
                           FROM team_game_availability"""):
                    availability[(str(game), str(team))] = known_from or ""
            except sqlite3.Error:
                pass
            try:
                for game, team, body in self.db.execute(
                        "SELECT game,team,body FROM team_games"):
                    key = (str(game), str(team))
                    try:
                        row = unpack(body)
                    except Exception:
                        continue
                    sole = availability.get(key)
                    digest = body_digest(row)
                    records.setdefault(key, []).append({
                        "current": True, "game": key[0], "subject": key[1],
                        "date": str(row.get("date", ""))[:10]
                        if isinstance(row, dict) else "",
                        "body": row, "bodyBytes": body,
                        "digest": digest,
                        "knownFrom": optional_timestamp(sole),
                        "knownUntil": None,
                        "legacyBlank": not bool(sole and str(sole).strip()),
                        "knownFromRaw": sole or ""})
            except sqlite3.Error:
                pass
            try:
                for game, team, day, known_from, known_until, body in self.db.execute(
                        """SELECT game,team,date,known_from,known_until,body
                           FROM team_game_revisions"""):
                    key = (str(game), str(team))
                    try:
                        row = unpack(body)
                    except Exception:
                        continue
                    digest = body_digest(row)
                    records.setdefault(key, []).append({
                        "current": False, "game": key[0], "subject": key[1],
                        "date": str(day)[:10], "body": row,
                        "bodyBytes": body, "digest": digest,
                        "knownFrom": optional_timestamp(known_from),
                        "knownUntil": optional_timestamp(known_until),
                        "legacyBlank": not bool(known_from and str(known_from).strip()),
                        "knownFromRaw": known_from or ""})
            except sqlite3.Error:
                pass
            coverage = {}
            try:
                for game, team, first in self.db.execute(
                        """SELECT game,team,first_known_from
                           FROM team_game_coverage"""):
                    coverage[(str(game), str(team))] = first or ""
            except sqlite3.Error:
                pass
            expired_table = "source_revision_expirations"
        # Metadata.
        meta = {}
        try:
            for (kind_row, game, subject, known_from, known_until, revision_id,
                 digest, source, verified, legacy_blank, backdated) in self.db.execute(
                    """SELECT kind,game,subject,known_from,known_until,
                              revision_id,body_sha256,source,verified,
                              legacy_blank,backdated
                       FROM source_revision_meta WHERE kind=?""", (str(kind),)):
                meta[(str(game), str(subject), normalize_known_from(known_from))] = {
                    "knownUntil": (optional_timestamp(known_until)
                                   if known_until else None),
                    "revisionId": revision_id, "bodySha256": digest,
                    "source": source, "verified": bool(verified),
                    "legacyBlank": bool(legacy_blank),
                    "backdated": bool(backdated)}
        except sqlite3.Error:
            pass
        # Expiry audit.
        try:
            for game, subject, day, known_from, known_until, digest, source, reason, pruned_at in self.db.execute(
                    """SELECT game,subject,date,known_from,known_until,
                              body_sha256,source,reason,pruned_at
                       FROM source_revision_expirations WHERE kind=? ORDER BY id""",
                    (str(kind),)):
                expired.setdefault((str(game), str(subject)), []).append({
                    "date": day, "knownFrom": normalize_known_from(known_from),
                    "knownUntil": normalize_known_from(known_until),
                    "bodySha256": digest, "source": source,
                    "reason": reason, "prunedAt": pruned_at})
        except sqlite3.Error:
            pass
        for key, revs in records.items():
            revs.sort(key=lambda item: version_rank(
                {**item, "current": item["current"]}))
            for item in revs:
                item["bodySha256"] = item["digest"]
                start_key = (item["knownFrom"].isoformat()
                             if item["knownFrom"] is not None
                             else (item["knownFromRaw"] or ""))
                meta_row = meta.get((key[0], key[1], start_key))
                if meta_row is None and item["knownFrom"] is not None:
                    meta_row = meta.get((key[0], key[1], start_key))
                if meta_row is None:
                    # Try canonical normalization of raw key.
                    try:
                        normalized = (normalize_known_from(item["knownFromRaw"]))
                    except Exception:
                        normalized = start_key
                    meta_row = meta.get((key[0], key[1], normalized))
                if meta_row is not None:
                    item["revisionId"] = meta_row["revisionId"]
                    item["source"] = meta_row["source"]
                    item["verified"] = meta_row["verified"]
                    item["backdated"] = meta_row["backdated"]
                    item["legacyBlank"] = bool(
                        item["legacyBlank"] or meta_row["legacyBlank"])
                else:
                    if item["knownFromRaw"]:
                        try:
                            raw_start = normalize_known_from(
                                item["knownFromRaw"])
                        except (TypeError, ValueError):
                            raw_start = str(item["knownFromRaw"])
                    else:
                        raw_start = ""
                    try:
                        item["revisionId"] = revision_identity(
                            kind, key[0], key[1], raw_start,
                            item["bodySha256"])
                    except (TypeError, ValueError):
                        item["revisionId"] = "rev-" + item["bodySha256"][:24]
                    item["source"] = "legacy_unknown"
                    item["verified"] = False
                    item["backdated"] = False
        self._records[kind] = records
        self._coverage[kind] = coverage
        self._expired[kind] = expired
        self._meta[kind] = meta

    @staticmethod
    def _first_known_value(record_list, coverage_value):
        """Choose the earliest known-from indicator, preserving legacy blank."""
        candidates = []
        if coverage_value is not None:
            if coverage_value == "":
                return ""
            if optional_timestamp(coverage_value) is not None:
                candidates.append(safe_normalize_known_from(coverage_value))
        for record in record_list:
            raw = record.get("knownFromRaw", "")
            if raw == "":
                return ""
            if optional_timestamp(raw) is not None:
                candidates.append(safe_normalize_known_from(raw))
        if not candidates:
            return None
        return min(candidates, key=_epoch_key)

    def resolve(self, kind, game, subject, as_of):
        as_of_dt = (as_of if isinstance(as_of, datetime)
                    else parse_timestamp(as_of))
        if as_of_dt.tzinfo is None:
            as_of_dt = as_of_dt.replace(tzinfo=timezone.utc)
        as_of_dt = as_of_dt.astimezone(timezone.utc)
        key = (str(game), str(subject))
        records = self._records.get(kind, {}).get(key, [])
        coverage = self._coverage.get(kind, {})
        first_raw = coverage.get(key)
        first_known = self._first_known_value(records, first_raw)
        selected = select_version(records, as_of_dt)
        result = {
            "kind": kind, "game": key[0], "subject": key[1], "key": key,
            "asOf": as_of_dt.isoformat(),
            "firstKnownFrom": first_known,
            "first_known_from": first_known,
            "expiredHistory": list(self._expired.get(kind, {}).get(key, [])),
        }
        if selected is not None:
            start = _record_start(selected)
            stop = _record_until(selected)
            start_text = (safe_normalize_known_from(selected["knownFromRaw"])
                          if selected["knownFromRaw"] else
                          (start.isoformat() if start is not None else ""))
            until_text = stop.isoformat() if stop is not None else None
            result.update({
                "status": STATUS_AVAILABLE,
                "available": True,
                "futureUnknown": False,
                "future_unknown": False,
                "expired": False,
                "missing": False,
                "reason": None,
                "body": selected["body"],
                "bodyBytes": selected["bodyBytes"],
                "date": selected["date"],
                "knownFrom": start_text,
                "knownUntil": until_text,
                "knownFromInstant": start.isoformat() if start else None,
                "knownUntilInstant": stop.isoformat() if stop else None,
                "revisionId": selected["revisionId"],
                "bodySha256": selected["bodySha256"],
                "source": selected.get("source"),
                "verified": bool(selected.get("verified", False)),
                "legacyBlank": bool(selected.get("legacyBlank", False)),
                "backdated": bool(selected.get("backdated", False)),
                "current": bool(selected.get("current")),
                "interval": {"from": start_text, "until": until_text,
                             "fromInclusive": True, "untilExclusive": True},
            })
            provenance = version_provenance({
                **selected, "knownFrom": start_text,
                "knownUntil": until_text})
            result["provenanceStatus"] = provenance["status"]
            result["provenance_status"] = provenance["status"]
            result["provenance"] = provenance
            return result
        status = classify_missing(
            as_of_dt, first_known=(first_known if records or first_raw is not None
                                   else "__absent__"),
            records_present=bool(records))
        if records and status == STATUS_MISSING:
            starts = [record["knownFrom"] for record in records
                      if record["knownFrom"] is not None]
            if not starts or min(starts) > as_of_dt:
                status = STATUS_FUTURE_UNKNOWN
        result.update({
            "status": status,
            "available": False,
            "futureUnknown": status == STATUS_FUTURE_UNKNOWN,
            "future_unknown": status == STATUS_FUTURE_UNKNOWN,
            "expired": status == STATUS_EXPIRED,
            "missing": status in {STATUS_EXPIRED, STATUS_MISSING},
            "reason": (REASON_FIRST_KNOWN_AFTER_CUTOFF if status == STATUS_FUTURE_UNKNOWN
                       else REASON_HISTORICAL_REVISION_EXPIRED if status == STATUS_EXPIRED
                       else REASON_NO_EVIDENCE),
            "body": None, "bodyBytes": None, "date": None,
            "knownFrom": None, "knownUntil": None,
            "knownFromInstant": None, "knownUntilInstant": None,
            "revisionId": None, "bodySha256": None, "source": None,
            "verified": False, "legacyBlank": False, "backdated": False,
            "current": False,
            "interval": None,
        })
        provenance = version_provenance(result)
        result["provenanceStatus"] = provenance["status"]
        result["provenance_status"] = provenance["status"]
        result["provenance"] = provenance
        return result

    def history(self, kind, game, subject):
        key = (str(game), str(subject))
        records = sorted(self._records.get(kind, {}).get(key, []),
                         key=version_rank)
        versions = []
        for record in records:
            start = _record_start(record)
            stop = _record_until(record)
            known_from_text = (safe_normalize_known_from(record["knownFromRaw"])
                               if record["knownFromRaw"] else
                               (start.isoformat() if start else ""))
            known_until_text = stop.isoformat() if stop else None
            entry = {
                "kind": kind, "game": key[0], "subject": key[1],
                "knownFrom": known_from_text,
                "knownUntil": known_until_text,
                "date": record["date"],
                "bodySha256": record["bodySha256"],
                "revisionId": record["revisionId"],
                "source": record.get("source"),
                "verified": bool(record.get("verified", False)),
                "legacyBlank": bool(record.get("legacyBlank", False)),
                "backdated": bool(record.get("backdated", False)),
                "current": bool(record.get("current")),
                "bodyBytes": record["bodyBytes"],
                "body": record["body"],
                "interval": {"from": (start.isoformat() if start else ""),
                             "until": known_until_text,
                             "fromInclusive": True, "untilExclusive": True},
            }
            provenance = version_provenance({
                **record, "knownFrom": known_from_text,
                "knownUntil": known_until_text})
            entry["provenanceStatus"] = provenance["status"]
            entry["provenance_status"] = provenance["status"]
            entry["provenance"] = provenance
            versions.append(entry)
        return versions

    def expired_history(self, kind, game=None, subject=None):
        rows = []
        for key, entries in self._expired.get(kind, {}).items():
            if game is not None and key[0] != str(game):
                continue
            if subject is not None and key[1] != str(subject):
                continue
            for entry in entries:
                rows.append({"kind": kind, "game": key[0], "subject": key[1],
                             **entry})
        return rows

    def coverage(self, kind):
        rows = []
        records_by_key = self._records.get(kind, {})
        coverage = self._coverage.get(kind, {})
        expired = self._expired.get(kind, {})
        for key in sorted(set(records_by_key) | set(coverage)):
            records = records_by_key.get(key, [])
            first = self._first_known_value(records, coverage.get(key))
            rows.append({
                "kind": kind, "game": key[0], "subject": key[1],
                "firstKnownFrom": first, "first_known_from": first,
                "versionCount": len(records),
                "currentVersionCount": sum(1 for r in records if r["current"]),
                "historicalVersionCount": sum(1 for r in records if not r["current"]),
                "legacyBlankCount": sum(1 for r in records if r.get("legacyBlank")),
                "metadataBackfilled": all(
                    r.get("revisionId") and r.get("source") != "legacy_unknown"
                    for r in records),
                "expiredVersionCount": len(expired.get(key, [])),
            })
        return rows

    def report(self):
        report = {"contractVersion": CONTRACT_VERSION,
                  "kinds": {}}
        for kind in self.kinds:
            rows = self.coverage(kind)
            records = self._records.get(kind, {})
            report["kinds"][kind] = {
                "entities": len(rows),
                "versions": sum(len(v) for v in records.values()),
                "currentVersions": sum(
                    1 for rows_ in records.values() for r in rows_ if r["current"]),
                "historicalVersions": sum(
                    1 for rows_ in records.values()
                    for r in rows_ if not r["current"]),
                "legacyBlankVersions": sum(
                    1 for rows_ in records.values() for r in rows_
                    if r.get("legacyBlank")),
                "entitiesWithLegacyBlank": sum(
                    1 for row in rows if row["firstKnownFrom"] == ""),
                "expiredVersions": sum(
                    len(v) for v in self._expired.get(kind, {}).values()),
                "missingCoverage": sum(
                    1 for key in records if key not in self._coverage.get(kind, {})),
            }
        try:
            report["conflicts"] = self.db.execute(
                "SELECT COUNT(*) FROM source_revision_conflicts").fetchone()[0]
            report["rejections"] = self.db.execute(
                "SELECT COUNT(*) FROM source_revision_rejections").fetchone()[0]
            report["expirations"] = self.db.execute(
                "SELECT COUNT(*) FROM source_revision_expirations").fetchone()[0]
        except sqlite3.Error:
            report["conflicts"] = report["rejections"] = report["expirations"] = 0
        return report


def resolve_at(db, kind, game, subject, as_of, *, resolver=None):
    runtime = resolver or RevisionResolver(db, kinds=(kind,))
    return runtime.resolve(kind, game, subject, as_of)


def resolve_observation_predecessor(db, kind, game, subject, observed_at, *,
                                    resolver=None):
    """Resolve the version applicable at one observation instant.

    Returns the shared resolver result plus explicit predecessor aliases and
    provenance classification.  A first historical observation (before any
    version's known-from) returns ``future_unknown``/``missing`` with
    ``predecessorAvailable=False`` and no invented predecessor body.
    """
    observed = canonical_timestamp(observed_at, "observed_at")
    resolved = dict(resolve_at(db, kind, game, subject, observed,
                               resolver=resolver))
    available = bool(resolved.get("available"))
    resolved["observedAt"] = observed
    resolved["observed_at"] = observed
    resolved["predecessorAvailable"] = available
    resolved["predecessor_available"] = available
    resolved["predecessor"] = (resolved.get("body") if available else None)
    resolved["predecessorProvenance"] = resolved.get("provenance")
    resolved["predecessor_provenance"] = resolved.get("provenance")
    return resolved


def revision_history(db, kind, game, subject, *, resolver=None):
    runtime = resolver or RevisionResolver(db, kinds=(kind,))
    return runtime.history(kind, game, subject)


def coverage_report(db):
    return RevisionResolver(db).report()


# ---------------------------------------------------------------------------
# Reader helpers shared with service/scorecard

def appearance_rows_at(db, as_of, *, player=None, players=None, cutoff_date=None):
    """Return resolved current appearance rows at ``as_of``.

    Mirrors the legacy ``_known_player_rows`` interface: optional player filter
    and inclusive calendar date cutoff.  Resolution uses the same validity
    interval rules as :class:`RevisionResolver`.
    """
    as_of_dt = parse_timestamp(as_of)
    cutoff_text = (str(cutoff_date)[:10] if cutoff_date is not None else None)
    records = {}
    player_ids = tuple(dict.fromkeys(str(pid) for pid in players)) if players is not None else ()
    if players is not None and not player_ids:
        return []
    batch_filter = "player IN (" + ",".join("?" for _ in player_ids) + ")" if player_ids else ""
    current_filter = " WHERE " + batch_filter if batch_filter else ""
    try:
        current_rows = db.execute(
            "SELECT game,player,date,body,known_from FROM appearances" + current_filter, player_ids)
    except sqlite3.Error:
        try:
            current_rows = (
                (game, player, day, body, "")
                for game, player, day, body in db.execute(
                    "SELECT game,player,date,body FROM appearances" + current_filter, player_ids))
        except sqlite3.Error:
            current_rows = ()
    for game, pid, day, body, known_from in current_rows:
        if player is not None and str(pid) != str(player):
            continue
        if cutoff_text is not None and str(day)[:10] > cutoff_text:
            continue
        key = (str(game), str(pid))
        records.setdefault(key, []).append({
            "current": True, "game": key[0], "subject": key[1],
            "date": str(day)[:10], "body": body,
            "digest": body_digest(body),
            "knownFrom": optional_timestamp(known_from),
            "knownUntil": None,
            "knownFromRaw": known_from or "",
            "knownUntilRaw": "",
            "legacyBlank": not bool(known_from and str(known_from).strip())})
    query = """SELECT game,player,date,known_from,known_until,body
               FROM appearance_revisions"""
    args = list(player_ids)
    clauses = [batch_filter] if batch_filter else []
    if player is not None:
        clauses.append("player=?")
        args.append(str(player))
    if cutoff_text is not None:
        clauses.append("date<=?")
        args.append(cutoff_text)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    try:
        revision_rows = db.execute(query, args)
    except sqlite3.Error:
        revision_rows = ()
    for game, pid, day, known_from, known_until, body in revision_rows:
        key = (str(game), str(pid))
        records.setdefault(key, []).append({
            "current": False, "game": key[0], "subject": key[1],
            "date": str(day)[:10], "body": body,
            "digest": body_digest(body),
            "knownFrom": optional_timestamp(known_from),
            "knownUntil": optional_timestamp(known_until),
            "knownFromRaw": known_from or "",
            "knownUntilRaw": known_until or "",
            "legacyBlank": not bool(known_from and str(known_from).strip())})
    rows = []
    for key, versions in records.items():
        selected = select_version(versions, as_of_dt)
        if selected is None:
            continue
        try:
            row = unpack(selected["body"])
        except Exception:
            continue
        if isinstance(row, dict):
            row["player"] = str(row.get("player", key[1]))
            row["_known_from"] = (selected["knownFromRaw"]
                                  if selected.get("knownFromRaw") not in (None, "")
                                  else None)
            row["_known_until"] = (selected["knownUntilRaw"]
                                   if selected.get("knownUntilRaw") not in (None, "")
                                   else None)
            row["_revision_id"] = revision_identity(
                APPEARANCE, key[0], key[1], selected.get("knownFromRaw", ""),
                selected.get("digest") or body_digest(selected["body"]))
        rows.append(row)
    return rows


def appearance_coverage_at(db, as_of, *, player=None, cutoff_date=None):
    """Report explicit expired/missing appearance evidence for a reader."""
    as_of_dt = parse_timestamp(as_of)
    cutoff_text = (str(cutoff_date)[:10] if cutoff_date is not None else None)
    resolver = RevisionResolver(db, kinds=(APPEARANCE,))
    expected = {}
    for key, records in resolver._records[APPEARANCE].items():
        if player is not None and key[1] != str(player):
            continue
        eligible_dates = [
            r for r in records
            if cutoff_text is None or str(r.get("date", ""))[:10] <= cutoff_text]
        if not eligible_dates:
            continue
        expected[key] = eligible_dates
    missing = []
    available = 0
    future_unknown = 0
    for key, records in expected.items():
        selected = select_version(records, as_of_dt)
        if selected is not None:
            available += 1
            continue
        first = resolver._first_known_value(
            records, resolver._coverage.get(APPEARANCE, {}).get(key))
        status = classify_missing(as_of_dt, first_known=(
            first if first is not None else "__absent__"), records_present=True)
        if status == STATUS_FUTURE_UNKNOWN:
            future_unknown += 1
        elif status == STATUS_EXPIRED:
            missing.append({
                "game": key[0], "player": key[1],
                "date": records[0].get("date") if records else None,
                "firstKnownFrom": first,
                "first_known_from": first,
                "reason": REASON_HISTORICAL_REVISION_EXPIRED,
                "status": STATUS_EXPIRED,
            })
    missing.sort(key=lambda item: (str(item.get("date") or ""),
                                   str(item.get("game")), str(item.get("player"))))
    return {
        "asOf": as_of_dt.isoformat(),
        "available": available,
        "futureUnknown": future_unknown,
        "future_unknown": future_unknown,
        "expired": bool(missing),
        "expiredCount": len(missing),
        "strictPointInTime": not bool(missing),
        "missingEvidence": missing,
        "missing_evidence": missing,
        "firstKnownIndicators": {
            f"{key[0]}:{key[1]}": resolver._first_known_value(
                records, resolver._coverage.get(APPEARANCE, {}).get(key))
            for key, records in expected.items()},
    }


def record_expired_revisions(db, kind, revisions, *, reason, pruned_at=None):
    """Record expiry audit rows and delete matching sidecar metadata."""
    stamp = pruned_at or _utc_now()
    if not revisions:
        return 0
    meta_rows = {}
    try:
        for game, subject, known_from, digest, source in db.execute(
                """SELECT game,subject,known_from,body_sha256,source
                   FROM source_revision_meta WHERE kind=?""", (str(kind),)):
            meta_rows[(str(game), str(subject),
                       normalize_known_from(known_from))] = (digest, source)
    except sqlite3.Error:
        pass
    audit = []
    delete_meta = []
    for revision in revisions:
        game = str(revision["game"])
        subject = str(revision.get("subject", revision.get(
            "player", revision.get("team"))))
        known_from = normalize_known_from(revision.get("known_from"))
        known_until = normalize_known_from(revision.get("known_until"))
        digest = revision.get("body_sha256") or revision.get("digest")
        source = revision.get("source")
        if digest is None and revision.get("body") is not None:
            digest = body_digest(revision["body"])
        meta_info = meta_rows.get((game, subject, known_from))
        if meta_info:
            if digest is None:
                digest = meta_info[0]
            if source is None:
                source = meta_info[1]
        audit.append((str(kind), game, subject, revision.get("date"),
                      known_from, known_until, digest, source, str(reason),
                      stamp, revision.get("detail")))
        delete_meta.append((str(kind), game, subject, known_from))
    db.executemany(
        """INSERT INTO source_revision_expirations
           (kind,game,subject,date,known_from,known_until,body_sha256,source,
            reason,pruned_at,detail)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""", audit)
    db.executemany(
        """DELETE FROM source_revision_meta
           WHERE kind=? AND game=? AND subject=? AND known_from=?""",
        delete_meta)
    return len(audit)


def publication_conflicts(db):
    try:
        rows = list(db.execute(
            """SELECT league,roster,candidate_issued,existing_issued,
                      existing_sha256,incoming_sha256,resolution,
                      allocated_issued,recorded_at,detail
               FROM publication_conflicts ORDER BY id"""))
    except sqlite3.Error:
        return []
    return [dict(zip((
        "league", "roster", "candidateIssued", "existingIssued",
        "existingSha256", "incomingSha256", "resolution", "allocatedIssued",
        "recordedAt", "detail"), row)) for row in rows]


def record_publication_conflict(db, *, league, roster, candidate_issued,
                                existing_issued, existing_sha256,
                                incoming_sha256, resolution,
                                allocated_issued=None, detail=None,
                                recorded_at=None):
    db.execute(
        """INSERT INTO publication_conflicts
           (league,roster,candidate_issued,existing_issued,existing_sha256,
            incoming_sha256,resolution,allocated_issued,recorded_at,detail)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (str(league), str(roster), str(candidate_issued), str(existing_issued),
         existing_sha256, incoming_sha256, str(resolution),
         allocated_issued, recorded_at or _utc_now(), detail))

# ---------------------------------------------------------------------------
# Refresh transaction and immutable publication identity

class DeferredCommitConnection:
    """Proxy around a sqlite3 connection that suppresses ``commit()``.

    Refresh builds run inside an explicit SAVEPOINT so helper commits (for
    example schedule/archive import commits) cannot publish partial results.
    All reads, writes and transaction statements are delegated unchanged.
    """

    __slots__ = ("_connection",)

    def __init__(self, connection):
        object.__setattr__(self, "_connection", connection)

    def commit(self):
        return None

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_connection"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_connection"), name, value)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def real_connection(self):
        return object.__getattribute__(self, "_connection")


def deferred_commit(db):
    """Return a commit-suppressing view of ``db``."""
    if isinstance(db, DeferredCommitConnection):
        return db
    return DeferredCommitConnection(db)


def _publication_snapshot_rows(db, league=None, roster=None):
    query = "SELECT league,roster,issued,body FROM snapshots"
    clauses = []
    args = []
    if league is not None:
        clauses.append("league=?")
        args.append(str(league))
    if roster is not None:
        clauses.append("roster=?")
        args.append(str(roster))
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    for row_league, row_roster, issued, body in db.execute(query + " ORDER BY issued", args):
        parsed_issued = optional_timestamp(issued)
        try:
            payload = unpack(body)
        except Exception:
            payload = None
        yield {
            "league": str(row_league), "roster": str(row_roster),
            "storedIssued": issued,
            "issued": (parsed_issued.isoformat()
                       if parsed_issued is not None else str(issued)),
            "issuedInstant": parsed_issued,
            "body": body, "payload": payload,
            "bodySha256": publication_digest(payload) if payload is not None
            else hashlib.sha256(bytes(body)).hexdigest(),
            "payloadIssuedAt": (payload.get("issuedAt")
                                if isinstance(payload, dict) else None),
        }


_PUBLICATION_IDENTITY_COLUMNS = (
    "league", "roster", "issued", "bodySha256", "issuedAtCanonical",
    "payloadIssuedAt", "recordedAt", "status", "modelCutoffAt",
    "requestStartedAt", "computedAt", "observedAt", "publishedAt",
    "availabilityBasis", "availabilityVerified", "legacy",
    "sourceObservations",
)


def publication_identity_rows(db, league=None, roster=None):
    rows = []
    try:
        query = """SELECT league,roster,issued,body_sha256,issued_at_canonical,
                          payload_issued_at,recorded_at,status,model_cutoff_at,
                          request_started_at,computed_at,observed_at,
                          published_at,availability_basis,availability_verified,
                          legacy,source_observations
                   FROM publication_identity"""
        clauses = []
        args = []
        if league is not None:
            clauses.append("league=?")
            args.append(str(league))
        if roster is not None:
            clauses.append("roster=?")
            args.append(str(roster))
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        for row in db.execute(query + " ORDER BY league,roster,issued", args):
            item = dict(zip(_PUBLICATION_IDENTITY_COLUMNS, row))
            item["availabilityVerified"] = bool(item.get("availabilityVerified"))
            item["legacy"] = bool(item.get("legacy"))
            try:
                item["sourceObservations"] = (
                    json.loads(item["sourceObservations"])
                    if item.get("sourceObservations") else None)
            except (TypeError, ValueError):
                pass
            rows.append(item)
    except sqlite3.Error:
        pass
    return rows


def _canonical_field(value):
    parsed = optional_timestamp(value)
    return parsed.isoformat() if parsed is not None else None


def normalize_publication_metadata(raw, *, issued=None, default_basis=None,
                                   source="snapshot_publication"):
    """Normalize embedded/synthetic publication metadata into one contract.

    A durable record requires a parseable ``publishedAt`` and is explicitly
    verified; anything else degrades to the legacy issued-time fallback with
    conservative provenance instead of silently promoting unknown rows.
    """
    issued_dt = optional_timestamp(issued)
    issued_iso = issued_dt.isoformat() if issued_dt is not None else None
    raw = raw if isinstance(raw, dict) else {}
    model_cutoff = _canonical_field(
        raw.get("modelCutoffAt") or raw.get("issuedAt") or issued_iso)
    published_raw = raw.get("publishedAt") or raw.get("firstPublishedAt")
    published_dt = optional_timestamp(published_raw)
    basis = str(raw.get("availabilityBasis") or default_basis or
                AVAILABILITY_LEGACY_FALLBACK)
    declared_verified = raw.get("availabilityVerified")
    declared_legacy = bool(raw.get("legacy"))
    durable = bool(
        published_dt is not None and not declared_legacy
        and (basis == AVAILABILITY_DURABLE
             or declared_verified is True
             or (basis not in {AVAILABILITY_LEGACY_MIGRATION,
                               AVAILABILITY_LEGACY_FALLBACK,
                               AVAILABILITY_LEGACY_DIRECT,
                               AVAILABILITY_LEGACY_RECORD}
                 and declared_verified is not False)))
    if durable:
        verified = True
        legacy = False
        effective_basis = basis or AVAILABILITY_DURABLE
        available_dt = published_dt
        published_iso = published_dt.isoformat()
    else:
        verified = False
        legacy = True
        effective_basis = (
            AVAILABILITY_DURABLE_INVALID
            if basis == AVAILABILITY_DURABLE and published_raw not in (None, "")
            else basis)
        available_dt = optional_timestamp(model_cutoff or issued_iso)
        published_iso = None
    return {
        "contractVersion": PUBLICATION_AVAILABILITY_VERSION,
        "modelCutoffAt": model_cutoff,
        "requestStartedAt": _canonical_field(raw.get("requestStartedAt")),
        "computedAt": _canonical_field(raw.get("computedAt")),
        "observedAt": _canonical_field(raw.get("observedAt")),
        "publishedAt": published_iso,
        "firstPublishedAt": published_iso,
        "availableAt": (available_dt.isoformat()
                        if available_dt is not None else None),
        "availabilityBasis": effective_basis,
        "availabilityVerified": verified,
        "legacy": legacy,
        "strictProspectiveEligible": bool(verified and published_iso),
        "source": str(raw.get("source") or source),
        "status": str(raw.get("status") or
                      ("published" if verified else "legacy_availability_unverified")),
        "recordedAt": _canonical_field(raw.get("recordedAt")),
        "sourceObservations": raw.get("sourceObservations"),
        "declaredPublishedAt": (str(published_raw)
                                if published_raw not in (None, "") else None),
    }


def legacy_availability_metadata(issued=None, *, basis=AVAILABILITY_LEGACY_FALLBACK,
                                 source="legacy_snapshot_row"):
    issued_iso = _canonical_field(issued)
    issued_dt = optional_timestamp(issued_iso)
    return {
        "contractVersion": PUBLICATION_AVAILABILITY_VERSION,
        "modelCutoffAt": issued_iso,
        "requestStartedAt": None,
        "computedAt": None,
        "observedAt": None,
        "publishedAt": None,
        "firstPublishedAt": None,
        "availableAt": issued_dt.isoformat() if issued_dt is not None else None,
        "availabilityBasis": basis,
        "availabilityVerified": False,
        "legacy": True,
        "strictProspectiveEligible": False,
        "source": source,
        "status": "legacy_availability_unverified",
        "recordedAt": None,
        "sourceObservations": None,
        "declaredPublishedAt": None,
    }


def _availability_from_identity_row(row, *, issued_raw=None):
    issued = (row.get("issuedAtCanonical") or row.get("issued")
              or issued_raw)
    raw = {
        "modelCutoffAt": row.get("modelCutoffAt") or issued,
        "requestStartedAt": row.get("requestStartedAt"),
        "computedAt": row.get("computedAt"),
        "observedAt": row.get("observedAt"),
        "publishedAt": row.get("publishedAt"),
        "availabilityBasis": row.get("availabilityBasis"),
        "availabilityVerified": bool(row.get("availabilityVerified")),
        "legacy": bool(row.get("legacy")),
        "status": row.get("status"),
        "recordedAt": row.get("recordedAt"),
        "sourceObservations": row.get("sourceObservations"),
        "source": "publication_identity",
    }
    # Only durable rows written by the refresh publication transaction are
    # verified; migrated/legacy identity rows without a durable publication
    # stamp remain unverified issued-time fallbacks.
    if not row.get("publishedAt"):
        raw["availabilityBasis"] = (
            row.get("availabilityBasis")
            if row.get("availabilityBasis") not in (None, "", AVAILABILITY_DURABLE)
            else AVAILABILITY_LEGACY_FALLBACK)
        raw["availabilityVerified"] = False
        raw["legacy"] = True
        raw["source"] = "publication_identity_legacy"
    return normalize_publication_metadata(
        raw, issued=issued, default_basis=AVAILABILITY_LEGACY_FALLBACK,
        source="publication_identity")


class SnapshotAvailabilityIndex:
    """Resolved publication availability for stored snapshots."""

    def __init__(self, rows):
        self.rows = list(rows or ())
        self.by_exact = {}
        self.by_canonical = {}
        for row in self.rows:
            key = (str(row.get("league")), str(row.get("roster")),
                   str(row.get("issued")))
            self.by_exact[key] = row
            canonical = _canonical_field(
                row.get("issuedAtCanonical") or row.get("issued"))
            if canonical:
                self.by_canonical.setdefault(
                    (str(row.get("league")), str(row.get("roster")),
                     canonical), []).append(row)

    def identity_row(self, league, roster, issued):
        key = (str(league), str(roster), str(issued))
        if key in self.by_exact:
            return self.by_exact[key]
        canonical = _canonical_field(issued)
        if canonical:
            rows = self.by_canonical.get(
                (str(league), str(roster), canonical)) or []
            if len(rows) == 1:
                return rows[0]
            if rows:
                # Multiple legacy spellings at one instant: prefer the row
                # with the earliest still-unverified identity deterministically.
                return sorted(rows, key=lambda item: str(item.get("issued")))[0]
        return None

    def resolve(self, league, roster, issued, payload=None):
        row = self.identity_row(league, roster, issued)
        if row is not None:
            return _availability_from_identity_row(row, issued_raw=issued)
        if isinstance(payload, dict) and isinstance(payload.get("publication"), dict):
            return normalize_publication_metadata(
                payload["publication"], issued=issued,
                default_basis=AVAILABILITY_LEGACY_FALLBACK,
                source="snapshot_payload_publication")
        payload_issued = (payload.get("issuedAt")
                          if isinstance(payload, dict) else None)
        return legacy_availability_metadata(
            issued=issued or payload_issued,
            basis=AVAILABILITY_LEGACY_FALLBACK,
            source="snapshot_row_without_publication_identity")


def snapshot_availability_index(db, *, league=None, roster=None):
    return SnapshotAvailabilityIndex(
        publication_identity_rows(db, league=league, roster=roster))


def snapshot_available_at(availability, at):
    """Return ``(eligible, reason)`` for snapshot publication at an instant."""
    if not isinstance(availability, dict):
        return False, "SNAPSHOT_AVAILABILITY_UNKNOWN"
    target = at if isinstance(at, datetime) else optional_timestamp(at)
    if target is None:
        return False, "SNAPSHOT_AVAILABILITY_UNKNOWN"
    if target.tzinfo is None:
        target = target.replace(tzinfo=timezone.utc)
    target = target.astimezone(timezone.utc)
    model_dt = optional_timestamp(availability.get("modelCutoffAt"))
    if model_dt is not None and model_dt > target:
        return False, "SNAPSHOT_AFTER_ORIGIN"
    available_dt = optional_timestamp(availability.get("availableAt"))
    if available_dt is None:
        return False, "SNAPSHOT_AVAILABILITY_UNKNOWN"
    if available_dt > target:
        if availability.get("availabilityVerified"):
            return False, "SNAPSHOT_NOT_YET_PUBLISHED_AT_ORIGIN"
        return False, "SNAPSHOT_AFTER_ORIGIN"
    return True, None


def existing_publication(db, league, roster, issued):
    """Find a snapshot for ``(league, roster)`` at the same canonical instant."""
    target = parse_timestamp(issued)
    for entry in _publication_snapshot_rows(db, league=league, roster=roster):
        instant = entry["issuedInstant"]
        if instant is not None and instant == target:
            return entry
    return None


def latest_publication_instant(db):
    instants = []
    for (issued,) in db.execute("SELECT issued FROM snapshots"):
        parsed = optional_timestamp(issued)
        if parsed is not None:
            instants.append(parsed)
    try:
        for (issued,) in db.execute(
                "SELECT issued_at_canonical FROM publication_identity"):
            parsed = optional_timestamp(issued)
            if parsed is not None:
                instants.append(parsed)
    except sqlite3.Error:
        pass
    return max(instants) if instants else None


def allocate_publication_issued(db, league, roster, candidate_issued):
    """Return a free microsecond issue timestamp after candidate/existing."""
    candidate = parse_timestamp(candidate_issued)
    latest = latest_publication_instant(db)
    base = candidate if latest is None else max(candidate, latest)
    occupied = set()
    for (issued,) in db.execute("SELECT issued FROM snapshots"):
        parsed = optional_timestamp(issued)
        if parsed is not None:
            occupied.add(parsed)
    try:
        for (issued,) in db.execute(
                "SELECT issued_at_canonical FROM publication_identity"):
            parsed = optional_timestamp(issued)
            if parsed is not None:
                occupied.add(parsed)
    except sqlite3.Error:
        pass
    allocated = base + timedelta(microseconds=1)
    while allocated in occupied:
        allocated += timedelta(microseconds=1)
    return allocated.isoformat()


def record_publication_identity(db, *, league, roster, issued, payload=None,
                                body_sha256=None, payload_issued_at=None,
                                recorded_at=None, status="published",
                                model_cutoff_at=None, request_started_at=None,
                                computed_at=None, observed_at=None,
                                published_at=None, availability_basis=None,
                                availability_verified=None,
                                source_observations=None, legacy=None):
    canonical_issued = canonical_timestamp(issued, "issued")
    if body_sha256 is None:
        if payload is None:
            raise ValueError("publication identity needs a payload or digest")
        body_sha256 = publication_digest(payload)
    if payload_issued_at is None and isinstance(payload, dict):
        payload_issued_at = payload.get("issuedAt")
    stamp = recorded_at or _utc_now()
    # Direct calls without an explicit durable publication timestamp are not
    # auto-promoted to proven saved evidence; they keep the legacy fallback.
    durable_requested = bool(
        published_at is not None
        and (availability_verified is True
             or (availability_verified is None
                 and (availability_basis in (None, AVAILABILITY_DURABLE)))))
    if durable_requested:
        published_canonical = canonical_timestamp(published_at, "published_at")
        basis = str(availability_basis or AVAILABILITY_DURABLE)
        verified = 1
        legacy_flag = 0 if legacy is None else int(bool(legacy))
    else:
        published_canonical = None
        basis = str(availability_basis or AVAILABILITY_LEGACY_DIRECT)
        verified = 0
        legacy_flag = 1 if legacy is None else int(bool(legacy))
    model_cutoff = _canonical_field(
        model_cutoff_at or payload_issued_at or canonical_issued)
    request_started = _canonical_field(request_started_at)
    computed = _canonical_field(computed_at)
    observed = _canonical_field(observed_at)
    observations_text = (
        json.dumps(source_observations, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":"), default=str)
        if source_observations is not None else None)
    db.execute(
        """INSERT OR IGNORE INTO publication_identity
           (league,roster,issued,body_sha256,issued_at_canonical,
            payload_issued_at,recorded_at,status,model_cutoff_at,
            request_started_at,computed_at,observed_at,published_at,
            availability_basis,availability_verified,legacy,
            source_observations)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (str(league), str(roster), canonical_issued, body_sha256,
         canonical_issued, payload_issued_at, stamp, str(status),
         model_cutoff, request_started, computed, observed, published_canonical,
         basis, verified, legacy_flag, observations_text))
    row = db.execute(
        """SELECT body_sha256,issued_at_canonical,payload_issued_at,status,
                  model_cutoff_at,request_started_at,computed_at,observed_at,
                  published_at,availability_basis,availability_verified,legacy
           FROM publication_identity
           WHERE league=? AND roster=? AND issued=?""",
        (str(league), str(roster), canonical_issued)).fetchone()
    if row is not None and row[0] != body_sha256:
        raise PublicationConflictError(
            f"publication identity for {league}/{roster} at {canonical_issued} "
            "already represents a different payload")
    return {
        "league": str(league), "roster": str(roster),
        "issued": canonical_issued, "bodySha256": body_sha256,
        "issuedAtCanonical": row[1] if row else canonical_issued,
        "payloadIssuedAt": row[2] if row else payload_issued_at,
        "status": row[3] if row else str(status),
        "modelCutoffAt": row[4] if row else model_cutoff,
        "requestStartedAt": row[5] if row else request_started,
        "computedAt": row[6] if row else computed,
        "observedAt": row[7] if row else observed,
        "publishedAt": row[8] if row else published_canonical,
        "availabilityBasis": row[9] if row else basis,
        "availabilityVerified": bool(row[10]) if row else bool(verified),
        "legacy": bool(row[11]) if row else bool(legacy_flag),
    }


def publication_identity_for(db, league, roster, issued):
    """Return the sidecar identity row for one snapshot, if present."""
    return snapshot_availability_index(
        db, league=league, roster=roster).identity_row(league, roster, issued)
