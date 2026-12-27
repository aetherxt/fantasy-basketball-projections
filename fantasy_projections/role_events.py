"""Durable observation-time revisions for documented role/restriction inputs.

The legacy ``role_events`` table remains readable and retains its original
five-column shape for backwards compatibility (older callers/tests write it
directly).  New writes also populate the append-only
``role_event_versions`` store with half-open availability intervals,
documented-claim versus actual-observation timestamps, source provenance and
explicit conflict/rejection audit rows.  One shared as-of resolver is used by
``EvidenceIndex``, player history, form replay, schedule membership and
calibration inputs.

Contract highlights
-------------------
* A documented event keeps its player/type/effective date, claimed publication
  time (``knownFrom`` in the body) and end date.  Actual import/observation
  time (``observed_at``/``recorded_at``) and the effective availability start
  (``known_from``) are stored separately.
* Availability intervals are half-open UTC ``[known_from, known_until)``.
  Legacy rows with a valid claimed ``knownFrom`` stay visible from that time
  as explicitly unverified documented claims; rows with a missing or
  unparseable time are preserved but never become authoritative and are
  excluded from timed resolution with a diagnostic.
* Exact same observation/content retries are idempotent.  Same-time differing
  content is rejected with :class:`RoleEventConflictError` and recorded in
  ``role_event_conflicts``.  A later genuine correction appends a new version
  whose availability starts at its actual observation/recording time, leaving
  the earlier version body and interval intact for earlier origins.
* A verified backdated observation (``verified_backdated=True`` or an explicit
  verified source name) may populate an earlier interval following the existing
  B01 provenance semantics.  An ordinary user-supplied ``knownFrom`` alone
  never establishes a verified/authoritative historical observation.
* The migration is conservative and idempotent: it copies existing
  ``role_events`` rows into the sidecar as legacy versions without modifying
  or deleting the original rows/notes.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

from . import revision_store

CONTRACT_VERSION = "c17-role-event-revisions-1"
ROLE_EVENT_STORE_VERSION = 1
ROLE_EVENT_MIGRATION = "c17_role_event_revisions_v1"

ROLE_EVENT_TYPES = frozenset({
    "starter", "bench", "minutes_cap", "minutes_restriction", "trade",
    "coach_change", "teammate_absence", "teammate_return",
})
RESTRICTION_TYPES = ("minutes_cap", "minutes_restriction")
VERIFIED_SOURCE_NAMES = frozenset({
    "verified_backdated", "verified_source_vintage",
    "verified_backdated_source", "verified_publication",
})

PROVENANCE_VERIFIED_PUBLICATION = "verified_publication"
PROVENANCE_RECORDED_OBSERVATION = "recorded_observation"
PROVENANCE_DOCUMENTED_CLAIM = "documented_claim_unverified"
PROVENANCE_LEGACY_UNCERTAIN = "legacy_unverified_claim"
PROVENANCE_LEGACY_UNKNOWN_TIME = "legacy_unknown_time"
PROVENANCE_DERIVED = "derived_conservative_bound"
PROVENANCE_LEGACY_DATE_ONLY = "legacy_unverified_date_only_claim"

EVIDENCE_QUALITY_BY_PROVENANCE = {
    PROVENANCE_VERIFIED_PUBLICATION: "verified_publication",
    PROVENANCE_RECORDED_OBSERVATION: "recorded_observation",
    PROVENANCE_DOCUMENTED_CLAIM: "documented_claim_unverified",
    PROVENANCE_LEGACY_UNCERTAIN: "documented_claim_unverified",
    PROVENANCE_LEGACY_UNKNOWN_TIME: "unknown",
    PROVENANCE_DERIVED: "derived_conservative_bound",
    PROVENANCE_LEGACY_DATE_ONLY: "date_level_approximation",
}

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS role_event_versions (
        player TEXT NOT NULL,
        effective_date TEXT NOT NULL,
        event_type TEXT NOT NULL,
        claimed_known_from TEXT NOT NULL,
        known_from TEXT NOT NULL,
        known_until TEXT,
        observed_at TEXT NOT NULL,
        recorded_at TEXT NOT NULL,
        source TEXT,
        verified INTEGER NOT NULL DEFAULT 0,
        legacy INTEGER NOT NULL DEFAULT 0,
        legacy_blank INTEGER NOT NULL DEFAULT 0,
        provenance TEXT NOT NULL,
        availability_basis TEXT NOT NULL,
        body_sha256 TEXT NOT NULL,
        revision_id TEXT NOT NULL,
        body BLOB NOT NULL,
        PRIMARY KEY(player, effective_date, event_type, claimed_known_from,
                    known_from)
      ) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS role_event_versions_player_time
        ON role_event_versions(player, known_from, known_until)""",
    """CREATE INDEX IF NOT EXISTS role_event_versions_time
        ON role_event_versions(known_from, known_until)""",
    """CREATE TABLE IF NOT EXISTS role_event_conflicts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        player TEXT NOT NULL,
        effective_date TEXT NOT NULL,
        event_type TEXT NOT NULL,
        claimed_known_from TEXT NOT NULL,
        known_from TEXT NOT NULL,
        existing_sha256 TEXT,
        incoming_sha256 TEXT,
        existing_body BLOB,
        incoming_body BLOB,
        existing_source TEXT,
        incoming_source TEXT,
        resolution TEXT NOT NULL,
        detail TEXT,
        recorded_at TEXT NOT NULL
      )""",
    """CREATE INDEX IF NOT EXISTS role_event_conflicts_entity
        ON role_event_conflicts(player, effective_date, event_type,
                                claimed_known_from, known_from)""",
    """CREATE TABLE IF NOT EXISTS role_event_rejections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        player TEXT NOT NULL,
        effective_date TEXT NOT NULL,
        event_type TEXT NOT NULL,
        claimed_known_from TEXT NOT NULL,
        known_from TEXT NOT NULL,
        current_known_from TEXT,
        incoming_sha256 TEXT,
        incoming_body BLOB,
        source TEXT,
        reason TEXT NOT NULL,
        detail TEXT,
        recorded_at TEXT NOT NULL
      )""",
    """CREATE INDEX IF NOT EXISTS role_event_rejections_entity
        ON role_event_rejections(player, effective_date, event_type,
                                 claimed_known_from, known_from)""",
    """CREATE TABLE IF NOT EXISTS role_event_migrations (
        version INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        applied_at TEXT NOT NULL,
        details TEXT
      )""",
)

_ROLE_EVENT_COLUMNS = (
    "player", "effective_date", "event_type", "claimed_known_from",
    "known_from", "known_until", "observed_at", "recorded_at", "source",
    "verified", "legacy", "legacy_blank", "provenance",
    "availability_basis", "body_sha256", "revision_id", "body",
)


class RoleEventError(ValueError):
    """Base class for explicit role-event revision rejections."""


class RoleEventConflictError(RoleEventError):
    """Two differing event bodies claim the same identity and availability time."""

    def __init__(self, message, *, player=None, effective_date=None,
                 event_type=None, claimed_known_from=None, known_from=None,
                 existing_sha256=None, incoming_sha256=None,
                 existing_body=None, incoming_body=None, existing_source=None,
                 incoming_source=None,
                 resolution="rejected_same_timestamp_conflict", detail=None):
        super().__init__(message)
        self.player = player
        self.effective_date = effective_date
        self.event_type = event_type
        self.claimed_known_from = claimed_known_from
        self.known_from = known_from
        self.existing_sha256 = existing_sha256
        self.incoming_sha256 = incoming_sha256
        self.existing_body = existing_body
        self.incoming_body = incoming_body
        self.existing_source = existing_source
        self.incoming_source = incoming_source
        self.resolution = resolution
        self.detail = detail


class RoleEventBackdatedError(RoleEventError):
    """An unverified observation is older than the entity's current version."""

    def __init__(self, message, *, player=None, effective_date=None,
                 event_type=None, claimed_known_from=None, known_from=None,
                 current_known_from=None, incoming_sha256=None,
                 incoming_body=None, source=None,
                 reason="unverified_backdated_role_event", detail=None):
        super().__init__(message)
        self.player = player
        self.effective_date = effective_date
        self.event_type = event_type
        self.claimed_known_from = claimed_known_from
        self.known_from = known_from
        self.current_known_from = current_known_from
        self.incoming_sha256 = incoming_sha256
        self.incoming_body = incoming_body
        self.source = source
        self.reason = reason
        self.detail = detail


def pack(value):
    return revision_store.pack(value)


def unpack(value):
    return revision_store.unpack(value)


def _utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_timestamp(value):
    return revision_store.parse_timestamp(value)


def optional_timestamp(value):
    try:
        if value is None or not str(value).strip():
            return None
        return parse_timestamp(value)
    except (TypeError, ValueError):
        return None


def _canonical_optional(value):
    parsed = optional_timestamp(value)
    return parsed.isoformat() if parsed is not None else None


def _epoch_key(value):
    if value is None or value == "":
        return float("-inf")
    parsed = value if isinstance(value, datetime) else parse_timestamp(value)
    return parsed.timestamp()


def _canonical_claimed(value):
    """Canonicalize a claimed known-from for identity, or preserve raw text."""
    parsed = optional_timestamp(value)
    if parsed is not None:
        return parsed.isoformat()
    return "" if value is None else str(value).strip()


def _canonical_claim_if_valid(value):
    parsed = optional_timestamp(value)
    return parsed.isoformat() if parsed is not None else None


def _date_only(value):
    if value is None:
        return False
    text = str(value).strip()
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        try:
            date.fromisoformat(text)
            return True
        except ValueError:
            return False
    return False


def _parse_event_date(value, label):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        raise ValueError(f"{label} must be an ISO date")
    if len(text) == 10:
        return date.fromisoformat(text)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed.date()
    except ValueError:
        raise ValueError(f"{label} must be an ISO date") from None


def _validate_known_from(known_from):
    if known_from is None or not str(known_from).strip():
        raise ValueError("knownFrom needs an explicit timezone")
    text = str(known_from).strip()
    if len(text) <= 10:
        raise ValueError("knownFrom needs an explicit timezone")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("knownFrom must be an ISO timestamp") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("knownFrom needs an explicit timezone")
    return parsed.astimezone(timezone.utc)


def _body_digest(body):
    return revision_store.body_digest(body)


def _revision_identity(player, effective_date, event_type, claimed_known_from,
                       known_from, observed_at, digest):
    material = "|".join((
        CONTRACT_VERSION, str(player), str(effective_date), str(event_type),
        str(claimed_known_from or ""), str(known_from or ""),
        str(observed_at or ""), str(digest)))
    return "role-rev-" + hashlib.sha256(material.encode()).hexdigest()[:24]


def _canonical_json_sha256(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# Schema and conservative migration

def ensure_schema(db):
    for statement in _SCHEMA:
        db.execute(statement)


def _legacy_row_fields(player, effective_date, event_type, known_from, raw_body):
    try:
        payload = unpack(raw_body)
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    player_text = str(player if player not in (None, "") else
                      payload.get("player") or "")
    effective = (str(effective_date)[:10] if effective_date not in (None, "")
                 else str(payload.get("effectiveDate")
                          or payload.get("effective_date") or "")[:10])
    event_name = str(event_type if event_type not in (None, "") else
                     payload.get("type") or payload.get("event_type") or "")
    claimed_raw = (known_from if known_from not in (None, "")
                   else payload.get("knownFrom") or payload.get("known_from"))
    claimed_text = "" if claimed_raw is None else str(claimed_raw).strip()
    claimed_canonical = _canonical_claim_if_valid(claimed_text)
    digest = _body_digest(raw_body)
    source = payload.get("source") or "documented_role_event"
    if claimed_canonical is None:
        return {
            "player": player_text,
            "effective_date": effective,
            "event_type": event_name,
            "claimed_known_from": claimed_text,
            "known_from": "",
            "known_until": None,
            "observed_at": "",
            "recorded_at": "",
            "source": source,
            "verified": 0,
            "legacy": 1,
            "legacy_blank": 1,
            "provenance": PROVENANCE_LEGACY_UNKNOWN_TIME,
            "availability_basis": "legacy_missing_or_unparseable_time",
            "body_sha256": digest,
            "revision_id": _revision_identity(
                player_text, effective, event_name, claimed_text, "", "",
                digest),
            "body": raw_body,
        }
    if _date_only(claimed_text):
        provenance = PROVENANCE_LEGACY_DATE_ONLY
        basis = "legacy_date_only_publication_approximation"
    else:
        provenance = PROVENANCE_LEGACY_UNCERTAIN
        basis = "legacy_claimed_publication_unverified"
    return {
        "player": player_text,
        "effective_date": effective,
        "event_type": event_name,
        "claimed_known_from": claimed_canonical,
        "known_from": claimed_canonical,
        "known_until": None,
        "observed_at": "",
        "recorded_at": "",
        "source": source,
        "verified": 0,
        "legacy": 1,
        "legacy_blank": 0,
        "provenance": provenance,
        "availability_basis": basis,
        "body_sha256": digest,
        "revision_id": _revision_identity(
            player_text, effective, event_name, claimed_canonical,
            claimed_canonical, "", digest),
        "body": raw_body,
    }


def _insert_version_row(db, record):
    cursor = db.execute(
        """INSERT OR IGNORE INTO role_event_versions
           (player,effective_date,event_type,claimed_known_from,known_from,
            known_until,observed_at,recorded_at,source,verified,legacy,
            legacy_blank,provenance,availability_basis,body_sha256,
            revision_id,body)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        tuple(record.get(column) for column in _ROLE_EVENT_COLUMNS))
    return cursor.rowcount > 0


def _documented_keys(db):
    return list(db.execute(
        """SELECT DISTINCT player,effective_date,event_type,claimed_known_from
           FROM role_event_versions"""))


def _recompute_intervals(db, player, effective_date, event_type,
                         claimed_known_from):
    rows = list(db.execute(
        """SELECT known_from, provenance
           FROM role_event_versions
           WHERE player=? AND effective_date=? AND event_type=?
             AND claimed_known_from=?
           ORDER BY known_from""",
        (str(player), str(effective_date), str(event_type),
         str(claimed_known_from))))
    valid = sorted((row[0] for row in rows if row[0]),
                   key=_epoch_key)
    for index, start in enumerate(valid):
        until = valid[index + 1] if index + 1 < len(valid) else None
        db.execute(
            """UPDATE role_event_versions SET known_until=?
               WHERE player=? AND effective_date=? AND event_type=?
                 AND claimed_known_from=? AND known_from=?""",
            (until, str(player), str(effective_date), str(event_type),
             str(claimed_known_from), start))
    # Unknown-time legacy rows keep no interval (they are diagnosed, not
    # applied at timed cutoffs).
    db.execute(
        """UPDATE role_event_versions SET known_until=NULL
           WHERE player=? AND effective_date=? AND event_type=?
             AND claimed_known_from=? AND known_from=''""",
        (str(player), str(effective_date), str(event_type),
         str(claimed_known_from)))


def _sync_legacy_rows(db):
    """Copy unmirrored legacy rows into the revision sidecar idempotently."""
    inserted = 0
    affected = set()
    try:
        rows = list(db.execute(
            """SELECT player,effective_date,event_type,known_from,body
               FROM role_events"""))
    except sqlite3.Error:
        rows = []
    sidecar_bodies = defaultdict(set)
    try:
        for player, day, event_name, claimed, body_sha in db.execute(
                """SELECT player,effective_date,event_type,claimed_known_from,
                          body_sha256 FROM role_event_versions"""):
            sidecar_bodies[(str(player), str(day), str(event_name),
                            str(claimed))].add(str(body_sha))
    except sqlite3.Error:
        pass
    for player, effective_date, event_type, known_from, raw_body in rows:
        record = _legacy_row_fields(
            player, effective_date, event_type, known_from, raw_body)
        doc_key = (record["player"], record["effective_date"],
                   record["event_type"], record["claimed_known_from"])
        if record["body_sha256"] in sidecar_bodies.get(doc_key, set()):
            continue
        if _insert_version_row(db, record):
            inserted += 1
            affected.add((record["player"], record["effective_date"],
                          record["event_type"],
                          record["claimed_known_from"]))
            sidecar_bodies[doc_key].add(record["body_sha256"])
    for key in sorted(affected):
        _recompute_intervals(db, *key)
    return {"legacyRowsScanned": len(rows), "legacyRowsImported": inserted,
            "legacyRowsAlreadyMirrored": len(rows) - inserted}


def migrate(db, *, applied_at=None):
    """Create revision sidecars and conservatively mirror legacy rows."""
    ensure_schema(db)
    stamp = applied_at or _utc_now()
    details = _sync_legacy_rows(db)
    existing = db.execute(
        "SELECT version,applied_at FROM role_event_migrations WHERE version=?",
        (ROLE_EVENT_STORE_VERSION,)).fetchone()
    applied = existing is None
    if applied:
        db.execute(
            """INSERT OR REPLACE INTO role_event_migrations
               (version,name,applied_at,details) VALUES (?,?,?,?)""",
            (ROLE_EVENT_STORE_VERSION, ROLE_EVENT_MIGRATION, stamp,
             json.dumps(details, sort_keys=True, separators=(",", ":"))))
    return {"version": ROLE_EVENT_STORE_VERSION,
            "name": ROLE_EVENT_MIGRATION, "applied": applied,
            "appliedAt": stamp if applied else existing[1],
            **details}


def migration_status(db):
    try:
        rows = list(db.execute(
            """SELECT version,name,applied_at,details
               FROM role_event_migrations ORDER BY version"""))
    except sqlite3.Error:
        rows = []
    return {
        "currentVersion": ROLE_EVENT_STORE_VERSION,
        "contractVersion": CONTRACT_VERSION,
        "applied": [
            {"version": row[0], "name": row[1], "appliedAt": row[2],
             "details": (json.loads(row[3]) if row[3] else None)}
            for row in rows],
    }


def revision_history(db, *, player=None, effective_date=None, event_type=None):
    """Return all stored append-only versions, newest availability last."""
    clauses = []
    args = []
    for column, value in (("player", player),
                          ("effective_date", effective_date),
                          ("event_type", event_type)):
        if value is not None:
            clauses.append(f"{column}=?")
            args.append(str(value))
    query = ("SELECT " + ",".join(_ROLE_EVENT_COLUMNS) +
             " FROM role_event_versions")
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY player,effective_date,event_type,claimed_known_from,known_from"
    output = []
    for values in db.execute(query, args):
        record = dict(zip(_ROLE_EVENT_COLUMNS, values))
        try:
            body = unpack(record["body"])
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        output.append({
            **body,
            "claimedKnownFrom": record["claimed_known_from"] or None,
            "availableFrom": record["known_from"] or None,
            "availableUntil": record["known_until"],
            "knownUntil": record["known_until"],
            "observedAt": record["observed_at"] or None,
            "recordedAt": record["recorded_at"] or None,
            "revisionId": record["revision_id"],
            "bodySha256": record["body_sha256"],
            "source": record["source"],
            "verified": bool(record["verified"]),
            "legacy": bool(record["legacy"]),
            "legacyBlank": bool(record["legacy_blank"]),
            "provenanceStatus": record["provenance"],
            "evidenceQuality": EVIDENCE_QUALITY_BY_PROVENANCE.get(
                record["provenance"], "unknown"),
            "availabilityBasis": record["availability_basis"],
        })
    return output


# ---------------------------------------------------------------------------
# Shared resolver

def _record_from_version_row(values):
    record = dict(zip(_ROLE_EVENT_COLUMNS, values))
    try:
        body = unpack(record["body"])
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    raw_source = record.get("source") or body.get("source")
    record.update({
        "body": body,
        "bodyBytes": record.get("body"),
        "source": raw_source,
        "digest": record["body_sha256"],
    })
    return record


def _hydrate_legacy_record(record):
    """Convert a migration/legacy record's raw body bytes into resolver shape."""
    raw = record.get("body")
    if isinstance(raw, (bytes, bytearray, memoryview)):
        try:
            payload = unpack(bytes(raw))
        except Exception:
            payload = {}
        record = dict(record)
        record["bodyBytes"] = bytes(raw)
        record["body"] = payload if isinstance(payload, dict) else {}
    elif isinstance(record.get("body"), dict):
        record = dict(record)
        record.setdefault("bodyBytes", record.get("body"))
    else:
        record = dict(record)
        record["bodyBytes"] = b""
        record["body"] = {}
    record.setdefault("digest", record.get("body_sha256"))
    return record


def load_version_rows(db):
    """Load sidecar versions plus unmirrored legacy rows for in-memory reuse."""
    records = []
    try:
        rows = list(db.execute(
            "SELECT " + ",".join(_ROLE_EVENT_COLUMNS) +
            " FROM role_event_versions"))
    except sqlite3.Error:
        rows = []
    sidecar_keys = set()
    sidecar_bodies = defaultdict(set)
    for values in rows:
        record = _record_from_version_row(values)
        sidecar_keys.add((
            record["player"], record["effective_date"], record["event_type"],
            record["claimed_known_from"], record["known_from"]))
        sidecar_bodies[(
            record["player"], record["effective_date"], record["event_type"],
            record["claimed_known_from"])].add(record["body_sha256"])
        records.append(record)
    try:
        legacy_rows = list(db.execute(
            """SELECT player,effective_date,event_type,known_from,body
               FROM role_events"""))
    except sqlite3.Error:
        legacy_rows = []
    for player, effective_date, event_type, known_from, raw_body in legacy_rows:
        record = _hydrate_legacy_record(_legacy_row_fields(
            player, effective_date, event_type, known_from, raw_body))
        doc_key = (record["player"], record["effective_date"],
                   record["event_type"], record["claimed_known_from"])
        if record["body_sha256"] in sidecar_bodies.get(doc_key, set()):
            # Mirrored legacy projection of a sidecar version; do not double
            # count it as a separate observation.  If the legacy table was
            # edited directly into a differing body, preserve it below as a
            # legacy diagnostic version instead of silently dropping it.
            continue
        if doc_key in sidecar_bodies:
            record["provenance"] = PROVENANCE_LEGACY_UNCERTAIN
            record["availability_basis"] = (
                "legacy_table_drift_unverified_observation")
            record["revision_id"] = _revision_identity(
                record["player"], record["effective_date"],
                record["event_type"], record["claimed_known_from"],
                record["known_from"], "", record["body_sha256"])
            records.append(record)
            continue
        records.append(record)
    # Compute implicit intervals for unmirrored legacy rows that have no
    # sidecar history for the same documented key.
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["player"], record["effective_date"],
                 record["event_type"],
                 record["claimed_known_from"])].append(record)
    for key, items in grouped.items():
        has_sidecar = any(
            (item["player"], item["effective_date"], item["event_type"],
             item["claimed_known_from"], item["known_from"]) in sidecar_keys
            for item in items)
        if has_sidecar:
            continue
        valid = sorted(
            (item for item in items if item.get("known_from")),
            key=lambda item: _epoch_key(item["known_from"]))
        for index, item in enumerate(valid):
            item["known_until"] = (valid[index + 1]["known_from"]
                                   if index + 1 < len(valid) else None)
    return records


def _decorate(record, *, as_of_dt, current=False):
    body = dict(record.get("body") or {})
    provenance = record.get("provenance") or PROVENANCE_LEGACY_UNCERTAIN
    quality = EVIDENCE_QUALITY_BY_PROVENANCE.get(provenance, "unknown")
    body.setdefault("player", str(record.get("player") or ""))
    body.setdefault("type", str(record.get("event_type") or ""))
    body.setdefault("effectiveDate", str(record.get("effective_date") or "")[:10])
    if body.get("knownFrom") is None and record.get("claimed_known_from"):
        body["knownFrom"] = record.get("claimed_known_from")
    body.update({
        "claimedKnownFrom": (record.get("claimed_known_from") or None),
        "observedAt": (record.get("observed_at") or None),
        "recordedAt": (record.get("recorded_at") or None),
        "availableFrom": (record.get("known_from") or None),
        "availableUntil": record.get("known_until"),
        "knownUntil": record.get("known_until"),
        "revisionId": record.get("revision_id"),
        "roleEventRevisionId": record.get("revision_id"),
        "bodySha256": record.get("body_sha256"),
        "source": record.get("source") or body.get("source"),
        "verified": bool(record.get("verified")),
        "legacy": bool(record.get("legacy")),
        "legacyBlank": bool(record.get("legacy_blank")),
        "provenanceStatus": provenance,
        "provenance_status": provenance,
        "evidenceQuality": quality,
        "availabilityBasis": record.get("availability_basis"),
        "current": bool(current),
        "interval": {
            "from": (record.get("known_from") or None),
            "until": record.get("known_until"),
            "fromInclusive": True,
            "untilExclusive": True,
        },
    })
    return body


def resolve_records(records, as_of, *, player=None, include_unknown=False):
    """Resolve selected event versions from preloaded records at one cutoff."""
    if as_of is None:
        raise ValueError("as_of needs an explicit timestamp")
    as_of_dt = parse_timestamp(as_of)
    as_of_iso = as_of_dt.isoformat()
    by_key = defaultdict(list)
    for record in records or ():
        if not isinstance(record, dict):
            continue
        if player is not None and str(record.get("player")) != str(player):
            continue
        if "body" in record and isinstance(record.get("body"), dict):
            item = record
        else:
            # In-memory raw event row (fixture/from_data).  Build the same
            # metadata shape used by the database resolver.
            item = _record_from_inmemory_row(record)
        by_key[(item["player"], item["effective_date"], item["event_type"],
                item["claimed_known_from"])].append(item)

    selected = []
    meta_events = []
    missing_known = 0
    future_excluded = 0
    superseded = 0
    unknown_events = []
    selected_revision_ids = []
    for key in sorted(by_key):
        items = by_key[key]
        valid = []
        unknown_here = []
        for item in items:
            start = _canonical_optional(item.get("known_from"))
            if start is None:
                unknown_here.append(item)
                continue
            end = _canonical_optional(item.get("known_until"))
            item = {**item, "known_from": start, "known_until": end}
            valid.append(item)
        valid.sort(key=lambda item: (_epoch_key(item["known_from"]),
                                     str(item.get("revision_id") or "")))
        # Guarantee deterministic non-overlapping fallback intervals if
        # records came from an in-memory fixture without explicit end times.
        for index, item in enumerate(valid):
            if item.get("known_until") is not None:
                continue
            if index + 1 < len(valid):
                item["known_until"] = valid[index + 1]["known_from"]
        if unknown_here:
            missing_known += len(unknown_here)
            for item in unknown_here:
                unknown_events.append({
                    "player": item["player"],
                    "effectiveDate": item["effective_date"],
                    "eventType": item["event_type"],
                    "claimedKnownFrom": item.get("claimed_known_from") or None,
                    "revisionId": item.get("revision_id"),
                    "bodySha256": item.get("body_sha256"),
                    "provenanceStatus": item.get("provenance"),
                    "reason": "ROLE_EVENT_KNOWN_FROM_MISSING_OR_UNPARSEABLE",
                })
        active = []
        for index, item in enumerate(valid):
            start = parse_timestamp(item["known_from"])
            end = (parse_timestamp(item["known_until"])
                   if item.get("known_until") else None)
            if start > as_of_dt:
                future_excluded += 1
                continue
            if end is not None and as_of_dt >= end:
                superseded += 1
                continue
            active.append((index, item))
        if not active:
            continue
        # Deterministic selection under malformed overlap: latest start wins.
        active.sort(key=lambda pair: (_epoch_key(pair[1]["known_from"]),
                                      pair[0]))
        chosen_index, chosen = active[-1]
        superseded += len(active) - 1
        is_current = chosen_index == len(valid) - 1
        event = _decorate(chosen, as_of_dt=as_of_dt, current=is_current)
        selected.append(event)
        selected_revision_ids.append(chosen.get("revision_id"))
        meta_events.append({
            "player": event.get("player"),
            "type": event.get("type"),
            "effectiveDate": event.get("effectiveDate"),
            "knownFrom": event.get("knownFrom"),
            "claimedKnownFrom": event.get("claimedKnownFrom"),
            "endDate": event.get("endDate"),
            "availableFrom": event.get("availableFrom"),
            "availableUntil": event.get("availableUntil"),
            "observedAt": event.get("observedAt"),
            "recordedAt": event.get("recordedAt"),
            "revisionId": event.get("revisionId"),
            "bodySha256": event.get("bodySha256"),
            "source": event.get("source"),
            "verified": event.get("verified"),
            "legacy": event.get("legacy"),
            "provenanceStatus": event.get("provenanceStatus"),
            "evidenceQuality": event.get("evidenceQuality"),
            "availabilityBasis": event.get("availabilityBasis"),
            "current": event.get("current"),
        })

    selected.sort(key=lambda event: (
        str(event.get("player") or ""), str(event.get("effectiveDate") or ""),
        str(event.get("type") or ""), str(event.get("availableFrom") or ""),
        str(event.get("revisionId") or "")))
    meta_events.sort(key=lambda item: (
        str(item.get("player") or ""), str(item.get("effectiveDate") or ""),
        str(item.get("type") or ""), str(item.get("revisionId") or "")))
    revision_ids = sorted(str(value) for value in selected_revision_ids
                          if value)
    digest = _canonical_json_sha256({
        "contractVersion": CONTRACT_VERSION,
        "revisions": [
            {"revisionId": item["revisionId"],
             "bodySha256": item["bodySha256"],
             "availableFrom": item["availableFrom"]}
            for item in meta_events],
    })
    events_by_player = defaultdict(list)
    for event in selected:
        events_by_player[str(event.get("player"))].append(event)
    missing_flag = bool(missing_known or unknown_events)
    provenance = {
        "contractVersion": CONTRACT_VERSION,
        "source": "role_event_versions_asof",
        "asOf": as_of_iso,
        "manualEventsKnown": len(selected),
        "manualEventsMissingKnownFrom": missing_known,
        "eventsFutureExcluded": future_excluded,
        "eventsSupersededVersions": superseded,
        "eventsSelected": len(selected),
        "eventsVerified": sum(1 for event in selected
                              if event.get("verified")),
        "eventsLegacyUncertain": sum(
            1 for event in selected
            if event.get("evidenceQuality") == "documented_claim_unverified"
            or event.get("legacy")),
        "eventsDerived": sum(
            1 for event in selected
            if event.get("provenanceStatus") == PROVENANCE_DERIVED),
        "selectedEventRevisionIds": revision_ids,
        "selectedEventVersionDigest": digest,
        "eventVersions": meta_events,
        "unknownEvents": unknown_events,
        "hasUnknownTimeEvents": bool(unknown_events),
        "knowledgeStatus": ("unknown_time_events_excluded"
                            if missing_flag else "available"),
        "selectedCurrentVersionCount": sum(
            1 for event in selected if event.get("current")),
        "selectedHistoricalVersionCount": sum(
            1 for event in selected if not event.get("current")),
        "sourceQualityCounts": {
            "verifiedPublication": sum(
                1 for event in selected
                if event.get("evidenceQuality") == "verified_publication"),
            "recordedObservation": sum(
                1 for event in selected
                if event.get("evidenceQuality") == "recorded_observation"),
            "documentedClaimUnverified": sum(
                1 for event in selected
                if event.get("evidenceQuality")
                == "documented_claim_unverified"),
            "derivedConservativeBound": sum(
                1 for event in selected
                if event.get("evidenceQuality")
                == "derived_conservative_bound"),
            "unknown": sum(
                1 for event in selected
                if event.get("evidenceQuality") == "unknown"),
        },
        "strictPointInTime": not missing_flag,
        "reason": ("ROLE_EVENT_KNOWN_FROM_UNKNOWN_LEGACY"
                   if missing_flag else None),
    }
    return {
        "events": selected,
        "eventsByPlayer": dict(events_by_player),
        "provenance": provenance,
        "unknownEvents": unknown_events,
    }


def provenance_with_extra_events(provenance, extra_events, *,
                                  derived_trade_count=None):
    """Merge derived/extra selected events into resolver provenance identity."""
    output = dict(provenance or {})
    existing_meta = list(output.get("eventVersions") or [])
    existing_ids = {str(item.get("revisionId")) for item in existing_meta}
    for event in extra_events or ():
        if not isinstance(event, dict):
            continue
        revision_id = event.get("revisionId")
        if not revision_id or str(revision_id) in existing_ids:
            continue
        existing_meta.append({
            "player": event.get("player"),
            "type": event.get("type"),
            "effectiveDate": event.get("effectiveDate"),
            "knownFrom": event.get("knownFrom"),
            "claimedKnownFrom": event.get("claimedKnownFrom"),
            "endDate": event.get("endDate"),
            "availableFrom": event.get("availableFrom"),
            "availableUntil": event.get("availableUntil"),
            "observedAt": event.get("observedAt"),
            "recordedAt": event.get("recordedAt"),
            "revisionId": event.get("revisionId"),
            "bodySha256": event.get("bodySha256"),
            "source": event.get("source"),
            "verified": bool(event.get("verified")),
            "legacy": bool(event.get("legacy")),
            "provenanceStatus": event.get("provenanceStatus"),
            "evidenceQuality": event.get("evidenceQuality"),
            "availabilityBasis": event.get("availabilityBasis"),
            "current": bool(event.get("current", True)),
        })
        existing_ids.add(str(revision_id))
    existing_meta.sort(key=lambda item: (
        str(item.get("player") or ""), str(item.get("effectiveDate") or ""),
        str(item.get("type") or ""), str(item.get("revisionId") or "")))
    output["eventVersions"] = existing_meta
    output["selectedEventRevisionIds"] = sorted(
        str(item.get("revisionId")) for item in existing_meta
        if item.get("revisionId"))
    output["selectedEventVersionDigest"] = _canonical_json_sha256({
        "contractVersion": CONTRACT_VERSION,
        "revisions": [
            {"revisionId": item.get("revisionId"),
             "bodySha256": item.get("bodySha256"),
             "availableFrom": item.get("availableFrom")}
            for item in existing_meta],
    })
    if derived_trade_count is not None:
        output["derivedTradeEventsKnown"] = int(derived_trade_count)
    output["eventsDerived"] = sum(
        1 for item in existing_meta
        if item.get("provenanceStatus") == PROVENANCE_DERIVED)
    output["selectedCurrentVersionCount"] = sum(
        1 for item in existing_meta if item.get("current"))
    output["selectedHistoricalVersionCount"] = sum(
        1 for item in existing_meta if not item.get("current"))
    qualities = [item.get("evidenceQuality") for item in existing_meta]
    output["sourceQualityCounts"] = {
        "verifiedPublication": sum(
            1 for value in qualities if value == "verified_publication"),
        "recordedObservation": sum(
            1 for value in qualities if value == "recorded_observation"),
        "documentedClaimUnverified": sum(
            1 for value in qualities if value == "documented_claim_unverified"),
        "derivedConservativeBound": sum(
            1 for value in qualities if value == "derived_conservative_bound"),
        "unknown": sum(1 for value in qualities if value == "unknown"),
    }
    return output


def _record_from_inmemory_row(row):
    """Normalize an in-memory event/fixture/version mapping."""
    if isinstance(row, dict) and "body" in row and isinstance(row["body"], dict):
        # Already a version record from load_version_rows/revision_history.
        record = dict(row)
        body = record.get("body") or {}
        record.setdefault("player", str(body.get("player")
                                        or record.get("player") or ""))
        record.setdefault("effective_date", str(body.get("effectiveDate")
                                                or record.get("effective_date")
                                                or "")[:10])
        record.setdefault("event_type", str(body.get("type")
                                            or record.get("event_type") or ""))
        record.setdefault("claimed_known_from",
                          _canonical_claimed(body.get("knownFrom")
                                             or record.get("claimedKnownFrom")))
        record.setdefault("known_from", _canonical_optional(
            record.get("known_from") or record.get("availableFrom")))
        record.setdefault("known_until", _canonical_optional(
            record.get("known_until") or record.get("availableUntil")))
        record.setdefault("observed_at", _canonical_optional(
            record.get("observed_at") or record.get("observedAt")) or "")
        record.setdefault("recorded_at", record.get("recorded_at") or "")
        record.setdefault("source", body.get("source")
                          or record.get("source"))
        record.setdefault("verified", int(bool(record.get("verified"))))
        record.setdefault("legacy", int(bool(record.get("legacy"))))
        record.setdefault("legacy_blank", int(bool(record.get("legacy_blank"))))
        record.setdefault("provenance", record.get("provenance")
                          or PROVENANCE_LEGACY_UNCERTAIN)
        record.setdefault("availability_basis",
                          record.get("availability_basis") or "supplied")
        record.setdefault("body_sha256",
                          row.get("bodySha256") or _body_digest(record.get("body")))
        record.setdefault("revision_id", record.get("revisionId")
                          or _revision_identity(
                              record["player"], record["effective_date"],
                              record["event_type"],
                              record["claimed_known_from"],
                              record.get("known_from") or "",
                              record.get("observed_at") or "",
                              record["body_sha256"]))
        return record

    if not isinstance(row, dict):
        row = {}
    body = {key: value for key, value in row.items()
            if key not in {
                "availableFrom", "available_from", "availableUntil",
                "available_until", "knownUntil", "known_until",
                "observedAt", "observed_at", "recordedAt", "recorded_at",
                "claimedKnownFrom", "claimed_known_from", "revisionId",
                "revision_id", "roleEventRevisionId", "bodySha256",
                "body_sha256", "provenanceStatus", "provenance_status",
                "evidenceQuality", "verified", "legacy", "legacyBlank",
                "legacy_blank", "availabilityBasis", "availability_basis",
                "current", "interval", "c17VersionMetadata"}}
    player = str(row.get("player") if row.get("player") is not None
                 else body.get("player") or "")
    effective_date = str(row.get("effectiveDate")
                         or row.get("effective_date")
                         or body.get("effectiveDate") or "")[:10]
    event_type = str(row.get("type") or row.get("event_type")
                     or body.get("type") or "")
    claimed_raw = (body.get("knownFrom") or body.get("known_from")
                   or row.get("knownFrom") or row.get("known_from"))
    claimed_text = "" if claimed_raw is None else str(claimed_raw).strip()
    claimed_canonical = _canonical_claim_if_valid(claimed_text)
    explicit_available = (row.get("availableFrom")
                          or row.get("available_from"))
    explicit_available_norm = _canonical_optional(explicit_available)
    observed_dt = optional_timestamp(
        row.get("observedAt") or row.get("observed_at"))
    observed_norm = observed_dt.isoformat() if observed_dt is not None else None
    verified = bool(row.get("verified") or
                    str(body.get("source") or row.get("source") or "")
                    in VERIFIED_SOURCE_NAMES)
    source = row.get("source") or body.get("source") or "documented_role_event"
    digest = row.get("bodySha256") or _body_digest(body)
    if explicit_available_norm is not None:
        available = explicit_available_norm
        provenance = row.get("provenanceStatus") or row.get("provenance")
        if not provenance:
            if verified:
                provenance = PROVENANCE_VERIFIED_PUBLICATION
            elif observed_norm:
                provenance = PROVENANCE_RECORDED_OBSERVATION
            else:
                provenance = PROVENANCE_DOCUMENTED_CLAIM
        basis = row.get("availabilityBasis") or "explicit_available_from"
    elif claimed_canonical is not None and observed_norm is not None:
        claimed_dt = parse_timestamp(claimed_canonical)
        if verified:
            available = claimed_canonical
            provenance = PROVENANCE_VERIFIED_PUBLICATION
            basis = "verified_claimed_publication"
        elif claimed_dt >= observed_dt:
            available = claimed_canonical
            provenance = PROVENANCE_DOCUMENTED_CLAIM
            basis = "claimed_publication_after_observation"
        else:
            available = observed_norm
            provenance = PROVENANCE_RECORDED_OBSERVATION
            basis = "max_claimed_publication_and_observed_at"
    elif claimed_canonical is not None:
        available = claimed_canonical
        if str(source) == "derived_from_team_change":
            provenance = PROVENANCE_DERIVED
            basis = "derived_conservative_bound"
        elif _date_only(claimed_text):
            provenance = PROVENANCE_LEGACY_DATE_ONLY
            basis = "legacy_date_only_publication_approximation"
        else:
            provenance = PROVENANCE_DOCUMENTED_CLAIM
            basis = "documented_claimed_publication"
    else:
        available = ""
        provenance = PROVENANCE_LEGACY_UNKNOWN_TIME
        basis = "missing_or_unparseable_known_from"
    known_until = _canonical_optional(
        row.get("availableUntil") or row.get("available_until")
        or row.get("knownUntil") or row.get("known_until"))
    record = {
        "player": player,
        "effective_date": effective_date,
        "event_type": event_type,
        "claimed_known_from": claimed_canonical or claimed_text,
        "known_from": available or "",
        "known_until": known_until,
        "observed_at": observed_norm or "",
        "recorded_at": str(row.get("recordedAt")
                           or row.get("recorded_at") or ""),
        "source": source,
        "verified": int(verified),
        "legacy": int(bool(row.get("legacy", not explicit_available_norm))),
        "legacy_blank": int(provenance == PROVENANCE_LEGACY_UNKNOWN_TIME),
        "provenance": provenance,
        "availability_basis": basis,
        "body_sha256": digest,
        "revision_id": row.get("revisionId") or row.get("revision_id")
        or _revision_identity(
            player, effective_date, event_type,
            claimed_canonical or claimed_text, available or "",
            observed_norm or "", digest),
        "body": body,
    }
    return record


def resolve_model(db, as_of, *, player=None, include_unknown=False):
    return resolve_records(
        load_version_rows(db), as_of, player=player,
        include_unknown=include_unknown)


def resolve_events(db, as_of, *, player=None):
    return resolve_model(db, as_of, player=player)["events"]


def resolve_rows(rows, as_of, *, player=None, include_unknown=False):
    records = [_record_from_inmemory_row(row) for row in (rows or ())]
    return resolve_records(records, as_of, player=player,
                           include_unknown=include_unknown)


def resolve_at(db, as_of, *, player=None):
    """Compatibility alias returning the shared resolver bundle."""
    return resolve_model(db, as_of, player=player)


# ---------------------------------------------------------------------------
# Validation, writer and conflicts

def _event_body(*, player, event_type, effective, known, end, team, note,
                source):
    return {
        "player": str(player),
        "type": event_type,
        "effectiveDate": effective.isoformat(),
        "knownFrom": known.isoformat(),
        "endDate": end.isoformat() if end else None,
        "team": str(team) if team else None,
        "note": note,
        "source": source,
    }


def validate_event_inputs(*, player, event_type, effective_date, known_from,
                          end_date=None):
    player_text = str(player).strip() if player is not None else ""
    if not player_text.isdigit():
        raise ValueError("player must be an NBA player ID")
    if event_type not in ROLE_EVENT_TYPES:
        raise ValueError(
            "event type must be one of: " + ", ".join(sorted(ROLE_EVENT_TYPES)))
    effective = _parse_event_date(effective_date, "effectiveDate")
    known = _validate_known_from(known_from)
    if known.date().isoformat() > effective.isoformat() and event_type not in {
            "trade"}:
        # A note may become public on its effective date; it cannot be known
        # only after the role change has already happened.
        raise ValueError("knownFrom cannot be after effectiveDate")
    end = None
    if end_date not in (None, ""):
        end = _parse_event_date(end_date, "endDate")
        if end < effective:
            raise ValueError("endDate must be on or after effectiveDate")
    return player_text, effective, known, end


def _record_conflict(db, *, player, effective_date, event_type,
                     claimed_known_from, known_from, existing, incoming,
                     incoming_source, resolution, detail, recorded_at):
    db.execute(
        """INSERT INTO role_event_conflicts
           (player,effective_date,event_type,claimed_known_from,known_from,
            existing_sha256,incoming_sha256,existing_body,incoming_body,
            existing_source,incoming_source,resolution,detail,recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (str(player), str(effective_date), str(event_type),
         str(claimed_known_from), str(known_from),
         existing.get("body_sha256"),
         _body_digest(incoming),
         existing.get("bodyBytes", existing.get("body")),
         pack(incoming), existing.get("source"), incoming_source,
         str(resolution), detail, recorded_at or _utc_now()))


def _record_rejection(db, *, player, effective_date, event_type,
                      claimed_known_from, known_from, current_known_from,
                      incoming, source, reason, detail, recorded_at):
    db.execute(
        """INSERT INTO role_event_rejections
           (player,effective_date,event_type,claimed_known_from,known_from,
            current_known_from,incoming_sha256,incoming_body,source,reason,
            detail,recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (str(player), str(effective_date), str(event_type),
         str(claimed_known_from), str(known_from), current_known_from,
         _body_digest(incoming), pack(incoming), source, str(reason),
         detail, recorded_at or _utc_now()))


def _result_from_record(record, *, action, idempotent=False):
    body = dict(record.get("body") or {})
    provenance = record.get("provenance") or PROVENANCE_LEGACY_UNCERTAIN
    body.update({
        "revisionId": record.get("revision_id"),
        "bodySha256": record.get("body_sha256"),
        "observedAt": record.get("observed_at") or None,
        "recordedAt": record.get("recorded_at") or None,
        "availableFrom": record.get("known_from") or None,
        "availableUntil": record.get("known_until"),
        "knownUntil": record.get("known_until"),
        "claimedKnownFrom": record.get("claimed_known_from") or None,
        "provenanceStatus": provenance,
        "evidenceQuality": EVIDENCE_QUALITY_BY_PROVENANCE.get(
            provenance, "unknown"),
        "availabilityBasis": record.get("availability_basis"),
        "verified": bool(record.get("verified")),
        "legacy": bool(record.get("legacy")),
        "idempotent": bool(idempotent),
        "revisionAction": action,
    })
    return body


def record_event(db, *, player, event_type, effective_date, known_from,
                 end_date=None, team=None, note=None, observed_at=None,
                 recorded_at=None, verified_backdated=False, source=None):
    """Append one observation of a documented role event.

    Ordinary later corrections append a new version at their actual
    observation/recording time rather than overwriting the prior body.  Exact
    retries are idempotent; same-time conflicts and unverified backdated
    observations are rejected and audited.
    """
    ensure_schema(db)
    player_text, effective, known, end = validate_event_inputs(
        player=player, event_type=event_type, effective_date=effective_date,
        known_from=known_from, end_date=end_date)
    source_text = str(source).strip() if source not in (None, "") else None
    verified = bool(
        verified_backdated or
        (source_text and source_text in VERIFIED_SOURCE_NAMES))
    source_text = source_text or (
        "verified_backdated_source" if verified and verified_backdated
        else "documented_role_event")
    claimed_text = known.isoformat()
    observation_raw = observed_at if observed_at not in (None, "") else None
    observation = None
    if observation_raw is not None:
        observation = _validate_known_from(observation_raw)
    recorded_value = _utc_now()
    if recorded_at not in (None, ""):
        recorded_value = _validate_known_from(recorded_at).isoformat()
    # Mirror any pre-existing direct legacy rows into the sidecar first so a
    # correction preserves them rather than treating them as absent.
    _sync_legacy_rows(db)
    existing_rows = list(db.execute(
        """SELECT """ + ",".join(_ROLE_EVENT_COLUMNS) + """
           FROM role_event_versions
           WHERE player=? AND effective_date=? AND event_type=?
             AND claimed_known_from=?""",
        (player_text, effective.isoformat(), event_type, claimed_text)))
    existing = [_record_from_version_row(row) for row in existing_rows]
    valid_existing = sorted(
        (item for item in existing if item.get("known_from")),
        key=lambda item: (_epoch_key(item["known_from"]),
                          str(item.get("revision_id") or "")))
    is_initial = not valid_existing
    if verified:
        available_dt = known
        basis = "verified_claimed_publication"
        provenance = PROVENANCE_VERIFIED_PUBLICATION
        observed_value = (observation.isoformat() if observation is not None
                          else recorded_value)
    elif observation is not None:
        if known >= observation:
            available_dt = known
            basis = "claimed_publication_after_observation"
            provenance = PROVENANCE_DOCUMENTED_CLAIM
        else:
            available_dt = observation
            basis = "max_claimed_publication_and_observed_at"
            provenance = PROVENANCE_RECORDED_OBSERVATION
        observed_value = observation.isoformat()
    elif is_initial:
        # Preserve documented initial-entry compatibility: the claimed
        # publication time defines the initial interval, but the event is
        # explicitly marked as an unverified documented claim (no actual
        # observation timestamp was supplied).
        available_dt = known
        basis = "documented_claimed_publication_initial_unrecorded"
        provenance = PROVENANCE_DOCUMENTED_CLAIM
        observed_value = ""
    else:
        # A later correction without an explicit observation time is observed
        # at the actual recording instant; it cannot backdate itself.
        available_dt = max(known, parse_timestamp(recorded_value))
        basis = "observed_correction_recorded_at"
        provenance = PROVENANCE_RECORDED_OBSERVATION
        observed_value = recorded_value
    available = (available_dt.astimezone(timezone.utc).isoformat()
                 if isinstance(available_dt, datetime) else str(available_dt))
    body = _event_body(
        player=player_text, event_type=event_type, effective=effective,
        known=known, end=end, team=team, note=note, source=source_text)
    body_bytes = pack(body)
    digest = _body_digest(body)
    revision_id = _revision_identity(
        player_text, effective.isoformat(), event_type, claimed_text,
        available, observed_value, digest)
    new_record = {
        "player": player_text,
        "effective_date": effective.isoformat(),
        "event_type": event_type,
        "claimed_known_from": claimed_text,
        "known_from": available,
        "known_until": None,
        "observed_at": observed_value,
        "recorded_at": recorded_value,
        "source": source_text,
        "verified": int(verified),
        "legacy": 0,
        "legacy_blank": 0,
        "provenance": provenance,
        "availability_basis": basis,
        "body_sha256": digest,
        "revision_id": revision_id,
        "bodyBytes": body_bytes,
        "body": body_bytes,
        "digest": digest,
    }

    def _mirror_legacy_current(record):
        db.execute(
            "INSERT OR REPLACE INTO role_events VALUES (?,?,?,?,?)",
            (record["player"], record["effective_date"],
             record["event_type"], record["claimed_known_from"],
             record["bodyBytes"]))

    same_time = next((item for item in valid_existing
                      if item.get("known_from") == available), None)
    if same_time is not None:
        if same_time.get("body_sha256") == digest:
            if verified and not same_time.get("verified"):
                observed_update = (observed_value or same_time.get("observed_at")
                                   or "")
                db.execute(
                    """UPDATE role_event_versions
                       SET verified=1,source=?,provenance=?,availability_basis=?,
                           observed_at=?
                       WHERE player=? AND effective_date=? AND event_type=?
                         AND claimed_known_from=? AND known_from=?""",
                    (source_text, PROVENANCE_VERIFIED_PUBLICATION, basis,
                     observed_update, player_text, effective.isoformat(),
                     event_type, claimed_text, available))
                db.commit()
                stored = next(
                    _record_from_version_row(row) for row in db.execute(
                        "SELECT " + ",".join(_ROLE_EVENT_COLUMNS) + """
                         FROM role_event_versions
                         WHERE player=? AND effective_date=? AND event_type=?
                           AND claimed_known_from=? AND known_from=?""",
                        (player_text, effective.isoformat(), event_type,
                         claimed_text, available)))
                return _result_from_record(
                    stored, action="verified_upgrade", idempotent=False)
            return _result_from_record(same_time, action="idempotent",
                                       idempotent=True)
        # Explicit same-timestamp conflicting content: audit and reject.
        _record_conflict(
            db, player=player_text, effective_date=effective.isoformat(),
            event_type=event_type, claimed_known_from=claimed_text,
            known_from=available, existing=same_time, incoming=body,
            incoming_source=source_text,
            resolution="rejected_same_timestamp_conflict",
            detail="differing role event body at same availability instant",
            recorded_at=recorded_value)
        db.commit()
        raise RoleEventConflictError(
            "conflicting role event content at the same availability time",
            player=player_text, effective_date=effective.isoformat(),
            event_type=event_type, claimed_known_from=claimed_text,
            known_from=available,
            existing_sha256=same_time.get("body_sha256"),
            incoming_sha256=digest, existing_body=same_time.get("bodyBytes"),
            incoming_body=body_bytes, existing_source=same_time.get("source"),
            incoming_source=source_text)

    latest = valid_existing[-1] if valid_existing else None
    if latest is None:
        # Initial sidecar version for this documented key.
        inserted = {
            **new_record, "known_until": None,
        }
        _insert_version_row(db, inserted)
        _recompute_intervals(db, player_text, effective.isoformat(),
                             event_type, claimed_text)
        _mirror_legacy_current(new_record)
        stored = next(
            _record_from_version_row(row) for row in db.execute(
                """SELECT """ + ",".join(_ROLE_EVENT_COLUMNS) + """
                   FROM role_event_versions
                   WHERE player=? AND effective_date=? AND event_type=?
                     AND claimed_known_from=? AND known_from=?""",
                (player_text, effective.isoformat(), event_type,
                 claimed_text, available)))
        return _result_from_record(stored, action="appended")

    if _epoch_key(available) > _epoch_key(latest["known_from"]):
        # Exact retry of the current content at a later recording time is
        # idempotent.  Genuine changed content appends a new version.
        if latest.get("body_sha256") == digest:
            return _result_from_record(latest, action="idempotent",
                                       idempotent=True)
        new_record["known_until"] = None
        _insert_version_row(db, new_record)
        _recompute_intervals(db, player_text, effective.isoformat(),
                             event_type, claimed_text)
        _mirror_legacy_current(new_record)
        stored = next(
            _record_from_version_row(row) for row in db.execute(
                """SELECT """ + ",".join(_ROLE_EVENT_COLUMNS) + """
                   FROM role_event_versions
                   WHERE player=? AND effective_date=? AND event_type=?
                     AND claimed_known_from=? AND known_from=?""",
                (player_text, effective.isoformat(), event_type,
                 claimed_text, available)))
        return _result_from_record(stored, action="appended")

    # Backdated relative to the current latest version.
    if not verified:
        _record_rejection(
            db, player=player_text, effective_date=effective.isoformat(),
            event_type=event_type, claimed_known_from=claimed_text,
            known_from=available,
            current_known_from=latest["known_from"], incoming=body,
            source=source_text, reason="unverified_backdated_role_event",
            detail="earlier observation requires verified_backdated=True",
            recorded_at=recorded_value)
        db.commit()
        raise RoleEventBackdatedError(
            "role event observation is older than the current version; "
            "pass verified_backdated=True with an independently verified source",
            player=player_text, effective_date=effective.isoformat(),
            event_type=event_type, claimed_known_from=claimed_text,
            known_from=available,
            current_known_from=latest["known_from"],
            incoming_sha256=digest, incoming_body=body_bytes,
            source=source_text)
    new_record["known_until"] = None
    _insert_version_row(db, new_record)
    _recompute_intervals(db, player_text, effective.isoformat(), event_type,
                         claimed_text)
    # A verified backdated version never replaces the later current mirror.
    if not db.execute(
            """SELECT 1 FROM role_events
               WHERE player=? AND effective_date=? AND event_type=?
                 AND known_from=?""",
            (player_text, effective.isoformat(), event_type,
             claimed_text)).fetchone():
        _mirror_legacy_current(new_record)
    stored = next(
        _record_from_version_row(row) for row in db.execute(
            """SELECT """ + ",".join(_ROLE_EVENT_COLUMNS) + """
               FROM role_event_versions
               WHERE player=? AND effective_date=? AND event_type=?
                 AND claimed_known_from=? AND known_from=?""",
            (player_text, effective.isoformat(), event_type,
             claimed_text, available)))
    return _result_from_record(stored, action="verified_backdated")


# ---------------------------------------------------------------------------
# Derived team changes

def derived_trade_available_from(day, source_available_from=None):
    """Conservative post-game availability for a derived team change.

    The base rule remains next-day noon UTC after the appearance date.  If the
    appearance revision itself became known later, availability is raised to
    that actual source observation time rather than fabricating an earlier
    publication timestamp.
    """
    if isinstance(day, date):
        value = day
    else:
        value = datetime.fromisoformat(str(day)[:10]).date()
    base = (value + timedelta(days=1)).isoformat() + "T12:00:00+00:00"
    source_dt = optional_timestamp(source_available_from)
    if source_dt is not None and source_dt > parse_timestamp(base):
        return source_dt.isoformat()
    return base


def decorate_derived_trade(event, *, source_available_from=None,
                           source_revision_id=None):
    """Add resolver-compatible provenance metadata to a derived trade event."""
    known = event.get("knownFrom") or derived_trade_available_from(
        event.get("effectiveDate"), source_available_from)
    # Keep the conservative availability bounded below by actual source time.
    if source_available_from:
        known = derived_trade_available_from(
            event.get("effectiveDate"), source_available_from)
    event = dict(event)
    event["knownFrom"] = known
    body_digest = _body_digest({
        key: value for key, value in event.items()
        if key not in {
            "availableFrom", "availableUntil", "knownUntil", "observedAt",
            "recordedAt", "revisionId", "roleEventRevisionId", "bodySha256",
            "provenanceStatus", "evidenceQuality", "availabilityBasis",
            "verified", "legacy", "interval", "current", "sourceRevisionId"}})
    identity_material = "|".join((
        CONTRACT_VERSION, "derived_from_team_change",
        str(event.get("player")), str(event.get("effectiveDate")),
        str(event.get("fromTeam")), str(event.get("toTeam")), known,
        str(source_revision_id or "")))
    revision_id = "role-rev-" + hashlib.sha256(
        identity_material.encode()).hexdigest()[:24]
    event.update({
        "claimedKnownFrom": known,
        "availableFrom": known,
        "availableUntil": None,
        "knownUntil": None,
        "observedAt": source_available_from,
        "recordedAt": None,
        "revisionId": revision_id,
        "roleEventRevisionId": revision_id,
        "bodySha256": body_digest,
        "verified": False,
        "legacy": False,
        "legacyBlank": False,
        "provenanceStatus": PROVENANCE_DERIVED,
        "provenance_status": PROVENANCE_DERIVED,
        "evidenceQuality": "derived_conservative_bound",
        "availabilityBasis": "derived_conservative_post_game_bound",
        "sourceRevisionId": source_revision_id,
        "current": True,
        "interval": {"from": known, "until": None,
                     "fromInclusive": True, "untilExclusive": True},
    })
    return event


def event_availability_timestamp(event):
    """Return the effective availability timestamp for a role/restriction event.

    Resolver-selected events carry ``availableFrom``; legacy/generic callers
    continue to use ``knownFrom``.  Missing/unparseable timestamps return None
    so callers fail closed instead of silently treating them as authoritative.
    """
    if not isinstance(event, dict):
        return None
    raw = (event.get("availableFrom") or event.get("available_from")
           or event.get("knownFrom") or event.get("known_from"))
    return _canonical_optional(raw)


def event_is_available(event, as_of):
    """Whether an event's effective availability is no later than ``as_of``."""
    available = event_availability_timestamp(event)
    if available is None:
        return False
    if as_of is None:
        return True
    if isinstance(as_of, datetime):
        cutoff = as_of if as_of.tzinfo else as_of.replace(tzinfo=timezone.utc)
        cutoff = cutoff.astimezone(timezone.utc)
    else:
        text = str(as_of).strip()
        if not text:
            return True
        try:
            if len(text) <= 10:
                day = date.fromisoformat(text[:10])
                cutoff = datetime(day.year, day.month, day.day, 23, 59, 59,
                                  999999, tzinfo=timezone.utc)
            else:
                cutoff = parse_timestamp(text)
        except ValueError:
            return False
    return parse_timestamp(available) <= cutoff
