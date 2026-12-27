"""Append-only closing-evidence revisions and point-in-time readers (A02b).

The legacy ``closing_evidence`` table stores one current row per
``(game, feature_version)`` for backwards compatibility.  This module adds
sidecar tables that make every observed closing extraction immutable and
addressable at a UTC as-of timestamp:

``closing_evidence_meta``
    Per-version canonical ``known_from``/``known_until`` interval, semantic
    body digest, deterministic revision identity, source/source-revision,
    observation-vs-retrospective-proxy classification, availability assumption
    and verified/backdated/legacy flags.
``closing_evidence_revisions``
    Immutable compact evidence bodies for superseded versions.
``closing_evidence_coverage``
    First-known timestamp per game/feature version.
``closing_evidence_conflicts`` / ``closing_evidence_rejections``
    Persisted audit rows for same-timestamp conflicting bodies and unverified
    backdated imports.
``closing_evidence_migrations``
    Idempotent schema/data migration ledger.

The contract mirrors the A13a revision-store semantics: timestamps normalize
to canonical aware UTC ISO-8601 strings, exact duplicates are idempotent,
same-timestamp differing bodies reject explicitly without mutation, verified
backdated vintages split the predecessor interval and never replace a newer
current version, and unverified backdated observations are rejected (or
explicitly labelled as rejected) with audit evidence.

Nothing here changes model defaults, scoring rules, activation status or the
requested-refresh policy; it only preserves compact source evidence and makes
its availability explicit.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
from datetime import date, datetime, timezone

STORE_VERSION = 1
MIGRATION_NAME = "a02b_closing_evidence_v1"
CONTRACT_VERSION = "closing-evidence-revisions-1"
EVIDENCE_VERSION = "closing-evidence-1"

DEFAULT_SOURCE = "billmill-nba-archive:game_events+game_rotations+player_game_logs"
DEFAULT_AVAILABILITY_ASSUMPTION = (
    "known_from equals the actual source extraction/import observation "
    "timestamp; the game date is not treated as availability"
)
OBSERVATION_TYPES = frozenset({
    "observed", "observed_archive_import", "retrospective_proxy",
})
STATUS_AVAILABLE = "available"
STATUS_FUTURE_UNKNOWN = "future_unknown"
STATUS_MISSING = "missing"
VERIFIED_SOURCE_NAMES = {
    "verified_backdated", "verified_source_vintage", "verified_backdated_source",
}


class ClosingEvidenceConflictError(ValueError):
    """Two differing closing-evidence bodies claim the same timestamp."""

    def __init__(self, message, *, game=None, feature_version=None,
                 known_from=None, existing_sha256=None, incoming_sha256=None,
                 existing_body=None, incoming_body=None, existing_source=None,
                 incoming_source=None,
                 resolution="rejected_same_timestamp_conflict", detail=None):
        super().__init__(message)
        self.game = game
        self.feature_version = feature_version
        self.known_from = known_from
        self.existing_sha256 = existing_sha256
        self.incoming_sha256 = incoming_sha256
        self.existing_body = existing_body
        self.incoming_body = incoming_body
        self.existing_source = existing_source
        self.incoming_source = incoming_source
        self.resolution = resolution
        self.detail = detail


class ClosingEvidenceBackdatedError(ValueError):
    """An unverified closing evidence observation predates the current one."""

    def __init__(self, message, *, game=None, feature_version=None,
                 known_from=None, current_known_from=None, incoming_sha256=None,
                 incoming_body=None, source=None,
                 reason="unverified_backdated_import", detail=None):
        super().__init__(message)
        self.game = game
        self.feature_version = feature_version
        self.known_from = known_from
        self.current_known_from = current_known_from
        self.incoming_sha256 = incoming_sha256
        self.incoming_body = incoming_body
        self.source = source
        self.reason = reason
        self.detail = detail


# ---------------------------------------------------------------------------
# Serialization and time helpers

def pack(value):
    return gzip.compress(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                    allow_nan=False).encode(), compresslevel=4, mtime=0)


def unpack(value):
    return json.loads(gzip.decompress(value))


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def parse_timestamp(value, *, label="timestamp", allow_naive=False):
    """Parse an explicit timestamp into an aware UTC datetime.

    Date-only strings resolve to UTC midnight (the documented convention for
    existing date-only readers).  Writer/cutoff inputs must carry an explicit
    timezone.
    """
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            if not allow_naive:
                raise ValueError(f"{label} needs an explicit timezone offset")
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day,
                        tzinfo=timezone.utc)
    text = str(value).strip()
    if not text:
        raise ValueError(f"{label} needs an explicit timestamp")
    if len(text) == 10:
        try:
            dt = datetime.fromisoformat(text + "T00:00:00+00:00")
        except ValueError as error:
            raise ValueError(f"invalid {label}: {value!r}") from error
    else:
        normal = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        try:
            dt = datetime.fromisoformat(normal)
        except ValueError as error:
            raise ValueError(f"invalid {label}: {value!r}") from error
        if dt.tzinfo is None:
            if not allow_naive:
                raise ValueError(f"{label} needs an explicit timezone offset")
            dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def canonical_timestamp(value, *, label="timestamp", allow_naive=False):
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{label} needs an explicit timestamp")
    return parse_timestamp(value, label=label,
                           allow_naive=allow_naive).isoformat()


def normalize_known_from(value):
    """Return canonical UTC text, or ``''`` for a legacy blank vintage."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    return parse_timestamp(text, allow_naive=True).isoformat()


def _optional_timestamp(value):
    try:
        if value is None or not str(value).strip():
            return None
        return parse_timestamp(value, allow_naive=True)
    except (TypeError, ValueError):
        return None


def _epoch_key(value):
    if value is None or value == "":
        return float("-inf")
    parsed = value if isinstance(value, datetime) else parse_timestamp(value, allow_naive=True)
    return parsed.timestamp()


# ---------------------------------------------------------------------------
# Semantic bodies and identities

_DYNAMIC_PROVENANCE_KEYS = frozenset({
    "extractedAt", "observedAt", "availableFrom", "knownFrom", "knownUntil",
    "verified", "backdated", "revisionId", "sourceRevision", "recordedAt",
})
_DYNAMIC_BODY_KEYS = frozenset({
    "observedAt", "availableFrom", "knownFrom", "knownUntil", "revisionId",
    "sourceRevision",
})


def semantic_value(value):
    """Return a canonical body value without observation-time fields."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        try:
            value = unpack(bytes(value))
        except Exception:
            return {"_raw": bytes(value).hex()}
    if not isinstance(value, dict):
        return value
    cleaned = {}
    for key, item in value.items():
        if key in _DYNAMIC_BODY_KEYS:
            continue
        if key == "provenance" and isinstance(item, dict):
            cleaned[key] = {k: v for k, v in item.items()
                            if k not in _DYNAMIC_PROVENANCE_KEYS}
        else:
            cleaned[key] = item
    return cleaned


def semantic_digest(value):
    cleaned = semantic_value(value)
    encoded = json.dumps(cleaned, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def body_sha256(body):
    if isinstance(body, (bytes, bytearray, memoryview)):
        try:
            return semantic_digest(bytes(body))
        except Exception:
            return hashlib.sha256(bytes(body)).hexdigest()
    return semantic_digest(body)


def make_revision_id(game, feature_version, known_from, digest):
    material = "|".join((
        "closing_evidence", str(game), str(feature_version),
        normalize_known_from(known_from), str(digest)))
    return "rev-" + hashlib.sha256(material.encode()).hexdigest()[:24]


def _is_verified_source(source, verified_backdated):
    if verified_backdated:
        return True
    if source is None:
        return False
    return str(source).strip().lower() in VERIFIED_SOURCE_NAMES


# ---------------------------------------------------------------------------
# Schema and idempotent migration

_SIDECAR_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS closing_evidence_meta (
        game TEXT NOT NULL, feature_version TEXT NOT NULL,
        known_from TEXT NOT NULL, known_until TEXT,
        date TEXT, season INTEGER, status TEXT, reason TEXT, branch TEXT,
        available_from TEXT NOT NULL, observed_at TEXT NOT NULL,
        body_sha256 TEXT NOT NULL, revision_id TEXT NOT NULL,
        source TEXT, source_revision TEXT,
        observation_type TEXT NOT NULL DEFAULT 'observed',
        availability_assumption TEXT,
        verified INTEGER NOT NULL DEFAULT 0,
        backdated INTEGER NOT NULL DEFAULT 0,
        legacy_blank INTEGER NOT NULL DEFAULT 0,
        denominator TEXT, quality TEXT,
        recorded_at TEXT NOT NULL,
        PRIMARY KEY(game, feature_version, known_from)
      ) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS closing_evidence_revisions (
        game TEXT NOT NULL, feature_version TEXT NOT NULL, date TEXT,
        season INTEGER, status TEXT NOT NULL, reason TEXT, branch TEXT,
        available_from TEXT NOT NULL, observed_at TEXT NOT NULL,
        source TEXT NOT NULL, body BLOB NOT NULL,
        known_from TEXT NOT NULL, known_until TEXT NOT NULL,
        source_revision TEXT,
        observation_type TEXT NOT NULL DEFAULT 'observed',
        availability_assumption TEXT,
        revision_id TEXT NOT NULL, body_sha256 TEXT NOT NULL,
        verified INTEGER NOT NULL DEFAULT 0,
        backdated INTEGER NOT NULL DEFAULT 0,
        legacy_blank INTEGER NOT NULL DEFAULT 0,
        denominator TEXT, quality TEXT,
        PRIMARY KEY(game, feature_version, known_from)
      ) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS closing_evidence_revisions_date
        ON closing_evidence_revisions(date)""",
    """CREATE INDEX IF NOT EXISTS closing_evidence_revisions_status
        ON closing_evidence_revisions(feature_version, status)""",
    """CREATE TABLE IF NOT EXISTS closing_evidence_coverage (
        game TEXT NOT NULL, feature_version TEXT NOT NULL,
        first_known_from TEXT NOT NULL,
        PRIMARY KEY(game, feature_version)
      ) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS closing_evidence_conflicts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        game TEXT NOT NULL, feature_version TEXT NOT NULL,
        known_from TEXT NOT NULL,
        existing_sha256 TEXT, incoming_sha256 TEXT,
        existing_body BLOB, incoming_body BLOB,
        existing_source TEXT, incoming_source TEXT,
        resolution TEXT NOT NULL, detail TEXT,
        recorded_at TEXT NOT NULL
      )""",
    """CREATE INDEX IF NOT EXISTS closing_evidence_conflicts_entity
        ON closing_evidence_conflicts(game, feature_version, known_from)""",
    """CREATE TABLE IF NOT EXISTS closing_evidence_rejections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        game TEXT NOT NULL, feature_version TEXT NOT NULL,
        known_from TEXT NOT NULL, current_known_from TEXT,
        incoming_sha256 TEXT, incoming_body BLOB,
        source TEXT, observation_type TEXT,
        reason TEXT NOT NULL, detail TEXT, recorded_at TEXT NOT NULL
      )""",
    """CREATE INDEX IF NOT EXISTS closing_evidence_rejections_entity
        ON closing_evidence_rejections(game, feature_version, known_from)""",
    """CREATE TABLE IF NOT EXISTS closing_evidence_migrations (
        version INTEGER PRIMARY KEY, name TEXT NOT NULL,
        applied_at TEXT NOT NULL, details TEXT
      )""",
)


def ensure_schema(db):
    """Create the additive closing-evidence sidecar tables idempotently."""
    for statement in _SIDECAR_SCHEMA:
        db.execute(statement)


def migration_status(db):
    try:
        rows = list(db.execute(
            "SELECT version, name, applied_at, details "
            "FROM closing_evidence_migrations ORDER BY version"))
    except sqlite3.Error:
        return {"applied": [], "currentVersion": 0, "name": MIGRATION_NAME}
    applied = [{"version": int(row[0]), "name": row[1],
                "appliedAt": row[2],
                "details": json.loads(row[3]) if row[3] else None}
               for row in rows]
    return {
        "contractVersion": CONTRACT_VERSION,
        "migration": MIGRATION_NAME,
        "currentVersion": applied[-1]["version"] if applied else 0,
        "applied": applied,
    }


def migrate(db, *, applied_at=None):
    """Seed metadata for legacy current rows and record migration once."""
    ensure_schema(db)
    existing = db.execute(
        "SELECT 1 FROM closing_evidence_migrations WHERE version=?",
        (STORE_VERSION,)).fetchone()
    if existing is not None:
        return migration_status(db)
    stamp = canonical_timestamp(applied_at) if applied_at else _utc_now()
    seeded = 0
    coverage_seeded = 0
    normalized = 0
    rows = list(db.execute(
        "SELECT game,feature_version,date,season,status,reason,branch,"
        "available_from,observed_at,source,body FROM closing_evidence "
        "ORDER BY game,feature_version"))
    for (game, feature_version, day, season, status, reason, branch,
         available_from, observed_at, source, body) in rows:
        try:
            item = unpack(body)
        except Exception:
            item = {}
        known_source = observed_at or available_from
        known_from = normalize_known_from(known_source)
        if known_source and str(known_source).strip() != known_from:
            normalized += 1
        legacy_blank = 1 if not known_from else 0
        digest = semantic_digest(item if item else bytes(body))
        revision_id = make_revision_id(game, feature_version, known_from, digest)
        exists = db.execute(
            "SELECT 1 FROM closing_evidence_meta WHERE game=? AND "
            "feature_version=? AND known_from=?",
            (game, feature_version, known_from)).fetchone()
        if exists is None:
            db.execute(
                """INSERT INTO closing_evidence_meta
                   (game,feature_version,known_from,known_until,date,season,
                    status,reason,branch,available_from,observed_at,
                    body_sha256,revision_id,source,source_revision,
                    observation_type,availability_assumption,verified,
                    backdated,legacy_blank,denominator,quality,recorded_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (str(game), str(feature_version), known_from, None, day,
                 season, status, reason, branch, known_from, known_from,
                 digest, revision_id, source or DEFAULT_SOURCE,
                 "src-" + digest[:24], "observed",
                 DEFAULT_AVAILABILITY_ASSUMPTION, 1, 0, legacy_blank,
                 json.dumps(item.get("denominator"), sort_keys=True)
                 if isinstance(item, dict) and item.get("denominator") is not None
                 else None,
                 json.dumps(item.get("quality"), sort_keys=True)
                 if isinstance(item, dict) and item.get("quality") is not None
                 else None,
                 stamp))
            seeded += 1
        cov = db.execute(
            "SELECT first_known_from FROM closing_evidence_coverage "
            "WHERE game=? AND feature_version=?",
            (str(game), str(feature_version))).fetchone()
        if cov is None:
            db.execute(
                "INSERT INTO closing_evidence_coverage "
                "(game,feature_version,first_known_from) VALUES (?,?,?)",
                (str(game), str(feature_version), known_from))
            coverage_seeded += 1
    details = {
        "contractVersion": CONTRACT_VERSION,
        "evidenceVersion": EVIDENCE_VERSION,
        "currentRows": len(rows),
        "metadataSeeded": seeded,
        "coverageSeeded": coverage_seeded,
        "normalizedTimestamps": normalized,
    }
    db.execute(
        "INSERT INTO closing_evidence_migrations(version,name,applied_at,details) "
        "VALUES (?,?,?,?)",
        (STORE_VERSION, MIGRATION_NAME, stamp, json.dumps(details, sort_keys=True)))
    return migration_status(db)


# ---------------------------------------------------------------------------
# Evidence normalization

def normalize_evidence_item(item, *, source=None, observed=None,
                            observation_type="observed_archive_import",
                            verified=False, availability_assumption=None,
                            denominator=None, quality=None):
    """Return an enriched compact evidence body and its semantic digest.

    ``observed`` is the actual extraction/import timestamp.  The game's date
    is retained only as ``date`` and is never promoted to ``knownFrom``.
    """
    if not isinstance(item, dict):
        raise ValueError("closing evidence item must be a mapping")
    if observation_type not in OBSERVATION_TYPES:
        raise ValueError(
            "observation_type must be one of: " + ", ".join(sorted(OBSERVATION_TYPES)))
    observed_text = canonical_timestamp(observed, label="observedAt")
    body = json.loads(json.dumps(item, ensure_ascii=False, allow_nan=False))
    game = str(item.get("game"))
    feature_version = str(item.get("featureVersion") or "")
    body["game"] = game
    body["featureVersion"] = feature_version
    body["evidenceVersion"] = EVIDENCE_VERSION
    body["observedAt"] = observed_text
    body["availableFrom"] = observed_text
    body["knownFrom"] = observed_text
    body["observationType"] = observation_type
    body["retrospectiveProxy"] = observation_type == "retrospective_proxy"
    assumption = (availability_assumption
                  or (item.get("provenance") or {}).get("availabilityAssumption")
                  or DEFAULT_AVAILABILITY_ASSUMPTION)
    source_text = source or item.get("source") or DEFAULT_SOURCE
    body["source"] = source_text
    if denominator is None:
        denominator = item.get("denominator")
    if denominator is None and isinstance(item.get("provenance"), dict):
        denominator = item["provenance"].get("denominator")
    if denominator is None:
        window = item.get("window") if isinstance(item.get("window"), dict) else {}
        denominator = {
            "unit": "player_game",
            "windowSeconds": window.get("seconds"),
            "closingPlayers": item.get("closingPlayers"),
            "zeroMinutePlayers": item.get("zeroMinutePlayers"),
            "boxPlayers": item.get("boxPlayers"),
        }
    if quality is None:
        quality = item.get("quality")
    if quality is None and isinstance(item.get("provenance"), dict):
        quality = item["provenance"].get("quality")
    if quality is None:
        status = item.get("status")
        quality = {
            "status": status,
            "verified": bool(verified) and status == "reconciled",
            "coverage": ("missing" if status == "incomplete"
                         else "rejected" if status == "rejected"
                         else "observed"),
            "reconciliation": item.get("reconciliation"),
        }
    body["denominator"] = denominator
    body["quality"] = quality
    body["availabilityAssumption"] = assumption
    dynamic_keys = {"sourceRevision", "revisionId", "extractedAt", "verified",
                    "backdated"}
    provenance = body.get("provenance")
    if not isinstance(provenance, dict):
        provenance = {}
    provenance = {k: v for k, v in provenance.items()
                  if k not in {"source", "sourceRevision", "revisionId",
                               "observationType", "availabilityAssumption",
                               "denominator", "quality", "extractedAt",
                               "verified", "backdated"}}
    provenance.update({
        "source": source_text,
        "observationType": observation_type,
        "availabilityAssumption": assumption,
        "denominator": denominator,
        "quality": quality,
        "extractedAt": observed_text,
        "verified": bool(verified),
    })
    body["provenance"] = provenance
    digest = semantic_digest(body)
    source_revision = "src-" + digest[:24]
    body["sourceRevision"] = source_revision
    body["provenance"]["sourceRevision"] = source_revision
    return body, digest, source_revision, assumption


def _body_to_unpacked(body):
    if isinstance(body, dict):
        return body
    try:
        return unpack(body)
    except Exception:
        try:
            return unpack(bytes(body))
        except Exception:
            return {}


# ---------------------------------------------------------------------------
# Writer

def _load_state(db, keys):
    """Load current rows, revisions, metadata and coverage for batch keys.

    ``keys`` is a set of ``(game, feature_version)`` tuples.  Loading the
    (small, compact) closing tables in full keeps batch validation atomic and
    fast for archive-sized imports; SQLite scans ~2k rows.
    """
    currents = {}
    keys = {(str(game), str(version)) for game, version in keys}
    for row in db.execute(
            "SELECT game,feature_version,date,season,status,reason,branch,"
            "available_from,observed_at,source,body FROM closing_evidence"):
        key = (str(row[0]), str(row[1]))
        if key in keys:
            currents[key] = {
                "game": key[0], "feature_version": key[1],
                "date": row[2], "season": row[3], "status": row[4],
                "reason": row[5], "branch": row[6],
                "available_from": row[7], "observed_at": row[8],
                "source": row[9], "body": bytes(row[10]),
            }
    revisions = {}
    try:
        revision_rows = list(db.execute(
            "SELECT game,feature_version,date,season,status,reason,branch,"
            "available_from,observed_at,source,body,known_from,known_until,"
            "source_revision,observation_type,availability_assumption,"
            "revision_id,body_sha256,verified,backdated,legacy_blank,"
            "denominator,quality FROM closing_evidence_revisions"))
    except sqlite3.Error:
        revision_rows = []
    for row in revision_rows:
        key = (str(row[0]), str(row[1]))
        if key not in keys:
            continue
        revisions.setdefault(key, {})[normalize_known_from(row[11])] = {
            "game": key[0], "feature_version": key[1], "date": row[2],
            "season": row[3], "status": row[4], "reason": row[5],
            "branch": row[6], "available_from": row[7],
            "observed_at": row[8], "source": row[9], "body": bytes(row[10]),
            "known_from": normalize_known_from(row[11]),
            "known_until": normalize_known_from(row[12]),
            "source_revision": row[13], "observation_type": row[14],
            "availability_assumption": row[15], "revision_id": row[16],
            "body_sha256": row[17], "verified": bool(row[18]),
            "backdated": bool(row[19]), "legacy_blank": bool(row[20]),
            "denominator": json.loads(row[21]) if row[21] else None,
            "quality": json.loads(row[22]) if row[22] else None,
        }
    metas = {}
    try:
        meta_rows = list(db.execute(
            "SELECT game,feature_version,known_from,known_until,date,season,"
            "status,reason,branch,available_from,observed_at,body_sha256,"
            "revision_id,source,source_revision,observation_type,"
            "availability_assumption,verified,backdated,legacy_blank,"
            "denominator,quality FROM closing_evidence_meta"))
    except sqlite3.Error:
        meta_rows = []
    for row in meta_rows:
        key = (str(row[0]), str(row[1]))
        if key not in keys:
            continue
        metas[(key[0], key[1], normalize_known_from(row[2]))] = {
            "known_from": normalize_known_from(row[2]),
            "known_until": normalize_known_from(row[3]) if row[3] else None,
            "date": row[4], "season": row[5], "status": row[6],
            "reason": row[7], "branch": row[8], "available_from": row[9],
            "observed_at": row[10], "body_sha256": row[11],
            "revision_id": row[12], "source": row[13],
            "source_revision": row[14], "observation_type": row[15],
            "availability_assumption": row[16], "verified": bool(row[17]),
            "backdated": bool(row[18]), "legacy_blank": bool(row[19]),
            "denominator": json.loads(row[20]) if row[20] else None,
            "quality": json.loads(row[21]) if row[21] else None,
        }
    coverage = {}
    try:
        for game, feature_version, first in db.execute(
                "SELECT game,feature_version,first_known_from "
                "FROM closing_evidence_coverage"):
            key = (str(game), str(feature_version))
            if key in keys:
                coverage[key] = normalize_known_from(first)
    except sqlite3.Error:
        pass
    return currents, revisions, metas, coverage





def _row_tuple_from_body(body, *, issued, source):
    return (
        str(body.get("game")), str(body.get("featureVersion")),
        body.get("date"), body.get("season"),
        body.get("status") or "unknown", body.get("reason"),
        body.get("branch"), issued, issued,
        source or body.get("source") or DEFAULT_SOURCE, pack(body),
    )


def _revision_tuple(row, *, known_from, known_until, digest,
                    source_revision, observation_type,
                    availability_assumption, revision_id,
                    verified, backdated, legacy_blank, denominator, quality,
                    source, body):
    return (
        str(row["game"]), str(row["feature_version"]), row.get("date"),
        row.get("season"), row.get("status") or "unknown",
        row.get("reason"), row.get("branch"),
        row.get("available_from") or known_from,
        row.get("observed_at") or known_from,
        source or row.get("source") or DEFAULT_SOURCE, body,
        known_from, known_until, source_revision, observation_type,
        availability_assumption, revision_id, digest,
        1 if verified else 0, 1 if backdated else 0,
        1 if legacy_blank else 0,
        json.dumps(denominator, sort_keys=True) if denominator is not None else None,
        json.dumps(quality, sort_keys=True) if quality is not None else None,
    )


def _meta_tuple(game, feature_version, known_from, known_until, date, season,
                status, reason, branch, available_from, observed_at, digest,
                revision_id, source, source_revision, observation_type,
                availability_assumption, verified, backdated, legacy_blank,
                denominator, quality, recorded_at):
    return (
        str(game), str(feature_version), known_from, known_until, date, season,
        status, reason, branch, available_from, observed_at, digest,
        revision_id, source, source_revision, observation_type,
        availability_assumption, 1 if verified else 0,
        1 if backdated else 0, 1 if legacy_blank else 0,
        json.dumps(denominator, sort_keys=True) if denominator is not None else None,
        json.dumps(quality, sort_keys=True) if quality is not None else None,
        recorded_at,
    )


_META_UPSERT = """INSERT INTO closing_evidence_meta
    (game,feature_version,known_from,known_until,date,season,status,reason,
     branch,available_from,observed_at,body_sha256,revision_id,source,
     source_revision,observation_type,availability_assumption,verified,
     backdated,legacy_blank,denominator,quality,recorded_at)
    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    ON CONFLICT(game,feature_version,known_from) DO UPDATE SET
      known_until=excluded.known_until,
      date=excluded.date, season=excluded.season, status=excluded.status,
      reason=excluded.reason, branch=excluded.branch,
      available_from=excluded.available_from, observed_at=excluded.observed_at,
      body_sha256=excluded.body_sha256, revision_id=excluded.revision_id,
      source=excluded.source, source_revision=excluded.source_revision,
      observation_type=excluded.observation_type,
      availability_assumption=excluded.availability_assumption,
      verified=excluded.verified, backdated=excluded.backdated,
      legacy_blank=excluded.legacy_blank, denominator=excluded.denominator,
      quality=excluded.quality, recorded_at=excluded.recorded_at
    WHERE closing_evidence_meta.body_sha256=excluded.body_sha256
       OR closing_evidence_meta.known_until IS NULL
       OR excluded.known_until IS NOT NULL"""


def _record_conflict(db, *, game, feature_version, known_from,
                     existing_body, incoming_body, existing_source,
                     incoming_source, resolution, detail, recorded_at):
    existing_digest = body_sha256(existing_body) if existing_body is not None else None
    incoming_digest = body_sha256(incoming_body) if incoming_body is not None else None
    db.execute(
        """INSERT INTO closing_evidence_conflicts
           (game,feature_version,known_from,existing_sha256,incoming_sha256,
            existing_body,incoming_body,existing_source,incoming_source,
            resolution,detail,recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (str(game), str(feature_version), normalize_known_from(known_from),
         existing_digest, incoming_digest,
         pack(existing_body) if isinstance(existing_body, dict) else existing_body,
         pack(incoming_body) if isinstance(incoming_body, dict) else incoming_body,
         existing_source, incoming_source, resolution, detail, recorded_at))


def _record_rejection(db, *, game, feature_version, known_from,
                      current_known_from, incoming_body, source,
                      observation_type, reason, detail, recorded_at):
    digest = body_sha256(incoming_body) if incoming_body is not None else None
    db.execute(
        """INSERT INTO closing_evidence_rejections
           (game,feature_version,known_from,current_known_from,
            incoming_sha256,incoming_body,source,observation_type,reason,
            detail,recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (str(game), str(feature_version), normalize_known_from(known_from),
         normalize_known_from(current_known_from) if current_known_from is not None else None,
         digest, pack(incoming_body) if isinstance(incoming_body, dict) else incoming_body,
         source, observation_type, reason, detail, recorded_at))


def record_exception_audit(db, error, *, recorded_at=None):
    """Persist conflict/rejection audit evidence after a caller rolled back."""
    stamp = recorded_at or _utc_now()
    if isinstance(error, ClosingEvidenceConflictError):
        _record_conflict(
            db, game=error.game, feature_version=error.feature_version,
            known_from=error.known_from,
            existing_body=error.existing_body, incoming_body=error.incoming_body,
            existing_source=error.existing_source,
            incoming_source=error.incoming_source,
            resolution=error.resolution or "rejected_same_timestamp_conflict",
            detail=error.detail, recorded_at=stamp)
        return True
    if isinstance(error, ClosingEvidenceBackdatedError):
        _record_rejection(
            db, game=error.game, feature_version=error.feature_version,
            known_from=error.known_from,
            current_known_from=error.current_known_from,
            incoming_body=error.incoming_body, source=error.source,
            observation_type=getattr(error, "observation_type", None),
            reason=error.reason or "unverified_backdated_import",
            detail=error.detail, recorded_at=stamp)
        return True
    return False


def save_closing_evidence(db, evidence, issued, *, source=None,
                          observed_at=None, observation_type="observed_archive_import",
                          verified_backdated=False,
                          availability_assumption=None,
                          expected_feature_version=None,
                          denominator=None, quality=None,
                          dry_run=False,
                          label_unverified_backdated=False,
                          return_details=False):
    """Append/replace closing evidence versions atomically.

    Exact duplicate observations (same semantic extraction body) are
    idempotent no-ops and preserve the original observation timestamps.
    Forward corrections close the prior current version into
    ``closing_evidence_revisions`` and update the compatibility current row.
    Same-timestamp differing bodies are rejected with persisted conflict audit
    evidence; unverified backdated observations are rejected (or recorded as
    labelled rejections when ``label_unverified_backdated`` is true); verified
    backdated observations are inserted as historical intervals without
    replacing the newer current version.
    """
    from . import closing as closing_model
    expected = (expected_feature_version
                if expected_feature_version is not None
                else closing_model.CLOSING_FEATURE_VERSION)
    stamp = issued if issued is not None else observed_at
    issued_canonical = canonical_timestamp(stamp, label="issued")
    observed_canonical = (canonical_timestamp(observed_at, label="observedAt")
                          if observed_at is not None else issued_canonical)
    verified_source = _is_verified_source(source, verified_backdated)
    recorded_at = _utc_now()
    source_default = source or closing_model.CLOSING_SOURCE

    # Validate and dedupe the whole batch before mutating anything.
    batch = {}
    order = []
    skipped = 0
    duplicates_in_batch = 0
    conflicts_in_batch = []
    for raw in evidence or ():
        if not isinstance(raw, dict):
            skipped += 1
            continue
        version = raw.get("featureVersion")
        if expected is not None and version != expected:
            skipped += 1
            continue
        game = str(raw.get("game"))
        if not game or game == "None":
            skipped += 1
            continue
        body, digest, source_revision, assumption = normalize_evidence_item(
            raw, source=source_default, observed=issued_canonical,
            observation_type=observation_type, verified=verified_source,
            availability_assumption=availability_assumption,
            denominator=denominator, quality=quality)
        body["provenance"]["observedAt"] = observed_canonical
        body["provenance"]["availableFrom"] = observed_canonical
        body["observedAt"] = issued_canonical
        body["availableFrom"] = issued_canonical
        body["knownFrom"] = issued_canonical
        digest = semantic_digest(body)
        source_revision = "src-" + digest[:24]
        body["sourceRevision"] = source_revision
        body["provenance"]["sourceRevision"] = source_revision
        key = (game, str(version))
        item = {
            "key": key, "body": body, "digest": digest,
            "sourceRevision": source_revision,
            "source": source_default,
            "observationType": observation_type,
            "availabilityAssumption": assumption,
            "denominator": body.get("denominator"),
            "quality": body.get("quality"),
        }
        if key in batch:
            if batch[key]["digest"] == digest:
                duplicates_in_batch += 1
                continue
            existing = batch[key]
            conflicts_in_batch.append({
                "game": key[0], "feature_version": key[1],
                "known_from": issued_canonical,
                "existing_body": existing["body"], "incoming_body": body,
                "existing_source": existing["source"],
                "incoming_source": source_default,
                "resolution": "rejected_batch_conflict",
                "detail": "duplicate game/featureVersion with differing bodies in one batch",
            })
            continue
        batch[key] = item
        order.append(key)

    if conflicts_in_batch:
        first = conflicts_in_batch[0]
        error = ClosingEvidenceConflictError(
            f"closing evidence batch contains differing bodies for "
            f"{first['game']}/{first['feature_version']} at {issued_canonical}",
            game=first["game"], feature_version=first["feature_version"],
            known_from=issued_canonical,
            existing_sha256=body_sha256(first["existing_body"]),
            incoming_sha256=body_sha256(first["incoming_body"]),
            existing_body=first["existing_body"],
            incoming_body=first["incoming_body"],
            existing_source=first["existing_source"],
            incoming_source=first["incoming_source"],
            resolution=first["resolution"], detail=first["detail"])
        if not dry_run:
            for conflict in conflicts_in_batch:
                _record_conflict(
                    db, game=conflict["game"],
                    feature_version=conflict["feature_version"],
                    known_from=conflict["known_from"],
                    existing_body=conflict["existing_body"],
                    incoming_body=conflict["incoming_body"],
                    existing_source=conflict["existing_source"],
                    incoming_source=conflict["incoming_source"],
                    resolution=conflict["resolution"],
                    detail=conflict["detail"], recorded_at=recorded_at)
        raise error

    currents, revisions, metas, coverage = _load_state(db, set(batch))
    actions = {
        "currentUpserts": [], "revisionInserts": [],
        "revisionUntilUpdates": [], "metaUpserts": [], "coverageUpserts": {},
        "conflicts": [], "rejections": [],
    }
    summary = {
        "contractVersion": CONTRACT_VERSION,
        "evidenceVersion": EVIDENCE_VERSION,
        "issued": issued_canonical,
        "source": source_default,
        "observationType": observation_type,
        "availabilityAssumption": availability_assumption or DEFAULT_AVAILABILITY_ASSUMPTION,
        "dryRun": bool(dry_run),
        "inserted": 0, "corrected": 0, "unchanged": 0,
        "duplicates": duplicates_in_batch, "backdated": 0,
        "rejected": 0, "conflicts": 0, "skipped": skipped,
    }
    details = []

    def cap_add(key, kind, extra=None):
        row = {"game": key[0], "featureVersion": key[1], "action": kind}
        if extra:
            row.update(extra)
        details.append(row)

    for key in order:
        item = batch[key]
        game, feature_version = key
        body = item["body"]
        digest = item["digest"]
        current = currents.get(key)
        key_revisions = revisions.get(key, {})
        key_metas = {start: meta for (mg, mv, start), meta in metas.items()
                     if (mg, mv) == key}
        cur_start = None
        if current is not None:
            open_starts = [start for start, meta in key_metas.items()
                           if meta.get("known_until") is None]
            if open_starts:
                cur_start = max(open_starts, key=_epoch_key)
            else:
                raw = current.get("observed_at") or current.get("available_from")
                try:
                    cur_start = normalize_known_from(raw)
                except Exception:
                    cur_start = ""

        versions = {}
        for start, rev in key_revisions.items():
            try:
                rev_body = _body_to_unpacked(rev["body"])
            except Exception:
                rev_body = {}
            versions[start] = {
                "type": "revision", "record": rev, "body": rev_body,
                "digest": rev.get("body_sha256") or semantic_digest(rev_body),
                "source": rev.get("source") or DEFAULT_SOURCE,
            }
        if current is not None:
            try:
                current_body = _body_to_unpacked(current["body"])
            except Exception:
                current_body = {}
            current_digest = semantic_digest(current_body)
            current_meta = key_metas.get(cur_start) or {}
            versions[cur_start] = {
                "type": "current", "record": current, "body": current_body,
                "digest": current_meta.get("body_sha256") or current_digest,
                "source": current.get("source") or current_meta.get("source")
                or DEFAULT_SOURCE,
            }

        same_start = versions.get(issued_canonical)
        if same_start is not None:
            if same_start["digest"] == digest:
                summary["unchanged"] += 1
                summary["duplicates"] += 1
                cap_add(key, "unchanged", {"knownFrom": issued_canonical,
                                            "revisionId": None})
                continue
            actions["conflicts"].append({
                "game": game, "feature_version": feature_version,
                "known_from": issued_canonical,
                "existing_body": same_start["body"], "incoming_body": body,
                "existing_source": same_start.get("source"),
                "incoming_source": item["source"],
                "resolution": "rejected_same_timestamp_conflict",
                "detail": "differing body already issued at this timestamp",
            })
            cap_add(key, "conflict", {"knownFrom": issued_canonical})
            continue

        if current is None and not key_revisions:
            # New game/version observation.
            body_tuple = _row_tuple_from_body(body, issued=issued_canonical,
                                              source=item["source"])
            revision_id = make_revision_id(game, feature_version,
                                           issued_canonical, digest)
            actions["currentUpserts"].append(body_tuple)
            actions["metaUpserts"].append(_meta_tuple(
                game, feature_version, issued_canonical, None, body.get("date"),
                body.get("season"), body.get("status"), body.get("reason"),
                body.get("branch"), issued_canonical, issued_canonical, digest,
                revision_id, item["source"], item["sourceRevision"],
                item["observationType"], item["availabilityAssumption"],
                True, False, False, item["denominator"], item["quality"],
                recorded_at))
            actions["coverageUpserts"][key] = issued_canonical
            summary["inserted"] += 1
            cap_add(key, "inserted", {"knownFrom": issued_canonical,
                                      "revisionId": revision_id})
            continue

        if current is None:
            # Revisions present but no current row: treat current as latest.
            latest_start = max(versions, key=_epoch_key)
            if _epoch_key(issued_canonical) > _epoch_key(latest_start):
                body_tuple = _row_tuple_from_body(body, issued=issued_canonical,
                                                  source=item["source"])
                revision_id = make_revision_id(game, feature_version,
                                               issued_canonical, digest)
                actions["currentUpserts"].append(body_tuple)
                actions["metaUpserts"].append(_meta_tuple(
                    game, feature_version, issued_canonical, None,
                    body.get("date"), body.get("season"), body.get("status"),
                    body.get("reason"), body.get("branch"), issued_canonical,
                    issued_canonical, digest, revision_id, item["source"],
                    item["sourceRevision"], item["observationType"],
                    item["availabilityAssumption"], True, False, False,
                    item["denominator"], item["quality"], recorded_at))
                first = coverage.get(key)
                if first is None or _epoch_key(issued_canonical) < _epoch_key(first):
                    first = issued_canonical
                actions["coverageUpserts"][key] = first
                summary["inserted"] += 1
                cap_add(key, "inserted", {"knownFrom": issued_canonical,
                                          "revisionId": revision_id})
                continue
            if not verified_source:
                if label_unverified_backdated:
                    actions["rejections"].append({
                        "game": game, "feature_version": feature_version,
                        "known_from": issued_canonical,
                        "current_known_from": latest_start,
                        "body": body, "source": item["source"],
                        "observation_type": item["observationType"],
                    })
                    summary["rejected"] += 1
                    cap_add(key, "rejected_backdated", {"knownFrom": issued_canonical})
                    continue
                actions["rejections"].append({
                    "game": game, "feature_version": feature_version,
                    "known_from": issued_canonical,
                    "current_known_from": latest_start,
                    "body": body, "source": item["source"],
                    "observation_type": item["observationType"],
                })
                cap_add(key, "rejected_backdated", {"knownFrom": issued_canonical})
                continue
            # Verified backdated vintage against revisions-only entity.
            successor_starts = [s for s in versions
                                if _epoch_key(issued_canonical) < _epoch_key(s)]
            successor = (min(successor_starts, key=_epoch_key)
                         if successor_starts else latest_start)
            predecessor_starts = [s for s in versions
                                  if _epoch_key(s) < _epoch_key(issued_canonical)]
            predecessor = (max(predecessor_starts, key=_epoch_key)
                           if predecessor_starts else None)
            revision_id = make_revision_id(game, feature_version,
                                           issued_canonical, digest)
            actions["revisionInserts"].append(_revision_tuple(
                {"game": game, "feature_version": feature_version,
                 "date": body.get("date"), "season": body.get("season"),
                 "status": body.get("status") or "unknown",
                 "reason": body.get("reason"), "branch": body.get("branch"),
                 "available_from": issued_canonical,
                 "observed_at": issued_canonical, "source": item["source"]},
                known_from=issued_canonical, known_until=successor,
                digest=digest, source_revision=item["sourceRevision"],
                observation_type=item["observationType"],
                availability_assumption=item["availabilityAssumption"],
                revision_id=revision_id, verified=True, backdated=True,
                legacy_blank=False, denominator=item["denominator"],
                quality=item["quality"], source=item["source"], body=pack(body)))
            if predecessor is not None:
                actions["revisionUntilUpdates"].append({
                    "game": game, "feature_version": feature_version,
                    "known_from": predecessor, "known_until": issued_canonical,
                    "date": versions[predecessor]["record"].get("date"),
                    "digest": versions[predecessor]["digest"],
                    "legacy_meta": key_metas.get(predecessor),
                })
            actions["metaUpserts"].append(_meta_tuple(
                game, feature_version, issued_canonical, successor,
                body.get("date"), body.get("season"), body.get("status"),
                body.get("reason"), body.get("branch"), issued_canonical,
                issued_canonical, digest, revision_id, item["source"],
                item["sourceRevision"], item["observationType"],
                item["availabilityAssumption"], True, True, False,
                item["denominator"], item["quality"], recorded_at))
            first = coverage.get(key, latest_start)
            if _epoch_key(issued_canonical) < _epoch_key(first):
                first = issued_canonical
            actions["coverageUpserts"][key] = first
            summary["backdated"] += 1
            cap_add(key, "backdated", {"knownFrom": issued_canonical,
                                       "revisionId": revision_id})
            continue

        # Normal current row exists.
        if _epoch_key(cur_start) < _epoch_key(issued_canonical):
            current_body = versions[cur_start]["body"]
            current_digest = versions[cur_start]["digest"]
            if current_digest == digest:
                summary["unchanged"] += 1
                summary["duplicates"] += 1
                cap_add(key, "unchanged", {"knownFrom": issued_canonical})
                continue
            current_meta = key_metas.get(cur_start) or {}
            existing_revision = key_revisions.get(cur_start)
            if existing_revision is not None:
                if existing_revision.get("body_sha256") not in (None, current_digest):
                    actions["conflicts"].append({
                        "game": game, "feature_version": feature_version,
                        "known_from": cur_start,
                        "existing_body": _body_to_unpacked(existing_revision["body"]),
                        "incoming_body": current_body,
                        "existing_source": existing_revision.get("source"),
                        "incoming_source": current.get("source"),
                        "resolution": "rejected_revision_overwrite_conflict",
                        "detail": "existing revision bytes differ from current row",
                    })
                    cap_add(key, "conflict", {"knownFrom": cur_start})
                    continue
                actions["revisionUntilUpdates"].append({
                    "game": game, "feature_version": feature_version,
                    "known_from": cur_start, "known_until": issued_canonical,
                    "date": current.get("date"), "digest": current_digest,
                    "legacy_meta": key_metas.get(cur_start),
                })
            else:
                actions["revisionInserts"].append(_revision_tuple(
                    {"game": game, "feature_version": feature_version,
                     "date": current.get("date"), "season": current.get("season"),
                     "status": current.get("status") or "unknown",
                     "reason": current.get("reason"),
                     "branch": current.get("branch"),
                     "available_from": cur_start, "observed_at": cur_start,
                     "source": current.get("source") or DEFAULT_SOURCE},
                    known_from=cur_start, known_until=issued_canonical,
                    digest=current_digest,
                    source_revision=(key_metas.get(cur_start) or {}).get("source_revision"),
                    observation_type=(key_metas.get(cur_start) or {}).get("observation_type") or "observed",
                    availability_assumption=(key_metas.get(cur_start) or {}).get("availability_assumption")
                    or DEFAULT_AVAILABILITY_ASSUMPTION,
                    revision_id=(key_metas.get(cur_start) or {}).get("revision_id")
                    or make_revision_id(game, feature_version, cur_start, current_digest),
                    verified=True, backdated=False,
                    legacy_blank=(cur_start == ""),
                    denominator=(key_metas.get(cur_start) or {}).get("denominator"),
                    quality=(key_metas.get(cur_start) or {}).get("quality"),
                    source=current.get("source") or DEFAULT_SOURCE,
                    body=current["body"]))
                actions["metaUpserts"].append(_meta_tuple(
                    game, feature_version, cur_start, issued_canonical,
                    current.get("date"), current.get("season"),
                    current.get("status"), current.get("reason"),
                    current.get("branch"), cur_start, cur_start, current_digest,
                    current_meta.get("revision_id")
                    or make_revision_id(game, feature_version, cur_start, current_digest),
                    current.get("source") or current_meta.get("source")
                    or DEFAULT_SOURCE,
                    current_meta.get("source_revision")
                    or ("src-" + current_digest[:24]),
                    current_meta.get("observation_type") or "observed",
                    current_meta.get("availability_assumption")
                    or DEFAULT_AVAILABILITY_ASSUMPTION, True, False,
                    cur_start == "",
                    current_meta.get("denominator"),
                    current_meta.get("quality"),
                    recorded_at))
            revision_id = make_revision_id(game, feature_version,
                                           issued_canonical, digest)
            body_tuple = _row_tuple_from_body(body, issued=issued_canonical,
                                              source=item["source"])
            actions["currentUpserts"].append(body_tuple)
            actions["metaUpserts"].append(_meta_tuple(
                game, feature_version, issued_canonical, None, body.get("date"),
                body.get("season"), body.get("status"), body.get("reason"),
                body.get("branch"), issued_canonical, issued_canonical, digest,
                revision_id, item["source"], item["sourceRevision"],
                item["observationType"], item["availabilityAssumption"],
                True, False, False, item["denominator"], item["quality"],
                recorded_at))
            first = coverage.get(key)
            if first is None or _epoch_key(cur_start) < _epoch_key(first):
                first = cur_start
            actions["coverageUpserts"][key] = first
            summary["corrected"] += 1
            cap_add(key, "corrected", {"knownFrom": issued_canonical,
                                       "revisionId": revision_id})
            continue

        # Strictly backdated against current row.
        if _epoch_key(issued_canonical) < _epoch_key(cur_start):
            if versions[cur_start]["digest"] == digest:
                summary["unchanged"] += 1
                summary["duplicates"] += 1
                cap_add(key, "unchanged", {"knownFrom": issued_canonical})
                continue
            if not verified_source:
                if label_unverified_backdated:
                    actions["rejections"].append({
                        "game": game, "feature_version": feature_version,
                        "known_from": issued_canonical,
                        "current_known_from": cur_start,
                        "body": body, "source": item["source"],
                        "observation_type": item["observationType"],
                    })
                    summary["rejected"] += 1
                    cap_add(key, "rejected_backdated", {"knownFrom": issued_canonical})
                    continue
                actions["rejections"].append({
                    "game": game, "feature_version": feature_version,
                    "known_from": issued_canonical,
                    "current_known_from": cur_start,
                    "body": body, "source": item["source"],
                    "observation_type": item["observationType"],
                })
                cap_add(key, "rejected_backdated", {"knownFrom": issued_canonical})
                continue
            predecessor_starts = [s for s in versions
                                  if _epoch_key(s) < _epoch_key(issued_canonical)]
            successor_starts = [s for s in versions
                                if _epoch_key(issued_canonical) < _epoch_key(s)]
            predecessor = (max(predecessor_starts, key=_epoch_key)
                           if predecessor_starts else None)
            successor = (min(successor_starts, key=_epoch_key)
                         if successor_starts else cur_start)
            revision_id = make_revision_id(game, feature_version,
                                           issued_canonical, digest)
            actions["revisionInserts"].append(_revision_tuple(
                {"game": game, "feature_version": feature_version,
                 "date": body.get("date"), "season": body.get("season"),
                 "status": body.get("status") or "unknown",
                 "reason": body.get("reason"), "branch": body.get("branch"),
                 "available_from": issued_canonical,
                 "observed_at": issued_canonical, "source": item["source"]},
                known_from=issued_canonical, known_until=successor,
                digest=digest, source_revision=item["sourceRevision"],
                observation_type=item["observationType"],
                availability_assumption=item["availabilityAssumption"],
                revision_id=revision_id, verified=True, backdated=True,
                legacy_blank=False, denominator=item["denominator"],
                quality=item["quality"], source=item["source"], body=pack(body)))
            if predecessor is not None:
                actions["revisionUntilUpdates"].append({
                    "game": game, "feature_version": feature_version,
                    "known_from": predecessor, "known_until": issued_canonical,
                    "date": versions[predecessor]["record"].get("date"),
                    "digest": versions[predecessor]["digest"],
                    "legacy_meta": key_metas.get(predecessor),
                })
            actions["metaUpserts"].append(_meta_tuple(
                game, feature_version, issued_canonical, successor,
                body.get("date"), body.get("season"), body.get("status"),
                body.get("reason"), body.get("branch"), issued_canonical,
                issued_canonical, digest, revision_id, item["source"],
                item["sourceRevision"], item["observationType"],
                item["availabilityAssumption"], True, True, False,
                item["denominator"], item["quality"], recorded_at))
            first = coverage.get(key, cur_start)
            if _epoch_key(issued_canonical) < _epoch_key(first):
                first = issued_canonical
            actions["coverageUpserts"][key] = first
            summary["backdated"] += 1
            cap_add(key, "backdated", {"knownFrom": issued_canonical,
                                       "revisionId": revision_id})
            continue

        # Same canonical instant as an existing current version differing body.
        actions["conflicts"].append({
            "game": game, "feature_version": feature_version,
            "known_from": issued_canonical,
            "existing_body": versions[cur_start]["body"],
            "incoming_body": body,
            "existing_source": versions[cur_start].get("source"),
            "incoming_source": item["source"],
            "resolution": "rejected_same_timestamp_conflict",
            "detail": "differing body already issued at this timestamp",
        })
        cap_add(key, "conflict", {"knownFrom": issued_canonical})

    # Record audit and reject conflicting/unverified batches before mutation.
    if actions["conflicts"] or (
            actions["rejections"] and not label_unverified_backdated):
        if not dry_run:
            for conflict in actions["conflicts"]:
                _record_conflict(
                    db, game=conflict["game"],
                    feature_version=conflict["feature_version"],
                    known_from=conflict["known_from"],
                    existing_body=conflict["existing_body"],
                    incoming_body=conflict["incoming_body"],
                    existing_source=conflict.get("existing_source"),
                    incoming_source=conflict.get("incoming_source"),
                    resolution=conflict["resolution"],
                    detail=conflict.get("detail"), recorded_at=recorded_at)
            for rejection in actions["rejections"]:
                _record_rejection(
                    db, game=rejection["game"],
                    feature_version=rejection["feature_version"],
                    known_from=rejection["known_from"],
                    current_known_from=rejection["current_known_from"],
                    incoming_body=rejection["body"], source=rejection["source"],
                    observation_type=rejection.get("observation_type"),
                    reason="unverified_backdated_import",
                    detail=("backdated observation needs verified_backdated=True "
                            "or an explicit verified source"),
                    recorded_at=recorded_at)
        if actions["conflicts"]:
            first = actions["conflicts"][0]
            summary["conflicts"] = len(actions["conflicts"])
            summary["rejected"] += len(actions["rejections"])
            if return_details:
                summary["details"] = details
            raise ClosingEvidenceConflictError(
                f"conflicting closing_evidence bodies for {first['game']}/"
                f"{first['feature_version']} at {first['known_from']}",
                game=first["game"],
                feature_version=first["feature_version"],
                known_from=first["known_from"],
                existing_sha256=body_sha256(first["existing_body"]),
                incoming_sha256=body_sha256(first["incoming_body"]),
                existing_body=first["existing_body"],
                incoming_body=first["incoming_body"],
                existing_source=first.get("existing_source"),
                incoming_source=first.get("incoming_source"),
                resolution=first["resolution"], detail=first.get("detail"))
        first = actions["rejections"][0]
        summary["rejected"] += len(actions["rejections"])
        if return_details:
            summary["details"] = details
        raise ClosingEvidenceBackdatedError(
            f"unverified backdated closing_evidence observation for "
            f"{first['game']}/{first['feature_version']} at "
            f"{first['known_from']} (current {first['current_known_from']})",
            game=first["game"], feature_version=first["feature_version"],
            known_from=first["known_from"],
            current_known_from=first["current_known_from"],
            incoming_sha256=body_sha256(first["body"]),
            incoming_body=first["body"], source=first["source"])

    if actions["rejections"] and label_unverified_backdated and not dry_run:
        for rejection in actions["rejections"]:
            _record_rejection(
                db, game=rejection["game"],
                feature_version=rejection["feature_version"],
                known_from=rejection["known_from"],
                current_known_from=rejection["current_known_from"],
                incoming_body=rejection["body"], source=rejection["source"],
                observation_type=rejection.get("observation_type"),
                reason="unverified_backdated_labeled_rejection",
                detail=("backdated observation was labelled and skipped; "
                        "use verified_backdated or a verified source to import "
                        "a historical vintage"),
                recorded_at=recorded_at)

    if not dry_run:
        for body_tuple in actions["currentUpserts"]:
            db.execute(
                "INSERT OR REPLACE INTO closing_evidence "
                "(game,feature_version,date,season,status,reason,branch,"
                "available_from,observed_at,source,body) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)", body_tuple)
        for row in actions["revisionInserts"]:
            db.execute(
                "INSERT OR REPLACE INTO closing_evidence_revisions "
                "(game,feature_version,date,season,status,reason,branch,"
                "available_from,observed_at,source,body,known_from,known_until,"
                "source_revision,observation_type,availability_assumption,"
                "revision_id,body_sha256,verified,backdated,legacy_blank,"
                "denominator,quality) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                row)
        for close in actions["revisionUntilUpdates"]:
            updated = db.execute(
                "UPDATE closing_evidence_revisions SET known_until=? "
                "WHERE game=? AND feature_version=? AND known_from=?",
                (close["known_until"], close["game"],
                 close["feature_version"], close["known_from"]))
            if not updated.rowcount:
                # Seed the predecessor into the revisions table if it was a
                # legacy revision that only existed in metadata (should not
                # normally happen; keep bytes from metadata unavailable).
                pass
            legacy = close.get("legacy_meta") or {}
            cursor = db.execute(
                "UPDATE closing_evidence_meta SET known_until=? "
                "WHERE game=? AND feature_version=? AND known_from=?",
                (close["known_until"], close["game"],
                 close["feature_version"], close["known_from"]))
            if not cursor.rowcount and legacy:
                # A legacy current row that is being closed: create metadata.
                row_date = close.get("date")
                digest = close.get("digest") or semantic_digest({})
                db.execute(_META_UPSERT, _meta_tuple(
                    close["game"], close["feature_version"],
                    close["known_from"], close["known_until"], row_date, None,
                    None, None, None, close["known_from"], close["known_from"],
                    digest,
                    make_revision_id(close["game"], close["feature_version"],
                                     close["known_from"], digest),
                    legacy.get("source") or "legacy_pre_a02b",
                    legacy.get("source_revision"), "observed",
                    legacy.get("availability_assumption")
                    or DEFAULT_AVAILABILITY_ASSUMPTION, True, False,
                    close["known_from"] == "", None, None, recorded_at))
        for meta_tuple in actions["metaUpserts"]:
            db.execute(_META_UPSERT, meta_tuple)
        for (game, feature_version), first in actions["coverageUpserts"].items():
            db.execute(
                "INSERT INTO closing_evidence_coverage "
                "(game,feature_version,first_known_from) VALUES (?,?,?) "
                "ON CONFLICT(game,feature_version) DO UPDATE SET "
                "first_known_from=excluded.first_known_from",
                (game, feature_version, first))
    if return_details:
        summary["details"] = details
    return summary


# ---------------------------------------------------------------------------
# As-of resolver and readers

def _row_fields(row, body):
    source = row.get("source") or body.get("source") or DEFAULT_SOURCE
    status = row.get("status") or body.get("status")
    return {
        "date": row.get("date", body.get("date")),
        "season": row.get("season", body.get("season")),
        "status": status,
        "reason": row.get("reason", body.get("reason")),
        "branch": row.get("branch", body.get("branch")),
        "source": source,
    }


class ClosingEvidenceResolver:
    """Single as-of resolver over current and historical closing evidence."""

    def __init__(self, db, feature_version=None):
        self.db = db
        self.feature_version = feature_version
        self.records = {}
        self.coverage = {}
        self.conflicts = []
        self.rejections = []
        self._load()

    def _load(self):
        try:
            current_rows = list(self.db.execute(
                "SELECT game,feature_version,date,season,status,reason,branch,"
                "available_from,observed_at,source,body FROM closing_evidence"))
        except sqlite3.Error:
            current_rows = []
        try:
            revision_rows = list(self.db.execute(
                "SELECT game,feature_version,date,season,status,reason,branch,"
                "available_from,observed_at,source,body,known_from,known_until,"
                "source_revision,observation_type,availability_assumption,"
                "revision_id,body_sha256,verified,backdated,legacy_blank,"
                "denominator,quality FROM closing_evidence_revisions"))
        except sqlite3.Error:
            revision_rows = []
        try:
            meta_rows = list(self.db.execute(
                "SELECT game,feature_version,known_from,known_until,date,season,"
                "status,reason,branch,available_from,observed_at,body_sha256,"
                "revision_id,source,source_revision,observation_type,"
                "availability_assumption,verified,backdated,legacy_blank,"
                "denominator,quality FROM closing_evidence_meta"))
        except sqlite3.Error:
            meta_rows = []
        try:
            coverage_rows = list(self.db.execute(
                "SELECT game,feature_version,first_known_from "
                "FROM closing_evidence_coverage"))
        except sqlite3.Error:
            coverage_rows = []
        try:
            conflicts = list(self.db.execute(
                "SELECT game,feature_version,known_from,existing_sha256,"
                "incoming_sha256,resolution,detail,recorded_at "
                "FROM closing_evidence_conflicts ORDER BY id"))
            self.conflicts = [{
                "game": row[0], "featureVersion": row[1],
                "knownFrom": row[2], "existingSha256": row[3],
                "incomingSha256": row[4], "resolution": row[5],
                "detail": row[6], "recordedAt": row[7]} for row in conflicts]
        except sqlite3.Error:
            self.conflicts = []
        try:
            rejections = list(self.db.execute(
                "SELECT game,feature_version,known_from,current_known_from,"
                "incoming_sha256,source,observation_type,reason,detail,recorded_at "
                "FROM closing_evidence_rejections ORDER BY id"))
            self.rejections = [{
                "game": row[0], "featureVersion": row[1],
                "knownFrom": row[2], "currentKnownFrom": row[3],
                "incomingSha256": row[4], "source": row[5],
                "observationType": row[6], "reason": row[7],
                "detail": row[8], "recordedAt": row[9]} for row in rejections]
        except sqlite3.Error:
            self.rejections = []
        metas = {}
        for row in meta_rows:
            key = (str(row[0]), str(row[1]))
            if self.feature_version is not None and key[1] != str(self.feature_version):
                continue
            metas[(key[0], key[1], normalize_known_from(row[2]))] = {
                "knownUntil": normalize_known_from(row[3]) if row[3] else None,
                "date": row[4], "season": row[5], "status": row[6],
                "reason": row[7], "branch": row[8], "availableFrom": row[9],
                "observedAt": row[10], "bodySha256": row[11],
                "revisionId": row[12], "source": row[13],
                "sourceRevision": row[14], "observationType": row[15],
                "availabilityAssumption": row[16], "verified": bool(row[17]),
                "backdated": bool(row[18]), "legacyBlank": bool(row[19]),
                "denominator": json.loads(row[20]) if row[20] else None,
                "quality": json.loads(row[21]) if row[21] else None,
            }
        for game, feature_version, first in coverage_rows:
            key = (str(game), str(feature_version))
            if self.feature_version is not None and key[1] != str(self.feature_version):
                continue
            self.coverage[key] = normalize_known_from(first)

        def add_record(key, record):
            self.records.setdefault(key, {})[record["knownFromRaw"]] = record

        for (game, feature_version, day, season, status, reason, branch,
             available_from, observed_at, source, body) in current_rows:
            key = (str(game), str(feature_version))
            if self.feature_version is not None and key[1] != str(self.feature_version):
                continue
            try:
                unpacked = _body_to_unpacked(body)
            except Exception:
                unpacked = {}
            open_metas = [(start, meta) for (mg, mv, start), meta in metas.items()
                          if (mg, mv) == key and meta.get("knownUntil") is None]
            if open_metas:
                start_text, meta = max(open_metas, key=lambda item: _epoch_key(item[0]))
            else:
                try:
                    start_text = normalize_known_from(observed_at or available_from)
                except Exception:
                    start_text = ""
                meta = metas.get((key[0], key[1], start_text), {})
            digest = meta.get("bodySha256") or semantic_digest(unpacked)
            fields = _row_fields({
                "date": day, "season": season, "status": status,
                "reason": reason, "branch": branch, "source": source},
                unpacked)
            add_record(key, {
                "current": True, "game": key[0],
                "featureVersion": key[1],
                "knownFromRaw": start_text,
                "knownUntilRaw": None,
                "date": fields["date"], "season": fields["season"],
                "status": fields["status"], "reason": fields["reason"],
                "branch": fields["branch"], "source": fields["source"],
                "sourceRevision": meta.get("sourceRevision")
                or unpacked.get("sourceRevision")
                or ("src-" + digest[:24]),
                "body": unpacked,
                "bodyBytes": bytes(body) if not isinstance(body, dict) else pack(body),
                "bodySha256": digest,
                "revisionId": meta.get("revisionId")
                or make_revision_id(key[0], key[1], start_text, digest),
                "verified": bool(meta.get("verified", True)),
                "backdated": bool(meta.get("backdated", False)),
                "legacyBlank": bool(meta.get("legacyBlank", not bool(start_text))),
                "observationType": meta.get("observationType")
                or unpacked.get("observationType") or "observed",
                "availabilityAssumption": meta.get("availabilityAssumption")
                or unpacked.get("availabilityAssumption")
                or DEFAULT_AVAILABILITY_ASSUMPTION,
                "denominator": meta.get("denominator") or unpacked.get("denominator"),
                "quality": meta.get("quality") or unpacked.get("quality"),
            })
        for (game, feature_version, day, season, status, reason, branch,
             available_from, observed_at, source, body, known_from,
             known_until, source_revision, observation_type,
             availability_assumption, revision_id, digest, verified,
             backdated, legacy_blank, denominator, quality) in revision_rows:
            key = (str(game), str(feature_version))
            if self.feature_version is not None and key[1] != str(self.feature_version):
                continue
            try:
                unpacked = _body_to_unpacked(body)
            except Exception:
                unpacked = {}
            start_text = normalize_known_from(known_from)
            until_text = normalize_known_from(known_until)
            meta = metas.get((key[0], key[1], start_text), {})
            fields = _row_fields({
                "date": day, "season": season, "status": status,
                "reason": reason, "branch": branch, "source": source},
                unpacked)
            add_record(key, {
                "current": False, "game": key[0],
                "featureVersion": key[1],
                "knownFromRaw": start_text,
                "knownUntilRaw": until_text or None,
                "date": fields["date"], "season": fields["season"],
                "status": fields["status"], "reason": fields["reason"],
                "branch": fields["branch"], "source": fields["source"],
                "sourceRevision": source_revision
                or unpacked.get("sourceRevision") or ("src-" + (digest or "")[:24]),
                "body": unpacked,
                "bodyBytes": bytes(body) if not isinstance(body, dict) else pack(body),
                "bodySha256": digest or meta.get("bodySha256")
                or semantic_digest(unpacked),
                "revisionId": revision_id or meta.get("revisionId")
                or make_revision_id(key[0], key[1], start_text,
                                    semantic_digest(unpacked)),
                "verified": bool(verified),
                "backdated": bool(backdated),
                "legacyBlank": bool(legacy_blank),
                "observationType": observation_type
                or meta.get("observationType") or "observed",
                "availabilityAssumption": availability_assumption
                or meta.get("availabilityAssumption")
                or DEFAULT_AVAILABILITY_ASSUMPTION,
                "denominator": (json.loads(denominator) if denominator else None)
                or meta.get("denominator"),
                "quality": (json.loads(quality) if quality else None)
                or meta.get("quality"),
            })

    def keys(self):
        return sorted(self.records)

    def versions(self, game, feature_version=None):
        keys = [key for key in self.records
                if key[0] == str(game)
                and (feature_version is None or key[1] == str(feature_version))]
        if feature_version is None and len(keys) > 1:
            # Deterministic latest feature version if caller did not specify.
            keys.sort(key=lambda key: (key[1],))
        if not keys:
            return []
        if feature_version is None and len(keys) > 1:
            # Prefer the current closing feature version when present.
            from . import closing as closing_model
            preferred = [key for key in keys
                         if key[1] == closing_model.CLOSING_FEATURE_VERSION]
            if preferred:
                keys = preferred
        records = []
        for key in keys:
            records.extend(self.records[key].values())
        records.sort(key=lambda record: (_epoch_key(record["knownFromRaw"]),
                                         record["current"]))
        return records

    def resolve(self, game, as_of, *, feature_version=None, resolver_as_of=None):
        as_of_dt = parse_timestamp(as_of, label="asOf")
        records = self.versions(game, feature_version=feature_version)
        first = None
        if records:
            starts = [self.coverage.get((record["game"], record["featureVersion"]))
                      for record in records]
            starts = [value for value in starts if value is not None]
            if any(record["knownFromRaw"] == "" for record in records):
                first = ""
            elif starts:
                first = min(starts, key=_epoch_key)
        eligible = []
        for record in records:
            start = _optional_timestamp(record["knownFromRaw"]) if record["knownFromRaw"] else None
            if record["knownFromRaw"] == "":
                start = None
            until = _optional_timestamp(record["knownUntilRaw"]) if record["knownUntilRaw"] else None
            if start is not None and start > as_of_dt:
                continue
            if until is not None and as_of_dt >= until:
                continue
            rank = (float("-inf") if start is None else start.timestamp(),
                    1 if record["current"] else 0)
            eligible.append((rank, record))
        result = {
            "game": str(game),
            "asOf": as_of_dt.isoformat(),
            "firstKnownFrom": first,
        }
        if eligible:
            record = max(eligible, key=lambda item: item[0])[1]
            start = _optional_timestamp(record["knownFromRaw"]) if record["knownFromRaw"] else None
            until = _optional_timestamp(record["knownUntilRaw"]) if record["knownUntilRaw"] else None
            result.update({
                "status": STATUS_AVAILABLE,
                "available": True,
                "futureUnknown": False,
                "reason": None,
                "game": record["game"],
                "featureVersion": record["featureVersion"],
                "body": record["body"],
                "bodyBytes": record["bodyBytes"],
                "date": record["date"],
                "season": record["season"],
                "statusValue": record["status"],
                "evidenceStatus": record["status"],
                "evidenceReason": record["reason"],
                "branch": record["branch"],
                "knownFrom": record["knownFromRaw"],
                "knownUntil": record["knownUntilRaw"],
                "knownFromInstant": start.isoformat() if start else None,
                "knownUntilInstant": until.isoformat() if until else None,
                "revisionId": record["revisionId"],
                "bodySha256": record["bodySha256"],
                "source": record["source"],
                "sourceRevision": record["sourceRevision"],
                "verified": record["verified"],
                "legacyBlank": record["legacyBlank"],
                "backdated": record["backdated"],
                "current": record["current"],
                "observationType": record["observationType"],
                "availabilityAssumption": record["availabilityAssumption"],
                "denominator": record["denominator"],
                "quality": record["quality"],
                "interval": {
                    "from": record["knownFromRaw"],
                    "until": record["knownUntilRaw"],
                    "fromInclusive": True,
                    "untilExclusive": True,
                },
            })
            return result
        if records:
            status = STATUS_FUTURE_UNKNOWN
            reason = "first_known_after_as_of"
        else:
            status = STATUS_MISSING
            reason = "no_evidence"
        result.update({
            "status": status,
            "available": False,
            "futureUnknown": status == STATUS_FUTURE_UNKNOWN,
            "reason": reason,
            "body": None, "bodyBytes": None,
            "knownFrom": None, "knownUntil": None,
            "knownFromInstant": None, "knownUntilInstant": None,
            "revisionId": None, "bodySha256": None, "source": None,
            "sourceRevision": None, "verified": False, "legacyBlank": False,
            "backdated": False, "current": False,
            "observationType": None, "availabilityAssumption": None,
            "denominator": None, "quality": None, "interval": None,
            "featureVersion": (feature_version if feature_version is not None
                               else (records[0]["featureVersion"] if records else None)),
        })
        return result

    def history(self, game, *, feature_version=None):
        output = []
        for record in self.versions(game, feature_version=feature_version):
            start = _optional_timestamp(record["knownFromRaw"]) if record["knownFromRaw"] else None
            until = _optional_timestamp(record["knownUntilRaw"]) if record["knownUntilRaw"] else None
            output.append({
                "game": record["game"],
                "featureVersion": record["featureVersion"],
                "knownFrom": record["knownFromRaw"],
                "knownUntil": record["knownUntilRaw"],
                "knownFromInstant": start.isoformat() if start else None,
                "knownUntilInstant": until.isoformat() if until else None,
                "interval": {
                    "from": record["knownFromRaw"],
                    "until": record["knownUntilRaw"],
                    "fromInclusive": True,
                    "untilExclusive": True,
                },
                "date": record["date"],
                "season": record["season"],
                "status": record["status"],
                "reason": record["reason"],
                "branch": record["branch"],
                "bodySha256": record["bodySha256"],
                "revisionId": record["revisionId"],
                "source": record["source"],
                "sourceRevision": record["sourceRevision"],
                "observationType": record["observationType"],
                "availabilityAssumption": record["availabilityAssumption"],
                "denominator": record["denominator"],
                "quality": record["quality"],
                "verified": record["verified"],
                "legacyBlank": record["legacyBlank"],
                "backdated": record["backdated"],
                "current": record["current"],
                "body": record["body"],
                "bodyBytes": record["bodyBytes"],
            })
        return output

    def coverage_rows(self):
        rows = []
        for key in sorted(self.records):
            records = list(self.records[key].values())
            first = self.coverage.get(key)
            if any(record["knownFromRaw"] == "" for record in records):
                first = ""
            elif first is None:
                first = min((record["knownFromRaw"] for record in records),
                            key=_epoch_key)
            rows.append({
                "game": key[0],
                "featureVersion": key[1],
                "firstKnownFrom": first,
                "versionCount": len(records),
                "currentVersionCount": sum(1 for record in records if record["current"]),
                "historicalVersionCount": sum(1 for record in records if not record["current"]),
                "legacyBlankCount": sum(1 for record in records if record["legacyBlank"]),
                "verifiedVersionCount": sum(1 for record in records if record["verified"]),
                "backdatedVersionCount": sum(1 for record in records if record["backdated"]),
                "observationTypes": sorted({str(record["observationType"]) for record in records}),
            })
        return rows

    def report(self):
        from collections import Counter
        records = [record for versions in self.records.values()
                   for record in versions.values()]
        statuses = Counter(record["status"] for record in records)
        branches = Counter(record["branch"] for record in records if record["branch"])
        reasons = Counter(record["reason"] for record in records if record["reason"])
        observation_types = Counter(record["observationType"] for record in records)
        dates = sorted(str(record["date"]) for record in records if record["date"])
        known = sorted(str(record["knownFromRaw"]) for record in records
                       if record["knownFromRaw"])
        return {
            "contractVersion": CONTRACT_VERSION,
            "evidenceVersion": EVIDENCE_VERSION,
            "featureVersion": self.feature_version,
            "games": len(self.records),
            "versions": len(records),
            "currentVersions": sum(1 for record in records if record["current"]),
            "historicalVersions": sum(1 for record in records if not record["current"]),
            "legacyBlankVersions": sum(1 for record in records if record["legacyBlank"]),
            "verifiedVersions": sum(1 for record in records if record["verified"]),
            "backdatedVersions": sum(1 for record in records if record["backdated"]),
            "observationTypes": dict(sorted(observation_types.items())),
            "statusCounts": dict(sorted(statuses.items())),
            "reasonCounts": dict(sorted(reasons.items())),
            "branchCounts": dict(sorted(branches.items())),
            "dateRange": ({"from": dates[0], "to": dates[-1]} if dates else None),
            "knownFromRange": ({"from": known[0], "to": known[-1]} if known else None),
            "conflicts": len(self.conflicts),
            "rejections": len(self.rejections),
            "conflictRows": self.conflicts[:100],
            "rejectionRows": self.rejections[:100],
            "migration": migration_status(self.db),
        }


def resolve_closing_evidence(db, game, as_of, *, feature_version=None):
    return ClosingEvidenceResolver(db, feature_version=feature_version).resolve(
        game, as_of, feature_version=feature_version)


def closing_evidence_history(db, game, *, feature_version=None):
    return ClosingEvidenceResolver(db, feature_version=feature_version).history(
        game, feature_version=feature_version)


def closing_evidence_at(db, as_of, *, game=None, feature_version=None,
                        status=None, episode_status=None):
    """Return latest eligible closing evidence per game at ``as_of``.

    ``status`` / ``episode_status`` optionally filter on the evidence status
    (``reconciled``, ``rejected`` or ``incomplete``).  This is a read-only
    cutoff reader; it never fits or refreshes.
    """
    canonical = canonical_timestamp(as_of, label="asOf")
    resolver = ClosingEvidenceResolver(db, feature_version=feature_version)
    games = sorted({key[0] for key in resolver.keys()
                    if feature_version is None or key[1] == str(feature_version)})
    if game is not None:
        games = [str(game)] if str(game) in games else []
    rows = []
    filter_status = status if status is not None else episode_status
    for item in games:
        resolved = resolver.resolve(item, canonical,
                                    feature_version=feature_version)
        if not resolved.get("available"):
            continue
        if filter_status is not None and resolved.get("evidenceStatus") != filter_status:
            continue
        rows.append(resolved)
    return rows


def closing_evidence_coverage(db, *, feature_version=None):
    return ClosingEvidenceResolver(db, feature_version=feature_version).coverage_rows()


def closing_evidence_report(db, *, feature_version=None):
    return ClosingEvidenceResolver(db, feature_version=feature_version).report()


# Compatibility alias names for consumers (A13b/A01 handoff).
save_evidence = save_closing_evidence
Resolver = ClosingEvidenceResolver


# Public seam for A13b/A02a/A01.
PERSISTENCE_HOOK = {
    "contractVersion": CONTRACT_VERSION,
    "evidenceVersion": EVIDENCE_VERSION,
    "storeVersion": STORE_VERSION,
    "migration": MIGRATION_NAME,
    "table": "closing_evidence",
    "revisionTable": "closing_evidence_revisions",
    "metaTable": "closing_evidence_meta",
    "writer": "closing_revisions.save_closing_evidence",
    "resolver": "closing_revisions.ClosingEvidenceResolver",
    "cutoffReaders": [
        "closing_revisions.resolve_closing_evidence",
        "closing_revisions.closing_evidence_at",
        "closing_revisions.closing_evidence_history",
    ],
    "identity": "game, feature_version, canonical_utc_known_from",
    "provenanceFields": [
        "source", "sourceRevision", "revisionId", "bodySha256",
        "observationType", "availabilityAssumption", "denominator", "quality",
        "verified", "backdated", "legacyBlank",
    ],
    "rules": [
        "actual import observation time is known_from; never the game date",
        "exact semantic duplicates are idempotent and preserve timestamps",
        "same-timestamp differing bodies reject with conflict audit",
        "unverified backdated imports reject or are labelled as rejected",
        "verified backdated vintages split intervals without replacing current",
        "prior revision bytes are never rewritten",
    ],
}
