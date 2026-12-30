"""Durable append-only feature revisions, cutoff resolver and migration.

A13b owns the feature-revision slice of the corrective audit: closing evidence,
opportunity features, and advanced player/team features.  Existing physical
legacy tables remain in place (tests and older snapshots read them directly);
this module adds compact sidecar tables that preserve every distinct
observation as a nonoverlapping UTC validity interval, audit conflicts and
rejected backdated imports, and expose one shared as-of resolver for current,
historical, lookup, profile and replay readers.

Key semantics
-------------
* Canonical UTC timestamps.  A date-only reader cutoff covers the whole UTC
  calendar day; explicit timestamps are compared as instants (any offset/Z
  spelling of the same instant resolves identically).
* ``available_from`` is inclusive and ``available_until`` is exclusive.
* Exact duplicate imports are idempotent.  Differing bodies at the same
  canonical timestamp are rejected explicitly and written to
  ``feature_revision_conflicts`` without overwriting issued evidence.
* An import older than an existing version is a backdated import.  It is
  rejected (``feature_revision_rejections``) unless
  ``verified_backdated=True`` or an explicit verified source name is used; a
  verified backdated vintage is inserted into its matching interval without
  replacing the newer current version.
* Next-day-noon default availability (the historical archive proxy) is
  labelled ``next_day_default_proxy`` / ``date_level_approximation`` and
  ``retrospective_approximation=1``.  It is never represented as a verified
  observation.  Migrated pre-A13b rows are marked ``legacy=1`` with explicit
  evidence quality.
* A changed record observed later than its default proxy is saved at the
  actual observation/correction availability (or caller supplied availability)
  rather than replacing the earlier interval.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
from datetime import date, datetime, timedelta, timezone

FEATURE_REVISION_STORE_VERSION = 1
FEATURE_REVISION_MIGRATION = "a13b_feature_revisions_v1"
CONTRACT_VERSION = "a13b-feature-revisions-1"

CLOSING = "closing"
OPPORTUNITY = "opportunity"
ADVANCED_PLAYER = "advanced_player"
ADVANCED_TEAM = "advanced_team"
FEATURE_KINDS = (CLOSING, OPPORTUNITY, ADVANCED_PLAYER, ADVANCED_TEAM)

# D30: advanced feature legacy tables and uniform compact-input protection.
ADVANCED_TABLES = {
    ADVANCED_PLAYER: "player_advanced_features",
    ADVANCED_TEAM: "team_advanced_features",
}
ADVANCED_TABLE_KINDS = {table: kind for kind, table in ADVANCED_TABLES.items()}

STATUS_AVAILABLE = "available"
STATUS_FUTURE_UNKNOWN = "future_unknown"
STATUS_EXPIRED = "expired"
STATUS_MISSING = "missing"

REASON_FIRST_KNOWN_AFTER_CUTOFF = "first_known_after_as_of"
REASON_HISTORICAL_REVISION_EXPIRED = "historical_revision_expired"
REASON_NO_EVIDENCE = "no_evidence"

EVIDENCE_QUALITIES = frozenset({
    "recorded_observation",
    "verified_publication",
    "verified_source_artifact",
    "derived_conservative_bound",
    "date_level_approximation",
    "unknown",
})
AUTHORITATIVE_EVIDENCE_QUALITIES = frozenset({
    "recorded_observation", "verified_publication", "verified_source_artifact",
})
VERIFIED_SOURCE_NAMES = {
    "verified_backdated", "verified_source_vintage",
    "verified_backdated_source", "verified_publication",
}

# Presentation/provenance keys injected by readers (or copied from a loaded
# record by callers).  They are never part of the immutable semantic body.
DERIVED_KEYS = frozenset({
    "_availableFromStored", "_revisionId", "_bodySha256", "_featureRevision",
    "evidenceQuality", "evidence_quality", "legacyEvidence", "legacy_evidence",
    "retrospectiveApproximation", "retrospective_approximation",
    "availabilityBasis", "availability_basis", "revisionId", "revision_id",
    "bodySha256", "body_sha256", "verifiedBackdated", "verified_backdated",
    "revisionInterval", "revision_interval", "availableUntil",
    "available_until", "knownUntil", "known_until", "firstKnownFrom",
    "first_known_from", "currentRevision", "current_revision",
    "revisionStatus", "revision_status", "revisionSource", "revision_source",
    "sourceRevisionId",
})
BODY_TIMESTAMP_KEYS = (
    "availableFrom", "observedAt", "computedAt", "publishedAt", "knownFrom",
    "issuedAt", "publishedAtUtc", "observedPublicationAt",
    "correctionObservedAt", "sourceObservedAt", "observed_at",
    "computed_at", "available_from",
)
# Derivation/observation trace timestamps are kept in the immutable stored body
# and columns, but do not make an otherwise identical feature a new revision.
IDENTITY_IGNORED_KEYS = frozenset({"computedAt", "observedAt", "computed_at",
                                   "observed_at",
                                   # A11b PBP-Stats projection metadata derived
                                   # from the current revision set; re-importing
                                   # the same observation after more revisions
                                   # exist must not look like a body conflict.
                                   "revisionIndex", "revisionsForGamePlayer",
                                   "supersedesAvailableFrom"})


class FeatureRevisionError(ValueError):
    """Base class for explicit revision-store rejections."""


class FeatureRevisionConflictError(FeatureRevisionError):
    """Two differing bodies claim the same entity, source and timestamp."""

    def __init__(self, message, *, kind=None, game=None, subject=None,
                 feature_version=None, source=None, known_from=None,
                 existing_sha256=None, incoming_sha256=None,
                 existing_body=None, incoming_body=None,
                 existing_source=None, incoming_source=None,
                 resolution="rejected_same_timestamp_conflict",
                 detail=None):
        super().__init__(message)
        self.kind = kind
        self.game = game
        self.subject = subject
        self.feature_version = feature_version
        self.source = source
        self.known_from = known_from
        self.existing_sha256 = existing_sha256
        self.incoming_sha256 = incoming_sha256
        self.existing_body = existing_body
        self.incoming_body = incoming_body
        self.existing_source = existing_source
        self.incoming_source = incoming_source
        self.resolution = resolution
        self.detail = detail
        # Aliases matching the A13a revision-store exception vocabulary.
        self.available_from = known_from
        self.body_sha256 = incoming_sha256


class FeatureBackdatedRevisionError(FeatureRevisionError):
    """An unverified observation is older than an existing version."""

    def __init__(self, message, *, kind=None, game=None, subject=None,
                 feature_version=None, source=None, known_from=None,
                 current_known_from=None, body_sha256=None,
                 incoming_body=None, source_name=None,
                 reason="unverified_backdated_import", detail=None):
        super().__init__(message)
        self.kind = kind
        self.game = game
        self.subject = subject
        self.feature_version = feature_version
        self.source = source or source_name
        self.known_from = known_from
        self.current_known_from = current_known_from
        self.body_sha256 = body_sha256
        self.incoming_body = incoming_body
        self.reason = reason
        self.detail = detail
        self.available_from = known_from


# Common aliases used by callers/tests mirroring A13a naming.
RevisionConflictError = FeatureRevisionConflictError
BackdatedRevisionError = FeatureBackdatedRevisionError


# ---------------------------------------------------------------------------
# Serialization, timestamps, digests and classification helpers

def pack(value):
    return gzip.compress(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                    allow_nan=False).encode(), compresslevel=4,
                        mtime=0)


def unpack(value):
    return json.loads(gzip.decompress(value))


def _utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_timestamp(value):
    """Parse a timestamp/date into an aware UTC datetime."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    else:
        text = str(value).strip()
        if not text:
            raise ValueError("empty timestamp")
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        if len(text) <= 10:
            dt = datetime.fromisoformat(text + "T00:00:00+00:00")
        else:
            dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def canonical_timestamp(value, label="timestamp"):
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{label} needs an explicit timestamp")
    return parse_timestamp(value).isoformat()


def optional_timestamp(value):
    try:
        if value is None or not str(value).strip():
            return None
        return parse_timestamp(value)
    except (TypeError, ValueError):
        return None


def reader_cutoff(value):
    """Resolve a reader cutoff to an aware UTC datetime.

    Date-only cutoffs cover the whole UTC day (legacy reader compatibility);
    explicit timestamps are exact canonical instants.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, 23, 59, 59,
                        999999, tzinfo=timezone.utc)
    text = str(value).strip()
    if len(text) <= 10:
        d = date.fromisoformat(text[:10])
        return datetime(d.year, d.month, d.day, 23, 59, 59, 999999,
                        tzinfo=timezone.utc)
    return parse_timestamp(text)


def _date_text(value):
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    if not text:
        return None
    try:
        return parse_timestamp(text).date().isoformat()
    except (TypeError, ValueError):
        return text[:10] or None


def next_day_noon(day):
    d = date.fromisoformat(str(day)[:10])
    return (d + timedelta(days=1)).isoformat() + "T12:00:00+00:00"


def _date_end(day):
    d = date.fromisoformat(str(day)[:10])
    return datetime(d.year, d.month, d.day, 23, 59, 59, 999999,
                    tzinfo=timezone.utc)


def _epoch_key(value):
    if value is None or value == "":
        return float("-inf")
    parsed = value if isinstance(value, datetime) else parse_timestamp(value)
    return parsed.timestamp()


def _norm_start(value):
    """Canonical UTC start text; blank legacy vintage sorts earliest."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    try:
        return parse_timestamp(text).isoformat()
    except (TypeError, ValueError):
        return ""


def semantic_body(feature):
    """Return a canonical copy of a feature body without injected metadata."""
    if isinstance(feature, (bytes, bytearray, memoryview)):
        feature = unpack(bytes(feature))
    if not isinstance(feature, dict):
        return feature
    body = {key: value for key, value in feature.items()
            if key not in DERIVED_KEYS and not str(key).startswith("_")}
    for key in BODY_TIMESTAMP_KEYS:
        value = body.get(key)
        if isinstance(value, str) and value.strip():
            try:
                body[key] = parse_timestamp(value).isoformat()
            except (TypeError, ValueError):
                pass
    return body


def _digest_value(body):
    value = semantic_body(body)
    if isinstance(value, dict):
        value = {key: item for key, item in value.items()
                 if key not in IDENTITY_IGNORED_KEYS}
    return value


def body_digest(body):
    """Semantic canonical JSON digest for an unpacked value or packed bytes."""
    value = _digest_value(body)
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def revision_identity(kind, game, subject, feature_version, source,
                      definition_key, available_from, digest):
    material = "|".join((str(kind), str(game), str(subject),
                         str(feature_version), str(source),
                         str(definition_key), _norm_start(available_from),
                         str(digest)))
    return "frev-" + hashlib.sha256(material.encode()).hexdigest()[:24]


def definition_key_for(kind, body, explicit=None):
    if explicit is not None and str(explicit).strip():
        return str(explicit)
    if isinstance(body, dict):
        supplied = body.get("definitionKey") or body.get("definition_key")
        if supplied:
            if isinstance(supplied, (dict, list)):
                encoded = json.dumps(supplied, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()
                return "def-" + hashlib.sha256(encoded).hexdigest()[:16]
            return str(supplied)
    if isinstance(body, dict):
        descriptor = {
            "kind": str(kind),
            "featureVersion": body.get("featureVersion"),
            "source": body.get("source"),
            "provider": body.get("provider"),
            "rowType": body.get("rowType"),
            "units": body.get("units"),
            "denominatorKeys": ([str(k) for k in sorted(body.get("denominators") or {})
                                 if not str(k).startswith("_")] if isinstance(
                    body.get("denominators"), dict) else None),
            "valueKeys": ([str(k) for k in sorted(body.get("values") or {})
                           if not str(k).startswith("_")] if isinstance(
                    body.get("values"), dict) else None),
            "fieldKeys": ([str(k) for k in sorted(body)
                           if k not in DERIVED_KEYS and k not in {
                               "game", "player", "team", "opponent", "date",
                               "observedDate", "observationDate", "season",
                               "computedAt", "observedAt", "availableFrom",
                               "sourceRevision", "supersedesAvailableFrom"}]
                          if kind in (OPPORTUNITY, CLOSING) else None),
        }
    else:
        descriptor = {"kind": str(kind)}
    encoded = json.dumps(descriptor, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode()
    return "def-" + hashlib.sha256(encoded).hexdigest()[:16]


def _record_definition(db, kind, definition_key, body, recorded_at):
    summary = {
        "featureVersion": body.get("featureVersion") if isinstance(body, dict) else None,
        "source": body.get("source") if isinstance(body, dict) else None,
        "provider": body.get("provider") if isinstance(body, dict) else None,
        "rowType": body.get("rowType") if isinstance(body, dict) else None,
        "units": body.get("units") if isinstance(body, dict) else None,
        "denominatorKeys": sorted(
            str(k) for k in (body.get("denominators") or {})
            if not str(k).startswith("_")) if isinstance(
                body, dict) and isinstance(body.get("denominators"), dict) else None,
        "valueKeys": sorted(
            str(k) for k in (body.get("values") or {})
            if not str(k).startswith("_")) if isinstance(
                body, dict) and isinstance(body.get("values"), dict) else None,
    }
    encoded = json.dumps(summary, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode()
    digest = hashlib.sha256(encoded).hexdigest()
    db.execute(
        """INSERT OR IGNORE INTO feature_revision_definitions
           (definition_key,kind,feature_version,source,definition_sha256,
            summary,recorded_at)
           VALUES (?,?,?,?,?,?,?)""",
        (definition_key, kind, str(summary.get("featureVersion") or ""),
         str(summary.get("source") or ""), digest,
         encoded.decode(), recorded_at))


# ---------------------------------------------------------------------------
# Schema

_SIDECAR_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS feature_revisions (
        kind TEXT NOT NULL, game TEXT NOT NULL, subject TEXT NOT NULL,
        feature_version TEXT NOT NULL, source TEXT NOT NULL,
        definition_key TEXT NOT NULL, available_from TEXT NOT NULL,
        available_until TEXT, date TEXT,
        body_sha256 TEXT NOT NULL, revision_id TEXT NOT NULL, body BLOB NOT NULL,
        observed_at TEXT, computed_at TEXT,
        available_basis TEXT NOT NULL, evidence_quality TEXT NOT NULL,
        legacy INTEGER NOT NULL DEFAULT 0,
        retrospective_approximation INTEGER NOT NULL DEFAULT 0,
        verified_backdated INTEGER NOT NULL DEFAULT 0,
        source_revision TEXT, recorded_at TEXT NOT NULL,
        PRIMARY KEY(kind, game, subject, feature_version, source,
                    definition_key, available_from)
      ) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS feature_revisions_entity
        ON feature_revisions(kind, game, subject, feature_version, source,
                             available_from)""",
    """CREATE INDEX IF NOT EXISTS feature_revisions_date
        ON feature_revisions(kind, date)""",
    """CREATE TABLE IF NOT EXISTS feature_revision_conflicts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        kind TEXT NOT NULL, game TEXT NOT NULL, subject TEXT NOT NULL,
        feature_version TEXT, source TEXT, definition_key TEXT,
        known_from TEXT NOT NULL,
        existing_sha256 TEXT, incoming_sha256 TEXT,
        existing_body BLOB, incoming_body BLOB,
        existing_source TEXT, incoming_source TEXT,
        resolution TEXT NOT NULL, detail TEXT, recorded_at TEXT NOT NULL
      )""",
    """CREATE INDEX IF NOT EXISTS feature_revision_conflicts_entity
        ON feature_revision_conflicts(kind, game, subject, known_from)""",
    """CREATE TABLE IF NOT EXISTS feature_revision_rejections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        kind TEXT NOT NULL, game TEXT NOT NULL, subject TEXT NOT NULL,
        feature_version TEXT, source TEXT, definition_key TEXT,
        known_from TEXT NOT NULL, current_known_from TEXT,
        incoming_sha256 TEXT, incoming_body BLOB,
        source_name TEXT, reason TEXT NOT NULL, detail TEXT,
        recorded_at TEXT NOT NULL
      )""",
    """CREATE INDEX IF NOT EXISTS feature_revision_rejections_entity
        ON feature_revision_rejections(kind, game, subject, known_from)""",
    """CREATE TABLE IF NOT EXISTS feature_revision_expirations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        kind TEXT NOT NULL, game TEXT NOT NULL, subject TEXT NOT NULL,
        feature_version TEXT NOT NULL, source TEXT, definition_key TEXT,
        date TEXT, available_from TEXT NOT NULL, available_until TEXT,
        body_sha256 TEXT, revision_id TEXT, reason TEXT NOT NULL,
        pruned_at TEXT NOT NULL, detail TEXT
      )""",
    """CREATE INDEX IF NOT EXISTS feature_revision_expirations_entity
        ON feature_revision_expirations(kind, game, subject, available_from)""",
    """CREATE TABLE IF NOT EXISTS feature_revision_coverage (
        kind TEXT NOT NULL, game TEXT NOT NULL, subject TEXT NOT NULL,
        feature_version TEXT NOT NULL, source TEXT NOT NULL,
        definition_key TEXT NOT NULL,
        first_known_from TEXT NOT NULL, first_available_from TEXT NOT NULL,
        latest_available_from TEXT NOT NULL,
        legacy INTEGER NOT NULL DEFAULT 0,
        retrospective_approximation INTEGER NOT NULL DEFAULT 0,
        updated_at TEXT NOT NULL,
        PRIMARY KEY(kind, game, subject, feature_version, source,
                    definition_key)
      ) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS feature_revision_definitions (
        definition_key TEXT PRIMARY KEY,
        kind TEXT NOT NULL, feature_version TEXT NOT NULL, source TEXT,
        definition_sha256 TEXT, summary TEXT, recorded_at TEXT NOT NULL
      ) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS feature_revision_migrations (
        version INTEGER PRIMARY KEY, name TEXT NOT NULL,
        applied_at TEXT NOT NULL, details TEXT
      )""",
)


def ensure_schema(db):
    """Create feature-revision sidecar tables idempotently."""
    for statement in _SIDECAR_SCHEMA:
        db.execute(statement)


def _table_exists(db, table):
    try:
        return db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (str(table),)).fetchone() is not None
    except sqlite3.Error:
        return False


def _col_exists(db, table, column):
    try:
        return column in {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
    except sqlite3.Error:
        return False


def _columns(db, table):
    try:
        return [row[1] for row in db.execute(
            f"PRAGMA table_info({str(table)})")]
    except sqlite3.Error:
        return []


def _decode_legacy_body(kind, blob):
    if blob is None:
        return None
    try:
        value = json.loads(gzip.decompress(bytes(blob)))
        if isinstance(value, dict):
            return value
    except Exception:
        pass
    if kind in (ADVANCED_PLAYER, ADVANCED_TEAM):
        try:
            from .advanced_stats import _unpack_feature
            value = _unpack_feature(bytes(blob))
            if isinstance(value, dict):
                return value
        except Exception:
            pass
    try:
        value = json.loads(bytes(blob))
        if isinstance(value, dict):
            return value
    except Exception:
        pass
    return None


def _legacy_entity_key(kind, body, *, game, subject, feature_version):
    return (str(kind), str(game), str(subject), str(feature_version or ""))


def _legacy_rows(db, kind):
    """Yield normalized raw rows from the legacy feature tables."""
    if kind == CLOSING:
        if not _table_exists(db, "closing_evidence"):
            return []
        rows = db.execute(
            """SELECT game,feature_version,date,season,status,reason,branch,
                      available_from,observed_at,source,body
               FROM closing_evidence ORDER BY game,feature_version""").fetchall()
        output = []
        for (game, version, day, season, status, reason, branch,
             available_from, observed_at, source, body_blob) in rows:
            body = _decode_legacy_body(kind, body_blob)
            if body is None:
                continue
            output.append({
                "kind": kind, "game": str(game), "subject": "",
                "feature_version": str(version or body.get("featureVersion") or ""),
                "date": _date_text(day or body.get("date")),
                "available_from": available_from, "observed_at": observed_at,
                "computed_at": None, "source": source or body.get("source"),
                "body": body, "legacy_blob": body_blob,
            })
        return output
    if kind == OPPORTUNITY:
        if not _table_exists(db, "opportunity_features"):
            return []
        rows = db.execute(
            """SELECT game,team,date,feature_version,available_from,source,
                      computed_at,body
               FROM opportunity_features ORDER BY game,team,feature_version""").fetchall()
        output = []
        for (game, team, day, version, available_from, source, computed_at,
             body_blob) in rows:
            body = _decode_legacy_body(kind, body_blob)
            if body is None:
                continue
            output.append({
                "kind": kind, "game": str(game), "subject": str(team),
                "feature_version": str(version or body.get("featureVersion") or ""),
                "date": _date_text(day or body.get("date") or body.get("observedDate")),
                "available_from": available_from,
                "observed_at": body.get("observedAt"),
                "computed_at": computed_at or body.get("computedAt"),
                "source": source or body.get("source"),
                "body": body, "legacy_blob": body_blob,
            })
        return output
    table = ("player_advanced_features" if kind == ADVANCED_PLAYER
             else "team_advanced_features")
    entity_col = "player" if kind == ADVANCED_PLAYER else "team"
    if not _table_exists(db, table):
        return []
    rows = db.execute(
        f"""SELECT game,{entity_col},date,feature_version,available_from,source,
                   computed_at,body
            FROM {table} ORDER BY game,{entity_col},feature_version,available_from""").fetchall()
    output = []
    for (game, subject, day, version, available_from, source, computed_at,
         body_blob) in rows:
        body = _decode_legacy_body(kind, body_blob)
        if body is None:
            continue
        output.append({
            "kind": kind, "game": str(game), "subject": str(subject),
            "feature_version": str(version or body.get("featureVersion") or ""),
            "date": _date_text(day or body.get("observationDate") or body.get("date")),
            "available_from": available_from,
            "observed_at": body.get("observedAt"),
            "computed_at": computed_at or body.get("computedAt"),
            "source": source or body.get("source"),
            "body": body, "legacy_blob": body_blob,
        })
    return output


def _classify_proxy(kind, start, day, observed_at):
    """Classify an availability timestamp without a verified provenance."""
    start_dt = optional_timestamp(start)
    date_text = _date_text(day)
    proxy = next_day_noon(date_text) if date_text else None
    if start_dt is None:
        return ("legacy_game_date_or_blank" if kind == CLOSING
                else "next_day_default_proxy",
                "unknown", 1)
    start_iso = start_dt.isoformat()
    if date_text:
        date_end = _date_end(date_text)
        if proxy is not None and start_iso == proxy:
            return "next_day_default_proxy", "date_level_approximation", 1
        if start_dt <= date_end:
            return ("legacy_game_date_or_blank" if kind == CLOSING
                    else "game_date_or_earlier_proxy",
                    "date_level_approximation", 1)
        if kind == CLOSING:
            parsed_obs = optional_timestamp(observed_at)
            if parsed_obs is not None and parsed_obs.isoformat() == start_iso:
                return "legacy_archive_import_time", "recorded_observation", 0
            return "legacy_archive_import_time", "unknown", 1
        parsed_obs = optional_timestamp(observed_at)
        if parsed_obs is not None and parsed_obs.isoformat() == start_iso:
            return "legacy_explicit_observation", "recorded_observation", 0
        return "legacy_explicit_availability", "unknown", 1
    # Undated feature: cannot establish point-in-time observation.
    return "legacy_unknown_availability", "unknown", 1


def _classify_new(kind, start, day, observed_at, computed_at,
                  feature_quality=None):
    """Classify a new non-legacy revision's availability evidence."""
    start_dt = optional_timestamp(start)
    parsed_obs = optional_timestamp(observed_at)
    date_text = _date_text(day)
    proxy = next_day_noon(date_text) if date_text else None
    if start_dt is None:
        return "unknown_availability", "unknown", 1
    start_iso = start_dt.isoformat()
    if date_text:
        date_end = _date_end(date_text)
        if proxy is not None and start_iso == proxy:
            return "next_day_default_proxy", "date_level_approximation", 1
        if start_dt <= date_end:
            return "game_date_or_earlier_proxy", "date_level_approximation", 1
        if feature_quality in AUTHORITATIVE_EVIDENCE_QUALITIES:
            return ("verified_publication" if feature_quality == "verified_publication"
                    else "explicit_revision_availability",
                    feature_quality, 0)
        if parsed_obs is not None and start_dt == parsed_obs:
            return "explicit_revision_availability", "recorded_observation", 0
        if proxy is not None and start_dt < parse_timestamp(proxy):
            return "pre_default_availability_proxy", "unknown", 1
        # A later explicit availability without a verified publication marker
        # is an actual observation/revision timestamp supplied by the caller.
        return "explicit_revision_availability", "recorded_observation", 0
    if feature_quality in AUTHORITATIVE_EVIDENCE_QUALITIES:
        return "explicit_revision_availability", feature_quality, 0
    if parsed_obs is not None and start_dt == parsed_obs:
        return "explicit_revision_availability", "recorded_observation", 0
    return "unknown_availability", "unknown", 1


def _classify_legacy(kind, start, day, observed_at):
    basis, quality, retro = _classify_proxy(kind, start, day, observed_at)
    # Pre-A13b rows are never authoritative verified facts: they remain
    # explicit legacy retrospective evidence.  Availability is date-level when
    # it is the next-day/game-date default proxy, otherwise unknown provenance.
    if basis == "legacy_explicit_observation":
        basis = "legacy_explicit_availability"
    if quality == "recorded_observation":
        quality = "unknown"
    return basis, quality, 1


# ---------------------------------------------------------------------------
# Migration

def _migration_already_applied(db):
    try:
        row = db.execute(
            "SELECT version FROM feature_revision_migrations WHERE version=?",
            (FEATURE_REVISION_STORE_VERSION,)).fetchone()
    except sqlite3.Error:
        return False
    return row is not None


def _legacy_record_item(row, applied_at):
    kind = row["kind"]
    body = semantic_body(row["body"])
    game = str(row["game"])
    subject = "" if kind == CLOSING else str(row["subject"])
    version = str(row["feature_version"] or "")
    source = str(row["source"] or (body.get("source") if isinstance(body, dict) else "")
                 or "legacy_unknown")
    date_text = _date_text(row.get("date") or (
        body.get("observationDate") if isinstance(body, dict) else None) or (
        body.get("date") if isinstance(body, dict) else None))
    raw_start = row.get("available_from")
    if raw_start is None or not str(raw_start).strip():
        raw_start = (body.get("availableFrom") if isinstance(body, dict) else None)
    if raw_start is None or not str(raw_start).strip():
        raw_start = row.get("observed_at") or row.get("computed_at")
    start = _norm_start(raw_start)
    if not start and date_text:
        start = next_day_noon(date_text) if kind != CLOSING else date_text + "T00:00:00+00:00"
    observed_at = optional_timestamp(
        row.get("observed_at") or (body.get("observedAt") if isinstance(body, dict) else None))
    computed_at = optional_timestamp(
        row.get("computed_at") or (body.get("computedAt") if isinstance(body, dict) else None))
    definition_key = definition_key_for(kind, body)
    digest = body_digest(body)
    basis, quality, retro = _classify_legacy(
        kind, start, date_text,
        observed_at.isoformat() if observed_at else row.get("observed_at"))
    if not start:
        # Preserve earliest-known legacy blank vintage.
        start = ""
    return {
        "kind": kind, "game": game, "subject": subject,
        "feature_version": version, "source": source,
        "definition_key": definition_key,
        "available_from": start, "available_until": None,
        "date": date_text, "body_sha256": digest,
        "revision_id": revision_identity(kind, game, subject, version,
                                         source, definition_key, start, digest),
        "body": body, "body_blob": pack(body),
        "observed_at": observed_at.isoformat() if observed_at else None,
        "computed_at": computed_at.isoformat() if computed_at else None,
        "available_basis": basis, "evidence_quality": quality,
        "legacy": 1, "retrospective_approximation": int(bool(retro)),
        "verified_backdated": 0,
        "source_revision": (body.get("sourceRevision")
                            if isinstance(body, dict) else None),
        "recorded_at": applied_at,
    }


def _insert_revision_row(db, item, *, insert_or_ignore=False):
    verb = "INSERT OR IGNORE" if insert_or_ignore else "INSERT"
    db.execute(
        f"""{verb} INTO feature_revisions
            (kind,game,subject,feature_version,source,definition_key,
             available_from,available_until,date,body_sha256,revision_id,body,
             observed_at,computed_at,available_basis,evidence_quality,legacy,
             retrospective_approximation,verified_backdated,source_revision,
             recorded_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (item["kind"], item["game"], item["subject"],
         item["feature_version"], item["source"], item["definition_key"],
         item["available_from"], item.get("available_until"), item.get("date"),
         item["body_sha256"], item["revision_id"], item["body_blob"],
         item.get("observed_at"), item.get("computed_at"),
         item["available_basis"], item["evidence_quality"],
         int(bool(item.get("legacy"))),
         int(bool(item.get("retrospective_approximation"))),
         int(bool(item.get("verified_backdated"))),
         item.get("source_revision"), item["recorded_at"]))


def _upsert_coverage(db, item, *, first_known_from=None, first_available_from=None,
                     latest_available_from=None, updated_at=None):
    key = (item["kind"], item["game"], item["subject"],
           item["feature_version"], item["source"], item["definition_key"])
    existing = db.execute(
        """SELECT first_known_from,first_available_from,latest_available_from,
                  legacy,retrospective_approximation
           FROM feature_revision_coverage
           WHERE kind=? AND game=? AND subject=? AND feature_version=?
             AND source=? AND definition_key=?""", key).fetchone()
    start = item["available_from"]
    if existing is None:
        first_known = (first_known_from if first_known_from is not None else start)
        first_avail = (first_available_from if first_available_from is not None else start)
        latest = (latest_available_from if latest_available_from is not None else start)
        legacy = int(bool(item.get("legacy")))
        retro = int(bool(item.get("retrospective_approximation")))
    else:
        def earlier(a, b):
            if a is None:
                return b
            if b is None:
                return a
            return a if _epoch_key(a) <= _epoch_key(b) else b
        def later(a, b):
            if a is None:
                return b
            if b is None:
                return a
            return a if _epoch_key(a) >= _epoch_key(b) else b
        first_known = earlier(existing[0], first_known_from if first_known_from is not None else start)
        first_avail = earlier(existing[1], first_available_from if first_available_from is not None else start)
        latest = later(existing[2], latest_available_from if latest_available_from is not None else start)
        legacy = int(bool(existing[3]) and bool(item.get("legacy")))
        retro = int(bool(existing[4]) or bool(item.get("retrospective_approximation")))
    db.execute(
        """INSERT INTO feature_revision_coverage
           (kind,game,subject,feature_version,source,definition_key,
            first_known_from,first_available_from,latest_available_from,
            legacy,retrospective_approximation,updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(kind,game,subject,feature_version,source,definition_key)
           DO UPDATE SET
             first_known_from=excluded.first_known_from,
             first_available_from=excluded.first_available_from,
             latest_available_from=excluded.latest_available_from,
             legacy=excluded.legacy,
             retrospective_approximation=excluded.retrospective_approximation,
             updated_at=excluded.updated_at""",
        (*key, first_known, first_avail, latest, legacy, retro,
         updated_at or _utc_now()))


def migrate(db, *, applied_at=None):
    """Additive, idempotent A13b migration/backfill.

    Existing legacy rows are preserved untouched and copied into the append-only
    sidecar with explicit legacy/proxy evidence quality.  A second call is a
    no-op recorded by the migration ledger.
    """
    ensure_schema(db)
    if _migration_already_applied(db):
        return {"applied": False, "version": FEATURE_REVISION_STORE_VERSION,
                "name": FEATURE_REVISION_MIGRATION}
    stamp = applied_at or _utc_now()
    savepoint = "a13b_feature_migration"
    db.execute(f"SAVEPOINT {savepoint}")
    try:
        details = {"kinds": {}, "conflicts": 0, "legacyRows": 0}
        for kind in FEATURE_KINDS:
            raw_rows = _legacy_rows(db, kind)
            details["legacyRows"] += len(raw_rows)
            items = [_legacy_record_item(row, stamp) for row in raw_rows]
            groups = {}
            for item in items:
                group = (item["game"], item["subject"], item["feature_version"],
                         item["source"], item["definition_key"])
                groups.setdefault(group, []).append(item)
            kind_count = {"rows": 0, "conflicts": 0, "entities": len(groups)}
            for group, group_items in groups.items():
                by_start = {}
                for item in sorted(group_items,
                                   key=lambda value: (_epoch_key(value["available_from"]),
                                                      value["body_sha256"])):
                    start = item["available_from"]
                    previous = by_start.get(start)
                    if previous is None:
                        by_start[start] = item
                    elif previous["body_sha256"] != item["body_sha256"]:
                        # Deterministic winner: keep the lexicographically
                        # greatest digest (already sorted ascending).
                        by_start[start] = item
                        kind_count["conflicts"] += 1
                        details["conflicts"] += 1
                        db.execute(
                            """INSERT INTO feature_revision_conflicts
                               (kind,game,subject,feature_version,source,
                                definition_key,known_from,existing_sha256,
                                incoming_sha256,existing_body,incoming_body,
                                existing_source,incoming_source,resolution,
                                detail,recorded_at)
                               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                            (item["kind"], item["game"], item["subject"],
                             item["feature_version"], item["source"],
                             item["definition_key"], start,
                             previous["body_sha256"], item["body_sha256"],
                             previous["body_blob"], item["body_blob"],
                             "legacy_migration", "legacy_migration",
                             "migration_kept_deterministic_and_preserved_conflict_body",
                             "duplicate legacy timestamp with differing body",
                             stamp))
                starts = sorted(by_start, key=_epoch_key)
                for index, start in enumerate(starts):
                    item = by_start[start]
                    item["available_until"] = (
                        starts[index + 1] if index + 1 < len(starts) else None)
                    _insert_revision_row(db, item, insert_or_ignore=True)
                    _upsert_coverage(db, item, updated_at=stamp)
                    _record_definition(db, kind, item["definition_key"],
                                       item["body"], stamp)
                    kind_count["rows"] += 1
            details["kinds"][kind] = kind_count
        db.execute(
            """INSERT INTO feature_revision_migrations
               (version,name,applied_at,details) VALUES (?,?,?,?)""",
            (FEATURE_REVISION_STORE_VERSION, FEATURE_REVISION_MIGRATION,
             stamp, json.dumps(details, sort_keys=True, separators=(",", ":"))))
        db.execute(f"RELEASE SAVEPOINT {savepoint}")
        return {"applied": True, "version": FEATURE_REVISION_STORE_VERSION,
                "name": FEATURE_REVISION_MIGRATION, "details": details}
    except Exception:
        db.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
        db.execute(f"RELEASE SAVEPOINT {savepoint}")
        raise


def ensure_ready(db):
    """Ensure sidecar tables and (once) the migration/backfill are present."""
    ensure_schema(db)
    if not _migration_already_applied(db):
        migrate(db)


def migration_status(db):
    try:
        rows = list(db.execute(
            """SELECT version,name,applied_at,details
               FROM feature_revision_migrations ORDER BY version"""))
    except sqlite3.Error:
        rows = []
    return {"contractVersion": CONTRACT_VERSION,
            "currentVersion": max((row[0] for row in rows), default=0),
            "applied": [{"version": row[0], "name": row[1],
                         "appliedAt": row[2],
                         "details": json.loads(row[3] or "{}")}
                        for row in rows]}


# ---------------------------------------------------------------------------
# Writer API

def _source_name(source, body, verified_backdated=False):
    if source:
        return str(source)
    if isinstance(body, dict) and body.get("source"):
        return str(body["source"])
    return "verified_backdated_import" if verified_backdated else "unknown_source"


def _verified_requested(source, verified_backdated, *, verified=False):
    if verified or verified_backdated:
        return True
    if source and str(source).strip().lower() in VERIFIED_SOURCE_NAMES:
        return True
    return False


def _record_conflict(db, conflict, recorded_at):
    db.execute(
        """INSERT INTO feature_revision_conflicts
           (kind,game,subject,feature_version,source,definition_key,known_from,
            existing_sha256,incoming_sha256,existing_body,incoming_body,
            existing_source,incoming_source,resolution,detail,recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (conflict["kind"], conflict["game"], conflict["subject"],
         conflict.get("feature_version"), conflict.get("source"),
         conflict.get("definition_key"), conflict["known_from"],
         conflict.get("existing_sha256"), conflict.get("incoming_sha256"),
         conflict.get("existing_body"), conflict.get("incoming_body"),
         conflict.get("existing_source"), conflict.get("incoming_source"),
         conflict.get("resolution", "rejected_same_timestamp_conflict"),
         conflict.get("detail"), recorded_at))


def _record_rejection(db, rejection, recorded_at):
    db.execute(
        """INSERT INTO feature_revision_rejections
           (kind,game,subject,feature_version,source,definition_key,known_from,
            current_known_from,incoming_sha256,incoming_body,source_name,reason,
            detail,recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (rejection["kind"], rejection["game"], rejection["subject"],
         rejection.get("feature_version"), rejection.get("source"),
         rejection.get("definition_key"), rejection["known_from"],
         rejection.get("current_known_from"),
         rejection.get("incoming_sha256"), rejection.get("incoming_body"),
         rejection.get("source_name"), rejection.get("reason",
                                                      "unverified_backdated_import"),
         rejection.get("detail"), recorded_at))


def record_exception_audit(db, error, *, recorded_at=None):
    """Persist audit rows for an error after a caller rolled back a savepoint."""
    if isinstance(error, FeatureRevisionError):
        try:
            ensure_schema(db)
        except sqlite3.Error:
            return None
        stamp = recorded_at or _utc_now()
        if isinstance(error, FeatureRevisionConflictError):
            if error.incoming_body is None and error.existing_body is None:
                return None
            try:
                existing_audit = db.execute(
                    """SELECT 1 FROM feature_revision_conflicts
                       WHERE kind=? AND game=? AND subject=? AND known_from=?
                         AND incoming_sha256=? AND resolution=?""",
                    (error.kind or "unknown", error.game or "",
                     error.subject or "", error.known_from or "",
                     error.incoming_sha256,
                     error.resolution or "rejected_same_timestamp_conflict")).fetchone()
                if existing_audit is not None:
                    return None
                body = (error.incoming_body if isinstance(
                    error.incoming_body, (bytes, bytearray, memoryview))
                    else pack(error.incoming_body))
                existing = (error.existing_body if isinstance(
                    error.existing_body, (bytes, bytearray, memoryview))
                    else (pack(error.existing_body)
                          if error.existing_body is not None else None))
                db.execute(
                    """INSERT INTO feature_revision_conflicts
                       (kind,game,subject,feature_version,source,definition_key,
                        known_from,existing_sha256,incoming_sha256,existing_body,
                        incoming_body,existing_source,incoming_source,resolution,
                        detail,recorded_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (error.kind or "unknown", error.game or "",
                     error.subject or "", error.feature_version, error.source,
                     None, error.known_from or "",
                     error.existing_sha256, error.incoming_sha256, existing,
                     body, error.existing_source, error.incoming_source,
                     error.resolution or "rejected_same_timestamp_conflict",
                     error.detail, stamp))
                return "conflict"
            except sqlite3.Error:
                return None
        if isinstance(error, FeatureBackdatedRevisionError):
            if error.incoming_body is None:
                return None
            try:
                existing_audit = db.execute(
                    """SELECT 1 FROM feature_revision_rejections
                       WHERE kind=? AND game=? AND subject=? AND known_from=?
                         AND incoming_sha256=? AND reason=?""",
                    (error.kind or "unknown", error.game or "",
                     error.subject or "", error.known_from or "",
                     error.body_sha256,
                     error.reason or "unverified_backdated_import")).fetchone()
                if existing_audit is not None:
                    return None
                body = (error.incoming_body if isinstance(
                    error.incoming_body, (bytes, bytearray, memoryview))
                    else pack(error.incoming_body))
                db.execute(
                    """INSERT INTO feature_revision_rejections
                       (kind,game,subject,feature_version,source,definition_key,
                        known_from,current_known_from,incoming_sha256,
                        incoming_body,source_name,reason,detail,recorded_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (error.kind or "unknown", error.game or "",
                     error.subject or "", error.feature_version, error.source,
                     None, error.known_from or "",
                     error.current_known_from, error.body_sha256, body,
                     error.source, error.reason or "unverified_backdated_import",
                     error.detail, stamp))
                return "rejection"
            except sqlite3.Error:
                return None
    return None


def is_feature_revision_error(error):
    return isinstance(error, FeatureRevisionError)


def has_exception_audit(db, error):
    """Return True when this exact conflict/rejection audit row is visible."""
    try:
        ensure_schema(db)
        if isinstance(error, FeatureRevisionConflictError):
            return db.execute(
                """SELECT 1 FROM feature_revision_conflicts
                   WHERE kind=? AND game=? AND subject=? AND known_from=?
                     AND incoming_sha256=? AND resolution=?""",
                (error.kind or "unknown", error.game or "",
                 error.subject or "", error.known_from or "",
                 error.incoming_sha256,
                 error.resolution or "rejected_same_timestamp_conflict")
            ).fetchone() is not None
        if isinstance(error, FeatureBackdatedRevisionError):
            return db.execute(
                """SELECT 1 FROM feature_revision_rejections
                   WHERE kind=? AND game=? AND subject=? AND known_from=?
                     AND incoming_sha256=? AND reason=?""",
                (error.kind or "unknown", error.game or "",
                 error.subject or "", error.known_from or "",
                 error.body_sha256,
                 error.reason or "unverified_backdated_import")
            ).fetchone() is not None
    except sqlite3.Error:
        return False
    return False


def _prepare_item(db, kind, raw_feature, *, default_version=None,
                  default_source=None, source=None, verified_backdated=False,
                  verified=False, available_basis=None, evidence_quality=None,
                  retrospective_approximation=None, definition_key=None,
                  recorded_at=None):
    """Build a normalized incoming revision item (no DB mutation)."""
    raw = dict(raw_feature)
    body = semantic_body(raw)
    if not isinstance(body, dict):
        raise ValueError("feature must be a mapping")
    game = raw.get("game")
    if game is None or str(game) == "":
        raise ValueError(f"{kind} feature needs a game")
    game = str(game)
    if kind == CLOSING:
        subject = ""
    elif kind == OPPORTUNITY:
        if raw.get("team") is None:
            raise ValueError("opportunity feature needs a team")
        subject = str(raw["team"])
    elif kind == ADVANCED_PLAYER:
        if raw.get("player") is None:
            raise ValueError("advanced player feature needs a player")
        subject = str(raw["player"])
    elif kind == ADVANCED_TEAM:
        if raw.get("team") is None:
            raise ValueError("advanced team feature needs a team")
        subject = str(raw["team"])
    else:
        raise ValueError(f"unknown feature kind: {kind}")
    version = raw.get("featureVersion") or raw.get("feature_version") or default_version
    version = str(version or "")
    verification_source = None
    if source is not None and str(source).strip().lower() in VERIFIED_SOURCE_NAMES:
        # A verified-source marker is a verification signal, not a new
        # definition/source bucket: keep the feature's real provenance so the
        # vintage lands in the same logical entity interval.
        verification_source = str(source).strip().lower()
        logical_source = (raw.get("source") or body.get("source")
                          or default_source or source)
        item_source = str(logical_source)
    else:
        item_source = _source_name(source, body,
                                   verified_backdated=verified_backdated or verified)
        if source is None and default_source and not body.get("source"):
            item_source = str(default_source)
        if raw.get("source"):
            item_source = str(raw.get("source"))
        if source:
            item_source = str(source)
    date_text = _date_text(
        raw.get("date") if kind in (OPPORTUNITY, CLOSING)
        else (raw.get("observationDate") or raw.get("date")))
    if kind in (OPPORTUNITY, ADVANCED_PLAYER, ADVANCED_TEAM) and date_text is None:
        date_text = _date_text(raw.get("observedDate"))
    observed_raw = raw.get("observedAt") or raw.get("observed_at")
    observed_dt = optional_timestamp(observed_raw)
    computed_raw = raw.get("computedAt") or raw.get("computed_at")
    computed_dt = optional_timestamp(computed_raw)
    proxy = next_day_noon(date_text) if date_text else None
    raw_available = raw.get("availableFrom") or raw.get("available_from")
    availability_defaulted = raw_available is None or not str(raw_available).strip()
    if availability_defaulted:
        if kind == CLOSING:
            raw_available = observed_raw or recorded_at or _utc_now()
        elif proxy is not None:
            raw_available = proxy
        else:
            raw_available = observed_raw or computed_raw or recorded_at or _utc_now()
    start = canonical_timestamp(raw_available, "availableFrom")
    if item_source.lower() in VERIFIED_SOURCE_NAMES:
        pass
    dkey = definition_key_for(kind, body, definition_key or raw.get("definitionKey")
                              or raw.get("definition_key"))
    feature_quality = raw.get("evidenceQuality") or raw.get("evidence_quality")
    if feature_quality not in AUTHORITATIVE_EVIDENCE_QUALITIES:
        feature_quality = None
    basis_arg = available_basis or raw.get("availabilityBasis") or raw.get("availability_basis")
    quality_arg = evidence_quality or feature_quality
    retro_arg = retrospective_approximation
    if isinstance(retro_arg, str):
        retro_arg = retro_arg.lower() in {"1", "true", "yes"}
    digest = body_digest(body)
    recorded = recorded_at or _utc_now()
    return {
        "kind": kind, "game": game, "subject": subject,
        "feature_version": version, "source": item_source,
        "definition_key": dkey, "date": date_text,
        "available_from": start, "available_until": None,
        "observed_at": observed_dt.isoformat() if observed_dt else None,
        "computed_at": computed_dt.isoformat() if computed_dt else None,
        "source_revision": (body.get("sourceRevision")
                            if isinstance(body, dict) else None),
        "body": body, "body_blob": pack(body), "body_sha256": digest,
        "revision_id": revision_identity(kind, game, subject, version,
                                         item_source, dkey, start, digest),
        "recorded_at": recorded,
        "legacy": 0, "verified_backdated": 0,
        "availability_defaulted": availability_defaulted,
        "default_proxy": proxy,
        "observed_dt": observed_dt,
        "computed_dt": computed_dt,
        "basis_arg": basis_arg, "quality_arg": quality_arg,
        "retro_arg": retro_arg,
        "_verification_source": verification_source,
        "_raw": raw,
    }


def _classify_item(item):
    basis_arg = item.get("basis_arg")
    quality_arg = item.get("quality_arg")
    retro_arg = item.get("retro_arg")
    if quality_arg and quality_arg not in EVIDENCE_QUALITIES:
        quality_arg = None
    if basis_arg or quality_arg or retro_arg is not None:
        basis = basis_arg or ("explicit_classification" if quality_arg in AUTHORITATIVE_EVIDENCE_QUALITIES
                              else "caller_classified")
        if not quality_arg:
            quality = ("recorded_observation" if retro_arg is False
                       else "unknown")
        else:
            quality = quality_arg
        if retro_arg is None:
            retro = 0 if quality in AUTHORITATIVE_EVIDENCE_QUALITIES else 1
        else:
            retro = int(bool(retro_arg))
        return basis, quality, retro
    if item.get("_verification_source") == "verified_publication" or (
            item["source"].lower() == "verified_publication"):
        return "verified_publication", "verified_publication", 0
    if (item.get("_verification_source") in VERIFIED_SOURCE_NAMES
            or item["source"].lower() in VERIFIED_SOURCE_NAMES):
        return "verified_source_vintage", "verified_source_artifact", 0
    return _classify_new(item["kind"], item["available_from"], item["date"],
                         item.get("observed_at"), item.get("computed_at"),
                         None)


def _set_classification(item, basis=None, quality=None, retro=None):
    if basis is None or quality is None or retro is None:
        auto_basis, auto_quality, auto_retro = _classify_item(item)
        basis = basis or auto_basis
        quality = quality or auto_quality
        retro = auto_retro if retro is None else retro
    item["available_basis"] = basis
    item["evidence_quality"] = quality
    item["retrospective_approximation"] = int(bool(retro))
    item["revision_id"] = revision_identity(
        item["kind"], item["game"], item["subject"], item["feature_version"],
        item["source"], item["definition_key"], item["available_from"],
        item["body_sha256"])


def _load_existing_records(db, kind):
    """Load all sidecar rows for one kind keyed by full group key."""
    groups = {}
    try:
        rows = db.execute(
            """SELECT game,subject,feature_version,source,definition_key,
                      available_from,available_until,date,body_sha256,
                      revision_id,body,observed_at,computed_at,available_basis,
                      evidence_quality,legacy,retrospective_approximation,
                      verified_backdated,source_revision,recorded_at
               FROM feature_revisions WHERE kind=?""", (str(kind),)).fetchall()
    except sqlite3.Error:
        return groups
    for row in rows:
        (game, subject, version, source, dkey, available_from, available_until,
         date_text, digest, revision_id, body_blob, observed_at, computed_at,
         basis, quality, legacy, retro, backdated, source_revision,
         recorded_at) = row
        body = _decode_legacy_body(kind, body_blob)
        if body is None:
            try:
                body = json.loads(gzip.decompress(bytes(body_blob)))
            except Exception:
                body = {}
        group = (str(game), str(subject), str(version), str(source), str(dkey))
        groups.setdefault(group, []).append({
            "existing": True,
            "kind": str(kind), "game": str(game), "subject": str(subject),
            "feature_version": str(version), "source": str(source),
            "definition_key": str(dkey),
            "available_from": str(available_from),
            "available_until": available_until,
            "date": date_text, "body_sha256": digest,
            "revision_id": revision_id, "body": body,
            "body_blob": pack(body),
            "observed_at": observed_at, "computed_at": computed_at,
            "available_basis": basis, "evidence_quality": quality,
            "legacy": int(legacy or 0),
            "retrospective_approximation": int(retro or 0),
            "verified_backdated": int(backdated or 0),
            "source_revision": source_revision,
            "recorded_at": recorded_at,
        })
    for versions in groups.values():
        versions.sort(key=lambda r: (_epoch_key(r["available_from"]),
                                     r["revision_id"]))
    return groups


def _latest_open_version(versions):
    if not versions:
        return None
    return max(versions, key=lambda r: (_epoch_key(r["available_from"]),
                                        r["revision_id"]))


def _effective_versions(versions):
    """Return sorted copy; infer missing closes between sorted starts."""
    ordered = sorted(versions, key=lambda r: (_epoch_key(r["available_from"]),
                                              r["revision_id"]))
    return ordered


def _plan_batch(db, kind, features, *, default_version=None,
                default_source=None, source=None, verified_backdated=False,
                verified=False, available_basis=None, evidence_quality=None,
                retrospective_approximation=None, definition_key=None,
                recorded_at=None, replace=True):
    recorded = recorded_at or _utc_now()
    items = []
    for raw in features or ():
        item = _prepare_item(
            db, kind, raw, default_version=default_version,
            default_source=default_source, source=source,
            verified_backdated=verified_backdated, verified=verified,
            available_basis=available_basis, evidence_quality=evidence_quality,
            retrospective_approximation=retrospective_approximation,
            definition_key=definition_key, recorded_at=recorded)
        items.append(item)
    existing_groups = _load_existing_records(db, kind)
    # Deep-copy mutable interval fields for virtual planning.
    virtual = {}
    for group, records in existing_groups.items():
        virtual[group] = [dict(record) for record in records]
    # Raw legacy rows inserted after migration (or by old callers) are already
    # visible to the resolver fallback; include them in writer conflict/backdate
    # planning so a same-timestamp update cannot silently bypass issued bytes.
    for row in _legacy_rows(db, kind):
        legacy = _synthesize_legacy_record(row, kind)
        group = (legacy["game"], legacy["subject"], legacy["feature_version"],
                 legacy["source"], legacy["definition_key"])
        versions = virtual.setdefault(group, [])
        if any(_norm_start(record.get("available_from")) ==
               _norm_start(legacy["available_from"])
               and record.get("body_sha256") == legacy["body_sha256"]
               for record in versions):
            continue
        if legacy["available_from"] == "":
            # Blank legacy availability cannot be placed at a numeric instant;
            # resolve lists it as an earliest legacy vintage only if no
            # sidecar row covers the same entity/version.
            if any(record.get("available_from") == ""
                   for record in versions):
                continue
        legacy["existing"] = True
        legacy["sidecar_missing"] = True
        versions.append(legacy)
        versions.sort(key=_record_sort_key)
    summary = {"inserted": 0, "corrected": 0, "backdated": 0,
               "unchanged": 0, "duplicates": 0, "conflicts": 0,
               "rejections": 0}
    conflicts = []
    rejections = []
    accepted = []
    new_rows = []
    closed = []
    batch_keys = set()
    verified_all = _verified_requested(None, verified_backdated,
                                       verified=verified)
    for index, item in enumerate(items):
        group = (item["game"], item["subject"], item["feature_version"],
                 item["source"], item["definition_key"])
        versions = virtual.setdefault(group, [])
        verified_item = (verified_all or
                         item["source"].lower() in VERIFIED_SOURCE_NAMES or
                         item.get("_verification_source") in VERIFIED_SOURCE_NAMES or
                         _verified_requested(item["source"], False))
        # Same-key duplicate in one batch: exact duplicates collapse; differing
        # bodies at the same canonical timestamp are explicit conflicts.
        start = item["available_from"]
        candidates = [r for r in versions
                      if _norm_start(r["available_from"]) == _norm_start(start)]
        same_digest = any(r["body_sha256"] == item["body_sha256"]
                          for r in candidates)
        if same_digest and not any(r["body_sha256"] != item["body_sha256"]
                                   for r in candidates):
            # If the only matching version is already present, idempotent.
            summary["unchanged"] += 1
            summary["duplicates"] += 1
            continue
        if candidates and any(r["body_sha256"] != item["body_sha256"]
                              for r in candidates):
            # A corrected feature observed after its default next-day proxy may
            # arrive with the same default availability.  Shift it to the actual
            # observation time when that evidence was omitted/defaulted.
            correction_dt = item.get("observed_dt")
            if correction_dt is None and item.get("availability_defaulted"):
                correction_dt = item.get("computed_dt")
            can_shift = (
                correction_dt is not None
                and item.get("default_proxy") is not None
                and _norm_start(item["available_from"]) == _norm_start(
                    item["default_proxy"])
                and correction_dt.isoformat() > _norm_start(start)
                and any(r.get("existing") for r in candidates)
            )
            if can_shift:
                shifted = correction_dt.isoformat()
                shifted_candidates = [
                    r for r in versions
                    if _norm_start(r["available_from"]) == _norm_start(shifted)]
                if shifted_candidates:
                    if any(r["body_sha256"] != item["body_sha256"]
                           for r in shifted_candidates):
                        conflicts.append({
                            "kind": kind, "game": item["game"],
                            "subject": item["subject"],
                            "feature_version": item["feature_version"],
                            "source": item["source"],
                            "definition_key": item["definition_key"],
                            "known_from": shifted,
                            "existing_sha256": shifted_candidates[0]["body_sha256"],
                            "incoming_sha256": item["body_sha256"],
                            "existing_body": shifted_candidates[0]["body_blob"],
                            "incoming_body": item["body_blob"],
                            "existing_source": shifted_candidates[0]["source"],
                            "incoming_source": item["source"],
                            "resolution": "rejected_same_timestamp_conflict",
                            "detail": "differing body at inferred correction availability",
                        })
                        continue
                    summary["unchanged"] += 1
                    summary["duplicates"] += 1
                    continue
                item["available_from"] = shifted
                item["available_basis"] = "explicit_revision_availability"
                item["evidence_quality"] = "recorded_observation"
                item["retrospective_approximation"] = 0
                item["revision_id"] = revision_identity(
                    kind, item["game"], item["subject"],
                    item["feature_version"], item["source"],
                    item["definition_key"], shifted, item["body_sha256"])
                _set_classification(item, "explicit_revision_availability",
                                    "recorded_observation", 0)
                start = shifted
                candidates = []
            else:
                conflict = {
                    "kind": kind, "game": item["game"],
                    "subject": item["subject"],
                    "feature_version": item["feature_version"],
                    "source": item["source"],
                    "definition_key": item["definition_key"],
                    "known_from": start,
                    "existing_sha256": candidates[0]["body_sha256"],
                    "incoming_sha256": item["body_sha256"],
                    "existing_body": candidates[0]["body_blob"],
                    "incoming_body": item["body_blob"],
                    "existing_source": candidates[0]["source"],
                    "incoming_source": item["source"],
                    "resolution": ("rejected_batch_conflict"
                                   if not any(r.get("existing") for r in candidates)
                                   else "rejected_same_timestamp_conflict"),
                    "detail": ("duplicate entity key with differing bodies in one batch"
                               if not any(r.get("existing") for r in candidates)
                               else "differing body already issued at this timestamp"),
                }
                conflicts.append(conflict)
                continue
        _set_classification(item)
        ordered = _effective_versions(versions)
        max_existing = max((_epoch_key(r["available_from"]) for r in ordered),
                           default=None)
        start_key = _epoch_key(start)
        if max_existing is not None and start_key < max_existing:
            if not verified_item:
                rejections.append({
                    "kind": kind, "game": item["game"],
                    "subject": item["subject"],
                    "feature_version": item["feature_version"],
                    "source": item["source"],
                    "definition_key": item["definition_key"],
                    "known_from": start,
                    "current_known_from": ordered[-1]["available_from"],
                    "incoming_sha256": item["body_sha256"],
                    "incoming_body": item["body_blob"],
                    "source_name": item["source"],
                    "reason": "unverified_backdated_import",
                    "detail": ("backdated observation needs verified_backdated=True "
                               "or an explicit verified source"),
                })
                continue
            # Verified backdated vintage: locate surrounding intervals.
            predecessor = None
            successor = None
            covering = None
            for record in ordered:
                rec_start = _epoch_key(record["available_from"])
                if rec_start < start_key:
                    predecessor = record
                elif rec_start > start_key:
                    if successor is None:
                        successor = record
            if predecessor is not None:
                old_until = predecessor.get("available_until")
                if old_until is None or _epoch_key(old_until) > start_key:
                    if predecessor["body_sha256"] == item["body_sha256"]:
                        summary["unchanged"] += 1
                        summary["duplicates"] += 1
                        continue
                    predecessor["available_until"] = start
                    closed.append({
                        "kind": kind, "game": item["game"],
                        "subject": item["subject"],
                        "feature_version": item["feature_version"],
                        "source": item["source"],
                        "definition_key": item["definition_key"],
                        "available_from": predecessor["available_from"],
                        "available_until": start,
                        "existing": bool(predecessor.get("existing")),
                        "sidecar_missing": bool(
                            predecessor.get("sidecar_missing")),
                        "record": predecessor,
                    })
            if successor is not None:
                item["available_until"] = successor["available_from"]
            else:
                item["available_until"] = None
            item["verified_backdated"] = 1
            if item.get("quality_arg"):
                _set_classification(item)
            else:
                quality = ("verified_publication"
                           if (item["source"].lower() == "verified_publication"
                               or item.get("_verification_source") == "verified_publication")
                           else "verified_source_artifact")
                _set_classification(item, "verified_source_vintage", quality, 0)
            # Do not overwrite newer current in single-row legacy tables:
            # action marks available_until interval and verified_backdated.
        elif ordered and start_key == max_existing:
            # same start handled above; guard for safety
            summary["unchanged"] += 1
            summary["duplicates"] += 1
            continue
        else:
            # Forward or first revision.
            if ordered:
                latest = ordered[-1]
                if latest["body_sha256"] == item["body_sha256"]:
                    summary["unchanged"] += 1
                    summary["duplicates"] += 1
                    continue
                latest["available_until"] = start
                closed.append({
                    "kind": kind, "game": item["game"],
                    "subject": item["subject"],
                    "feature_version": item["feature_version"],
                    "source": item["source"],
                    "definition_key": item["definition_key"],
                    "available_from": latest["available_from"],
                    "available_until": start,
                    "existing": bool(latest.get("existing")),
                    "sidecar_missing": bool(latest.get("sidecar_missing")),
                    "record": latest,
                })
                item["verified_backdated"] = 0
            else:
                item["verified_backdated"] = 0
            if item["available_until"] is None:
                item["available_until"] = None
        # Accept this item into virtual state.
        versions.append(item)
        versions.sort(key=lambda r: (_epoch_key(r["available_from"]),
                                     r.get("revision_id", "")))
        item["_accepted"] = True
        accepted.append(item)
        new_rows.append(item)
        if item.get("verified_backdated"):
            summary["backdated"] += 1
        elif len(versions) == 1:
            summary["inserted"] += 1
        else:
            summary["corrected"] += 1
        # Track exact duplicate conflict within one batch: if later same body
        # at same timestamp appears, candidates will contain same digest.
    summary["conflicts"] = len(conflicts)
    summary["rejections"] = len(rejections)
    if conflicts or rejections:
        for conflict in conflicts:
            _record_conflict(db, conflict, recorded)
        for rejection in rejections:
            _record_rejection(db, rejection, recorded)
        if conflicts:
            first = conflicts[0]
            raise FeatureRevisionConflictError(
                f"conflicting {kind} bodies for {first['game']}/"
                f"{first['subject']} at {first['known_from']}",
                kind=kind, game=first["game"], subject=first["subject"],
                feature_version=first.get("feature_version"),
                source=first.get("source"), known_from=first["known_from"],
                existing_sha256=first.get("existing_sha256"),
                incoming_sha256=first.get("incoming_sha256"),
                existing_body=first.get("existing_body"),
                incoming_body=first.get("incoming_body"),
                existing_source=first.get("existing_source"),
                incoming_source=first.get("incoming_source"),
                resolution=first.get("resolution"),
                detail=first.get("detail"))
        first = rejections[0]
        raise FeatureBackdatedRevisionError(
            f"unverified backdated {kind} import for {first['game']}/"
            f"{first['subject']} at {first['known_from']} (current "
            f"{first['current_known_from']})",
            kind=kind, game=first["game"], subject=first["subject"],
            feature_version=first.get("feature_version"),
            source=first.get("source"), known_from=first["known_from"],
            current_known_from=first["current_known_from"],
            body_sha256=first.get("incoming_sha256"),
            incoming_body=first.get("incoming_body"),
            source_name=first.get("source_name"),
            reason=first.get("reason"),
            detail=first.get("detail"))
    return {"summary": summary, "accepted": accepted, "new_rows": new_rows,
            "closed": closed, "virtual": virtual, "recorded_at": recorded}


def _apply_batch(db, kind, plan):
    recorded = plan["recorded_at"]
    # Close existing sidecar intervals in place (boundaries only; bodies stay
    # immutable).  Newly accepted intervals that were closed within the batch
    # are inserted with their final available_until below.
    for close in plan["closed"]:
        if not close.get("existing"):
            continue
        if close.get("sidecar_missing") and close.get("record") is not None:
            # Materialise a previously raw-only legacy row into the sidecar
            # with its closed interval before inserting the successor.
            record = dict(close["record"])
            record["available_until"] = close["available_until"]
            _insert_revision_row(db, record)
            _upsert_coverage(db, record, updated_at=recorded)
            continue
        db.execute(
            """UPDATE feature_revisions SET available_until=?
               WHERE kind=? AND game=? AND subject=? AND feature_version=?
                 AND source=? AND definition_key=? AND available_from=?""",
            (close["available_until"], kind, close["game"], close["subject"],
             close["feature_version"], close["source"],
             close["definition_key"], close["available_from"]))
    for item in plan["new_rows"]:
        _insert_revision_row(db, item)
        _upsert_coverage(db, item, updated_at=recorded)
        _record_definition(db, kind, item["definition_key"], item["body"],
                           recorded)
    # For intervals accepted then superseded later in the same batch, update
    # their available_until in the DB from the virtual final state.
    for group, versions in plan["virtual"].items():
        for record in versions:
            if not record.get("_accepted"):
                continue
            db.execute(
                """UPDATE feature_revisions SET available_until=?
                   WHERE kind=? AND game=? AND subject=? AND feature_version=?
                     AND source=? AND definition_key=? AND available_from=?""",
                (record.get("available_until"), kind, record["game"],
                 record["subject"], record["feature_version"],
                 record["source"], record["definition_key"],
                 record["available_from"]))


def _legacy_current_extras(plan, kind, wrapper):
    """Attach wrapper-specific flags to accepted items for legacy sync."""
    if wrapper in ("opportunity", "closing"):
        # Determine final latest version per legacy PK (ignoring source and
        # definition where the legacy schema does not include them).  Existing
        # newer versions must win over a verified backdated vintage so the
        # single-row legacy table is never replaced by older evidence.
        latest_by_key = {}
        for group, versions in plan["virtual"].items():
            for record in versions:
                legacy_key = (record["game"], record["subject"],
                              record["feature_version"])
                existing = latest_by_key.get(legacy_key)
                if existing is None or (
                        _epoch_key(record["available_from"]),
                        record.get("revision_id", "")) >= (
                        _epoch_key(existing["available_from"]),
                        existing.get("revision_id", "")):
                    latest_by_key[legacy_key] = record
        for item in plan["accepted"]:
            legacy_key = (item["game"], item["subject"],
                          item["feature_version"])
            item["_legacy_update"] = latest_by_key.get(legacy_key) is item
    else:
        for item in plan["accepted"]:
            item["_legacy_update"] = True


def save_feature_revisions(db, kind, features, *, default_version=None,
                          default_source=None, source=None,
                          verified_backdated=False, verified=False,
                          available_basis=None, evidence_quality=None,
                          retrospective_approximation=None,
                          definition_key=None, legacy_writer=None,
                          legacy_wrapper=None, commit=True, recorded_at=None):
    """Atomically persist one batch of feature revisions and sync legacy rows.

    Conflict/rejection batches record audit rows and raise before any revision
    or legacy row is changed.  When ``commit`` is True the caller connection is
    committed (preserving the existing store-function behavior); callers inside
    a larger savepoint can pass ``commit=False``.
    """
    ensure_ready(db)
    savepoint = "a13b_feature_save"
    db.execute(f"SAVEPOINT {savepoint}")
    try:
        plan = _plan_batch(
            db, kind, features, default_version=default_version,
            default_source=default_source, source=source,
            verified_backdated=verified_backdated, verified=verified,
            available_basis=available_basis, evidence_quality=evidence_quality,
            retrospective_approximation=retrospective_approximation,
            definition_key=definition_key, recorded_at=recorded_at)
        _apply_batch(db, kind, plan)
        if legacy_wrapper:
            _legacy_current_extras(plan, kind, legacy_wrapper)
        if legacy_writer is not None:
            legacy_writer(db, plan)
    except FeatureRevisionError:
        # Audit rows written by _plan_batch remain in this savepoint; persist
        # them if this writer owns the connection transaction.
        db.execute(f"RELEASE SAVEPOINT {savepoint}")
        if commit:
            db.commit()
        raise
    except Exception:
        db.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
        db.execute(f"RELEASE SAVEPOINT {savepoint}")
        raise
    db.execute(f"RELEASE SAVEPOINT {savepoint}")
    if commit:
        db.commit()
    return plan


def discard_legacy_row_actions(plan):
    return plan


# ---------------------------------------------------------------------------
# D30: advanced-feature expiry (uniform compact protections and season scope)

def advanced_table_for_kind(kind):
    try:
        return ADVANCED_TABLES[str(kind)]
    except KeyError:
        raise ValueError(f"unknown advanced feature kind: {kind!r}") from None


def advanced_kind_for_table(table):
    try:
        return ADVANCED_TABLE_KINDS[str(table)]
    except KeyError:
        raise ValueError(f"unknown advanced feature table: {table!r}") from None


def collect_advanced_protection_pins(db, *, extra_manifests=(), extra_pins=()):
    """Collect compact-input protection pins via the shared A13c rules."""
    from . import input_retention
    return input_retention.collect_protection_pins(
        db, extra_manifests=extra_manifests, extra_pins=extra_pins)


def _advanced_protection_descriptor(kind):
    table = advanced_table_for_kind(kind)
    entity_col = "player" if str(kind) == ADVANCED_PLAYER else "team"
    return {
        "kind": str(kind), "baseKind": table, "table": table,
        "family": "feature",
        "entityColumns": ("game", entity_col, "feature_version"),
        "versionColumn": "available_from", "validUntilColumn": None,
        "dateColumn": "date", "bodyColumn": "body", "strategy": "versioned",
        "expirable": True, "dateAware": False,
    }


def _advanced_protection_pin(kind, *, game, subject, feature_version,
                             available_from, valid_until=None, date_text=None,
                             pins=None, source=None, definition_key=None):
    """Return the first matching compact-input protection pin, or ``None``."""
    if pins is None:
        return None
    from . import input_retention
    kind = str(kind)
    entity_col = "player" if kind == ADVANCED_PLAYER else "team"
    try:
        vf_status, vf_dt, vf_text = input_retention._version_info(available_from)
        vu_status, vu_dt, vu_text = input_retention._version_info(valid_until)
    except Exception:
        return None
    row = {
        "game": "" if game is None else str(game),
        entity_col: "" if subject is None else str(subject),
        "feature_version": "" if feature_version is None else str(feature_version),
        "available_from": available_from, "date": date_text,
    }
    candidate = {
        "validFrom": vf_dt if vf_status == "valid" else None,
        "validUntil": vu_dt if vu_status == "valid" else None,
        "versionText": vf_text, "validUntilText": vu_text,
        "eventDate": (input_retention._date_only(date_text)
                      if date_text not in (None, "") else None),
    }
    pin = input_retention._row_protection(
        _advanced_protection_descriptor(kind), row, candidate, pins)
    if pin is not None:
        return pin
    sidecar_desc = {
        "kind": "feature_revision", "baseKind": "feature",
        "table": "feature_revisions",
        "entityColumns": ("kind", "game", "subject", "feature_version",
                          "definition_key"),
        "versionColumn": "available_from", "validUntilColumn": None,
        "dateColumn": "date", "dateAware": False, "strategy": "versioned",
        "expirable": True,
    }
    sidecar_row = {
        "kind": kind, "game": row["game"],
        "subject": row[entity_col],
        "feature_version": row["feature_version"],
        "definition_key": "" if definition_key is None else str(definition_key),
        "available_from": available_from, "date": date_text,
    }
    return input_retention._row_protection(
        sidecar_desc, sidecar_row, candidate, pins)


def _pin_reason_key(pin):
    reason = pin.get("reason") or "protected"
    group = pin.get("sourceGroup") or "unknown"
    return f"{reason}@{group}"


def advanced_legacy_revisions(db, kind, *, version=None):
    """Read advanced legacy rows with semantic identity metadata (read-only)."""
    kind = str(kind)
    table = advanced_table_for_kind(kind)
    entity_col = "player" if kind == ADVANCED_PLAYER else "team"
    if not _table_exists(db, table):
        return []
    columns = set(_columns(db, table))
    if not {"game", entity_col, "feature_version", "available_from",
            "body"}.issubset(columns):
        return []
    source_expr = "source" if "source" in columns else "NULL"
    date_expr = "date" if "date" in columns else "NULL"
    clauses = []
    args = []
    if version is not None:
        clauses.append("feature_version=?")
        args.append(str(version))
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    try:
        rows = list(db.execute(
            f"""SELECT game,{entity_col},{date_expr},feature_version,
                       available_from,{source_expr},body
                FROM {table}{where}
                ORDER BY game,{entity_col},feature_version,available_from""",
            args))
    except sqlite3.Error:
        return []
    output = []
    for game, subject, day, fver, available, source, body_blob in rows:
        body = _decode_legacy_body(kind, body_blob)
        body_dict = semantic_body(body) if isinstance(body, dict) else None
        digest = (body_digest(body) if isinstance(body, dict)
                  else (hashlib.sha256(bytes(body_blob)).hexdigest()
                        if isinstance(body_blob, (bytes, bytearray, memoryview))
                        else None))
        dkey = (definition_key_for(kind, body_dict)
                if body_dict is not None else None)
        date_text = _date_text(
            day or (body_dict.get("observationDate")
                    if isinstance(body_dict, dict) else None)
            or (body_dict.get("date")
                if isinstance(body_dict, dict) else None))
        output.append({
            "kind": kind, "table": table, "game": str(game),
            "subject": str(subject), "feature_version": str(fver or ""),
            "available_from": (available if available is not None else ""),
            "available_from_norm": _norm_start(available),
            "date": date_text,
            "source": None if source is None else str(source),
            "definition_key": dkey, "body_sha256": digest,
            "body_bytes": (len(bytes(body_blob))
                           if isinstance(body_blob,
                                         (bytes, bytearray, memoryview))
                           else 0),
        })
    return output


def advanced_sidecar_revisions(db, kind, *, version=None):
    """Read sidecar revisions for one advanced kind (read-only)."""
    kind = str(kind)
    if not _table_exists(db, "feature_revisions"):
        return []
    clauses = ["kind=?"]
    args = [kind]
    if version is not None:
        clauses.append("feature_version=?")
        args.append(str(version))
    try:
        rows = list(db.execute(
            """SELECT game,subject,feature_version,source,definition_key,
                      available_from,available_until,date,body_sha256,
                      revision_id,LENGTH(body)
               FROM feature_revisions WHERE """ + " AND ".join(clauses) +
            " ORDER BY game,subject,feature_version,available_from", args))
    except sqlite3.Error:
        return []
    output = []
    for (game, subject, fver, source, dkey, available, until, day, digest,
         revision_id, body_bytes) in rows:
        output.append({
            "kind": kind, "table": advanced_table_for_kind(kind),
            "game": str(game), "subject": str(subject),
            "feature_version": str(fver or ""), "source": str(source or ""),
            "definition_key": str(dkey or ""),
            "available_from": str(available or ""),
            "available_from_norm": _norm_start(available),
            "available_until": (None if until in (None, "")
                                else str(until)),
            "available_until_norm": (_norm_start(until)
                                     if until not in (None, "") else None),
            "date": _date_text(day) if day not in (None, "") else None,
            "body_sha256": digest, "revision_id": revision_id,
            "body_bytes": int(body_bytes or 0),
        })
    return output


def _same_advanced_revision(legacy, sidecar, *, ignore_definition=False):
    if str(legacy["game"]) != str(sidecar["game"]):
        return False
    if str(legacy["subject"]) != str(sidecar["subject"]):
        return False
    if str(legacy["feature_version"]) != str(sidecar["feature_version"]):
        return False
    if (legacy.get("source") is not None
            and str(legacy["source"]) != str(sidecar.get("source") or "")):
        return False
    if (not ignore_definition and legacy.get("definition_key") is not None
            and str(legacy["definition_key"])
            != str(sidecar.get("definition_key") or "")):
        return False
    if legacy.get("available_from_norm") != sidecar.get("available_from_norm"):
        return False
    if (legacy.get("body_sha256") is not None
            and sidecar.get("body_sha256") is not None
            and str(legacy["body_sha256"]) != str(sidecar["body_sha256"])):
        return False
    return True


def _pair_advanced_rows(legacy_rows, sidecar_rows):
    paired = {}
    used = set()
    for index, legacy in enumerate(legacy_rows):
        matched = []
        for s_index, sidecar in enumerate(sidecar_rows):
            if s_index in used:
                continue
            if _same_advanced_revision(legacy, sidecar):
                matched.append((s_index, sidecar))
        for s_index, _sidecar in matched:
            used.add(s_index)
        paired[index] = [sidecar for _s_index, sidecar in matched]
    # Legacy tables have no definition_key column.  When an explicit
    # definition_key was supplied to the writer, recomputing it from the body
    # may differ; pair those rows on the remaining semantic identity so a
    # legacy deletion cannot orphan its sidecar revision.
    for index, legacy in enumerate(legacy_rows):
        if paired.get(index):
            continue
        for s_index, sidecar in enumerate(sidecar_rows):
            if s_index in used:
                continue
            if _same_advanced_revision(legacy, sidecar,
                                       ignore_definition=True):
                used.add(s_index)
                paired.setdefault(index, []).append(sidecar)
                break
    remaining = [row for index, row in enumerate(sidecar_rows)
                 if index not in used]
    return paired, remaining


def _advanced_first_known(db, kind, game, subject, feature_version):
    kind = str(kind)
    table = advanced_table_for_kind(kind)
    entity_col = "player" if kind == ADVANCED_PLAYER else "team"
    candidates = []
    if _table_exists(db, "feature_revision_coverage"):
        try:
            for (value,) in db.execute(
                    """SELECT first_known_from FROM feature_revision_coverage
                       WHERE kind=? AND game=? AND subject=?
                         AND feature_version=?""",
                    (kind, str(game), str(subject), str(feature_version))):
                if value not in (None, ""):
                    candidates.append(str(value))
        except sqlite3.Error:
            pass
    if _table_exists(db, table) and _col_exists(db, table, "available_from"):
        try:
            row = db.execute(
                f"""SELECT MIN(available_from) FROM {table}
                    WHERE game=? AND {entity_col}=? AND feature_version=?""",
                (str(game), str(subject), str(feature_version))).fetchone()
            if row is not None and row[0] not in (None, ""):
                candidates.append(str(row[0]))
        except sqlite3.Error:
            pass
    if not candidates:
        return None
    try:
        return min(candidates, key=_epoch_key)
    except Exception:
        return sorted(candidates)[0]


def _advanced_valid_until_map(legacy_rows):
    groups = {}
    for row in legacy_rows:
        group = (row["game"], row["subject"], row["feature_version"],
                 row.get("source") or "", row.get("definition_key") or "")
        groups.setdefault(group, []).append(row)
    result = {}
    for rows in groups.values():
        for row in rows:
            later = [other["available_from_norm"] for other in rows
                     if other["available_from_norm"]
                     and other["available_from_norm"] > row["available_from_norm"]]
            result[id(row)] = min(later) if later else None
    return result


def _advanced_item_pin(kind, item, pins):
    if pins is None:
        return None
    legacy = item.get("legacy")
    sidecars = item.get("sidecar") or []
    legacy_until = item.get("legacy_valid_until")
    if legacy is not None:
        pin = _advanced_protection_pin(
            kind, game=legacy["game"], subject=legacy["subject"],
            feature_version=legacy["feature_version"],
            available_from=legacy["available_from"],
            valid_until=legacy_until, date_text=legacy.get("date"),
            pins=pins, source=legacy.get("source"),
            definition_key=legacy.get("definition_key"))
        if pin is not None:
            return pin
    for sidecar in sidecars:
        pin = _advanced_protection_pin(
            kind, game=sidecar["game"], subject=sidecar["subject"],
            feature_version=sidecar["feature_version"],
            available_from=sidecar["available_from"],
            valid_until=(sidecar.get("available_until") or legacy_until),
            date_text=sidecar.get("date"), pins=pins,
            source=sidecar.get("source"),
            definition_key=sidecar.get("definition_key"))
        if pin is not None:
            return pin
    return None


def _season_prefixes(seasons):
    if seasons is None:
        return None
    values = [seasons] if isinstance(seasons, (int, str)) else list(seasons)
    return {f"002{(int(season) - 1) % 100:02d}" for season in values}


def _in_season_scope(game, prefixes):
    if prefixes is None:
        return True
    return any(str(game).startswith(prefix) for prefix in prefixes)


def _empty_advanced_plan(kind):
    return {
        "kind": str(kind), "table": advanced_table_for_kind(kind),
        "legacyRows": 0, "sidecarRows": 0,
        "activeLegacyRows": 0, "activeSidecarRows": 0,
        "outOfSeasonRows": 0, "afterDateRows": 0, "undatedRows": 0,
        "eligible": [], "protected": [],
        "eligibleLegacyRows": 0, "eligibleSidecarRows": 0,
        "protectedLegacyRows": 0, "protectedSidecarRows": 0,
        "protectedReasons": {},
    }


def plan_advanced_prune(db, kind, *, version, before_date=None, seasons=None,
                        pins=None):
    """Build a protection-aware, provider-scoped prune plan (read-only)."""
    kind = str(kind)
    plan = _empty_advanced_plan(kind)
    before_text = _date_text(before_date) if before_date is not None else None
    prefixes = _season_prefixes(seasons)
    legacy_rows = advanced_legacy_revisions(db, kind, version=version)
    sidecar_rows = advanced_sidecar_revisions(db, kind, version=version)
    plan["legacyRows"] = len(legacy_rows)
    plan["sidecarRows"] = len(sidecar_rows)
    valid_until = _advanced_valid_until_map(legacy_rows)

    def group_key(row):
        return (row["game"], row["subject"], row["feature_version"],
                row.get("source") or "", row.get("definition_key") or "")

    legacy_groups = {}
    for row in legacy_rows:
        legacy_groups.setdefault(group_key(row), []).append(row)
    active_legacy_ids = set()
    for rows in legacy_groups.values():
        ordered = sorted(rows, key=lambda row: (
            row["available_from_norm"], row["game"], row["subject"]))
        if ordered:
            active_legacy_ids.add(id(ordered[-1]))
    plan["activeLegacyRows"] = len(active_legacy_ids)

    paired, remaining_sidecar = _pair_advanced_rows(legacy_rows, sidecar_rows)
    legacy_index = {id(row): index for index, row in enumerate(legacy_rows)}
    legacy_candidates = []
    for row in legacy_rows:
        if id(row) in active_legacy_ids:
            continue
        if not _in_season_scope(row["game"], prefixes):
            plan["outOfSeasonRows"] += 1
            continue
        if before_text is not None:
            if row.get("date") is None:
                plan["undatedRows"] += 1
                continue
            if row["date"] > before_text:
                plan["afterDateRows"] += 1
                continue
        item = {
            "kind": kind, "table": plan["table"], "legacy": row,
            "legacy_valid_until": valid_until.get(id(row)),
            "sidecar": list(paired.get(legacy_index[id(row)], [])),
            "first_known_from": _advanced_first_known(
                db, kind, row["game"], row["subject"],
                row["feature_version"]),
        }
        legacy_candidates.append(item)

    # Sidecar rows paired to a legacy row that is retained are retained with it.
    retained_sidecar = {id(sidecar) for index, row in enumerate(legacy_rows)
                        if index not in {legacy_index[id(item["legacy"])]
                                         for item in legacy_candidates}
                        for sidecar in paired.get(index, [])}
    sidecar_groups = {}
    for row in remaining_sidecar:
        sidecar_groups.setdefault(group_key(row), []).append(row)
    active_sidecar_ids = set()
    for rows in sidecar_groups.values():
        ordered = sorted(rows, key=lambda row: (
            row["available_from_norm"], row["game"], row["subject"]))
        if ordered:
            active_sidecar_ids.add(id(ordered[-1]))
    plan["activeSidecarRows"] = len(active_sidecar_ids)

    sidecar_candidates = []
    for row in remaining_sidecar:
        if id(row) in retained_sidecar:
            continue
        if id(row) in active_sidecar_ids:
            continue
        if not _in_season_scope(row["game"], prefixes):
            plan["outOfSeasonRows"] += 1
            continue
        if before_text is not None:
            if row.get("date") is None:
                plan["undatedRows"] += 1
                continue
            if row["date"] > before_text:
                plan["afterDateRows"] += 1
                continue
        sidecar_candidates.append({
            "kind": kind, "table": plan["table"], "legacy": None,
            "legacy_valid_until": None, "sidecar": [row],
            "first_known_from": _advanced_first_known(
                db, kind, row["game"], row["subject"],
                row["feature_version"]),
        })

    reasons = {}
    for item in legacy_candidates + sidecar_candidates:
        pin = _advanced_item_pin(kind, item, pins)
        legacy = item.get("legacy")
        sidecar_count = len(item.get("sidecar") or [])
        if pin is not None:
            key = _pin_reason_key(pin)
            reasons[key] = (reasons.get(key, 0)
                            + (1 if legacy is not None else 0)
                            + sidecar_count)
            plan["protected"].append({
                "kind": kind, "table": plan["table"],
                "game": (legacy or item["sidecar"][0])["game"],
                "player" if kind == ADVANCED_PLAYER else "team":
                    (legacy or item["sidecar"][0])["subject"],
                "featureVersion": (legacy or item["sidecar"][0])[
                    "feature_version"],
                "availableFrom": (legacy or item["sidecar"][0])[
                    "available_from"],
                "date": (legacy or item["sidecar"][0]).get("date"),
                "protectedBy": pin.get("source"),
                "protectedReason": pin.get("reason"),
                "protectedSourceGroup": pin.get("sourceGroup"),
                "hasLegacyRow": legacy is not None,
                "sidecarRevisionCount": sidecar_count,
            })
            if legacy is not None:
                plan["protectedLegacyRows"] += 1
            plan["protectedSidecarRows"] += sidecar_count
            continue
        plan["eligible"].append(item)
        if legacy is not None:
            plan["eligibleLegacyRows"] += 1
        plan["eligibleSidecarRows"] += sidecar_count
    plan["protectedReasons"] = dict(sorted(reasons.items()))
    return plan


def plan_advanced_prune_stale(db, kind, *, version, seasons, cutoff, pins=None):
    """Build a protection-aware cutoff prune_stale plan scoped by season."""
    kind = str(kind)
    plan = _empty_advanced_plan(kind)
    cutoff_text = _date_text(cutoff)
    prefixes = _season_prefixes(seasons) or set()
    legacy_rows = advanced_legacy_revisions(db, kind, version=version)
    sidecar_rows = advanced_sidecar_revisions(db, kind, version=version)
    plan["legacyRows"] = len(legacy_rows)
    plan["sidecarRows"] = len(sidecar_rows)
    valid_until = _advanced_valid_until_map(legacy_rows)
    paired, remaining_sidecar = _pair_advanced_rows(legacy_rows, sidecar_rows)
    paired_sidecar_ids = set()
    stale_items = []
    for index, row in enumerate(legacy_rows):
        attached = list(paired.get(index, []))
        for sidecar in attached:
            paired_sidecar_ids.add(id(sidecar))
        if not _in_season_scope(row["game"], prefixes):
            plan["outOfSeasonRows"] += 1
            continue
        if cutoff_text is None or row.get("date") is None:
            plan["undatedRows"] += 1
            continue
        if row["date"] <= cutoff_text:
            continue
        stale_items.append({
            "kind": kind, "table": plan["table"], "legacy": row,
            "legacy_valid_until": valid_until.get(id(row)),
            "sidecar": attached,
            "first_known_from": _advanced_first_known(
                db, kind, row["game"], row["subject"],
                row["feature_version"]),
        })
    for row in remaining_sidecar:
        if id(row) in paired_sidecar_ids:
            continue
        if not _in_season_scope(row["game"], prefixes):
            plan["outOfSeasonRows"] += 1
            continue
        if cutoff_text is None or row.get("date") is None:
            plan["undatedRows"] += 1
            continue
        if row["date"] <= cutoff_text:
            continue
        stale_items.append({
            "kind": kind, "table": plan["table"], "legacy": None,
            "legacy_valid_until": None, "sidecar": [row],
            "first_known_from": _advanced_first_known(
                db, kind, row["game"], row["subject"],
                row["feature_version"]),
        })
    reasons = {}
    for item in stale_items:
        legacy = item.get("legacy")
        sidecar_count = len(item.get("sidecar") or [])
        pin = _advanced_item_pin(kind, item, pins)
        if pin is not None:
            key = _pin_reason_key(pin)
            reasons[key] = (reasons.get(key, 0)
                            + (1 if legacy is not None else 0)
                            + sidecar_count)
            plan["protected"].append({
                "kind": kind, "table": plan["table"],
                "game": (legacy or item["sidecar"][0])["game"],
                "player" if kind == ADVANCED_PLAYER else "team":
                    (legacy or item["sidecar"][0])["subject"],
                "featureVersion": (legacy or item["sidecar"][0])[
                    "feature_version"],
                "availableFrom": (legacy or item["sidecar"][0])[
                    "available_from"],
                "date": (legacy or item["sidecar"][0]).get("date"),
                "protectedBy": pin.get("source"),
                "protectedReason": pin.get("reason"),
                "protectedSourceGroup": pin.get("sourceGroup"),
                "hasLegacyRow": legacy is not None,
                "sidecarRevisionCount": sidecar_count,
            })
            if legacy is not None:
                plan["protectedLegacyRows"] += 1
            plan["protectedSidecarRows"] += sidecar_count
            continue
        plan["eligible"].append(item)
        if legacy is not None:
            plan["eligibleLegacyRows"] += 1
        plan["eligibleSidecarRows"] += sidecar_count
    plan["protectedReasons"] = dict(sorted(reasons.items()))
    return plan


def _ensure_compact_expiry_schema(db):
    from . import input_retention
    if not input_retention._table_exists(db, "compact_input_expirations"):
        input_retention.ensure_schema(db)


def _insert_compact_advanced_expiration(db, *, kind, table, game, subject,
                                        feature_version, date_text,
                                        available_from, available_until,
                                        body_sha256, body_bytes,
                                        first_known_from, reason, pruned_at,
                                        run_id=None):
    from . import input_retention
    entity_col = "player" if str(kind) == ADVANCED_PLAYER else "team"
    entity = [str(game), str(subject), str(feature_version)]
    entity_label = "|".join(entity)
    version_key = available_from
    parsed = optional_timestamp(available_from)
    if parsed is not None:
        version_key = parsed.isoformat()
    valid_until = None
    if available_until not in (None, ""):
        parsed_until = optional_timestamp(available_until)
        valid_until = (parsed_until.isoformat() if parsed_until is not None
                       else str(available_until))
    detail = {
        "contractVersion": CONTRACT_VERSION,
        "sourceContract": "a13c-input-retention-1",
        "table": table, "kind": table, "baseKind": table,
        "strategy": "versioned",
        "entityColumns": ["game", entity_col, "feature_version"],
        "pkColumns": ["game", entity_col, "feature_version",
                      "available_from"],
        "entityKey": entity, "versionKey": version_key,
        "eventDate": date_text, "validFrom": version_key,
        "validUntil": valid_until,
        "firstKnownFrom": first_known_from,
        "bodySha256": body_sha256, "bodyBytes": int(body_bytes or 0),
    }
    detail_text = json.dumps(detail, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), default=str)
    db.execute(
        """INSERT INTO compact_input_expirations
           (kind,table_name,entity_key,entity_label,version_key,
            valid_until,event_date,first_known_from,body_sha256,
            body_bytes,reason,run_id,expired_at,detail)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (table, table, json.dumps(entity), entity_label, version_key,
         valid_until, date_text, first_known_from, body_sha256,
         int(body_bytes or 0), str(reason), run_id, pruned_at, detail_text))


def apply_advanced_expiry_items(db, items, *, reason, pruned_at=None,
                                run_id=None, compact_audit=True):
    """Delete exact eligible legacy and sidecar revisions with consistent audits.

    Runs inside its own savepoint and never commits; a failure rolls back all
    legacy rows, sidecar rows and audit inserts made by this call.
    """
    items = list(items or [])
    stats = {"legacyDeleted": 0, "sidecarExpired": 0,
             "featureAuditRows": 0, "compactAuditRows": 0}
    if not items:
        return stats
    stamp = pruned_at or _utc_now()
    if not _table_exists(db, "feature_revision_expirations"):
        ensure_schema(db)
    if compact_audit:
        _ensure_compact_expiry_schema(db)
    savepoint = "d30_advanced_expiry_items"
    # Keep the mutations in the caller's transaction when one is open; if no
    # transaction is active, start one explicitly so RELEASE SAVEPOINT does
    # not auto-commit before the caller's own commit/rollback boundary.
    started_transaction = not db.in_transaction
    if started_transaction:
        db.execute("BEGIN")
    db.execute(f"SAVEPOINT {savepoint}")
    try:
        for item in items:
            kind = str(item.get("kind"))
            table = advanced_table_for_kind(kind)
            entity_col = "player" if kind == ADVANCED_PLAYER else "team"
            legacy = item.get("legacy")
            sidecars = list(item.get("sidecar") or [])
            valid_until_text = item.get("legacy_valid_until")
            if not valid_until_text and sidecars:
                valid_until_text = sidecars[0].get("available_until_norm")
                if not valid_until_text:
                    valid_until_text = sidecars[0].get("available_until")
            compact_written = False
            if sidecars:
                for sidecar in sidecars:
                    db.execute(
                        """INSERT INTO feature_revision_expirations
                           (kind,game,subject,feature_version,source,
                            definition_key,date,available_from,available_until,
                            body_sha256,revision_id,reason,pruned_at,detail)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (kind, sidecar["game"], sidecar["subject"],
                         sidecar["feature_version"], sidecar.get("source"),
                         sidecar.get("definition_key"), sidecar.get("date"),
                         str(sidecar.get("available_from") or ""),
                         sidecar.get("available_until"),
                         sidecar.get("body_sha256"),
                         sidecar.get("revision_id"), str(reason), stamp,
                         "explicit opt-in pruning removed historical "
                         "feature revision"))
                    db.execute(
                        """DELETE FROM feature_revisions
                           WHERE kind=? AND game=? AND subject=?
                             AND feature_version=? AND source=?
                             AND definition_key=? AND available_from=?""",
                        (kind, sidecar["game"], sidecar["subject"],
                         sidecar["feature_version"], sidecar.get("source"),
                         sidecar.get("definition_key"),
                         sidecar.get("available_from")))
                    stats["featureAuditRows"] += 1
                    stats["sidecarExpired"] += 1
                    if compact_audit:
                        _insert_compact_advanced_expiration(
                            db, kind=kind, table=table,
                            game=sidecar["game"], subject=sidecar["subject"],
                            feature_version=sidecar["feature_version"],
                            date_text=sidecar.get("date"),
                            available_from=(sidecar.get("available_from_norm")
                                            or sidecar.get("available_from")),
                            available_until=(
                                sidecar.get("available_until_norm")
                                or sidecar.get("available_until")
                                or valid_until_text),
                            body_sha256=sidecar.get("body_sha256"),
                            body_bytes=sidecar.get("body_bytes", 0),
                            first_known_from=item.get("first_known_from"),
                            reason=reason, pruned_at=stamp, run_id=run_id)
                        stats["compactAuditRows"] += 1
                        compact_written = True
            elif legacy is not None:
                db.execute(
                    """INSERT INTO feature_revision_expirations
                       (kind,game,subject,feature_version,source,definition_key,
                        date,available_from,available_until,body_sha256,
                        revision_id,reason,pruned_at,detail)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (kind, legacy["game"], legacy["subject"],
                     legacy["feature_version"], legacy.get("source"),
                     legacy.get("definition_key"), legacy.get("date"),
                     str(legacy.get("available_from_norm")
                         or legacy.get("available_from") or ""),
                     (optional_timestamp(valid_until_text).isoformat()
                      if optional_timestamp(valid_until_text) is not None
                      else None),
                     legacy.get("body_sha256"), None, str(reason), stamp,
                     "explicit opt-in pruning removed legacy row without "
                     "sidecar"))
                stats["featureAuditRows"] += 1
            if legacy is not None:
                clauses = ["game=?", f"{entity_col}=?",
                           "feature_version=?", "available_from=?"]
                args = [legacy["game"], legacy["subject"],
                        legacy["feature_version"],
                        legacy.get("available_from")]
                if (legacy.get("source") is not None
                        and _col_exists(db, table, "source")):
                    clauses.append("source=?")
                    args.append(legacy.get("source"))
                cursor = db.execute(
                    f"DELETE FROM {table} WHERE " + " AND ".join(clauses),
                    args)
                stats["legacyDeleted"] += int(cursor.rowcount or 0)
                if compact_audit and not compact_written:
                    _insert_compact_advanced_expiration(
                        db, kind=kind, table=table, game=legacy["game"],
                        subject=legacy["subject"],
                        feature_version=legacy["feature_version"],
                        date_text=legacy.get("date"),
                        available_from=(legacy.get("available_from_norm")
                                        or legacy.get("available_from")),
                        available_until=valid_until_text,
                        body_sha256=legacy.get("body_sha256"),
                        body_bytes=legacy.get("body_bytes", 0),
                        first_known_from=item.get("first_known_from"),
                        reason=reason, pruned_at=stamp, run_id=run_id)
                    stats["compactAuditRows"] += 1
        db.execute(f"RELEASE SAVEPOINT {savepoint}")
    except Exception:
        db.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
        db.execute(f"RELEASE SAVEPOINT {savepoint}")
        if started_transaction:
            db.rollback()
        raise
    return stats


def expire_advanced_legacy_rows(db, kind, doomed, *, version,
                                reason="prune_advanced_features",
                                pruned_at=None, run_id=None, pins=None):
    """Record explicit expiry and remove matching sidecar/legacy rows.

    Backwards-compatible entry point; D30 callers use the protection-aware
    plan/apply helpers which keep legacy rows, sidecar revisions and audits
    consistent in one transaction.
    """
    kind = str(kind)
    legacy_rows = advanced_legacy_revisions(db, kind, version=version)
    sidecar_rows = advanced_sidecar_revisions(db, kind, version=version)
    paired, remaining_sidecar = _pair_advanced_rows(legacy_rows, sidecar_rows)
    valid_until = _advanced_valid_until_map(legacy_rows)
    items = []
    protected = 0
    for entry in doomed or []:
        if isinstance(entry, dict):
            game = entry.get("game")
            subject = (entry.get("subject") or entry.get("player")
                       or entry.get("team"))
            feature_version = entry.get("feature_version", version)
            available = entry.get("available_from")
            source = entry.get("source")
        else:
            game, subject, feature_version, available = entry
            source = None
        if game is None or subject is None:
            continue
        target = _norm_start(available)
        matched_index = None
        for index, row in enumerate(legacy_rows):
            if (row["game"] == str(game)
                    and row["subject"] == str(subject)
                    and row["feature_version"] == str(feature_version or version)
                    and row["available_from_norm"] == target
                    and (source is None or row.get("source") == str(source))):
                matched_index = index
                break
        if matched_index is None:
            # Raw legacy rows were filtered out of the candidate listing.
            sidecar_match = next((
                row for row in remaining_sidecar
                if row["game"] == str(game)
                and row["subject"] == str(subject)
                and row["feature_version"] == str(feature_version or version)
                and row["available_from_norm"] == target), None)
            item = {
                "kind": kind, "table": advanced_table_for_kind(kind),
                "legacy": None,
                "legacy_valid_until": None,
                "sidecar": [sidecar_match] if sidecar_match else [],
                "first_known_from": _advanced_first_known(
                    db, kind, game, subject, feature_version or version),
            }
        else:
            row = legacy_rows[matched_index]
            item = {
                "kind": kind, "table": advanced_table_for_kind(kind),
                "legacy": row,
                "legacy_valid_until": valid_until.get(id(row)),
                "sidecar": list(paired.get(matched_index, [])),
                "first_known_from": _advanced_first_known(
                    db, kind, row["game"], row["subject"],
                    row["feature_version"]),
            }
            legacy_rows[matched_index] = {"_consumed": True}
        if not item["legacy"] and not item["sidecar"]:
            continue
        pin = _advanced_item_pin(kind, item, pins)
        if pin is not None:
            protected += 1
            continue
        items.append(item)
    stats = apply_advanced_expiry_items(
        db, items, reason=reason, pruned_at=pruned_at, run_id=run_id)
    stats["expired"] = (int(stats.get("legacyDeleted") or 0)
                        + int(stats.get("sidecarExpired") or 0))
    stats["protected"] = protected
    return stats


def expire_sidecar_where(db, kind, *, version, date_after=None, reason,
                         pruned_at=None, predicate=None, pins=None,
                         season_codes=None, write_compact_audit=False,
                         run_id=None):
    """Expire matching sidecar revisions (used by prune_stale/opportunity cleanup)."""
    try:
        rows = list(db.execute(
            """SELECT game,subject,feature_version,source,definition_key,
                      available_from,available_until,date,body_sha256,revision_id
               FROM feature_revisions
               WHERE kind=? AND feature_version=?""",
            (str(kind), str(version))))
    except sqlite3.Error:
        return {"expired": 0}
    stamp = pruned_at or _utc_now()
    if not rows:
        return {"expired": 0}
    if write_compact_audit and str(kind) in ADVANCED_TABLES:
        _ensure_compact_expiry_schema(db)
    started_transaction = not db.in_transaction
    if started_transaction:
        db.execute("BEGIN")
    savepoint = "d30_expire_sidecar_where"
    db.execute(f"SAVEPOINT {savepoint}")
    count = 0
    try:
        for (game, subject, fver, source, dkey, available, until, date_text,
             digest, revision_id) in rows:
            if season_codes and not any(str(game).startswith(str(code).rstrip("%"))
                                        for code in season_codes):
                continue
            if date_after is not None and not (str(date_text or "") > str(date_after)):
                continue
            if predicate is not None and not predicate({
                    "game": game, "subject": subject, "feature_version": fver,
                    "source": source, "date": date_text,
                    "available_from": available}):
                continue
            if pins is not None and str(kind) in ADVANCED_TABLES:
                if _advanced_protection_pin(
                        kind, game=game, subject=subject, feature_version=fver,
                        available_from=available,
                        valid_until=(until if until not in (None, "") else None),
                        date_text=date_text, pins=pins, source=source,
                        definition_key=dkey) is not None:
                    continue
            db.execute(
                """INSERT INTO feature_revision_expirations
                   (kind,game,subject,feature_version,source,definition_key,date,
                    available_from,available_until,body_sha256,revision_id,reason,
                    pruned_at,detail)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (str(kind), str(game), str(subject), str(fver), source, dkey,
                 date_text, str(available), until, digest, revision_id,
                 str(reason), stamp,
                 "explicit opt-in cleanup removed historical feature revision"))
            db.execute(
                """DELETE FROM feature_revisions
                   WHERE kind=? AND game=? AND subject=? AND feature_version=?
                     AND source=? AND definition_key=? AND available_from=?""",
                (str(kind), str(game), str(subject), str(fver), source, dkey,
                 str(available)))
            if write_compact_audit and str(kind) in ADVANCED_TABLES:
                _insert_compact_advanced_expiration(
                    db, kind=kind, table=advanced_table_for_kind(kind),
                    game=game, subject=subject, feature_version=fver,
                    date_text=date_text, available_from=_norm_start(available),
                    available_until=(_norm_start(until)
                                     if until not in (None, "") else None),
                    body_sha256=digest, body_bytes=0,
                    first_known_from=_advanced_first_known(
                        db, kind, game, subject, fver),
                    reason=reason, pruned_at=stamp, run_id=run_id)
            count += 1
        db.execute(f"RELEASE SAVEPOINT {savepoint}")
    except Exception:
        db.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
        db.execute(f"RELEASE SAVEPOINT {savepoint}")
        if started_transaction:
            db.rollback()
        raise
    return {"expired": count}


def expire_sidecar_for_legacy_row(db, kind, *, game, subject,
                                  feature_version, available_from,
                                  date_text=None, source=None,
                                  body_sha256=None, valid_until=None,
                                  reason="opt_in_compact_input_retention",
                                  pruned_at=None, run_id=None):
    """Expire the sidecar revision corresponding to a legacy row (compact hook)."""
    kind = str(kind)
    if kind not in ADVANCED_TABLES or not _table_exists(db, "feature_revisions"):
        return {"expired": 0}
    target = _norm_start(available_from)
    rows = [row for row in advanced_sidecar_revisions(db, kind)
            if row["game"] == str(game)
            and row["subject"] == str(subject)
            and row["feature_version"] == str(feature_version or "")
            and row["available_from_norm"] == target
            and (source is None or row.get("source") == str(source))
            and (body_sha256 is None
                 or row.get("body_sha256") == str(body_sha256))]
    if not rows:
        rows = [row for row in advanced_sidecar_revisions(db, kind)
                if row["game"] == str(game)
                and row["subject"] == str(subject)
                and row["feature_version"] == str(feature_version or "")
                and row["available_from_norm"] == target
                and (source is None or row.get("source") == str(source))]
    items = [{
        "kind": kind, "table": advanced_table_for_kind(kind),
        "legacy": None, "legacy_valid_until": valid_until,
        "sidecar": [row],
        "first_known_from": _advanced_first_known(
            db, kind, game, subject, feature_version or ""),
    } for row in rows]
    stats = apply_advanced_expiry_items(
        db, items, reason=reason, pruned_at=pruned_at, run_id=run_id,
        compact_audit=False)
    return {"expired": stats["sidecarExpired"],
            "featureAuditRows": stats["featureAuditRows"]}


# ---------------------------------------------------------------------------
# Reader/resolver

def _inject_metadata(body, record, *, available_until=None):
    result = dict(body) if isinstance(body, dict) else {}
    start = record.get("available_from")
    # Normalize availability in the returned feature body for UTC equivalence.
    if start:
        result["availableFrom"] = start
    if available_until:
        result["availableUntil"] = available_until
    result["evidenceQuality"] = record.get("evidence_quality") or "unknown"
    result["availabilityBasis"] = record.get("available_basis") or "unknown"
    result["legacyEvidence"] = bool(record.get("legacy"))
    result["retrospectiveApproximation"] = bool(
        record.get("retrospective_approximation"))
    result["verifiedBackdated"] = bool(record.get("verified_backdated"))
    result["revisionId"] = record.get("revision_id")
    result["bodySha256"] = record.get("body_sha256")
    if record.get("observed_at") is not None:
        result["observedAt"] = record["observed_at"]
    if record.get("computed_at") is not None:
        result["computedAt"] = record["computed_at"]
    if record.get("source_revision") is not None:
        result["sourceRevision"] = record["source_revision"]
    return result


def _record_sort_key(record):
    return (_epoch_key(record.get("available_from")), str(record.get("source") or ""),
            str(record.get("definition_key") or ""),
            str(record.get("revision_id") or ""), str(record.get("body_sha256") or ""))


def _record_eligible(record, as_of_dt):
    if as_of_dt is None:
        return True
    start_dt = optional_timestamp(record.get("available_from"))
    until_dt = optional_timestamp(record.get("available_until"))
    if start_dt is not None and start_dt > as_of_dt:
        return False
    if until_dt is not None and until_dt <= as_of_dt:
        return False
    return True


def _select_from_group(records, as_of_dt):
    if as_of_dt is None:
        if not records:
            return None
        return max(records, key=_record_sort_key)
    eligible = [record for record in records if _record_eligible(record, as_of_dt)]
    if not eligible:
        return None
    # Prefer the latest available_from; interval exclusivity guarantees at most
    # one active version per group but deterministic tie-breaking handles
    # malformed external rows.
    return max(eligible, key=_record_sort_key)


def _synthesize_legacy_record(row, kind):
    """Build a sidecar-shaped record for a raw legacy row not yet migrated."""
    base = _legacy_record_item(row, _utc_now())
    # Mark unregistered raw rows as legacy too and label proxies explicitly.
    return {
        "existing": True,
        "kind": kind, "game": base["game"], "subject": base["subject"],
        "feature_version": base["feature_version"], "source": base["source"],
        "definition_key": base["definition_key"],
        "available_from": base["available_from"],
        "available_until": None,
        "date": base["date"], "body_sha256": base["body_sha256"],
        "revision_id": base["revision_id"], "body": base["body"],
        "body_blob": base["body_blob"],
        "observed_at": base["observed_at"], "computed_at": base["computed_at"],
        "available_basis": base["available_basis"],
        "evidence_quality": base["evidence_quality"],
        "legacy": 1,
        "retrospective_approximation": base["retrospective_approximation"],
        "verified_backdated": 0,
        "source_revision": base["source_revision"],
        "recorded_at": base["recorded_at"],
    }


class FeatureRevisionResolver:
    """Shared as-of resolver over feature_revisions plus raw legacy fallback."""

    def __init__(self, db, kinds=None, *, feature_version=None, source=None,
                 definition_key=None):
        self.db = db
        self.kinds = tuple(kinds) if kinds is not None else FEATURE_KINDS
        self.feature_version = feature_version
        self.source_filter = source
        self.definition_filter = definition_key
        self._records = {}
        self._legacy_fallback_count = {}
        self._coverage = {}
        self._expirations = {}
        self._load()

    def _sidecar_rows(self, kind, version, source, definition_key):
        clauses = ["kind=?"]
        args = [str(kind)]
        if version is not None:
            clauses.append("feature_version=?")
            args.append(str(version))
        if source is not None:
            clauses.append("source=?")
            args.append(str(source))
        if definition_key is not None:
            clauses.append("definition_key=?")
            args.append(str(definition_key))
        try:
            rows = self.db.execute(
                """SELECT game,subject,feature_version,source,definition_key,
                          available_from,available_until,date,body_sha256,
                          revision_id,body,observed_at,computed_at,
                          available_basis,evidence_quality,legacy,
                          retrospective_approximation,verified_backdated,
                          source_revision,recorded_at
                   FROM feature_revisions WHERE """ + " AND ".join(clauses),
                args).fetchall()
        except sqlite3.Error:
            return []
        output = []
        for row in rows:
            (game, subject, fver, src, dkey, available_from, available_until,
             date_text, digest, revision_id, body_blob, observed_at,
             computed_at, basis, quality, legacy, retro, backdated,
             source_revision, recorded_at) = row
            body = _decode_legacy_body(kind, body_blob)
            if body is None:
                try:
                    body = json.loads(gzip.decompress(bytes(body_blob)))
                except Exception:
                    body = {}
            output.append({
                "existing": True, "kind": str(kind), "game": str(game),
                "subject": str(subject), "feature_version": str(fver),
                "source": str(src), "definition_key": str(dkey),
                "available_from": str(available_from),
                "available_until": available_until,
                "date": date_text, "body_sha256": digest,
                "revision_id": revision_id, "body": body,
                "body_blob": bytes(body_blob),
                "observed_at": observed_at, "computed_at": computed_at,
                "available_basis": basis, "evidence_quality": quality,
                "legacy": int(legacy or 0),
                "retrospective_approximation": int(retro or 0),
                "verified_backdated": int(backdated or 0),
                "source_revision": source_revision,
                "recorded_at": recorded_at,
            })
        return output

    def _load(self):
        for kind in self.kinds:
            records = {}
            sidecar = self._sidecar_rows(kind, self.feature_version,
                                         self.source_filter,
                                         self.definition_filter)
            sidecar_keys = {}
            for record in sidecar:
                group = (record["game"], record["subject"],
                         record["feature_version"], record["source"],
                         record["definition_key"])
                records.setdefault(group, []).append(record)
                sidecar_keys.setdefault((
                    record["game"], record["subject"],
                    record["feature_version"], _norm_start(record["available_from"])),
                    set()).add(record["body_sha256"])
            fallback_count = 0
            # Legacy rows injected after migration or from databases where the
            # migration has not run yet remain readable with explicit flags.
            for row in _legacy_rows(self.db, kind):
                version = row["feature_version"]
                if self.feature_version is not None and version != str(self.feature_version):
                    continue
                source = str(row.get("source") or "legacy_unknown")
                if self.source_filter is not None and source != str(self.source_filter):
                    continue
                sysrec = _synthesize_legacy_record(row, kind)
                if self.definition_filter is not None and (
                        sysrec["definition_key"] != str(self.definition_filter)):
                    continue
                key4 = (sysrec["game"], sysrec["subject"],
                        sysrec["feature_version"],
                        _norm_start(sysrec["available_from"]))
                digests = sidecar_keys.get(key4)
                if digests is not None and sysrec["body_sha256"] in digests:
                    continue
                if digests is not None and digests:
                    # A raw legacy overwrite at the same timestamp as a known
                    # sidecar revision: keep both; deterministic selection will
                    # prefer sidecar/latest revision identity.
                    pass
                group = (sysrec["game"], sysrec["subject"],
                         sysrec["feature_version"], sysrec["source"],
                         sysrec["definition_key"])
                records.setdefault(group, []).append(sysrec)
                fallback_count += 1
            for versions in records.values():
                versions.sort(key=_record_sort_key)
            self._records[kind] = records
            self._legacy_fallback_count[kind] = fallback_count
            coverage = {}
            try:
                clauses = ["kind=?"]
                args = [str(kind)]
                if self.feature_version is not None:
                    clauses.append("feature_version=?")
                    args.append(str(self.feature_version))
                if self.source_filter is not None:
                    clauses.append("source=?")
                    args.append(str(self.source_filter))
                if self.definition_filter is not None:
                    clauses.append("definition_key=?")
                    args.append(str(self.definition_filter))
                for (game, subject, fver, source, dkey, first_known, first_avail,
                     latest_avail, legacy, retro, updated_at) in self.db.execute(
                        """SELECT game,subject,feature_version,source,
                                  definition_key,first_known_from,
                                  first_available_from,latest_available_from,
                                  legacy,retrospective_approximation,updated_at
                           FROM feature_revision_coverage WHERE """
                        + " AND ".join(clauses), args):
                    key = (str(game), str(subject), str(fver), str(source),
                           str(dkey))
                    coverage[key] = {
                        "firstKnownFrom": first_known,
                        "first_available_from": first_avail,
                        "latest_available_from": latest_avail,
                        "legacy": bool(legacy),
                        "retrospective_approximation": bool(retro),
                        "updated_at": updated_at,
                    }
            except sqlite3.Error:
                coverage = {}
            self._coverage[kind] = coverage
            expirations = {}
            try:
                clauses = ["kind=?"]
                args = [str(kind)]
                if self.feature_version is not None:
                    clauses.append("feature_version=?")
                    args.append(str(self.feature_version))
                if self.source_filter is not None:
                    clauses.append("source=?")
                    args.append(str(self.source_filter))
                if self.definition_filter is not None:
                    clauses.append("definition_key=?")
                    args.append(str(self.definition_filter))
                for (game, subject, fver, source, dkey, date_text, available_from,
                     available_until, digest, revision_id, reason, pruned_at,
                     detail) in self.db.execute(
                        """SELECT game,subject,feature_version,source,
                                  definition_key,date,available_from,
                                  available_until,body_sha256,revision_id,
                                  reason,pruned_at,detail
                           FROM feature_revision_expirations WHERE """
                        + " AND ".join(clauses) + " ORDER BY id", args):
                    key = (str(game), str(subject), str(fver), str(source),
                           str(dkey))
                    expirations.setdefault(key, []).append({
                        "kind": str(kind), "game": str(game),
                        "subject": str(subject), "featureVersion": str(fver),
                        "source": source, "definitionKey": dkey,
                        "date": date_text, "availableFrom": available_from,
                        "availableUntil": available_until,
                        "bodySha256": digest, "revisionId": revision_id,
                        "reason": reason, "prunedAt": pruned_at,
                        "detail": detail,
                    })
            except sqlite3.Error:
                expirations = {}
            self._expirations[kind] = expirations

    def _groups_for(self, kind, game, subject, *, feature_version=None,
                    source=None, definition_key=None):
        version = (self.feature_version if feature_version is None
                   else feature_version)
        source_f = self.source_filter if source is None else source
        dkey_f = self.definition_filter if definition_key is None else definition_key
        groups = []
        for group, versions in self._records.get(kind, {}).items():
            g_game, g_subject, g_version, g_source, g_dkey = group
            if str(g_game) != str(game) or str(g_subject) != str(subject):
                continue
            if version is not None and str(g_version) != str(version):
                continue
            if source_f is not None and str(g_source) != str(source_f):
                continue
            if dkey_f is not None and str(g_dkey) != str(dkey_f):
                continue
            groups.append((group, versions))
        return groups

    def _first_known_for(self, kind, game, subject, *, feature_version=None,
                         source=None, definition_key=None, groups=()):
        candidates = []
        for group, versions in groups:
            cov = self._coverage.get(kind, {}).get(group)
            if cov is not None:
                value = cov.get("firstKnownFrom")
                if value is None or value == "":
                    return ""
                candidates.append(value)
            for record in versions:
                if record.get("legacy"):
                    cov_first = None
                start = record.get("available_from")
                if start is None or start == "":
                    return ""
                candidates.append(start)
        # Fall back to unfiltered coverage/expiration metadata if legacy
        # fallback records were not present in sidecar.
        for key, cov in self._coverage.get(kind, {}).items():
            g_game, g_subject, g_version, g_source, g_dkey = key
            if str(g_game) != str(game) or str(g_subject) != str(subject):
                continue
            version = (self.feature_version if feature_version is None
                       else feature_version)
            source_f = self.source_filter if source is None else source
            dkey_f = self.definition_filter if definition_key is None else definition_key
            if version is not None and str(g_version) != str(version):
                continue
            if source_f is not None and str(g_source) != str(source_f):
                continue
            if dkey_f is not None and str(g_dkey) != str(dkey_f):
                continue
            value = cov.get("firstKnownFrom")
            if value is None or value == "":
                return ""
            candidates.append(value)
        if not candidates:
            return None
        return min(candidates, key=_epoch_key)

    def _expired_for(self, kind, game, subject, *, feature_version=None,
                     source=None, definition_key=None):
        rows = []
        version = (self.feature_version if feature_version is None
                   else feature_version)
        source_f = self.source_filter if source is None else source
        dkey_f = self.definition_filter if definition_key is None else definition_key
        for key, entries in self._expirations.get(kind, {}).items():
            g_game, g_subject, g_version, g_source, g_dkey = key
            if str(g_game) != str(game) or str(g_subject) != str(subject):
                continue
            if version is not None and str(g_version) != str(version):
                continue
            if source_f is not None and str(g_source) != str(source_f):
                continue
            if dkey_f is not None and str(g_dkey) != str(dkey_f):
                continue
            rows.extend(entries)
        return rows

    @staticmethod
    def _resolve_meta(kind, game, subject, as_of_dt, first_known,
                      expired_history):
        result = {
            "kind": kind, "game": str(game), "subject": str(subject),
            "asOf": as_of_dt.isoformat() if as_of_dt is not None else None,
            "firstKnownFrom": first_known,
            "first_known_from": first_known,
            "expiredHistory": list(expired_history),
        }
        return result

    def resolve(self, kind, game, subject, as_of=None, *,
                feature_version=None, source=None, definition_key=None,
                all_sources=False):
        as_of_dt = reader_cutoff(as_of)
        groups = self._groups_for(kind, game, subject,
                                  feature_version=feature_version,
                                  source=source, definition_key=definition_key)
        expired = self._expired_for(kind, game, subject,
                                    feature_version=feature_version,
                                    source=source, definition_key=definition_key)
        first_known = self._first_known_for(
            kind, game, subject, feature_version=feature_version,
            source=source, definition_key=definition_key, groups=groups)
        options = []
        for group, versions in groups:
            selected = _select_from_group(versions, as_of_dt)
            if selected is not None:
                options.append((group, selected))
        options.sort(key=lambda pair: (_record_sort_key(pair[1]), pair[0]),
                     reverse=True)
        if options and not all_sources:
            options = options[:1]
        base = self._resolve_meta(kind, game, subject, as_of_dt,
                                  first_known, expired)
        if options:
            selected = options[0][1]
            body = _inject_metadata(selected["body"], selected,
                                    available_until=selected.get("available_until"))
            base.update({
                "status": STATUS_AVAILABLE, "available": True,
                "futureUnknown": False, "future_unknown": False,
                "expired": False, "missing": False, "reason": None,
                "body": body, "bodyBytes": selected.get("body_blob"),
                "date": selected.get("date"),
                "knownFrom": selected.get("available_from"),
                "knownUntil": selected.get("available_until"),
                "availableFrom": selected.get("available_from"),
                "availableUntil": selected.get("available_until"),
                "revisionId": selected.get("revision_id"),
                "bodySha256": selected.get("body_sha256"),
                "featureVersion": selected.get("feature_version"),
                "source": selected.get("source"),
                "definitionKey": selected.get("definition_key"),
                "evidenceQuality": selected.get("evidence_quality"),
                "availabilityBasis": selected.get("available_basis"),
                "legacyEvidence": bool(selected.get("legacy")),
                "retrospectiveApproximation": bool(
                    selected.get("retrospective_approximation")),
                "verifiedBackdated": bool(selected.get("verified_backdated")),
                "observedAt": selected.get("observed_at"),
                "computedAt": selected.get("computed_at"),
                "sourceRevision": selected.get("source_revision"),
                "interval": {"from": selected.get("available_from"),
                             "until": selected.get("available_until"),
                             "fromInclusive": True, "untilExclusive": True},
                "allSources": [
                    {
                        "source": item[1].get("source"),
                        "definitionKey": item[1].get("definition_key"),
                        "revisionId": item[1].get("revision_id"),
                        "body": _inject_metadata(
                            item[1]["body"], item[1],
                            available_until=item[1].get("available_until")),
                    }
                    for item in options
                ] if all_sources else None,
            })
            return base
        # No eligible version.
        has_evidence = bool(groups) or any(
            True for _ in groups)
        if first_known is None and not groups and not expired:
            status = STATUS_MISSING
            reason = REASON_NO_EVIDENCE
        else:
            if as_of_dt is not None and first_known not in (None, "") and (
                    parse_timestamp(first_known) > as_of_dt):
                status = STATUS_FUTURE_UNKNOWN
                reason = REASON_FIRST_KNOWN_AFTER_CUTOFF
            else:
                status = STATUS_EXPIRED
                reason = REASON_HISTORICAL_REVISION_EXPIRED
        base.update({
            "status": status, "available": False,
            "futureUnknown": status == STATUS_FUTURE_UNKNOWN,
            "future_unknown": status == STATUS_FUTURE_UNKNOWN,
            "expired": status == STATUS_EXPIRED,
            "missing": status in (STATUS_EXPIRED, STATUS_MISSING),
            "reason": reason, "body": None, "bodyBytes": None,
            "date": None, "knownFrom": None, "knownUntil": None,
            "availableFrom": None, "availableUntil": None,
            "revisionId": None, "bodySha256": None,
            "featureVersion": None, "source": None, "definitionKey": None,
            "evidenceQuality": None, "availabilityBasis": None,
            "legacyEvidence": False, "retrospectiveApproximation": False,
            "verifiedBackdated": False, "observedAt": None, "computedAt": None,
            "sourceRevision": None, "interval": None, "allSources": None,
        })
        return base

    def history(self, kind, game, subject, *, feature_version=None,
                source=None, definition_key=None):
        groups = self._groups_for(kind, game, subject,
                                  feature_version=feature_version,
                                  source=source, definition_key=definition_key)
        entries = []
        for group, versions in groups:
            ordered = _effective_versions(versions)
            latest = ordered[-1] if ordered else None
            for index, record in enumerate(ordered):
                until = record.get("available_until")
                # Infer interval boundary if an external legacy row was added.
                if until is None and index + 1 < len(ordered):
                    until = ordered[index + 1]["available_from"]
                body = _inject_metadata(record["body"], record,
                                        available_until=until)
                entries.append({
                    "kind": str(kind), "game": record["game"],
                    "subject": record["subject"],
                    "featureVersion": record["feature_version"],
                    "source": record["source"],
                    "definitionKey": record["definition_key"],
                    "knownFrom": record["available_from"],
                    "knownUntil": until,
                    "availableFrom": record["available_from"],
                    "availableUntil": until,
                    "date": record.get("date"),
                    "bodySha256": record.get("body_sha256"),
                    "revisionId": record.get("revision_id"),
                    "observedAt": record.get("observed_at"),
                    "computedAt": record.get("computed_at"),
                    "sourceRevision": record.get("source_revision"),
                    "availableBasis": record.get("available_basis"),
                    "evidenceQuality": record.get("evidence_quality"),
                    "legacyEvidence": bool(record.get("legacy")),
                    "retrospectiveApproximation": bool(
                        record.get("retrospective_approximation")),
                    "verifiedBackdated": bool(record.get("verified_backdated")),
                    "current": record is latest,
                    "body": body,
                    "bodyBytes": record.get("body_blob"),
                    "interval": {"from": record["available_from"],
                                 "until": until, "fromInclusive": True,
                                 "untilExclusive": True},
                })
        entries.sort(key=lambda entry: (
            _epoch_key(entry["availableFrom"]), entry["source"],
            entry["definitionKey"], entry["revisionId"] or ""))
        return entries

    def coverage(self, kind=None, *, feature_version=None, source=None,
                 definition_key=None):
        kinds = (kind,) if kind is not None else self.kinds
        output = []
        for k in kinds:
            version_f = self.feature_version if feature_version is None else feature_version
            source_f = self.source_filter if source is None else source
            dkey_f = self.definition_filter if definition_key is None else definition_key
            records = self._records.get(k, {})
            cov = self._coverage.get(k, {})
            spaces = set(records) | set(cov)
            for key in sorted(spaces):
                g_game, g_subject, g_version, g_source, g_dkey = key
                if version_f is not None and str(g_version) != str(version_f):
                    continue
                if source_f is not None and str(g_source) != str(source_f):
                    continue
                if dkey_f is not None and str(g_dkey) != str(dkey_f):
                    continue
                versions = records.get(key, [])
                ordered = _effective_versions(versions)
                coverage = cov.get(key, {})
                expired = self._expirations.get(k, {}).get(key, [])
                first = coverage.get("firstKnownFrom")
                if first is None:
                    first = ordered[0]["available_from"] if ordered else None
                output.append({
                    "kind": k, "game": g_game, "subject": g_subject,
                    "featureVersion": g_version, "source": g_source,
                    "definitionKey": g_dkey,
                    "firstKnownFrom": first,
                    "firstAvailableFrom": (
                        coverage.get("first_available_from")
                        or (ordered[0]["available_from"] if ordered else None)),
                    "latestAvailableFrom": (
                        coverage.get("latest_available_from")
                        or (ordered[-1]["available_from"] if ordered else None)),
                    "versionCount": len(versions),
                    "currentVersionCount": sum(
                        1 for r in versions
                        if r is (ordered[-1] if ordered else None)),
                    "historicalVersionCount": max(0, len(versions) - 1),
                    "legacyVersionCount": sum(
                        1 for r in versions if r.get("legacy")),
                    "retrospectiveProxyCount": sum(
                        1 for r in versions
                        if r.get("retrospective_approximation")),
                    "expiredVersionCount": len(expired),
                    "legacy": bool(coverage.get("legacy")) if coverage else any(
                        r.get("legacy") for r in versions),
                })
        return output

    def expired_history(self, kind, *, game=None, subject=None,
                        feature_version=None, source=None, definition_key=None):
        output = []
        for key, entries in self._expirations.get(kind, {}).items():
            g_game, g_subject, g_version, g_source, g_dkey = key
            if game is not None and str(g_game) != str(game):
                continue
            if subject is not None and str(g_subject) != str(subject):
                continue
            if feature_version is not None and str(g_version) != str(feature_version):
                continue
            if source is not None and str(g_source) != str(source):
                continue
            if definition_key is not None and str(g_dkey) != str(definition_key):
                continue
            output.extend(entries)
        return output

    def resolved_series(self, kind, *, as_of=None, feature_version=None,
                        source=None, definition_key=None, all_sources=False):
        """Return selected resolved bodies for every entity of one kind."""
        as_of_dt = reader_cutoff(as_of)
        version = (self.feature_version if feature_version is None
                   else feature_version)
        source_f = self.source_filter if source is None else source
        dkey_f = self.definition_filter if definition_key is None else definition_key
        by_logical = {}
        for group, versions in self._records.get(kind, {}).items():
            g_game, g_subject, g_version, g_source, g_dkey = group
            if version is not None and str(g_version) != str(version):
                continue
            if source_f is not None and str(g_source) != str(source_f):
                continue
            if dkey_f is not None and str(g_dkey) != str(dkey_f):
                continue
            selected = _select_from_group(versions, as_of_dt)
            if selected is None:
                continue
            logical = (g_game, g_subject, g_version)
            options = by_logical.setdefault(logical, {})
            existing = options.get(group)
            if existing is None or _record_sort_key(selected) > _record_sort_key(existing[1]):
                options[group] = (group, selected)
        results = []
        for logical, option_map in by_logical.items():
            if not option_map:
                continue
            ordered = sorted(option_map.values(),
                             key=lambda pair: (_record_sort_key(pair[1]), pair[0]),
                             reverse=True)
            chosen = ordered if all_sources else ordered[:1]
            for group, selected in chosen:
                body = _inject_metadata(selected["body"], selected,
                                        available_until=selected.get("available_until"))
                results.append({
                    "kind": kind, "game": logical[0], "subject": logical[1],
                    "featureVersion": logical[2],
                    "source": selected.get("source"),
                    "definitionKey": selected.get("definition_key"),
                    "availableFrom": selected.get("available_from"),
                    "availableUntil": selected.get("available_until"),
                    "date": selected.get("date"),
                    "revisionId": selected.get("revision_id"),
                    "bodySha256": selected.get("body_sha256"),
                    "evidenceQuality": selected.get("evidence_quality"),
                    "availabilityBasis": selected.get("available_basis"),
                    "legacyEvidence": bool(selected.get("legacy")),
                    "retrospectiveApproximation": bool(
                        selected.get("retrospective_approximation")),
                    "verifiedBackdated": bool(selected.get("verified_backdated")),
                    "observedAt": selected.get("observed_at"),
                    "computedAt": selected.get("computed_at"),
                    "sourceRevision": selected.get("source_revision"),
                    "body": body,
                    "bodyBytes": selected.get("body_blob"),
                })
        results.sort(key=lambda entry: (
            str(entry["date"] or ""), str(entry["game"]), str(entry["subject"]),
            str(entry["source"] or ""), str(entry["definitionKey"] or "")))
        return results

    def report(self):
        report = {
            "contractVersion": CONTRACT_VERSION,
            "migration": migration_status(self.db),
            "kinds": {},
        }
        for kind in self.kinds:
            records = self._records.get(kind, {})
            versions = [record for group in records.values() for record in group]
            coverage_rows = self.coverage(kind)
            conflict_count = rejection_count = expiration_count = 0
            try:
                conflict_count = self.db.execute(
                    "SELECT COUNT(*) FROM feature_revision_conflicts WHERE kind=?",
                    (str(kind),)).fetchone()[0]
                rejection_count = self.db.execute(
                    "SELECT COUNT(*) FROM feature_revision_rejections WHERE kind=?",
                    (str(kind),)).fetchone()[0]
                expiration_count = self.db.execute(
                    "SELECT COUNT(*) FROM feature_revision_expirations WHERE kind=?",
                    (str(kind),)).fetchone()[0]
            except sqlite3.Error:
                pass
            report["kinds"][kind] = {
                "entities": len({(r["game"], r["subject"], r["feature_version"],
                                  r["source"], r["definition_key"])
                                 for r in versions}),
                "versions": len(versions),
                "legacyVersions": sum(1 for r in versions if r.get("legacy")),
                "retrospectiveApproximations": sum(
                    1 for r in versions if r.get("retrospective_approximation")),
                "verifiedBackdatedVersions": sum(
                    1 for r in versions if r.get("verified_backdated")),
                "expiredVersions": expiration_count,
                "legacyFallbackRows": self._legacy_fallback_count.get(kind, 0),
                "conflicts": conflict_count,
                "rejections": rejection_count,
                "coverageRows": len(coverage_rows),
            }
        return report


# ---------------------------------------------------------------------------
# Public resolver helpers

def resolve_feature_at(db, kind, game, subject, as_of=None, *,
                       feature_version=None, source=None,
                       definition_key=None, resolver=None, all_sources=False):
    runtime = resolver or FeatureRevisionResolver(
        db, kinds=(kind,), feature_version=feature_version, source=source,
        definition_key=definition_key)
    return runtime.resolve(kind, game, subject, as_of,
                           feature_version=feature_version, source=source,
                           definition_key=definition_key,
                           all_sources=all_sources)


def feature_history(db, kind, game, subject, *, feature_version=None,
                    source=None, definition_key=None, resolver=None):
    runtime = resolver or FeatureRevisionResolver(
        db, kinds=(kind,), feature_version=feature_version, source=source,
        definition_key=definition_key)
    return runtime.history(kind, game, subject, feature_version=feature_version,
                           source=source, definition_key=definition_key)


def feature_coverage(db, kind=None, *, feature_version=None, source=None,
                     definition_key=None, as_of=None):
    resolver = FeatureRevisionResolver(
        db, kinds=((kind,) if kind is not None else None),
        feature_version=feature_version, source=source,
        definition_key=definition_key)
    rows = resolver.coverage(kind, feature_version=feature_version,
                             source=source, definition_key=definition_key)
    if as_of is None:
        return rows
    cutoff = reader_cutoff(as_of)
    enriched = []
    for row in rows:
        status = resolve_feature_at(
            db, row["kind"], row["game"], row["subject"], as_of=cutoff,
            feature_version=row["featureVersion"], source=row["source"],
            definition_key=row["definitionKey"], resolver=resolver)
        enriched.append({**row, "status": status["status"],
                         "reason": status["reason"],
                         "expired": status["expired"],
                         "futureUnknown": status["futureUnknown"]})
    return enriched


def feature_expired_history(db, kind, *, game=None, subject=None,
                            feature_version=None, source=None,
                            definition_key=None):
    resolver = FeatureRevisionResolver(
        db, kinds=(kind,), feature_version=feature_version, source=source,
        definition_key=definition_key)
    return resolver.expired_history(kind, game=game, subject=subject,
                                    feature_version=feature_version,
                                    source=source,
                                    definition_key=definition_key)


def resolved_feature_series(db, kind, *, as_of=None, feature_version=None,
                            source=None, definition_key=None,
                            all_sources=False, resolver=None):
    runtime = resolver or FeatureRevisionResolver(
        db, kinds=(kind,), feature_version=feature_version, source=source,
        definition_key=definition_key)
    return runtime.resolved_series(
        kind, as_of=as_of, feature_version=feature_version, source=source,
        definition_key=definition_key, all_sources=all_sources)


def coverage_report(db, kind=None):
    return FeatureRevisionResolver(
        db, kinds=((kind,) if kind is not None else None)).report()


def record_legacy_resolution_metadata(result):
    """Small helper for callers that want only presentation metadata."""
    return {key: result.get(key) for key in (
        "evidenceQuality", "availabilityBasis", "legacyEvidence",
        "retrospectiveApproximation", "verifiedBackdated", "revisionId",
        "bodySha256", "availableFrom", "availableUntil")}
