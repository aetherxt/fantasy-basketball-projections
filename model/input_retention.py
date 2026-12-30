"""Opt-in compact historical input retention, protection pins and coverage.

A13c owns lossless retention of compact historical inputs needed by model
replays, frozen training artifacts/manifests, saved forecast/decision records
and scorecard evidence.  Normal refresh and the default scorecard maintenance
path never delete compact historical inputs:

* rolling snapshot pruning (24 revisions) remains separate and only removes
  ``snapshots`` (and the existing form-state cleanup);
* raw draw expiry remains separate (``retention.run_maintenance`` with an
  explicit ``retention_days``);
* compact historical input expiry is **off by default** and only runs through
  :func:`expire_compact_inputs` with an explicit window (API, CLI
  ``maintenance --input-retention-days`` or
  ``FANTASY_PROJECTIONS_COMPACT_INPUT_RETENTION_DAYS``).

Before any historical compact version is deleted, protection pins are
collected from retained snapshots, saved scorecard inputs/records/evidence,
Lock-In decisions, frozen fitted artifacts and optional training manifests.
Only versions whose validity interval ended at or before the cutoff and which
are not needed by any pin are eligible.  Every deletion is written to an
append-only expiry audit (``source_revision_expirations`` for A13a appearance/
team revisions and ``compact_input_expirations`` for generic compact tables)
with the semantic body digest, size and preserved first-known indicator.
Readers therefore report explicit ``expired`` evidence and
``strictPointInTime=false`` instead of silently claiming point-in-time
fidelity.

A13b coordination contract
--------------------------
A13b feature revision tables are discovered generically when they follow the
repository revision convention:

* table name ends with ``_revisions``;
* contains a compact body column (``body`` or ``payload``);
* contains a version column (``known_from`` or ``available_from``) and an
  optional ``known_until``/``superseded_at`` validity end column.

Tables with ``known_until`` are expired directly when the interval ended at or
before the cutoff.  Tables without it are treated as versioned by
version-column order (older versions are valid until the next version's
start); same-timestamp ties and blank legacy vintages are never expired.
A13b can also call :func:`register_input_kind` during import for explicit
descriptors or rely on the built-in candidate names in
:data:`REVISION_TABLE_CANDIDATES`.
"""
from __future__ import annotations

from bisect import bisect_left
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import uuid
import zlib

from . import utc_order

CONTRACT_VERSION = "a13c-input-retention-1"
INPUT_RETENTION_VERSION = 1
INPUT_RETENTION_MIGRATION = "a13c_input_retention_v1"
ENV_COMPACT_RETENTION_DAYS = "FANTASY_PROJECTIONS_COMPACT_INPUT_RETENTION_DAYS"

# Candidate revision-table names A13b may add for the write-once feature stores.
REVISION_TABLE_CANDIDATES = {
    "opportunity_features": (
        "opportunity_feature_revisions", "opportunity_features_revisions"),
    "player_advanced_features": (
        "player_advanced_feature_revisions", "player_advanced_features_revisions"),
    "team_advanced_features": (
        "team_advanced_feature_revisions", "team_advanced_features_revisions"),
    "closing_evidence": (
        "closing_evidence_revisions", "closing_feature_revisions",
        "closing_revisions"),
}

_CANDIDATE_BASE_KINDS = {
    candidate: base_kind
    for base_kind, candidates in REVISION_TABLE_CANDIDATES.items()
    for candidate in candidates
}

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS compact_input_expirations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        kind TEXT NOT NULL,
        table_name TEXT NOT NULL,
        entity_key TEXT NOT NULL,
        entity_label TEXT,
        version_key TEXT,
        valid_until TEXT,
        event_date TEXT,
        first_known_from TEXT,
        body_sha256 TEXT,
        body_bytes INTEGER NOT NULL DEFAULT 0,
        reason TEXT NOT NULL,
        run_id TEXT,
        expired_at TEXT NOT NULL,
        detail TEXT
      )""",
    """CREATE INDEX IF NOT EXISTS compact_input_expirations_kind
        ON compact_input_expirations(kind, expired_at)""",
    """CREATE INDEX IF NOT EXISTS compact_input_expirations_entity
        ON compact_input_expirations(kind, entity_key)""",
    """CREATE TABLE IF NOT EXISTS compact_input_pins (
        pin_id TEXT PRIMARY KEY,
        kind TEXT,
        entity_key TEXT,
        version_key TEXT,
        as_of TEXT,
        date_bound TEXT,
        reason TEXT NOT NULL,
        source TEXT,
        created_at TEXT NOT NULL
      )""",
    """CREATE TABLE IF NOT EXISTS input_retention_runs (
        run_id TEXT PRIMARY KEY,
        started_at TEXT NOT NULL,
        completed_at TEXT,
        mode TEXT NOT NULL,
        retention_days REAL NOT NULL,
        cutoff TEXT NOT NULL,
        scope_json TEXT,
        summary_json TEXT
      )""",
    """CREATE TABLE IF NOT EXISTS input_retention_migrations (
        version INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        applied_at TEXT NOT NULL,
        details TEXT
      )""",
)


# ---------------------------------------------------------------------------
# Timestamp / serialization helpers

def _q(name):
    if not isinstance(name, str) or not _IDENTIFIER.match(name):
        raise ValueError(f"unsafe SQL identifier: {name!r}")
    return '"' + name + '"'


def _now(value=None):
    if value is None:
        return datetime.now(timezone.utc).replace(microsecond=0)
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise ValueError("now must be an ISO timestamp or datetime")
    if parsed.tzinfo is None:
        raise ValueError("now needs an explicit timezone")
    return parsed.astimezone(timezone.utc).replace(microsecond=0)


def _parse_ts(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _version_info(value):
    """Return ``(status, datetime, text)``; status is valid/blank/invalid."""
    if value is None:
        return "blank", None, ""
    text = str(value).strip()
    if not text:
        return "blank", None, ""
    parsed = _parse_ts(text)
    if parsed is None:
        return "invalid", None, text
    return "valid", parsed, parsed.isoformat()


def _canonical_ts_text(value):
    status, parsed, text = _version_info(value)
    if status == "valid":
        return parsed.isoformat()
    if status == "blank":
        return ""
    return text


def _canonical_version_key(kind, value):
    if value is None:
        return ""
    text = str(value).strip()
    if kind in ("appearance", "team_game"):
        try:
            from . import revision_store
            return revision_store.normalize_known_from(text)
        except Exception:
            pass
    if not text:
        return ""
    parsed = _parse_ts(text)
    return parsed.isoformat() if parsed is not None else text


def _date_only(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    parsed = _parse_ts(text)
    if parsed is not None:
        return parsed.date().isoformat()
    try:
        return datetime.fromisoformat(text[:10]).date().isoformat()
    except ValueError:
        return None


def _next_day(day_text):
    try:
        return (datetime.fromisoformat(str(day_text)[:10]).date()
                + timedelta(days=1)).isoformat()
    except ValueError:
        return None


def _validate_days(value, label="input_retention_days"):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number of days")
    try:
        days = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a finite number of days") from None
    if not math.isfinite(days) or days < 0:
        raise ValueError(f"{label} must be a non-negative finite number of days")
    return days


def resolve_retention_days(explicit=None, env=None):
    """Return the opted-in compact-input window, or ``None`` when off."""
    if explicit is not None:
        return _validate_days(explicit)
    source = os.environ if env is None else env
    raw = source.get(ENV_COMPACT_RETENTION_DAYS)
    if raw is None or not str(raw).strip():
        return None
    return _validate_days(raw, label=ENV_COMPACT_RETENTION_DAYS)


def _json_text(value):
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), default=str)
    except Exception:
        return str(value)


def _body_digest(body):
    if body is None:
        return None
    try:
        from . import revision_store
        return revision_store.body_digest(body)
    except Exception:
        pass
    if isinstance(body, (bytes, bytearray, memoryview)):
        raw = bytes(body)
        try:
            raw = gzip.decompress(raw)
        except Exception:
            try:
                raw = zlib.decompress(raw)
            except Exception:
                pass
        try:
            value = json.loads(raw)
            encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                                 separators=(",", ":"), allow_nan=False).encode()
            return hashlib.sha256(encoded).hexdigest()
        except Exception:
            return hashlib.sha256(bytes(body)).hexdigest()
    try:
        encoded = json.dumps(body, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode()
    except Exception:
        encoded = str(body).encode()
    return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# Schema migration

def _table_columns(db, table):
    if not table or not _IDENTIFIER.match(str(table)):
        return []
    try:
        return [row[1] for row in db.execute(f"PRAGMA table_info({_q(str(table))})")]
    except sqlite3.Error:
        return []


def _table_info(db, table):
    try:
        return list(db.execute(f"PRAGMA table_info({_q(str(table))})"))
    except sqlite3.Error:
        return []


def _primary_key_columns(db, table):
    info = _table_info(db, table)
    return tuple(row[1] for row in sorted(
        (row for row in info if row[5]), key=lambda row: row[5]))


def _table_exists(db, table):
    if db is None or not table:
        return False
    try:
        return bool(db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (str(table),)).fetchone())
    except sqlite3.Error:
        return False


def _table_count(db, table):
    if not _table_exists(db, table):
        return 0
    try:
        return int(db.execute(f"SELECT COUNT(*) FROM {_q(table)}").fetchone()[0])
    except sqlite3.Error:
        return 0


def _table_bytes(db, table, body_column="body"):
    if not _table_exists(db, table) or body_column not in _table_columns(db, table):
        return 0
    try:
        return int(db.execute(
            f"SELECT COALESCE(SUM(LENGTH({_q(body_column)})),0) FROM {_q(table)}"
        ).fetchone()[0] or 0)
    except sqlite3.Error:
        return 0


def ensure_schema(db):
    for statement in _SCHEMA:
        db.execute(statement)


def migrate(db, *, applied_at=None):
    """Create A13c audit/pin tables idempotently and record the ledger."""
    ensure_schema(db)
    try:
        existing = db.execute(
            "SELECT version FROM input_retention_migrations WHERE version=?",
            (INPUT_RETENTION_VERSION,)).fetchone()
    except sqlite3.Error:
        existing = None
    if existing is not None:
        return {"applied": False, "version": INPUT_RETENTION_VERSION,
                "name": INPUT_RETENTION_MIGRATION}
    stamp = applied_at or _now().isoformat()
    details = {
        "tables": ["compact_input_expirations", "compact_input_pins",
                   "input_retention_runs"],
        "contractVersion": CONTRACT_VERSION,
    }
    db.execute(
        """INSERT INTO input_retention_migrations(version,name,applied_at,details)
           VALUES (?,?,?,?)""",
        (INPUT_RETENTION_VERSION, INPUT_RETENTION_MIGRATION, stamp,
         json.dumps(details, ensure_ascii=False, sort_keys=True,
                    separators=(",", ":"))))
    return {"applied": True, "version": INPUT_RETENTION_VERSION,
            "name": INPUT_RETENTION_MIGRATION, "details": details}


def migration_status(db):
    try:
        rows = list(db.execute(
            """SELECT version,name,applied_at,details
               FROM input_retention_migrations ORDER BY version"""))
    except sqlite3.Error:
        rows = []
    return {
        "contractVersion": CONTRACT_VERSION,
        "currentVersion": max((row[0] for row in rows), default=0),
        "applied": [{"version": row[0], "name": row[1],
                     "appliedAt": row[2],
                     "details": json.loads(row[3] or "{}")}
                    for row in rows],
    }


# ---------------------------------------------------------------------------
# Extensible compact-input registry

_REGISTERED_KINDS = {}
_REGISTERED_ORDER = []


def register_input_kind(descriptor):
    """Register an explicit compact-input descriptor (A13b/future tables)."""
    if not isinstance(descriptor, dict):
        raise ValueError("descriptor must be a dict")
    kind = str(descriptor.get("kind") or "").strip()
    table = str(descriptor.get("table") or "").strip()
    if not kind or not table:
        raise ValueError("descriptor requires kind and table")
    entry = dict(descriptor)
    entry["kind"] = kind
    entry["table"] = table
    entry.setdefault("registrySource", "registered")
    _REGISTERED_KINDS[kind] = entry
    if kind not in _REGISTERED_ORDER:
        _REGISTERED_ORDER.append(kind)
    return entry


def unregister_input_kind(kind):
    _REGISTERED_KINDS.pop(str(kind), None)
    if str(kind) in _REGISTERED_ORDER:
        _REGISTERED_ORDER.remove(str(kind))


def _builtin_specs():
    return [
        {
            "kind": "appearance", "baseKind": "appearance",
            "table": "appearance_revisions", "family": "source_revision",
            "entityColumns": ("game", "player"), "versionColumn": "known_from",
            "validUntilColumn": "known_until", "dateColumn": "date",
            "bodyColumn": "body", "strategy": "revisions",
            "currentTable": "appearances", "coverageTable": "appearance_coverage",
            "sourceRevisionKind": "appearance", "expirable": True,
            "dateAware": True, "legacyBlankVersion": True,
        },
        {
            "kind": "team_game", "baseKind": "team_game",
            "table": "team_game_revisions", "family": "source_revision",
            "entityColumns": ("game", "team"), "versionColumn": "known_from",
            "validUntilColumn": "known_until", "dateColumn": "date",
            "bodyColumn": "body", "strategy": "revisions",
            "currentTable": "team_games", "coverageTable": "team_game_coverage",
            "sourceRevisionKind": "team_game", "expirable": True,
            "dateAware": True, "legacyBlankVersion": True,
        },
        {
            "kind": "opportunity_features", "baseKind": "opportunity_features",
            "table": "opportunity_features", "family": "feature",
            "entityColumns": ("game", "team", "feature_version"),
            "versionColumn": "available_from", "validUntilColumn": None,
            "dateColumn": "date", "bodyColumn": "body", "strategy": "single",
            "expirable": False, "dateAware": False,
            "note": ("single-row writer; append-only revision storage arrives "
                     "with A13b and is discovered generically"),
        },
        {
            "kind": "player_advanced_features", "baseKind": "player_advanced_features",
            "table": "player_advanced_features", "family": "feature",
            "entityColumns": ("game", "player", "feature_version"),
            "versionColumn": "available_from", "validUntilColumn": None,
            "dateColumn": "date", "bodyColumn": "body", "strategy": "versioned",
            "expirable": True, "dateAware": False,
        },
        {
            "kind": "team_advanced_features", "baseKind": "team_advanced_features",
            "table": "team_advanced_features", "family": "feature",
            "entityColumns": ("game", "team", "feature_version"),
            "versionColumn": "available_from", "validUntilColumn": None,
            "dateColumn": "date", "bodyColumn": "body", "strategy": "versioned",
            "expirable": True, "dateAware": False,
        },
        {
            "kind": "closing_evidence", "baseKind": "closing_evidence",
            "table": "closing_evidence", "family": "feature",
            "entityColumns": ("game", "feature_version"),
            "versionColumn": "available_from", "validUntilColumn": None,
            "dateColumn": "date", "bodyColumn": "body", "strategy": "single",
            "expirable": False, "dateAware": False,
            "note": ("single-row writer; append-only revision storage arrives "
                     "with A13b and is discovered generically"),
        },
        {
            "kind": "role_events", "baseKind": "role_events",
            "table": "role_events", "family": "manual_event",
            "entityColumns": ("player", "effective_date", "event_type"),
            "versionColumn": "known_from", "validUntilColumn": None,
            "dateColumn": "effective_date", "bodyColumn": "body",
            "strategy": "versioned", "expirable": True, "dateAware": False,
        },
        {
            "kind": "schedule_revisions", "baseKind": "schedule_revisions",
            "table": "schedule_revisions", "family": "schedule",
            "entityColumns": ("kind", "season"), "versionColumn": "known_from",
            "validUntilColumn": None, "dateColumn": None,
            "bodyColumn": "payload", "strategy": "versioned",
            "expirable": True, "dateAware": False,
        },
        {
            "kind": "form_states", "baseKind": "form_states",
            "table": "form_states", "family": "derived_output",
            "entityColumns": ("player", "form_version"),
            "versionColumn": "as_of", "validUntilColumn": None,
            "dateColumn": None, "bodyColumn": "body", "strategy": "derived",
            "expirable": False, "dateAware": False,
            "note": ("recomputable model output; existing refresh snapshot "
                     "cleanup remains unchanged and no compact history is lost"),
        },
        {
            "kind": "inputs", "baseKind": "inputs",
            "table": "inputs", "family": "immutable_compact_input",
            "entityColumns": ("name",), "versionColumn": None,
            "validUntilColumn": None, "dateColumn": None,
            "bodyColumn": "body", "strategy": "immutable",
            "expirable": False, "dateAware": False,
            "note": "versioned artifacts/manifests/compact feeds retained indefinitely",
        },
        {
            "kind": "matchup_week_boundaries", "baseKind": "matchup_week_boundaries",
            "table": "matchup_week_boundaries", "family": "schedule",
            "entityColumns": ("league", "season", "week", "revision_id"),
            "versionColumn": None, "validUntilColumn": None,
            "dateColumn": None, "bodyColumn": None, "strategy": "immutable",
            "expirable": False, "dateAware": False,
        },
    ]


def _descriptor_from_table(db, table, *, kind, base_kind=None, family="feature",
                           registry_source="discovered"):
    columns = _table_columns(db, table)
    if not columns:
        return None
    lower = {name.lower(): name for name in columns}
    version_column = None
    for candidate in ("known_from", "available_from", "available_at",
                      "version_start", "valid_from"):
        if candidate in lower:
            version_column = lower[candidate]
            break
    valid_until = None
    for candidate in ("known_until", "superseded_at", "valid_until",
                      "version_end"):
        if candidate in lower:
            valid_until = lower[candidate]
            break
    date_column = None
    for candidate in ("date", "game_date", "event_date", "effective_date"):
        if candidate in lower:
            date_column = lower[candidate]
            break
    body_column = lower.get("body") or lower.get("payload")
    pk = _primary_key_columns(db, table)
    temporal = {name for name in (
        version_column, valid_until, date_column, body_column,
        lower.get("recorded_at"), lower.get("observed_at"),
        lower.get("computed_at"), lower.get("source"), lower.get("body_sha256"),
        lower.get("reason"), lower.get("detail"), "id") if name}
    entity_columns = tuple(
        name for name in pk if name not in temporal) if pk else tuple(
        name for name in columns if name not in temporal)
    if not version_column or not body_column:
        strategy = "single" if body_column else "immutable"
        expirable = False
    elif valid_until:
        strategy = "revisions"
        expirable = True
    else:
        strategy = "versioned" if pk else "single"
        expirable = bool(entity_columns)
    return {
        "kind": str(kind),
        "baseKind": str(base_kind or kind),
        "table": table,
        "family": family,
        "entityColumns": entity_columns,
        "versionColumn": version_column,
        "validUntilColumn": valid_until,
        "dateColumn": date_column,
        "bodyColumn": body_column,
        "pkColumns": pk,
        "strategy": strategy,
        "expirable": expirable,
        "dateAware": bool(date_column),
        "registrySource": registry_source,
    }


def _discover_revision_tables(db):
    try:
        tables = [row[0] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    except sqlite3.Error:
        return []
    descriptors = []
    builtin_tables = {spec["table"] for spec in _builtin_specs()}
    for table in tables:
        if table in builtin_tables or not str(table).endswith("_revisions"):
            continue
        if table.startswith("sqlite_"):
            continue
        base = str(table)[:-len("_revisions")] or str(table)
        base_kind = _CANDIDATE_BASE_KINDS.get(str(table), base)
        kind = base if base in ("appearance", "team_game") else base + "_revision"
        descriptor = _descriptor_from_table(
            db, table, kind=kind, base_kind=base_kind,
            family="feature_revision", registry_source="discovered")
        if descriptor is not None:
            descriptor["convention"] = "table ending _revisions"
            if (base_kind in ("opportunity_features",
                              "player_advanced_features",
                              "team_advanced_features", "closing_evidence")
                    or any(token in str(base_kind).lower()
                           for token in ("feature", "opportunity", "closing",
                                         "advanced"))):
                # Feature resolution is by availability <= origin, not the
                # strict game-date bound used for observed game rows.
                descriptor["dateAware"] = False
            descriptors.append(descriptor)
    return descriptors


def _finalize_descriptor(db, spec):
    descriptor = dict(spec)
    table = str(descriptor["table"])
    descriptor["table"] = table
    descriptor["available"] = _table_exists(db, table)
    descriptor["kind"] = str(descriptor.get("kind") or table)
    descriptor["baseKind"] = str(descriptor.get("baseKind") or descriptor["kind"])
    descriptor.setdefault("family", "compact_input")
    descriptor.setdefault("registrySource", "builtin")
    descriptor["entityColumns"] = tuple(descriptor.get("entityColumns") or ())
    descriptor["versionColumn"] = descriptor.get("versionColumn")
    descriptor["validUntilColumn"] = descriptor.get("validUntilColumn")
    descriptor["dateColumn"] = descriptor.get("dateColumn")
    descriptor["bodyColumn"] = descriptor.get("bodyColumn")
    descriptor.setdefault("strategy", "revisions")
    descriptor.setdefault("expirable", descriptor["strategy"] in
                          ("revisions", "versioned"))
    descriptor.setdefault("dateAware", bool(descriptor["dateColumn"]))
    descriptor.setdefault("legacyBlankVersion", False)
    if descriptor["available"]:
        columns = _table_columns(db, table)
        pk = tuple(descriptor.get("pkColumns") or _primary_key_columns(db, table))
        descriptor["pkColumns"] = pk
        descriptor["columns"] = tuple(columns)
        descriptor["rowidDelete"] = not bool(pk)
        if not descriptor["entityColumns"]:
            temporal = {descriptor.get("versionColumn"),
                        descriptor.get("validUntilColumn"),
                        descriptor.get("dateColumn"),
                        descriptor.get("bodyColumn")}
            descriptor["entityColumns"] = tuple(
                name for name in (pk or tuple(columns)) if name not in temporal)
        for field in ("versionColumn", "validUntilColumn", "dateColumn",
                      "bodyColumn"):
            name = descriptor.get(field)
            if name and name not in columns:
                descriptor[field] = None
        if descriptor["strategy"] == "revisions" and not descriptor["validUntilColumn"]:
            descriptor["strategy"] = "versioned"
    else:
        descriptor["pkColumns"] = tuple(descriptor.get("pkColumns") or ())
        descriptor["columns"] = ()
        descriptor["rowidDelete"] = False
    return descriptor


def input_kinds(db=None):
    """Return final descriptors for builtin, discovered and registered kinds."""
    if db is None:
        descriptors = [_finalize_descriptor(None, spec)
                       for spec in _builtin_specs()]
        for kind in list(_REGISTERED_ORDER):
            spec = _REGISTERED_KINDS.get(kind)
            if spec is not None:
                descriptors = [item for item in descriptors
                               if item["kind"] != spec["kind"]
                               and item["table"] != spec["table"]]
                descriptors.append(_finalize_descriptor(None, spec))
        return descriptors
    descriptors = []
    seen_tables = set()
    for spec in _builtin_specs():
        desc = _finalize_descriptor(db, spec)
        descriptors.append(desc)
        seen_tables.add(desc["table"])
    for desc in _discover_revision_tables(db):
        if desc["table"] in seen_tables:
            continue
        descriptors.append(_finalize_descriptor(db, desc))
        seen_tables.add(desc["table"])
    for kind in list(_REGISTERED_ORDER):
        spec = _REGISTERED_KINDS.get(kind)
        if spec is None:
            continue
        desc = _finalize_descriptor(db, spec)
        descriptors = [item for item in descriptors
                       if item["kind"] != desc["kind"]
                       and item["table"] != desc["table"]]
        descriptors.append(desc)
    return descriptors


def registry_contract():
    """Machine-readable A13b/future revision-table contract."""
    return {
        "contractVersion": CONTRACT_VERSION,
        "discovery": {
            "tableSuffix": "_revisions",
            "requiredColumns": ["body or payload",
                                "known_from or available_from"],
            "preferredValidityEnd": ["known_until", "superseded_at",
                                     "valid_until"],
            "entityColumns": "primary-key columns excluding temporal/body columns",
        },
        "revisionTableCandidates": {
            kind: list(names) for kind, names in REVISION_TABLE_CANDIDATES.items()},
        "explicitRegistration": "fantasy_projections.input_retention.register_input_kind",
        "defaultRetention": "lossless; expiry off by default",
        "optInExpiry": "expire_compact_inputs(retention_days=...) or "
                       "maintenance --input-retention-days N",
    }


# ---------------------------------------------------------------------------
# Protection pins

def _as_of_source_group(source):
    text = str(source or "")
    prefixes = (
        ("snapshot:", "snapshot"), ("scorecardInput:", "scorecardInput"),
        ("scorecardRecord:", "scorecardRecord"),
        ("scorecardDistributionEvidence:", "scorecardDistributionEvidence"),
        ("scorecardGradeAudit:", "scorecardGradeAudit"),
        ("lockInDecision:", "lockInDecision"),
        ("frozenArtifact:", "frozenArtifact"),
        ("manifest:", "frozenManifest"), ("inputManifest:", "frozenManifest"),
        ("gridEvidenceFallback", "gridEvidenceFallback"),
        ("pin:", "persistentPin"), ("extraPin:", "extraPin"),
    )
    for prefix, group in prefixes:
        if text.startswith(prefix):
            return group
    return text.split(":", 1)[0] or "unknown"


def _new_pins():
    return {"asOf": [], "exact": [], "sources": {}, "warnings": [],
            "limits": [], "_seenAsOf": set(), "_seenExact": set()}


def _add_as_of(pins, at, *, source, reason, kind=None, date_bound=None,
               entity=None, date_only=False, raw_at=None,
               component_role=None):
    parsed = _parse_ts(at)
    if parsed is None:
        pins["warnings"].append(
            f"ignored invalid as-of pin timestamp from {source}: {at!r}")
        return False
    at_iso = parsed.isoformat()
    if date_bound is None:
        date_bound = _next_day(parsed.date().isoformat())
    entity_tuple = None if entity is None else tuple(str(v) for v in entity)
    # Keep distinct protection reasons separate even at one instant so a
    # fitted member, artifact availability and component cutoffs remain
    # independently attributable in dry-run/expiry diagnostics.
    key = (None if kind in (None, "*") else str(kind), entity_tuple,
           at_iso, str(date_bound), str(reason))
    if key in pins["_seenAsOf"]:
        return False
    pins["_seenAsOf"].add(key)
    group = _as_of_source_group(source)
    pins["sources"][group] = pins["sources"].get(group, 0) + 1
    pins["asOf"].append({
        "at": parsed, "atText": at_iso,
        "dateBound": str(date_bound) if date_bound else None,
        "kind": None if kind in (None, "*") else str(kind),
        "entityKey": entity_tuple, "source": str(source),
        "sourceGroup": group, "reason": str(reason),
        "dateOnly": bool(date_only),
        "rawAt": (str(raw_at) if raw_at is not None else at_iso),
        "componentRole": (str(component_role)
                          if component_role not in (None, "") else None),
    })
    return True


def _add_exact(pins, kind, entity, version, *, source, reason):
    entity_tuple = tuple(str(v) for v in (entity or ()))
    kind_text = "*" if kind in (None, "*", "") else str(kind)
    version_text = (None if version is None
                    else _canonical_version_key(kind_text, version))
    key = (kind_text, entity_tuple, version_text)
    if key in pins["_seenExact"]:
        return False
    pins["_seenExact"].add(key)
    group = _as_of_source_group(source)
    pins["sources"][group] = pins["sources"].get(group, 0) + 1
    pins["exact"].append({
        "kind": kind_text, "entityKey": entity_tuple,
        "versionKey": version_text, "source": str(source),
        "sourceGroup": group, "reason": str(reason),
    })
    return True


def _date_only_cutoff(value):
    """Return the UTC date text for a date-only cutoff input, else None."""
    if value is None or isinstance(value, datetime):
        return None
    text = str(value).strip()
    if not text or "T" in text or " " in text or len(text) > 10:
        return None
    return _date_only(text)


def _inclusive_day_end_text(day_text):
    """Last representable instant of an inclusive UTC date-only cutoff."""
    day = _date_only(day_text)
    if not day:
        return None
    return day + "T23:59:59.999999+00:00"


def _add_cutoff_pin(pins, value, *, source, reason, kind=None,
                    component_role=None, warn_invalid=False):
    """Add an as-of pin preserving exact timestamps and inclusive UTC dates.

    Full timestamps protect the exact UTC instant named (equivalent offset
    spellings canonicalize to one instant).  Date-only values retain the
    documented inclusive whole-UTC-day policy using the last representable
    microsecond of that day, so subsecond revisions at e.g. 23:59:59.500000
    are still protected.
    """
    if value is None:
        return False
    if isinstance(value, datetime):
        text = value.astimezone(timezone.utc).isoformat()
    else:
        text = str(value).strip()
    if not text:
        return False
    day = _date_only_cutoff(text)
    if day is not None:
        return _add_as_of(
            pins, _inclusive_day_end_text(day), source=source, reason=reason,
            kind=kind, date_bound=_next_day(day), date_only=True,
            raw_at=text, component_role=component_role)
    parsed = _parse_ts(text)
    if parsed is None:
        if warn_invalid:
            pins["warnings"].append(
                f"ignored invalid cutoff timestamp from {source}: {value!r}")
        return False
    return _add_as_of(
        pins, parsed.isoformat(), source=source, reason=reason, kind=kind,
        date_bound=_next_day(parsed.date().isoformat()), date_only=False,
        raw_at=text, component_role=component_role)


def _cutoff_field_value(value):
    """Extract a declared cutoff value while preserving date-only text."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, dict):
        for key in ("value", "cutoff", "at", "raw", "timestamp"):
            item = value.get(key)
            if isinstance(item, str) and item.strip():
                return item.strip()
        return None
    text = str(value).strip()
    return text or None


def _record_timestamp_pin(pins, value, *, source, reason, kind=None):
    return _add_cutoff_pin(pins, value, source=source, reason=reason,
                           kind=kind)


_INCLUSIVE_CUTOFF_KEYS = {
    "fitcutoff", "fitinformationcutoff", "fitinformationcutoffvalue",
    "trainingcutoff", "trainingcutoffvalue", "frozencutoff",
    "inclusivecutoff", "calibrationinformationcutoff",
    "calibrationinformationcutoffvalue", "calibrationcutoff",
    "maxinputavailability", "trainingend", "tuneend", "validthrough",
    "through", "datathrough", "asofdate", "originend",
    "trainingexclusiveend", "developmentexclusiveend",
    "selectioninformationcutoffexclusive", "releasecheckstart",
    "deploymentrefitthrough", "deploymentrefitcutoff",
}
_ORIGIN_TIMESTAMP_KEYS = {
    "frozenat", "frozentimestamp", "availableat", "generatedat", "createdat",
    "origin", "asof", "trainingorigin", "cutoff", "decisionat",
    "forecastissuedat", "issued", "issuedat", "originat", "origintimestamp",
    "knownat", "predictiontime", "frozen", "frozenatutc",
    "observedat", "publishedat", "recordedat", "computedat",
}
_ORIGIN_LIST_KEYS = {
    "origins", "requiredorigins", "asoforigins", "replayorigins",
    "originlist", "replayoriginlist", "forecastorigins",
}


def _scan_json_timestamp_fields(pins, value, *, source, reason_prefix,
                                kind=None, depth=0, stats=None):
    """Collect timestamp cutoffs/origins from manifest JSON payloads."""
    if stats is None:
        stats = {}
    if depth > 12:
        return stats
    if isinstance(value, dict):
        for key, item in value.items():
            key_l = str(key).lower()
            key_norm = key_l.replace("_", "").replace("-", "")
            if key_norm in _ORIGIN_LIST_KEYS and isinstance(item, list):
                for origin_item in item:
                    if isinstance(origin_item, str):
                        if _record_timestamp_pin(
                                pins, origin_item, source=source,
                                reason=f"{reason_prefix}:{key}", kind=kind):
                            stats["originPins"] = stats.get("originPins", 0) + 1
                    elif isinstance(origin_item, dict):
                        if isinstance(origin_item.get("origin"), str):
                            if _record_timestamp_pin(
                                    pins, origin_item["origin"], source=source,
                                    reason=f"{reason_prefix}:{key}:origin",
                                    kind=kind):
                                stats["originPins"] = (
                                    stats.get("originPins", 0) + 1)
                        _scan_json_timestamp_fields(
                            pins, origin_item, source=source,
                            reason_prefix=reason_prefix, kind=kind,
                            depth=depth + 1, stats=stats)
                continue
            if (key_norm in ("artifactcutoffs", "fitcutoffs",
                             "calibrationcutoffs")
                    and isinstance(item, dict)):
                for role, raw in sorted(item.items(),
                                        key=lambda entry: str(entry[0])):
                    if (isinstance(raw, str)
                            and re.match(r"^\d{4}-\d{2}-\d{2}", raw.strip())):
                        if _record_timestamp_pin(
                                pins, raw, source=source,
                                reason=f"{reason_prefix}:{key}:{role}",
                                kind=kind):
                            stats["cutoffPins"] = (
                                stats.get("cutoffPins", 0) + 1)
                continue
            if isinstance(item, str) and re.match(r"^\d{4}-\d{2}-\d{2}", item.strip()):
                if key_norm in _INCLUSIVE_CUTOFF_KEYS:
                    if _record_timestamp_pin(
                            pins, item, source=source,
                            reason=f"{reason_prefix}:{key}", kind=kind):
                        stats["cutoffPins"] = stats.get("cutoffPins", 0) + 1
                    continue
                if key_norm in _ORIGIN_TIMESTAMP_KEYS:
                    if _date_only_cutoff(item) is not None:
                        added = _record_timestamp_pin(
                            pins, item, source=source,
                            reason=f"{reason_prefix}:{key}", kind=kind)
                    else:
                        parsed = _parse_ts(item)
                        added = False
                        if parsed is not None:
                            added = _add_as_of(
                                pins, parsed.isoformat(), source=source,
                                reason=f"{reason_prefix}:{key}", kind=kind,
                                date_bound=_next_day(
                                    parsed.date().isoformat()))
                    if added:
                        stats["originPins"] = stats.get("originPins", 0) + 1
                    continue
            if isinstance(item, (dict, list)):
                _scan_json_timestamp_fields(
                    pins, item, source=source,
                    reason_prefix=reason_prefix, kind=kind, depth=depth + 1,
                    stats=stats)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                _scan_json_timestamp_fields(
                    pins, item, source=source,
                    reason_prefix=reason_prefix, kind=kind, depth=depth + 1,
                    stats=stats)
    return stats


def _norm_key_token(value):
    return re.sub(r"[^a-z0-9]", "", str(value or "").casefold())


_MEMBER_INPUT_CONTAINER_KEYS = {
    "inputs", "fitinputs", "consumedinputs", "usedinputs", "sourceinputs",
    "memberinputs", "membershipinputs", "retainedinputs", "inputversions",
    "components", "members",
}
_VERSION_REFERENCE_CONTAINER_KEYS = {
    "inputretentionpins", "protectionpins", "retainedversionreferences",
    "retainedversionrefs", "retainedversions", "versionreferences",
    "versionrefs", "sourceversionreferences", "consumedversionreferences",
    "consumedversionrefs", "compactinputpins", "versionpins", "memberpins",
    "memberversionpins", "retainedmemberversions", "retainedinputversions",
    "requiredversionpins", "pinnedversions", "consumedversions",
    "sourceversions",
}
_SOURCE_KIND_ALIASES = {
    _norm_key_token("appearances"): "appearance",
    _norm_key_token("appearance"): "appearance",
    _norm_key_token("appearance_revisions"): "appearance",
    _norm_key_token("player_history"): "appearance",
    _norm_key_token("teamGames"): "team_game",
    _norm_key_token("team_games"): "team_game",
    _norm_key_token("team_game"): "team_game",
    _norm_key_token("team_game_revisions"): "team_game",
    _norm_key_token("team_game_context"): "team_game",
    _norm_key_token("roleEvents"): "role_events",
    _norm_key_token("role_events"): "role_events",
    _norm_key_token("advancedStats"): "player_advanced_features",
    _norm_key_token("player_advanced_features"): "player_advanced_features",
    _norm_key_token("playerAdvancedFeatures"): "player_advanced_features",
    _norm_key_token("opportunityFeatures"): "opportunity_features",
    _norm_key_token("opportunity_features"): "opportunity_features",
    _norm_key_token("teamAdvancedFeatures"): "team_advanced_features",
    _norm_key_token("team_advanced_features"): "team_advanced_features",
    _norm_key_token("closingEvidence"): "closing_evidence",
    _norm_key_token("closing_evidence"): "closing_evidence",
    _norm_key_token("schedule"): "schedule_revisions",
    _norm_key_token("schedule_revisions"): "schedule_revisions",
}
_ENTITY_COLUMN_ALIASES = {
    "game": ("game", "gameId", "game_id"),
    "player": ("player", "playerId", "player_id", "subject"),
    "team": ("team", "teamId", "team_id", "subject"),
    "feature_version": (
        "feature_version", "featureVersion", "advancedFeatureVersion",
        "opportunityFeatureVersion"),
    "effective_date": ("effective_date", "effectiveDate", "date"),
    "event_type": ("event_type", "eventType", "role", "type"),
    "season": ("season",),
    "week": ("week",),
    "league": ("league", "leagueId", "league_id"),
    "kind": ("scheduleKind", "entityKind", "revisionEntityKind"),
}
_VERSION_REF_PRIMARY_KEYS = (
    "versionKey", "version_key", "knownFrom", "known_from",
    "availableFrom", "available_from", "validFrom", "valid_from",
    "knownAt", "known_at", "revisionKnownFrom", "revision_known_from",
    "version",
)
_VERSION_REF_FALLBACK_KEYS = (
    "availableAt", "available_at", "observedAt", "observed_at",
)


def _descriptor_lookup(descriptors):
    by_kind = {}
    by_norm = {}
    for desc in descriptors or ():
        for key in (desc.get("kind"), desc.get("baseKind"), desc.get("table")):
            if key in (None, ""):
                continue
            text = str(key)
            by_kind.setdefault(text, desc)
            by_norm.setdefault(_norm_key_token(text), desc)
    return {"byKind": by_kind, "byNorm": by_norm}


def _find_descriptor(lookup, kind_value):
    text = str(kind_value or "").strip()
    if not text:
        return None
    if text in lookup["byKind"]:
        return lookup["byKind"][text]
    token = _norm_key_token(text)
    alias = _SOURCE_KIND_ALIASES.get(token)
    if alias:
        if alias in lookup["byKind"]:
            return lookup["byKind"][alias]
        alias_token = _norm_key_token(alias)
        if alias_token in lookup["byNorm"]:
            return lookup["byNorm"][alias_token]
    if token in lookup["byNorm"]:
        return lookup["byNorm"][token]
    for suffix in ("revisions", "revision"):
        if token.endswith(suffix) and token[:-len(suffix)] in lookup["byNorm"]:
            return lookup["byNorm"][token[:-len(suffix)]]
    return None


def _entity_from_columns(descriptor, entry):
    columns = tuple(descriptor.get("entityColumns") or ())
    if not columns:
        return None
    values = []
    for column in columns:
        aliases = _ENTITY_COLUMN_ALIASES.get(column, (column,))
        found = None
        for alias in aliases:
            if alias in entry and entry.get(alias) not in (None, ""):
                found = str(entry.get(alias)).strip()
                if found:
                    break
        if not found:
            return None
        values.append(found)
    return tuple(values)


def _entity_from_reference(descriptor, entry):
    raw_entity = entry.get(
        "entityKey", entry.get("entity_key", entry.get("entity")))
    if raw_entity not in (None, ""):
        entity = None
        if isinstance(raw_entity, str):
            try:
                parsed = json.loads(raw_entity)
            except ValueError:
                parsed = raw_entity
            if isinstance(parsed, (list, tuple)):
                entity = tuple(str(value) for value in parsed)
            elif isinstance(parsed, dict):
                entity = _entity_from_columns(descriptor, parsed)
            elif str(parsed).strip():
                entity = (str(parsed).strip(),)
        elif isinstance(raw_entity, (list, tuple)):
            entity = tuple(str(value) for value in raw_entity)
        elif isinstance(raw_entity, dict):
            entity = _entity_from_columns(descriptor, raw_entity)
        else:
            entity = (str(raw_entity),)
        if entity:
            columns = tuple(descriptor.get("entityColumns") or ())
            if columns and len(entity) != len(columns):
                return None
            return entity
    return _entity_from_columns(descriptor, entry)


def _version_from_reference(entry):
    for key in _VERSION_REF_PRIMARY_KEYS + _VERSION_REF_FALLBACK_KEYS:
        value = entry.get(key)
        if value in (None, ""):
            continue
        if isinstance(value, datetime):
            text = value.astimezone(timezone.utc).isoformat()
        else:
            text = str(value).strip()
        if text:
            return text, key
    return None, None


def _looks_like_version_reference(entry, *, member_entry=False):
    if not isinstance(entry, dict):
        return False
    has_source = any(entry.get(key) not in (None, "")
                     for key in ("source", "sourceName"))
    has_revision = any(entry.get(key) not in (None, "")
                       for key in ("revisionId", "sourceRevision", "revision"))
    has_kind = any(entry.get(key) not in (None, "")
                   for key in ("kind", "compactInputKind", "revisionKind",
                               "sourceKind", "inputKind", "table",
                               "revisionTable"))
    version, _ = _version_from_reference(entry)
    has_entity = any(key in entry for key in (
        "entityKey", "entity_key", "entity", "gameId", "game",
        "playerId", "player", "teamId", "team", "effectiveDate",
        "featureVersion", "advancedFeatureVersion",
        "opportunityFeatureVersion"))
    if member_entry:
        return bool(has_source or has_kind or has_revision or version
                    or has_entity)
    return bool(has_kind or has_entity or version
                or (has_source and has_revision))


def _record_unresolved_reference(stats, reason):
    stats["unresolved"] = stats.get("unresolved", 0) + 1
    reasons = stats.setdefault("unresolvedReasons", {})
    reasons[reason] = reasons.get(reason, 0) + 1


def _consume_reference_entry(pins, descriptor_lookup, entry, *, source, reason,
                             default_kind=None, stats=None,
                             fit_cutoff_latest=None, member_entry=False):
    if stats is None:
        stats = {}
    if not isinstance(entry, dict):
        return False
    if not _looks_like_version_reference(entry, member_entry=member_entry):
        return False
    stats["references"] = stats.get("references", 0) + 1
    kind_value = None
    for key in ("compactInputKind", "revisionKind", "inputKind", "kind",
                "sourceKind", "table"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            kind_value = value.strip()
            break
    if kind_value is None and default_kind:
        kind_value = str(default_kind).strip() or None
    if kind_value is None:
        for key in ("source", "sourceName"):
            value = entry.get(key)
            if isinstance(value, str) and value.strip():
                kind_value = value.strip()
                break
    if kind_value is None:
        _record_unresolved_reference(stats, "missing_compact_input_kind")
        return False
    descriptor = _find_descriptor(descriptor_lookup, kind_value)
    if descriptor is None and default_kind:
        descriptor = _find_descriptor(descriptor_lookup, default_kind)
    if descriptor is None:
        _record_unresolved_reference(stats, "unknown_compact_input_kind")
        return False
    entity = _entity_from_reference(descriptor, entry)
    if not entity:
        _record_unresolved_reference(stats, "missing_member_entity_identity")
        return False
    version_text, _version_key = _version_from_reference(entry)
    if not version_text:
        _record_unresolved_reference(stats, "missing_member_version_identity")
        return False
    if entry.get("dateOnly") is True:
        _record_unresolved_reference(stats, "date_only_member_version_not_exact")
        return False
    version_dt = _parse_ts(version_text)
    if version_dt is None:
        _record_unresolved_reference(stats, "invalid_member_version_timestamp")
        return False
    if (fit_cutoff_latest is not None
            and version_dt > fit_cutoff_latest):
        _record_unresolved_reference(stats, "member_version_after_fit_cutoff")
        return False
    descriptor_kind = descriptor.get("baseKind") or descriptor.get("kind")
    _add_exact(pins, descriptor_kind, entity, version_text, source=source,
               reason=reason)
    stats["resolved"] = stats.get("resolved", 0) + 1
    return True


def _consume_reference_container(pins, descriptor_lookup, container, *,
                                 source, reason, default_kind=None, stats=None,
                                 fit_cutoff_latest=None, member_entry=False):
    if stats is None:
        stats = {}
    if isinstance(container, list):
        for item in container:
            if isinstance(item, dict):
                _consume_reference_entry(
                    pins, descriptor_lookup, item, source=source, reason=reason,
                    default_kind=default_kind, stats=stats,
                    fit_cutoff_latest=fit_cutoff_latest,
                    member_entry=member_entry)
                components = item.get("components")
                if isinstance(components, list):
                    _consume_reference_container(
                        pins, descriptor_lookup, components, source=source,
                        reason=reason, default_kind=default_kind, stats=stats,
                        fit_cutoff_latest=fit_cutoff_latest,
                        member_entry=True)
            elif isinstance(item, list):
                _consume_reference_container(
                    pins, descriptor_lookup, item, source=source, reason=reason,
                    default_kind=default_kind, stats=stats,
                    fit_cutoff_latest=fit_cutoff_latest,
                    member_entry=member_entry)
        return stats
    if isinstance(container, dict):
        if _looks_like_version_reference(container, member_entry=member_entry):
            _consume_reference_entry(
                pins, descriptor_lookup, container, source=source, reason=reason,
                default_kind=default_kind, stats=stats,
                fit_cutoff_latest=fit_cutoff_latest, member_entry=member_entry)
            return stats
        for key, value in container.items():
            kind_default = default_kind or str(key)
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        _consume_reference_entry(
                            pins, descriptor_lookup, item, source=source,
                            reason=reason, default_kind=kind_default,
                            stats=stats, fit_cutoff_latest=fit_cutoff_latest,
                            member_entry=member_entry)
                    elif isinstance(item, (dict, list)):
                        _consume_reference_container(
                            pins, descriptor_lookup, item, source=source,
                            reason=reason, default_kind=kind_default,
                            stats=stats, fit_cutoff_latest=fit_cutoff_latest,
                            member_entry=member_entry)
            elif isinstance(value, dict):
                if _looks_like_version_reference(value, member_entry=member_entry):
                    _consume_reference_entry(
                        pins, descriptor_lookup, value, source=source,
                        reason=reason, default_kind=kind_default, stats=stats,
                        fit_cutoff_latest=fit_cutoff_latest,
                        member_entry=member_entry)
                else:
                    _consume_reference_container(
                        pins, descriptor_lookup, value, source=source,
                        reason=reason, default_kind=kind_default, stats=stats,
                        fit_cutoff_latest=fit_cutoff_latest,
                        member_entry=member_entry)
    return stats


def _scan_json_version_references(pins, descriptor_lookup, value, *, source,
                                  reason_prefix, default_kind=None, depth=0,
                                  stats=None, fit_cutoff_latest=None,
                                  skip_keys=()):
    """Collect explicit member/version pins from artifact/manifest JSON."""
    if stats is None:
        stats = {}
    if depth > 12:
        return stats
    skip = {_norm_key_token(key) for key in (skip_keys or ())}
    reason = f"{reason_prefix}:memberVersionPin"
    if isinstance(value, dict):
        for key, item in value.items():
            key_norm = _norm_key_token(key)
            if key_norm in skip:
                continue
            if key_norm in _VERSION_REFERENCE_CONTAINER_KEYS:
                _consume_reference_container(
                    pins, descriptor_lookup, item, source=source,
                    reason=reason, default_kind=default_kind, stats=stats,
                    fit_cutoff_latest=fit_cutoff_latest, member_entry=False)
                continue
            if key_norm in _MEMBER_INPUT_CONTAINER_KEYS:
                _consume_reference_container(
                    pins, descriptor_lookup, item, source=source,
                    reason=reason, default_kind=default_kind, stats=stats,
                    fit_cutoff_latest=fit_cutoff_latest, member_entry=True)
                continue
            if isinstance(item, (dict, list)):
                _scan_json_version_references(
                    pins, descriptor_lookup, item, source=source,
                    reason_prefix=reason_prefix, default_kind=default_kind,
                    depth=depth + 1, stats=stats,
                    fit_cutoff_latest=fit_cutoff_latest, skip_keys=skip)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                _scan_json_version_references(
                    pins, descriptor_lookup, item, source=source,
                    reason_prefix=reason_prefix, default_kind=default_kind,
                    depth=depth + 1, stats=stats,
                    fit_cutoff_latest=fit_cutoff_latest, skip_keys=skip)
    return stats


def _add_protection_limit(pins, *, code, source, detail, **extra):
    limit = {"code": str(code), "source": str(source), "detail": str(detail)}
    for key, value in extra.items():
        if value is not None:
            limit[key] = value
    pins.setdefault("limits", []).append(limit)
    pins.setdefault("warnings", []).append(
        f"protection limit {code} ({source}): {detail}")


def _add_manifest_protection_limits(pins, *, source, label, scan_stats,
                                    ref_stats):
    cutoff_pins = int(scan_stats.get("cutoffPins") or 0)
    references = int(ref_stats.get("references") or 0)
    resolved = int(ref_stats.get("resolved") or 0)
    unresolved = int(ref_stats.get("unresolved") or 0)
    if references == 0 and cutoff_pins > 0:
        _add_protection_limit(
            pins, code="manifest_without_member_version_references",
            source=source,
            detail=("manifest cutoffs protect versions active at those "
                    "cutoffs only; no retained member version references "
                    "were provided"),
            manifest=label, manifestCutoffPins=cutoff_pins)
    elif references > 0 and resolved < references:
        code = ("manifest_member_version_pins_unavailable" if resolved == 0
                else "manifest_member_version_pins_partial")
        _add_protection_limit(
            pins, code=code, source=source,
            detail=(f"{resolved}/{references} retained member version "
                    "references resolved to precise compact-input pins; "
                    "cutoff pins protect versions active at recorded cutoffs"),
            manifest=label, memberVersionReferences=references,
            resolvedMemberVersionPins=resolved,
            unresolvedMemberVersionReferences=unresolved,
            unresolvedReasons=dict(ref_stats.get("unresolvedReasons") or {}))


def _collect_manifest_protection(pins, descriptors, payload, *, source,
                                 reason_prefix, label):
    lookup = _descriptor_lookup(descriptors)
    scan_stats = {"cutoffPins": 0, "originPins": 0}
    _scan_json_timestamp_fields(
        pins, payload, source=source, reason_prefix=reason_prefix, kind=None,
        stats=scan_stats)
    ref_stats = {"references": 0, "resolved": 0, "unresolved": 0,
                 "unresolvedReasons": {}}
    _scan_json_version_references(
        pins, lookup, payload, source=source, reason_prefix=reason_prefix,
        default_kind=None, stats=ref_stats)
    _add_manifest_protection_limits(
        pins, source=source, label=label, scan_stats=scan_stats,
        ref_stats=ref_stats)


_METADATA_BLOCK_KEYS = (
    "fitMetadata", "replayProvenance", "selectionGate", "fitResult",
    "diagnostic", "diagnostics",
)
_SELECTION_COMPONENT_CUTOFF_KEYS = (
    "selectionCutoff", "releaseCheckStart", "deploymentRefitCutoff",
    "deploymentRefitThrough",
)


def _artifact_metadata_blocks(record, fit_manifest, payload):
    blocks = []
    seen_ids = set()

    def add(label, block):
        if not isinstance(block, dict) or id(block) in seen_ids:
            return
        seen_ids.add(id(block))
        blocks.append((label, block))

    if fit_manifest is not None:
        add("fitManifest", fit_manifest)
    if isinstance(payload, dict):
        add("payload", payload)
        for key in _METADATA_BLOCK_KEYS:
            sub = payload.get(key)
            if isinstance(sub, dict):
                add(f"payload.{key}", sub)
                if key == "selectionGate" and isinstance(
                        sub.get("fitManifest"), dict):
                    add("payload.selectionGate.fitManifest",
                        sub["fitManifest"])
    envelope = record.get("envelope")
    if isinstance(envelope, dict):
        for key in _METADATA_BLOCK_KEYS:
            sub = envelope.get(key)
            if isinstance(sub, dict):
                add(f"envelope.{key}", sub)
    return blocks


def _select_fit_information_cutoff(record, fit_manifest, blocks):
    exact = []
    date_only = []

    def consider(raw):
        value = _cutoff_field_value(raw)
        if not value:
            return
        if _date_only_cutoff(value) is not None:
            if _date_only(value) and value not in date_only:
                date_only.append(value)
            return
        parsed = _parse_ts(value)
        if parsed is None:
            return
        canonical = parsed.isoformat()
        if canonical not in exact:
            exact.append(canonical)

    if fit_manifest is not None:
        consider(fit_manifest.get("fitInformationCutoff"))
        consider(fit_manifest.get("fitInformationCutoffValue"))
        consider(fit_manifest.get("trainingCutoff"))
    for label, block in blocks:
        if label == "fitManifest":
            continue
        for key in ("fitInformationCutoff", "fitInformationCutoffValue",
                    "fit_information_cutoff", "trainingCutoff",
                    "training_cutoff"):
            if key in block:
                consider(block.get(key))
    if isinstance(record.get("envelope"), dict):
        envelope = record["envelope"]
        for key in ("fitInformationCutoff", "fitInformationCutoffValue",
                    "trainingCutoff"):
            if key in envelope:
                consider(envelope.get(key))
    consider(record.get("fitCutoff"))
    if exact:
        return exact[0]
    if date_only:
        return date_only[0]
    return None


def _collect_artifact_protection(pins, descriptors, name_text, record):
    source = f"frozenArtifact:{name_text}"
    lookup = _descriptor_lookup(descriptors)
    fit_manifest = (record.get("fitManifest")
                    if isinstance(record.get("fitManifest"), dict) else None)
    payload = (record.get("payload")
               if isinstance(record.get("payload"), dict) else None)
    envelope = (record.get("envelope")
                if isinstance(record.get("envelope"), dict) else None)
    blocks = _artifact_metadata_blocks(record, fit_manifest, payload)
    chosen_fit = _select_fit_information_cutoff(record, fit_manifest, blocks)
    if chosen_fit:
        _add_cutoff_pin(pins, chosen_fit, source=source,
                        reason="artifact_fit_cutoff")
    else:
        _add_protection_limit(
            pins, code="artifact_fit_cutoff_unavailable", source=source,
            detail=("frozen artifact has no valid fit-information cutoff; "
                    "no fit version pin could be established"),
            artifact=name_text, artifactKind=record.get("kind"),
            legacy=bool(record.get("legacy")))
    # Artifact availability is a separate protection instant from the fit
    # information cutoff and from component cutoffs.
    raw_available = None
    if envelope and isinstance(envelope.get("availableAt"), str):
        raw_available = envelope.get("availableAt")
    if not raw_available and payload and isinstance(
            payload.get("availableAt"), str):
        raw_available = payload.get("availableAt")
    if not raw_available:
        raw_available = record.get("availableAt")
    if raw_available:
        _add_cutoff_pin(pins, raw_available, source=source,
                        reason="artifact_available_at")
    fit_latest_dt = None
    if chosen_fit:
        fit_day = _date_only_cutoff(chosen_fit)
        fit_latest_dt = _parse_ts(
            _inclusive_day_end_text(fit_day) if fit_day is not None
            else chosen_fit)
    # Component cutoffs (calibration, per-role artifact cutoffs, fit split
    # boundaries, max input availability) remain independently attributable.
    for label, block in blocks:
        for key in ("calibrationInformationCutoff",
                    "calibrationInformationCutoffValue", "calibrationCutoff"):
            if key in block:
                value = _cutoff_field_value(block.get(key))
                if value:
                    _add_cutoff_pin(
                        pins, value, source=source,
                        reason="artifact_calibration_cutoff",
                        component_role="calibration")
        for key in ("maxInputAvailability", "max_input_availability"):
            if key in block:
                value = _cutoff_field_value(block.get(key))
                if not value:
                    continue
                # maxInputAvailability is bounded by fitInformationCutoff.
                # A stale coarse envelope-derived bound must never protect a
                # correction learned after an exact fit-information cutoff.
                max_day = _date_only_cutoff(value)
                max_dt = _parse_ts(
                    _inclusive_day_end_text(max_day) if max_day is not None
                    else value)
                if (fit_latest_dt is not None and max_dt is not None
                        and max_dt > fit_latest_dt):
                    _add_protection_limit(
                        pins,
                        code="artifact_component_cutoff_after_fit_cutoff",
                        source=source,
                        detail=("maxInputAvailability exceeds the exact "
                                "fit-information cutoff and was not used as "
                                "a post-fit protection pin"),
                        artifact=name_text, cutoff=value,
                        fitCutoff=chosen_fit)
                    continue
                _add_cutoff_pin(
                    pins, value, source=source,
                    reason="artifact_max_input_availability",
                    component_role="maxInputAvailability")
        for mapping_key in ("artifactCutoffs", "artifact_cutoffs"):
            mapping = block.get(mapping_key)
            if isinstance(mapping, dict):
                for role, raw in sorted(mapping.items(),
                                        key=lambda item: str(item[0])):
                    value = _cutoff_field_value(raw)
                    if value:
                        _add_cutoff_pin(
                            pins, value, source=source,
                            reason=f"artifact_component_cutoff:{role}",
                            component_role=str(role))
        for mapping_key in ("fitCutoffs", "fit_cutoffs"):
            mapping = block.get(mapping_key)
            if isinstance(mapping, dict):
                for role, raw in sorted(mapping.items(),
                                        key=lambda item: str(item[0])):
                    value = _cutoff_field_value(raw)
                    if value:
                        _add_cutoff_pin(
                            pins, value, source=source,
                            reason=(f"artifact_component_cutoff:"
                                    f"fitCutoffs.{role}"),
                            component_role=str(role))
        for key in _SELECTION_COMPONENT_CUTOFF_KEYS:
            if key in block:
                value = _cutoff_field_value(block.get(key))
                if value:
                    _add_cutoff_pin(
                        pins, value, source=source,
                        reason=f"artifact_component_cutoff:{key}",
                        component_role=key)
    # Precise retained member version references when present.
    ref_stats = {"references": 0, "resolved": 0, "unresolved": 0,
                 "unresolvedReasons": {}}
    if fit_manifest is not None:
        _consume_reference_container(
            pins, lookup, fit_manifest.get("inputs"), source=source,
            reason="artifact_member_version_pin", stats=ref_stats,
            fit_cutoff_latest=fit_latest_dt, member_entry=True)
        _scan_json_version_references(
            pins, lookup, fit_manifest, source=source,
            reason_prefix="artifact", default_kind=None, stats=ref_stats,
            fit_cutoff_latest=fit_latest_dt,
            skip_keys={"inputs", "fitinputs", "consumedinputs", "usedinputs",
                       "components"})
    if envelope is not None:
        _scan_json_version_references(
            pins, lookup, envelope, source=source, reason_prefix="artifact",
            default_kind=None, stats=ref_stats,
            skip_keys={"fitmanifest", "payload"})
    if payload is not None:
        _scan_json_version_references(
            pins, lookup, payload, source=source, reason_prefix="artifact",
            default_kind=None, stats=ref_stats)
    references = int(ref_stats.get("references") or 0)
    resolved = int(ref_stats.get("resolved") or 0)
    unresolved = int(ref_stats.get("unresolved") or 0)
    if references == 0:
        _add_protection_limit(
            pins, code="artifact_without_member_source_identity",
            source=source,
            detail=("frozen artifact lacks complete retained member source "
                    "identity/version references; versions active at its "
                    "recorded cutoffs are protected, which cannot prove "
                    "protection of members superseded before a cut-off"),
            artifact=name_text, artifactKind=record.get("kind"),
            legacy=bool(record.get("legacy")),
            fitCutoff=chosen_fit)
    elif resolved < references:
        code = ("artifact_member_version_pins_unavailable"
                if resolved == 0 else "artifact_member_version_pins_partial")
        _add_protection_limit(
            pins, code=code, source=source,
            detail=(f"{resolved}/{references} retained member version "
                    "references resolved to precise compact-input pins; "
                    "cutoff pins protect versions active at recorded cutoffs"),
            artifact=name_text, artifactKind=record.get("kind"),
            legacy=bool(record.get("legacy")), fitCutoff=chosen_fit,
            memberVersionReferences=references,
            resolvedMemberVersionPins=resolved,
            unresolvedMemberVersionReferences=unresolved,
            unresolvedReasons=dict(ref_stats.get("unresolvedReasons") or {}))


def _load_manifest_json(path):
    file_path = Path(path)
    raw = file_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    sidecar = Path(str(file_path) + ".sha256")
    if sidecar.exists():
        expected = sidecar.read_text(encoding="utf-8").strip().split()[0]
        if expected and expected != digest:
            raise ValueError(
                f"protection manifest sha256 sidecar mismatch for {file_path}")
    payload = json.loads(raw.decode("utf-8"))
    return payload, file_path, digest


def _normalize_extra_pin(raw):
    if not isinstance(raw, dict):
        raise ValueError("extra pin must be a dict")
    kind = raw.get("kind")
    source = raw.get("source") or "extraPin:explicit"
    reason = raw.get("reason") or "explicit_protection_pin"
    entity = raw.get("entityKey", raw.get("entity_key", raw.get("entity")))
    if isinstance(entity, str):
        try:
            parsed = json.loads(entity)
            entity = parsed if isinstance(parsed, list) else (entity,)
        except ValueError:
            entity = (entity,)
    version = raw.get("versionKey", raw.get("version_key", raw.get("version")))
    at = raw.get("asOf", raw.get("as_of", raw.get("at")))
    if at is None and raw.get("date") is not None and entity is None:
        at = raw.get("date")
    if at is not None:
        date_bound = raw.get("dateBound", raw.get("date_bound"))
        parsed = _parse_ts(at)
        if parsed is None:
            raise ValueError(f"invalid extra pin asOf: {at!r}")
        return ("asOf", {
            "at": parsed.isoformat(), "kind": kind, "entity": entity,
            "date_bound": date_bound or _next_day(parsed.date().isoformat()),
            "source": source, "reason": reason,
        })
    return ("exact", {
        "kind": kind if kind is not None else "*", "entity": entity,
        "version": version, "source": source, "reason": reason,
    })


def collect_protection_pins(db, *, extra_manifests=(), extra_pins=(),
                            include_grid_fallback=True):
    """Collect as-of and exact pins protecting compact historical evidence."""
    pins = _new_pins()
    descriptors = input_kinds(db)
    # 1. Frozen fitted artifacts / versioned compact inputs in ``inputs``.
    if _table_exists(db, "inputs"):
        try:
            from . import replay_origin
            parse_artifact = replay_origin.parse_artifact_record
            unpack = replay_origin.unpack
        except Exception:
            parse_artifact = None
            unpack = None

        def decode_body(body):
            if unpack is not None:
                return unpack(body)
            return json.loads(gzip.decompress(bytes(body)))

        try:
            input_rows = list(db.execute("SELECT name, body FROM inputs ORDER BY name"))
        except sqlite3.Error:
            input_rows = []
        for name, body in input_rows:
            name_text = str(name)
            record = None
            if parse_artifact is not None:
                try:
                    record = parse_artifact(name_text, body)
                except Exception:
                    record = None
            if record is not None:
                _collect_artifact_protection(
                    pins, descriptors, name_text, record)
                continue
            if name_text.startswith(("manifest:", "training_manifest:",
                                     "predeclaration:", "frozen_manifest:")):
                try:
                    raw = decode_body(body)
                except Exception:
                    raw = None
                if isinstance(raw, dict):
                    _collect_manifest_protection(
                        pins, descriptors, raw,
                        source=f"inputManifest:{name_text}",
                        reason_prefix="input_manifest", label=name_text)
    # 2. Optional training manifest files on disk (frozen predeclarations).
    for path in extra_manifests or ():
        try:
            payload, file_path, digest = _load_manifest_json(path)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            raise ValueError(
                f"cannot read protection manifest {path}: {error}") from None
        source = f"manifest:{file_path}:{digest[:16]}"
        _collect_manifest_protection(
            pins, descriptors, payload, source=source,
            reason_prefix="manifest", label=str(file_path))
    # 3. Persistent pins table.
    if _table_exists(db, "compact_input_pins"):
        for row in db.execute(
                """SELECT kind,entity_key,version_key,as_of,date_bound,
                          reason,source FROM compact_input_pins ORDER BY pin_id"""):
            kind, entity_key, version_key, as_of, date_bound, reason, source = row
            try:
                entity = json.loads(entity_key) if entity_key else None
            except ValueError:
                entity = (str(entity_key),) if entity_key else None
            if entity is not None and not isinstance(entity, (list, tuple)):
                entity = (entity,)
            if as_of:
                _add_as_of(pins, as_of, source=source or "pin:persistent",
                           reason=reason or "persistent_pin", kind=kind,
                           date_bound=date_bound, entity=entity)
            else:
                _add_exact(pins, kind if kind else "*", entity, version_key,
                           source=source or "pin:persistent",
                           reason=reason or "persistent_pin")
    # 4. Explicit extra pins.
    for raw in extra_pins or ():
        mode, entry = _normalize_extra_pin(raw)
        if mode == "asOf":
            _add_as_of(pins, entry["at"], source=entry["source"],
                       reason=entry["reason"], kind=entry["kind"],
                       date_bound=entry["date_bound"], entity=entry["entity"])
        else:
            _add_exact(pins, entry["kind"], entry["entity"], entry["version"],
                       source=entry["source"], reason=entry["reason"])
    # 5. Retained snapshots: every retained snapshot issue time is a saved
    # forecast origin.  Snapshot pruning itself remains the 24-slot policy.
    if _table_exists(db, "snapshots"):
        try:
            snapshot_rows = list(db.execute(
                "SELECT league,roster,issued FROM snapshots"))
        except sqlite3.Error:
            snapshot_rows = []
        for league, roster, issued in snapshot_rows:
            parsed = _parse_ts(issued)
            if parsed is None:
                pins["warnings"].append(
                    f"snapshot has invalid issued timestamp: {issued!r}")
                continue
            _add_as_of(
                pins, parsed.isoformat(),
                source=f"snapshot:{league}/{roster}",
                reason="retained_snapshot_origin",
                date_bound=_next_day(parsed.date().isoformat()))
    # 6. Saved scorecard inputs / records / evidence / grade audit.
    for table, source_prefix, reason_origin in (
            ("scorecard_inputs", "scorecardInput",
             "saved_input_forecast_origin"),
            ("scorecard_records", "scorecardRecord",
             "saved_record_forecast_origin"),
            ("scorecard_distribution_evidence", "scorecardDistributionEvidence",
             "saved_distribution_origin"),
            ("scorecard_grade_audit", "scorecardGradeAudit",
             "saved_grade_audit_origin")):
        if not _table_exists(db, table):
            continue
        if "issued_at" not in _table_columns(db, table):
            continue
        try:
            rows = list(db.execute(
                f"""SELECT DISTINCT issued_at,league,roster FROM {_q(table)}
                    ORDER BY issued_at"""))
        except sqlite3.Error:
            rows = []
        for issued, league, roster in rows:
            parsed = _parse_ts(issued)
            if parsed is None:
                continue
            _add_as_of(
                pins, parsed.isoformat(),
                source=f"{source_prefix}:{league}/{roster}",
                reason=reason_origin,
                date_bound=_next_day(parsed.date().isoformat()))
    for table, source_prefix in (
            ("scorecard_records", "scorecardRecord"),
            ("scorecard_grade_audit", "scorecardGradeAudit")):
        columns = set(_table_columns(db, table))
        if not {"game", "player", "result_known_from"}.issubset(columns):
            continue
        try:
            rows = list(db.execute(
                f"""SELECT game,player,result_known_from FROM {_q(table)}
                    WHERE result_known_from IS NOT NULL"""))
        except sqlite3.Error:
            rows = []
        for game, player, known_from in rows:
            _add_exact(
                pins, "appearance", (str(game), str(player)), known_from,
                source=f"{source_prefix}:{game}/{player}",
                reason="saved_grade_result_revision")
    # 7. Saved Lock-In decisions (all decisions, not only pending).
    if _table_exists(db, "lock_in_decisions"):
        columns = _table_columns(db, "lock_in_decisions")
        column_set = set(columns)
        id_col = next((name for name in ("decision_id", "decisionId", "id")
                       if name in column_set), None)
        issued_col = next((name for name in ("forecast_issued_at",
                                             "forecastIssuedAt",
                                             "issued_at", "issuedAt")
                           if name in column_set), None)
        decision_col = next((name for name in ("decision_at", "decisionAt")
                             if name in column_set), None)
        payload_cols = [name for name in columns
                        if name in ("odds", "odds_payload", "oddsPayload",
                                    "game_inputs", "gameInputs",
                                    "scoring_weights")
                        or any(token in name.lower()
                               for token in ("payload", "odds", "games"))]
        try:
            rows = list(db.execute(
                "SELECT " + ",".join(_q(name) for name in columns) +
                " FROM lock_in_decisions"))
        except sqlite3.Error:
            rows = []
        for values in rows:
            row = dict(zip(columns, values))
            decision_id = str(row.get(id_col)) if id_col else "?"
            source = f"lockInDecision:{decision_id}"
            for field, reason in (
                    (issued_col, "saved_decision_forecast_origin"),
                    (decision_col, "saved_decision_time")):
                if field and row.get(field):
                    parsed = _parse_ts(row.get(field))
                    if parsed is not None:
                        _add_as_of(
                            pins, parsed.isoformat(), source=source,
                            reason=reason,
                            date_bound=_next_day(parsed.date().isoformat()))
            for name in payload_cols:
                value = row.get(name)
                if not isinstance(value, (str, bytes, bytearray)):
                    continue
                try:
                    if isinstance(value, (bytes, bytearray)):
                        value = bytes(value).decode("utf-8")
                    decoded = json.loads(value)
                except Exception:
                    continue
                _scan_json_timestamp_fields(
                    pins, decoded, source=source,
                    reason_prefix="lock_in_payload", kind=None)
    # 8. Unfrozen grid cutoffs lacking materialized evidence: protect revisions
    # that the grid reader would need until evidence is preserved.
    if (include_grid_fallback
            and (_table_exists(db, "scorecard_inputs")
                 or _table_exists(db, "snapshots"))
            and (_table_count(db, "scorecard_inputs")
                 or _table_count(db, "scorecard_thresholds")
                 or _table_count(db, "snapshots"))):
        try:
            from . import scorecard as sc
            frozen = {(league, scoring) for league, scoring in db.execute(
                "SELECT league,scoring_version FROM scorecard_thresholds")}
            contexts = sc._unfrozen_grid_contexts(db, frozen)
            for (league, scoring, cutoff), _weights in sorted(contexts.items()):
                if sc._grid_evidence(db, league, scoring, cutoff) is not None:
                    continue
                parsed = _parse_ts(cutoff)
                if parsed is None:
                    continue
                cutoff_day = parsed.date().isoformat()
                _add_as_of(
                    pins, parsed.isoformat(),
                    source=f"gridEvidenceFallback:{league}/{scoring}",
                    reason="missing_unfrozen_grid_evidence",
                    kind="appearance", date_bound=cutoff_day)
        except Exception as error:
            pins["warnings"].append(f"grid fallback pins unavailable: {error}")
    pins["asOf"].sort(key=lambda item: (item["at"], item["source"]))
    pins["_asOfTimes"] = [item["at"] for item in pins["asOf"]]
    exact_index = {}
    for pin in pins["exact"]:
        exact_index.setdefault((pin["kind"], pin["entityKey"]), []).append(pin)
    pins["_exactIndex"] = exact_index
    pins["summary"] = _pin_summary(pins)
    return pins


def _pin_summary(pins):
    canonical = {
        "asOf": [[pin["kind"],
                  list(pin["entityKey"]) if pin["entityKey"] else None,
                  pin["atText"], pin["dateBound"], pin["reason"]]
                 for pin in pins["asOf"]],
        "exact": [[pin["kind"], list(pin["entityKey"]),
                   pin["versionKey"], pin["reason"]]
                  for pin in pins["exact"]],
    }
    digest = hashlib.sha256(
        json.dumps(canonical, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":")).encode()).hexdigest()
    reasons = {}
    for pin in pins["asOf"]:
        reasons[pin["reason"]] = reasons.get(pin["reason"], 0) + 1
    for pin in pins["exact"]:
        reasons[pin["reason"]] = reasons.get(pin["reason"], 0) + 1
    origins = [pin["atText"] for pin in pins["asOf"]]
    limits = list(pins.get("limits") or ())
    member_pins = sum(
        1 for pin in pins["exact"]
        if "member" in str(pin.get("reason") or "").lower())
    return {
        "asOfPins": len(pins["asOf"]),
        "exactPins": len(pins["exact"]),
        "memberVersionPins": member_pins,
        "protectionLimits": len(limits),
        "protectionLimitDetails": [dict(item) for item in limits],
        "sources": dict(sorted(pins["sources"].items())),
        "reasons": dict(sorted(reasons.items())),
        "asOfRange": [origins[0], origins[-1]] if origins else [],
        "pinsSha256": digest,
        "warnings": list(pins["warnings"]),
        "note": ("pins protect versions needed at retained snapshots, saved "
                 "scorecard/decision records, frozen artifacts/manifests and "
                 "explicitly registered evidence; exact fit/member pins keep "
                 "fitted versions separate from later corrections, and "
                 "protectionLimits reports artifacts/manifests lacking "
                 "complete member source identity; pins do not prevent raw "
                 "draw or snapshot retention policies"),
    }


def _row_protection(desc, row, candidate, pins):
    """Return matching pin dict if candidate row is protected, else None."""
    entity_tuple = tuple(str(row.get(col, "")) for col in desc["entityColumns"])
    kind = desc["kind"]
    base_kind = desc.get("baseKind", kind)
    table_name = desc.get("table")
    version_raw = row.get(desc.get("versionColumn")) if desc.get("versionColumn") else None
    version_key = _canonical_version_key(kind, version_raw)
    exact_keys = [(kind, entity_tuple)]
    if base_kind != kind:
        exact_keys.append((base_kind, entity_tuple))
    if table_name and table_name not in (kind, base_kind):
        exact_keys.append((table_name, entity_tuple))
    exact_keys.extend([("*", entity_tuple), (kind, ()), ("*", ())])
    checked = set()
    for key in exact_keys:
        if key in checked:
            continue
        checked.add(key)
        for pin in pins["_exactIndex"].get(key, ()):
            if pin["entityKey"] and pin["entityKey"] != entity_tuple:
                continue
            if pin["versionKey"] is not None:
                if _canonical_version_key(kind, pin["versionKey"]) != version_key:
                    continue
            return pin
    as_of_pins = pins["asOf"]
    if not as_of_pins:
        return None
    times = pins["_asOfTimes"]
    valid_from = candidate.get("validFrom")
    valid_until = candidate.get("validUntil")
    start_index = 0 if valid_from is None else bisect_left(times, valid_from)
    end_index = len(times) if valid_until is None else bisect_left(times, valid_until)
    if start_index >= end_index:
        return None
    row_date = row.get(desc.get("dateColumn")) if desc.get("dateColumn") else None
    row_date_text = _date_only(row_date) if row_date not in (None, "") else None
    for index in range(start_index, end_index):
        pin = as_of_pins[index]
        pin_kind = pin["kind"]
        if pin_kind is not None and pin_kind not in (
                kind, base_kind, table_name):
            continue
        if pin["entityKey"] is not None and pin["entityKey"] != entity_tuple:
            continue
        if (desc.get("dateAware") and row_date_text and pin["dateBound"]
                and row_date_text >= str(pin["dateBound"])[:10]):
            continue
        return pin
    return None


# ---------------------------------------------------------------------------
# Row / version helpers used by expiry and coverage

def _select_rows(db, desc, *, with_body=False):
    table = desc["table"]
    columns = list(desc.get("columns") or _table_columns(db, table))
    needed = []
    for name in list(desc.get("entityColumns") or ()) + [
            desc.get("versionColumn"), desc.get("validUntilColumn"),
            desc.get("dateColumn")] + list(desc.get("pkColumns") or ()):
        if name and name in columns and name not in needed:
            needed.append(name)
    select_items = [_q(name) for name in needed]
    names = list(needed)
    if desc.get("rowidDelete"):
        select_items.append("rowid AS __rowid__")
        names.append("__rowid__")
    body_column = desc.get("bodyColumn")
    if body_column and body_column in columns:
        select_items.append(_q(body_column) if with_body else
                            f"LENGTH({_q(body_column)}) AS __body_bytes__")
        names.append("__body__" if with_body else "__body_bytes__")
    query = "SELECT " + ",".join(select_items) + f" FROM {_q(table)}"
    return [dict(zip(names, values)) for values in db.execute(query)]


def _normalize_entity(desc, row):
    return tuple(str(row.get(col, "")) for col in desc["entityColumns"])


def _first_known_map(desc, rows):
    result = {}
    version_column = desc.get("versionColumn")
    if not version_column:
        return result
    for row in rows:
        entity = _normalize_entity(desc, row)
        raw = row.get(version_column)
        status, parsed, text = _version_info(raw)
        current = result.get(entity)
        if current is None:
            result[entity] = (status, parsed, text, raw)
            continue
        cur_status, cur_parsed, _cur_text, _cur_raw = current
        if status == "blank":
            result[entity] = (status, parsed, text, raw)
        elif cur_status == "blank":
            continue
        elif status == "valid" and cur_status == "valid" and parsed < cur_parsed:
            result[entity] = (status, parsed, text, raw)
        elif status == "invalid" and cur_status != "valid":
            result[entity] = (status, parsed, text, raw)
    output = {}
    for entity, (status, _parsed, text, raw) in result.items():
        if status == "valid":
            output[entity] = text
        elif status == "blank":
            output[entity] = ""
        else:
            output[entity] = str(raw)
    return output


def _expiry_candidates(db, desc, cutoff, *, warnings=None):
    """Return candidate historical rows with validity intervals.

    Bodies are intentionally not loaded here; callers fetch them only for
    versions that are actually audited/expired.  Timestamps are compared as
    canonical UTC instants.  Invalid timestamps and same-instant versioned ties
    are retained and reported to ``warnings`` rather than ordered for deletion.
    """
    rows = _select_rows(db, desc, with_body=False)
    first_known = _first_known_map(desc, rows)
    candidates = []
    strategy = desc.get("strategy")
    version_column = desc.get("versionColumn")
    valid_until_column = desc.get("validUntilColumn")
    date_column = desc.get("dateColumn")

    def warn(message):
        if warnings is not None:
            warnings.append(message)

    if strategy == "revisions":
        for row in rows:
            entity = _normalize_entity(desc, row)
            vu_status, vu_dt, vu_text = _version_info(row.get(valid_until_column))
            if vu_status == "invalid":
                warn(f"{desc['kind']} row {entity!r} has unparseable "
                     f"{valid_until_column}={row.get(valid_until_column)!r}; "
                     "retained until resolved")
                continue
            if vu_status != "valid" or vu_dt > cutoff:
                continue
            vf_status, vf_dt, _vf_text = _version_info(row.get(version_column))
            if vf_status == "invalid":
                warn(f"{desc['kind']} row {entity!r} has unparseable "
                     f"{version_column}={row.get(version_column)!r}; "
                     "retained until resolved")
                continue
            candidates.append({
                "row": row,
                "entity": entity,
                "validFrom": vf_dt,
                "validUntil": vu_dt,
                "validUntilText": vu_text,
                "versionText": _canonical_ts_text(row.get(version_column)),
                "eventDate": _date_only(row.get(date_column)) if date_column else None,
                "firstKnownFrom": first_known.get(entity),
            })
        return candidates, rows, first_known
    if strategy != "versioned":
        return candidates, rows, first_known
    groups = {}
    for row in rows:
        groups.setdefault(_normalize_entity(desc, row), []).append(row)
    for entity, group in groups.items():
        parsed = []
        valid = True
        for row in group:
            status, dt, text = _version_info(row.get(version_column))
            if status == "invalid":
                valid = False
                warn(f"{desc['kind']} entity {entity!r} has unparseable "
                     f"{version_column}={row.get(version_column)!r}; "
                     "all versions retained until resolved")
                break
            parsed.append((
                dt or datetime.min.replace(tzinfo=timezone.utc),
                1 if status == "valid" else 0,
                str(row.get("__rowid__", "")),
                _json_text([row.get(col) for col in desc["entityColumns"]]),
                tuple(sorted(str(row.get(col, "")) for col in desc["pkColumns"])),
                row, dt, status, text))
        if not valid:
            continue
        # Same canonical instant ties are ambiguous historical versions and
        # are never expired (including equivalent legacy offset spellings).
        instant_counts = {}
        for item in parsed:
            if item[7] == "valid" and item[6] is not None:
                instant_counts[item[6]] = instant_counts.get(item[6], 0) + 1
        parsed.sort(key=lambda item: (item[0], item[1], item[4], item[2]))
        for index, item in enumerate(parsed[:-1]):
            (_sort_dt, _nonblank, _rid, _label, _pk, row, vf_dt, vf_status,
             _text) = item
            next_item = parsed[index + 1]
            vu_dt = next_item[0]
            if vf_status != "valid" or vf_dt is None:
                continue
            if instant_counts.get(vf_dt, 0) > 1:
                continue
            if vu_dt == vf_dt:
                continue
            if vu_dt <= cutoff:
                candidates.append({
                    "row": row,
                    "entity": entity,
                    "validFrom": vf_dt,
                    "validUntil": vu_dt,
                    "validUntilText": vu_dt.isoformat(),
                    "versionText": vf_dt.isoformat(),
                    "eventDate": (
                        _date_only(row.get(date_column)) if date_column else None),
                    "firstKnownFrom": first_known.get(entity),
                })
    return candidates, rows, first_known


def _row_delete_key(desc, row):
    if desc.get("rowidDelete"):
        return ("rowid", (row.get("__rowid__"),))
    pk = desc.get("pkColumns") or ()
    return ("pk", tuple(row.get(name) for name in pk))


def _delete_row(db, desc, row):
    mode, values = _row_delete_key(desc, row)
    if mode == "rowid":
        db.execute(f"DELETE FROM {_q(desc['table'])} WHERE rowid=?",
                   (values[0],))
        return
    pk = desc.get("pkColumns") or ()
    clauses = " AND ".join(f"{_q(name)}=?" for name in pk)
    db.execute(f"DELETE FROM {_q(desc['table'])} WHERE {clauses}", values)


def _fetch_body(db, desc, row):
    table = desc["table"]
    body_column = desc.get("bodyColumn")
    if not body_column:
        return None
    try:
        if "__rowid__" in row:
            fetched = db.execute(
                f"SELECT {_q(body_column)} FROM {_q(table)} WHERE rowid=?",
                (row.get("__rowid__"),)).fetchone()
        else:
            pk = desc.get("pkColumns") or ()
            if not pk:
                return None
            clauses = " AND ".join(f"{_q(name)}=?" for name in pk)
            values = tuple(row.get(name) for name in pk)
            fetched = db.execute(
                f"SELECT {_q(body_column)} FROM {_q(table)} WHERE {clauses}",
                values).fetchone()
    except sqlite3.Error:
        return None
    return fetched[0] if fetched is not None else None


def _source_meta_digest(db, desc, candidate):
    if desc.get("baseKind") not in ("appearance", "team_game"):
        return None
    if not _table_exists(db, "source_revision_meta"):
        return None
    entity = candidate["entity"]
    if len(entity) < 2:
        return None
    version = _canonical_version_key(
        desc["kind"], candidate["row"].get(desc.get("versionColumn")))
    try:
        row = db.execute(
            """SELECT body_sha256 FROM source_revision_meta
               WHERE kind=? AND game=? AND subject=? AND known_from=?""",
            (desc["baseKind"], str(entity[0]), str(entity[1]),
             version)).fetchone()
    except sqlite3.Error:
        return None
    return row[0] if row is not None and row[0] else None


def _database_file(db):
    try:
        rows = list(db.execute("PRAGMA database_list"))
    except sqlite3.Error:
        return None
    for row in rows:
        if len(row) >= 3 and str(row[1]) == "main" and row[2]:
            return str(row[2])
    return None


def _file_size(path):
    if not path:
        return None
    try:
        return int(Path(path).stat().st_size)
    except OSError:
        return None


def _database_bytes(db):
    return _file_size(_database_file(db))


def _entity_list(entity):
    if entity is None:
        return []
    return [str(value) for value in entity]


def _entity_from_json(text):
    if text is None:
        return ()
    if isinstance(text, (list, tuple)):
        return tuple(str(value) for value in text)
    raw = str(text)
    if not raw:
        return ()
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return (raw,)
    if isinstance(parsed, (list, tuple)):
        return tuple(str(value) for value in parsed)
    return (str(parsed),)


def _entity_label(entity):
    return "|".join(str(value) for value in (entity or ()))


def _parse_detail(text):
    if text is None or text == "":
        return None
    if isinstance(text, dict):
        return text
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return {"raw": str(text)}


def _merge_first_known(current, candidate):
    if candidate is None and current is None:
        return None
    if candidate is None:
        return current
    if current is None:
        return candidate

    def rank(value):
        if value == "":
            return (0, "", "")
        parsed = _parse_ts(value)
        if parsed is not None:
            return (1, parsed.isoformat(), "")
        return (2, "", str(value))

    return candidate if rank(candidate) < rank(current) else current


def _read_coverage_map(db, desc):
    table = desc.get("coverageTable")
    if not table or not _table_exists(db, table):
        return {}
    try:
        if table == "appearance_coverage":
            rows = list(db.execute(
                "SELECT game,player,first_known_from FROM appearance_coverage"))
        elif table == "team_game_coverage":
            rows = list(db.execute(
                "SELECT game,team,first_known_from FROM team_game_coverage"))
        else:
            return {}
    except sqlite3.Error:
        return {}
    return {(str(row[0]), str(row[1])): row[2] or "" for row in rows}


def _kind_matches(desc, kind):
    if kind is None:
        return True
    kind_text = str(kind)
    return kind_text in (desc.get("kind"), desc.get("baseKind"),
                         desc.get("table"))


def _kind_matches_loose(record_kind, requested_kind):
    if requested_kind is None:
        return True
    requested = str(requested_kind)
    record_kind = str(record_kind)
    if record_kind == requested:
        return True
    if requested in _CANDIDATE_BASE_KINDS:
        mapped = _CANDIDATE_BASE_KINDS[requested]
        if record_kind == mapped:
            return True
        return _kind_matches_loose(record_kind, mapped)
    if record_kind.endswith("_revision"):
        base = record_kind[:-len("_revision")]
        if base.endswith("_feature"):
            base = base[:-len("_feature")] + "_features"
        if base == requested:
            return True
    if record_kind.endswith("_revisions") and record_kind[:-len("_revisions")] == requested:
        return True
    return False


def _select_descriptors(db, kinds=None):
    descriptors = input_kinds(db)
    if kinds is None:
        return descriptors
    if isinstance(kinds, str):
        requested = [kinds]
    else:
        requested = [str(kind) for kind in kinds]
    selected = []
    seen = set()
    for requested_kind in requested:
        matches = [desc for desc in descriptors if _kind_matches(desc, requested_kind)]
        if not matches:
            raise ValueError(f"unknown compact input kind: {requested_kind}")
        for desc in matches:
            if desc["kind"] not in seen:
                seen.add(desc["kind"])
                selected.append(desc)
    return selected


# ---------------------------------------------------------------------------
# Expiry audit readers

def _expiration_records(db, kind=None):
    """Return unified generic + legacy A13a expiry audit records."""
    records = []
    seen = set()

    def add(record):
        key = (record["kind"], tuple(record["entityKey"]),
               _canonical_version_key(record["kind"], record.get("versionKey")),
               _canonical_ts_text(record.get("validUntil")))
        if key in seen:
            return
        seen.add(key)
        records.append(record)

    if _table_exists(db, "compact_input_expirations"):
        try:
            rows = list(db.execute(
                """SELECT id,kind,table_name,entity_key,entity_label,version_key,
                          valid_until,event_date,first_known_from,body_sha256,
                          body_bytes,reason,run_id,expired_at,detail
                   FROM compact_input_expirations ORDER BY id"""))
        except sqlite3.Error:
            rows = []
        for values in rows:
            (row_id, record_kind, table_name, entity_key, entity_label,
             version_key, valid_until, event_date, first_known_from,
             body_sha256, body_bytes, reason, run_id, expired_at, detail) = values
            entity = _entity_from_json(entity_key)
            record = {
                "id": row_id,
                "sourceTable": "compact_input_expirations",
                "kind": str(record_kind),
                "table": str(table_name),
                "entityKey": _entity_list(entity),
                "entityLabel": (str(entity_label) if entity_label is not None
                                else _entity_label(entity)),
                "versionKey": (None if version_key is None
                               else str(version_key)),
                "validUntil": (None if valid_until is None
                               else str(valid_until)),
                "eventDate": (None if event_date is None else str(event_date)),
                "firstKnownFrom": first_known_from,
                "bodySha256": body_sha256,
                "bodyBytes": int(body_bytes or 0),
                "reason": reason,
                "runId": run_id,
                "expiredAt": expired_at,
                "detail": _parse_detail(detail),
            }
            if kind is None or _kind_matches_loose(record["kind"], kind):
                add(record)
    if _table_exists(db, "source_revision_expirations"):
        try:
            rows = list(db.execute(
                """SELECT kind,game,subject,date,known_from,known_until,
                          body_sha256,source,reason,pruned_at,detail
                   FROM source_revision_expirations ORDER BY id"""))
        except sqlite3.Error:
            rows = []
        coverage_cache = {}
        for (record_kind, game, subject, day, known_from, known_until,
             digest, source, reason, pruned_at, detail) in rows:
            record_kind = str(record_kind)
            if record_kind not in ("appearance", "team_game"):
                continue
            if kind is not None and not _kind_matches_loose(record_kind, kind):
                continue
            if record_kind not in coverage_cache:
                table = ("appearance_coverage" if record_kind == "appearance"
                         else "team_game_coverage")
                coverage_cache[record_kind] = _read_coverage_map(
                    db, {"coverageTable": table})
            entity = (str(game), str(subject))
            first_known = coverage_cache[record_kind].get(entity, "")
            record = {
                "id": None,
                "sourceTable": "source_revision_expirations",
                "kind": record_kind,
                "table": ("appearance_revisions" if record_kind == "appearance"
                          else "team_game_revisions"),
                "entityKey": list(entity),
                "entityLabel": _entity_label(entity),
                "versionKey": known_from,
                "validUntil": known_until,
                "eventDate": day,
                "firstKnownFrom": first_known,
                "bodySha256": digest,
                "bodyBytes": 0,
                "source": source,
                "reason": reason,
                "runId": None,
                "expiredAt": pruned_at,
                "detail": _parse_detail(detail),
            }
            add(record)
    records.sort(key=lambda item: (
        utc_order.parse_instant(item.get("expiredAt"))
        or datetime.min.replace(tzinfo=timezone.utc),
        str(item.get("expiredAt") or ""), item["kind"],
        item["entityLabel"], str(item.get("versionKey") or "")))
    return records


def has_expiry_audit(db):
    """True when either generic or A13a expiry audit storage exists."""
    return (_table_exists(db, "compact_input_expirations")
            or _table_exists(db, "source_revision_expirations"))


# ---------------------------------------------------------------------------
# Surviving intervals and as-of evidence checks

def _interval_for_revision_row(desc, row):
    vf_status, vf_dt, _ = _version_info(row.get(desc.get("versionColumn")))
    vu_status, vu_dt, _ = _version_info(row.get(desc.get("validUntilColumn")))
    if vf_status == "invalid":
        return None
    return (vf_dt if vf_status == "valid" else None,
            vu_dt if vu_status == "valid" else None)


def _intervals_for_rows(desc, rows):
    intervals = []
    strategy = desc.get("strategy")
    version_column = desc.get("versionColumn")
    date_column = desc.get("dateColumn")
    if strategy in ("revisions", "single", "immutable", "derived"):
        for row in rows:
            entity = _normalize_entity(desc, row)
            if strategy == "revisions":
                parsed = _interval_for_revision_row(desc, row)
                if parsed is None:
                    continue
                vf_dt, vu_dt = parsed
            elif version_column:
                vf_status, vf_dt, _ = _version_info(row.get(version_column))
                if vf_status == "invalid":
                    continue
                vf_dt = vf_dt if vf_status == "valid" else None
                vu_dt = None
            else:
                vf_dt, vu_dt = None, None
            intervals.append({
                "entity": entity, "row": row,
                "validFrom": vf_dt, "validUntil": vu_dt,
                "versionText": (_canonical_ts_text(row.get(version_column))
                                if version_column else None),
                "eventDate": (_date_only(row.get(date_column))
                              if date_column and row.get(date_column) not in (None, "")
                              else None),
            })
        return intervals
    if strategy != "versioned":
        return intervals
    groups = {}
    for row in rows:
        groups.setdefault(_normalize_entity(desc, row), []).append(row)
    for entity, group in groups.items():
        parsed = []
        for row in group:
            status, dt, _text = _version_info(row.get(version_column))
            if status == "invalid":
                continue
            version_value = dt if status == "valid" else None
            sort_dt = version_value or datetime.min.replace(tzinfo=timezone.utc)
            pk_rank = "|".join(str(row.get(name, ""))
                               for name in (desc.get("pkColumns") or ()))
            parsed.append((sort_dt, version_value, pk_rank, row))
        parsed.sort(key=lambda item: (item[0], item[2]))
        for index, item in enumerate(parsed):
            sort_dt, version_value, _rank, row = item
            next_dt = parsed[index + 1][0] if index + 1 < len(parsed) else None
            if next_dt is not None and next_dt == sort_dt and version_value is not None:
                valid_until = sort_dt
            else:
                valid_until = next_dt
            intervals.append({
                "entity": entity, "row": row,
                "validFrom": version_value, "validUntil": valid_until,
                "versionText": (version_value.isoformat()
                                if version_value is not None else ""),
                "eventDate": (_date_only(row.get(date_column))
                              if date_column and row.get(date_column) not in (None, "")
                              else None),
            })
    return intervals


def _interval_active_at(valid_from, valid_until, as_of_dt):
    if valid_from is not None and valid_from > as_of_dt:
        return False
    if valid_until is not None and valid_until <= as_of_dt:
        return False
    return True


def _table_rows_without_body(db, desc):
    if not desc.get("available"):
        return []
    try:
        return _select_rows(db, desc, with_body=False)
    except sqlite3.Error:
        return []


def _active_entities_at(desc, rows, as_of_dt, extra_intervals=()):
    active = set()
    for interval in list(_intervals_for_rows(desc, rows)) + list(extra_intervals):
        if _interval_active_at(interval["validFrom"], interval["validUntil"],
                               as_of_dt):
            active.add(interval["entity"])
    return active


def _team_current_intervals(db):
    """Current team_games rows as validity intervals for as-of coverage."""
    if not _table_exists(db, "team_games"):
        return []
    availability = {}
    if _table_exists(db, "team_game_availability"):
        try:
            for game, team, known in db.execute(
                    "SELECT game,team,known_from FROM team_game_availability"):
                availability[(str(game), str(team))] = known or ""
        except sqlite3.Error:
            pass
    try:
        from . import revision_store
        unpack = revision_store.unpack
    except Exception:
        unpack = None
    intervals = []
    try:
        rows = list(db.execute("SELECT game,team,body FROM team_games"))
    except sqlite3.Error:
        return []
    for game, team, body in rows:
        key = (str(game), str(team))
        known = availability.get(key, "")
        status, dt, _text = _version_info(known)
        event_date = None
        if unpack is not None:
            try:
                payload = unpack(body)
                if isinstance(payload, dict):
                    event_date = _date_only(payload.get("date"))
            except Exception:
                pass
        intervals.append({
            "entity": key, "row": {},
            "validFrom": dt if status == "valid" else None,
            "validUntil": None, "versionText": "",
            "eventDate": event_date,
        })
    return intervals


def _first_known_map_for_desc(db, desc, rows, exp_records):
    first = _first_known_map(desc, rows)
    for record in exp_records:
        if record["kind"] != desc["kind"]:
            continue
        entity = tuple(record["entityKey"])
        value = record.get("firstKnownFrom")
        if value is None:
            value = record.get("versionKey") or ""
        current = first.get(entity, "__unset__")
        if current == "__unset__":
            first[entity] = value
        else:
            first[entity] = _merge_first_known(current, value)
    for entity, value in _read_coverage_map(db, desc).items():
        current = first.get(entity, "__unset__")
        if current == "__unset__":
            first[entity] = value
        else:
            first[entity] = _merge_first_known(current, value)
    return first


def _first_known_summary(first_map):
    values = [value for value in first_map.values() if value is not None]
    valid = []
    blanks = 0
    invalid = 0
    for value in values:
        if value == "":
            blanks += 1
        else:
            parsed = _parse_ts(value)
            if parsed is None:
                invalid += 1
            else:
                valid.append(parsed.isoformat())
    return {
        "count": len(first_map),
        "blankCount": blanks,
        "invalidCount": invalid,
        "earliest": min(valid) if valid else None,
        "latest": max(valid) if valid else None,
    }


def _format_first_known(first_map, *, include_full=False, full_limit=500):
    summary = _first_known_summary(first_map)
    labels = {_entity_label(entity): value for entity, value in first_map.items()}
    output = {**summary, "truncated": False}
    if include_full or len(labels) <= full_limit:
        output["indicators"] = labels
    else:
        output["truncated"] = True
        output["sample"] = dict(sorted(labels.items())[:10])
    return output, labels


def expired_evidence_at(db, as_of, *, bound_date=None, kinds=None,
                        exclude_kinds=()):
    """Return compact-input evidence lost at ``as_of`` time.

    A recorded expiry is reported as lost evidence only when the expired
    version's validity interval covers ``as_of``, its event date (for
    date-bound readers) is inside the requested bound, and no surviving
    version of the same entity is available at ``as_of``.  Readers therefore do
    not claim point-in-time fidelity when required historical evidence has
    expired while still reporting retained first-known indicators.
    """
    as_of_dt = _parse_ts(as_of)
    if as_of_dt is None:
        raise ValueError("as_of needs an explicit timezone")
    bound_text = str(bound_date)[:10] if bound_date is not None else None
    descriptors = input_kinds(db)
    by_kind = {desc["kind"]: desc for desc in descriptors}
    records = _expiration_records(db)
    exclude = {str(kind) for kind in (exclude_kinds or ())}
    lost = []
    grouped = {}
    rows_cache = {}
    active_cache = {}
    for record in records:
        record_kind = record["kind"]
        desc = by_kind.get(record_kind)
        if desc is None:
            matching = [candidate for candidate in descriptors
                        if candidate.get("baseKind") == record_kind]
            desc = matching[0] if matching else None
        if desc is None:
            if kinds is not None and not any(
                    _kind_matches_loose(record_kind, requested)
                    for requested in ([kinds] if isinstance(kinds, str) else kinds)):
                continue
            if record_kind in exclude:
                continue
        else:
            if kinds is not None:
                requested = [kinds] if isinstance(kinds, str) else list(kinds)
                if not any(_kind_matches(desc, item) or
                           _kind_matches_loose(record_kind, item)
                           for item in requested):
                    continue
            if desc.get("kind") in exclude or desc.get("baseKind") in exclude:
                continue
            if not desc.get("expirable"):
                continue
        entity = tuple(record["entityKey"])
        version_key = record.get("versionKey")
        start_dt = None
        if version_key not in (None, ""):
            start_dt = _parse_ts(version_key)
        until_dt = _parse_ts(record.get("validUntil"))
        if not _interval_active_at(start_dt, until_dt, as_of_dt):
            continue
        event_date = (_date_only(record.get("eventDate"))
                      if record.get("eventDate") else None)
        if (bound_text and desc is not None and desc.get("dateAware")
                and event_date and event_date >= bound_text):
            continue
        if (desc is not None and desc.get("available")
                and desc.get("strategy") != "versioned"):
            # For explicit-interval revisions a surviving active interval means
            # the evidence is still present.  Versioned tables without stored
            # validity ends derive intervals from surviving rows, so an older
            # row's interval stretches across a deleted middle version; that
            # stale fallback must not hide the expired evidence.
            if desc["kind"] not in active_cache:
                rows_cache[desc["kind"]] = _table_rows_without_body(db, desc)
                extra = (_team_current_intervals(db)
                         if desc.get("baseKind") == "team_game" else ())
                active_cache[desc["kind"]] = _active_entities_at(
                    desc, rows_cache[desc["kind"]], as_of_dt, extra)
            if entity in active_cache[desc["kind"]]:
                continue
        kind_name = desc["kind"] if desc is not None else record["kind"]
        base_kind = desc.get("baseKind") if desc is not None else record["kind"]
        label = str(base_kind).upper() + "_HISTORICAL_REVISION_EXPIRED"
        entry = {
            "kind": kind_name, "baseKind": base_kind,
            "table": desc["table"] if desc is not None else record.get("table"),
            "entityKey": list(entity),
            "entityLabel": _entity_label(entity),
            "eventDate": event_date,
            "versionKey": version_key,
            "validUntil": record.get("validUntil"),
            "firstKnownFrom": record.get("firstKnownFrom"),
            "bodySha256": record.get("bodySha256"),
            "bodyBytes": record.get("bodyBytes", 0),
            "reason": record.get("reason"),
            "expiredAt": record.get("expiredAt"),
            "auditSource": record.get("sourceTable"),
            "status": "expired",
            "label": label,
        }
        lost.append(entry)
        grouped.setdefault(kind_name, []).append(entry)
    lost.sort(key=lambda item: (
        str(item.get("eventDate") or ""), item["kind"],
        item["entityLabel"], str(item.get("versionKey") or "")))
    approximations = sorted({entry["label"] for entry in lost})
    by_kind_report = {}
    for kind_name, entries in sorted(grouped.items()):
        base_kind = entries[0]["baseKind"]
        label = str(base_kind).upper() + "_HISTORICAL_REVISION_EXPIRED"
        by_kind_report[kind_name] = {
            "kind": kind_name,
            "baseKind": base_kind,
            "table": entries[0]["table"],
            "expired": True,
            "expiredCount": len(entries),
            "expiredEvidenceCount": len(entries),
            "strictPointInTime": False,
            "expiredEvidence": entries,
            "approximationLabel": label,
            "firstKnownIndicators": {
                entry["entityLabel"]: entry.get("firstKnownFrom")
                for entry in entries},
        }
    return {
        "asOf": as_of_dt.isoformat(),
        "boundDate": bound_text,
        "expired": bool(lost),
        "expiredCount": len(lost),
        "expiredEvidenceCount": len(lost),
        "expiredEvidence": lost,
        "strictPointInTime": not bool(lost),
        "kinds": by_kind_report,
        "approximations": approximations,
        "firstKnownIndicators": {
            entry["kind"] + ":" + entry["entityLabel"]: entry.get("firstKnownFrom")
            for entry in lost},
        "note": ("expired historic compact input versions are reported "
                 "explicitly; replays do not claim point-in-time fidelity when "
                 "a required revision is no longer retained"),
    }


def first_known_indicators(db, kind=None):
    """Return full first-known indicator maps per kind (entity label -> value)."""
    descriptors = _select_descriptors(db, kind)
    records = _expiration_records(db)
    output = {}
    for desc in descriptors:
        kind_name = desc["kind"]
        if not desc.get("available"):
            output[kind_name] = {}
            continue
        rows = _table_rows_without_body(db, desc)
        kind_records = [record for record in records
                        if record["kind"] == kind_name]
        first_map = _first_known_map_for_desc(db, desc, rows, kind_records)
        output[kind_name] = {
            _entity_label(entity): value for entity, value in first_map.items()}
    if kind is not None:
        selected = _select_descriptors(db, kind)
        if len(selected) == 1:
            return output.get(selected[0]["kind"], {})
    return output


# ---------------------------------------------------------------------------
# Compact-input coverage

def _simple_table_stats(db, desc):
    table = desc["table"]
    empty = {"rows": 0, "bodyBytes": 0, "blankVersionRows": 0,
             "invalidVersionRows": 0, "minVersion": None,
             "maxVersion": None, "minDate": None, "maxDate": None}
    if not desc.get("available"):
        return empty
    body_column = desc.get("bodyColumn")
    version_column = desc.get("versionColumn")
    date_column = desc.get("dateColumn")
    items = ["COUNT(*)"]
    items.append(f"COALESCE(SUM(LENGTH({_q(body_column)})),0)" if body_column
                 else "0")
    if date_column:
        items.append(f"MIN(NULLIF(TRIM(COALESCE({_q(date_column)},'')),''))")
        items.append(f"MAX(NULLIF(TRIM(COALESCE({_q(date_column)},'')),''))")
    else:
        items.extend(["NULL", "NULL"])
    try:
        row = db.execute(
            f"SELECT {', '.join(items)} FROM {_q(table)}").fetchone()
    except sqlite3.Error:
        return empty
    blank_versions = 0
    invalid_versions = 0
    valid_instants = []
    if version_column:
        try:
            version_rows = db.execute(
                f"SELECT {_q(version_column)} FROM {_q(table)}").fetchall()
        except sqlite3.Error:
            version_rows = []
        for (raw_version,) in version_rows:
            status, parsed, _text = _version_info(raw_version)
            if status == "blank":
                blank_versions += 1
            elif status == "invalid":
                invalid_versions += 1
            elif parsed is not None:
                valid_instants.append(parsed)
    return {
        "rows": int(row[0] or 0),
        "bodyBytes": int(row[1] or 0),
        "blankVersionRows": blank_versions,
        "invalidVersionRows": invalid_versions,
        "minVersion": (min(valid_instants).isoformat()
                       if valid_instants else None),
        "maxVersion": (max(valid_instants).isoformat()
                       if valid_instants else None),
        "minDate": row[2],
        "maxDate": row[3],
    }


def _as_of_kind_status(db, desc, as_of_dt, cutoff_date, exp_records,
                       include_first_known=False):
    kind_name = desc["kind"]
    rows = _table_rows_without_body(db, desc) if desc.get("available") else []
    intervals = _intervals_for_rows(desc, rows)
    if desc.get("baseKind") == "team_game":
        intervals.extend(_team_current_intervals(db))
    cutoff_text = (str(cutoff_date)[:10] if cutoff_date is not None else None)
    available_count = 0
    active_entities = set()
    for interval in intervals:
        if (cutoff_text and interval.get("eventDate")
                and interval["eventDate"] > cutoff_text):
            continue
        if _interval_active_at(interval["validFrom"], interval["validUntil"],
                               as_of_dt):
            available_count += 1
            active_entities.add(interval["entity"])
    first_map = _first_known_map_for_desc(db, desc, rows, exp_records)
    lost = []
    if desc.get("expirable"):
        for record in exp_records:
            if record["kind"] != kind_name:
                continue
            entity = tuple(record["entityKey"])
            version_key = record.get("versionKey")
            start_dt = (_parse_ts(version_key)
                        if version_key not in (None, "") else None)
            until_dt = _parse_ts(record.get("validUntil"))
            if not _interval_active_at(start_dt, until_dt, as_of_dt):
                continue
            if entity in active_entities and desc.get("strategy") != "versioned":
                continue
            event_date = (_date_only(record.get("eventDate"))
                          if record.get("eventDate") else None)
            if cutoff_text and event_date and event_date > cutoff_text:
                continue
            first_known = record.get("firstKnownFrom")
            if first_known is None:
                first_known = first_map.get(entity)
            lost.append({
                "kind": kind_name,
                "entityKey": list(entity),
                "entityLabel": _entity_label(entity),
                "eventDate": event_date,
                "versionKey": version_key,
                "validUntil": record.get("validUntil"),
                "firstKnownFrom": first_known,
                "bodySha256": record.get("bodySha256"),
                "bodyBytes": record.get("bodyBytes", 0),
                "reason": record.get("reason"),
                "expiredAt": record.get("expiredAt"),
                "status": "expired",
            })
    lost.sort(key=lambda item: (
        str(item.get("eventDate") or ""), item["entityLabel"],
        str(item.get("versionKey") or "")))
    first_output, _labels = _format_first_known(
        first_map, include_full=include_first_known)
    future_unknown = 0
    for entity, first_value in first_map.items():
        if entity in active_entities:
            continue
        parsed = (_parse_ts(first_value)
                  if first_value not in (None, "") else None)
        if parsed is not None and parsed > as_of_dt:
            future_unknown += 1
    status = {
        "asOf": as_of_dt.isoformat(),
        "availableRows": available_count,
        "futureUnknown": future_unknown,
        "future_unknown": future_unknown,
        "expired": bool(lost),
        "expiredCount": len(lost),
        "expiredEvidenceCount": len(lost),
        "strictPointInTime": not bool(lost),
        "missingEvidence": lost,
        "expiredEvidence": lost,
        "firstKnown": first_output,
    }
    if "indicators" in first_output:
        status["firstKnownIndicators"] = first_output["indicators"]
    return status


def _kind_coverage_entry(db, desc, exp_records, *, as_of_dt=None,
                         cutoff_date=None, include_first_known=False):
    kind_name = desc["kind"]
    stats = _simple_table_stats(db, desc)
    kind_records = [record for record in exp_records
                    if record["kind"] == kind_name]
    expired_bytes = sum(int(record.get("bodyBytes") or 0)
                        for record in kind_records)
    entry = {
        "kind": kind_name,
        "baseKind": desc.get("baseKind"),
        "table": desc["table"],
        "family": desc.get("family"),
        "strategy": desc.get("strategy"),
        "expirable": bool(desc.get("expirable")),
        "available": bool(desc.get("available")),
        "registrySource": desc.get("registrySource"),
        "rows": stats["rows"],
        "bodyBytes": stats["bodyBytes"],
        "blankVersionRows": stats["blankVersionRows"],
        "invalidVersionRows": stats.get("invalidVersionRows", 0),
        "earliestVersion": stats["minVersion"],
        "latestVersion": stats["maxVersion"],
        "earliestEventDate": stats["minDate"],
        "latestEventDate": stats["maxDate"],
        "expiredAuditRows": len(kind_records),
        "expiredBodyBytes": expired_bytes,
        "expiredAuditFirstAt": min(
            (record["expiredAt"] for record in kind_records
             if record.get("expiredAt")), default=None),
        "expiredAuditLastAt": max(
            (record["expiredAt"] for record in kind_records
             if record.get("expiredAt")), default=None),
        "losslessHistoricalCoverage": (
            bool(desc.get("available")) and
            desc.get("strategy") in ("revisions", "versioned", "immutable")),
    }
    if desc.get("note"):
        entry["note"] = desc["note"]
    if not desc.get("available"):
        entry.update({
            "expired": bool(kind_records),
            "expiredCount": 0,
            "strictPointInTime": None,
            "status": "table_unavailable",
        })
        if as_of_dt is not None:
            entry.update({
                "strictPointInTime": True,
                "missingEvidence": [],
                "expiredEvidence": [],
            })
        return entry
    if as_of_dt is not None:
        if kind_name == "appearance":
            try:
                from . import revision_store
                coverage = revision_store.appearance_coverage_at(
                    db, as_of_dt.isoformat(), cutoff_date=cutoff_date)
                if _table_exists(db, "appearance_coverage"):
                    first_map = {
                        (str(game), str(player)): first or ""
                        for game, player, first in db.execute(
                            "SELECT game,player,first_known_from FROM appearance_coverage")}
                else:
                    first_map = _first_known_map_for_desc(
                        db, desc, _table_rows_without_body(db, desc), kind_records)
                first_output, _labels = _format_first_known(
                    first_map, include_full=include_first_known)
                lost = coverage.get("missingEvidence") or []
                status = {
                    "asOf": coverage["asOf"],
                    "availableRows": coverage.get("available", 0),
                    "futureUnknown": coverage.get("futureUnknown", 0),
                    "future_unknown": coverage.get("future_unknown", 0),
                    "expired": bool(coverage.get("expired")),
                    "expiredCount": coverage.get("expiredCount", 0),
                    "expiredEvidenceCount": coverage.get("expiredCount", 0),
                    "strictPointInTime": coverage.get("strictPointInTime", True),
                    "missingEvidence": lost,
                    "expiredEvidence": lost,
                    "firstKnown": first_output,
                }
                if "indicators" in first_output:
                    status["firstKnownIndicators"] = first_output["indicators"]
                entry.update(status)
            except Exception as error:
                entry.update(_as_of_kind_status(
                    db, desc, as_of_dt, cutoff_date, kind_records,
                    include_first_known=include_first_known))
                entry["coverageWarning"] = str(error)
        else:
            entry.update(_as_of_kind_status(
                db, desc, as_of_dt, cutoff_date, kind_records,
                include_first_known=include_first_known))
    else:
        rows = _table_rows_without_body(db, desc)
        first_map = _first_known_map_for_desc(db, desc, rows, kind_records)
        first_output, _labels = _format_first_known(
            first_map, include_full=include_first_known)
        entry.update({
            "expired": bool(kind_records),
            "expiredCount": len(kind_records),
            "expiredEvidenceCount": len(kind_records),
            "strictPointInTime": not bool(kind_records),
            "firstKnown": first_output,
        })
        if "indicators" in first_output:
            entry["firstKnownIndicators"] = first_output["indicators"]
    return entry


def compact_input_coverage(db, *, as_of=None, kind=None, cutoff_date=None,
                           include_first_known=False, include_pins=True,
                           now=None):
    """Report retained compact-input coverage, expiry and first-known state."""
    now_dt = _now(now)
    as_of_dt = _parse_ts(as_of) if as_of is not None else None
    if as_of is not None and as_of_dt is None:
        raise ValueError("as_of needs an explicit timezone")
    descriptors = _select_descriptors(db, kind)
    records = _expiration_records(db)
    entries = {}
    for desc in descriptors:
        entries[desc["kind"]] = _kind_coverage_entry(
            db, desc, records, as_of_dt=as_of_dt,
            cutoff_date=cutoff_date, include_first_known=include_first_known)
    totals = {
        "kinds": len(entries),
        "rows": sum(entry.get("rows", 0) for entry in entries.values()),
        "bodyBytes": sum(entry.get("bodyBytes", 0) for entry in entries.values()),
        "expiredAuditRows": sum(entry.get("expiredAuditRows", 0)
                                for entry in entries.values()),
        "expiredBodyBytes": sum(entry.get("expiredBodyBytes", 0)
                                for entry in entries.values()),
        "expiredCount": sum(entry.get("expiredCount", 0)
                            for entry in entries.values()),
    }
    if as_of_dt is not None:
        expired_kinds = sorted(name for name, entry in entries.items()
                               if entry.get("expired"))
    else:
        expired_kinds = sorted(name for name, entry in entries.items()
                               if entry.get("expiredAuditRows"))
    strict = all(entry.get("strictPointInTime") is not False
                 for entry in entries.values())
    output = {
        "contractVersion": CONTRACT_VERSION,
        "inputRetentionVersion": INPUT_RETENTION_VERSION,
        "generatedAt": now_dt.isoformat(),
        "asOf": as_of_dt.isoformat() if as_of_dt is not None else None,
        "cutoffDate": str(cutoff_date)[:10] if cutoff_date is not None else None,
        "database": {
            "file": _database_file(db),
            "bytes": _database_bytes(db),
        },
        "kinds": entries,
        "totals": totals,
        "expired": bool(expired_kinds),
        "expiredKinds": expired_kinds,
        "expiredCount": totals["expiredCount"],
        "strictPointInTime": strict,
        "registry": registry_contract(),
    }
    output["warnings"] = []
    if include_pins:
        pins = collect_protection_pins(db)
        output["pins"] = pins["summary"]
        output["protectionLimits"] = list(pins.get("limits") or ())
        output["warnings"] = list(pins.get("warnings") or ())
    return output


def input_retention_status(db, **kwargs):
    return compact_input_coverage(db, **kwargs)


# ---------------------------------------------------------------------------
# Persistent protection pins

def _pin_record(pin_id, kind, entity_key, version_key, as_of, date_bound,
                reason, source, created_at):
    return {
        "pinId": pin_id, "kind": kind, "entityKey": entity_key,
        "versionKey": version_key, "asOf": as_of, "dateBound": date_bound,
        "reason": reason, "source": source, "createdAt": created_at,
    }


def add_protection_pin(db, *, kind=None, entity_key=None, version_key=None,
                       as_of=None, date_bound=None, reason="explicit_pin",
                       source="api", pin_id=None, now=None):
    """Persist an explicit protection pin (exact revision or as-of origin)."""
    migrate(db)
    now_dt = _now(now)
    if as_of is not None:
        parsed = _parse_ts(as_of)
        if parsed is None:
            raise ValueError("as_of pin needs an explicit timezone")
        if date_bound is None:
            date_bound = _next_day(parsed.date().isoformat())
        if version_key is not None:
            raise ValueError("an as-of pin cannot also specify version_key")
        as_of_text = parsed.isoformat()
        version_text = None
    else:
        if version_key is None:
            raise ValueError("pin requires as_of or version_key")
        as_of_text = None
        version_text = str(version_key)
    entity_value = None
    if entity_key is not None:
        if isinstance(entity_key, str):
            try:
                parsed_entity = json.loads(entity_key)
                if not isinstance(parsed_entity, list):
                    parsed_entity = [entity_key]
            except ValueError:
                parsed_entity = [entity_key]
            entity_value = [str(value) for value in parsed_entity]
        else:
            entity_value = [str(value) for value in entity_key]
    material = _json_text([kind, entity_value, version_text, as_of_text,
                           date_bound, reason, source])
    identifier = str(pin_id) if pin_id else "pin-" + hashlib.sha256(
        material.encode()).hexdigest()[:24]
    existing = db.execute(
        "SELECT * FROM compact_input_pins WHERE pin_id=?", (identifier,)).fetchone()
    if existing is not None:
        return _pin_record(existing[0], existing[1], existing[2], existing[3],
                           existing[4], existing[5], existing[6], existing[7],
                           existing[8])
    created = now_dt.isoformat()
    db.execute(
        """INSERT INTO compact_input_pins
           (pin_id,kind,entity_key,version_key,as_of,date_bound,reason,source,
            created_at) VALUES (?,?,?,?,?,?,?,?,?)""",
        (identifier, kind, json.dumps(entity_value) if entity_value is not None
         else None, version_text, as_of_text, date_bound, str(reason),
         str(source), created))
    return _pin_record(identifier, kind, entity_value, version_text, as_of_text,
                       date_bound, str(reason), str(source), created)


def remove_protection_pin(db, pin_id):
    if not _table_exists(db, "compact_input_pins"):
        return False
    cursor = db.execute("DELETE FROM compact_input_pins WHERE pin_id=?",
                        (str(pin_id),))
    return cursor.rowcount > 0


def list_protection_pins(db):
    if not _table_exists(db, "compact_input_pins"):
        return []
    rows = list(db.execute(
        """SELECT pin_id,kind,entity_key,version_key,as_of,date_bound,reason,
                  source,created_at FROM compact_input_pins ORDER BY pin_id"""))
    output = []
    for row in rows:
        entity_value = None
        if row[2] is not None:
            try:
                entity_value = json.loads(row[2])
            except ValueError:
                entity_value = row[2]
        output.append(_pin_record(row[0], row[1], entity_value, row[3], row[4],
                                  row[5], row[6], row[7], row[8]))
    return output


# ---------------------------------------------------------------------------
# Opt-in compact-input expiry

def _audit_detail_text(desc, candidate, entity, digest):
    return _json_text({
        "contractVersion": CONTRACT_VERSION,
        "table": desc["table"],
        "kind": desc["kind"],
        "baseKind": desc.get("baseKind"),
        "strategy": desc.get("strategy"),
        "entityColumns": list(desc.get("entityColumns") or ()),
        "pkColumns": list(desc.get("pkColumns") or ()),
        "entityKey": list(entity),
        "versionKey": candidate.get("versionText"),
        "eventDate": candidate.get("eventDate"),
        "validFrom": (candidate["validFrom"].isoformat()
                      if candidate.get("validFrom") is not None else None),
        "validUntil": candidate.get("validUntilText"),
        "firstKnownFrom": candidate.get("firstKnownFrom"),
        "bodySha256": digest,
        "bodyBytes": candidate.get("bodyBytes", 0),
    })


def _candidate_audit_entry(db, desc, candidate, pin, *, include_digest=True):
    row = candidate["row"]
    entity = candidate["entity"]
    digest = None
    body_bytes = int(row.get("__body_bytes__") or 0)
    if include_digest:
        digest = _source_meta_digest(db, desc, candidate)
        if digest is None:
            body = _fetch_body(db, desc, row)
            if body is not None:
                digest = _body_digest(body)
                if isinstance(body, (bytes, bytearray, memoryview)):
                    body_bytes = len(bytes(body))
    return {
        "kind": desc["kind"],
        "table": desc["table"],
        "entityKey": list(entity),
        "entityLabel": _entity_label(entity),
        "versionKey": candidate.get("versionText"),
        "validUntil": candidate.get("validUntilText"),
        "eventDate": candidate.get("eventDate"),
        "firstKnownFrom": candidate.get("firstKnownFrom"),
        "bodySha256": digest,
        "bodyBytes": body_bytes,
        "validFrom": (candidate["validFrom"].isoformat()
                      if candidate.get("validFrom") is not None else None),
        "protectedBy": (pin["source"] if pin is not None else None),
        "protectedReason": (pin["reason"] if pin is not None else None),
    }


def _compact_source_revision_reason():
    return "opt_in_compact_input_retention"


def _preview(entries, limit=50):
    return entries[:limit] if limit is not None else list(entries)


def expire_compact_inputs(db, *, retention_days=None, now=None, dry_run=False,
                          kinds=None, extra_manifests=(), extra_pins=(),
                          include_grid_fallback=True):
    """Opt-in expiry of historical compact inputs with protection audit.

    Normal refresh never calls this function and expiry is off by default.
    ``dry_run=True`` is strictly read-only (no migration, no audit/delete).
    Applied runs write an ``input_retention_runs`` row and one
    ``compact_input_expirations`` audit row per deleted version (plus the
    A13a ``source_revision_expirations`` audit for appearance/team revisions)
    in the caller's transaction before deleting any row.  Only versions whose
    validity ended at or before ``now - retention_days`` and which are not
    needed by any protection pin are eligible.
    """
    days = resolve_retention_days(retention_days)
    if days is None:
        raise ValueError(
            "input_retention_days is required for compact-input expiry; "
            "pruning is off by default (pass a value or set "
            f"{ENV_COMPACT_RETENTION_DAYS})")
    now_dt = _now(now)
    cutoff = now_dt - timedelta(days=days)
    stamp = now_dt.isoformat()
    descriptors = _select_descriptors(db, kinds)
    existing_records = _expiration_records(db)
    pins = collect_protection_pins(
        db, extra_manifests=extra_manifests, extra_pins=extra_pins,
        include_grid_fallback=include_grid_fallback)
    db_bytes_before = _database_bytes(db)
    run_id = None
    if not dry_run:
        migrate(db)
        try:
            from . import revision_store
            revision_store.ensure_schema(db)
        except Exception:
            pass
        run_id = "ret-" + uuid.uuid4().hex[:16]
        db.execute("SAVEPOINT a13c_input_retention")
        db.execute(
            """INSERT INTO input_retention_runs
               (run_id,started_at,completed_at,mode,retention_days,cutoff,
                scope_json,summary_json) VALUES (?,?,?,?,?,?,?,?)""",
            (run_id, stamp, None, "apply", days, cutoff.isoformat(),
             _json_text({"kinds": [desc["kind"] for desc in descriptors]}),
             None))
    kind_reports = {}
    total_candidate_rows = 0
    total_candidate_bytes = 0
    total_expired_rows = 0
    total_expired_bytes = 0
    total_protected_rows = 0
    total_body_bytes_before = 0
    total_body_bytes_after = 0
    audit_rows_written = 0
    source_revision_audit_written = 0
    warnings = list(pins.get("warnings") or [])
    try:
        for desc in descriptors:
            kind_name = desc["kind"]
            base_kind = desc.get("baseKind")
            report = {
                "kind": kind_name,
                "baseKind": base_kind,
                "table": desc["table"],
                "family": desc.get("family"),
                "strategy": desc.get("strategy"),
                "available": bool(desc.get("available")),
                "expirable": bool(desc.get("expirable")),
                "totalRows": _table_count(db, desc["table"]),
                "bodyBytes": _table_bytes(db, desc["table"],
                                          desc.get("bodyColumn") or "body"),
                "warnings": [],
                "expiredAuditRowsBefore": sum(
                    1 for record in existing_records
                    if record["kind"] == kind_name),
            }
            total_body_bytes_before += int(report["bodyBytes"] or 0)
            if not desc.get("available"):
                report.update({
                    "skippedReason": "table_unavailable",
                    "candidateRows": 0, "candidateBytes": 0,
                    "protectedRows": 0, "expiredRows": 0,
                    "expiredBytes": 0, "wouldExpireRows": 0,
                    "bodyBytesAfter": 0,
                })
                kind_reports[kind_name] = report
                continue
            if not desc.get("expirable"):
                report.update({
                    "skippedReason": "non_expirable",
                    "candidateRows": 0, "candidateBytes": 0,
                    "protectedRows": 0, "expiredRows": 0,
                    "expiredBytes": 0, "wouldExpireRows": 0,
                    "bodyBytesAfter": report["bodyBytes"],
                })
                if desc.get("note"):
                    report["note"] = desc["note"]
                kind_reports[kind_name] = report
                continue
            warning_start = len(warnings)
            candidates, _rows, _first_known = _expiry_candidates(
                db, desc, cutoff, warnings=warnings)
            report["warnings"] = list(warnings[warning_start:])
            eligible_pairs = []
            eligible = []
            protected = []
            protected_count = 0
            protected_reasons = {}
            for candidate in candidates:
                pin = _row_protection(desc, candidate["row"], candidate, pins)
                if pin is not None:
                    protected_count += 1
                    reason_key = f"{pin['reason']}@{pin['sourceGroup']}"
                    protected_reasons[reason_key] = protected_reasons.get(
                        reason_key, 0) + 1
                    if len(protected) < 10:
                        protected.append(_candidate_audit_entry(
                            db, desc, candidate, pin, include_digest=False))
                    continue
                entry_item = _candidate_audit_entry(
                    db, desc, candidate, None, include_digest=True)
                eligible_pairs.append((candidate, entry_item))
                eligible.append(entry_item)
            candidate_bytes = sum(item["bodyBytes"] for item in eligible)
            report.update({
                "candidateRows": len(eligible),
                "candidateBytes": candidate_bytes,
                "candidateProtectedRows": protected_count,
                "protectedRows": protected_count,
                "protectedReasons": dict(sorted(protected_reasons.items())),
                "protectedSample": _preview(protected, 10),
                "candidateSample": _preview(eligible, 10),
                "expiredRows": 0,
                "expiredBytes": 0,
                "wouldExpireRows": len(eligible),
                "wouldExpireBytes": candidate_bytes,
            })
            total_candidate_rows += len(eligible)
            total_candidate_bytes += candidate_bytes
            total_protected_rows += protected_count
            if not dry_run:
                expired_count = 0
                expired_bytes = 0
                expired_entries = []
                revision_payloads = []
                for candidate, entry in eligible_pairs:
                    detail_text = _audit_detail_text(
                        desc, candidate, candidate["entity"], entry["bodySha256"])
                    db.execute(
                        """INSERT INTO compact_input_expirations
                           (kind,table_name,entity_key,entity_label,version_key,
                            valid_until,event_date,first_known_from,body_sha256,
                            body_bytes,reason,run_id,expired_at,detail)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (kind_name, desc["table"],
                         json.dumps(list(candidate["entity"])),
                         entry["entityLabel"], entry["versionKey"],
                         entry["validUntil"], entry["eventDate"],
                         entry["firstKnownFrom"], entry["bodySha256"],
                         entry["bodyBytes"], _compact_source_revision_reason(),
                         run_id, stamp, detail_text))
                    audit_rows_written += 1
                    if base_kind in ("appearance", "team_game"):
                        subject_key = ("player" if base_kind == "appearance"
                                       else "team")
                        revision_payloads.append({
                            "game": candidate["entity"][0],
                            subject_key: candidate["entity"][1],
                            "date": candidate.get("eventDate"),
                            "known_from": candidate["row"].get(
                                desc.get("versionColumn")),
                            "known_until": candidate["row"].get(
                                desc.get("validUntilColumn")),
                            "body_sha256": entry["bodySha256"],
                            "detail": detail_text,
                        })
                    _delete_row(db, desc, candidate["row"])
                    expired_count += 1
                    expired_bytes += entry["bodyBytes"]
                    expired_entries.append(entry)
                if revision_payloads:
                    from . import revision_store
                    source_revision_audit_written += (
                        revision_store.record_expired_revisions(
                            db, base_kind, revision_payloads,
                            reason=_compact_source_revision_reason(),
                            pruned_at=stamp))
                report.update({
                    "expiredRows": expired_count,
                    "expiredBytes": expired_bytes,
                    "expiredSample": _preview(expired_entries, 10),
                    "totalRowsAfter": _table_count(db, desc["table"]),
                    "bodyBytesAfter": _table_bytes(
                        db, desc["table"], desc.get("bodyColumn") or "body"),
                })
                total_expired_rows += expired_count
                total_expired_bytes += expired_bytes
            else:
                report["bodyBytesAfter"] = report["bodyBytes"]
            kind_reports[kind_name] = report
        total_body_bytes_after = sum(
            int(entry.get("bodyBytesAfter") or 0)
            for entry in kind_reports.values())
        if not dry_run:
            summary = {
                "totals": {
                    "candidateRows": total_candidate_rows,
                    "candidateBytes": total_candidate_bytes,
                    "expiredRows": total_expired_rows,
                    "expiredBytes": total_expired_bytes,
                    "protectedRows": total_protected_rows,
                    "bodyBytesBefore": total_body_bytes_before,
                    "bodyBytesAfter": total_body_bytes_after,
                    "auditRowsWritten": audit_rows_written,
                    "sourceRevisionAuditRowsWritten":
                        source_revision_audit_written,
                },
                "kinds": {
                    name: {
                        "candidateRows": entry.get("candidateRows", 0),
                        "expiredRows": entry.get("expiredRows", 0),
                        "expiredBytes": entry.get("expiredBytes", 0),
                        "protectedRows": entry.get("protectedRows", 0),
                        "skippedReason": entry.get("skippedReason"),
                        "warnings": list(entry.get("warnings") or ()),
                    } for name, entry in kind_reports.items()},
                "pins": {
                    "asOfPins": pins["summary"]["asOfPins"],
                    "exactPins": pins["summary"]["exactPins"],
                    "memberVersionPins": pins["summary"].get(
                        "memberVersionPins", 0),
                    "protectionLimits": pins["summary"].get(
                        "protectionLimits", 0),
                    "pinsSha256": pins["summary"]["pinsSha256"],
                },
            }
            db.execute(
                """UPDATE input_retention_runs
                   SET completed_at=?, summary_json=? WHERE run_id=?""",
                (stamp, _json_text(summary), run_id))
            db.execute("RELEASE SAVEPOINT a13c_input_retention")
    except Exception:
        if not dry_run:
            db.execute("ROLLBACK TO SAVEPOINT a13c_input_retention")
            db.execute("RELEASE SAVEPOINT a13c_input_retention")
        raise
    db_bytes_after = None if dry_run else _database_bytes(db)
    output = {
        "contractVersion": CONTRACT_VERSION,
        "inputRetentionVersion": INPUT_RETENTION_VERSION,
        "dryRun": bool(dry_run),
        "applied": not dry_run,
        "retentionDays": days,
        "now": stamp,
        "cutoff": cutoff.isoformat(),
        "runId": run_id,
        "databaseBytesBefore": db_bytes_before,
        "databaseBytesAfter": db_bytes_after,
        "databaseBytesDelta": (None if db_bytes_after is None or
                               db_bytes_before is None
                               else db_bytes_after - db_bytes_before),
        "bodyBytesBefore": total_body_bytes_before,
        "bodyBytesAfter": (total_body_bytes_after if not dry_run
                           else total_body_bytes_before),
        "kinds": kind_reports,
        "candidateRows": total_candidate_rows,
        "candidateBytes": total_candidate_bytes,
        "protectedRows": total_protected_rows,
        "wouldExpireRows": total_candidate_rows,
        "wouldExpireBytes": total_candidate_bytes,
        "expiredRows": total_expired_rows,
        "expiredBytes": total_expired_bytes,
        "auditRowsWritten": audit_rows_written,
        "sourceRevisionAuditRowsWritten": source_revision_audit_written,
        "audit": {
            "table": "compact_input_expirations",
            "runTable": "input_retention_runs",
            "sourceRevisionTable": "source_revision_expirations",
            "runId": run_id,
            "genericAuditRowsWritten": audit_rows_written,
            "sourceRevisionAuditRowsWritten": source_revision_audit_written,
        },
        "pins": pins["summary"],
        "protectionLimits": list(pins.get("limits") or ()),
        "protectionLimitCount": len(pins.get("limits") or ()),
        "memberVersionPins": pins["summary"].get("memberVersionPins", 0),
        "warnings": warnings,
    }
    if dry_run:
        output["expiredRows"] = 0
        output["expiredBytes"] = 0
    return output


def expiry_audit_trail(db, *, kind=None, run_id=None, limit=None):
    """Return append-only compact input expiry audit rows (oldest first)."""
    records = _expiration_records(db, kind=kind)
    if run_id is not None:
        records = [record for record in records
                   if record.get("runId") == str(run_id)]
    if limit is not None:
        records = records[-int(limit):]
    return records


def retention_runs(db, limit=None):
    if not _table_exists(db, "input_retention_runs"):
        return []
    rows = list(db.execute(
        """SELECT run_id,started_at,completed_at,mode,retention_days,cutoff,
                  scope_json,summary_json
           FROM input_retention_runs ORDER BY started_at, run_id"""))
    output = []
    for row in rows:
        output.append({
            "runId": row[0], "startedAt": row[1], "completedAt": row[2],
            "mode": row[3], "retentionDays": row[4], "cutoff": row[5],
            "scope": _parse_detail(row[6]),
            "summary": _parse_detail(row[7]),
        })
    if limit is not None:
        output = output[-int(limit):]
    return output
