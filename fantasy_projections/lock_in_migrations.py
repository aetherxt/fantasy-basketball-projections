"""Idempotent schema migrations for the local Lock-In decision log.

The original task-4 tables remain unchanged so previously recorded decisions
and append-only results stay readable and immutable.  Corrective assignment
A18a adds two append-only evidence tables; B06 extends the imported-evidence
table with explicit verification contract/provenance columns.  C03 separates
structural export validation from independently verified capture provenance:
existing version-2 inline/retained-artifact records and independent decision
revisions without current capture proof are conservatively downgraded with the
exact legacy declaration/classification retained in an append-only audit table;
decision history is downgraded by appending a new revision rather than
rewriting the original classification.

All schema changes use ``IF NOT EXISTS``/PRAGMA-guarded ``ALTER TABLE`` so
calling :func:`migrate` repeatedly, or opening an existing database through
``service.connect()``, preserves every previously recorded decision, result and
evidence row.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

SCHEMA_VERSION = 4
CURRENT_EVIDENCE_RECORD_VERSION = "lock-in-evidence-record-3"
CURRENT_EVIDENCE_VERIFICATION_VERSION = "lock-in-evidence-verification-3"
CURRENT_DECISION_EVIDENCE_VERSION = "lock-in-decision-evidence-3"
LEGACY_RECORD_VERSION_2 = "lock-in-evidence-record-2"
LEGACY_VERIFICATION_VERSION_2 = "lock-in-evidence-verification-2"
LEGACY_DECISION_VERSION_2 = "lock-in-decision-evidence-2"
CAPTURE_MANIFEST_VERSION = "lock-in-capture-manifest-1"
VERIFIER_VERSION = "lock-in-source-verifier-1"
LEGACY_BLOCKER = "LEGACY_DECLARATION_ONLY_UNVERIFIED"
LEGACY_V2_INLINE_BLOCKER = "LEGACY_INLINE_EXPORT_UNVERIFIED"
LEGACY_V2_RETAINED_BLOCKER = "LEGACY_RETAINED_ARTIFACT_UNVERIFIED"
NO_PROOF_BLOCKER = "NO_INDEPENDENT_CAPTURE_PROOF"
INDEPENDENT_UNAVAILABLE = "INDEPENDENT_SOURCE_UNAVAILABLE"
MIGRATION_REASON = "pre_verification_contract_declaration_only"
MIGRATION_REASON_V2 = "v2_inline_or_retained_artifact_without_independent_capture_proof"
MIGRATION_REASON_DECISION = "linked_evidence_not_independently_verified_under_c03_contract"
MIGRATION_AUDIT_TABLE = "lock_in_evidence_migration_audit"
RESULT_SCHEMA_VERSION = 1
DECISION_TABLES = ("lock_in_decisions", "lock_in_decision_results")
EVIDENCE_TABLES = ("lock_in_decision_evidence", "lock_in_evidence_records",
                   MIGRATION_AUDIT_TABLE)
RESULT_AUDIT_TABLE = "lock_in_decision_result_audit"
RESULT_AUDIT_TABLES = (RESULT_AUDIT_TABLE,)
RESULT_COLUMNS = (
    "finalization_cutoff",
    "result_identity",
    "result_mode",
    "cutoff_source",
    "result_revision",
)
TABLES = DECISION_TABLES + EVIDENCE_TABLES + RESULT_AUDIT_TABLES

SCHEMA = """
CREATE TABLE IF NOT EXISTS lock_in_decisions (
  decision_id TEXT PRIMARY KEY,
  league_id TEXT NOT NULL,
  roster_id TEXT NOT NULL,
  player_id TEXT NOT NULL,
  week INTEGER NOT NULL,
  decision_at TEXT NOT NULL,
  deadline TEXT,
  score_to_beat REAL NOT NULL,
  game_ids TEXT NOT NULL,
  action TEXT NOT NULL,
  score_source TEXT NOT NULL,
  eligibility_source TEXT NOT NULL,
  forecast_issued_at TEXT NOT NULL,
  schedule_version TEXT,
  model_version TEXT,
  scoring_version TEXT NOT NULL,
  scoring_weights TEXT NOT NULL,
  comparison_scope TEXT NOT NULL,
  odds TEXT NOT NULL,
  game_inputs TEXT NOT NULL,
  recorded_at TEXT NOT NULL
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS lock_in_decisions_league_roster
  ON lock_in_decisions(league_id, roster_id, week, decision_at);
CREATE TABLE IF NOT EXISTS lock_in_decision_results (
  decision_id TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  grade_status TEXT NOT NULL,
  reason TEXT NOT NULL,
  payload TEXT NOT NULL,
  PRIMARY KEY(decision_id, recorded_at)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS lock_in_decision_evidence (
  decision_id TEXT NOT NULL,
  evidence_revision INTEGER NOT NULL,
  evidence_version TEXT NOT NULL,
  evidence_class TEXT NOT NULL,
  verification_status TEXT NOT NULL,
  authoritative_verified INTEGER NOT NULL,
  excluded_from_evidence INTEGER NOT NULL,
  group_key TEXT NOT NULL,
  selection_rule_version TEXT NOT NULL,
  canonical_identity TEXT NOT NULL,
  payload TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  PRIMARY KEY(decision_id, evidence_revision)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS lock_in_decision_evidence_group
  ON lock_in_decision_evidence(group_key, evidence_class);
CREATE INDEX IF NOT EXISTS lock_in_decision_evidence_class
  ON lock_in_decision_evidence(evidence_class);
CREATE TABLE IF NOT EXISTS lock_in_evidence_records (
  evidence_id TEXT PRIMARY KEY,
  source TEXT NOT NULL,
  source_evidence_id TEXT NOT NULL,
  observed_at TEXT NOT NULL,
  imported_at TEXT NOT NULL,
  evidence_type TEXT NOT NULL,
  payload_hash TEXT NOT NULL,
  verified INTEGER NOT NULL,
  payload TEXT NOT NULL,
  evidence_version TEXT NOT NULL DEFAULT 'lock-in-evidence-record-1',
  verification_contract_version TEXT,
  verification_status TEXT NOT NULL DEFAULT 'legacy_unverified',
  verification_method TEXT NOT NULL DEFAULT 'legacy_claim_only',
  source_identity TEXT NOT NULL DEFAULT '{}',
  artifact_digest TEXT,
  verification_blockers TEXT NOT NULL DEFAULT '[]',
  claimed_source_published_at TEXT,
  verified_source_published_at TEXT,
  verified_at TEXT,
  synthetic INTEGER NOT NULL DEFAULT 0,
  retention_expires_at TEXT,
  structural_status TEXT NOT NULL DEFAULT 'legacy_unvalidated',
  verification_result TEXT NOT NULL DEFAULT 'legacy_downgraded',
  capture_id TEXT,
  provider_published_at TEXT,
  actual_observed_at TEXT,
  fixture_only INTEGER NOT NULL DEFAULT 0,
  provider_proof TEXT NOT NULL DEFAULT 'null',
  capture_manifest TEXT NOT NULL DEFAULT 'null',
  verification_disposition TEXT NOT NULL DEFAULT '{}',
  UNIQUE(source, source_evidence_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS lock_in_evidence_records_observed
  ON lock_in_evidence_records(observed_at);
CREATE TABLE IF NOT EXISTS lock_in_evidence_migration_audit (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  object_type TEXT NOT NULL,
  object_id TEXT NOT NULL,
  object_revision INTEGER NOT NULL DEFAULT 0,
  previous_contract_version TEXT NOT NULL,
  previous_evidence_version TEXT,
  previous_verification_status TEXT,
  previous_verification_method TEXT,
  previous_verified INTEGER,
  previous_evidence_class TEXT,
  previous_authoritative_verified INTEGER,
  previous_payload TEXT NOT NULL,
  previous_payload_sha256 TEXT NOT NULL,
  previous_source_identity TEXT,
  previous_artifact_digest TEXT,
  previous_blockers TEXT,
  audit_detail TEXT NOT NULL,
  migrated_at TEXT NOT NULL,
  UNIQUE(object_type, object_id, object_revision, previous_contract_version)
);
CREATE INDEX IF NOT EXISTS lock_in_evidence_migration_audit_object
  ON lock_in_evidence_migration_audit(object_type, object_id);
"""

# Columns added in schema v3.  SQLite supports additive ALTER TABLE ADD COLUMN
# with defaults, preserving all existing rows.
_MIGRATION_COLUMNS = (
    ("evidence_version",
     "TEXT NOT NULL DEFAULT 'lock-in-evidence-record-1'"),
    ("verification_contract_version", "TEXT"),
    ("verification_status", "TEXT NOT NULL DEFAULT 'legacy_unverified'"),
    ("verification_method", "TEXT NOT NULL DEFAULT 'legacy_claim_only'"),
    ("source_identity", "TEXT NOT NULL DEFAULT '{}'"),
    ("artifact_digest", "TEXT"),
    ("verification_blockers", "TEXT NOT NULL DEFAULT '[]'"),
    ("claimed_source_published_at", "TEXT"),
    ("verified_source_published_at", "TEXT"),
    ("verified_at", "TEXT"),
    ("synthetic", "INTEGER NOT NULL DEFAULT 0"),
    ("retention_expires_at", "TEXT"),
    ("structural_status", "TEXT NOT NULL DEFAULT 'legacy_unvalidated'"),
    ("verification_result", "TEXT NOT NULL DEFAULT 'legacy_downgraded'"),
    ("capture_id", "TEXT"),
    ("provider_published_at", "TEXT"),
    ("actual_observed_at", "TEXT"),
    ("fixture_only", "INTEGER NOT NULL DEFAULT 0"),
    ("provider_proof", "TEXT NOT NULL DEFAULT 'null'"),
    ("capture_manifest", "TEXT NOT NULL DEFAULT 'null'"),
    ("verification_disposition", "TEXT NOT NULL DEFAULT '{}'"),
)

_SYNTHETIC_KEYS = frozenset({
    "synthetic", "syntheticonly", "notrealevidence", "syntheticrecordsonly",
    "fixture", "fixtureonly", "testonly",
})

RESULT_AUDIT_SCHEMA = """
CREATE TABLE IF NOT EXISTS lock_in_decision_result_audit (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  decision_id TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  duplicate_of_recorded_at TEXT,
  classification TEXT NOT NULL,
  result_identity TEXT,
  payload_sha256 TEXT,
  detail TEXT,
  detected_at TEXT NOT NULL,
  UNIQUE(decision_id, recorded_at, classification)
);
CREATE INDEX IF NOT EXISTS lock_in_decision_result_audit_decision
  ON lock_in_decision_result_audit(decision_id, recorded_at);
"""

RESULT_IDENTITY_INDEX = """
CREATE UNIQUE INDEX IF NOT EXISTS lock_in_decision_results_identity
  ON lock_in_decision_results(decision_id, result_identity)
  WHERE result_identity IS NOT NULL;
"""


def _table_columns(db, table):
    try:
        return [row[1] for row in db.execute(f"PRAGMA table_info({table})")]
    except Exception:  # noqa: BLE001 - legacy/minimal schema probes stay safe
        return []


def _table_exists(db, table):
    try:
        return bool(db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table,)).fetchone())
    except Exception:  # noqa: BLE001
        return False


def _parse_timestamp(value):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _canonical_payload_sha256(payload_text):
    try:
        decoded = json.loads(payload_text) if payload_text is not None else None
    except (TypeError, ValueError):
        decoded = None
    if isinstance(decoded, dict):
        decoded = {key: value for key, value in decoded.items()
                   if key != "recordedAt"}
    elif decoded is None:
        decoded = {"raw": str(payload_text)}
    try:
        canonical = json.dumps(
            decoded, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        canonical = json.dumps(str(payload_text), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def audit_legacy_duplicates(db, *, detected_at=None):
    """Record canonical duplicate result rows without modifying/deleting them.

    Duplicate rows created by the pre-B07 historical-replay bug share the same
    canonical grade payload and differ only by an artificially incremented
    microsecond ``recorded_at``.  They are preserved in place and referenced
    from the append-only audit table so the original corruption stays visible.
    """
    if not _table_exists(db, "lock_in_decision_results"):
        return 0
    columns = set(_table_columns(db, "lock_in_decision_results"))
    if not {"decision_id", "recorded_at"} <= columns:
        return 0
    payload_select = "payload" if "payload" in columns else "NULL"
    rows = db.execute(
        f"SELECT decision_id, recorded_at, {payload_select} "
        "FROM lock_in_decision_results"
    ).fetchall()
    grouped = {}
    for decision_id, recorded_at, payload_text in rows:
        grouped.setdefault(str(decision_id), []).append(
            (str(recorded_at), payload_text))
    stamp = detected_at or datetime.now(timezone.utc).isoformat(
        timespec="microseconds")
    inserted = 0
    for decision_id, entries in grouped.items():
        entries.sort(key=lambda item: (
            _parse_timestamp(item[0]) is None,
            _parse_timestamp(item[0]) or datetime.min.replace(tzinfo=timezone.utc),
            item[0],
        ))
        first_by_hash = {}
        for recorded_at, payload_text in entries:
            payload_hash = _canonical_payload_sha256(payload_text)
            first = first_by_hash.get(payload_hash)
            if first is None:
                first_by_hash[payload_hash] = (recorded_at, payload_text)
                continue
            first_recorded_at, _ = first
            first_dt = _parse_timestamp(first_recorded_at)
            current_dt = _parse_timestamp(recorded_at)
            invented_offset = None
            if first_dt is not None and current_dt is not None:
                delta = (current_dt - first_dt).total_seconds()
                if 0 < delta <= 1.0:
                    invented_offset = delta
            classification = (
                "corrupted_duplicate_historical_replay"
                if invented_offset is not None
                else "duplicate_canonical_result_retained"
            )
            detail = {
                "duplicateOfRecordedAt": first_recorded_at,
                "microsecondOffset": (
                    int(round(invented_offset * 1_000_000))
                    if invented_offset is not None else None),
                "action": "retained_original_rows_audited_no_delete",
            }
            before = db.total_changes
            db.execute(
                "INSERT OR IGNORE INTO lock_in_decision_result_audit "
                "(decision_id, recorded_at, duplicate_of_recorded_at, "
                "classification, result_identity, payload_sha256, detail, "
                "detected_at) VALUES (?,?,?,?,?,?,?,?)",
                (decision_id, recorded_at, first_recorded_at, classification,
                 None, payload_hash,
                 json.dumps(detail, sort_keys=True), stamp),
            )
            if db.total_changes > before:
                inserted += 1
    return inserted


def ensure_result_schema(db, *, audit=True):
    """Apply the additive B07 result metadata columns/index/audit table."""
    if _table_exists(db, "lock_in_decision_results"):
        columns = set(_table_columns(db, "lock_in_decision_results"))
        if columns:
            definitions = {
                "finalization_cutoff": "TEXT",
                "result_identity": "TEXT",
                "result_mode": "TEXT",
                "cutoff_source": "TEXT",
                "result_revision": "INTEGER",
            }
            for name, sql_type in definitions.items():
                if name not in columns:
                    db.execute(
                        f"ALTER TABLE lock_in_decision_results "
                        f"ADD COLUMN {name} {sql_type}")
            db.execute(RESULT_IDENTITY_INDEX)
    db.executescript(RESULT_AUDIT_SCHEMA)
    if audit:
        audit_legacy_duplicates(db)


def _has_synthetic_marker(value, *, depth=0):
    if depth > 6:
        return False
    if isinstance(value, dict):
        for raw_key, item in value.items():
            key = str(raw_key).strip().casefold()
            if key in _SYNTHETIC_KEYS:
                if item is True:
                    return True
                if isinstance(item, (int, float)) and not isinstance(item, bool) \
                        and int(item) == 1:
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


def _ensure_columns(db):
    info = db.execute("PRAGMA table_info(lock_in_evidence_records)").fetchall()
    available = {row[1] for row in info}
    for column, definition in _MIGRATION_COLUMNS:
        if column not in available:
            db.execute(
                f"ALTER TABLE lock_in_evidence_records ADD COLUMN "
                f"{column} {definition}")
            available.add(column)


def _parse_payload(text):
    try:
        value = json.loads(text) if isinstance(text, str) else text
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _now_iso(now=None):
    if now is None:
        parsed = datetime.now(timezone.utc)
    elif isinstance(now, datetime):
        parsed = now
    elif isinstance(now, str):
        parsed = _parse_timestamp(now)
        if parsed is None:
            raise ValueError("now must be a timezone-qualified ISO 8601 timestamp")
    else:
        raise ValueError("now must be a timezone-qualified ISO 8601 timestamp")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("now must be timezone-qualified")
    return parsed.astimezone(timezone.utc).isoformat()


def _payload_sha256(payload_text):
    return hashlib.sha256(
        (payload_text if isinstance(payload_text, str) else str(payload_text))
        .encode("utf-8")).hexdigest()


def _insert_migration_audit(db, *, object_type, object_id, object_revision,
                            previous_contract_version, previous_evidence_version,
                            previous_verification_status,
                            previous_verification_method, previous_verified,
                            previous_evidence_class=None,
                            previous_authoritative_verified=None,
                            previous_payload="", previous_source_identity=None,
                            previous_artifact_digest=None,
                            previous_blockers=None, audit_detail=None,
                            migrated_at):
    db.execute(
        "INSERT OR IGNORE INTO lock_in_evidence_migration_audit "
        "(object_type, object_id, object_revision, previous_contract_version, "
        "previous_evidence_version, previous_verification_status, "
        "previous_verification_method, previous_verified, "
        "previous_evidence_class, previous_authoritative_verified, "
        "previous_payload, previous_payload_sha256, previous_source_identity, "
        "previous_artifact_digest, previous_blockers, audit_detail, "
        "migrated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            object_type, str(object_id), int(object_revision),
            str(previous_contract_version or "pre-contract"),
            previous_evidence_version,
            previous_verification_status,
            previous_verification_method,
            None if previous_verified is None else int(bool(previous_verified)),
            previous_evidence_class,
            None if previous_authoritative_verified is None
            else int(bool(previous_authoritative_verified)),
            previous_payload if isinstance(previous_payload, str) else "",
            _payload_sha256(previous_payload),
            previous_source_identity if isinstance(previous_source_identity, str)
            else json.dumps(previous_source_identity or {}, sort_keys=True),
            previous_artifact_digest,
            previous_blockers if isinstance(previous_blockers, str)
            else json.dumps(previous_blockers or [], sort_keys=True),
            json.dumps(audit_detail or {}, sort_keys=True, ensure_ascii=False),
            migrated_at,
        ),
    )


def _migrate_evidence_records(db, *, now):
    rows = db.execute(
        "SELECT evidence_id, source, source_evidence_id, observed_at, "
        "imported_at, payload, payload_hash, verified, evidence_version, "
        "verification_contract_version, verification_status, "
        "verification_method, source_identity, artifact_digest, "
        "verification_blockers, claimed_source_published_at, synthetic, "
        "retention_expires_at "
        "FROM lock_in_evidence_records").fetchall()
    for (evidence_id, source, source_evidence_id, observed_at, imported_at,
         payload_text, payload_hash, verified, evidence_version,
         contract_version, verification_status, verification_method,
         source_identity_text, artifact_digest, blockers_text,
         claimed_source_published_at, synthetic_column,
         retention_expires_at) in rows:
        if contract_version == CURRENT_EVIDENCE_VERIFICATION_VERSION:
            continue
        payload = _parse_payload(payload_text)
        old_version = (
            payload.get("evidenceVersion") or evidence_version
            or "lock-in-evidence-record-1")
        old_contract = contract_version or "pre-contract"
        old_status = verification_status or "legacy_unverified"
        old_method = verification_method or "legacy_claim_only"
        old_blockers = []
        try:
            parsed_blockers = json.loads(blockers_text) if blockers_text else []
            if isinstance(parsed_blockers, list):
                old_blockers = parsed_blockers
        except (TypeError, ValueError):
            old_blockers = []
        try:
            old_identity = json.loads(source_identity_text) if source_identity_text else {}
        except (TypeError, ValueError):
            old_identity = {}
        if not isinstance(old_identity, dict):
            old_identity = {}
        synthetic = bool(synthetic_column) or _has_synthetic_marker(payload)
        if old_contract == LEGACY_VERIFICATION_VERSION_2 and \
                old_method == "sleeper_decision_export_adapter":
            legacy_blocker = LEGACY_V2_INLINE_BLOCKER
            new_method = "legacy_v2_inline_export_downgraded"
            reason = MIGRATION_REASON_V2
        elif old_contract == LEGACY_VERIFICATION_VERSION_2 and \
                old_method == "trusted_retained_artifact_adapter":
            legacy_blocker = LEGACY_V2_RETAINED_BLOCKER
            new_method = "legacy_v2_retained_artifact_downgraded"
            reason = MIGRATION_REASON_V2
        else:
            legacy_blocker = LEGACY_BLOCKER
            new_method = "legacy_declaration_only_v1"
            reason = MIGRATION_REASON
        blockers = []
        for code in (list(old_blockers) + [
                legacy_blocker, NO_PROOF_BLOCKER, INDEPENDENT_UNAVAILABLE]
                + (["SYNTHETIC_FIXTURE_MARKER"] if synthetic else [])):
            if code and code not in blockers:
                blockers.append(code)
        source_identity = {
            **old_identity,
            "source": source,
            "sourceEvidenceId": source_evidence_id,
            "legacyClaimOnly": True,
            "migratedFromEvidenceVersion": old_version,
            "migratedFromVerificationContractVersion": old_contract,
            "migratedFromVerificationMethod": old_method,
            "migratedFromVerificationStatus": old_status,
            "previousVerified": bool(verified),
            "downgradedAt": now,
            "downgradeReason": reason,
        }
        migration_detail = {
            "reclassified": True,
            "conservative": True,
            "appendOnlyRecordDowngrade": True,
            "previousEvidenceVersion": old_version,
            "previousVerificationContractVersion": old_contract,
            "previousVerificationStatus": old_status,
            "previousVerificationMethod": old_method,
            "previousVerified": bool(verified),
            "previousArtifactDigest": artifact_digest,
            "reason": reason,
            "migratedAt": now,
            "downgradedTo": "legacy_unverified",
            "auditTable": MIGRATION_AUDIT_TABLE,
        }
        verification_disposition = {
            "contractVersion": CURRENT_EVIDENCE_VERIFICATION_VERSION,
            "verifierVersion": "lock-in-migration-v3",
            "structurallyValid": False,
            "structuralStatus": "legacy_unvalidated",
            "independentVerified": False,
            "verified": False,
            "status": "legacy_unverified",
            "verificationStatus": "legacy_unverified",
            "verificationResult": "legacy_downgraded",
            "sourceRecordId": old_identity.get("sourceRecordId"),
            "captureId": None,
            "providerProof": None,
            "artifactDigest": artifact_digest,
            "publishedAt": None,
            "observedAt": None,
            "claimedObservedAt": claimed_source_published_at or observed_at,
            "verifiedAt": None,
            "method": new_method,
            "channel": old_identity.get("channel") or old_method,
            "adapter": None,
            "blockers": blockers,
            "fixtureOnly": bool(synthetic),
            "synthetic": bool(synthetic),
            "sourceIdentity": source_identity,
            "captureManifest": None,
            "verifiedSourcePublishedAt": None,
            "retentionExpiresAt": retention_expires_at,
        }
        migrated_payload = {
            **payload,
            "evidenceVersion": CURRENT_EVIDENCE_RECORD_VERSION,
            "declaredEvidenceVersion": old_version,
            "verificationStatus": "legacy_unverified",
            "verificationResult": "legacy_downgraded",
            "verificationMethod": new_method,
            "structuralStatus": "legacy_unvalidated",
            "sourceIdentity": source_identity,
            "artifactDigest": artifact_digest,
            "verificationBlockers": blockers,
            "verifiedSourcePublishedAt": None,
            "verifiedAt": None,
            "providerPublishedAt": None,
            "actualObservedAt": None,
            "captureId": None,
            "fixtureOnly": bool(synthetic),
            "synthetic": bool(synthetic),
            "verification": verification_disposition,
            "verificationDisposition": verification_disposition,
            "migration": migration_detail,
        }
        _insert_migration_audit(
            db, object_type="evidence_record", object_id=evidence_id,
            object_revision=0, previous_contract_version=old_contract,
            previous_evidence_version=old_version,
            previous_verification_status=old_status,
            previous_verification_method=old_method,
            previous_verified=bool(verified),
            previous_payload=payload_text or "",
            previous_source_identity=source_identity_text,
            previous_artifact_digest=artifact_digest,
            previous_blockers=blockers_text,
            audit_detail={
                "reason": reason,
                "migratedAt": now,
                "newVerificationStatus": "legacy_unverified",
                "newVerificationMethod": new_method,
                "newBlockers": blockers,
                "downgradedTo": "legacy_unverified",
                "action": "retain_exact_legacy_declaration_and_downgrade",
            },
            migrated_at=now,
        )
        db.execute(
            "UPDATE lock_in_evidence_records SET "
            "payload=?, evidence_version=?, verification_contract_version=?, "
            "verification_status=?, verification_method=?, source_identity=?, "
            "artifact_digest=?, verification_blockers=?, "
            "claimed_source_published_at=COALESCE(claimed_source_published_at, observed_at), "
            "verified_source_published_at=NULL, verified_at=NULL, verified=0, "
            "synthetic=?, retention_expires_at=COALESCE(retention_expires_at, ?), "
            "structural_status='legacy_unvalidated', "
            "verification_result='legacy_downgraded', capture_id=NULL, "
            "provider_published_at=NULL, actual_observed_at=NULL, "
            "fixture_only=?, provider_proof='null', capture_manifest='null', "
            "verification_disposition=? "
            "WHERE evidence_id=?",
            (
                json.dumps(migrated_payload, ensure_ascii=False, sort_keys=True,
                           allow_nan=False),
                CURRENT_EVIDENCE_RECORD_VERSION,
                CURRENT_EVIDENCE_VERIFICATION_VERSION,
                "legacy_unverified",
                new_method,
                json.dumps(source_identity, ensure_ascii=False, sort_keys=True),
                artifact_digest,
                json.dumps(blockers, ensure_ascii=False),
                1 if synthetic else 0,
                retention_expires_at,
                1 if synthetic else 0,
                json.dumps(verification_disposition, ensure_ascii=False,
                           sort_keys=True, allow_nan=False),
                evidence_id,
            ),
        )


def _records_independently_verified(db, evidence_ids):
    if not evidence_ids:
        return False
    for evidence_id in evidence_ids:
        row = db.execute(
            "SELECT verified, verification_status, "
            "verification_contract_version, verification_method, "
            "artifact_digest, source_identity, verification_blockers, "
            "structural_status, fixture_only, synthetic, "
            "verification_disposition, capture_id, provider_proof "
            "FROM lock_in_evidence_records WHERE evidence_id=?",
            (str(evidence_id),),
        ).fetchone()
        if row is None:
            return False
        (verified, status, contract, method, digest, identity_text, blockers_text,
         structural_status, fixture_only, synthetic,
         disposition_text, capture_id, provider_proof) = row
        if int(verified or 0) != 1 or status != "independently_verified":
            return False
        if contract != CURRENT_EVIDENCE_VERIFICATION_VERSION:
            return False
        if structural_status not in (None, "structurally_valid"):
            return False
        if int(fixture_only or 0) or int(synthetic or 0):
            return False
        if not method or method in (
                "claim_only_declaration", "legacy_claim_only",
                "legacy_claim_only_v1", "legacy_declaration_only_v1",
                "legacy_v2_inline_export_downgraded",
                "legacy_v2_retained_artifact_downgraded",
                "inline_export_structural_only",
                "retained_artifact_path_structural_only",
                "unsupported_evidence_channel",
                "configured_capture_registry_unavailable",
                "unverified_timestamp_method", "rejected_synthetic_artifact",
                "unsupported_timestamp_method"):
            return False
        if not isinstance(digest, str) or len(digest) != 64:
            return False
        try:
            identity_map = json.loads(identity_text) if identity_text else {}
        except (TypeError, ValueError):
            return False
        if not isinstance(identity_map, dict) or not identity_map.get("sourceRecordId"):
            return False
        try:
            blockers = json.loads(blockers_text) if blockers_text else []
        except (TypeError, ValueError):
            blockers = []
        if blockers:
            return False
        try:
            disposition = json.loads(disposition_text) if disposition_text else {}
        except (TypeError, ValueError):
            disposition = {}
        if isinstance(disposition, dict) and disposition:
            if disposition.get("independentVerified") is not True:
                return False
            if disposition.get("fixtureOnly") or disposition.get("synthetic"):
                return False
            if disposition.get("structurallyValid") is not True:
                return False
            if disposition.get("blockers"):
                return False
        if not (capture_id or identity_map.get("captureId") or provider_proof):
            return False
    return True


def _downgrade_decision_payload(payload, *, previous_class, previous_status,
                                previous_authoritative, migrated_at=None,
                                previous_revision=None):
    payload = json.loads(json.dumps(payload))
    timing = payload.get("timing") if isinstance(payload.get("timing"), dict) else {}
    claim_consistent = timing.get("claimTimeStatus") == "consistent"
    recorded_before = timing.get("recordedBeforeRelevantCutoff")
    claimed_before = timing.get("claimedBeforeRelevantCutoff")
    if (previous_class == "independently_verified_contemporaneous"
            and claim_consistent
            and recorded_before is True
            and claimed_before is not False):
        new_class = "contemporaneous_local"
    else:
        new_class = "retrospective_local"
    timing_class = (
        "contemporaneous" if new_class == "contemporaneous_local"
        else "retrospective")
    classification = payload.get("classification")
    if not isinstance(classification, dict):
        classification = {}
    classification.update({
        "evidenceClass": new_class,
        "timingClass": timing_class,
        "verificationClass": "self_reported",
    })
    payload["classification"] = classification
    verification = payload.get("verification")
    if not isinstance(verification, dict):
        verification = {}
    verification_blockers = [
        LEGACY_BLOCKER, NO_PROOF_BLOCKER, INDEPENDENT_UNAVAILABLE]
    for field in (
            "scoreVerified", "eligibilityVerified", "actionVerified",
            "decisionTimeVerified", "deadlineVerified", "gamesVerified"):
        verification[field] = False
    verification.update({
        "verificationStatus": "self_reported_unverified",
        "verificationResult": "legacy_downgraded",
        "verificationClass": "self_reported",
        "structuralStatus": "legacy_unvalidated",
        "structurallyValid": False,
        "authoritativeVerified": False,
        "independentSourceVerified": False,
        "independentVerified": False,
        "fixtureOnly": False,
        "verificationBasis": "legacy_evidence_reclassified_unverified",
        "verificationMethod": None,
        "verificationMethods": [],
        "sourceIdentities": [],
        "artifactDigests": [],
        "captureIds": [],
        "captureId": None,
        "providerProof": None,
        "publishedAt": None,
        "observedAt": None,
        "verifiedAt": None,
        "verificationBlockers": verification_blockers,
        "verifiedFields": [],
        "verifiedRecordCount": 0,
        "sourceLabelOnly": True,
        "observedBeforeRelevantCutoff": None,
    })
    payload["verification"] = verification
    sources = payload.get("sources")
    if isinstance(sources, dict):
        for entry in sources.values():
            if not isinstance(entry, dict):
                continue
            declared = entry.get("declared")
            if entry.get("verificationStatus") == "verified_authoritative":
                entry["verificationStatus"] = (
                    "declared_label_only" if declared == "sleeper_verified"
                    else "self_reported")
            entry.update({
                "authoritativeVerified": False,
                "sourceLabelOnly": True,
                "verifiedSource": None,
                "evidenceId": None,
                "sourceEvidenceId": None,
                "observedAt": None,
                "observedBeforeRelevantCutoff": None,
                "verificationMethod": None,
                "sourceIdentity": None,
                "artifactDigest": None,
                "verificationBlockers": list(verification_blockers),
                "recordVerificationStatus": "legacy_unverified",
                "verifiedSourcePublishedAt": None,
                "structuralStatus": "legacy_unvalidated",
                "fixtureOnly": False,
                "captureId": None,
            })
    evidence_record = payload.get("evidenceRecord")
    if isinstance(evidence_record, dict):
        evidence_record.update({
            "verified": False,
            "verificationStatus": "legacy_unverified",
            "verificationResult": "legacy_downgraded",
            "verificationMethod": None,
            "verificationBlockers": list(verification_blockers),
            "verifiedSourcePublishedAt": None,
            "verifiedAt": None,
            "observedBeforeRelevantCutoff": None,
            "structuralStatus": "legacy_unvalidated",
            "structurallyValid": False,
            "fixtureOnly": False,
            "captureId": None,
            "providerProof": None,
            "providerPublishedAt": None,
            "actualObservedAt": None,
        })
    evidence_records = payload.get("evidenceRecords")
    if isinstance(evidence_records, list):
        for entry in evidence_records:
            if not isinstance(entry, dict):
                continue
            entry.update({
                "verified": False,
                "verificationStatus": "legacy_unverified",
                "verificationResult": "legacy_downgraded",
                "verificationMethod": None,
                "verificationBlockers": list(verification_blockers),
                "verifiedSourcePublishedAt": None,
                "verifiedAt": None,
                "observedBeforeRelevantCutoff": None,
                "structuralStatus": "legacy_unvalidated",
                "structurallyValid": False,
                "fixtureOnly": False,
                "captureId": None,
                "providerProof": None,
                "providerPublishedAt": None,
                "actualObservedAt": None,
            })
    eligibility = payload.get("prospectiveEligibility")
    if not isinstance(eligibility, dict):
        eligibility = {}
    blockers = list(eligibility.get("blockers") or [])
    if new_class == "retrospective_local":
        for code in ("NOT_CONTEMPORANEOUS",):
            if code not in blockers:
                blockers.append(code)
        if recorded_before is False and \
                "RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF" not in blockers:
            blockers.append("RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF")
        if claimed_before is False and \
                "CLAIMED_AT_OR_AFTER_RELEVANT_CUTOFF" not in blockers:
            blockers.append("CLAIMED_AT_OR_AFTER_RELEVANT_CUTOFF")
    eligibility.update({
        "eligible": bool(new_class == "contemporaneous_local" and not blockers),
        "authoritativeEligible": False,
        "evidenceClass": new_class,
        "blockers": blockers,
        "verificationBlockers": list(verification_blockers),
        "recordsVerified": 0,
        "recordsUnverified": len(payload.get("evidenceRecordIds") or []),
    })
    requires = eligibility.get("requires")
    if isinstance(requires, dict):
        requires["authoritativeVerification"] = False
        requires["independentSourceVerification"] = False
    payload["prospectiveEligibility"] = eligibility
    payload["version"] = CURRENT_DECISION_EVIDENCE_VERSION
    payload["migration"] = {
        "reclassified": True,
        "conservative": True,
        "appendOnlyDowngrade": True,
        "previousEvidenceClass": previous_class,
        "previousVerificationStatus": previous_status,
        "previousAuthoritativeVerified": bool(previous_authoritative),
        "previousEvidenceRevision": previous_revision,
        "reason": MIGRATION_REASON_DECISION,
        "migratedAt": migrated_at,
        "downgradedTo": new_class,
        "originalRevisionPreserved": True,
        "auditTable": MIGRATION_AUDIT_TABLE,
    }
    return payload, new_class


def _migrate_decision_evidence(db, *, now):
    rows = db.execute(
        "SELECT decision_id, evidence_revision, evidence_version, "
        "evidence_class, verification_status, authoritative_verified, "
        "excluded_from_evidence, group_key, selection_rule_version, "
        "canonical_identity, payload, recorded_at "
        "FROM lock_in_decision_evidence "
        "ORDER BY decision_id, evidence_revision").fetchall()
    grouped = {}
    for row in rows:
        values = {
            "decision_id": row[0], "evidence_revision": int(row[1]),
            "evidence_version": row[2], "evidence_class": row[3],
            "verification_status": row[4],
            "authoritative_verified": bool(row[5]),
            "excluded_from_evidence": bool(row[6]),
            "group_key": row[7], "selection_rule_version": row[8],
            "canonical_identity": row[9], "payload": row[10],
            "recorded_at": row[11],
        }
        grouped.setdefault(row[0], []).append(values)
    for decision_id, entries in grouped.items():
        entries.sort(key=lambda item: item["evidence_revision"])
        max_revision = max(item["evidence_revision"] for item in entries)
        existing_downgrades = {}
        for item in entries:
            payload = _parse_payload(item["payload"])
            migration = payload.get("migration")
            if isinstance(migration, dict) and \
                    migration.get("appendOnlyDowngrade") and \
                    migration.get("previousEvidenceRevision") is not None:
                try:
                    existing_downgrades[int(
                        migration["previousEvidenceRevision"])] = item["evidence_revision"]
                except (TypeError, ValueError):
                    pass
        for entry in entries:
            old_class = entry["evidence_class"]
            old_authoritative = bool(entry["authoritative_verified"])
            if old_class not in (
                    "independently_verified_contemporaneous",
                    "independently_verified_retrospective") and \
                    not old_authoritative:
                continue
            payload = _parse_payload(entry["payload"])
            ids = payload.get("evidenceRecordIds") or []
            if _records_independently_verified(db, ids):
                continue
            revision = entry["evidence_revision"]
            if revision in existing_downgrades:
                continue
            updated, new_class = _downgrade_decision_payload(
                payload, previous_class=old_class,
                previous_status=entry["verification_status"],
                previous_authoritative=old_authoritative,
                migrated_at=now, previous_revision=revision)
            max_revision += 1
            new_revision = max_revision
            audit_detail = {
                "reason": MIGRATION_REASON_DECISION,
                "migratedAt": now,
                "previousEvidenceRevision": revision,
                "newEvidenceRevision": new_revision,
                "previousEvidenceClass": old_class,
                "newEvidenceClass": new_class,
                "previousAuthoritativeVerified": old_authoritative,
                "action": "append_conservative_downgrade_revision_preserve_original",
                "preservedDecisionId": decision_id,
                "preservedSourceEventTime": payload.get("claimed", {}).get(
                    "decisionAt") if isinstance(payload.get("claimed"), dict) else None,
                "preservedForecastIssuedAt": (
                    payload.get("forecast", {}).get("snapshotIssuedAt")
                    if isinstance(payload.get("forecast"), dict) else None),
                "preservedScoreToBeat": (
                    payload.get("claimed", {}).get("scoreToBeat")
                    if isinstance(payload.get("claimed"), dict) else None),
            }
            _insert_migration_audit(
                db, object_type="decision_evidence", object_id=decision_id,
                object_revision=revision,
                previous_contract_version=entry["evidence_version"] or "legacy",
                previous_evidence_version=entry["evidence_version"],
                previous_verification_status=entry["verification_status"],
                previous_verification_method=(
                    (payload.get("verification") or {}).get("verificationMethod")
                    if isinstance(payload.get("verification"), dict) else None),
                previous_verified=old_authoritative,
                previous_evidence_class=old_class,
                previous_authoritative_verified=old_authoritative,
                previous_payload=entry["payload"] or "",
                previous_source_identity=json.dumps(
                    (payload.get("verification") or {}).get("sourceIdentities")
                    or [], sort_keys=True),
                previous_artifact_digest=(
                    (payload.get("verification") or {}).get("artifactDigest")
                    if isinstance(payload.get("verification"), dict) else None),
                previous_blockers=json.dumps(
                    (payload.get("verification") or {}).get("verificationBlockers")
                    or [], sort_keys=True),
                audit_detail=audit_detail,
                migrated_at=now,
            )
            canonical = entry["canonical_identity"]
            try:
                canonical_obj = json.loads(canonical) if canonical else {}
            except (TypeError, ValueError):
                canonical_obj = {}
            if not canonical_obj:
                canonical_obj = payload.get("canonicalIdentity") or {}
            db.execute(
                "INSERT INTO lock_in_decision_evidence "
                "(decision_id, evidence_revision, evidence_version, "
                "evidence_class, verification_status, authoritative_verified, "
                "excluded_from_evidence, group_key, selection_rule_version, "
                "canonical_identity, payload, recorded_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    decision_id, new_revision,
                    CURRENT_DECISION_EVIDENCE_VERSION, new_class,
                    "self_reported_unverified", 0,
                    1 if entry["excluded_from_evidence"] else 0,
                    entry["group_key"], entry["selection_rule_version"],
                    json.dumps(canonical_obj, ensure_ascii=False,
                               sort_keys=True, allow_nan=False),
                    json.dumps(updated, ensure_ascii=False,
                               sort_keys=True, allow_nan=False),
                    now,
                ),
            )


def migrate(db, *, now=None):
    """Create/extend the Lock-In tables and conservatively migrate evidence.

    Returns the schema version and all owned table names.  Existing rows in
    the original decision/result tables and prior evidence revisions are never
    deleted or rewritten; pre-v3 declaration-only and B06 version-2
    inline/retained-artifact records are downgraded conservatively with exact
    legacy declarations/classifications preserved in
    ``lock_in_evidence_migration_audit``; affected decision evidence gets an
    append-only conservative downgrade revision at the actual migration time
    while preserving the original revision, decision ID, source-event time,
    forecast revision and score.  Repeated migration is idempotent.
    """
    stamp = _now_iso(now)
    db.executescript(SCHEMA)
    ensure_result_schema(db)
    _ensure_columns(db)
    _migrate_evidence_records(db, now=stamp)
    _migrate_decision_evidence(db, now=stamp)
    db.commit()
    return {
        "schemaVersion": SCHEMA_VERSION,
        "tables": list(TABLES),
        "decisionTables": list(DECISION_TABLES),
        "evidenceTables": list(EVIDENCE_TABLES),
        "resultSchemaVersion": RESULT_SCHEMA_VERSION,
        "resultColumns": list(RESULT_COLUMNS),
        "resultAuditTables": list(RESULT_AUDIT_TABLES),
        "evidenceMigrationAuditTables": [MIGRATION_AUDIT_TABLE],
        "verificationContractVersion": CURRENT_EVIDENCE_VERIFICATION_VERSION,
        "migrationPolicy": "append_only_conservative_downgrade",
    }
