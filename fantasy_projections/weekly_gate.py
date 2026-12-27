"""Canonical weekly Lock-In gate source binding (corrective C04).

The real weekly release gate must never accept caller-authored event mappings
as proof of independently verified evidence.  This module owns the canonical
reference manifest reader/resolver that binds every weekly event to:

* an actual retained Lock-In decision row and its cutoff-visible immutable
  evidence revision (C03/C05 semantics),
* a verified released baseline forecast snapshot revision (exact issued time,
  game forecasts, draws and scoring configuration),
* an immutable candidate saved pre-tip forecast export row (candidate/model/
  artifact identity, fit cutoff, issue time, exact draws and scoring config),
* the declared grade cutoff resolved through the shared Lock-In finalization
  and C09 completion/grade contract (as-of appearance revisions, verified
  completions, DNP versus missing outcomes and exact result revision), and
* an externally bound frozen read-only SQLite source store (file SHA-256 and
  optional exact row hashes).

All checked-in fixtures are synthetic/contract-only.  A test or diagnostic
resolution can exercise the structural arithmetic, but it always reports
``authoritativeEligible=False``/``realEvidenceBound=False`` and can never set
a real full-evidence pass or activation.  Genuine real evidence additionally
requires the current C03 independent source verification contract, current C05
cutoff-aware decision/evidence state, current C09 completion visibility and a
real frozen source store.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from . import final_resolution, game_sets, lock_in, prospective_sample
from . import revision_store
from . import replay_origin, schedule as schedule_model, service, weekly
from . import snapshot_identity

WEEKLY_GATE_CONTRACT_VERSION = "weekly-lockin-gate-source-binding-1"
WEEKLY_REFERENCE_MANIFEST_VERSION = "weekly-lockin-evaluation-manifest-1"
WEEKLY_CANDIDATE_FORECAST_EXPORT_VERSION = (
    "weekly-lockin-candidate-forecasts-1")
WEEKLY_EVALUATION_VERSION = "weekly-lockin-canonical-evaluation-1"
WEEKLY_SUMMARY_BINDING_VERSION = "weekly-lockin-summary-binding-1"
WEEKLY_RESOLVER_VERSION = "weekly-lockin-source-resolver-1"
# Corrective assignment D24: canonical weekly grade result revision resolution
# against Lock-In persisted result history (B07/C06 ordering and cutoff).
GRADE_RESULT_REVISION_CONTRACT_VERSION = "weekly-grade-result-revision-1"
GRADE_RESULT_LABEL_KEYS = (
    "historicalReplay", "authoritativeCurrent", "supersededByLaterResult",
)
GRADE_RESULT_ROW_HASH_PREFIX = "gradeResultRevision"

WEEKLY_INDEPENDENT_PATH_VERSIONS = (
    "weekly-lockin-independent-2",
    "weekly-lockin-independent-1",
)
WEEKLY_DEPENDENCE_PATH_VERSIONS = (
    "weekly-lockin-shared-role-1",
)
REAL_EVIDENCE_KINDS = ("real", "observed_real", "genuine_real")
# Current C03 contract versions consumed by C04.  A baseline tree that has not
# integrated C03 yet fails closed in real mode (explicit blocker), never
# passing fabricated v2 inline evidence.
C03_DECISION_EVIDENCE_VERSION = "lock-in-decision-evidence-3"
C03_EVIDENCE_RECORD_VERSION = "lock-in-evidence-record-3"
C03_VERIFICATION_CONTRACT_VERSION = "lock-in-evidence-verification-3"
C03_CAPTURE_MANIFEST_VERSION = "lock-in-capture-manifest-1"

# C02 canonical evidence-kind vocabulary (minimal compatible fallback used only
# when the C02 shared module is not present in an isolated track tree).
CONFLICT_CODE = "synthetic_real_evidence_conflict"
FIXTURE_MARKER_CODE = "explicit_fixture_or_diagnostic_marker"
UNVERIFIED_SOURCE_IDENTITY_CODE = "independently_verified_source_identity_required"
STRUCTURAL_ONLY_CODE = "structural_fixture_validation_only"

_DIAGNOSTIC_MARKER_KEYS = {
    "diagnosticonly", "diagnosticfixture", "diagnostic", "diagnosticmode",
    "diagnosticfixtureonly", "revisiondiagnosticonly", "diagnosticonlyrecord",
}
_CONTRACT_MARKER_KEYS = {
    "contractfixtureonly", "contractfixture", "contractfixturemarker",
    "fixturecontract", "contractfixturevalidation", "contractfixtureinput",
    "syntheticcontractfixture",
}
_SYNTHETIC_MARKER_KEYS = {
    "syntheticonly", "synthetic", "issynthetic", "syntheticfixture",
    "syntheticfixtureonly", "syntheticfixtureonlynotrealoof",
    "syntheticdata", "syntheticorexcluded", "notrealevidence",
    "nonrealevidence", "notrealevidenceonly", "mockonly", "fixturemock",
    "mockfixture", "syntheticmock",
}
_FIXTURE_MARKER_KEYS = {
    "fixtureonly", "fixture", "isfixture", "fixturemarked", "fixturemarker",
    "fixturestub", "fixturebuilder", "fixturedata", "fixtureversion",
    "stubnonproduction", "nonproduction", "nonproductionfixture",
    "fixtureonlynotrealevidence", "testfixture",
}
_MARKER_KEYS = (
    _DIAGNOSTIC_MARKER_KEYS | _CONTRACT_MARKER_KEYS
    | _SYNTHETIC_MARKER_KEYS | _FIXTURE_MARKER_KEYS)
_IDENTITY_TEXT_KEYS = {
    "source", "sourcename", "sourcekind", "sourcetype", "sourceid",
    "provider", "providerkind", "producername", "producer", "producerkind",
    "builder", "buildername", "generator", "generatorkind", "datasource",
    "revisionsource", "channel", "componentversion", "modelversion",
    "candidateversion", "bundleversion", "fixtureversion", "version",
}
_REAL_CLAIM_KEYS = {
    "realevidence", "isrealevidence", "realobservations", "realdata",
    "observedreal", "genuinereal",
}
_AUTHORITY_CLAIM_KEYS = {
    "authoritativeeligible", "realevidencebound", "activationallowed",
    "authoritativeprospectiveeligible", "verifiedprospectiveevidence",
    "productionequivalent", "independentlyverifiedsource", "frozensourceverified",
}
_NESTED_KEYS = {
    "provenance", "inputprovenance", "revisionprovenance", "sourceprovenance",
    "sourceversions", "manifest", "manifests", "events", "records",
    "weeklylockinevents", "savedlockindecisions", "savedweeklylockinevents",
    "candidate", "events", "forecasts", "rows", "verification", "disposition",
    "evidence", "payload", "metadata", "artifact",
}
_FIXTURE_TOKENS = {"synthetic", "fixture", "fixtures", "mock", "mocks", "stub", "stubs"}
_NEGATION_TOKENS = {"non", "not", "no", "without", "never", "free"}


class WeeklyGateResolutionError(ValueError):
    """Typed error for invalid/unverifiable canonical weekly references."""

    def __init__(self, message, *, code="WEEKLY_GATE_REFERENCE_INVALID",
                 details=None):
        self.code = str(code)
        self.details = copy.deepcopy(details or {})
        super().__init__(f"{self.code}: {message}")


# ---------------------------------------------------------------------------
# Small deterministic helpers


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def sha256_canonical(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_text(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_ts(value):
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _norm_ts(value, label="timestamp"):
    parsed = _parse_ts(value)
    if parsed is None:
        raise WeeklyGateResolutionError(
            f"{label} must be a timezone-qualified ISO 8601 timestamp",
            code="WEEKLY_GATE_INVALID_TIMESTAMP", details={"field": label})
    return parsed.isoformat()


def _finite(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _text(value):
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _is_hex64(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _is_real_evidence_kind(kind):
    text = str(kind or "").strip().casefold()
    if text in REAL_EVIDENCE_KINDS:
        return True
    compact = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return "real" in compact.split("_") and not any(
        token in compact for token in ("not_real", "non_real", "unreal"))


def _normalize_evidence_kind(kind):
    text = str(kind or "").strip().casefold()
    if not text:
        return "unspecified"
    if _is_real_evidence_kind(text):
        return "real"
    if any(token in text for token in (
            "contract_fixture", "fixture_contract", "contract_validation")):
        return "contract_fixture"
    if "fixture" in text or "synthetic" in text or "mock" in text:
        if "diagnostic" in text:
            return "diagnostic_fixture"
        if "contract" in text:
            return "contract_fixture"
        return "synthetic_fixture"
    if "diagnostic" in text:
        return "diagnostic_fixture"
    return text


def _norm_key(key):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key))
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def _positive_marker(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().casefold() not in (
            "", "false", "0", "no", "none", "null", "off", "n/a", "na")
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, (dict, list, tuple)):
        return bool(value)
    return bool(value)


def _identity_has_fixture_token(text):
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(text))
    tokens = [token for token in re.split(r"[^a-zA-Z0-9]+", spaced.casefold())
              if token]
    for index, token in enumerate(tokens):
        if token in _FIXTURE_TOKENS:
            previous = tokens[index - 1] if index > 0 else ""
            if previous in _NEGATION_TOKENS:
                continue
            return True
    return False


def _scan_markers(document):
    """Conservative recursive explicit fixture/synthetic marker scanner."""
    markers = []
    identities = []
    real_claims = []
    authority_claims = []
    seen = set()

    def add(bucket, value):
        if value not in bucket:
            bucket.append(value)

    def walk(value, path="", depth=0):
        if depth > 24:
            return
        if isinstance(value, dict):
            obj_id = id(value)
            if obj_id in seen:
                return
            seen.add(obj_id)
            for key, item in value.items():
                key_text = str(key)
                normalized = _norm_key(key_text)
                child_path = f"{path}.{key_text}" if path else key_text
                if normalized in _MARKER_KEYS:
                    if normalized in _DIAGNOSTIC_MARKER_KEYS:
                        category = "diagnostic"
                    elif normalized in _CONTRACT_MARKER_KEYS:
                        category = "contract_fixture"
                    elif normalized in _SYNTHETIC_MARKER_KEYS:
                        category = "synthetic"
                    else:
                        category = "fixture"
                    if _positive_marker(item):
                        add(markers, {
                            "key": key_text,
                            "path": child_path,
                            "category": category,
                        })
                elif normalized == "realevidence" and item is False:
                    add(markers, {
                        "key": key_text,
                        "path": child_path,
                        "category": "synthetic",
                    })
                if normalized in _REAL_CLAIM_KEYS and item is True:
                    add(real_claims, child_path)
                if normalized in _AUTHORITY_CLAIM_KEYS and item is True:
                    add(authority_claims, child_path)
                if normalized in _IDENTITY_TEXT_KEYS and isinstance(item, str):
                    if _identity_has_fixture_token(item):
                        add(markers, {
                            "key": key_text,
                            "path": child_path,
                            "category": "fixture",
                            "value": item,
                        })
                    if item.strip():
                        add(identities, {"path": child_path, "value": item})
                if normalized.endswith("evidencekind") and isinstance(item, str):
                    kind = _normalize_evidence_kind(item)
                    if kind != "real" and kind != "unspecified":
                        add(markers, {
                            "key": key_text,
                            "path": child_path,
                            "category": (
                                "contract_fixture" if kind == "contract_fixture"
                                else "diagnostic" if kind == "diagnostic_fixture"
                                else "synthetic"),
                            "value": item,
                        })
                if normalized in _NESTED_KEYS or isinstance(item, (dict, list, tuple)):
                    if normalized in _NESTED_KEYS or isinstance(item, (dict, list)):
                        walk(item, child_path, depth + 1)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]", depth + 1)

    walk(document, "", 0)
    markers.sort(key=lambda item: (item["path"], item["key"], item["category"]))
    return {
        "markers": markers,
        "markerNames": sorted({item["key"] for item in markers}),
        "categories": sorted({item["category"] for item in markers}),
        "identities": identities,
        "realClaims": real_claims,
        "authorityClaims": authority_claims,
    }


def _fallback_inspect_evidence(document, *, requested_evidence_kind=None,
                               context="", validation_mode="production",
                               source_verifier=None):
    scan = _scan_markers(document)
    requested_kind = _normalize_evidence_kind(requested_evidence_kind)
    structural_only = validation_mode == "contract_fixture"
    marker_categories = set(scan["categories"])
    synthetic_only = bool(marker_categories & {"synthetic"})
    contract_fixture_only = bool(
        marker_categories & {"contract_fixture"}
        or _normalize_evidence_kind(requested_evidence_kind) == "contract_fixture")
    fixture_only = bool(marker_categories & {"fixture"})
    diagnostic_only = bool(
        marker_categories & {"diagnostic"} or structural_only
        or _normalize_evidence_kind(requested_evidence_kind) == "diagnostic_fixture")
    real_requested = requested_kind == "real"
    conflict = bool(real_requested and scan["markers"] and not structural_only)
    if structural_only:
        evidence_kind = "contract_fixture"
        synthetic_only = contract_fixture_only = fixture_only = diagnostic_only = True
    elif conflict:
        evidence_kind = "synthetic_fixture"
        synthetic_only = fixture_only = diagnostic_only = True
    elif scan["markers"]:
        if contract_fixture_only:
            evidence_kind = "contract_fixture"
        elif diagnostic_only:
            evidence_kind = "diagnostic_fixture"
        else:
            evidence_kind = "synthetic_fixture"
    elif requested_kind in ("synthetic_fixture", "diagnostic_fixture",
                            "contract_fixture"):
        evidence_kind = requested_kind
        synthetic_only = requested_kind == "synthetic_fixture"
        fixture_only = requested_kind in ("synthetic_fixture", "diagnostic_fixture")
        diagnostic_only = requested_kind in ("diagnostic_fixture", "contract_fixture")
        contract_fixture_only = requested_kind == "contract_fixture"
    elif real_requested:
        evidence_kind = "unverified_real_claim"
    else:
        evidence_kind = "unspecified"
    blocker_codes = []
    if conflict:
        blocker_codes.append(CONFLICT_CODE)
    elif scan["markers"]:
        blocker_codes.append(FIXTURE_MARKER_CODE)
    if structural_only:
        blocker_codes.append(STRUCTURAL_ONLY_CODE)
    if real_requested or real_requested is False and scan["realClaims"]:
        blocker_codes.append(UNVERIFIED_SOURCE_IDENTITY_CODE)
    disposition = {
        "contractVersion": "ml-evidence-kind-1",
        "dispositionVersion": "ml-evidence-disposition-1",
        "evidenceKind": evidence_kind,
        "declaredEvidenceKind": requested_kind,
        "requestedEvidenceKind": requested_kind,
        "validationMode": validation_mode,
        "context": context,
        "syntheticOnly": synthetic_only,
        "notRealEvidence": bool(synthetic_only or fixture_only or structural_only),
        "fixtureOnly": fixture_only,
        "contractFixtureOnly": contract_fixture_only,
        "diagnosticOnly": bool(real_requested is False and (
            diagnostic_only or fixture_only or structural_only)),
        "structuralValidationOnly": structural_only,
        "authoritativeEligible": False,
        "realEvidenceBound": False,
        "sourceIdentityVerified": False,
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "realModeRequested": real_requested,
        "markerSet": scan["categories"],
        "markerNames": list(scan["markerNames"]),
        "markers": [
            {"path": item["path"], "key": item["key"],
             "category": item["category"]}
            for item in scan["markers"]
        ],
        "markerCount": len(scan["markers"]),
        "blockerCodes": blocker_codes,
        "blockers": list(blocker_codes),
        "conflict": conflict,
        "conflictReason": (
            f"{CONFLICT_CODE}: synthetic/fixture/diagnostic markers cannot be "
            f"real evidence (markers={list(scan['markerNames'])[:8]})"
            if conflict else None),
        "sourceVersions": {},
        "manifestIdentities": {},
        "sourceIdentityValues": scan["identities"][:32],
        "sourceIdentities": scan["identities"][:32],
        "sourceVerification": {
            "verified": False,
            "status": "unavailable" if real_requested else "not_requested",
            "reason": UNVERIFIED_SOURCE_IDENTITY_CODE if real_requested else None,
        },
    }
    return disposition


def inspect_evidence(document, *, requested_evidence_kind=None, context="",
                     validation_mode="production", source_verifier=None):
    """Use the canonical C02 module when integrated; conservative fallback."""
    try:
        from . import ml_evidence_kind as mek
    except Exception:
        mek = None
    if mek is not None:
        try:
            return mek.inspect_evidence(
                document, requested_evidence_kind=requested_evidence_kind,
                context=context, root_label="weeklyEvents",
                validation_mode=validation_mode,
                source_verifier=source_verifier)
        except TypeError:
            # C02 versions may not accept source_verifier on every path.
            return mek.inspect_evidence(
                document, requested_evidence_kind=requested_evidence_kind,
                context=context, root_label="weeklyEvents",
                validation_mode=validation_mode)
    return _fallback_inspect_evidence(
        document, requested_evidence_kind=requested_evidence_kind,
        context=context, validation_mode=validation_mode,
        source_verifier=source_verifier)


def disposition_summary(disposition):
    try:
        from . import ml_evidence_kind as mek
    except Exception:
        mek = None
    if mek is not None:
        try:
            return mek.disposition_summary(disposition)
        except Exception:
            pass
    keys = (
        "evidenceKind", "requestedEvidenceKind", "validationMode",
        "syntheticOnly", "notRealEvidence", "fixtureOnly",
        "contractFixtureOnly", "diagnosticOnly", "structuralValidationOnly",
        "authoritativeEligible", "realEvidenceBound", "sourceIdentityVerified",
        "activationAllowed", "defaultModelUnchanged", "realModeRequested",
        "markerSet", "markerNames", "markers", "markerCount", "blockerCodes",
        "blockers", "conflict", "conflictReason", "sourceVerification",
    )
    result = {key: copy.deepcopy(disposition.get(key)) for key in keys}
    result["markers"] = list(result.get("markers") or [])[:64]
    return result


def real_mode_conflict_reason(disposition):
    if not disposition.get("realModeRequested"):
        return None
    if disposition.get("conflict") or (
            disposition.get("markerCount") and
            disposition.get("structuralValidationOnly") is not True):
        return disposition.get("conflictReason") or (
            f"{CONFLICT_CODE}: synthetic/fixture/diagnostic markers cannot be "
            "real evidence")
    if disposition.get("fixtureOnly") and not disposition.get("realEvidenceBound"):
        return (
            f"{CONFLICT_CODE}: explicit fixture/diagnostic markers cannot be "
            "real evidence")
    return None


def raise_real_conflict(disposition, *, context="weekly Lock-In gate"):
    reason = real_mode_conflict_reason(disposition)
    if reason is None:
        return
    try:
        from . import ml_ensemble_evidence as mee
        raise mee.EnsembleEvidenceError(
            CONFLICT_CODE, f"{context}: {reason}",
            markers=list(disposition.get("markerNames") or [])[:8])
    except ImportError:
        raise WeeklyGateResolutionError(
            f"{context}: {reason}", code=CONFLICT_CODE,
            details={"markers": list(disposition.get("markerNames") or [])[:8]})


# ---------------------------------------------------------------------------
# Source store / manifest helpers


def _resolve_path(path_value, base_dir=None):
    path = Path(str(path_value))
    if path.is_absolute():
        return path.resolve()
    root = Path(base_dir).resolve() if base_dir not in (None, "") else Path.cwd()
    return (root / path).resolve()


def _manifest_base_dir(manifest, base_dir=None):
    if base_dir not in (None, ""):
        return Path(base_dir).resolve()
    for key in ("_manifestBaseDir", "_baseDir", "_weeklyLockInBaseDir"):
        value = manifest.get(key) if isinstance(manifest, dict) else None
        if value not in (None, ""):
            return Path(str(value)).resolve()
    return Path.cwd()


def load_reference_manifest(manifest_or_path, *, base_dir=None):
    """Return ``(manifest_copy, info)`` with the exact manifest digest."""
    if isinstance(manifest_or_path, (str, Path)):
        path = Path(manifest_or_path)
        try:
            raw = path.read_bytes()
        except OSError as error:
            raise WeeklyGateResolutionError(
                f"cannot read weekly Lock-In reference manifest: {error}",
                code="WEEKLY_GATE_MANIFEST_UNREADABLE") from error
        try:
            manifest = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise WeeklyGateResolutionError(
                f"weekly Lock-In reference manifest is not valid JSON: {error}",
                code="WEEKLY_GATE_MANIFEST_INVALID") from error
        if not isinstance(manifest, dict):
            raise WeeklyGateResolutionError(
                "weekly Lock-In reference manifest must be a JSON object",
                code="WEEKLY_GATE_MANIFEST_INVALID")
        info = {
            "manifestPath": str(path.resolve()),
            "manifestSha256": hashlib.sha256(raw).hexdigest(),
            "manifestSource": "file",
            "baseDir": str(Path(base_dir).resolve() if base_dir not in (None, "")
                           else path.resolve().parent),
        }
        return copy.deepcopy(manifest), info
    if isinstance(manifest_or_path, dict):
        manifest = copy.deepcopy(manifest_or_path)
        info = {
            "manifestPath": manifest.get("_manifestSourcePath"),
            "manifestSha256": sha256_canonical(manifest),
            "manifestSource": "mapping",
            "baseDir": str(_manifest_base_dir(manifest, base_dir)),
        }
        return manifest, info
    raise WeeklyGateResolutionError(
        "weekly Lock-In reference manifest must be a mapping or JSON path",
        code="WEEKLY_GATE_MANIFEST_INVALID")


def _open_readonly_store(source_store, *, base_dir=None, require_hash=False):
    if isinstance(source_store, (str, Path)):
        store = {"path": str(source_store)}
    elif isinstance(source_store, dict):
        store = copy.deepcopy(source_store)
    else:
        raise WeeklyGateResolutionError(
            "weekly Lock-In manifest requires a sourceStore mapping or path",
            code="WEEKLY_GATE_SOURCE_STORE_MISSING")
    path_value = (store.get("path") or store.get("databasePath")
                  or store.get("sqlitePath"))
    if path_value in (None, ""):
        raise WeeklyGateResolutionError(
            "sourceStore.path is required for canonical weekly resolution",
            code="WEEKLY_GATE_SOURCE_STORE_MISSING")
    path = _resolve_path(path_value, base_dir)
    if not path.is_file():
        raise WeeklyGateResolutionError(
            f"frozen source store does not exist: {path}",
            code="WEEKLY_GATE_SOURCE_STORE_MISSING",
            details={"path": str(path)})
    kind = str(store.get("kind") or store.get("type")
               or "sqlite_read_only").strip().casefold()
    if kind not in ("sqlite_read_only", "sqlite", "sqlite_store",
                    "frozen_sqlite_read_only"):
        raise WeeklyGateResolutionError(
            f"unsupported sourceStore kind {kind!r}; C04 requires a frozen "
            "read-only SQLite source store",
            code="WEEKLY_GATE_SOURCE_STORE_UNSUPPORTED", details={"kind": kind})
    actual_sha = sha256_file(path)
    expected_sha = (store.get("sha256") or store.get("fileSha256")
                    or store.get("sqliteSha256"))
    if expected_sha not in (None, ""):
        if not _is_hex64(str(expected_sha)):
            raise WeeklyGateResolutionError(
                "sourceStore.sha256 must be a 64-hex SHA-256 digest",
                code="WEEKLY_GATE_SOURCE_STORE_HASH_INVALID")
        if str(expected_sha).lower() != actual_sha:
            raise WeeklyGateResolutionError(
                "source store file SHA-256 disagrees with the reference "
                "manifest (frozen source changed or wrong store declared)",
                code="WEEKLY_GATE_SOURCE_STORE_HASH_MISMATCH",
                details={"expected": str(expected_sha).lower(),
                         "actual": actual_sha})
    elif require_hash:
        raise WeeklyGateResolutionError(
            "real weekly resolution requires sourceStore.sha256 to bind the "
            "read-only frozen source store",
            code="WEEKLY_GATE_SOURCE_STORE_HASH_REQUIRED")
    uri = "file:" + quote(str(path)) + "?mode=ro"
    try:
        db = sqlite3.connect(uri, uri=True, timeout=30)
    except sqlite3.Error as error:
        raise WeeklyGateResolutionError(
            f"cannot open frozen source store read-only: {error}",
            code="WEEKLY_GATE_SOURCE_STORE_UNREADABLE") from error
    try:
        db.execute("PRAGMA query_only=ON")
        db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
    except sqlite3.Error as error:
        db.close()
        raise WeeklyGateResolutionError(
            f"frozen source store is not a readable SQLite database: {error}",
            code="WEEKLY_GATE_SOURCE_STORE_UNREADABLE") from error
    info = {
        "kind": "sqlite_read_only",
        "path": str(path),
        "sha256": actual_sha,
        "declaredSha256": (str(expected_sha).lower()
                           if expected_sha not in (None, "") else None),
        "readOnly": True,
        "queryOnly": True,
        "rowHashes": copy.deepcopy(store.get("rowHashes") or {}),
    }
    return db, info


def _fetch_candidate_forecast_export(candidate, *, base_dir=None,
                                     evidence_is_real=False):
    export_ref = (candidate.get("forecastExport")
                  or candidate.get("forecastExportPath")
                  or candidate.get("candidateForecastExport"))
    export_sha = (candidate.get("forecastExportSha256")
                  or candidate.get("candidateForecastExportSha256"))
    if isinstance(export_ref, dict):
        inline = True
        export = copy.deepcopy(export_ref)
        if export_sha in (None, "") and export.get("exportSha256"):
            export_sha = export.get("exportSha256")
        actual_sha = sha256_canonical(export)
        info = {
            "source": "inline",
            "sha256": actual_sha,
            "declaredSha256": (str(export_sha).lower()
                               if export_sha not in (None, "") else None),
        }
    elif isinstance(export_ref, (str, Path)):
        inline = False
        path = _resolve_path(export_ref, base_dir)
        if not path.is_file():
            raise WeeklyGateResolutionError(
                f"candidate forecast export does not exist: {path}",
                code="WEEKLY_GATE_CANDIDATE_FORECAST_EXPORT_MISSING")
        raw = path.read_bytes()
        actual_sha = hashlib.sha256(raw).hexdigest()
        try:
            export = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise WeeklyGateResolutionError(
                f"candidate forecast export is not valid JSON: {error}",
                code="WEEKLY_GATE_CANDIDATE_FORECAST_EXPORT_INVALID") from error
        info = {
            "source": "file",
            "path": str(path),
            "sha256": actual_sha,
            "declaredSha256": (str(export_sha).lower()
                               if export_sha not in (None, "") else None),
        }
    else:
        raise WeeklyGateResolutionError(
            "manifest candidate requires an immutable candidate forecast "
            "export path or inline export mapping",
            code="WEEKLY_GATE_CANDIDATE_FORECAST_EXPORT_MISSING")
    if not isinstance(export, dict):
        raise WeeklyGateResolutionError(
            "candidate forecast export must be a JSON object",
            code="WEEKLY_GATE_CANDIDATE_FORECAST_EXPORT_INVALID")
    if export_sha not in (None, ""):
        if not _is_hex64(str(export_sha)):
            raise WeeklyGateResolutionError(
                "candidate.forecastExportSha256 must be a 64-hex SHA-256",
                code="WEEKLY_GATE_CANDIDATE_FORECAST_EXPORT_HASH_INVALID")
        if str(export_sha).lower() != actual_sha:
            raise WeeklyGateResolutionError(
                "candidate forecast export SHA-256 disagrees with the "
                "declared immutable export",
                code="WEEKLY_GATE_CANDIDATE_FORECAST_EXPORT_HASH_MISMATCH",
                details={"expected": str(export_sha).lower(),
                         "actual": actual_sha})
    elif evidence_is_real:
        raise WeeklyGateResolutionError(
            "real weekly resolution requires candidate.forecastExportSha256 "
            "to bind the immutable candidate forecast export",
            code="WEEKLY_GATE_CANDIDATE_FORECAST_EXPORT_HASH_REQUIRED")
    return export, info


# ---------------------------------------------------------------------------
# SQLite row readers (direct read-only selects; size-safe and cutoff-aware)


def _table_exists(db, name):
    try:
        return bool(db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (str(name),)).fetchone())
    except sqlite3.Error:
        return False


def _table_columns(db, table):
    try:
        return [row[1] for row in db.execute(
            f"PRAGMA table_info({table})").fetchall()]
    except sqlite3.Error:
        return []


def _json_object(value, default=None):
    if isinstance(value, dict):
        return value
    if value in (None, ""):
        return copy.deepcopy(default if default is not None else {})
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return copy.deepcopy(default if default is not None else {})
    return parsed if isinstance(parsed, (dict, list)) else copy.deepcopy(
        default if default is not None else {})


def _fetch_decision_row(db, decision_id):
    if not _table_exists(db, "lock_in_decisions"):
        return None, None
    columns = [
        "decision_id", "league_id", "roster_id", "player_id", "week",
        "decision_at", "deadline", "score_to_beat", "game_ids", "action",
        "score_source", "eligibility_source", "forecast_issued_at",
        "schedule_version", "model_version", "scoring_version",
        "scoring_weights", "comparison_scope", "odds", "game_inputs",
        "recorded_at",
    ]
    available = set(_table_columns(db, "lock_in_decisions"))
    select = [col if col in available else "NULL" for col in columns]
    row = db.execute(
        "SELECT " + ",".join(select) + " FROM lock_in_decisions "
        "WHERE decision_id=?", (str(decision_id),)).fetchone()
    if row is None:
        return None, None
    values = dict(zip(columns, row))
    try:
        decision = {
            "decisionId": values["decision_id"],
            "leagueId": values["league_id"],
            "rosterId": values["roster_id"],
            "playerId": values["player_id"],
            "week": values["week"],
            "decisionAt": values["decision_at"],
            "deadline": values["deadline"],
            "scoreToBeat": values["score_to_beat"],
            "gameIds": json.loads(values["game_ids"] or "[]"),
            "action": values["action"],
            "scoreSource": values["score_source"],
            "eligibilitySource": values["eligibility_source"],
            "forecastIssuedAt": values["forecast_issued_at"],
            "issuedAt": values["forecast_issued_at"],
            "scheduleVersion": values["schedule_version"],
            "modelVersion": values["model_version"],
            "scoringVersion": values["scoring_version"],
            "scoringWeights": json.loads(values["scoring_weights"] or "{}"),
            "comparisonScope": values["comparison_scope"],
            "odds": json.loads(values["odds"] or "{}"),
            "gameInputs": json.loads(values["game_inputs"] or "[]"),
            "recordedAt": values["recorded_at"],
        }
    except (TypeError, ValueError):
        return None, None
    row_hash = sha256_canonical({
        "table": "lock_in_decisions",
        "row": values,
    })
    return decision, row_hash


def _fetch_evidence_rows(db, decision_id):
    if not _table_exists(db, "lock_in_decision_evidence"):
        return []
    columns = [
        "decision_id", "evidence_revision", "evidence_version",
        "evidence_class", "verification_status", "authoritative_verified",
        "excluded_from_evidence", "group_key", "selection_rule_version",
        "canonical_identity", "payload", "recorded_at",
    ]
    available = set(_table_columns(db, "lock_in_decision_evidence"))
    select = [col if col in available else "NULL" for col in columns]
    rows = db.execute(
        "SELECT " + ",".join(select) + " FROM lock_in_decision_evidence "
        "WHERE decision_id=? ORDER BY evidence_revision",
        (str(decision_id),)).fetchall()
    result = []
    for row in rows:
        values = dict(zip(columns, row))
        try:
            payload = json.loads(values.get("payload") or "{}")
        except (TypeError, ValueError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        result.append({
            "values": values,
            "payload": payload,
            "revision": values.get("evidence_revision"),
            "recordedAt": values.get("recorded_at"),
            "rowSha256": sha256_canonical({
                "table": "lock_in_decision_evidence",
                "row": values,
            }),
        })
    return result


def _select_evidence_asof(rows, cutoff_dt, *, expected_revision=None,
                          expected_revision_id=None):
    visible = []
    expected_row = None
    for item in rows:
        parsed = _parse_ts(item.get("recordedAt"))
        attached_raw = item.get("payload", {}).get("evidenceAttachedAt")
        attached = _parse_ts(attached_raw) if attached_raw not in (None, "") else None
        if expected_revision is not None and item.get("revision") == expected_revision:
            expected_row = item
        available = bool(parsed is not None and parsed <= cutoff_dt
                         and (attached is None or attached <= cutoff_dt))
        if available:
            visible.append(item)
    if not visible:
        return None, ["missing_decision_evidence_revision_at_cutoff"]
    visible.sort(key=lambda item: (int(item.get("revision") or 0),
                                   item.get("recordedAt") or ""))
    selected = visible[-1]
    if expected_revision is not None:
        if expected_row is None:
            return None, ["unknown_declared_evidence_revision"]
        if expected_row is not selected:
            return None, ["evidence_revision_not_available_at_evaluation_cutoff"]
    if expected_revision_id is not None:
        canonical_id = _evidence_revision_id(selected)
        payload_id = selected["payload"].get("evidenceRevisionId")
        if str(expected_revision_id) not in (
                canonical_id, str(payload_id) if payload_id else None):
            return None, ["evidence_revision_id_mismatch"]
    return selected, []


def _evidence_revision_id(evidence_row):
    return (
        f"{evidence_row['values'].get('decision_id')}:"
        f"{evidence_row.get('revision')}:{evidence_row.get('rowSha256')}"
    )


def _snapshot_row(db, league, roster, issued_at):
    """Resolve one exact saved snapshot revision for weekly-gate verification.

    D16: exact-revision selection uses the shared canonical snapshot identity
    resolver (same eligibility/conflict rules as roster/player lookup and
    Lock-In, without falling back to a different instant).  Returns
    ``(snapshot, info, row, selection)``; when the requested revision is
    missing/conflicted/ineligible the payload triple is ``(None, None, None)``
    and ``selection`` carries the specific status/reason code.
    """
    if not _table_exists(db, "snapshots"):
        return None, None, None, None
    target = _norm_ts(issued_at, "forecastIssuedAt")
    target_dt = _parse_ts(target)
    resolution = snapshot_identity.resolve_snapshot_rows(
        db, league=str(league), roster=str(roster))
    selection = snapshot_identity.select_snapshot(
        resolution, requested_issued_at=target_dt, allow_fallback=False,
        purpose="weekly_gate_baseline_snapshot")
    if not selection["available"]:
        return None, None, None, selection
    identity = selection["identity"]
    snapshot = identity["payload"]
    body_sha256 = (identity.get("rawBodySha256")
                   or identity.get("bodySha256"))
    info = {
        "leagueId": str(league),
        "rosterId": str(roster),
        "issuedAt": target,
        "storedIssuedAt": identity["issuedAt"],
        "storedIssuedKey": identity["representativeStoredIssued"],
        "storedIssuedKeys": list(identity.get("storedKeys") or []),
        "equivalentStoredKeys": list(
            identity.get("equivalentStoredKeys") or []),
        "bodySha256": body_sha256,
        "snapshotSha256": sha256_canonical(snapshot),
        "resolutionStatus": selection.get("status"),
        "resolvedByPublicationIdentity": bool(
            identity.get("resolvedByPublicationIdentity")),
    }
    row = {
        "table": "snapshots",
        "league": str(league), "roster": str(roster),
        "issued": identity["issuedAt"],
        "bodySha256": body_sha256,
        "snapshotSha256": info["snapshotSha256"],
    }
    return snapshot, info, row, selection


def _result_rows(db, decision_id):
    if not _table_exists(db, "lock_in_decision_results"):
        return []
    columns = _table_columns(db, "lock_in_decision_results")
    select = [col if col in columns else "NULL" for col in (
        "decision_id", "recorded_at", "grade_status", "reason", "payload",
        "finalization_cutoff", "result_identity", "result_mode",
        "cutoff_source", "result_revision")]
    rows = db.execute(
        "SELECT " + ",".join(select) + " FROM lock_in_decision_results "
        "WHERE decision_id=? ORDER BY recorded_at", (str(decision_id),)).fetchall()
    result = []
    for row in rows:
        values = dict(zip((
            "decision_id", "recorded_at", "grade_status", "reason", "payload",
            "finalization_cutoff", "result_identity", "result_mode",
            "cutoff_source", "result_revision"), row))
        try:
            payload = json.loads(values.get("payload") or "{}")
        except (TypeError, ValueError):
            payload = {}
        values["payload"] = payload
        result.append({
            "values": values,
            "rowSha256": sha256_canonical({
                "table": "lock_in_decision_results", "row": values}),
        })
    return result


def _fetch_linked_evidence_records(db, evidence_ids, cutoff_dt):
    if not evidence_ids:
        return [], []
    if not _table_exists(db, "lock_in_evidence_records"):
        return [{
            "evidenceId": str(item),
            "missing": True,
            "blockers": ["EVIDENCE_RECORD_MISSING"],
            "visibleAtCutoff": True,
        } for item in evidence_ids], ["EVIDENCE_RECORD_MISSING"]
    available = set(_table_columns(db, "lock_in_evidence_records"))
    wanted_columns = [
        "evidence_id", "source", "source_evidence_id", "observed_at",
        "imported_at", "evidence_type", "payload_hash", "verified", "payload",
        "evidence_version", "verification_contract_version",
        "verification_status", "verification_method", "source_identity",
        "artifact_digest", "verification_blockers",
        "claimed_source_published_at", "verified_source_published_at",
        "verified_at", "synthetic", "retention_expires_at",
        "structural_status", "verification_result", "capture_id",
        "provider_published_at", "actual_observed_at", "fixture_only",
        "provider_proof", "capture_manifest", "verification_disposition",
    ]
    select = [col if col in available else "NULL" for col in wanted_columns]
    placeholders = ",".join("?" for _ in evidence_ids)
    rows = db.execute(
        "SELECT " + ",".join(select) + " FROM lock_in_evidence_records "
        f"WHERE evidence_id IN ({placeholders})",
        [str(item) for item in evidence_ids]).fetchall()
    by_id = {}
    for row in rows:
        values = dict(zip(wanted_columns, row))
        by_id[str(values["evidence_id"])] = values
    records = []
    blockers = []
    for evidence_id in evidence_ids:
        evidence_id = str(evidence_id)
        values = by_id.get(evidence_id)
        if values is None:
            records.append({
                "evidenceId": evidence_id, "missing": True,
                "visibleAtCutoff": True,
                "blockers": ["EVIDENCE_RECORD_MISSING"],
            })
            if "EVIDENCE_RECORD_MISSING" not in blockers:
                blockers.append("EVIDENCE_RECORD_MISSING")
            continue
        payload = _json_object(values.get("payload"), {})
        source_identity = _json_object(values.get("source_identity"), {})
        record_blockers = _json_object(values.get("verification_blockers"), [])
        if not isinstance(record_blockers, list):
            record_blockers = []
        disposition = _json_object(values.get("verification_disposition"), {})
        if not isinstance(disposition, dict):
            disposition = {}
        provider_proof = _json_object(values.get("provider_proof"), None)
        if provider_proof == {} and values.get("provider_proof") in (None, "null"):
            provider_proof = None
        capture_manifest = _json_object(values.get("capture_manifest"), None)
        if capture_manifest == {} and values.get("capture_manifest") in (None, "null"):
            capture_manifest = None
        imported_dt = _parse_ts(values.get("imported_at"))
        verified_dt = _parse_ts(values.get("verified_at"))
        retention_raw = values.get("retention_expires_at")
        retention_dt = _parse_ts(retention_raw) if retention_raw not in (None, "") else None
        visible = bool(
            imported_dt is not None and imported_dt <= cutoff_dt
            and (verified_dt is None or verified_dt <= cutoff_dt)
            and (retention_dt is None or retention_dt > cutoff_dt))
        record = {
            "evidenceId": evidence_id,
            "source": values.get("source"),
            "sourceEvidenceId": values.get("source_evidence_id"),
            "observedAt": values.get("observed_at"),
            "claimedSourcePublishedAt": (
                values.get("claimed_source_published_at")
                or values.get("observed_at")),
            "importedAt": values.get("imported_at"),
            "evidenceType": values.get("evidence_type"),
            "payloadHash": values.get("payload_hash"),
            "verified": bool(values.get("verified")),
            "payload": payload,
            "evidenceVersion": (
                payload.get("evidenceVersion")
                or values.get("evidence_version")
                or "lock-in-evidence-record-1"),
            "evidenceVerificationContractVersion": (
                values.get("verification_contract_version")),
            "verificationStatus": (
                values.get("verification_status") or "legacy_unverified"),
            "verificationResult": (
                values.get("verification_result") or "legacy_downgraded"),
            "verificationMethod": (
                values.get("verification_method") or "legacy_claim_only"),
            "structuralStatus": (
                values.get("structural_status") or "legacy_unvalidated"),
            "structurallyValid": (
                disposition.get("structurallyValid")
                if isinstance(disposition, dict)
                and "structurallyValid" in disposition
                else values.get("structural_status") == "structurally_valid"),
            "independentVerified": bool(
                disposition.get("independentVerified")
                if isinstance(disposition, dict)
                and "independentVerified" in disposition
                else False),
            "metadataVerified": bool(
                disposition.get("metadataVerified")
                if isinstance(disposition, dict) else False),
            "sourceIdentity": source_identity,
            "artifactDigest": values.get("artifact_digest"),
            "verificationBlockers": list(record_blockers),
            "verifiedSourcePublishedAt": (
                values.get("verified_source_published_at")),
            "verifiedAt": values.get("verified_at"),
            "providerPublishedAt": values.get("provider_published_at"),
            "actualObservedAt": values.get("actual_observed_at"),
            "captureId": values.get("capture_id"),
            "providerProof": provider_proof,
            "captureManifest": capture_manifest,
            "fixtureOnly": bool(values.get("fixture_only")),
            "synthetic": bool(values.get("synthetic")),
            "retentionExpiresAt": values.get("retention_expires_at"),
            "verificationDisposition": disposition,
            "visibleAtCutoff": visible,
            "missing": False,
            "rowSha256": sha256_canonical({
                "table": "lock_in_evidence_records", "row": values}),
        }
        record_blockers_final = []
        if not visible:
            record_blockers_final.append(
                "EVIDENCE_RECORD_NOT_AVAILABLE_AT_EVALUATION_CUTOFF")
        c03_disposition = None
        if (getattr(lock_in, "EVIDENCE_VERIFICATION_VERSION", None)
                == C03_VERIFICATION_CONTRACT_VERSION
                and callable(getattr(
                    lock_in, "evidence_record_verification_disposition", None))):
            c03_record = {
                **record,
                "detail": payload.get("detail"),
                "verification": {
                    "contractVersion": record.get(
                        "evidenceVerificationContractVersion"),
                    "fixtureOnly": record.get("fixtureOnly"),
                    "synthetic": record.get("synthetic"),
                    "structuralStatus": record.get("structuralStatus"),
                },
            }
            try:
                c03_disposition = (
                    lock_in.evidence_record_verification_disposition(c03_record))
            except Exception:
                c03_disposition = None
            if isinstance(c03_disposition, dict):
                record["c03VerificationDisposition"] = copy.deepcopy(
                    c03_disposition)
                if c03_disposition.get("independentVerified") is not True:
                    record["c03IndependentVerified"] = False
                else:
                    record["c03IndependentVerified"] = True
                for code in (c03_disposition.get("blockers") or []):
                    if code not in record_blockers:
                        record_blockers.append(str(code))
                    if code not in record_blockers_final:
                        record_blockers_final.append(str(code))
        independent = record_verified_independently(record)
        if record.get("c03IndependentVerified") is False:
            independent = False
        if independent:
            pass
        else:
            if not record_blockers and not record_blockers_final:
                record_blockers_final.append("EVIDENCE_RECORD_NOT_VERIFIED")
            if record.get("fixtureOnly") or record.get("synthetic"):
                record_blockers_final.append("SYNTHETIC_ARTIFACT")
            if record.get("evidenceVerificationContractVersion") != (
                    C03_VERIFICATION_CONTRACT_VERSION):
                record_blockers_final.append(
                    "LEGACY_OR_UNSUPPORTED_EVIDENCE_CONTRACT")
            for code in record_blockers:
                if code not in record_blockers_final:
                    record_blockers_final.append(str(code))
        if record.get("c03IndependentVerified") is True and not record[
                "blockers"] and visible and record_verified_independently(record):
            record["blockers"] = []
        record["blockers"] = list(dict.fromkeys(record_blockers_final))
        record["independentlyVerified"] = bool(
            visible and not record["blockers"]
            and record_verified_independently(record)
            and record.get("c03IndependentVerified") is not False)
        if not record["independentlyVerified"]:
            for code in record["blockers"]:
                if code not in blockers:
                    blockers.append(code)
        records.append(record)
    return records, list(dict.fromkeys(blockers))


def record_verified_independently(record):
    """Current C03 independent verification contract for a linked record.

    Baseline tree v2 inline/retained self-reported records or fixture-only
    capture metadata never pass.  C03 v3 records must carry the structured
    disposition, independent verification flag, non-fixture capture/provider
    proof, artifact digest, source record identity and no blockers.
    """
    if not isinstance(record, dict):
        return False
    if record.get("missing"):
        return False
    if record.get("visibleAtCutoff") is False:
        return False
    if record.get("fixtureOnly") or record.get("synthetic"):
        return False
    if record.get("verified") is not True:
        return False
    if record.get("verificationStatus") != "independently_verified":
        return False
    if record.get("evidenceVerificationContractVersion") != (
            C03_VERIFICATION_CONTRACT_VERSION):
        return False
    if record.get("structuralStatus") not in (None, "structurally_valid"):
        return False
    if record.get("structurallyValid") is False:
        return False
    if record.get("verificationBlockers"):
        return False
    if _scan_markers(record.get("payload") or {})["markers"]:
        return False
    disposition = record.get("verificationDisposition")
    if isinstance(disposition, dict) and disposition:
        if disposition.get("independentVerified") is not True:
            return False
        if disposition.get("fixtureOnly") or disposition.get("synthetic"):
            return False
        if disposition.get("structurallyValid") is not True:
            return False
        if disposition.get("structuralStatus") not in (
                None, "structurally_valid"):
            return False
        if disposition.get("blockers"):
            return False
    method = str(record.get("verificationMethod") or "").strip().casefold()
    if not method or method in (
            "claim_only_declaration", "legacy_claim_only", "legacy_claim_only_v1",
            "legacy_declaration_only_v1", "legacy_v2_inline_export_downgraded",
            "legacy_v2_retained_artifact_downgraded", "inline_export_structural_only",
            "unsupported_evidence_channel", "unverified_timestamp_method",
            "rejected_synthetic_artifact", "unsupported_timestamp_method",
            "configured_capture_registry_unavailable"):
        return False
    if not _is_hex64(str(record.get("artifactDigest") or "")):
        return False
    identity = record.get("sourceIdentity")
    if not isinstance(identity, dict) or not identity.get("sourceRecordId"):
        return False
    capture_id = record.get("captureId") or identity.get("captureId")
    provider_proof = record.get("providerProof") or identity.get("providerProof")
    if not (capture_id or provider_proof):
        return False
    return True


def _decision_view_with_evidence(decision, evidence_row):
    payload = copy.deepcopy(evidence_row["payload"])
    values = evidence_row["values"]
    payload = {
        **payload,
        "persisted": True,
        "persistedRevision": evidence_row.get("revision"),
        "persistedAt": evidence_row.get("recordedAt"),
    }
    classification = payload.get("classification") or {}
    verification = payload.get("verification") or {}
    eligibility = payload.get("prospectiveEligibility") or {}
    view = copy.deepcopy(decision)
    view.update({
        "evidence": payload,
        "evidenceVersion": (payload.get("version") or payload.get("evidenceVersion")
                            or values.get("evidence_version")),
        "evidenceClass": (classification.get("evidenceClass")
                          or values.get("evidence_class")),
        "timingClass": classification.get("timingClass"),
        "retrospective": classification.get("timingClass") == "retrospective",
        "contemporaneous": classification.get("timingClass") == "contemporaneous",
        "selfReported": classification.get("verificationClass") == "self_reported",
        "verificationStatus": (
            verification.get("verificationStatus")
            or verification.get("status")
            or values.get("verification_status")),
        "verificationClass": classification.get("verificationClass"),
        "authoritativeVerified": bool(
            verification.get("authoritativeVerified")
            if "authoritativeVerified" in verification
            else values.get("authoritative_verified")),
        "independentSourceVerified": bool(
            verification.get("independentSourceVerified")),
        "evidenceVerificationContractVersion": verification.get("contractVersion"),
        "evidenceVerificationMethod": verification.get("verificationMethod"),
        "evidenceSourceIdentity": verification.get("sourceIdentity"),
        "evidenceArtifactDigest": verification.get("artifactDigest"),
        "evidenceVerificationBlockers": list(
            verification.get("verificationBlockers")
            or verification.get("blockers") or []),
        "excludedFromEvidence": bool(
            classification.get("excludedFromEvidence")
            if "excludedFromEvidence" in classification
            else values.get("excluded_from_evidence")),
        "exclusionReason": classification.get("exclusionReason"),
        "prospectiveEligible": bool(eligibility.get("eligible")),
        "authoritativeProspectiveEligible": bool(
            eligibility.get("authoritativeEligible")),
        "prospectiveBlockers": list(eligibility.get("blockers") or []),
        "groupKey": payload.get("groupKey") or values.get("group_key"),
        "selectionRuleVersion": (
            (payload.get("selectionRule") or {}).get("version")
            or values.get("selection_rule_version")),
        "evidenceRecordIds": list(payload.get("evidenceRecordIds") or []),
        "evidenceRevision": evidence_row.get("revision"),
        "evidenceRevisionCount": len(
            payload.get("evidenceHistory") or []) or None,
    })
    return view


def _c03_evidence_is_authoritative(evidence_row, *, linked_records,
                                   evaluation_cutoff_dt, relevant_cutoff_dt,
                                   decision_view=None):
    """Return ``(authoritative, blockers)`` for a decision evidence revision."""
    blockers = []
    if (decision_view is not None
            and getattr(lock_in, "EVIDENCE_VERIFICATION_VERSION", None)
            == C03_VERIFICATION_CONTRACT_VERSION
            and callable(getattr(
                lock_in, "decision_evidence_verification_disposition", None))):
        try:
            decision_disposition = (
                lock_in.decision_evidence_verification_disposition(
                    decision_view))
        except Exception:
            decision_disposition = None
        if isinstance(decision_disposition, dict):
            if decision_disposition.get("migrationDowngraded"):
                blockers.append("evidence_revision_downgraded_by_migration")
            if decision_disposition.get("independentVerified") is not True or                     decision_disposition.get("authoritativeVerified") is not True:
                blockers.append(
                    "c03_decision_evidence_not_independently_verified")
            for code in (decision_disposition.get("blockers") or []):
                if code not in blockers:
                    blockers.append(str(code))
    payload = evidence_row["payload"]
    values = evidence_row["values"]
    evidence_version = (payload.get("version") or payload.get("evidenceVersion")
                        or values.get("evidence_version"))
    if evidence_version != C03_DECISION_EVIDENCE_VERSION:
        blockers.append("legacy_or_unverified_decision_evidence_contract")
    verification = payload.get("verification") or {}
    classification = payload.get("classification") or {}
    eligibility = payload.get("prospectiveEligibility") or {}
    contract_version = verification.get("contractVersion")
    if contract_version != C03_VERIFICATION_CONTRACT_VERSION:
        blockers.append("c03_verification_contract_not_integrated_or_legacy")
    if payload.get("migration") and isinstance(payload.get("migration"), dict) and (
            payload["migration"].get("reclassified")
            or payload["migration"].get("downgraded")):
        blockers.append("evidence_revision_downgraded_by_migration")
    if verification.get("verificationStatus") not in (
            "independently_verified", "verified_authoritative",
            "verified_independent"):
        blockers.append("verification_status_not_independently_verified")
    if verification.get("authoritativeVerified") is not True or \
            values.get("authoritative_verified") not in (1, True):
        blockers.append("authoritative_verified_not_true")
    if classification.get("evidenceClass") not in (
            "independently_verified_contemporaneous",
            "independently_verified"):
        blockers.append("evidence_class_not_independently_verified_contemporaneous")
    if classification.get("excludedFromEvidence") or \
            values.get("excluded_from_evidence") in (1, True):
        blockers.append("excluded_from_evidence")
    if eligibility.get("eligible") is not True:
        blockers.append("prospective_eligible_not_true")
    if eligibility.get("authoritativeEligible") is not True:
        blockers.append("authoritative_prospective_eligible_not_true")
    if list(eligibility.get("blockers") or []) or list(
            verification.get("verificationBlockers")
            or verification.get("blockers") or []):
        blockers.append("verification_or_prospective_blockers_present")
    linked = list(linked_records or [])
    if not linked:
        blockers.append("missing_linked_independently_verified_records")
    for record in linked:
        if not record.get("independentlyVerified"):
            blockers.append("linked_evidence_record_not_independently_verified")
            for code in record.get("blockers") or []:
                if code not in blockers:
                    blockers.append(str(code))
            continue
        observed_raw = (
            record.get("providerPublishedAt")
            or record.get("actualObservedAt")
            or record.get("verifiedSourcePublishedAt")
            or record.get("observedAt"))
        observed_dt = _parse_ts(observed_raw)
        if observed_dt is None:
            blockers.append("missing_verified_evidence_observation_timestamp")
        elif relevant_cutoff_dt is not None and observed_dt >= relevant_cutoff_dt:
            blockers.append("evidence_observed_at_or_after_relevant_cutoff")
        imported_dt = _parse_ts(record.get("importedAt"))
        if imported_dt is None or imported_dt > evaluation_cutoff_dt:
            blockers.append("evidence_record_not_available_at_evaluation_cutoff")
    blockers = list(dict.fromkeys(blockers))
    return (not blockers), blockers


def _format_decision_timing(decision, evidence_row):
    payload = evidence_row["payload"] if evidence_row else {}
    claimed = payload.get("claimed") or {}
    timing = payload.get("timing") or {}
    decision_dt = _parse_ts(decision.get("decisionAt"))
    recorded_dt = _parse_ts(decision.get("recordedAt"))
    forecast_dt = _parse_ts(decision.get("forecastIssuedAt"))
    deadline_raw = decision.get("deadline")
    deadline_dt = _parse_ts(deadline_raw) if deadline_raw not in (None, "") else None
    if deadline_raw not in (None, "") and deadline_dt is None:
        return None, ["corrupted_deadline_timestamp"]
    game_tipoffs = []
    for entry in decision.get("gameInputs") or []:
        if not isinstance(entry, dict):
            continue
        raw = entry.get("tipoff")
        parsed = _parse_ts(raw) if raw not in (None, "") else None
        if raw not in (None, "") and parsed is None:
            return None, ["corrupted_game_tipoff_timestamp"]
        if parsed is not None:
            game_tipoffs.append((parsed, str(entry.get("gameId"))))
    timing_cutoff = _parse_ts(timing.get("relevantCutoffAt"))
    candidates = [deadline_dt] if deadline_dt is not None else []
    if game_tipoffs:
        candidates.append(min(game_tipoffs, key=lambda item: item[0])[0])
    if not candidates:
        return None, ["missing_verified_deadline_or_tipoff"]
    relevant_cutoff = min(candidates)
    blockers = []
    if timing_cutoff is not None and timing_cutoff != relevant_cutoff:
        blockers.append("evidence_relevant_cutoff_mismatch")
    if decision_dt is None:
        blockers.append("missing_or_invalid_decision_timestamp")
    if recorded_dt is None:
        blockers.append("missing_or_invalid_recorded_timestamp")
    if forecast_dt is None:
        blockers.append("missing_or_invalid_forecast_issued_timestamp")
    if decision_dt is not None and decision_dt >= relevant_cutoff:
        blockers.append("decision_at_or_after_relevant_cutoff")
    if forecast_dt is not None and decision_dt is not None and forecast_dt > decision_dt:
        blockers.append("forecast_issued_after_decision")
    if forecast_dt is not None and forecast_dt >= relevant_cutoff:
        blockers.append("forecast_issued_at_or_after_relevant_cutoff")
    if deadline_dt is not None and decision_dt is not None and deadline_dt <= decision_dt:
        blockers.append("decision_at_or_after_deadline")
    return {
        "decisionAt": decision_dt.isoformat() if decision_dt else None,
        "recordedAt": recorded_dt.isoformat() if recorded_dt else None,
        "forecastIssuedAt": forecast_dt.isoformat() if forecast_dt else None,
        "deadline": deadline_dt.isoformat() if deadline_dt else None,
        "deadlineClaimed": str(claimed.get("deadline"))
        if claimed.get("deadline") not in (None, "") else None,
        "relevantCutoffAt": relevant_cutoff.isoformat(),
        "deadlineBasis": (
            "deadline" if deadline_dt is not None and deadline_dt == relevant_cutoff
            else "earliest_verified_game_tipoff"),
        "earliestGameTipoff": (
            game_tipoffs[0][0].isoformat() if game_tipoffs else None),
        "gameTipoffs": [
            {"gameId": gid, "tipoff": parsed.isoformat()}
            for parsed, gid in game_tipoffs],
    }, list(dict.fromkeys(blockers))


# ---------------------------------------------------------------------------
# Forecast distributions and scoring identity


def _validate_draws(raw_draws, game_id):
    if raw_draws is None or isinstance(raw_draws, (str, bytes)) or not isinstance(
            raw_draws, (list, tuple)):
        raise WeeklyGateResolutionError(
            f"forecast draws for game {game_id} must be a non-empty sequence "
            "of finite numbers",
            code="WEEKLY_GATE_INVALID_FORECAST_DRAWS",
            details={"gameId": str(game_id)})
    draws = []
    for value in raw_draws:
        number = _finite(value)
        if number is None:
            raise WeeklyGateResolutionError(
                f"forecast draws for game {game_id} must contain only finite "
                "numbers",
                code="WEEKLY_GATE_INVALID_FORECAST_DRAWS",
                details={"gameId": str(game_id)})
        draws.append(number)
    if not draws:
        raise WeeklyGateResolutionError(
            f"forecast draws for game {game_id} are empty",
            code="WEEKLY_GATE_INVALID_FORECAST_DRAWS",
            details={"gameId": str(game_id)})
    return draws


def _draws_sha256(raw_draws):
    return sha256_canonical([float(value) for value in raw_draws])


def _scoring_weights_sha(weights):
    normalized = {}
    for key, value in (weights or {}).items():
        number = _finite(value)
        if number is None:
            raise WeeklyGateResolutionError(
                "scoring weights must contain finite numbers",
                code="WEEKLY_GATE_INVALID_SCORING_WEIGHTS")
        normalized[str(key)] = float(number)
    return sha256_canonical(normalized), normalized


def _derive_strict_beat_probability(draws_by_game, score_to_beat,
                                    path_model_version, *, dependence_declaration=None):
    games = [
        {"gameId": str(game_id),
         "draws": _validate_draws(draws, game_id)}
        for game_id, draws in sorted(draws_by_game.items())
    ]
    if not games:
        raise WeeklyGateResolutionError(
            "no eligible forecast draws available for weekly probability",
            code="WEEKLY_GATE_MISSING_FORECAST_DRAWS")
    score = _finite(score_to_beat)
    if score is None:
        raise WeeklyGateResolutionError(
            "scoreToBeat must be a finite number",
            code="WEEKLY_GATE_INVALID_SCORE_TO_BEAT")
    if not path_model_version:
        path_model_version = weekly.INDEPENDENT_PATH_VERSION
    if path_model_version in WEEKLY_INDEPENDENT_PATH_VERSIONS:
        probability = weekly.strict_beat_probability(games, score)
        method = "weekly.strict_beat_probability"
        dependence = "independent"
    elif path_model_version in WEEKLY_DEPENDENCE_PATH_VERSIONS:
        declaration = dependence_declaration if isinstance(
            dependence_declaration, dict) else {}
        if declaration.get("separatelyPredeclaredDependenceGatePassed") is not True:
            raise WeeklyGateResolutionError(
                "weekly dependence path requires a separately predeclared "
                "dependence gate; independent played-game paths remain default",
                code="WEEKLY_GATE_DEPENDENCE_GATE_REQUIRED")
        seed = declaration.get("seed")
        correlation = declaration.get("roleCorrelation",
                                      weekly.SHARED_ROLE_CORRELATION)
        result = weekly.simulate_weekly_paths(
            games, score, path_model="shared_role",
            role_correlation=float(correlation), seed=seed,
            n_paths=int(declaration.get("pathDraws")
                        or weekly.DEFAULT_PATH_DRAWS))
        probability = result.get("pBeats")
        method = "weekly.simulate_weekly_paths"
        dependence = "shared_role"
        if probability is None:
            raise WeeklyGateResolutionError(
                "declared dependence path produced no weekly probability",
                code="WEEKLY_GATE_DEPENDENCE_PATH_INVALID")
    else:
        raise WeeklyGateResolutionError(
            f"unsupported weekly path model version {path_model_version!r}",
            code="WEEKLY_GATE_UNSUPPORTED_PATH_MODEL")
    if probability is None or not math.isfinite(float(probability)):
        raise WeeklyGateResolutionError(
            "weekly strict beat probability derivation produced null/non-finite",
            code="WEEKLY_GATE_PROBABILITY_DERIVATION_FAILED")
    return {
        "probability": float(probability),
        "method": method,
        "pathModelVersion": path_model_version,
        "dependence": dependence,
        "strictRule": "max draw > scoreToBeat (ties do not beat)",
        "threshold": score,
        "eligibleGameIds": [item["gameId"] for item in games],
        "drawHashes": {
            item["gameId"]: _draws_sha256(item["draws"]) for item in games
        },
    }


def _verify_derived_probability(claimed, derived, *, label, tolerance=1e-5):
    claimed_number = _finite(claimed)
    if claimed_number is None:
        return [f"missing_or_invalid_{label}_probability"]
    if abs(claimed_number - float(derived)) > tolerance:
        return [f"{label}_probability_derivation_mismatch"]
    return []


def _scoring_matches(left_weights, left_version, right_weights, right_version,
                     *, label):
    left_sha, _ = _scoring_weights_sha(left_weights)
    right_sha, _ = _scoring_weights_sha(right_weights)
    blockers = []
    if left_sha != right_sha:
        blockers.append(f"{label}_scoring_weights_mismatch")
    if str(left_version or "") != str(right_version or ""):
        blockers.append(f"{label}_scoring_version_mismatch")
    return blockers


def _resolve_origin_scoring(check_db, decision, snapshot_weights,
                            snapshot_version, *, cutoff_iso):
    """Consume C24 scoped origin scoring when available; verify compatible."""
    try:
        index = replay_origin.EvidenceIndex(check_db)
    except Exception:
        return {"available": False, "reason": "evidence_index_unavailable",
                "blockers": []}
    scoring_fn = getattr(index, "scoring_at", None)
    if not callable(scoring_fn):
        return {"available": False, "reason": "scoring_at_unavailable",
                "blockers": []}
    kwargs = {}
    # C24 adds scoped keyword args; pass when the function accepts them.
    try:
        import inspect
        signature = inspect.signature(scoring_fn)
        if "league" in signature.parameters:
            kwargs["league"] = decision.get("leagueId")
        if "season" in signature.parameters:
            season = None
            identity = (decision.get("evidence") or {}).get(
                "canonicalIdentity") or {}
            season = identity.get("season")
            if season is not None:
                kwargs["season"] = str(season)
        if "roster" in signature.parameters:
            kwargs["roster"] = decision.get("rosterId")
    except (TypeError, ValueError):
        pass
    try:
        weights, provenance = scoring_fn(
            cutoff_iso, fallback_weights=dict(snapshot_weights or {}),
            provenance="predeclared_snapshot_fallback_weights", **kwargs)
    except Exception as error:
        return {"available": False, "reason": f"scoring_resolver_error:{type(error).__name__}",
                "blockers": ["origin_scoring_resolver_error"]}
    info = {
        "available": bool(weights),
        "weightsSha256": (
            _scoring_weights_sha(weights)[0] if isinstance(weights, dict) else None),
        "scoringVersion": (provenance or {}).get("scoringVersion")
        or (provenance or {}).get("snapshotScoringVersion"),
        "provenance": copy.deepcopy(provenance),
    }
    blockers = []
    if isinstance(weights, dict) and weights:
        snapshot_sha = _scoring_weights_sha(snapshot_weights)[0]
        if _scoring_weights_sha(weights)[0] != snapshot_sha:
            # Only a strict origin snapshot can override/verify; a fallback
            # just echoes snapshot weights.  A strict conflicting snapshot is
            # a concrete wrong-scoring rejection.
            if (provenance or {}).get("source") == "origin_snapshot" and \
                    (provenance or {}).get("strictPointInTime") is True:
                blockers.append("origin_scoring_weights_disagree_with_snapshot")
            elif weights != snapshot_weights:
                blockers.append("origin_scoring_weights_mismatch")
    info["blockers"] = blockers
    return info


def _resolve_baseline_forecast(db, decision, baseline_ref, *, cutoff_dt):
    blockers = []
    league = decision.get("leagueId")
    roster = decision.get("rosterId")
    issued_at = decision.get("forecastIssuedAt")
    if baseline_ref:
        declared_issued = (baseline_ref.get("snapshotIssuedAt")
                           or baseline_ref.get("forecastRevision")
                           or baseline_ref.get("snapshotIssued"))
        if declared_issued not in (None, ""):
            try:
                norm_declared = _norm_ts(declared_issued,
                                         "baselineForecastRef.snapshotIssuedAt")
            except WeeklyGateResolutionError:
                return None, ["invalid_declared_baseline_snapshot_issued_at"]
            try:
                norm_actual = _norm_ts(issued_at, "decision.forecastIssuedAt")
            except WeeklyGateResolutionError:
                norm_actual = None
            if norm_declared != norm_actual:
                blockers.append("declared_baseline_snapshot_mismatch")
    try:
        snapshot, snapshot_info, snapshot_row, snapshot_selection = _snapshot_row(
            db, league, roster, issued_at)
    except WeeklyGateResolutionError:
        return None, ["invalid_decision_forecast_issued_at"]
    if snapshot is None:
        if snapshot_selection is not None and snapshot_selection.get(
                "status") in ("unavailable_conflict", "unavailable_ineligible"):
            kind = ("conflict"
                    if snapshot_selection.get("status") == "unavailable_conflict"
                    else "ineligible")
            identity_blockers = [f"snapshot_identity_{kind}"]
            code = snapshot_selection.get("code")
            if code:
                identity_blockers.append(f"snapshot_identity_reason:{code}")
            return None, list(dict.fromkeys(blockers + identity_blockers))
        return None, list(dict.fromkeys(blockers + [
            "forecast_snapshot_revision_expired_or_missing",
            "absent_retention_evidence"]))
    decision_at = decision.get("decisionAt")
    if decision_at:
        availability = revision_store.snapshot_availability_index(
            db, league=league, roster=roster).resolve(
                league, roster, issued_at, payload=snapshot)
        available, _reason = revision_store.snapshot_available_at(
            availability, decision_at)
        if not available:
            blockers.append("baseline_snapshot_not_published_at_decision")
    expected_snapshot_sha = (baseline_ref or {}).get("snapshotSha256")
    if expected_snapshot_sha not in (None, "") and (
            not _is_hex64(str(expected_snapshot_sha))
            or str(expected_snapshot_sha).lower() != snapshot_info["snapshotSha256"]):
        blockers.append("baseline_snapshot_hash_mismatch")
    snapshot_weights = snapshot.get("scoringWeights")
    if not isinstance(snapshot_weights, dict) or not snapshot_weights:
        return None, list(dict.fromkeys(blockers + ["missing_snapshot_scoring_weights"]))
    decision_weights = decision.get("scoringWeights")
    if not isinstance(decision_weights, dict) or not decision_weights:
        blockers.append("missing_decision_scoring_weights")
    else:
        blockers.extend(_scoring_matches(
            decision_weights, decision.get("scoringVersion"),
            snapshot_weights, snapshot.get("scoringVersion"),
            label="decision_vs_snapshot"))
    if snapshot.get("modelVersion") is not None and \
            decision.get("modelVersion") is not None and \
            str(snapshot.get("modelVersion")) != str(decision.get("modelVersion")):
        blockers.append("snapshot_model_version_mismatch")
    forecasts = snapshot.get("forecasts")
    if not isinstance(forecasts, dict):
        return None, list(dict.fromkeys(blockers + ["snapshot_forecasts_missing"]))
    player = str(decision.get("playerId"))
    games_raw = forecasts.get(player)
    if games_raw is None:
        for key, value in forecasts.items():
            if str(key) == player:
                games_raw = value
                break
    if not isinstance(games_raw, list):
        return None, list(dict.fromkeys(blockers + ["saved_forecast_player_games_missing"]))
    games = {}
    for game in games_raw:
        if isinstance(game, dict) and game.get("gameId") is not None:
            games[str(game["gameId"])] = game
    requested_ids = [str(item) for item in (decision.get("gameIds") or [])]
    if not requested_ids:
        return None, list(dict.fromkeys(blockers + ["missing_decision_game_ids"]))
    if len(set(requested_ids)) != len(requested_ids):
        blockers.append("duplicate_decision_game_id")
    game_inputs = {
        str(entry.get("gameId")): entry
        for entry in (decision.get("gameInputs") or [])
        if isinstance(entry, dict) and entry.get("gameId") is not None
    }
    if set(game_inputs) != set(requested_ids):
        blockers.append("decision_game_inputs_mismatch")
    forecast_ids = {}
    draws_by_game = {}
    draws_hashes = {}
    tipoffs = {}
    for game_id in requested_ids:
        game = games.get(game_id)
        if game is None:
            blockers.append(f"saved_forecast_game_missing:{game_id}")
            continue
        input_entry = game_inputs.get(game_id, {})
        forecast_id = game.get("forecastId")
        if forecast_id in (None, "") or \
                str(forecast_id) != str(input_entry.get("forecastId")):
            blockers.append(f"baseline_forecast_id_mismatch:{game_id}")
        forecast_ids[game_id] = (str(forecast_id)
                                 if forecast_id not in (None, "") else None)
        if (baseline_ref or {}).get("forecastIds"):
            expected_map = baseline_ref["forecastIds"]
            if isinstance(expected_map, dict) and game_id in expected_map:
                if str(expected_map[game_id]) != str(forecast_id):
                    blockers.append(f"declared_baseline_forecast_id_mismatch:{game_id}")
        if game.get("forecastBasis") != input_entry.get("forecastBasis"):
            blockers.append(f"baseline_forecast_basis_mismatch:{game_id}")
        try:
            game_week = int(game.get("week"))
        except (TypeError, ValueError):
            game_week = None
        if game_week != int(input_entry.get("week", -999999)):
            blockers.append(f"baseline_game_week_mismatch:{game_id}")
        if game_week != int(decision.get("week", -999999)):
            blockers.append(f"baseline_decision_week_mismatch:{game_id}")
        raw_tipoff = game.get("tipoff")
        parsed_tipoff = _parse_ts(str(raw_tipoff)) if raw_tipoff not in (None, "") else None
        if parsed_tipoff is None:
            blockers.append(f"baseline_game_tipoff_missing_or_invalid:{game_id}")
        else:
            saved_tipoff = _parse_ts(str(input_entry.get("tipoff"))) if \
                input_entry.get("tipoff") not in (None, "") else None
            if saved_tipoff is None or saved_tipoff.isoformat() != parsed_tipoff.isoformat():
                blockers.append(f"baseline_game_tipoff_mismatch:{game_id}")
            tipoffs[game_id] = parsed_tipoff.isoformat()
        raw_draws = game.get("_draws")
        try:
            draws = _validate_draws(raw_draws, game_id)
        except WeeklyGateResolutionError:
            blockers.append(f"baseline_forecast_draws_invalid:{game_id}")
            continue
        draws_by_game[game_id] = draws
        draws_hashes[game_id] = _draws_sha256(draws)
        if (baseline_ref or {}).get("drawsSha256"):
            expected_draws = baseline_ref["drawsSha256"]
            if isinstance(expected_draws, dict) and game_id in expected_draws:
                if str(expected_draws[game_id]).lower() != draws_hashes[game_id]:
                    blockers.append(f"declared_baseline_draws_hash_mismatch:{game_id}")
    if blockers:
        return None, list(dict.fromkeys(blockers))

    odds = decision.get("odds") or {}
    selected_ids = [str(item) for item in (
        odds.get("selectedGameIds") or odds.get("usableGameIds") or [])]
    if not selected_ids:
        return None, ["missing_saved_eligible_game_set"]
    if len(set(selected_ids)) != len(selected_ids):
        return None, ["duplicate_saved_eligible_game_id"]
    if sorted(selected_ids) != sorted(requested_ids):
        return None, [
            "saved_eligible_game_set_mismatch",
        ]
    coverage = odds.get("coverageStatus") or odds.get("status")
    partial = bool(odds.get("partial") or coverage == "partial")
    if partial or (odds.get("omittedGameIds") or []):
        return None, ["partial_or_omitted_game_set_not_allowed"]
    if odds.get("scoreToBeat") not in (None, ""):
        saved_threshold = _finite(odds.get("scoreToBeat"))
        decision_threshold = _finite(decision.get("scoreToBeat"))
        if saved_threshold is None or decision_threshold is None or \
                saved_threshold != decision_threshold:
            return None, ["odds_threshold_mismatch"]
    score_to_beat = _finite(decision.get("scoreToBeat"))
    if score_to_beat is None:
        return None, ["missing_or_invalid_score_to_beat"]
    path_version = str(odds.get("pathModelVersion") or "").strip()
    if not path_version:
        path_version = weekly.INDEPENDENT_PATH_VERSION
    try:
        derivation = _derive_strict_beat_probability(
            {gid: draws_by_game[gid] for gid in selected_ids},
            score_to_beat, path_version)
    except WeeklyGateResolutionError as error:
        return None, [error.code.lower()]
    blockers = _verify_derived_probability(
        odds.get("pBeatsScoreIfPlaysSelectedGames"),
        derivation["probability"], label="baseline_saved")
    # Verify per-game saved odds vs derived draws where present.
    for entry in odds.get("games") or []:
        if not isinstance(entry, dict):
            continue
        gid = str(entry.get("gameId"))
        if gid not in draws_by_game:
            continue
        prob = _finite(entry.get("pBeatsScoreIfPlays"))
        if prob is not None:
            derived = weekly.strict_beat_probability(
                [{"gameId": gid, "draws": draws_by_game[gid]}], score_to_beat)
            if abs(prob - derived) > 1e-4:
                blockers.append(f"baseline_game_probability_mismatch:{gid}")
    if blockers:
        return None, list(dict.fromkeys(blockers))
    return {
        "snapshot": snapshot_info,
        "snapshotRow": snapshot_row,
        "snapshotIdentityResolution": (snapshot_selection or {}).get("resolution"),
        "snapshotPayload": snapshot,
        "snapshotWeights": snapshot_weights,
        "snapshotScoringVersion": snapshot.get("scoringVersion"),
        "forecastIds": forecast_ids,
        "drawsByGame": {gid: draws_by_game[gid] for gid in selected_ids},
        "drawsHashes": {gid: draws_hashes[gid] for gid in selected_ids},
        "tipoffs": tipoffs,
        "selectedGameIds": sorted(selected_ids),
        "requestedGameIds": sorted(requested_ids),
        "scoreToBeat": score_to_beat,
        "pathModelVersion": derivation["pathModelVersion"],
        "derivation": derivation,
        "probability": derivation["probability"],
        "storedOdds": copy.deepcopy(odds),
        "modelVersion": snapshot.get("modelVersion"),
        "scoringVersion": snapshot.get("scoringVersion"),
        "scoringWeights": snapshot_weights,
    }, []


def _verify_period_boundary(db, decision, baseline_forecast):
    """Verify the decision period against the saved verified calendar.

    A bare integer week or invented matchups are insufficient: the frozen
    snapshot must carry a verified Sleeper matchup-week boundary revision (or
    the scoped C24 schedule boundary resolver must find one at the decision
    origin) and every listed game tipoff must fall inside the declared week
    boundary when explicit boundaries are stored.
    """
    blockers = []
    try:
        week = int(decision.get("week"))
    except (TypeError, ValueError):
        return None, ["missing_or_invalid_period_week"]
    if week <= 0:
        return None, ["missing_or_invalid_period_week"]
    snapshot = baseline_forecast.get("snapshotPayload") if baseline_forecast else {}
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    calendar = snapshot.get("scheduleCalendar")
    calendar = calendar if isinstance(calendar, dict) else {}
    odds = decision.get("odds") or {}
    boundary_id = (calendar.get("revisionId")
                   or odds.get("boundaryRevisionId"))
    verified = bool(
        calendar.get("verified") is True
        or odds.get("boundaryRevisionVerified") is True)
    if (not boundary_id or not verified) and db is not None:
        # Consume the scoped C24/schedule boundary resolver when the snapshot
        # itself did not embed the verified calendar metadata.
        try:
            season = None
            identity = (decision.get("evidence") or {}).get(
                "canonicalIdentity") or {}
            if isinstance(identity, dict):
                season = identity.get("season")
            schedule_revision = schedule_model.boundary_revision_for_cutoff(
                db, league=str(decision.get("leagueId")), season=season,
                cutoff=decision.get("decisionAt"))
        except Exception:
            schedule_revision = None
        if isinstance(schedule_revision, dict):
            boundary_id = schedule_revision.get("revisionId") or boundary_id
            verified = bool(schedule_revision.get("verified"))
            if verified:
                calendar = {
                    **copy.deepcopy(calendar),
                    "revisionId": boundary_id,
                    "verified": True,
                    "knownFrom": schedule_revision.get("knownFrom"),
                    "source": schedule_revision.get("source"),
                    "sourceVersion": schedule_revision.get("sourceVersion"),
                    "sourceHash": (schedule_revision.get("sourceHash")
                                   or schedule_revision.get("payloadHash")),
                    "boundaries": [
                        {"week": item.get("week"),
                         "startAt": item.get("startAt"),
                         "endAt": item.get("endAt")}
                        for item in (schedule_revision.get("boundaries") or [])
                        if isinstance(item, dict)],
                }
    if not boundary_id or not verified:
        return None, ["missing_verified_period_boundary"]
    source = (calendar.get("source") or odds.get("boundaryRevisionSource")
              or snapshot.get("scheduleSource"))
    if not source:
        blockers.append("missing_verified_period_boundary_source")
    game_inputs = [entry for entry in (decision.get("gameInputs") or [])
                   if isinstance(entry, dict)]
    for entry in game_inputs:
        try:
            entry_week = int(entry.get("week"))
        except (TypeError, ValueError):
            blockers.append(f"missing_or_invalid_game_period:{entry.get('gameId')}")
            continue
        if entry_week != week:
            blockers.append(f"game_period_mismatch:{entry.get('gameId')}")
        boundary_rev = entry.get("boundaryRevisionId")
        if boundary_rev not in (None, "") and str(boundary_rev) != str(boundary_id):
            blockers.append(f"game_boundary_revision_mismatch:{entry.get('gameId')}")
        if "boundaryRevisionVerified" in entry and                 entry.get("boundaryRevisionVerified") is not True:
            blockers.append(
                f"game_boundary_unverified:{entry.get('gameId')}")
    raw_boundaries = (calendar.get("boundaries")
                      or calendar.get("weeks")
                      or calendar.get("weekBoundaries"))
    week_boundary = None
    if isinstance(raw_boundaries, list) and raw_boundaries:
        for boundary in raw_boundaries:
            if not isinstance(boundary, dict):
                continue
            try:
                boundary_week = int(boundary.get("week"))
            except (TypeError, ValueError):
                continue
            if boundary_week != week:
                continue
            start = _parse_ts(boundary.get("startAt")
                              or boundary.get("start")
                              or boundary.get("start_at"))
            end = _parse_ts(boundary.get("endAt")
                            or boundary.get("end")
                            or boundary.get("end_at"))
            if start is None or end is None or end <= start:
                blockers.append("invalid_verified_period_boundary")
                break
            week_boundary = {
                "week": week,
                "startAt": start.isoformat(),
                "endAt": end.isoformat(),
            }
            for entry in game_inputs:
                tipoff = _parse_ts(entry.get("tipoff"))
                if tipoff is None:
                    blockers.append(
                        f"missing_game_tipoff_for_period:{entry.get('gameId')}")
                elif not (start <= tipoff < end):
                    blockers.append(
                        f"game_outside_verified_period_boundary:{entry.get('gameId')}")
            break
        if week_boundary is None:
            blockers.append("missing_verified_period_boundary_for_week")
    else:
        week_order = calendar.get("weekOrder") or snapshot.get("weekOrder")
        if isinstance(week_order, list) and week_order:
            try:
                ordered = [int(item) for item in week_order]
            except (TypeError, ValueError):
                ordered = []
            if week not in ordered:
                blockers.append("missing_verified_period_boundary_for_week")
        elif calendar.get("boundariesVerified") is not True and                 calendar.get("verified") is not True:
            blockers.append("missing_verified_period_boundary_for_week")
    return {
        "verified": not blockers,
        "week": week,
        "boundaryRevisionId": boundary_id,
        "boundaryRevisionSource": source,
        "boundaryRevisionSourceVersion": calendar.get("sourceVersion"),
        "boundaryRevisionSourceHash": calendar.get("sourceHash"),
        "boundaryRevisionKnownFrom": calendar.get("knownFrom"),
        "weekBoundary": week_boundary,
        "calendarVerified": verified,
        "blockers": list(dict.fromkeys(blockers)),
    }, list(dict.fromkeys(blockers))


def _candidate_row_matches(row, decision, event_ref, manifest_candidate,
                           baseline_forecast, *, evaluation_cutoff_dt,
                           relevant_cutoff_dt):
    blockers = []
    game_id = str(row.get("gameId"))
    if not game_id:
        blockers.append("candidate_forecast_missing_game_id")
    player = str(decision.get("playerId"))
    if str(row.get("playerId")) != player:
        blockers.append("candidate_forecast_player_mismatch")
    canonical = (decision.get("evidence") or {}).get(
        "canonicalIdentity") or {}
    league_expected = str(decision.get("leagueId"))
    roster_expected = str(decision.get("rosterId"))
    season_expected = str(canonical.get("season") or decision.get("season")
                          or "unknown")
    if row.get("leagueId") not in (None, "") and str(row.get("leagueId")) != league_expected:
        blockers.append("candidate_forecast_league_mismatch")
    if row.get("rosterId") not in (None, "") and str(row.get("rosterId")) != roster_expected:
        blockers.append("candidate_forecast_roster_mismatch")
    if row.get("season") not in (None, "") and str(row.get("season")) != season_expected:
        blockers.append("candidate_forecast_season_mismatch")
    if row.get("week") is not None:
        try:
            if int(row.get("week")) != int(decision.get("week")):
                blockers.append("candidate_forecast_week_mismatch")
        except (TypeError, ValueError):
            blockers.append("candidate_forecast_week_invalid")
    decision_id = str(decision.get("decisionId"))
    row_decision_id = row.get("decisionId") or row.get("eventId")
    if row_decision_id not in (None, "") and str(row_decision_id) != decision_id:
        blockers.append("candidate_forecast_decision_id_mismatch")
    if event_ref.get("eventId") not in (None, "") and \
            str(event_ref.get("eventId")) != decision_id:
        blockers.append("candidate_forecast_reference_event_mismatch")
    expected_forecast_ids = event_ref.get("forecastIds")
    if isinstance(expected_forecast_ids, dict) and game_id in expected_forecast_ids:
        if str(row.get("forecastId")) != str(expected_forecast_ids[game_id]):
            blockers.append(f"declared_candidate_forecast_id_mismatch:{game_id}")
    forecast_id = row.get("forecastId")
    if forecast_id in (None, ""):
        blockers.append(f"candidate_forecast_id_missing:{game_id}")
    expected_row_hash = None
    if isinstance(event_ref.get("rowHashes"), dict):
        expected_row_hash = event_ref["rowHashes"].get(game_id)
    row_hash = sha256_canonical({
        "table": "candidateForecastRow", "row": row})
    if expected_row_hash not in (None, "") and (
            not _is_hex64(str(expected_row_hash))
            or str(expected_row_hash).lower() != row_hash):
        blockers.append(f"declared_candidate_forecast_row_hash_mismatch:{game_id}")
    if event_ref.get("forecastSha256") not in (None, "") and game_id == (
            sorted(baseline_forecast["selectedGameIds"])[0]
            if baseline_forecast else None):
        if str(event_ref.get("forecastSha256")).lower() != row_hash:
            blockers.append("declared_candidate_forecast_hash_mismatch")
    candidate_id = manifest_candidate.get("candidateId")
    candidate_version = manifest_candidate.get("candidateVersion")
    artifact_sha = manifest_candidate.get("artifactSha256")
    fit_cutoff_raw = manifest_candidate.get("fitInformationCutoff")
    for label, expected, actual in (
            ("candidate_id", candidate_id, row.get("candidateId")),
            ("candidate_version", candidate_version,
             row.get("candidateVersion") or row.get("modelVersion")),
            ("artifact_sha256", artifact_sha,
             row.get("artifactSha256") or row.get("artifactDigest")),
            ("fit_cutoff", fit_cutoff_raw, row.get("fitInformationCutoff"))):
        if actual in (None, "") and expected in (None, ""):
            continue
        if actual in (None, "") and expected in (None, ""):
            continue
        if actual in (None, ""):
            blockers.append(f"candidate_forecast_missing_{label}")
            continue
        if expected not in (None, "") and str(actual) != str(expected):
            blockers.append(f"candidate_forecast_{label}_mismatch")
    artifact_sha_actual = row.get("artifactSha256") or row.get("artifactDigest")
    if artifact_sha_actual not in (None, "") and not _is_hex64(str(artifact_sha_actual)):
        blockers.append("candidate_forecast_invalid_artifact_sha256")
    scoring_version = row.get("scoringVersion")
    scoring_weights = row.get("scoringWeights")
    if not isinstance(scoring_weights, dict) or not scoring_weights:
        blockers.append("candidate_forecast_missing_scoring_weights")
    else:
        blockers.extend(_scoring_matches(
            baseline_forecast["scoringWeights"] if baseline_forecast else {},
            baseline_forecast["scoringVersion"] if baseline_forecast else None,
            scoring_weights, scoring_version,
            label="candidate_vs_baseline"))
    row_weights_sha = row.get("scoringWeightsSha256")
    if row_weights_sha not in (None, "") and isinstance(scoring_weights, dict):
        try:
            computed_sha = _scoring_weights_sha(scoring_weights)[0]
        except WeeklyGateResolutionError:
            computed_sha = None
        if computed_sha is None or str(row_weights_sha).lower() != computed_sha:
            blockers.append("candidate_forecast_scoring_weights_hash_mismatch")
    # Scoring must also match the decision itself.
    blockers.extend(_scoring_matches(
        decision.get("scoringWeights"), decision.get("scoringVersion"),
        scoring_weights or {}, scoring_version, label="candidate_vs_decision"))
    if row.get("tipoff") not in (None, ""):
        row_tipoff = _parse_ts(row.get("tipoff"))
        baseline_tipoff = (baseline_forecast.get("tipoffs") or {}).get(game_id)
        if row_tipoff is None:
            blockers.append(f"candidate_forecast_tipoff_invalid:{game_id}")
        elif baseline_tipoff and row_tipoff.isoformat() != baseline_tipoff:
            blockers.append(f"candidate_forecast_tipoff_mismatch:{game_id}")
        elif relevant_cutoff_dt is not None and row_tipoff < relevant_cutoff_dt:
            # Candidate saved forecast's listed tipoff cannot be before the
            # verified decision deadline/tipoff window.
            blockers.append(f"candidate_forecast_tipoff_before_deadline:{game_id}")
    issued_raw = row.get("issuedAt") or row.get("forecastIssuedAt")
    issued_dt = _parse_ts(issued_raw)
    if issued_dt is None:
        blockers.append("candidate_forecast_missing_or_invalid_issued_at")
    else:
        if issued_dt > evaluation_cutoff_dt:
            blockers.append("candidate_forecast_not_available_at_evaluation_cutoff")
        decision_dt = _parse_ts(decision.get("decisionAt"))
        if decision_dt is not None and issued_dt > decision_dt:
            blockers.append("candidate_forecast_after_decision_origin")
        if relevant_cutoff_dt is not None and issued_dt >= relevant_cutoff_dt:
            blockers.append("candidate_forecast_issued_at_or_after_relevant_cutoff")
        fit_dt = _parse_ts(fit_cutoff_raw)
        if fit_dt is None:
            blockers.append("candidate_missing_or_invalid_fit_cutoff")
        elif decision_dt is not None and fit_dt >= decision_dt:
            blockers.append("candidate_fit_cutoff_not_before_decision_origin")
        elif issued_dt is not None and fit_dt > issued_dt:
            blockers.append("candidate_fit_after_forecast_issue")
    raw_draws = (row.get("draws") if "draws" in row else
                 row.get("scoreDraws"))
    draws = None
    try:
        draws = _validate_draws(raw_draws, game_id)
    except WeeklyGateResolutionError:
        blockers.append(f"candidate_forecast_draws_invalid:{game_id}")
    if draws is not None:
        draw_hash = _draws_sha256(draws)
        if row.get("drawsSha256") not in (None, "") and (
                not _is_hex64(str(row.get("drawsSha256")))
                or str(row.get("drawsSha256")).lower() != draw_hash):
            blockers.append(f"candidate_forecast_draws_hash_mismatch:{game_id}")
    path_version = str(row.get("pathModelVersion")
                       or manifest_candidate.get("pathModelVersion")
                       or "").strip()
    if path_version and path_version not in WEEKLY_INDEPENDENT_PATH_VERSIONS and \
            path_version not in WEEKLY_DEPENDENCE_PATH_VERSIONS:
        blockers.append("candidate_forecast_unsupported_path_model")
    claimed_prob = row.get("pBeatsScoreIfPlaysSelectedGames")
    if claimed_prob is None:
        claimed_prob = row.get("savedProbability")
    return {
        "gameId": game_id,
        "forecastId": (str(forecast_id) if forecast_id not in (None, "") else None),
        "rowSha256": row_hash,
        "draws": draws,
        "drawsSha256": (_draws_sha256(draws) if draws is not None else None),
        "issuedAt": issued_dt.isoformat() if issued_dt else None,
        "fitInformationCutoff": (
            _parse_ts(fit_cutoff_raw).isoformat()
            if _parse_ts(fit_cutoff_raw) else None),
        "pathModelVersion": path_version or weekly.INDEPENDENT_PATH_VERSION,
        "claimedProbability": claimed_prob,
        "candidateId": row.get("candidateId") or candidate_id,
        "candidateVersion": (row.get("candidateVersion")
                             or row.get("modelVersion") or candidate_version),
        "artifactSha256": artifact_sha_actual,
        "scoringVersion": scoring_version,
        "scoringWeights": copy.deepcopy(scoring_weights) if isinstance(scoring_weights, dict) else {},
        "blockers": list(dict.fromkeys(blockers)),
    }


def _resolve_candidate_forecast(export, export_info, manifest_candidate,
                                decision, event_ref, baseline_forecast, *,
                                evaluation_cutoff_dt, relevant_cutoff_dt):
    blockers = []
    if export.get("forecastVersion") not in (
            None, WEEKLY_CANDIDATE_FORECAST_EXPORT_VERSION):
        blockers.append("candidate_forecast_export_unsupported_version")
    rows = export.get("rows")
    if rows is None and isinstance(export.get("forecasts"), list):
        rows = export["forecasts"]
    if not isinstance(rows, list):
        return None, list(dict.fromkeys(
            blockers + ["candidate_forecast_export_rows_missing"]))
    # Export-level identity must agree with manifest candidate identity where
    # supplied.
    for field in ("candidateId", "candidateVersion", "artifactSha256",
                  "fitInformationCutoff", "scoringVersion"):
        value = export.get(field)
        expected = manifest_candidate.get(field)
        if value not in (None, "") and expected not in (None, "") and \
                str(value) != str(expected):
            blockers.append(f"candidate_export_{field}_mismatch")
    if export.get("scoringWeights") is not None:
        if not isinstance(export.get("scoringWeights"), dict):
            blockers.append("candidate_export_scoring_weights_invalid")
        else:
            blockers.extend(_scoring_matches(
                baseline_forecast["scoringWeights"] if baseline_forecast else {},
                baseline_forecast["scoringVersion"] if baseline_forecast else None,
                export["scoringWeights"], export.get("scoringVersion")
                or manifest_candidate.get("scoringVersion"),
                label="candidate_export_vs_baseline"))
    decision_id = str(decision.get("decisionId"))
    selected = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        row_id = row.get("decisionId") or row.get("eventId")
        if row_id not in (None, "") and str(row_id) != decision_id:
            continue
        # Candidate forecast reference may restrict to a forecast/event id.
        if event_ref.get("forecastId") not in (None, "") and str(
                row.get("forecastId")) != str(event_ref.get("forecastId")):
            continue
        selected.append((index, row))
    if not selected:
        return None, list(dict.fromkeys(
            blockers + ["missing_comparable_candidate_forecast"]))
    by_game = {}
    duplicates = []
    for abs_index, row in selected:
        game_id = str(row.get("gameId") or "")
        if not game_id:
            blockers.append("candidate_forecast_row_missing_game_id")
            continue
        if game_id in by_game:
            duplicates.append(game_id)
            continue
        by_game[game_id] = row
    if duplicates:
        blockers.append("duplicate_candidate_forecast_row")
    selected_ids = set(baseline_forecast["selectedGameIds"]
                       if baseline_forecast else [])
    if set(by_game) != selected_ids:
        if selected_ids - set(by_game):
            blockers.append("missing_comparable_candidate_forecast")
        if set(by_game) - selected_ids:
            blockers.append("candidate_forecast_game_set_mismatch")
    resolved_rows = {}
    row_hashes = {}
    for game_id in sorted(selected_ids & set(by_game)):
        row = by_game[game_id]
        match = _candidate_row_matches(
            row, decision, event_ref, manifest_candidate, baseline_forecast,
            evaluation_cutoff_dt=evaluation_cutoff_dt,
            relevant_cutoff_dt=relevant_cutoff_dt)
        resolved_rows[game_id] = match
        row_hashes[game_id] = match["rowSha256"]
        blockers.extend(match["blockers"])
    if blockers:
        return None, list(dict.fromkeys(blockers))
    path_version = (
        next(iter(resolved_rows.values()))["pathModelVersion"]
        if resolved_rows else weekly.INDEPENDENT_PATH_VERSION)
    for row in resolved_rows.values():
        if row["pathModelVersion"] != path_version:
            blockers.append("candidate_forecast_path_model_mismatch")
    if blockers:
        return None, list(dict.fromkeys(blockers))
    if baseline_forecast and path_version != baseline_forecast["pathModelVersion"]:
        blockers.append("candidate_baseline_path_model_mismatch")
    if blockers:
        return None, list(dict.fromkeys(blockers))
    draws_by_game = {gid: row["draws"] for gid, row in resolved_rows.items()}
    try:
        derivation = _derive_strict_beat_probability(
            draws_by_game, decision.get("scoreToBeat"), path_version,
            dependence_declaration=manifest_candidate.get(
                "dependenceGate") if isinstance(
                    manifest_candidate.get("dependenceGate"), dict) else None)
    except WeeklyGateResolutionError as error:
        return None, list(dict.fromkeys(blockers + [error.code.lower()]))
    # Verify any supplied candidate probability (must never replace derived).
    for row in resolved_rows.values():
        if row.get("claimedProbability") is not None:
            blockers.extend(_verify_derived_probability(
                row.get("claimedProbability"), derivation["probability"],
                label="candidate_supplied", tolerance=1e-5))
    if manifest_candidate.get("candidatePBeatsScoreIfPlaysSelectedGames") not in (
            None, ""):
        blockers.extend(_verify_derived_probability(
            manifest_candidate.get("candidatePBeatsScoreIfPlaysSelectedGames"),
            derivation["probability"], label="candidate_manifest_supplied",
            tolerance=1e-5))
    if blockers:
        return None, list(dict.fromkeys(blockers))
    return {
        "export": export_info,
        "rows": resolved_rows,
        "rowHashes": row_hashes,
        "forecastIds": {
            gid: row["forecastId"] for gid, row in resolved_rows.items()},
        "drawsByGame": draws_by_game,
        "drawsHashes": {
            gid: row["drawsSha256"] for gid, row in resolved_rows.items()},
        "selectedGameIds": sorted(selected_ids),
        "pathModelVersion": path_version,
        "derivation": derivation,
        "probability": derivation["probability"],
        "issuedAt": min(row["issuedAt"] for row in resolved_rows.values()),
        "fitInformationCutoff": min(
            row["fitInformationCutoff"] for row in resolved_rows.values()),
        "candidateId": manifest_candidate.get("candidateId"),
        "candidateVersion": manifest_candidate.get("candidateVersion"),
        "artifactSha256": manifest_candidate.get("artifactSha256"),
    }, []


# ---------------------------------------------------------------------------
# C09 / grade resolution


def _completion_check_at(db, game_id, player_id, cutoff_iso):
    """Consume C09 completion_check_at when present, else B02 fallback."""
    check_fn = getattr(final_resolution, "completion_check_at", None)
    if callable(check_fn):
        try:
            result = check_fn(db, game_id, player_id, cutoff_iso)
            if isinstance(result, dict):
                return {
                    "source": "c09.completion_check_at",
                    "blocksScoring": bool(result.get("blocksScoring")),
                    "eligibleForGrading": bool(
                        result.get("eligibleForGrading",
                                   not result.get("blocksScoring"))),
                    "blockKind": result.get("blockKind"),
                    "completionState": result.get("completionState"),
                    "reason": result.get("reason") or result.get("completionReason"),
                    "finalKnownFrom": result.get("finalKnownFrom"),
                    "finalRevision": result.get("finalRevision"),
                    "stateRevision": result.get("stateRevision"),
                    "coverageRevision": result.get("coverageRevision"),
                    "verifiedFinal": result.get("verifiedFinal"),
                    "futureKnown": result.get("futureKnown"),
                    "legacy": result.get("legacy"),
                    "legacyAbsent": result.get("legacyAbsent"),
                }
        except Exception as error:
            return {
                "source": "c09.completion_check_at",
                "blocksScoring": True,
                "eligibleForGrading": False,
                "blockKind": "unavailable",
                "reason": f"completion_check_error:{type(error).__name__}",
                "error": str(error),
            }
    try:
        result = final_resolution.final_completion_at(
            db, game_id, player_id, cutoff_iso)
    except Exception as error:
        return {
            "source": "final_completion_at",
            "blocksScoring": True,
            "eligibleForGrading": False,
            "blockKind": "unavailable",
            "reason": f"completion_check_error:{type(error).__name__}",
            "error": str(error),
        }
    blocks = bool(result.get("blocksScoring"))
    return {
        "source": "final_resolution.final_completion_at",
        "blocksScoring": blocks,
        "eligibleForGrading": not blocks,
        "blockKind": "pending" if blocks else "none",
        "completionState": ("pending_completion" if blocks else "complete_legacy"),
        "reason": result.get("reason"),
        "finalKnownFrom": result.get("finalKnownFrom"),
        "finalRevision": result.get("finalRevision"),
        "stateRevision": result.get("stateRevision"),
        "coverageRevision": result.get("coverageRevision")
        or result.get("stateRevision"),
        "verifiedFinal": result.get("verifiedFinal"),
        "futureKnown": result.get("futureKnown"),
        "legacy": result.get("legacy"),
        "legacyAbsent": not result.get("present") if result.get("checked") is False else False,
    }


def _grading_evidence_c09(db, game_id, player_id, cutoff_iso, scoring_weights):
    resolve_fn = getattr(final_resolution, "resolve_grading_evidence_at", None)
    if not callable(resolve_fn):
        return None
    try:
        result = resolve_fn(
            db, game_ids=[str(game_id)], requested_game_id=str(game_id),
            player_id=str(player_id), as_of=cutoff_iso,
            scoring_weights=scoring_weights)
    except Exception as error:
        return {
            "gradingAllowed": False,
            "blockKind": "unavailable",
            "reason": f"grading_resolver_error:{type(error).__name__}",
            "error": str(error),
        }
    if not isinstance(result, dict):
        return None
    return {
        "gradingAllowed": bool(result.get("gradingAllowed")),
        "blockKind": result.get("blockKind"),
        "reason": result.get("reason"),
        "resultState": result.get("resultState"),
        "gradeStatus": result.get("gradeStatus"),
        "availability": result.get("gradeAvailability"),
        "scoringEvidenceStatus": result.get("scoringEvidenceStatus"),
        "scoringEvidenceReason": result.get("scoringEvidenceReason"),
        "authoritativeFpts": result.get("authoritativeFpts"),
        "provisionalFpts": result.get("provisionalFpts"),
        "computedFpts": result.get("computedFpts"),
        "completionState": result.get("completionState"),
        "finalRevision": (result.get("surfaceRevision") or {}).get("finalRevision"),
        "stateRevision": (result.get("surfaceRevision") or {}).get("stateRevision"),
        "coverageRevision": (result.get("surfaceRevision") or {}).get("coverageRevision"),
        "appearanceRevisionId": (result.get("appearance") or {}).get("revisionId"),
        "appearanceKnownFrom": (result.get("appearance") or {}).get("knownFrom"),
        "mismatch": copy.deepcopy(result.get("mismatch")),
        "verifiedCompletion": copy.deepcopy(result.get("verifiedCompletion")),
        "classification": copy.deepcopy(result.get("classification")),
    }


def _normalize_result_revision_number(value):
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        return None
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _result_identity_match_candidates(identity, revision=None):
    candidates = set()
    if identity not in (None, ""):
        text = str(identity)
        candidates.add(text)
        candidates.add(text.split(":")[-1])
    if revision not in (None, ""):
        candidates.add(str(revision))
    return candidates


def _results_equivalent(stored_view, fresh_payload):
    equivalent = getattr(lock_in, "_results_equivalent", None)
    if callable(equivalent):
        return bool(equivalent(stored_view, fresh_payload))
    canonical = getattr(lock_in, "_canonical_result", None)
    if callable(canonical):
        return canonical(stored_view) == canonical(fresh_payload)
    return stored_view == fresh_payload


def _intrinsic_result_label_blockers(view):
    if not isinstance(view, dict):
        return []
    historical = view.get("historicalReplay") is True
    current = view.get("authoritativeCurrent") is True
    superseded = view.get("supersededByLaterResult") is True
    if (historical and current) or (current and superseded):
        return ["inconsistent_historical_replay_response_labels"]
    return []


def _stored_result_label_blockers(entry):
    payload = entry.get("decodedPayload")
    if not isinstance(payload, dict):
        return []
    if not any(key in payload for key in GRADE_RESULT_LABEL_KEYS):
        return []
    blockers = list(_intrinsic_result_label_blockers(payload))
    if "authoritativeCurrent" in payload and bool(
            payload.get("authoritativeCurrent")) != bool(
                entry.get("authoritativeCurrent")):
        blockers.append("inconsistent_historical_replay_response_labels")
    if "supersededByLaterResult" in payload and bool(
            payload.get("supersededByLaterResult")) != bool(
                entry.get("supersededByLaterResult")):
        blockers.append("inconsistent_historical_replay_response_labels")
    if payload.get("historicalReplay") is True and bool(
            entry.get("authoritativeCurrent")):
        blockers.append("inconsistent_historical_replay_response_labels")
    return list(dict.fromkeys(blockers))


def _fallback_result_view(raw_row):
    values = raw_row.get("values") or {}
    payload = values.get("payload")
    if not isinstance(payload, dict):
        payload = {}
    recorded = values.get("recorded_at")
    cutoff = (values.get("finalization_cutoff")
              or payload.get("finalizationCutoff") or recorded)
    identity = values.get("result_identity") or payload.get("resultIdentity")
    revision = values.get("result_revision")
    if revision is None:
        revision = payload.get("resultRevision")
    view = dict(payload)
    view.update({
        "recordedAt": recorded,
        "finalizationCutoff": cutoff,
        "evidenceCutoff": cutoff,
        "resultIdentity": identity,
        "resultRevision": revision,
        "resultMode": (values.get("result_mode")
                       or payload.get("resultMode")
                       or lock_in.RESULT_MODE_LEGACY),
    })
    return view


def _canonical_result_history_rows(db, decision_id):
    """Return canonical Lock-In result history entries with exact row hashes.

    Consumes ``lock_in._result_history`` (B07/C06 canonical revision ordering
    and current authority) and matches each view to its decoded retained row
    from ``_result_rows`` by ``recordedAt`` (the result table primary key).
    Read-only: never writes result/evidence/audit rows.
    """
    raw_rows = _result_rows(db, decision_id)
    raw_by_recorded = {}
    for raw in raw_rows:
        values = raw.get("values") or {}
        raw_by_recorded[str(values.get("recorded_at"))] = raw
    history_fn = getattr(lock_in, "_result_history", None)
    views = []
    if callable(history_fn):
        try:
            views = list(history_fn(db, decision_id) or [])
        except Exception:
            views = []
    seen_recorded = {str(view.get("recordedAt")) for view in views}
    missing_raw = [
        raw for raw in raw_rows
        if str((raw.get("values") or {}).get("recorded_at"))
        not in seen_recorded]
    if missing_raw:
        views.extend(_fallback_result_view(raw) for raw in missing_raw)
        sort_key = getattr(lock_in, "_result_sort_key", None)
        if callable(sort_key):
            try:
                views.sort(key=sort_key)
            except Exception:
                pass
        total = len(views)
        for index, view in enumerate(views):
            view["resultOrder"] = index
            view["supersededByLaterResult"] = index < total - 1
            view["authoritativeCurrent"] = index == total - 1
    entries = []
    for index, view in enumerate(views):
        recorded = (str(view.get("recordedAt"))
                    if view.get("recordedAt") is not None else "")
        raw = raw_by_recorded.get(recorded)
        if raw is None:
            for candidate in raw_rows:
                cvals = candidate.get("values") or {}
                if (str(cvals.get("result_identity"))
                        == str(view.get("resultIdentity"))
                        and _normalize_result_revision_number(
                            cvals.get("result_revision"))
                        == _normalize_result_revision_number(
                            view.get("resultRevision"))):
                    raw = candidate
                    break
        raw_values = (raw or {}).get("values") or {}
        decoded = raw_values.get("payload")
        if not isinstance(decoded, dict):
            decoded = {}
        revision = _normalize_result_revision_number(
            view.get("resultRevision")
            if view.get("resultRevision") is not None
            else raw_values.get("result_revision"))
        entries.append({
            "view": view,
            "decodedPayload": decoded,
            "rowSha256": (raw or {}).get("rowSha256"),
            "resultRevision": revision,
            "resultIdentity": view.get("resultIdentity"),
            "finalizationCutoff": view.get("finalizationCutoff"),
            "recordedAt": view.get("recordedAt"),
            "finalizationCutoffDt": _parse_ts(view.get("finalizationCutoff")),
            "recordedAtDt": _parse_ts(view.get("recordedAt")),
            "canonicalOrder": view.get("resultOrder", index),
            "authoritativeCurrent": bool(view.get("authoritativeCurrent")),
            "supersededByLaterResult": bool(
                view.get("supersededByLaterResult")),
        })
    return entries, raw_rows


def _resolve_grade(db, decision, event_ref, *, grade_cutoff_iso):
    blockers = []
    payload = None
    computed = None
    compute_fn = getattr(lock_in, "_compute_finalization", None)
    try:
        if callable(compute_fn):
            try:
                computed = compute_fn(db, decision, now=grade_cutoff_iso)
            except TypeError:
                computed = compute_fn(
                    db, decision, now=grade_cutoff_iso,
                    as_of=grade_cutoff_iso)
            payload = computed.get("payload")
            decision_view = computed.get("decisionView")
        else:
            payload = lock_in.grade_as_of(
                db, decision["decisionId"], now=grade_cutoff_iso)
            decision_view = payload.get("decision")
    except lock_in.ForecastRevisionExpired as error:
        return None, ["forecast_snapshot_revision_expired_or_missing"], None
    except ValueError as error:
        code = getattr(error, "code", None)
        if code == "FORECAST_REVISION_EXPIRED":
            return None, ["forecast_snapshot_revision_expired_or_missing"], None
        return None, [f"grade_resolution_error:{code or 'invalid'}"], None
    except Exception as error:
        code = getattr(error, "code", None)
        return None, [f"grade_resolution_error:{code or type(error).__name__}"], None
    if not isinstance(payload, dict):
        return None, ["grade_resolution_missing_payload"], None
    if payload.get("resultIdentity") in (None, ""):
        payload = {**payload,
                   "resultIdentity": lock_in._result_identity(payload)}
    if payload.get("finalizationCutoff") in (None, ""):
        payload = {**payload,
                   "finalizationCutoff": grade_cutoff_iso}
    if payload.get("decisionId") not in (None, decision.get("decisionId")):
        blockers.append("grade_payload_decision_id_mismatch")
    if payload.get("scoreToBeat") is not None:
        if _finite(payload.get("scoreToBeat")) != _finite(decision.get("scoreToBeat")):
            blockers.append("grade_payload_threshold_mismatch")
    if payload.get("scoringVersion") not in (None, "") and \
            str(payload.get("scoringVersion")) != str(decision.get("scoringVersion")):
        blockers.append("grade_payload_scoring_version_mismatch")
    if payload.get("forecastIssuedAt") not in (None, ""):
        try:
            if _norm_ts(payload.get("forecastIssuedAt"), "grade.forecastIssuedAt") != \
                    _norm_ts(decision.get("forecastIssuedAt"),
                             "decision.forecastIssuedAt"):
                blockers.append("grade_payload_forecast_issued_at_mismatch")
        except WeeklyGateResolutionError:
            blockers.append("grade_payload_invalid_forecast_issued_at")
    selected_ids = [str(item) for item in (
        payload.get("selectedGameIds")
        or (payload.get("weekly") or {}).get("selectedGameIds") or [])]
    eligible_ids = [str(item) for item in (
        payload.get("eligibleGameIds")
        or (payload.get("weekly") or {}).get("eligibleGameIds") or [])]
    requested_ids = [str(item) for item in (decision.get("gameIds") or [])]
    if selected_ids and sorted(selected_ids) != sorted(requested_ids):
        blockers.append("grade_payload_game_set_mismatch")
    if eligible_ids and sorted(eligible_ids) != sorted(requested_ids):
        blockers.append("grade_payload_eligible_game_set_mismatch")
    fresh_identity = str(payload.get("resultIdentity"))
    fresh_revision = _normalize_result_revision_number(
        payload.get("resultRevision"))
    expected_revision = event_ref.get("gradeRevisionId")
    if expected_revision in (None, ""):
        expected_revision = event_ref.get("resultRevisionId")
    has_expected_revision = expected_revision not in (None, "")
    number_supplied = event_ref.get("gradeRevision") not in (None, "")
    expected_revision_no = None
    if number_supplied:
        raw_revision_no = event_ref.get("gradeRevision")
        if isinstance(raw_revision_no, bool):
            blockers.append("invalid_declared_grade_revision_number")
        else:
            expected_revision_no = _normalize_result_revision_number(
                raw_revision_no)
            if expected_revision_no is None:
                blockers.append("invalid_declared_grade_revision_number")
    history_entries, stored_rows = _canonical_result_history_rows(
        db, decision.get("decisionId"))
    grade_cutoff_dt = _parse_ts(grade_cutoff_iso)
    cutoff_visible = [
        entry for entry in history_entries
        if grade_cutoff_dt is not None
        and entry["finalizationCutoffDt"] is not None
        and entry["finalizationCutoffDt"] <= grade_cutoff_dt
    ]
    authoritative_at_cutoff = cutoff_visible[-1] if cutoff_visible else None
    target_entry = None
    target_basis = None
    number_matches = []
    identity_matches = []
    if expected_revision_no is not None:
        number_matches = [
            entry for entry in history_entries
            if entry["resultRevision"] == expected_revision_no]
    if has_expected_revision:
        for entry in history_entries:
            if str(expected_revision) in _result_identity_match_candidates(
                    entry["resultIdentity"], entry["resultRevision"]):
                identity_matches.append(entry)
    if expected_revision_no is not None and has_expected_revision:
        common = [
            entry for entry in number_matches
            if any(entry is other for other in identity_matches)]
        if common:
            target_entry = common[-1]
            target_basis = "revision_number_and_identity"
            if len(common) > 1 or len(number_matches) > 1:
                blockers.append("grade_result_revision_reference_conflict")
        elif number_matches and identity_matches:
            blockers.append("grade_result_revision_reference_conflict")
        elif number_matches:
            blockers.append("grade_result_revision_reference_conflict")
            if str(expected_revision) not in _result_identity_match_candidates(
                    fresh_identity, fresh_revision):
                blockers.append("grade_revision_mismatch")
        elif identity_matches:
            blockers.append("grade_result_revision_reference_conflict")
            if str(expected_revision_no) != str(fresh_revision):
                blockers.append("grade_revision_number_mismatch")
        else:
            blockers.append("grade_result_revision_unknown")
            if str(expected_revision_no) != str(fresh_revision):
                blockers.append("grade_revision_number_mismatch")
            if str(expected_revision) not in _result_identity_match_candidates(
                    fresh_identity, fresh_revision):
                blockers.append("grade_revision_mismatch")
    elif expected_revision_no is not None:
        if number_matches:
            target_entry = number_matches[-1]
            target_basis = "revision_number"
            if len(number_matches) > 1:
                blockers.append("grade_result_revision_reference_conflict")
        else:
            blockers.append("grade_result_revision_unknown")
            if str(expected_revision_no) != str(fresh_revision):
                blockers.append("grade_revision_number_mismatch")
    elif has_expected_revision:
        if identity_matches:
            target_entry = identity_matches[-1]
            target_basis = "result_identity"
            if len(identity_matches) > 1:
                blockers.append("grade_result_revision_reference_conflict")
        elif (not history_entries
              and str(expected_revision) in _result_identity_match_candidates(
                  fresh_identity, fresh_revision)):
            target_basis = "fresh_recomputation_identity"
        else:
            blockers.append("grade_result_revision_unknown")
            if str(expected_revision) not in _result_identity_match_candidates(
                    fresh_identity, fresh_revision):
                blockers.append("grade_revision_mismatch")
    elif not number_supplied:
        target_entry = authoritative_at_cutoff
        if target_entry is not None:
            target_basis = "authoritative_visible_result_at_cutoff"
    # Check any supplied historical replay response labels; a view that claims
    # current authority while superseded is not trusted.
    for view in (payload, event_ref.get("storedResultView")):
        blockers.extend(_intrinsic_result_label_blockers(view))
    resolved_revision = None
    resolved_identity = fresh_identity
    resolved_row_sha = None
    resolved_recorded_at = None
    resolved_finalization_cutoff = None
    resolved_payload_sha = None
    resolved_persistence = "unpersisted_recomputation"
    resolved_status = "reconstruction_no_visible_persisted_result"
    if target_entry is not None:
        target_status_blockers = []
        if (grade_cutoff_dt is None
                or target_entry["finalizationCutoffDt"] is None
                or target_entry["finalizationCutoffDt"] > grade_cutoff_dt):
            target_status_blockers.append("grade_result_revision_out_of_time")
        if (grade_cutoff_dt is None
                or target_entry["recordedAtDt"] is None
                or target_entry["recordedAtDt"] > grade_cutoff_dt):
            target_status_blockers.append("grade_result_recorded_after_cutoff")
        if (any(target_entry is entry for entry in cutoff_visible)
                and authoritative_at_cutoff is not None
                and target_entry is not authoritative_at_cutoff):
            target_status_blockers.append(
                "grade_result_revision_superseded_at_cutoff")
        target_status_blockers.extend(_stored_result_label_blockers(target_entry))
        blockers.extend(target_status_blockers)
        stored_payload = target_entry["decodedPayload"]
        if not isinstance(stored_payload, dict):
            stored_payload = {}
        if not target_status_blockers:
            stored_games = sorted({
                str(item.get("gameId")) for item in (
                    stored_payload.get("games") or [])
                if isinstance(item, dict) and item.get("gameId") is not None})
            fresh_games = sorted({
                str(item.get("gameId")) for item in (
                    payload.get("games") or [])
                if isinstance(item, dict) and item.get("gameId") is not None})
            stored_selected = sorted(str(item) for item in (
                stored_payload.get("selectedGameIds")
                or (stored_payload.get("weekly") or {}).get("selectedGameIds")
                or []))
            fresh_selected = sorted(str(item) for item in (
                payload.get("selectedGameIds")
                or (payload.get("weekly") or {}).get("selectedGameIds") or []))
            stored_eligible = sorted(str(item) for item in (
                stored_payload.get("eligibleGameIds")
                or (stored_payload.get("weekly") or {}).get("eligibleGameIds")
                or []))
            fresh_eligible = sorted(str(item) for item in (
                payload.get("eligibleGameIds")
                or (payload.get("weekly") or {}).get("eligibleGameIds") or []))
            requested_sorted = sorted(requested_ids)
            game_set_mismatch = bool(
                (stored_games and fresh_games
                 and stored_games != fresh_games)
                or (stored_games and stored_games != requested_sorted)
                or (stored_selected and fresh_selected
                    and stored_selected != fresh_selected)
                or (stored_selected and stored_selected != requested_sorted)
                or (stored_eligible and fresh_eligible
                    and stored_eligible != fresh_eligible)
                or (stored_eligible and stored_eligible != requested_sorted))
            if game_set_mismatch:
                blockers.append("grade_result_game_set_mismatch")
            elif not _results_equivalent(target_entry["view"], payload):
                blockers.append("grade_result_contradictory")
        resolved_revision = target_entry["resultRevision"]
        resolved_identity = (target_entry["resultIdentity"]
                             or fresh_identity)
        resolved_row_sha = target_entry["rowSha256"]
        resolved_recorded_at = target_entry["recordedAt"]
        resolved_finalization_cutoff = target_entry["finalizationCutoff"]
        resolved_payload_sha = sha256_canonical(stored_payload)
        resolved_persistence = "persisted_result_row"
        resolved_status = (
            "visible_authoritative_at_cutoff"
            if not blockers else "rejected_result_revision")
    elif (has_expected_revision and not history_entries
          and not blockers):
        resolved_status = "reconstruction_declared_identity_matched_fresh"
    elif history_entries and not cutoff_visible:
        resolved_status = "reconstruction_no_cutoff_visible_result"
    elif history_entries:
        resolved_status = "reconstruction_no_visible_persisted_result"
    if blockers:
        return None, list(dict.fromkeys(blockers)), payload
    weekly_block = payload.get("weekly") if isinstance(
        payload.get("weekly"), dict) else {}
    status = payload.get("gradeStatus")
    reason = payload.get("reason")
    games = payload.get("games") if isinstance(payload.get("games"), list) else []
    games_by_id = {str(item.get("gameId")): item for item in games
                   if isinstance(item, dict) and item.get("gameId") is not None}
    if set(games_by_id) != set(requested_ids):
        blockers.append("grade_game_results_missing_or_mismatched")
    completion_checks = {}
    played_ids = []
    dnp_ids = []
    missing_ids = []
    pending_reasons = []
    authoritative_fpts = {}
    for game_id in requested_ids:
        game = games_by_id.get(game_id)
        if game is None:
            continue
        completion = _completion_check_at(
            db, game_id, decision.get("playerId"), grade_cutoff_iso)
        completion_checks[game_id] = completion
        c09 = _grading_evidence_c09(
            db, game_id, decision.get("playerId"), grade_cutoff_iso,
            decision.get("scoringWeights"))
        if c09 is not None:
            completion_checks[game_id]["c09"] = c09
            if not c09.get("gradingAllowed") or str(
                    c09.get("blockKind") or "none") != "none":
                blockers.append(
                    f"c09_completion_blocks_grading:{game_id}:"
                    f"{c09.get('reason') or c09.get('blockKind')}")
                if c09.get("reason"):
                    pending_reasons.append(str(c09.get("reason")))
                continue
        if completion.get("blocksScoring") or \
                completion.get("eligibleForGrading") is False:
            blockers.append(
                f"completion_blocks_scoring:{game_id}:"
                f"{completion.get('reason') or completion.get('completionState')}")
            if completion.get("reason"):
                pending_reasons.append(str(completion.get("reason")))
            continue
        status_raw = str(game.get("status") or "").casefold()
        game_grade_status = str(game.get("gradeStatus") or "").casefold()
        has_played = bool(game.get("played"))
        realized = _finite(game.get("realizedFpts"))
        if status_raw == "dnp" or game.get("resultState") == "verified_dnp":
            dnp_ids.append(game_id)
        elif status_raw == "played" and has_played and game_grade_status == "graded" \
                and game.get("outcomeAuthoritative") is not False:
            if realized is None:
                missing_ids.append(game_id)
                pending_reasons.append("missing_authoritative_realized_fpts")
            else:
                fpts = realized
                if c09 is not None and c09.get("authoritativeFpts") is not None:
                    c09_fpts = _finite(c09.get("authoritativeFpts"))
                    if c09_fpts is None or abs(c09_fpts - realized) > 1e-6:
                        blockers.append(
                            f"c09_authoritative_fpts_mismatch:{game_id}")
                        continue
                    fpts = c09_fpts
                played_ids.append(game_id)
                authoritative_fpts[game_id] = float(fpts)
        elif status_raw in ("played", "dnp") or game_grade_status in (
                "pending", "blocked", "excluded"):
            if status_raw == "dnp":
                dnp_ids.append(game_id)
            else:
                missing_ids.append(game_id)
                pending_reasons.append(
                    str(game.get("resolutionReason") or reason or "pending_final"))
        else:
            missing_ids.append(game_id)
            pending_reasons.append(str(reason or "pending_final"))
    if blockers:
        return None, list(dict.fromkeys(blockers)), payload
    if pending_reasons and (missing_ids or status != "graded"):
        return None, list(dict.fromkeys(
            ["pending_or_blocked_grade"] + pending_reasons)), payload
    if dnp_ids:
        # Complete verified DNPs are known nonappearances, never zero scores.
        # The existing strict Lock-In weekly semantics exclude a selected DNP
        # from an authoritative regular beat observation.
        return None, ["verified_dnp_non_appearance"], {
            "payload": payload,
            "dnpGameIds": sorted(dnp_ids),
            "playedGameIds": sorted(played_ids),
            "missingGameIds": sorted(missing_ids),
            "completionChecks": completion_checks,
        }
    if missing_ids:
        return None, list(dict.fromkeys(
            ["missing_or_incomplete_game_outcome"] + pending_reasons)), payload
    if set(played_ids) != set(requested_ids):
        blockers.append("played_game_set_mismatch")
    if status is not None and str(status).casefold() != "graded":
        blockers.append(f"grade_status_not_graded:{status}")
    if weekly_block.get("gradeStatus") not in (None, "graded"):
        blockers.append(f"weekly_grade_status_not_graded:{weekly_block.get('gradeStatus')}")
    if blockers:
        return None, list(dict.fromkeys(blockers)), payload
    if not played_ids:
        return None, ["no_valid_played_game_outcome"], payload
    derived_best = max(authoritative_fpts[gid] for gid in played_ids)
    if weekly_block.get("realizedBestFpts") is not None:
        payload_best = _finite(weekly_block.get("realizedBestFpts"))
        if payload_best is None or abs(payload_best - derived_best) > 1e-4:
            blockers.append("grade_realized_best_derivation_mismatch")
    derived_beat = bool(derived_best > float(decision.get("scoreToBeat")))
    if weekly_block.get("beat") is not None and bool(
            weekly_block.get("beat")) != derived_beat:
        blockers.append("grade_beat_derivation_mismatch")
    if blockers:
        return None, list(dict.fromkeys(blockers)), payload
    return {
        "payload": payload,
        "payloadSha256": sha256_canonical(payload),
        "resultIdentity": resolved_identity,
        "resultRevision": resolved_revision,
        "resultRevisionContractVersion": GRADE_RESULT_REVISION_CONTRACT_VERSION,
        "resultRevisionBasis": target_basis,
        "resultPersistence": resolved_persistence,
        "resultRevisionStatus": resolved_status,
        "resultRowSha256": resolved_row_sha,
        "resultRecordedAt": resolved_recorded_at,
        "resultFinalizationCutoff": resolved_finalization_cutoff,
        "resultPayloadSha256": resolved_payload_sha,
        "finalizationCutoff": payload.get("finalizationCutoff")
        or payload.get("evidenceCutoff") or grade_cutoff_iso,
        "gradeStatus": "graded",
        "playedGameIds": sorted(played_ids),
        "dnpGameIds": sorted(dnp_ids),
        "missingGameIds": sorted(missing_ids),
        "realizedBestFpts": float(derived_best),
        "beat": derived_beat,
        "gameRealizedFpts": {
            gid: float(authoritative_fpts[gid]) for gid in sorted(played_ids)},
        "completionChecks": completion_checks,
        "storedResultRows": stored_rows,
        "storedResultHistory": [
            {
                "resultRevision": entry["resultRevision"],
                "resultIdentity": entry["resultIdentity"],
                "recordedAt": entry["recordedAt"],
                "finalizationCutoff": entry["finalizationCutoff"],
                "rowSha256": entry["rowSha256"],
                "resultOrder": entry["canonicalOrder"],
                "authoritativeCurrent": entry["authoritativeCurrent"],
                "supersededByLaterResult": entry["supersededByLaterResult"],
                "cutoffVisibleAtGradeCutoff": any(
                    entry is visible for visible in cutoff_visible),
                "recordedByGradeCutoff": bool(
                    entry["recordedAtDt"] is not None
                    and grade_cutoff_dt is not None
                    and entry["recordedAtDt"] <= grade_cutoff_dt),
                "authoritativeAtGradeCutoff": (
                    entry is authoritative_at_cutoff),
            }
            for entry in history_entries
        ],
    }, [], payload


# ---------------------------------------------------------------------------
# Reference manifest resolver


def _verify_declared_row_hashes(row_hashes, expected, *, resolved_rows):
    blockers = []
    verified_count = 0
    for key, expected_sha in (expected or {}).items():
        if not _is_hex64(str(expected_sha)):
            blockers.append(f"declared_row_hash_invalid:{key}")
            continue
        actual = resolved_rows.get(key)
        if actual is None:
            blockers.append(f"declared_row_hash_target_missing:{key}")
            continue
        if str(expected_sha).lower() != actual:
            blockers.append(f"source_row_hash_mismatch:{key}")
        else:
            verified_count += 1
    return blockers, verified_count


def _validate_manifest_shape(manifest):
    if not isinstance(manifest, dict):
        raise WeeklyGateResolutionError(
            "weekly Lock-In reference manifest must be a mapping",
            code="WEEKLY_GATE_MANIFEST_INVALID")
    for forbidden in ("savedWeeklyLockInEvents", "weeklyLockInEvents",
                      "savedLockInDecisions"):
        if forbidden in manifest and isinstance(manifest.get(forbidden), list):
            raise WeeklyGateResolutionError(
                "raw weekly event list is not a canonical reference manifest; "
                "package events must supply manifest references",
                code="WEEKLY_GATE_RAW_EVENTS_NOT_REFERENCE_MANIFEST")
    version = manifest.get("manifestVersion")
    if version != WEEKLY_REFERENCE_MANIFEST_VERSION:
        raise WeeklyGateResolutionError(
            f"unsupported weekly Lock-In reference manifest version {version!r}; "
            f"requires {WEEKLY_REFERENCE_MANIFEST_VERSION!r}",
            code="WEEKLY_GATE_MANIFEST_VERSION_UNSUPPORTED")
    contract_version = manifest.get("contractVersion")
    if contract_version not in (None, "", WEEKLY_GATE_CONTRACT_VERSION):
        raise WeeklyGateResolutionError(
            f"unsupported weekly Lock-In reference contract version "
            f"{contract_version!r}",
            code="WEEKLY_GATE_CONTRACT_VERSION_UNSUPPORTED")
    events = manifest.get("events")
    if not isinstance(events, list):
        raise WeeklyGateResolutionError(
            "weekly Lock-In reference manifest requires an events list",
            code="WEEKLY_GATE_MANIFEST_EVENTS_MISSING")
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            raise WeeklyGateResolutionError(
                f"weekly reference event #{index} must be a mapping",
                code="WEEKLY_GATE_EVENT_REFERENCE_INVALID")
        if not _text(event.get("decisionId")):
            raise WeeklyGateResolutionError(
                f"weekly reference event #{index} requires decisionId",
                code="WEEKLY_GATE_EVENT_REFERENCE_INVALID")
        forbidden_keys = {
            "pBeatsScoreIfPlaysSelectedGames",
            "baselinePBeatsScoreIfPlaysSelectedGames",
            "actualWeeklyBest", "verifiedFinal", "gradeStatus",
            "sourceEvidenceId", "contentSha256", "payloadHash",
            "verificationStatus", "evidenceClass", "authoritativeVerified",
            "weekly", "odds", "gradingEvidence", "result", "results",
        }
        present = sorted(forbidden_keys & set(event))
        if present:
            raise WeeklyGateResolutionError(
                f"weekly reference event #{index} carries raw evidence/outcome "
                f"fields that are not accepted as proof: {present}",
                code="WEEKLY_GATE_RAW_EVENT_FIELDS_NOT_ALLOWED",
                details={"index": index, "fields": present})
    return manifest


def _resolve_event_reference(db, manifest, candidate, export, export_info,
                             event_ref, *, index, evidence_is_real,
                             evaluation_cutoff_dt, source_row_hashes):
    blockers = []
    reference_id = str(event_ref.get("referenceId")
                       or event_ref.get("decisionId"))
    decision_id = str(event_ref.get("decisionId"))
    event_cutoff_raw = event_ref.get("evaluationCutoff")
    event_cutoff_dt = evaluation_cutoff_dt
    if event_cutoff_raw not in (None, ""):
        parsed = _parse_ts(event_cutoff_raw)
        if parsed is None:
            return None, ["invalid_event_evaluation_cutoff"]
        if parsed > evaluation_cutoff_dt:
            return None, ["event_evaluation_cutoff_after_manifest_cutoff"]
        event_cutoff_dt = parsed
    grade_cutoff_raw = (event_ref.get("gradeCutoff")
                        or manifest.get("gradeCutoff")
                        or event_ref.get("evaluationCutoff")
                        or manifest.get("evaluationCutoff"))
    grade_cutoff_dt = _parse_ts(grade_cutoff_raw)
    if grade_cutoff_dt is None:
        return None, ["missing_or_invalid_grade_cutoff"]
    if grade_cutoff_dt > event_cutoff_dt:
        return None, ["grade_cutoff_after_evaluation_cutoff"]
    decision, decision_row_hash = _fetch_decision_row(db, decision_id)
    if decision is None:
        return None, ["unknown_decision_record"]
    source_row_hashes[f"decision:{decision_id}"] = decision_row_hash
    decision_recorded = _parse_ts(decision.get("recordedAt"))
    if decision_recorded is None:
        blockers.append("missing_or_invalid_decision_recorded_at")
    elif decision_recorded > event_cutoff_dt:
        blockers.append("decision_not_recorded_by_evaluation_cutoff")
    evidence_rows = _fetch_evidence_rows(db, decision_id)
    expected_revision = event_ref.get("evidenceRevision")
    if expected_revision not in (None, ""):
        try:
            expected_revision = int(expected_revision)
        except (TypeError, ValueError):
            return None, ["invalid_declared_evidence_revision"]
    evidence_row, selection_blockers = _select_evidence_asof(
        evidence_rows, event_cutoff_dt,
        expected_revision=expected_revision,
        expected_revision_id=event_ref.get("evidenceRevisionId"))
    if evidence_row is None:
        return None, list(dict.fromkeys(selection_blockers))
    source_row_hashes[
        f"evidence:{decision_id}:{evidence_row['revision']}"] = (
            evidence_row["rowSha256"])
    decision_view = _decision_view_with_evidence(decision, evidence_row)
    decision = decision_view
    # Consume the C05 historical as-of resolver when integrated; it must see
    # the same decision availability/evidence revision and current safety.
    resolve_state_fn = getattr(lock_in, "resolve_decision_state", None)
    if callable(resolve_state_fn):
        try:
            state_envelope = resolve_state_fn(
                db, decision_id, as_of=event_cutoff_dt.isoformat())
        except TypeError:
            try:
                state_envelope = resolve_state_fn(
                    db, decision_id, cutoff=event_cutoff_dt.isoformat())
            except Exception:
                state_envelope = None
        except Exception:
            state_envelope = None
        if isinstance(state_envelope, dict):
            if not state_envelope.get("decisionAvailable"):
                blockers.append(
                    "c05_decision_not_available_at_cutoff:"
                    f"{state_envelope.get('reason') or 'unavailable'}")
            state_revision = state_envelope.get("evidenceRevision")
            if state_revision is not None and str(state_revision) != str(
                    evidence_row.get("revision")):
                blockers.append("c05_asof_evidence_revision_mismatch")
            if evidence_is_real:
                safety = state_envelope.get("currentSafety")
                safety = safety if isinstance(safety, dict) else {}
                if safety.get("effectiveAuthoritativeVerified") is not True \
                        or safety.get("effectiveIndependentSourceVerified") is not True \
                        or safety.get("effectiveProspectiveEligible") is not True \
                        or safety.get(
                            "effectiveAuthoritativeProspectiveEligible") is not True:
                    blockers.append("c05_current_safety_not_authoritative")
                for code in (safety.get("blockers") or []):
                    if str(code) not in blockers:
                        blockers.append(str(code))
    # Validate decision identity (canonical identity snapshot stored with the
    # immutable evidence revision, not a caller-supplied mapping).
    payload = evidence_row["payload"]
    canonical = payload.get("canonicalIdentity") or {}
    identity_complete = bool(
        canonical.get("complete") is not False
        and (canonical.get("leagueId") or decision.get("leagueId"))
        and (canonical.get("playerId") or decision.get("playerId"))
        and (canonical.get("matchupWeek") is not None or decision.get("week") is not None)
        and (canonical.get("gameIds") or decision.get("gameIds")))
    if not identity_complete:
        blockers.append("missing_canonical_decision_identity")
    try:
        if int(decision.get("week")) <= 0:
            raise ValueError("week")
    except (TypeError, ValueError):
        blockers.append("missing_or_invalid_period_week")
    claimed = payload.get("claimed") or {}
    if claimed.get("scoreToBeat") not in (None, "") and \
            _finite(claimed.get("scoreToBeat")) != _finite(decision.get("scoreToBeat")):
        blockers.append("evidence_score_to_beat_mismatch")
    if claimed.get("action") not in (None, "") and \
            str(claimed.get("action")) != str(decision.get("action")):
        blockers.append("evidence_action_choice_mismatch")
    if decision.get("action") in (None, "", "unknown", "undeclared"):
        blockers.append("action_choice_undeclared")
    if claimed.get("eligibleGameIds") is not None:
        claimed_ids = [str(item) for item in claimed.get("eligibleGameIds") or []]
        if sorted(claimed_ids) != sorted(
                str(item) for item in decision.get("gameIds") or []):
            blockers.append("evidence_eligible_game_set_mismatch")
    if claimed.get("forecastIssuedAt") not in (None, "") and \
            claimed.get("forecastIssuedAt") != decision.get("forecastIssuedAt"):
        blockers.append("evidence_forecast_issued_at_mismatch")
    timing_info, timing_blockers = _format_decision_timing(decision, evidence_row)
    blockers.extend(timing_blockers)
    claimed_deadline_raw = claimed.get("deadline")
    actual_deadline_raw = decision.get("deadline")
    claimed_deadline_dt = (_parse_ts(claimed_deadline_raw)
                           if claimed_deadline_raw not in (None, "") else None)
    actual_deadline_dt = (_parse_ts(actual_deadline_raw)
                          if actual_deadline_raw not in (None, "") else None)
    if (claimed_deadline_raw not in (None, "")) != (
            actual_deadline_raw not in (None, "")):
        blockers.append("evidence_deadline_mismatch")
    elif claimed_deadline_raw not in (None, "") and (
            claimed_deadline_dt is None or actual_deadline_dt is None
            or claimed_deadline_dt != actual_deadline_dt):
        blockers.append("evidence_deadline_mismatch")
    if timing_info is not None:
        relevant_cutoff_dt = _parse_ts(timing_info["relevantCutoffAt"])
        if decision.get("deadline") not in (None, "") and \
                event_ref.get("deadline") not in (None, "") and \
                _parse_ts(event_ref.get("deadline")) != _parse_ts(decision.get("deadline")):
            blockers.append("declared_deadline_mismatch")
    else:
        relevant_cutoff_dt = None
    # Pre-outcome eligibility through the shared prospective sample contract
    # (C05/C03-aware when integrated; conservative extras below always apply).
    try:
        pre = prospective_sample.evaluate_decision_pre_outcome(
            decision, db=db)
    except Exception as error:
        pre = {"prospectiveBlockerCodes": [
            f"prospective_pre_outcome_error:{type(error).__name__}"],
            "prospectiveBlockers": []}
    for code in pre.get("prospectiveBlockerCodes") or []:
        if code in (
                "MISSING_RELEVANT_CUTOFF", "CLAIMED_AT_OR_AFTER_RELEVANT_CUTOFF",
                "RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF",
                "FORECAST_ISSUED_AFTER_DECISION",
                "FORECAST_ISSUED_AT_OR_AFTER_RELEVANT_CUTOFF",
                "MISSING_PRE_TIP_FORECAST_ID", "MISSING_CANONICAL_IDENTITY",
                "SNAPSHOT_UNAVAILABLE_OR_MISMATCH", "NO_SELECTED_GAMES",
                "MISSING_ELIGIBLE_GAMES", "MISSING_SCORE_TO_BEAT",
                "ACTION_UNDECLARED", "GRADING_COVERAGE_UNAVAILABLE"):
            if code not in blockers:
                blockers.append(code)
    linked_ids = list(payload.get("evidenceRecordIds") or [])
    linked_records, linked_blockers = _fetch_linked_evidence_records(
        db, linked_ids, event_cutoff_dt)
    if evidence_is_real:
        c03_ok, c03_blockers = _c03_evidence_is_authoritative(
            evidence_row, linked_records=linked_records,
            evaluation_cutoff_dt=event_cutoff_dt,
            relevant_cutoff_dt=relevant_cutoff_dt,
            decision_view=decision)
        for code in c03_blockers:
            if code not in blockers:
                blockers.append(code)
    if event_ref.get("evidenceRecordIds") is not None:
        expected_ids = sorted(str(item) for item in (
            event_ref.get("evidenceRecordIds") or []))
        actual_ids = sorted(str(item) for item in linked_ids)
        if expected_ids != actual_ids:
            blockers.append("declared_evidence_record_ids_mismatch")
    if event_ref.get("sourceRecordId") not in (None, ""):
        resolved_source_id = (
            (evidence_row["payload"].get("verification") or {}).get(
                "sourceIdentity") or {}).get("sourceRecordId")
        if resolved_source_id in (None, "") and linked_ids:
            resolved_source_id = linked_ids[0]
        if str(event_ref["sourceRecordId"]) != str(resolved_source_id):
            blockers.append("declared_source_record_id_mismatch")
    baseline_forecast, baseline_blockers = _resolve_baseline_forecast(
        db, decision, event_ref.get("baselineForecastRef") or {},
        cutoff_dt=event_cutoff_dt)
    if baseline_forecast is None:
        blockers.extend(baseline_blockers)
    else:
        source_row_hashes[
            f"snapshot:{decision.get('leagueId')}:{decision.get('rosterId')}:"
            f"{baseline_forecast['snapshot']['issuedAt']}"] = (
                baseline_forecast["snapshotRow"]["snapshotSha256"])
    # Verify decision/evidence/grade timestamps against both cutoffs.
    decision_dt = _parse_ts(decision.get("decisionAt"))
    if decision_dt is not None and decision_dt > event_cutoff_dt:
        blockers.append("decision_at_after_evaluation_cutoff")
    if relevant_cutoff_dt is not None and grade_cutoff_dt < (
            _parse_ts(decision.get("recordedAt")) or datetime.min.replace(
                tzinfo=timezone.utc)):
        blockers.append("grade_cutoff_before_decision_recorded")
    period_info = None
    if baseline_forecast is not None:
        period_info, period_blockers = _verify_period_boundary(
            db, decision, baseline_forecast)
        blockers.extend(period_blockers)
        origin_scoring = _resolve_origin_scoring(
            db, decision, baseline_forecast["scoringWeights"],
            baseline_forecast["scoringVersion"],
            cutoff_iso=(decision.get("decisionAt")
                        or event_cutoff_dt.isoformat()))
        for code in origin_scoring.get("blockers") or []:
            if code not in blockers:
                blockers.append(code)
    # Grade resolution (C05/C09-aware shared finalization contract).
    grade, grade_blockers, grade_payload = _resolve_grade(
        db, decision, event_ref, grade_cutoff_iso=grade_cutoff_dt.isoformat())
    grade_details = None
    if grade is None:
        blockers.extend(grade_blockers)
        if isinstance(grade_payload, dict):
            payload_hash = sha256_canonical(grade_payload)
            source_row_hashes[f"gradePayload:{decision_id}"] = payload_hash
            grade_details = {
                "dnpGameIds": list(grade_payload.get("dnpGameIds") or []),
                "playedGameIds": list(grade_payload.get("playedGameIds") or []),
                "missingGameIds": list(grade_payload.get("missingGameIds") or []),
                "detectedOutcome": (
                    "verified_dnp_non_appearance"
                    if grade_payload.get("dnpGameIds")
                    else "missing_or_unresolved_outcome"
                    if grade_payload.get("missingGameIds")
                    else None),
            }
        elif grade_blockers:
            grade_details = {
                "detectedOutcome": "missing_or_unresolved_outcome"}
    else:
        source_row_hashes[f"gradePayload:{decision_id}"] = grade["payloadSha256"]
        history_entries = grade.get("storedResultHistory") or []
        if history_entries:
            latest_row_sha = history_entries[-1].get("rowSha256")
            if latest_row_sha:
                source_row_hashes[f"latestResult:{decision_id}"] = latest_row_sha
        else:
            stored_rows = grade.get("storedResultRows") or []
            if stored_rows:
                source_row_hashes[f"latestResult:{decision_id}"] = stored_rows[-1]["rowSha256"]
        if grade.get("resultRowSha256"):
            resolved_rev = grade.get("resultRevision")
            result_hash_key = (
                f"{GRADE_RESULT_ROW_HASH_PREFIX}:{decision_id}:{resolved_rev}"
                if resolved_rev is not None else
                f"gradeResult:{decision_id}:{grade.get('resultRecordedAt')}")
            source_row_hashes[result_hash_key] = grade["resultRowSha256"]
    if baseline_forecast is not None and grade is not None:
        if sorted(grade["playedGameIds"]) != sorted(
                baseline_forecast["selectedGameIds"]):
            if grade.get("dnpGameIds"):
                pass  # DNP-specific blocker already reported by _resolve_grade
            else:
                blockers.append("grade_game_set_mismatch")
    # Candidate saved pre-tip forecast resolution.
    candidate_forecast = None
    if baseline_forecast is not None and relevant_cutoff_dt is not None:
        candidate_forecast, candidate_blockers = _resolve_candidate_forecast(
            export, export_info, candidate, decision,
            event_ref.get("candidateForecastRef") or {},
            baseline_forecast,
            evaluation_cutoff_dt=event_cutoff_dt,
            relevant_cutoff_dt=relevant_cutoff_dt)
        if candidate_forecast is None:
            blockers.extend(candidate_blockers)
        else:
            for gid, row_sha in candidate_forecast["rowHashes"].items():
                source_row_hashes[f"candidateForecast:{decision_id}:{gid}"] = row_sha
    # Supplied expected verification fields never replace derivation; a
    # disagreement is an explicit rejection.
    expected = event_ref.get("expected")
    expected = expected if isinstance(expected, dict) else {}
    derived_actual = grade["realizedBestFpts"] if grade is not None else None
    derived_beat = grade["beat"] if grade is not None else None
    for key in ("scoreToBeat", "season", "week", "scoringVersion",
                "forecastIssuedAt", "playerId", "leagueId", "rosterId"):
        if key in expected:
            actual_value = decision.get(key)
            if key == "scoreToBeat":
                if _finite(expected[key]) != _finite(actual_value):
                    blockers.append(f"supplied_value_mismatch:{key}")
            elif str(expected[key]) != str(actual_value):
                blockers.append(f"supplied_value_mismatch:{key}")
    for key in ("savedEligibleGameIds", "gradedGameIds", "selectedGameIds"):
        if key in expected:
            actual_ids = (baseline_forecast or {}).get("selectedGameIds") or []
            if key == "gradedGameIds" and grade is not None:
                actual_ids = sorted(grade["playedGameIds"])
            expected_ids = [str(item) for item in (expected[key] or [])]
            if sorted(expected_ids) != sorted(actual_ids):
                blockers.append(f"supplied_value_mismatch:{key}")
    if "deadline" in expected:
        actual_deadline = timing_info.get("deadline") if timing_info else None
        if _parse_ts(expected["deadline"]) != _parse_ts(actual_deadline):
            blockers.append("supplied_value_mismatch:deadline")
    if "tipoff" in expected:
        actual_tipoff = timing_info.get("earliestGameTipoff") if timing_info else None
        if _parse_ts(expected["tipoff"]) != _parse_ts(actual_tipoff):
            blockers.append("supplied_value_mismatch:tipoff")
    if "baselinePBeatsScoreIfPlaysSelectedGames" in expected and \
            baseline_forecast is not None:
        if _finite(expected["baselinePBeatsScoreIfPlaysSelectedGames"]) is None or \
                abs(float(expected["baselinePBeatsScoreIfPlaysSelectedGames"])
                    - baseline_forecast["probability"]) > 1e-9:
            blockers.append("supplied_value_mismatch:baselineProbability")
    if "candidatePBeatsScoreIfPlaysSelectedGames" in expected and \
            candidate_forecast is not None:
        if _finite(expected["candidatePBeatsScoreIfPlaysSelectedGames"]) is None or \
                abs(float(expected["candidatePBeatsScoreIfPlaysSelectedGames"])
                    - candidate_forecast["probability"]) > 1e-9:
            blockers.append("supplied_value_mismatch:candidateProbability")
    if "pBeatsScoreIfPlaysSelectedGames" in expected and \
            candidate_forecast is not None:
        if _finite(expected["pBeatsScoreIfPlaysSelectedGames"]) is None or \
                abs(float(expected["pBeatsScoreIfPlaysSelectedGames"])
                    - candidate_forecast["probability"]) > 1e-9:
            blockers.append("supplied_value_mismatch:candidateProbability")
    if "actualWeeklyBest" in expected and grade is not None:
        if _finite(expected["actualWeeklyBest"]) is None or \
                abs(float(expected["actualWeeklyBest"])
                    - grade["realizedBestFpts"]) > 1e-6:
            blockers.append("supplied_value_mismatch:actualWeeklyBest")
    if "beat" in expected and grade is not None:
        if bool(expected["beat"]) != bool(derived_beat):
            blockers.append("supplied_value_mismatch:beat")
    if "gradeStatus" in expected and grade is not None:
        if str(expected["gradeStatus"]).casefold() != "graded":
            blockers.append("supplied_value_mismatch:gradeStatus")
    # Verify any declared evidence revision id / grade revision id.
    if event_ref.get("gradeRevisionId") not in (None, "") and \
            grade is not None:
        candidates = {
            str(grade.get("resultIdentity")),
            str(grade.get("resultIdentity") or "").split(":")[-1],
            str(grade.get("resultRevision")),
        }
        if str(event_ref["gradeRevisionId"]) not in candidates:
            blockers.append("grade_revision_mismatch")
    blockers = list(dict.fromkeys(blockers))
    if blockers:
        rejected_entry = {
            "kind": "rejected",
            "referenceId": reference_id,
            "decisionId": decision_id,
            "index": index,
            "reasons": blockers,
            "evidenceRevision": evidence_row["revision"],
            "sourceRowHashes": copy.deepcopy(source_row_hashes),
        }
        if grade_details is not None:
            rejected_entry["outcomeDetails"] = grade_details
            if grade_details.get("dnpGameIds"):
                rejected_entry["knownDnpGameIds"] = list(
                    grade_details["dnpGameIds"])
        if period_info is not None:
            rejected_entry["period"] = copy.deepcopy(period_info)
        return rejected_entry, []
    # Build canonical event for scoring.  Probabilities are derived from exact
    # immutable draws; caller claims were only verified, never used.
    verification = payload.get("verification") or {}
    classification = payload.get("classification") or {}
    eligibility = payload.get("prospectiveEligibility") or {}
    source_identity = verification.get("sourceIdentity") or {}
    source_id = (source_identity.get("sourceRecordId")
                 if isinstance(source_identity, dict) else None)
    if source_id in (None, ""):
        source_id = linked_ids[0] if linked_ids else None
    evidence_ids = sorted({
        str(record.get("evidenceId")) for record in linked_records
        if record.get("evidenceId") is not None})
    verification_status = (
        "independently_verified"
        if (evidence_is_real and all(record.get("independentlyVerified")
                                     for record in linked_records)
            and linked_records and not any(
                code for code in blockers))
        else str(decision.get("verificationStatus") or "unverified"))
    event = {
        "decisionId": decision_id,
        "referenceId": reference_id,
        "evidenceKind": ("real" if evidence_is_real else "synthetic_fixture"),
        "evidenceType": "saved_lock_in_decision",
        "verificationStatus": verification_status,
        "evidenceClass": (
            "independently_verified_contemporaneous"
            if verification_status == "independently_verified"
            else str(decision.get("evidenceClass") or "retrospective_local")),
        "authoritativeVerified": bool(
            evidence_is_real and verification_status == "independently_verified"
            and decision.get("authoritativeVerified")),
        "prospectiveEligible": bool(evidence_is_real and verification_status ==
                                    "independently_verified"
                                    and decision.get("prospectiveEligible")),
        "authoritativeProspectiveEligible": bool(
            evidence_is_real and verification_status ==
            "independently_verified"
            and decision.get("authoritativeProspectiveEligible")),
        "prospectiveBlockers": (
            [] if evidence_is_real and verification_status ==
            "independently_verified" else ["UNVERIFIED_OR_NON_REAL_EVIDENCE"]),
        "excludedFromEvidence": bool(decision.get("excludedFromEvidence")),
        "source": (source_identity.get("source")
                   if isinstance(source_identity, dict) else None)
        or "saved_snapshot_decision_record",
        "sourceEvidenceId": source_id,
        "contentSha256": (verification.get("artifactDigest")
                          or payload.get("contentSha256")),
        "payloadHash": evidence_row["rowSha256"],
        "verificationMethod": (verification.get("verificationMethod")
                               or verification.get("method")),
        "decisionAt": timing_info["decisionAt"],
        "recordedAt": decision.get("recordedAt"),
        "observedAt": (
            (linked_records[0].get("actualObservedAt")
             or linked_records[0].get("providerPublishedAt")
             or linked_records[0].get("observedAt"))
            if linked_records else None),
        "deadline": timing_info["relevantCutoffAt"],
        "season": str(canonical.get("season") or decision.get("season")
                      or "unknown"),
        "week": int(decision.get("week")),
        "periodVerified": True,
        "weekAssignmentVerified": True,
        "groupKey": (payload.get("groupKey") or canonical.get("groupKey")
                     or decision.get("groupKey")),
        "savedEligibleGameIds": baseline_forecast["selectedGameIds"],
        "gradedGameIds": sorted(grade["playedGameIds"]),
        "gameSetVerified": True,
        "scoreToBeat": baseline_forecast["scoreToBeat"],
        "actualWeeklyBest": grade["realizedBestFpts"],
        "verifiedFinal": True,
        "gradeStatus": "graded",
        "gradingEvidence": {
            "finalVerified": True,
            "completionVerified": True,
            "gradeStatus": "graded",
            "resultRevisionId": grade.get("resultIdentity"),
            "resultRevision": grade.get("resultRevision"),
            "resultRevisionContractVersion": grade.get(
                "resultRevisionContractVersion"),
            "resultPersistence": grade.get("resultPersistence"),
            "resultRevisionStatus": grade.get("resultRevisionStatus"),
            "resultRevisionBasis": grade.get("resultRevisionBasis"),
            "resultRowSha256": grade.get("resultRowSha256"),
            "resultRecordedAt": grade.get("resultRecordedAt"),
            "resultFinalizationCutoff": grade.get("resultFinalizationCutoff"),
            "resultPayloadSha256": grade.get("resultPayloadSha256"),
            "finalizationCutoff": grade.get("finalizationCutoff"),
            "playedGameIds": list(grade["playedGameIds"]),
            "dnpGameIds": list(grade["dnpGameIds"]),
            "missingGameIds": list(grade["missingGameIds"]),
            "gameRealizedFpts": copy.deepcopy(grade["gameRealizedFpts"]),
        },
        "resultRevisionId": grade.get("resultIdentity"),
        "resultRevision": grade.get("resultRevision"),
        "resultRevisionContractVersion": grade.get(
            "resultRevisionContractVersion"),
        "resultPersistence": grade.get("resultPersistence"),
        "resultRevisionStatus": grade.get("resultRevisionStatus"),
        # Candidate probability is the gate prediction; released baseline is
        # the paired comparator.  Both derive from exact pre-tip draws.
        "pBeatsScoreIfPlaysSelectedGames": candidate_forecast["probability"],
        "baselinePBeatsScoreIfPlaysSelectedGames": baseline_forecast["probability"],
        "candidatePBeatsScoreIfPlaysSelectedGames": candidate_forecast["probability"],
        "pathModelVersion": candidate_forecast["pathModelVersion"],
        "independenceDefault": (
            candidate_forecast["derivation"]["dependence"] == "independent"),
        "savedProbabilitySource": "verified_exact_forecast_distribution",
        "canonicalBinding": {
            "contractVersion": WEEKLY_GATE_CONTRACT_VERSION,
            "resolverVersion": WEEKLY_RESOLVER_VERSION,
            "referenceId": reference_id,
            "decisionId": decision_id,
            "evaluationCutoff": event_cutoff_dt.isoformat(),
            "gradeCutoff": grade_cutoff_dt.isoformat(),
            "decisionRowSha256": decision_row_hash,
            "evidenceRevision": evidence_row["revision"],
            "evidenceRevisionId": _evidence_revision_id(evidence_row),
            "evidenceRowSha256": evidence_row["rowSha256"],
            "evidenceRecordIds": evidence_ids,
            "sourceRecordId": source_id,
            "canonicalIdentity": copy.deepcopy(canonical),
            "baselineForecast": {
                "snapshot": copy.deepcopy(baseline_forecast["snapshot"]),
                "snapshotSha256": baseline_forecast["snapshot"]["snapshotSha256"],
                "forecastIds": copy.deepcopy(baseline_forecast["forecastIds"]),
                "drawsSha256": copy.deepcopy(baseline_forecast["drawsHashes"]),
                "probability": baseline_forecast["probability"],
                "derivation": copy.deepcopy(baseline_forecast["derivation"]),
                "modelVersion": baseline_forecast["modelVersion"],
                "scoringVersion": baseline_forecast["scoringVersion"],
                "scoringWeightsSha256": _scoring_weights_sha(
                    baseline_forecast["scoringWeights"])[0],
                "storedOddsProbability": (
                    baseline_forecast["storedOdds"].get(
                        "pBeatsScoreIfPlaysSelectedGames")),
            },
            "candidateForecast": {
                "candidateId": candidate_forecast["candidateId"],
                "candidateVersion": candidate_forecast["candidateVersion"],
                "artifactSha256": candidate_forecast["artifactSha256"],
                "fitInformationCutoff": candidate_forecast[
                    "fitInformationCutoff"],
                "forecastExport": copy.deepcopy(candidate_forecast["export"]),
                "issuedAt": candidate_forecast["issuedAt"],
                "forecastIds": copy.deepcopy(candidate_forecast["forecastIds"]),
                "drawsSha256": copy.deepcopy(candidate_forecast["drawsHashes"]),
                "rowHashes": copy.deepcopy(candidate_forecast["rowHashes"]),
                "probability": candidate_forecast["probability"],
                "derivation": copy.deepcopy(candidate_forecast["derivation"]),
                "scoringVersion": candidate_forecast["rows"][
                    sorted(candidate_forecast["rows"])[0]]["scoringVersion"],
                "scoringWeightsSha256": _scoring_weights_sha(
                    candidate_forecast["rows"][sorted(
                        candidate_forecast["rows"])[0]]["scoringWeights"])[0],
            },
            "grade": {
                "gradeCutoff": grade_cutoff_dt.isoformat(),
                "resultIdentity": grade.get("resultIdentity"),
                "resultRevision": grade.get("resultRevision"),
                "resultRevisionContractVersion": grade.get(
                    "resultRevisionContractVersion"),
                "resultRevisionBasis": grade.get("resultRevisionBasis"),
                "resultPersistence": grade.get("resultPersistence"),
                "resultRevisionStatus": grade.get("resultRevisionStatus"),
                "resultRowSha256": grade.get("resultRowSha256"),
                "resultRecordedAt": grade.get("resultRecordedAt"),
                "resultFinalizationCutoff": grade.get(
                    "resultFinalizationCutoff"),
                "resultPayloadSha256": grade.get("resultPayloadSha256"),
                "payloadSha256": grade["payloadSha256"],
                "playedGameIds": list(grade["playedGameIds"]),
                "dnpGameIds": list(grade["dnpGameIds"]),
                "missingGameIds": list(grade["missingGameIds"]),
                "gameRealizedFpts": copy.deepcopy(grade["gameRealizedFpts"]),
                "realizedBestFpts": grade["realizedBestFpts"],
                "beat": grade["beat"],
                "completionChecks": copy.deepcopy(grade["completionChecks"]),
            },
            "timing": copy.deepcopy(timing_info),
            "period": copy.deepcopy(period_info),
            "linkedEvidenceRecords": [
                {
                    "evidenceId": record.get("evidenceId"),
                    "rowSha256": record.get("rowSha256"),
                    "source": record.get("source"),
                    "sourceEvidenceId": record.get("sourceEvidenceId"),
                    "artifactDigest": record.get("artifactDigest"),
                    "importedAt": record.get("importedAt"),
                    "observedAt": record.get("observedAt"),
                    "verifiedSourcePublishedAt": record.get(
                        "verifiedSourcePublishedAt"),
                    "fixtureOnly": record.get("fixtureOnly"),
                    "synthetic": record.get("synthetic"),
                    "independentlyVerified": record.get(
                        "independentlyVerified"),
                    "blockers": list(record.get("blockers") or []),
                }
                for record in linked_records
            ],
            "sourceRows": copy.deepcopy(source_row_hashes),
            "evidenceIsReal": bool(evidence_is_real),
        },
    }
    return event, []


def resolve_reference_manifest(manifest_or_path, *, base_dir=None,
                               validation_mode="production",
                               source_verifier=None,
                               evidence_kind=None):
    """Resolve a canonical weekly reference manifest read-only.

    Returns a structured resolution; per-event failures are explicit
    ``rejected`` entries (never silently dropped).  Real authority requires
    C03 current verification, C05 cutoff state, C09 completion visibility and
    a frozen source store hash; synthetic/diagnostic resolutions always keep
    ``authoritativeEligible=False`` and ``realEvidenceBound=False``.
    """
    if validation_mode not in ("production", "contract_fixture"):
        raise WeeklyGateResolutionError(
            f"unsupported validation_mode {validation_mode!r}",
            code="WEEKLY_GATE_VALIDATION_MODE_INVALID")
    manifest, manifest_info = load_reference_manifest(
        manifest_or_path, base_dir=base_dir)
    _validate_manifest_shape(manifest)
    manifest_base = manifest_info["baseDir"]
    requested_evidence_kind = (
        evidence_kind if evidence_kind not in (None, "")
        else manifest.get("evidenceKind") or "unspecified")
    structural_mode = validation_mode == "contract_fixture"
    evidence_is_real = _is_real_evidence_kind(requested_evidence_kind)
    disposition = inspect_evidence(
        manifest, requested_evidence_kind=requested_evidence_kind,
        context="weekly Lock-In canonical reference manifest",
        validation_mode=validation_mode, source_verifier=source_verifier)
    if evidence_is_real and not structural_mode:
        conflict_reason = real_mode_conflict_reason(disposition)
        if conflict_reason is not None:
            raise WeeklyGateResolutionError(
                f"weekly Lock-In gate: {conflict_reason}",
                code=CONFLICT_CODE,
                details={"markers": list(disposition.get("markerNames") or [])[:8]})
    if structural_mode:
        evidence_is_real = False
    resolution = {
        "contractVersion": WEEKLY_GATE_CONTRACT_VERSION,
        "resolverVersion": WEEKLY_RESOLVER_VERSION,
        "manifestVersion": manifest.get("manifestVersion"),
        "manifestSource": copy.deepcopy(manifest_info),
        "manifestCanonicalSha256": sha256_canonical(manifest),
        "referenceManifest": copy.deepcopy(manifest),
        "evidenceKind": str(requested_evidence_kind),
        "resolutionEvidenceKind": (
            "real" if evidence_is_real else (
                "contract_fixture" if structural_mode
                else _normalize_evidence_kind(requested_evidence_kind))),
        "validationMode": validation_mode,
        "diagnosticOnly": not evidence_is_real,
        "authoritativeEligible": False,
        "realEvidenceBound": False,
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "evidenceDisposition": disposition_summary(disposition),
        "evidenceDispositionFull": disposition,
        "evaluationCutoff": (
            _norm_ts(manifest.get("evaluationCutoff"), "evaluationCutoff")
            if manifest.get("evaluationCutoff") not in (None, "")
            else None),
        "events": [],
        "canonicalEvents": [],
        "rejected": [],
        "pending": [],
        "deduplicated": [],
        "sourceStore": None,
        "candidate": None,
        "sourceRowHashes": {},
        "sourceRowHashVerification": {
            "verifiedCount": 0, "blockers": []},
    }
    if resolution["evaluationCutoff"] is None:
        raise WeeklyGateResolutionError(
            "weekly Lock-In reference manifest requires evaluationCutoff",
            code="WEEKLY_GATE_EVALUATION_CUTOFF_REQUIRED")
    evaluation_cutoff_dt = _parse_ts(resolution["evaluationCutoff"])
    candidate = manifest.get("candidate")
    if not isinstance(candidate, dict):
        raise WeeklyGateResolutionError(
            "weekly Lock-In reference manifest requires a candidate mapping",
            code="WEEKLY_GATE_CANDIDATE_IDENTITY_MISSING")
    for field in ("candidateId", "candidateVersion"):
        if not _text(candidate.get(field)):
            raise WeeklyGateResolutionError(
                f"manifest candidate requires {field}",
                code="WEEKLY_GATE_CANDIDATE_IDENTITY_MISSING")
    if evidence_is_real:
        if not _is_hex64(str(candidate.get("artifactSha256") or "")):
            raise WeeklyGateResolutionError(
                "real weekly resolution requires a 64-hex candidate "
                "artifactSha256",
                code="WEEKLY_GATE_CANDIDATE_ARTIFACT_HASH_REQUIRED")
        if _parse_ts(candidate.get("fitInformationCutoff")) is None:
            raise WeeklyGateResolutionError(
                "real weekly resolution requires a valid candidate "
                "fitInformationCutoff",
                code="WEEKLY_GATE_CANDIDATE_FIT_CUTOFF_REQUIRED")
        if not _is_hex64(str(candidate.get("forecastExportSha256") or "")):
            raise WeeklyGateResolutionError(
                "real weekly resolution requires a 64-hex "
                "candidate.forecastExportSha256",
                code="WEEKLY_GATE_CANDIDATE_FORECAST_EXPORT_HASH_REQUIRED")
    source_store = manifest.get("sourceStore")
    export, export_info = _fetch_candidate_forecast_export(
        candidate, base_dir=manifest_base,
        evidence_is_real=evidence_is_real)
    try:
        db, store_info = _open_readonly_store(
            source_store, base_dir=manifest_base,
            require_hash=evidence_is_real)
    except WeeklyGateResolutionError:
        raise
    resolution["sourceStore"] = store_info
    resolution["candidate"] = {
        "candidateId": candidate.get("candidateId"),
        "candidateVersion": candidate.get("candidateVersion"),
        "artifactSha256": candidate.get("artifactSha256"),
        "fitInformationCutoff": (
            _parse_ts(candidate.get("fitInformationCutoff")).isoformat()
            if _parse_ts(candidate.get("fitInformationCutoff")) else None),
        "scoringVersion": candidate.get("scoringVersion"),
        "pathModelVersion": (candidate.get("pathModelVersion")
                             or weekly.INDEPENDENT_PATH_VERSION),
        "protocol": candidate.get("protocol")
        or "paired_pretip_as_issued",
        "forecastExport": export_info,
    }
    source_row_hashes = {}
    resolved_candidates = []
    try:
        for index, event_ref in enumerate(manifest.get("events") or []):
            event, errors = _resolve_event_reference(
                db, manifest, candidate, export, export_info, event_ref,
                index=index, evidence_is_real=evidence_is_real,
                evaluation_cutoff_dt=evaluation_cutoff_dt,
                source_row_hashes=source_row_hashes)
            if errors:
                resolution["rejected"].append({
                    "index": index,
                    "decisionId": str(event_ref.get("decisionId")),
                    "referenceId": str(event_ref.get("referenceId")
                                      or event_ref.get("decisionId")),
                    "reasons": list(dict.fromkeys(errors)),
                })
                continue
            if event.get("kind") == "rejected":
                resolution["rejected"].append(event)
            else:
                resolved_candidates.append(event)
    finally:
        db.close()
    # Canonical deduplication: exact decision IDs, group keys and source
    # record identities count at most once (stable manifest order).
    seen_decisions = set()
    seen_groups = set()
    seen_source_records = set()
    canonical_events = []
    for event in resolved_candidates:
        decision_id = str(event["decisionId"])
        if decision_id in seen_decisions:
            resolution["deduplicated"].append({
                "decisionId": decision_id,
                "referenceId": event.get("referenceId"),
                "reason": "duplicate_decision_reference",
            })
            continue
        seen_decisions.add(decision_id)
        group_key = event.get("groupKey")
        if group_key not in (None, ""):
            if str(group_key) in seen_groups:
                resolution["deduplicated"].append({
                    "decisionId": decision_id,
                    "referenceId": event.get("referenceId"),
                    "reason": "duplicate_complete_decision_group",
                    "groupKey": str(group_key),
                })
                continue
            seen_groups.add(str(group_key))
        source_record = (
            event.get("source"),
            event.get("sourceEvidenceId"),
        )
        if source_record[1] not in (None, ""):
            if source_record in seen_source_records:
                resolution["deduplicated"].append({
                    "decisionId": decision_id,
                    "referenceId": event.get("referenceId"),
                    "reason": "duplicate_source_record_identity",
                    "source": source_record[0],
                    "sourceRecordId": source_record[1],
                })
                continue
            seen_source_records.add(source_record)
        canonical_events.append(event)
    # Externally declared source row hashes verify against actual rows.
    declared_hashes = (
        (source_store.get("rowHashes")
         if isinstance(source_store, dict) else {}) or {})
    hash_blockers, verified_count = _verify_declared_row_hashes(
        declared_hashes, declared_hashes, resolved_rows=source_row_hashes)
    resolution["sourceRowHashes"] = copy.deepcopy(source_row_hashes)
    resolution["sourceRowHashVerification"] = {
        "verifiedCount": verified_count,
        "expectedCount": len(declared_hashes),
        "blockers": hash_blockers,
    }
    if hash_blockers:
        resolution["rejected"].append({
            "index": None,
            "decisionId": None,
            "referenceId": "manifest:sourceStore.rowHashes",
            "reasons": list(hash_blockers),
        })
        canonical_events = []
    resolution["canonicalEvents"] = canonical_events
    resolution["events"] = canonical_events
    resolution["usableEvents"] = len(canonical_events)
    resolution["eventsProvided"] = len(manifest.get("events") or [])
    resolution["rejectedEvents"] = len(resolution["rejected"])
    resolution["deduplicatedEvents"] = len(resolution["deduplicated"])
    # Bind canonical event-set digest over exact immutable evidence references.
    event_ids = []
    evidence_ids = []
    evidence_revisions = []
    source_record_ids = []
    grade_revisions = []
    for event in canonical_events:
        binding = event["canonicalBinding"]
        event_ids.append(event["decisionId"])
        evidence_revisions.append(binding["evidenceRevisionId"])
        evidence_ids.extend(binding.get("evidenceRecordIds") or [])
        if binding.get("sourceRecordId"):
            source_record_ids.append(binding["sourceRecordId"])
        if binding.get("grade", {}).get("resultIdentity"):
            grade_revisions.append(binding["grade"]["resultIdentity"])
    canonical_event_set_sha = sha256_canonical([
        {
            "decisionId": event["decisionId"],
            "evidenceRevisionId": event["canonicalBinding"]["evidenceRevisionId"],
            "evidenceRowSha256": event["canonicalBinding"]["evidenceRowSha256"],
            "decisionRowSha256": event["canonicalBinding"]["decisionRowSha256"],
            "baselineSnapshotSha256": event["canonicalBinding"][
                "baselineForecast"]["snapshotSha256"],
            "baselineProbability": event["canonicalBinding"][
                "baselineForecast"]["probability"],
            "candidateArtifactSha256": event["canonicalBinding"][
                "candidateForecast"]["artifactSha256"],
            "candidateDrawsSha256": event["canonicalBinding"][
                "candidateForecast"]["drawsSha256"],
            "candidateProbability": event["canonicalBinding"][
                "candidateForecast"]["probability"],
            "gradePayloadSha256": event["canonicalBinding"]["grade"][
                "payloadSha256"],
            "gradeResultIdentity": event["canonicalBinding"]["grade"].get(
                "resultIdentity"),
            "realizedBestFpts": event["canonicalBinding"]["grade"][
                "realizedBestFpts"],
        }
        for event in canonical_events
    ])
    resolution["canonicalEventSetSha256"] = canonical_event_set_sha
    resolution["bindingSummary"] = {
        "decisionIds": event_ids,
        "evidenceRevisionIds": sorted(set(evidence_revisions)),
        "evidenceRecordIds": sorted(set(evidence_ids)),
        "sourceRecordIds": sorted(set(source_record_ids)),
        "gradeResultIdentities": sorted(set(grade_revisions)),
    }
    # Real authority requires every supplied event to resolve with current
    # verified evidence; any rejected/unresolved event keeps the gate partial.
    all_resolved = bool(
        canonical_events
        and not resolution["rejected"]
        and not resolution["deduplicated"]
        and len(canonical_events) == len(manifest.get("events") or []))
    real_bound = bool(
        evidence_is_real and not structural_mode and all_resolved
        and not hash_blockers
        and all(event.get("verificationStatus") == "independently_verified"
                for event in canonical_events))
    resolution["allEventsResolved"] = all_resolved
    resolution["partial"] = not all_resolved
    resolution["realEvidenceBound"] = real_bound
    resolution["authoritativeEligible"] = real_bound
    resolution["resolvedEventCount"] = len(canonical_events)
    resolution["uniqueDecisionCount"] = len(seen_decisions)
    resolution["uniqueGroupCount"] = len(seen_groups)
    resolution["uniqueSourceRecordCount"] = len(seen_source_records)
    return resolution


# ---------------------------------------------------------------------------
# Canonical scoring + summary binding


def _frozen_criteria_for_gate():
    from . import ml_replay as mr
    return mr.frozen_release_gate_criteria()


def _derive_weekly_gate_evaluation(
        resolution, *, evidence_kind=None,
        require_verified_prospective=None,
        max_brier_deterioration=None,
        max_calibration_deterioration=None,
        criteria=None):
    """Single canonical post-resolution derivation for producer and verifier.

    ``evaluate_reference_manifest`` and ``validate_weekly_gate_summary`` both
    call this function.  Frozen checks, verification counts, deduplication and
    partial status, minimum coverage, metric/summary digests and the release
    verdict are therefore computed once from the resolved canonical events.
    Numeric metric validation uses the D04a contract: finite zero is a valid
    value, while missing, boolean and non-finite values are rejected.
    """
    from . import ml_ensemble_a10b as a10b
    from . import ml_ensemble as me
    criteria = (copy.deepcopy(criteria) if criteria is not None
                else _frozen_criteria_for_gate())
    frozen_tolerances = criteria["secondaryTolerances"]
    resolved_kind = str(
        evidence_kind if evidence_kind not in (None, "")
        else resolution.get("evidenceKind") or "unspecified")
    evidence_is_real = bool(
        resolution.get("resolutionEvidenceKind") == "real"
        and not resolution.get("diagnosticOnly"))
    max_brier = (
        float(frozen_tolerances["maxLockInOddsBrierDeterioration"])
        if max_brier_deterioration is None
        else float(max_brier_deterioration))
    max_cal = (
        float(frozen_tolerances[
            "maxLockInOddsMeanCalibrationErrorDeterioration"])
        if max_calibration_deterioration is None
        else float(max_calibration_deterioration))
    require_verified = (
        evidence_is_real if require_verified_prospective is None
        else bool(require_verified_prospective))
    min_verified = int(criteria.get("weeklyLockInMinimumVerifiedEvents", 1))
    events = list(resolution.get("canonicalEvents") or [])
    rejected = copy.deepcopy(list(resolution.get("rejected") or []))
    pending = copy.deepcopy(list(resolution.get("pending") or []))
    deduplicated = copy.deepcopy(list(resolution.get("deduplicated") or []))
    events_provided = int(resolution.get("eventsProvided", len(events)) or 0)
    canonical_event_set_sha = resolution.get("canonicalEventSetSha256")
    gate_policy_version = me.GATE_POLICY_VERSION
    gate_criteria_sha = me.FROZEN_GATE_CRITERIA_SHA256
    base = {
        "evaluationVersion": a10b.A10B_PIPELINE_VERSION,
        "weeklyGateEvaluationVersion": WEEKLY_EVALUATION_VERSION,
        "contractVersion": WEEKLY_GATE_CONTRACT_VERSION,
        "resolverVersion": WEEKLY_RESOLVER_VERSION,
        "gatePolicyVersion": gate_policy_version,
        "gateCriteriaSha256": gate_criteria_sha,
        "evidenceKind": resolved_kind,
        "diagnosticOnly": not evidence_is_real,
        "authoritativeEligible": bool(resolution.get("authoritativeEligible")),
        "realEvidenceBound": bool(resolution.get("realEvidenceBound")),
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "verificationRequired": bool(require_verified),
        "partial": True,
        "fullEvidencePass": False,
        "verifiedProspectiveEvidence": False,
        "passed": None,
        "evaluated": False,
        "pending": True,
        "rawPredictiveDrawsRetained": False,
        "independenceDefault": True,
        "strictRule": "actualWeeklyBest > scoreToBeat (ties do not beat)",
        "savedProbabilitySource": "verified_exact_forecast_distribution",
        "evidenceDisposition": copy.deepcopy(
            resolution.get("evidenceDisposition")),
        "sourceStore": copy.deepcopy(resolution.get("sourceStore")),
        "candidate": copy.deepcopy(resolution.get("candidate")),
        "canonicalEventSetSha256": canonical_event_set_sha,
        "sourceRowHashes": copy.deepcopy(resolution.get("sourceRowHashes")),
        "bindingSummary": copy.deepcopy(resolution.get("bindingSummary")),
        "eventsProvided": events_provided,
        "rejected": rejected,
        "pendingReasons": pending,
        "deduplicated": deduplicated,
        "usableSavedEvents": len(events),
        "rejectedEvents": len(rejected),
        "pendingEvents": len(pending),
        "deduplicatedEvents": len(deduplicated),
        "verifiedProspectiveEvents": 0,
        "requiredMinimumVerifiedEvents": min_verified,
        "minimumVerifiedEvents": min_verified,
        "coverageSufficient": False,
        "partialReasons": [],
        "metrics": None,
        "checks": None,
        "checksPass": False,
        "metricsSha256": None,
        "summaryPayloadSha256": None,
        "binding": None,
        "canonicalSummaryBinding": None,
        "verifiedFull": False,
        "verdict": "pending",
    }
    if not events:
        reasons = [reason for item in rejected
                   for reason in (item.get("reasons") or [])]
        if not reasons and resolution.get("sourceRowHashVerification", {}).get(
                "blockers"):
            reasons = list(resolution["sourceRowHashVerification"]["blockers"])
        if events_provided == 0:
            status = "pending_no_saved_weekly_lock_in_decisions"
            reason_text = (
                "no canonical weekly Lock-In decisions supplied; historical "
                "threshold proxies are never substituted")
        else:
            status = "pending_no_usable_saved_weekly_lock_in_events"
            reason_text = (
                "no canonical weekly Lock-In reference event resolved "
                "against verified decisions/forecasts/grades")
        partial_reasons = ["no_canonical_events"]
        if rejected:
            partial_reasons.append("rejected_events_present")
        if pending:
            partial_reasons.append("pending_events_present")
        if deduplicated:
            partial_reasons.append("deduplicated_events_present")
        if len(rejected) + len(events) + len(deduplicated) != events_provided:
            partial_reasons.append("usable_event_count_mismatch")
        if events_provided == 0:
            partial_reasons.append("missing_evidence")
        return {
            **base,
            "status": status,
            "reason": reason_text,
            "realEvidenceBlocker": (
                reasons[0] if reasons else "no_canonical_weekly_events"),
            "partial": True,
            "pending": True,
            "evaluated": False,
            "passed": None,
            "verdict": "pending",
            "partialReasons": partial_reasons,
            "partialGateStatus": {
                "partial": True,
                "status": "no_usable_verified_events",
                "usableEvents": 0,
                "verifiedProspectiveEvents": 0,
                "requiredMinimumVerifiedEvents": min_verified,
                "rejectedEvents": len(rejected),
                "pendingEvents": len(pending),
                "deduplicatedEvents": len(deduplicated),
                "partialChecksPass": False,
                "fullRequiredEvidencePass": False,
                "activationAllowedWhilePartial": False,
            },
        }
    records = []
    for event in events:
        binding = event.get("canonicalBinding") or {}
        grade_binding = binding.get("grade") or {}
        baseline_binding = binding.get("baselineForecast") or {}
        candidate_binding = binding.get("candidateForecast") or {}
        baseline_probability = float(baseline_binding.get("probability"))
        candidate_probability = float(candidate_binding.get("probability"))
        actual_best = float(grade_binding.get("realizedBestFpts"))
        threshold = float(event.get("scoreToBeat"))
        beat = 1.0 if actual_best > threshold else 0.0
        records.append({
            "decisionId": event.get("decisionId"),
            "referenceId": event.get("referenceId"),
            "week": event.get("week"),
            "season": event.get("season"),
            "savedEligibleGameIds": list(
                event.get("savedEligibleGameIds") or []),
            "gradedGameIds": list(event.get("gradedGameIds") or []),
            "scoreToBeat": threshold,
            "savedProbability": candidate_probability,
            "baselineSavedProbability": baseline_probability,
            "actualWeeklyBest": actual_best,
            "beaten": beat,
            "brier": (candidate_probability - beat) ** 2,
            "baselineBrier": (baseline_probability - beat) ** 2,
            "pathModelVersion": event.get("pathModelVersion"),
            "periodVerified": True,
            "finalVerified": True,
            "verifiedProspectiveEvidence": bool(
                evidence_is_real and resolution.get("realEvidenceBound")
                and event.get("verificationStatus")
                == "independently_verified"),
            "canonicalBindingSha256": sha256_canonical({
                "decisionId": event.get("decisionId"),
                "evidenceRevisionId": binding.get("evidenceRevisionId"),
                "evidenceRowSha256": binding.get("evidenceRowSha256"),
                "baselineSnapshotSha256": baseline_binding.get(
                    "snapshotSha256"),
                "candidateArtifactSha256": candidate_binding.get(
                    "artifactSha256"),
                "candidateDrawsSha256": candidate_binding.get("drawsSha256"),
                "gradePayloadSha256": grade_binding.get("payloadSha256"),
            }),
            "probabilityDerivation": {
                "baseline": copy.deepcopy(baseline_binding.get("derivation")),
                "candidate": copy.deepcopy(
                    candidate_binding.get("derivation")),
            },
        })
    mean_brier = float(sum(item["brier"] for item in records) / len(records))
    mean_probability = float(
        sum(item["savedProbability"] for item in records) / len(records))
    observed_rate = float(
        sum(item["beaten"] for item in records) / len(records))
    calibration_error = abs(mean_probability - observed_rate)
    baseline_mean_brier = float(
        sum(item["baselineBrier"] for item in records) / len(records))
    baseline_calibration_error = abs(float(
        sum(item["baselineSavedProbability"] for item in records)
        / len(records)) - observed_rate)
    brier_deterioration = mean_brier - baseline_mean_brier
    calibration_deterioration = (
        calibration_error - baseline_calibration_error)
    checks = {
        "savedWeeklyLockInBrierDeterioration": {
            "pass": brier_deterioration <= max_brier,
            "observedDeterioration": brier_deterioration,
            "maxDeterioration": max_brier,
            "baselineAvailable": True,
        },
        "savedWeeklyLockInMeanCalibrationErrorDeterioration": {
            "pass": calibration_deterioration <= max_cal,
            "observedDeterioration": calibration_deterioration,
            "maxDeterioration": max_cal,
            "baselineAvailable": True,
        },
    }
    checks_pass = all(check["pass"] for check in checks.values())
    verified_records = sum(
        1 for event in events
        if event.get("verificationStatus") == "independently_verified")
    coverage_sufficient = bool(len(records) >= min_verified)
    partial_reasons = []
    if rejected:
        partial_reasons.append("rejected_events_present")
    if pending:
        partial_reasons.append("pending_events_present")
    if deduplicated:
        partial_reasons.append("deduplicated_events_present")
    if len(records) != events_provided:
        partial_reasons.append("usable_event_count_mismatch")
    if evidence_is_real and not resolution.get("realEvidenceBound"):
        partial_reasons.append("real_evidence_not_bound")
    if not coverage_sufficient:
        partial_reasons.append("below_minimum_verified_events")
    if (evidence_is_real and resolution.get("realEvidenceBound")
            and verified_records != len(records)):
        partial_reasons.append("verified_event_count_mismatch")
    partial = bool(partial_reasons)
    verified_full = bool(
        evidence_is_real and resolution.get("realEvidenceBound")
        and not partial and len(records) >= min_verified
        and verified_records == len(records) and checks_pass)
    arithmetic_passed = bool(checks_pass and not partial)
    if evidence_is_real:
        passed = verified_full
    else:
        # Diagnostic/fixture arithmetic reports its metric outcome, but never
        # real eligibility, full evidence pass or activation.
        passed = arithmetic_passed
    status = (
        "evaluated_passed" if passed and not partial else
        ("evaluated_passed_diagnostic_only"
         if passed and not evidence_is_real else
         ("partial_insufficient_or_unverified_events" if partial else
          "evaluated_failed")))
    verdict = (
        "passed" if passed else ("pending" if partial else "failed"))
    weeks = sorted({(item["season"], str(item["week"])) for item in records})
    metrics = {
        "meanSavedProbability": mean_probability,
        "observedStrictBeatRate": observed_rate,
        "meanBrier": mean_brier,
        "meanCalibrationError": calibration_error,
        "baselineMeanBrier": baseline_mean_brier,
        "baselineMeanCalibrationError": baseline_calibration_error,
        "brierDeterioration": brier_deterioration,
        "calibrationErrorDeterioration": calibration_deterioration,
    }
    evaluation_payload_sha = sha256_canonical({
        "metrics": metrics,
        "checks": checks,
        "canonicalEventSetSha256": canonical_event_set_sha,
        "records": [
            {
                "decisionId": item["decisionId"],
                "canonicalBindingSha256": item["canonicalBindingSha256"],
                "savedProbability": item["savedProbability"],
                "baselineSavedProbability": item[
                    "baselineSavedProbability"],
                "actualWeeklyBest": item["actualWeeklyBest"],
                "beaten": item["beaten"],
            }
            for item in records
        ],
        "evaluationVersion": WEEKLY_EVALUATION_VERSION,
        "gatePolicyVersion": gate_policy_version,
        "gateCriteriaSha256": gate_criteria_sha,
    })
    binding = {
        "bindingVersion": WEEKLY_SUMMARY_BINDING_VERSION,
        "contractVersion": WEEKLY_GATE_CONTRACT_VERSION,
        "resolverVersion": WEEKLY_RESOLVER_VERSION,
        "evaluationVersion": WEEKLY_EVALUATION_VERSION,
        "pipelineVersion": a10b.A10B_PIPELINE_VERSION,
        "gatePolicyVersion": gate_policy_version,
        "gateCriteriaSha256": gate_criteria_sha,
        "manifestVersion": resolution.get("manifestVersion"),
        "manifestSha256": resolution.get("manifestSource", {}).get(
            "manifestSha256"),
        "manifestCanonicalSha256": resolution.get("manifestCanonicalSha256"),
        "manifestPath": resolution.get("manifestSource", {}).get(
            "manifestPath"),
        "baseDir": resolution.get("manifestSource", {}).get("baseDir"),
        "sourceStoreSha256": (resolution.get("sourceStore") or {}).get(
            "sha256"),
        "sourceStorePath": (resolution.get("sourceStore") or {}).get("path"),
        "sourceRowHashes": copy.deepcopy(resolution.get("sourceRowHashes")),
        "candidateId": (resolution.get("candidate") or {}).get("candidateId"),
        "candidateVersion": (resolution.get("candidate") or {}).get(
            "candidateVersion"),
        "candidateArtifactSha256": (resolution.get("candidate") or {}).get(
            "artifactSha256"),
        "canonicalEventSetSha256": canonical_event_set_sha,
        "eventCount": len(records),
        "usableEventCount": len(records),
        "eventsProvided": resolution.get("eventsProvided"),
        "rejectedEventCount": len(rejected),
        "deduplicatedEventCount": len(deduplicated),
        "decisionIds": [item["decisionId"] for item in records],
        "evidenceRevisionIds": sorted({
            event["canonicalBinding"]["evidenceRevisionId"]
            for event in events}),
        "evidenceIds": sorted({
            evidence_id
            for event in events
            for evidence_id in (
                event["canonicalBinding"].get("evidenceRecordIds") or [])}),
        "sourceRecordIds": sorted({
            event["canonicalBinding"].get("sourceRecordId")
            for event in events
            if event["canonicalBinding"].get("sourceRecordId")}),
        "gradeResultIdentities": sorted({
            event["canonicalBinding"]["grade"].get("resultIdentity")
            for event in events
            if event["canonicalBinding"]["grade"].get("resultIdentity")}),
        "metricsSha256": evaluation_payload_sha,
        "summaryPayloadSha256": sha256_canonical({
            "status": status,
            "passed": bool(passed),
            "partial": partial,
            "metrics": metrics,
            "checks": checks,
            "canonicalEventSetSha256": canonical_event_set_sha,
            "evaluationVersion": WEEKLY_EVALUATION_VERSION,
        }),
        "realEvidenceBound": bool(resolution.get("realEvidenceBound")),
        "authoritativeEligible": bool(resolution.get("authoritativeEligible")),
        "diagnosticOnly": not evidence_is_real,
        "resolvedBy": "weekly_gate.resolve_reference_manifest",
        "referenceManifest": copy.deepcopy(
            resolution.get("referenceManifest")),
    }
    partial_gate_status = {
        "partial": partial,
        "status": status,
        "usableEvents": len(records),
        "verifiedProspectiveEvents": verified_records,
        "requiredMinimumVerifiedEvents": min_verified,
        "rejectedEvents": len(rejected),
        "pendingEvents": len(pending),
        "dependenceEvents": 0,
        "partialChecksPass": bool(checks_pass),
        "fullRequiredEvidencePass": bool(verified_full),
        "activationAllowedWhilePartial": False,
    }
    return {
        **base,
        "status": status,
        "evaluated": True,
        "pending": False,
        "partial": partial,
        "partialReasons": partial_reasons,
        "coverageSufficient": coverage_sufficient,
        "passed": bool(passed),
        "gatePass": bool(passed),
        "fullEvidencePass": bool(verified_full),
        "verifiedFull": bool(verified_full),
        "verifiedProspectiveEvidence": bool(
            evidence_is_real and verified_full),
        "verificationRequired": bool(require_verified),
        "verifiedProspectiveEvents": verified_records,
        "usableSavedEvents": len(records),
        "rejectedEvents": len(rejected),
        "pendingEvents": len(pending),
        "deduplicatedEvents": len(deduplicated),
        "distinctPeriods": len(weeks),
        "periods": [{"season": season, "week": week}
                    for season, week in weeks],
        "pathModelVersion": "independent_default",
        "independenceDefault": True,
        "dependenceVariant": {
            "events": [], "reopenWeeklyGate": False,
            "independentDefaultPreserved": True,
        },
        "metrics": metrics,
        "checks": checks,
        "checksPass": bool(checks_pass),
        "partialGateStatus": partial_gate_status,
        "binding": binding,
        "canonicalSummaryBinding": copy.deepcopy(binding),
        "metricsSha256": evaluation_payload_sha,
        "summaryPayloadSha256": binding["summaryPayloadSha256"],
        "verdict": verdict,
        "note": (
            "Canonical weekly Lock-In references were resolved against a "
            "read-only frozen source store and immutable candidate forecast "
            "export. Real full-evidence pass requires current C03 independent "
            "evidence verification, C05 cutoff-visible decision state, C09 "
            "completion/grade resolution and candidate/baseline forecast "
            "identity/scoring/game-set agreement; fixture or diagnostic "
            "arithmetic never grants real eligibility."),
    }


def evaluate_reference_manifest(manifest_or_path, *, evidence_kind=None,
                                base_dir=None, validation_mode="production",
                                source_verifier=None,
                                max_brier_deterioration=None,
                                max_calibration_deterioration=None,
                                require_verified_prospective=None):
    """Resolve + score a canonical reference manifest.

    Returns a result shaped for ``ml_ensemble_a10b`` weekly gate consumers,
    with explicit canonical summary binding.  Non-real resolutions exercise
    structural arithmetic but always report ``fullEvidencePass=False`` and
    ``realEvidenceBound=False``.
    """
    try:
        resolution = resolve_reference_manifest(
            manifest_or_path, base_dir=base_dir,
            validation_mode=validation_mode, source_verifier=source_verifier,
            evidence_kind=evidence_kind)
    except WeeklyGateResolutionError as error:
        if error.code == CONFLICT_CODE:
            raise
        return {
            "status": "rejected_invalid_weekly_lockin_reference_manifest",
            "evaluationVersion": WEEKLY_EVALUATION_VERSION,
            "weeklyGateEvaluationVersion": WEEKLY_EVALUATION_VERSION,
            "contractVersion": WEEKLY_GATE_CONTRACT_VERSION,
            "evidenceKind": str(evidence_kind or "unspecified"),
            "diagnosticOnly": True,
            "authoritativeEligible": False,
            "realEvidenceBound": False,
            "activationAllowed": False,
            "defaultModelUnchanged": True,
            "evaluated": False,
            "pending": True,
            "partial": True,
            "passed": None,
            "fullEvidencePass": False,
            "verifiedProspectiveEvidence": False,
            "usableSavedEvents": 0,
            "eventsProvided": 0,
            "rejected": [{
                "index": None, "decisionId": None,
                "referenceId": "manifest",
                "reasons": [error.code],
                "detail": str(error),
            }],
            "pendingReasons": [],
            "evidenceDisposition": disposition_summary(
                _fallback_inspect_evidence(
                    {}, requested_evidence_kind=evidence_kind,
                    context="weekly Lock-In reference manifest")),
            "realEvidenceBlocker": error.code,
            "reason": str(error),
            "rawPredictiveDrawsRetained": False,
            "independenceDefault": True,
            "strictRule": "actualWeeklyBest > scoreToBeat (ties do not beat)",
            "savedProbabilitySource": "verified_exact_forecast_distribution",
        }
    from . import ml_ensemble_a10b as a10b
    from . import ml_ensemble as me
    criteria = _frozen_criteria_for_gate()
    frozen_tolerances = criteria["secondaryTolerances"]
    evidence_is_real = (
        resolution.get("resolutionEvidenceKind") == "real"
        and not resolution.get("diagnosticOnly"))
    if evidence_is_real:
        if max_brier_deterioration is not None and float(
                max_brier_deterioration) != float(
                    frozen_tolerances["maxLockInOddsBrierDeterioration"]):
            raise ValueError(
                "real weekly Lock-In gate requires frozen Brier deterioration "
                f"tolerance {frozen_tolerances['maxLockInOddsBrierDeterioration']} "
                "(cannot weaken via caller params)")
        if max_calibration_deterioration is not None and float(
                max_calibration_deterioration) != float(
                    frozen_tolerances[
                        "maxLockInOddsMeanCalibrationErrorDeterioration"]):
            raise ValueError(
                "real weekly Lock-In gate requires frozen calibration error "
                "tolerance "
                f"{frozen_tolerances['maxLockInOddsMeanCalibrationErrorDeterioration']} "
                "(cannot weaken via caller params)")
    require_verified = (
        evidence_is_real if require_verified_prospective is None
        else bool(require_verified_prospective))
    if evidence_is_real and not require_verified:
        raise ValueError(
            "real evidence requires independently verified prospective saved "
            "weekly Lock-In events; verification cannot be disabled")
    derivation = _derive_weekly_gate_evaluation(
        resolution, evidence_kind=evidence_kind,
        require_verified_prospective=require_verified,
        max_brier_deterioration=max_brier_deterioration,
        max_calibration_deterioration=max_calibration_deterioration,
        criteria=criteria)
    base = {
        "evaluationVersion": a10b.A10B_PIPELINE_VERSION,
        "weeklyGateEvaluationVersion": WEEKLY_EVALUATION_VERSION,
        "contractVersion": WEEKLY_GATE_CONTRACT_VERSION,
        "resolverVersion": WEEKLY_RESOLVER_VERSION,
        "gatePolicyVersion": me.GATE_POLICY_VERSION,
        "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
        "evidenceKind": derivation["evidenceKind"],
        "diagnosticOnly": derivation["diagnosticOnly"],
        "authoritativeEligible": derivation["authoritativeEligible"],
        "realEvidenceBound": derivation["realEvidenceBound"],
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "verificationRequired": bool(require_verified),
        "partial": True,
        "fullEvidencePass": False,
        "verifiedProspectiveEvidence": False,
        "passed": None,
        "evaluated": False,
        "pending": True,
        "rawPredictiveDrawsRetained": False,
        "independenceDefault": True,
        "strictRule": "actualWeeklyBest > scoreToBeat (ties do not beat)",
        "savedProbabilitySource": "verified_exact_forecast_distribution",
        "evidenceDisposition": copy.deepcopy(
            derivation["evidenceDisposition"]),
        "sourceStore": copy.deepcopy(derivation["sourceStore"]),
        "candidate": copy.deepcopy(derivation["candidate"]),
        "canonicalEventSetSha256": derivation["canonicalEventSetSha256"],
        "sourceRowHashes": copy.deepcopy(derivation["sourceRowHashes"]),
        "bindingSummary": copy.deepcopy(derivation["bindingSummary"]),
        "eventsProvided": derivation["eventsProvided"],
        "rejected": copy.deepcopy(derivation["rejected"]),
        "pendingReasons": copy.deepcopy(derivation["pendingReasons"]),
        "deduplicated": copy.deepcopy(derivation["deduplicated"]),
        "usableSavedEvents": derivation["usableSavedEvents"],
    }
    if not derivation["evaluated"]:
        return {
            **base,
            "status": derivation["status"],
            "reason": derivation["reason"],
            "realEvidenceBlocker": derivation["realEvidenceBlocker"],
            "rejected": derivation["rejected"],
            "partialReasons": list(derivation["partialReasons"]),
            "partialGateStatus": copy.deepcopy(
                derivation["partialGateStatus"]),
        }
    result = {
        **base,
        "status": derivation["status"],
        "evaluated": True,
        "pending": False,
        "partial": derivation["partial"],
        "passed": bool(derivation["passed"]),
        "fullEvidencePass": derivation["fullEvidencePass"],
        "verifiedProspectiveEvidence": derivation[
            "verifiedProspectiveEvidence"],
        "verificationRequired": bool(require_verified),
        "verifiedProspectiveEvents": derivation[
            "verifiedProspectiveEvents"],
        "usableSavedEvents": derivation["usableSavedEvents"],
        "rejectedEvents": derivation["rejectedEvents"],
        "pendingEvents": derivation["pendingEvents"],
        "deduplicatedEvents": derivation["deduplicatedEvents"],
        "distinctPeriods": derivation["distinctPeriods"],
        "periods": derivation["periods"],
        "pathModelVersion": "independent_default",
        "independenceDefault": True,
        "dependenceVariant": derivation["dependenceVariant"],
        "metrics": derivation["metrics"],
        "checks": derivation["checks"],
        "gatePass": bool(derivation["passed"]),
        "partialReasons": list(derivation["partialReasons"]),
        "partialGateStatus": copy.deepcopy(derivation["partialGateStatus"]),
        "binding": derivation["binding"],
        "canonicalSummaryBinding": copy.deepcopy(derivation["binding"]),
        "verdict": derivation["verdict"],
        "note": derivation["note"],
    }
    return result


def _invalid_weekly_summary(message, *, classification="invalid_binding",
                            reason=None, details=None):
    payload = {"classification": str(classification)}
    if reason is not None:
        payload["reason"] = str(reason)
    if isinstance(details, dict):
        payload.update(copy.deepcopy(details))
    raise WeeklyGateResolutionError(
        message, code="WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY",
        details=payload)


def _json_values_close(left, right, tolerance=1e-9):
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= tolerance
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return False
        return all(_json_values_close(left[key], right[key], tolerance)
                   for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return False
        return all(_json_values_close(a, b, tolerance)
                   for a, b in zip(left, right))
    return left == right


def _compare_weekly_summary_metrics(claimed, expected):
    if not isinstance(claimed, dict):
        _invalid_weekly_summary(
            "weekly gate summary metrics are missing or malformed",
            classification="invalid_binding", reason="metrics_malformed")
    if set(claimed) != set(expected):
        _invalid_weekly_summary(
            "weekly gate summary metric set disagrees with fresh canonical "
            "derivation",
            classification="invalid_binding", reason="metric_keys_mismatch",
            details={
                "missing": sorted(set(expected) - set(claimed))[:8],
                "extra": sorted(set(claimed) - set(expected))[:8],
            })
    for key, expected_value in expected.items():
        raw_value = claimed.get(key)
        actual_value = _finite(raw_value)
        expected_number = _finite(expected_value)
        if actual_value is None:
            _invalid_weekly_summary(
                f"weekly gate summary metric {key!r} missing/non-finite",
                classification="invalid_binding",
                reason="metric_missing_or_nonfinite",
                details={"metric": key})
        if expected_number is None or abs(
                float(actual_value) - float(expected_number)) > 1e-9:
            _invalid_weekly_summary(
                f"weekly gate summary metric {key!r} disagrees with fresh "
                "canonical resolution",
                classification="invalid_binding", reason="metric_mismatch",
                details={"metric": key})


def _compare_weekly_summary_checks(claimed, expected):
    if not isinstance(claimed, dict):
        _invalid_weekly_summary(
            "weekly gate summary checks are missing or malformed",
            classification="invalid_binding", reason="checks_malformed")
    if set(claimed) != set(expected):
        _invalid_weekly_summary(
            "weekly gate summary check set disagrees with fresh canonical "
            "derivation",
            classification="invalid_binding", reason="check_keys_mismatch")
    for name, expected_check in expected.items():
        actual_check = claimed.get(name)
        if not isinstance(actual_check, dict) or \
                set(actual_check) != set(expected_check):
            _invalid_weekly_summary(
                f"weekly gate summary check {name!r} shape disagrees with "
                "fresh canonical derivation",
                classification="invalid_binding",
                reason="check_shape_mismatch", details={"check": name})
        if actual_check.get("pass") is not expected_check["pass"]:
            _invalid_weekly_summary(
                f"weekly gate summary check {name!r} pass verdict disagrees "
                "with frozen canonical derivation",
                classification="invalid_binding",
                reason="check_pass_mismatch", details={"check": name})
        if actual_check.get("baselineAvailable") is not \
                expected_check["baselineAvailable"]:
            _invalid_weekly_summary(
                f"weekly gate summary check {name!r} baseline availability "
                "disagrees with fresh canonical derivation",
                classification="invalid_binding",
                reason="check_baseline_mismatch", details={"check": name})
        for number_key in ("observedDeterioration", "maxDeterioration"):
            actual_value = _finite(actual_check.get(number_key))
            expected_value = _finite(expected_check.get(number_key))
            if actual_value is None or expected_value is None or abs(
                    float(actual_value) - float(expected_value)) > 1e-9:
                _invalid_weekly_summary(
                    f"weekly gate summary check {name!r} {number_key} "
                    "disagrees with frozen canonical derivation",
                    classification="invalid_binding",
                    reason="check_value_mismatch",
                    details={"check": name, "field": number_key})


def _claim_mismatch_classification(summary, derivation):
    claims_pass = bool(
        summary.get("passed") is True
        or summary.get("gatePass") is True
        or summary.get("fullEvidencePass") is True
        or summary.get("verifiedProspectiveEvidence") is True)
    derived_pass = bool(
        derivation.get("verifiedFull")
        or derivation.get("fullEvidencePass"))
    if claims_pass and derivation.get("verdict") == "pending":
        return "pending_coverage", "claimed_pass_on_pending_coverage"
    if claims_pass and not derived_pass:
        return "forged_claim", "claimed_pass_against_failed_verdict"
    if claims_pass and not derivation.get("fullEvidencePass"):
        return "forged_claim", "claimed_pass_without_full_evidence"
    return "invalid_binding", None


def validate_weekly_gate_summary(summary, *, evidence_kind=None,
                                 require_real_pass=False, base_dir=None):
    """Validate a weekly gate summary binding; reject forged real pass claims.

    Any summary carrying a real canonical binding is re-resolved from its
    immutable reference manifest + frozen read-only source store and compared
    with the one canonical derivation shared with the producer.  Re-hashed
    caller mappings cannot authenticate rows because resolution replays
    against the actual source store and candidate export.  Valid failed or
    pending summaries stay readable as failed/pending and never grant a pass.
    """
    if summary is None:
        return {"valid": True, "bindingPresent": False, "realFullPass": False}
    if not isinstance(summary, dict):
        raise WeeklyGateResolutionError(
            "weekly Lock-In summary must be a mapping",
            code="WEEKLY_GATE_SUMMARY_INVALID")
    summary_kind_raw = summary.get("evidenceKind")
    evidence_kind_label = (
        summary_kind_raw if summary_kind_raw not in (None, "")
        else evidence_kind)
    summary_real_kind = _is_real_evidence_kind(evidence_kind_label)
    claims_full = bool(
        summary.get("fullEvidencePass") is True
        or summary.get("verifiedProspectiveEvidence") is True
        or ((summary.get("passed") is True
             or summary.get("gatePass") is True)
            and summary_real_kind))
    binding_candidates = []
    if isinstance(summary.get("binding"), dict):
        binding_candidates.append(summary["binding"])
    if isinstance(summary.get("canonicalSummaryBinding"), dict):
        binding_candidates.append(summary["canonicalSummaryBinding"])
    raw_binding = (
        summary.get("binding") if summary.get("binding") is not None
        else summary.get("canonicalSummaryBinding"))
    binding = binding_candidates[0] if binding_candidates else raw_binding
    binding_is_dict = isinstance(binding, dict)
    binding_claims_real = bool(
        binding_is_dict
        and (binding.get("diagnosticOnly") is False
             or binding.get("realEvidenceBound") is True
             or binding.get("authoritativeEligible") is True))
    deep_verify = bool(
        claims_full or binding_claims_real
        or (summary_real_kind and binding_is_dict))
    if not deep_verify:
        if binding_is_dict and summary_real_kind and \
                binding.get("diagnosticOnly") is True:
            _invalid_weekly_summary(
                "weekly gate summary claims real evidence with a "
                "diagnostic-only binding",
                classification="invalid_binding",
                reason="real_label_diagnostic_binding")
        pending_coverage = bool(
            summary.get("pending") is True
            or summary.get("partial") is True)
        result = {
            "valid": True,
            "bindingPresent": bool(
                summary.get("binding")
                or summary.get("canonicalSummaryBinding")),
            "realFullPass": False,
            "diagnosticOnly": not summary_real_kind,
            "pendingCoverage": pending_coverage,
            "status": summary.get("status"),
        }
        if summary.get("passed") is True:
            result["verdict"] = "diagnostic_only"
        elif pending_coverage:
            result["verdict"] = "pending"
        elif summary.get("passed") is False:
            result["verdict"] = "failed"
        else:
            result["verdict"] = "pending"
        return result
    if not binding_is_dict:
        _invalid_weekly_summary(
            "weekly gate summary claims a full pass without canonical summary "
            "binding",
            classification="forged_claim", reason="missing_binding")
    if len(binding_candidates) == 2 and sha256_canonical(
            binding_candidates[0]) != sha256_canonical(binding_candidates[1]):
        _invalid_weekly_summary(
            "weekly gate summary binding and canonicalSummaryBinding disagree",
            classification="invalid_binding", reason="binding_copy_mismatch")
    required = (
        "bindingVersion", "contractVersion", "resolverVersion",
        "evaluationVersion", "pipelineVersion", "gatePolicyVersion",
        "gateCriteriaSha256", "manifestSha256", "sourceStoreSha256",
        "canonicalEventSetSha256", "metricsSha256", "summaryPayloadSha256",
        "eventCount", "decisionIds", "evidenceRevisionIds", "resolvedBy",
    )
    missing = [key for key in required if binding.get(key) in (None, "")]
    if missing:
        _invalid_weekly_summary(
            f"weekly gate summary binding missing required fields: {missing}",
            classification="invalid_binding", reason="missing_binding_fields",
            details={"missing": missing})
    from . import ml_ensemble as me
    from . import ml_ensemble_a10b as a10b
    version_expectations = (
        ("bindingVersion", WEEKLY_SUMMARY_BINDING_VERSION),
        ("contractVersion", WEEKLY_GATE_CONTRACT_VERSION),
        ("resolverVersion", WEEKLY_RESOLVER_VERSION),
        ("evaluationVersion", WEEKLY_EVALUATION_VERSION),
        ("pipelineVersion", a10b.A10B_PIPELINE_VERSION),
        ("gatePolicyVersion", me.GATE_POLICY_VERSION),
        ("gateCriteriaSha256", me.FROZEN_GATE_CRITERIA_SHA256),
    )
    for key, expected_value in version_expectations:
        if binding.get(key) != expected_value:
            _invalid_weekly_summary(
                f"weekly gate summary binding {key} is unsupported or stale",
                classification="invalid_binding",
                reason=f"binding_{key}_mismatch",
                details={"field": key})
    if binding.get("resolvedBy") != "weekly_gate.resolve_reference_manifest":
        _invalid_weekly_summary(
            "weekly gate summary was not produced by the canonical resolver",
            classification="invalid_binding", reason="resolved_by_mismatch")
    manifest = binding.get("referenceManifest")
    if not isinstance(manifest, dict):
        manifest_path = binding.get("manifestPath")
        if manifest_path in (None, "") or not Path(manifest_path).is_file():
            _invalid_weekly_summary(
                "weekly gate summary lacks the immutable reference manifest "
                "needed to re-resolve a real full pass",
                classification="invalid_binding", reason="manifest_missing")
        manifest = manifest_path
    expected_manifest_sha = (
        binding.get("manifestCanonicalSha256")
        or binding.get("manifestSha256"))
    if isinstance(manifest, dict):
        actual_manifest_sha = sha256_canonical(manifest)
        if str(expected_manifest_sha) != actual_manifest_sha:
            _invalid_weekly_summary(
                "weekly gate summary manifest digest disagrees with the "
                "embedded reference manifest",
                classification="invalid_binding",
                reason="manifest_digest_mismatch")
        claimed_manifest_sha = str(binding.get("manifestSha256") or "")
        manifest_path = binding.get("manifestPath")
        if manifest_path in (None, ""):
            if claimed_manifest_sha != actual_manifest_sha:
                _invalid_weekly_summary(
                    "weekly gate summary manifest SHA-256 disagrees with the "
                    "canonical embedded manifest",
                    classification="invalid_binding",
                    reason="manifest_sha_mismatch")
        else:
            manifest_file = Path(str(manifest_path))
            if manifest_file.is_file():
                file_sha = sha256_file(manifest_file)
                if claimed_manifest_sha != file_sha:
                    _invalid_weekly_summary(
                        "weekly gate summary manifest file is stale or its "
                        "digest disagrees with the binding",
                        classification="invalid_binding",
                        reason="manifest_file_stale")
            elif not _is_hex64(claimed_manifest_sha):
                _invalid_weekly_summary(
                    "weekly gate summary manifest SHA-256 is invalid",
                    classification="invalid_binding",
                    reason="manifest_sha_invalid")
    else:
        manifest_file_sha = sha256_file(Path(str(manifest)))
        if str(binding.get("manifestSha256") or "") != manifest_file_sha:
            _invalid_weekly_summary(
                "weekly gate summary manifest file digest disagrees with the "
                "binding",
                classification="invalid_binding",
                reason="manifest_file_stale")
    requested_kind = (
        summary_kind_raw if summary_kind_raw not in (None, "") else (
            evidence_kind if evidence_kind not in (None, "") else "real"))
    try:
        resolution = resolve_reference_manifest(
            manifest, base_dir=base_dir or binding.get("baseDir"),
            validation_mode="production", evidence_kind=requested_kind)
    except WeeklyGateResolutionError as error:
        _invalid_weekly_summary(
            f"weekly gate real pass could not be independently re-resolved: "
            f"{error}",
            classification="invalid_binding", reason="resolution_failed",
            details={"resolutionCode": error.code})
    if resolution.get("resolutionEvidenceKind") != "real" or \
            resolution.get("diagnosticOnly"):
        _invalid_weekly_summary(
            "weekly gate real pass re-resolution did not bind real evidence "
            "(missing C03/C05/C09 verification or frozen source identity)",
            classification="invalid_binding", reason="resolution_not_real")
    if resolution.get("canonicalEventSetSha256") != binding.get(
            "canonicalEventSetSha256"):
        _invalid_weekly_summary(
            "weekly gate summary canonical event set digest disagrees with "
            "fresh resolution",
            classification="invalid_binding",
            reason="canonical_event_set_mismatch")
    if (resolution.get("sourceStore") or {}).get("sha256") != binding.get(
            "sourceStoreSha256"):
        _invalid_weekly_summary(
            "weekly gate summary source store digest disagrees with fresh "
            "resolution",
            classification="invalid_binding",
            reason="source_store_digest_mismatch")
    derivation = _derive_weekly_gate_evaluation(
        resolution, evidence_kind=requested_kind)
    if not derivation.get("evaluated"):
        _invalid_weekly_summary(
            "weekly gate summary binding resolved no usable canonical events",
            classification="pending_coverage", reason="no_canonical_events")
    expected_fields = {
        "evaluationVersion": a10b.A10B_PIPELINE_VERSION,
        "weeklyGateEvaluationVersion": WEEKLY_EVALUATION_VERSION,
        "contractVersion": WEEKLY_GATE_CONTRACT_VERSION,
        "resolverVersion": WEEKLY_RESOLVER_VERSION,
        "gatePolicyVersion": me.GATE_POLICY_VERSION,
        "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
        "evidenceKind": derivation["evidenceKind"],
        "diagnosticOnly": derivation["diagnosticOnly"],
        "authoritativeEligible": derivation["authoritativeEligible"],
        "realEvidenceBound": derivation["realEvidenceBound"],
        "verificationRequired": derivation["verificationRequired"],
        "evaluated": True,
        "pending": False,
        "partial": derivation["partial"],
        "passed": derivation["passed"],
        "gatePass": derivation["passed"],
        "fullEvidencePass": derivation["fullEvidencePass"],
        "verifiedProspectiveEvidence": derivation[
            "verifiedProspectiveEvidence"],
        "status": derivation["status"],
        "usableSavedEvents": derivation["usableSavedEvents"],
        "verifiedProspectiveEvents": derivation[
            "verifiedProspectiveEvents"],
        "rejectedEvents": derivation["rejectedEvents"],
        "pendingEvents": derivation["pendingEvents"],
        "eventsProvided": derivation["eventsProvided"],
        "distinctPeriods": derivation["distinctPeriods"],
        "periods": derivation["periods"],
        "deduplicated": derivation["deduplicated"],
        "partialGateStatus": derivation["partialGateStatus"],
        "sourceStore": derivation["sourceStore"],
        "candidate": derivation["candidate"],
        "sourceRowHashes": derivation["sourceRowHashes"],
        "bindingSummary": derivation["bindingSummary"],
        "canonicalEventSetSha256": derivation["canonicalEventSetSha256"],
        "pathModelVersion": "independent_default",
        "independenceDefault": True,
        "dependenceVariant": derivation["dependenceVariant"],
        "rawPredictiveDrawsRetained": False,
        "defaultModelUnchanged": True,
        "activationAllowed": False,
        "strictRule": "actualWeeklyBest > scoreToBeat (ties do not beat)",
        "savedProbabilitySource": "verified_exact_forecast_distribution",
    }
    for field, expected_value in expected_fields.items():
        if not _json_values_close(summary.get(field), expected_value):
            classification, claim_reason = _claim_mismatch_classification(
                summary, derivation)
            _invalid_weekly_summary(
                f"weekly gate summary {field!r} disagrees with fresh "
                "canonical derivation",
                classification=classification,
                reason=claim_reason or f"summary_{field}_mismatch",
                details={"field": field})
    _compare_weekly_summary_metrics(
        summary.get("metrics"), derivation["metrics"])
    _compare_weekly_summary_checks(
        summary.get("checks"), derivation["checks"])
    expected_binding = derivation.get("binding")
    if not isinstance(expected_binding, dict):
        _invalid_weekly_summary(
            "weekly gate fresh derivation produced no canonical binding",
            classification="invalid_binding", reason="expected_binding_missing")
    expected_keys = set(expected_binding)
    claimed_keys = set(binding)
    if claimed_keys != expected_keys:
        _invalid_weekly_summary(
            "weekly gate summary binding fields disagree with fresh canonical "
            "derivation",
            classification="invalid_binding", reason="binding_keys_mismatch",
            details={
                "missing": sorted(expected_keys - claimed_keys)[:12],
                "extra": sorted(claimed_keys - expected_keys)[:12],
            })
    skip_binding_keys = {"manifestPath", "manifestSha256", "baseDir"}
    for key in sorted(expected_keys - skip_binding_keys):
        if not _json_values_close(binding.get(key), expected_binding[key]):
            classification, claim_reason = _claim_mismatch_classification(
                summary, derivation)
            _invalid_weekly_summary(
                f"weekly gate summary binding field {key!r} disagrees with "
                "fresh canonical derivation",
                classification=classification,
                reason=claim_reason or f"binding_{key}_mismatch",
                details={"field": key})
    return {
        "valid": True,
        "bindingPresent": True,
        "validBinding": True,
        "realFullPass": bool(derivation["verifiedFull"]),
        "verdict": derivation["verdict"],
        "status": derivation["status"],
        "passed": derivation["passed"],
        "partial": derivation["partial"],
        "fullEvidencePass": derivation["fullEvidencePass"],
        "verifiedProspectiveEvidence": derivation[
            "verifiedProspectiveEvidence"],
        "pendingCoverage": derivation["verdict"] == "pending",
        "pendingReasons": list(derivation["partialReasons"]),
        "usableSavedEvents": derivation["usableSavedEvents"],
        "verifiedProspectiveEvents": derivation[
            "verifiedProspectiveEvents"],
        "requiredMinimumVerifiedEvents": derivation[
            "requiredMinimumVerifiedEvents"],
        "rejectedEvents": derivation["rejectedEvents"],
        "pendingEvents": derivation["pendingEvents"],
        "deduplicatedEvents": derivation["deduplicatedEvents"],
        "metrics": copy.deepcopy(derivation["metrics"]),
        "checks": copy.deepcopy(derivation["checks"]),
        "gatePolicyVersion": derivation["gatePolicyVersion"],
        "gateCriteriaSha256": derivation["gateCriteriaSha256"],
        "pipelineVersion": a10b.A10B_PIPELINE_VERSION,
        "weeklyGateEvaluationVersion": WEEKLY_EVALUATION_VERSION,
        "contractVersion": WEEKLY_GATE_CONTRACT_VERSION,
        "resolverVersion": WEEKLY_RESOLVER_VERSION,
        "canonicalEventSetSha256": resolution.get(
            "canonicalEventSetSha256"),
        "manifestCanonicalSha256": resolution.get(
            "manifestCanonicalSha256"),
        "sourceStoreSha256": (resolution.get("sourceStore") or {}).get(
            "sha256"),
        "candidateId": (resolution.get("candidate") or {}).get(
            "candidateId"),
        "candidateVersion": (resolution.get("candidate") or {}).get(
            "candidateVersion"),
        "candidateArtifactSha256": (resolution.get("candidate") or {}).get(
            "artifactSha256"),
        "candidate": copy.deepcopy(derivation["candidate"]),
        "eventCount": derivation["usableSavedEvents"],
        "metricsSha256": derivation["metricsSha256"],
        "summaryPayloadSha256": derivation["summaryPayloadSha256"],
    }


def _evaluate_legacy_events(events, *, evidence_kind="unspecified",
                            validation_mode="production",
                            source_verifier=None, max_brier_deterioration=None,
                            max_calibration_deterioration=None,
                            require_verified_prospective=None):
    """Delegate legacy bare list arithmetic to the a10b evaluator helper."""
    from . import ml_ensemble_a10b as a10b
    return a10b._evaluate_weekly_lock_in_events_legacy(
        events, evidence_kind=evidence_kind,
        validation_mode=validation_mode, source_verifier=source_verifier,
        max_brier_deterioration=max_brier_deterioration,
        max_calibration_deterioration=max_calibration_deterioration,
        require_verified_prospective=require_verified_prospective)


def cli_command(options):
    """CLI entry point for ``ml weekly-lockin-evaluate``."""
    input_path = getattr(options, "input", None)
    if input_path is None:
        raise ValueError("weekly-lockin-evaluate requires --input")
    path = Path(input_path)
    try:
        raw = path.read_text(encoding="utf-8")
        payload = json.loads(raw)
    except OSError as error:
        raise ValueError(f"cannot read weekly Lock-In input: {error}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"weekly Lock-In input is not valid JSON: {error}") from error
    evidence_kind = getattr(options, "evidence_kind", None)
    if isinstance(payload, dict) and isinstance(payload.get("events"), list) \
            and payload.get("manifestVersion") == WEEKLY_REFERENCE_MANIFEST_VERSION:
        result = evaluate_reference_manifest(
            path, evidence_kind=evidence_kind, base_dir=str(path.resolve().parent))
    else:
        # Older bare list / raw event mapping inputs are diagnostic-only.
        events = payload
        if isinstance(payload, dict):
            if "savedWeeklyLockInEvents" in payload:
                events = payload["savedWeeklyLockInEvents"]
            elif "weeklyLockInEvents" in payload:
                events = payload["weeklyLockInEvents"]
            elif "events" in payload:
                events = payload["events"]
        from . import ml_ensemble_a10b as a10b
        result = a10b.evaluate_weekly_lock_in_events(
            events, evidence_kind=evidence_kind or "unspecified",
            base_dir=str(path.resolve().parent))
    output = getattr(options, "output", None)
    if output is not None:
        from . import ml_ensemble
        ml_ensemble.save_json_with_sha256(output, result)
    return result
