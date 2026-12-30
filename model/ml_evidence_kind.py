"""Canonical ML evidence-kind classification and fixture isolation (C02).

This leaf module owns the single shared evidence-kind / marker vocabulary used
by ensemble package intake (A10a), the A10b fitter/calibration/gate pipeline,
the B04 consumed-input fit ledger, candidate/artifact readers and downstream
metadata validation.

Contract summary
----------------
* Explicit synthetic, fixture, contract-fixture and diagnostic-only markers
  always classify an input as fixture/diagnostic evidence.  No caller-supplied
  ``evidence_kind`` can promote such an input to real evidence.
* Missing markers are *not* positive proof of real observations.  Production
  real mode additionally requires an independently resolving frozen source
  identity verifier result and compatible source/manifest provenance.
* ``validation_mode="contract_fixture"`` is an explicit, non-CLI structural
  validation mode used only to exercise the strict real-format schema on
  synthetic contract fixtures.  Every disposition produced in that mode has
  ``authoritativeEligible=False``, ``realEvidenceBound=False``,
  ``syntheticOnly=True``, ``diagnosticOnly=True``, ``structuralValidationOnly=True``
  and ``activationAllowed=False``.  It never grants fixture authority.
* The returned disposition is JSON-safe and carries explicit
  ``evidenceKind``, ``syntheticOnly``/``diagnosticOnly``,
  ``authoritativeEligible``/``realEvidenceBound``, source/manifest identities
  and blocker codes.  Derived artifacts persist the disposition (and any
  fixture marker) so consumers reject old contradictory persisted metadata.

This module has no imports from other project modules, avoiding import cycles
between evidence, pipeline, ledger and downstream consumers.
"""
from __future__ import annotations

import copy
import re

EVIDENCE_KIND_VALIDATOR_VERSION = "ml-evidence-kind-1"
EVIDENCE_DISPOSITION_VERSION = "ml-evidence-disposition-1"

PRODUCTION_VALIDATION_MODE = "production"
CONTRACT_FIXTURE_VALIDATION_MODE = "contract_fixture"
VALIDATION_MODES = (
    PRODUCTION_VALIDATION_MODE,
    CONTRACT_FIXTURE_VALIDATION_MODE,
)

REAL_EVIDENCE_KINDS = ("real", "observed_real", "genuine_real")
SYNTHETIC_EVIDENCE_KINDS = (
    "synthetic_fixture", "synthetic", "synthetic_only",
    "synthetic_fixture_only_not_real_oof", "fixture_mock", "mock_fixture",
    "synthetic_contract_fixture",
)
CONTRACT_FIXTURE_EVIDENCE_KINDS = (
    "contract_fixture", "contract_fixture_only", "fixture_contract",
    "contract_validation_fixture",
)
DIAGNOSTIC_EVIDENCE_KINDS = (
    "diagnostic_fixture", "diagnostic_only", "diagnostic",
    "fixture", "fixture_only", "diagnostic_contract_fixture",
)
FIXTURE_EVIDENCE_KINDS = tuple(dict.fromkeys(
    SYNTHETIC_EVIDENCE_KINDS + CONTRACT_FIXTURE_EVIDENCE_KINDS
    + DIAGNOSTIC_EVIDENCE_KINDS))

# Stable blocker code names shared with C01/C04 and downstream consumers.
CONFLICT_CODE = "synthetic_real_evidence_conflict"
FIXTURE_MARKER_CODE = "explicit_fixture_or_diagnostic_marker"
UNVERIFIED_SOURCE_IDENTITY_CODE = (
    "independently_verified_source_identity_required")
SOURCE_IDENTITY_MISMATCH_CODE = "source_identity_verification_conflict"
SOURCE_IDENTITY_ERROR_CODE = "source_identity_verifier_error"
MISSING_REAL_PROVENANCE_CODE = "missing_real_provenance_binding"
STRUCTURAL_ONLY_CODE = "structural_fixture_validation_only"

# Recognized explicit marker keys (normalized: lowercase alphanumeric).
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
    "fixtureonlynotrealevidence", "testfixture", "contractfixture",
}

# Keys whose positive boolean/string/number values mark fixture/diagnostic
# evidence.  Explicit false booleans ("syntheticOnly": false, ...) do not.
_MARKER_KEYS = (
    _DIAGNOSTIC_MARKER_KEYS | _CONTRACT_MARKER_KEYS
    | _SYNTHETIC_MARKER_KEYS | _FIXTURE_MARKER_KEYS)
# Normalized key fragments always treated as explicit fixture markers.
_MARKER_KEY_FRAGMENTS = ("synthetic", "fixture")

# Explicit real-claim keys (positive values) and explicit non-real booleans.
_REAL_CLAIM_KEYS = {
    "realevidence", "isrealevidence", "realobservations", "realdata",
    "realfit", "realobservationevidence", "observedreal",
    "genuinessreal", "genuinereal",
}
_REAL_FALSE_KEYS = {"realevidence", "isrealevidence", "realobservations"}
_AUTHORITY_CLAIM_KEYS = {
    "authoritativeeligible", "realevidencebound", "activationallowed",
    "authoritativeprospectiveeligible", "verifiedprospectiveevidence",
    "productionequivalent", "isproductioncomparator",
    "isproductionequivalentcomparator", "authoritativeprovenance",
    "independentlyverifiedsource", "frozensourceverified",
}
# Fields whose string values are identity/source labels that may carry a known
# fixture/synthetic source name.  Unrelated free text is never scanned.
_IDENTITY_TEXT_KEYS = {
    "source", "sourcename", "sourcekind", "sourcetype", "sourceid",
    "sourcelabel", "provider", "providerkind", "producername", "producer",
    "producerkind", "builder", "buildername", "generator", "generatorkind",
    "dataset", "datasetsource", "datasource", "revisionsource",
    "fittype", "exportkind", "channel", "componentversion", "modelversion",
    "candidateversion", "bundleversion", "fixtureversion",
    "sourceversion", "version",
}
# Container keys traversed recursively for nested markers/provenance.
_NESTED_KEYS = {
    "provenance", "inputprovenance", "revisionprovenance", "sourceprovenance",
    "evidenceprovenance", "outputprovenance", "fixtureprovenance",
    "sourceversions", "sourceversionsmap", "sourceversionmap",
    "manifest", "manifests", "splitmanifest", "datasetmanifest",
    "casemanifest", "canonicalcasemanifest", "correctedcasemanifest",
    "outcomeattachmentmanifest", "sourcemanifest", "frozenmanifest",
    "backingmanifest", "manifestidentity", "manifestidentities",
    "components", "bundles", "cases", "predictions", "records",
    "rows", "outcomes", "outcome", "outcomeevidence",
    "evidence", "sourceevidence", "evidencepayload", "payload",
    "metadata", "configuration", "producerconfiguration",
    "producer", "options", "flags", "settings", "config",
    "artifact", "artifacts", "fitmanifest", "fitmanifests", "fitledger",
    "fitartifacts", "weights", "calibration", "comparator",
    "baselinereference", "baselineprovider", "releasedprovider",
    "provider", "weeklylockinevents", "savedlockindecisions",
    "events", "records", "sourceobservations", "observations",
    "evidenceextensions", "verification", "disposition",
    "evidenceverificationdisposition", "provenancevalidations",
    "inputprovenancebindings", "caseprovenance",
}
# Data arrays that must not be traversed as evidence metadata.
_DATA_ARRAY_KEYS = {
    "scoredraws", "boxscoredraws", "minutesdraws", "boxfields",
    "features", "featurevector", "weightsvector", "values",
    "draws", "array", "arrays", "memberedits", "membershipentries",
    "caseids", "outcomeids", "trainingoutcomeids",
}
_SOURCE_VERSIONS_KEYS = {
    "sourceversions", "sourceversionsmap", "sourceversionmap",
}
_MANIFEST_KEYS = {
    "splitmanifest", "datasetmanifest", "casemanifest",
    "canonicalcasemanifest", "correctedcasemanifest",
    "outcomeattachmentmanifest", "sourcemanifest", "frozenmanifest",
    "backingmanifest", "manifest", "manifests",
}
_FALSE_TEXT_VALUES = {
    "", "false", "0", "no", "none", "null", "nil", "n/a", "na",
    "off", "not_applicable", "not-applicable", "disabled",
}
_NEGATION_TOKENS = {"non", "not", "no", "without", "never", "free"}
_FIXTURE_SHORT_TOKENS = {"synthetic", "fixture", "fixtures", "mock", "mocks", "stub", "stubs"}
_MAX_SCAN_NODES = 250000


def _norm_key(key):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key))
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def normalize_evidence_kind(value):
    """Normalize an evidence-kind label to a canonical short token."""
    text = str(value or "").strip().casefold()
    if not text:
        return "unspecified"
    compact = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if compact in REAL_EVIDENCE_KINDS or "real" in compact.split("_"):
        if not any(token in compact for token in ("not_real", "non_real", "unreal")):
            return "real"
    if any(token in compact for token in (
            "contract_fixture", "fixture_contract", "contract_validation")):
        return "contract_fixture"
    if "fixture" in compact or "synthetic" in compact or "mock" in compact:
        if "diagnostic" in compact:
            return "diagnostic_fixture"
        if "contract" in compact:
            return "contract_fixture"
        return "synthetic_fixture"
    if "diagnostic" in compact:
        return "diagnostic_fixture"
    return compact


def is_real_evidence_kind(value):
    return normalize_evidence_kind(value) == "real"


def is_fixture_evidence_kind(value):
    normalized = normalize_evidence_kind(value)
    return normalized in (
        "contract_fixture", "synthetic_fixture", "diagnostic_fixture",
        "fixture_mock", "synthetic", "fixture", "diagnostic_only",
        "synthetic_fixture_only_not_real_oof",
    ) or normalized in FIXTURE_EVIDENCE_KINDS


def _identity_tokens(text):
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(text))
    return [token for token in re.split(r"[^a-zA-Z0-9]+", spaced.casefold())
            if token]


def _has_fixture_token(text):
    tokens = _identity_tokens(text)
    for index, token in enumerate(tokens):
        if token in _FIXTURE_SHORT_TOKENS:
            previous = tokens[index - 1] if index > 0 else ""
            if previous in _NEGATION_TOKENS:
                continue
            return True
    return False


def _positive_marker_value(key, value):
    """Return True when a marker key carries an explicit positive marker."""
    normalized = _norm_key(key)
    if normalized in _REAL_FALSE_KEYS:
        return value is False
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().casefold() not in _FALSE_TEXT_VALUES
    if isinstance(value, dict):
        if not value:
            return False
        # Ignore marker containers whose only content is explicit false.
        return any(_positive_marker_value(k, v) for k, v in value.items()) \
            or any(not isinstance(v, (bool, str, int, float, type(None)))
                   and bool(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_positive_marker_value(key, item) for item in value)
    return bool(value)


def _marker_category(key):
    normalized = _norm_key(key)
    if normalized in _CONTRACT_MARKER_KEYS or (
            "contract" in normalized and "fixture" in normalized):
        return "contract_fixture"
    if normalized in _DIAGNOSTIC_MARKER_KEYS or (
            "diagnostic" in normalized and (
                "fixture" in normalized or normalized.endswith("only"))):
        return "diagnostic_fixture"
    if normalized in _SYNTHETIC_MARKER_KEYS or "synthetic" in normalized:
        return "synthetic_fixture"
    return "fixture"


def _is_marker_key(normalized_key):
    if normalized_key in _MARKER_KEYS:
        return True
    # Avoid false positives for explicit negated keys such as "nonFixture".
    if normalized_key.startswith(("nonfixture", "notfixture", "nofixture",
                                  "fixturefree", "notsynthetic",
                                  "nonsynthetic")):
        return False
    if normalized_key.endswith((
            "notrealevidence", "nonrealevidence", "syntheticonly",
            "fixtureonly", "contractfixtureonly", "diagnosticonly",
            "notrealevidenceonly")):
        return True
    return any(fragment in normalized_key
               for fragment in _MARKER_KEY_FRAGMENTS)


def _is_real_claim_key(normalized_key):
    if ("notrealevidence" in normalized_key
            or "nonrealevidence" in normalized_key
            or normalized_key.startswith(("notreal", "nonreal"))):
        return False
    if normalized_key in _REAL_CLAIM_KEYS:
        return True
    return normalized_key.endswith("realevidence")


def _is_authority_claim_key(normalized_key):
    return normalized_key in _AUTHORITY_CLAIM_KEYS


def _is_identity_text_key(normalized_key):
    return normalized_key in _IDENTITY_TEXT_KEYS or normalized_key.endswith(
        ("sourcekind", "sourcetype", "providerkind", "producerkind"))


def _record_source_identity(identities, path, value):
    if isinstance(value, str):
        text = value.strip()
        if text and len(text) <= 512:
            identities.add((path, text))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        identities.add((path, str(value)))


def _scanner_state():
    return {
        "markers": set(),
        "markerNames": set(),
        "markerCategories": set(),
        "realClaims": set(),
        "authorityClaims": set(),
        "sourceIdentities": set(),
        "sourceVersions": {},
        "sourceVersionValues": {},
        "manifestIdentities": {},
        "hasProvenanceBinding": False,
        "nodes": 0,
        "truncated": False,
    }


def _add_marker(state, path, key, category):
    state["markers"].add(f"{path}.{key}")
    state["markerNames"].add(str(key))
    state["markerCategories"].add(category)


def _scan_manifest_identity(state, path, manifest):
    if not isinstance(manifest, dict):
        return
    identity = {}
    for key in (
            "splitManifestVersion", "caseManifestVersion", "manifestVersion",
            "datasetVersion", "featureVersion", "featureColumnsSha256",
            "revisionContractVersion", "inputProvenanceVersion",
            "originUniverseContractVersion", "scoringVersion", "leagueId",
            "datasetMode", "generatedAtUtc", "authoritativeCaseCount",
            "caseCount", "outcomeCount"):
        value = manifest.get(key)
        if isinstance(value, (str, int, float, bool)) and str(value) != "":
            identity[key] = value
    immutability = manifest.get("immutability")
    if isinstance(immutability, dict):
        digest = immutability.get("generatedManifestSha256")
        if digest not in (None, ""):
            identity["generatedManifestSha256"] = str(digest)
    for key in ("caseManifestSha256", "splitManifestSha256",
                "manifestSha256", "casesSha256", "membershipSha256",
                "sourceManifestSha256", "datasetManifestSha256"):
        value = manifest.get(key)
        if value not in (None, ""):
            identity[key] = str(value)
    if identity:
        state["manifestIdentities"][path] = identity


def _scan_value(state, value, path, *, depth=0, seen=None):
    if state["nodes"] >= _MAX_SCAN_NODES:
        state["truncated"] = True
        return
    state["nodes"] += 1
    if seen is None:
        seen = set()
    if depth > 40:
        return
    if isinstance(value, dict):
        object_id = id(value)
        if object_id in seen:
            return
        seen.add(object_id)
        for key, item in value.items():
            normalized = _norm_key(key)
            child_path = f"{path}.{key}"
            if normalized == "fallbackpolicy":
                # Policy constant tables map reason names to reason codes;
                # keys inside them are not evidence provenance markers.
                continue
            if normalized in _MANIFEST_KEYS and isinstance(item, dict):
                _scan_manifest_identity(state, child_path, item)
            descriptive_kind_key = normalized in (
                "declaredevidencekind", "requestedevidencekind",
                "normalizedrequestedevidencekind")
            if (normalized in ("evidencekind", "evidence_kind")
                    or normalized.endswith("evidencekind")) \
                    and not descriptive_kind_key:
                normalized_kind = normalize_evidence_kind(item)
                if normalized_kind == "real":
                    state["realClaims"].add(f"{child_path}=real")
                elif is_fixture_evidence_kind(item) or _has_fixture_token(str(item)):
                    category = (
                        "contract_fixture" if normalized_kind == "contract_fixture"
                        else "diagnostic_fixture" if normalized_kind == "diagnostic_fixture"
                        else "synthetic_fixture")
                    _add_marker(state, path, key, category)
            if _is_marker_key(normalized):
                normative_governance_diagnostic = bool(
                    normalized in (
                        "diagnosticonly", "retrospectivedevelopmentdiagnosticonly",
                        "diagnosticsubset") and any(
                            segment in path for segment in (
                                ".predeclaration", ".splits",
                                ".membershipDeclaration", ".correctedSplits",
                                ".developmentExtension", ".splitsDefinitions",
                                ".correctedSplitDefinitions")))
                if (not normative_governance_diagnostic
                        and _positive_marker_value(key, item)):
                    _add_marker(state, path, key, _marker_category(key))
                # A real-looking provenance label may still conflict.
            if normalized in _REAL_FALSE_KEYS and item is False:
                _add_marker(state, path, key, "fixture")
            if _is_real_claim_key(normalized) and item is True:
                state["realClaims"].add(f"{child_path}=true")
            if _is_authority_claim_key(normalized) and item is True:
                state["authorityClaims"].add(f"{child_path}=true")
            if normalized in _SOURCE_VERSIONS_KEYS and isinstance(item, dict):
                state["hasProvenanceBinding"] = True
                for sv_key_raw, sv_value_raw in item.items():
                    if isinstance(sv_value_raw, (str, int, float, bool, type(None))):
                        state["sourceVersionValues"].setdefault(
                            str(sv_key_raw), set()).add(
                                copy.deepcopy(sv_value_raw))
                for sv_key, sv_value in item.items():
                    sv_norm = _norm_key(sv_key)
                    category = _marker_category(sv_key)
                    if _is_marker_key(sv_norm) and _positive_marker_value(
                            sv_key, sv_value):
                        _add_marker(state, child_path, sv_key, category)
                    elif _has_fixture_token(str(sv_key)) \
                            and _positive_marker_value(sv_key, sv_value):
                        _add_marker(state, child_path, sv_key, category)
                    if isinstance(sv_value, str) and _has_fixture_token(sv_value):
                        _add_marker(state, child_path, sv_value,
                                    _marker_category(sv_key))
                    _record_source_identity(
                        state["sourceIdentities"], child_path, sv_value)
                # Still traverse structured values for nested provenance.
                _scan_value(state, item, child_path, depth=depth + 1, seen=seen)
                continue
            if isinstance(item, dict) and normalized in (
                    "provenance", "inputprovenance", "revisionprovenance",
                    "sourceprovenance", "evidenceprovenance"):
                state["hasProvenanceBinding"] = True
            if normalized in ("source", "sourcename", "sourcetype",
                              "sourcekind", "provider", "providerkind",
                              "producer", "producerkind", "builder",
                              "generator", "datasource", "datasetsource"):
                if isinstance(item, (str, int, float)):
                    state["hasProvenanceBinding"] = True
            if _is_identity_text_key(normalized) and isinstance(item, str):
                if _has_fixture_token(item):
                    _add_marker(state, child_path, item,
                                _marker_category(item))
                _record_source_identity(
                    state["sourceIdentities"], child_path, item)
            if isinstance(item, str):
                # Any identity-like key containing "source"/"provider"/"producer"
                # is checked for known fixture source tokens; unrelated text
                # (notes/descriptions/messages) is not scanned.
                if ("source" in normalized or "provider" in normalized
                        or "producer" in normalized):
                    if _is_identity_text_key(normalized) \
                            or normalized in ("source", "sourceinfo"):
                        pass
                continue
            if normalized in _DATA_ARRAY_KEYS and isinstance(item, (list, tuple)):
                continue
            if isinstance(item, (dict, list, tuple)):
                if normalized in _NESTED_KEYS or isinstance(item, dict):
                    _scan_value(state, item, child_path, depth=depth + 1,
                                seen=seen)
                elif isinstance(item, list) and (
                        normalized.endswith((
                            "cases", "records", "rows", "events",
                            "components", "bundles", "predictions",
                            "outcomes", "entries", "observations"))
                        or normalized in (
                            "weeklylockinevents", "savedlockindecisions",
                            "manifestentries", "membershipentries")):
                    _scan_value(state, item, child_path, depth=depth + 1,
                                seen=seen)
        seen.discard(object_id)
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _scan_value(state, item, f"{path}[{index}]", depth=depth + 1,
                        seen=seen)


def _scan_document(document, *, root_label="package"):
    state = _scanner_state()
    _scan_value(state, document, root_label, seen=set())
    if state["truncated"]:
        state["markers"].add(f"{root_label}.<scan_truncated>")
        state["markerCategories"].add("fixture")
    # Surface compact/top-level marker paths first while remaining deterministic.
    state["markers"] = sorted(
        state["markers"],
        key=lambda item: (item.count("."), item.count("["), item))
    state["markerNames"] = sorted(
        name[:120] for name in state["markerNames"])[:128]
    state["markerCategories"] = sorted(state["markerCategories"])
    state["realClaims"] = sorted(state["realClaims"])
    state["authorityClaims"] = sorted(state["authorityClaims"])
    ordered_identities = sorted(
        state["sourceIdentities"], key=lambda item: (item[0], item[1]))
    state["sourceIdentities"] = [
        {"path": path, "value": value}
        for path, value in ordered_identities[:128]]
    state["sourceVersions"] = {
        key: (next(iter(values)) if len(values) == 1 else
              sorted(values, key=lambda item: (item is None, str(item))))
        for key, values in sorted(state["sourceVersionValues"].items())
        if values
    }
    return state


def collect_evidence_markers(document, *, root_label="package"):
    """Return the canonical sorted explicit fixture/diagnostic marker list."""
    return list(_scan_document(document, root_label=root_label)["markers"])


def source_identity_binding(document, *, root_label="package"):
    """Return the compact binding handed to the independent source verifier."""
    state = _scan_document(document, root_label=root_label)
    declared = None
    if isinstance(document, dict):
        declared = document.get("evidenceKind")
        if declared is None:
            declared = document.get("evidence_kind")
    return {
        "declaredEvidenceKind": declared,
        "sourceIdentities": copy.deepcopy(state["sourceIdentities"]),
        "sourceVersions": copy.deepcopy(state["sourceVersions"]),
        "manifestIdentities": copy.deepcopy(state["manifestIdentities"]),
        "markers": list(state["markers"]),
        "markerNames": list(state["markerNames"]),
        "provenanceBindingPresent": bool(state["hasProvenanceBinding"]),
    }


def _run_source_verifier(verifier, binding, *, context):
    if verifier is None:
        return {
            "verified": False,
            "verifier": "none",
            "sourceId": None,
            "errors": [UNVERIFIED_SOURCE_IDENTITY_CODE],
            "reason": (
                "no independently resolving frozen source identity verifier "
                "configured; package/manifest self-labels and absent fixture "
                "markers are not positive proof of real observations"),
        }
    if not callable(verifier):
        return {
            "verified": False,
            "verifier": type(verifier).__name__,
            "sourceId": None,
            "errors": [SOURCE_IDENTITY_ERROR_CODE],
            "reason": "source_verifier must be an independently resolving callable",
        }
    try:
        try:
            result = verifier(copy.deepcopy(binding), context=context)
        except TypeError:
            result = verifier(copy.deepcopy(binding))
    except Exception as error:  # fail closed
        return {
            "verified": False,
            "verifier": getattr(verifier, "__name__", "callable"),
            "sourceId": None,
            "errors": [SOURCE_IDENTITY_ERROR_CODE],
            "reason": f"source verifier raised {type(error).__name__}: {error}",
        }
    if isinstance(result, bool):
        result = {"verified": result}
    if not isinstance(result, dict):
        return {
            "verified": False,
            "verifier": getattr(verifier, "__name__", "callable"),
            "sourceId": None,
            "errors": [SOURCE_IDENTITY_ERROR_CODE],
            "reason": "source verifier must return a mapping with verified",
        }
    verified = result.get("verified") is True
    errors = result.get("errors") or result.get("blockers") or []
    if isinstance(errors, str):
        errors = [errors]
    errors = [str(item) for item in errors]
    if not verified and not errors:
        errors = [UNVERIFIED_SOURCE_IDENTITY_CODE]
    return {
        "verified": verified,
        "verifier": str(
            result.get("verifier")
            or getattr(verifier, "__name__", "callable")),
        "sourceId": result.get("sourceId") or result.get("sourceIdentity"),
        "sourceManifestSha256": result.get("sourceManifestSha256"),
        "datasetManifestSha256": result.get("datasetManifestSha256"),
        "verifiedAt": result.get("verifiedAt"),
        "errors": errors,
        "reason": result.get("reason") or result.get("message"),
        "details": {
            key: copy.deepcopy(value) for key, value in result.items()
            if key not in ("verified", "errors", "blockers", "reason",
                           "message", "verifier", "sourceId",
                           "sourceIdentity", "sourceManifestSha256",
                           "datasetManifestSha256", "verifiedAt")
            and isinstance(value, (str, int, float, bool, list, dict, type(None)))
        },
    }


def inspect_evidence(
        document, *, requested_evidence_kind=None, context="evidence",
        root_label="package", validation_mode=PRODUCTION_VALIDATION_MODE,
        source_verifier=None):
    """Return the canonical normalized evidence disposition for ``document``.

    Parameters
    ----------
    document:
        Package, manifest, ledger, artifact, event list or record mapping.
    requested_evidence_kind:
        Caller/package requested mode (``real`` or diagnostic/fixture label).
    validation_mode:
        ``production`` (default) or ``contract_fixture`` (explicit structural
        validation of synthetic contract fixtures; never grants authority and
        is not exposed through the CLI).
    source_verifier:
        Independently resolving callable used for production real mode.  It
        receives the compact source-identity binding and must return
        ``{"verified": bool, ...}``.  Fixture markers always override a
        verifier's positive result for authority purposes.
    """
    if validation_mode not in VALIDATION_MODES:
        raise ValueError(
            f"unsupported validation_mode {validation_mode!r}; expected one of "
            f"{list(VALIDATION_MODES)}")
    state = _scan_document(document, root_label=root_label)
    declared = None
    if isinstance(document, dict):
        declared = document.get("evidenceKind")
        if declared is None:
            declared = document.get("evidence_kind")
    requested_raw = (requested_evidence_kind
                     if requested_evidence_kind not in (None, "")
                     else declared)
    declared_norm = normalize_evidence_kind(declared) if declared not in (None, "") else None
    requested_norm = normalize_evidence_kind(requested_raw)
    if requested_raw in (None, ""):
        requested_norm = "unspecified"
    structural_only = validation_mode == CONTRACT_FIXTURE_VALIDATION_MODE
    markers = list(state["markers"])
    marker_names = list(state["markerNames"])
    marker_categories = list(state["markerCategories"])
    real_claims = list(state["realClaims"])
    authority_claims = list(state["authorityClaims"])
    real_requested = bool(
        requested_norm == "real" or declared_norm == "real")
    fixture_markers_present = bool(markers)
    contract_marker = (
        "contract_fixture" in marker_categories
        or declared_norm == "contract_fixture"
        or requested_norm == "contract_fixture")
    diagnostic_marker = "diagnostic_fixture" in marker_categories
    conflicting_labels = bool(
        fixture_markers_present
        and (real_claims or authority_claims or real_requested))
    blocker_codes = []
    blockers = []
    if fixture_markers_present and conflicting_labels:
        blocker_codes.append(CONFLICT_CODE)
        blockers.append({
            "code": CONFLICT_CODE,
            "detail": (
                "explicit fixture/diagnostic markers conflict with real "
                "evidence claim/requested mode"),
        })
    elif fixture_markers_present:
        blocker_codes.append(FIXTURE_MARKER_CODE)
        blockers.append({
            "code": FIXTURE_MARKER_CODE,
            "detail": "explicit fixture/diagnostic marker present",
        })
    if structural_only:
        blocker_codes.append(STRUCTURAL_ONLY_CODE)
        blockers.append({
            "code": STRUCTURAL_ONLY_CODE,
            "detail": (
                "contract_fixture validation mode is structural validation "
                "only and never authoritative real evidence"),
        })

    binding = {
        "declaredEvidenceKind": declared,
        "requestedEvidenceKind": requested_raw,
        "markers": markers,
        "markerCategories": marker_categories,
        "sourceIdentities": copy.deepcopy(state["sourceIdentities"]),
        "sourceVersions": copy.deepcopy(state["sourceVersions"]),
        "manifestIdentities": copy.deepcopy(state["manifestIdentities"]),
        "provenanceBindingPresent": bool(state["hasProvenanceBinding"]),
    }
    verifier_result = _run_source_verifier(
        source_verifier, binding, context=context)
    verifier_verified = bool(verifier_result.get("verified"))
    if verifier_verified and fixture_markers_present:
        # Fixture markers always win; a verifier can never clear them.
        verifier_for_authority = False
        blocker_codes.append("fixture_markers_override_source_verifier")
    else:
        verifier_for_authority = verifier_verified
    if real_requested and not structural_only and not verifier_for_authority:
        for code in (verifier_result.get("errors")
                     or [UNVERIFIED_SOURCE_IDENTITY_CODE]):
            if code not in blocker_codes:
                blocker_codes.append(code)
        blockers.append({
            "code": blocker_codes[-1] if blocker_codes else
            UNVERIFIED_SOURCE_IDENTITY_CODE,
            "detail": verifier_result.get("reason")
            or "real mode requires an independently verified frozen source identity",
        })
    provenance_present = bool(
        state["hasProvenanceBinding"]
        or state["manifestIdentities"]
        or state["sourceVersions"])
    if real_requested and not structural_only and not provenance_present:
        blocker_codes.append(MISSING_REAL_PROVENANCE_CODE)
        blockers.append({
            "code": MISSING_REAL_PROVENANCE_CODE,
            "detail": (
                "real evidence requires compatible source/manifest provenance; "
                "absent markers are not proof of real observations"),
        })
    if real_requested and not markers and not (real_claims or declared_norm == "real"
                                              or requested_norm == "real"):
        # Defensive: explicit real request itself is a real claim for mode.
        pass

    # Effective evidence kind: fixture markers always downgrade regardless of
    # requested kind; structural mode is always a non-authoritative fixture.
    if fixture_markers_present:
        if contract_marker:
            effective_kind = "contract_fixture"
        elif diagnostic_marker:
            effective_kind = "diagnostic_fixture"
        else:
            effective_kind = "synthetic_fixture"
    elif structural_only:
        effective_kind = "contract_fixture"
    elif real_requested:
        if verifier_for_authority and not blocker_codes:
            effective_kind = "real"
        else:
            effective_kind = "unverified_real_claim"
    elif requested_norm in (
            "synthetic_fixture", "contract_fixture", "diagnostic_fixture"):
        effective_kind = requested_norm
    elif declared_norm in (
            "synthetic_fixture", "contract_fixture", "diagnostic_fixture"):
        effective_kind = declared_norm
    else:
        effective_kind = "unspecified"

    authoritative_eligible = bool(
        validation_mode == PRODUCTION_VALIDATION_MODE
        and real_requested
        and not fixture_markers_present
        and not structural_only
        and not blocker_codes
        and verifier_for_authority
        and provenance_present)
    real_evidence_bound = bool(authoritative_eligible)
    synthetic_only = bool(
        fixture_markers_present or structural_only
        or effective_kind in (
            "contract_fixture", "synthetic_fixture", "diagnostic_fixture"))
    fixture_only = bool(fixture_markers_present or structural_only)
    not_real_evidence = bool(not authoritative_eligible)
    diagnostic_only = bool(not authoritative_eligible)
    conflict = bool(
        conflicting_labels
        or (real_requested and fixture_markers_present)
        or (real_requested and not real_evidence_bound
            and (fixture_markers_present or structural_only)))
    conflict_reason = None
    if conflict:
        marker_preview = "; ".join(markers[:4])
        conflict_reason = (
            "synthetic/fixture stub evidence cannot be relabeled as real or "
            "authoritative evidence: explicit fixture/diagnostic provenance "
            f"conflicts with real evidence request/claim (markers={marker_preview})")
    blocker_codes = list(dict.fromkeys(blocker_codes))
    return {
        "dispositionVersion": EVIDENCE_DISPOSITION_VERSION,
        "validatorVersion": EVIDENCE_KIND_VALIDATOR_VERSION,
        "context": str(context),
        "evidenceKind": effective_kind,
        "declaredEvidenceKind": declared,
        "requestedEvidenceKind": requested_raw,
        "normalizedRequestedEvidenceKind": requested_norm,
        "validationMode": validation_mode,
        "realModeRequested": bool(real_requested),
        "syntheticOnly": synthetic_only,
        "notRealEvidence": not_real_evidence,
        "fixtureOnly": fixture_only,
        "contractFixtureOnly": bool(contract_marker or structural_only),
        "diagnosticOnly": diagnostic_only,
        "structuralValidationOnly": bool(structural_only),
        "authoritativeEligible": authoritative_eligible,
        "realEvidenceBound": real_evidence_bound,
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "sourceIdentityVerified": bool(
            verifier_verified and not fixture_markers_present
            and not structural_only),
        "sourceVerification": copy.deepcopy(verifier_result),
        "sourceIdentities": copy.deepcopy(state["sourceIdentities"]),
        "sourceIdentityValues": sorted({
            str(item.get("value")) for item in state["sourceIdentities"]
            if isinstance(item, dict) and item.get("value") not in (None, "")}),
        "sourceVersions": copy.deepcopy(state["sourceVersions"]),
        "manifestIdentities": copy.deepcopy(state["manifestIdentities"]),
        "provenanceBindingPresent": provenance_present,
        "markerSet": marker_categories,
        "markerNames": marker_names,
        "markerCount": len(markers),
        "markers": markers,
        "realClaims": real_claims,
        "authorityClaims": authority_claims,
        "conflictingProvenanceLabels": bool(conflicting_labels),
        "conflict": bool(conflict),
        "conflictReason": conflict_reason,
        "blockerCodes": blocker_codes,
        "blockers": blockers,
    }


def merge_dispositions(dispositions, *, context="merged evidence",
                       requested_evidence_kind=None,
                       validation_mode=PRODUCTION_VALIDATION_MODE):
    """Merge multiple canonical dispositions conservatively.

    Any fixture marker, conflict, structural-only marker or unverified real
    claim makes the merged result non-authoritative.
    """
    items = [item for item in dispositions if isinstance(item, dict)]
    markers = sorted({marker for item in items
                      for marker in (item.get("markers") or [])})
    marker_set = sorted({marker for item in items
                         for marker in (item.get("markerSet") or [])})
    blocker_codes = []
    blockers = []
    for item in items:
        blocker_codes.extend(item.get("blockerCodes") or [])
        blockers.extend(item.get("blockers") or [])
    real_requested = bool(
        is_real_evidence_kind(requested_evidence_kind)
        or any(item.get("realModeRequested") for item in items))
    structural_only = validation_mode == CONTRACT_FIXTURE_VALIDATION_MODE \
        or any(item.get("structuralValidationOnly") for item in items)
    fixture_present = bool(markers) or any(
        item.get("fixtureOnly") or item.get("syntheticOnly")
        for item in items)
    all_authoritative = bool(items) and all(
        item.get("authoritativeEligible") is True for item in items)
    authoritative_eligible = bool(
        validation_mode == PRODUCTION_VALIDATION_MODE
        and not structural_only and real_requested and not fixture_present
        and all_authoritative
        and CONFLICT_CODE not in blocker_codes)
    if fixture_present and real_requested:
        blocker_codes.append(CONFLICT_CODE)
        blockers.append({
            "code": CONFLICT_CODE,
            "detail": "merged fixture-marked input cannot be real evidence",
        })
    conflict = bool(
        fixture_present and (real_requested or any(
            item.get("conflict") for item in items)))
    if fixture_present:
        if "contract_fixture" in marker_set:
            kind = "contract_fixture"
        elif "diagnostic_fixture" in marker_set:
            kind = "diagnostic_fixture"
        else:
            kind = "synthetic_fixture"
    elif structural_only:
        kind = "contract_fixture"
    elif authoritative_eligible:
        kind = "real"
    elif real_requested:
        kind = "unverified_real_claim"
    else:
        kind = "unspecified"
    blocker_codes = list(dict.fromkeys(blocker_codes))
    return {
        "dispositionVersion": EVIDENCE_DISPOSITION_VERSION,
        "validatorVersion": EVIDENCE_KIND_VALIDATOR_VERSION,
        "context": str(context),
        "evidenceKind": kind,
        "declaredEvidenceKind": None,
        "requestedEvidenceKind": requested_evidence_kind,
        "normalizedRequestedEvidenceKind": normalize_evidence_kind(
            requested_evidence_kind),
        "validationMode": validation_mode,
        "realModeRequested": real_requested,
        "syntheticOnly": bool(fixture_present or structural_only
                              or kind in ("contract_fixture",
                                          "synthetic_fixture",
                                          "diagnostic_fixture")),
        "notRealEvidence": not authoritative_eligible,
        "fixtureOnly": bool(fixture_present or structural_only),
        "contractFixtureOnly": bool(
            "contract_fixture" in marker_set or structural_only),
        "diagnosticOnly": not authoritative_eligible,
        "structuralValidationOnly": bool(structural_only),
        "authoritativeEligible": authoritative_eligible,
        "realEvidenceBound": bool(authoritative_eligible),
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "sourceIdentityVerified": bool(
            all_authoritative and not fixture_present and not structural_only),
        "sourceVerification": {
            "verified": bool(all_authoritative and not fixture_present
                             and not structural_only),
            "verifier": "merged_child_dispositions",
            "errors": list(blocker_codes),
        },
        "sourceIdentities": sorted(
            [item for child in items for item in
             (child.get("sourceIdentities") or [])],
            key=lambda entry: (str(entry.get("path")), str(entry.get("value"))))[:128],
        "sourceVersions": {
            key: value for child in items
            for key, value in (child.get("sourceVersions") or {}).items()},
        "manifestIdentities": {
            **{key: value for child in items
               for key, value in (child.get("manifestIdentities") or {}).items()}},
        "provenanceBindingPresent": any(
            item.get("provenanceBindingPresent") for item in items),
        "markerSet": marker_set,
        "markerNames": sorted({name for item in items
                               for name in (item.get("markerNames") or [])})[:128],
        "markers": markers,
        "realClaims": sorted({claim for item in items
                              for claim in (item.get("realClaims") or [])}),
        "authorityClaims": sorted(
            {claim for item in items
             for claim in (item.get("authorityClaims") or [])}),
        "conflictingProvenanceLabels": any(
            item.get("conflictingProvenanceLabels") for item in items),
        "conflict": conflict,
        "conflictReason": (
            "fixture-marked input cannot be promoted to real evidence"
            if conflict else None),
        "blockerCodes": blocker_codes,
        "blockers": blockers,
    }


def disposition_summary(disposition):
    """Return a compact deterministic disposition summary for artifacts/metadata.

    Full marker paths and per-case source-identity paths remain available from
    ``inspect_evidence`` / ``collect_evidence_markers`` for diagnostics, but
    persisted artifacts keep only order-independent marker names, source
    identity values, manifests and blocker codes so canonical artifact hashes
    are invariant to bundle/case ordering.
    """
    source = disposition if isinstance(disposition, dict) else {}
    markers = list(source.get("markers") or [])
    marker_names = list(source.get("markerNames") or [])
    if not marker_names:
        marker_names = sorted({
            str(item).rsplit(".", 1)[-1] for item in markers})
    source_identity_values = sorted({
        str(item.get("value"))
        for item in (source.get("sourceIdentities") or [])
        if isinstance(item, dict) and item.get("value") not in (None, "")})
    if not source_identity_values:
        source_identity_values = sorted({
            str(item) for item in (source.get("sourceIdentityValues") or [])
            if str(item)})
    manifest_identities = {
        str(key): copy.deepcopy(value)
        for key, value in (source.get("manifestIdentities") or {}).items()
        if isinstance(key, str) and "[" not in key
    }
    verification = source.get("sourceVerification") or {}
    compact_verification = {
        "verified": bool(verification.get("verified")),
        "verifier": verification.get("verifier"),
        "sourceId": verification.get("sourceId"),
        "errors": list(verification.get("errors") or []),
        "reason": verification.get("reason"),
    }
    return {
        "dispositionVersion": source.get(
            "dispositionVersion", EVIDENCE_DISPOSITION_VERSION),
        "validatorVersion": source.get(
            "validatorVersion", EVIDENCE_KIND_VALIDATOR_VERSION),
        "evidenceKind": source.get("evidenceKind"),
        "declaredEvidenceKind": source.get("declaredEvidenceKind"),
        "requestedEvidenceKind": source.get("requestedEvidenceKind"),
        "validationMode": source.get("validationMode"),
        "syntheticOnly": bool(source.get("syntheticOnly")),
        "notRealEvidence": bool(source.get("notRealEvidence")),
        "fixtureOnly": bool(source.get("fixtureOnly")),
        "contractFixtureOnly": bool(source.get("contractFixtureOnly")),
        "diagnosticOnly": bool(source.get("diagnosticOnly")),
        "structuralValidationOnly": bool(
            source.get("structuralValidationOnly")),
        "realModeRequested": bool(source.get("realModeRequested")),
        "sourceIdentityVerified": bool(source.get("sourceIdentityVerified")),
        "authoritativeEligible": bool(source.get("authoritativeEligible")),
        "realEvidenceBound": bool(source.get("realEvidenceBound")),
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "markerSet": list(source.get("markerSet") or []),
        "markerNames": marker_names[:128],
        "markers": list(marker_names[:128]),
        "markerCount": len(markers) if markers else len(marker_names),
        "conflict": bool(source.get("conflict")),
        "blockerCodes": list(source.get("blockerCodes") or []),
        "sourceVersions": copy.deepcopy(source.get("sourceVersions") or {}),
        "manifestIdentities": manifest_identities,
        "sourceIdentityValues": source_identity_values[:128],
        "sourceVerification": compact_verification,
    }


def is_fixture_disposition(disposition):
    if not isinstance(disposition, dict):
        return True
    return bool(
        disposition.get("fixtureOnly")
        or disposition.get("syntheticOnly")
        or disposition.get("markers")
        or disposition.get("structuralValidationOnly")
        or disposition.get("evidenceKind") not in ("real",)
        and disposition.get("evidenceKind") != "unspecified")


def real_mode_conflict_reason(disposition):
    if not isinstance(disposition, dict):
        return "missing evidence disposition"
    if disposition.get("conflict") or CONFLICT_CODE in (
            disposition.get("blockerCodes") or []):
        detail = "; ".join(disposition.get("markers") or [])[:400]
        return (
            "synthetic/fixture stub evidence cannot be relabeled as real or "
            "authoritative evidence: explicit fixture/diagnostic provenance "
            f"conflicts with real evidence request/claim (markers={detail})")
    return None


def raise_or_downgrade(disposition, *, error_factory=None):
    """Raise conflict/blocker if production real mode is invalid.

    ``error_factory(code, message, details)`` creates the caller's typed error.
    Returns True when the caller may continue (non-real diagnostic or verified
    real).  Fixture-marked real mode always raises unless the caller already
    selected explicit ``contract_fixture`` structural validation mode.
    """
    if not isinstance(disposition, dict):
        raise ValueError("invalid evidence disposition")
    conflict_reason = real_mode_conflict_reason(disposition)
    if conflict_reason is not None:
        if error_factory is None:
            raise ValueError(conflict_reason)
        raise error_factory(CONFLICT_CODE, conflict_reason, {
            "disposition": disposition_summary(disposition)})
    if disposition.get("realModeRequested") and not disposition.get(
            "structuralValidationOnly") and not disposition.get(
                "authoritativeEligible"):
        codes = list(disposition.get("blockerCodes") or [])
        code = codes[0] if codes else UNVERIFIED_SOURCE_IDENTITY_CODE
        message = (
            f"{code}: real evidence requires independently verified frozen "
            "source identity and compatible source/manifest provenance")
        if error_factory is None:
            raise ValueError(message)
        raise error_factory(code, message, {
            "disposition": disposition_summary(disposition)})
    return True


__all__ = [
    "EVIDENCE_KIND_VALIDATOR_VERSION", "EVIDENCE_DISPOSITION_VERSION",
    "PRODUCTION_VALIDATION_MODE", "CONTRACT_FIXTURE_VALIDATION_MODE",
    "VALIDATION_MODES", "REAL_EVIDENCE_KINDS", "SYNTHETIC_EVIDENCE_KINDS",
    "CONTRACT_FIXTURE_EVIDENCE_KINDS", "DIAGNOSTIC_EVIDENCE_KINDS",
    "FIXTURE_EVIDENCE_KINDS", "CONFLICT_CODE", "FIXTURE_MARKER_CODE",
    "UNVERIFIED_SOURCE_IDENTITY_CODE", "SOURCE_IDENTITY_MISMATCH_CODE",
    "SOURCE_IDENTITY_ERROR_CODE", "MISSING_REAL_PROVENANCE_CODE",
    "STRUCTURAL_ONLY_CODE", "normalize_evidence_kind",
    "is_real_evidence_kind", "is_fixture_evidence_kind",
    "collect_evidence_markers", "source_identity_binding", "inspect_evidence",
    "merge_dispositions", "disposition_summary", "is_fixture_disposition",
    "real_mode_conflict_reason", "raise_or_downgrade",
]
