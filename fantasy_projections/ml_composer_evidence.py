"""Shared composed-head earlier-evidence cutoff and provenance helpers (C23a/C23b).

This module owns the common cutoff/evidence semantics shared by the C23a
verified donor pool and the C23b earlier-OOF residual/dependence work:

* actual observation timestamps must be exact canonical UTC instants;
  date-only or unknown availability is diagnostic only and can never establish
  a strict-earlier claim;
* fit information cutoffs are inclusive at the exact cutoff instant while all
  evaluated origins must be strictly later than the cutoff (equality is
  rejected);
* an effective fit cutoff is the minimum of every selected source's own fit
  cutoff and consumed-input information boundary; using one head's maximum
  cutoff as a shortcut without checking each selected source is rejected;
* fixture/synthetic markers always classify an artifact as non-authoritative
  and propagate into derived identities/ledgers (C02 contract);
* donor/residual outcome revisions require an explicit revision identity/hash
  and completion/scoring evidence, resolved from a frozen revision store at
  the applicable cutoff (or an independently verified manifest) rather than
  trusting the latest corrected row in the current outcome map.

No model fitting, scoring, default forecast, API or activation behaviour is
changed by importing this leaf helper module.
"""
from __future__ import annotations

import copy
import inspect
import math
import re
from collections import Counter

from . import grading_evidence as ge
from . import ml_features as mf
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as sl

COMPOSER_EVIDENCE_CONTRACT_VERSION = "c23-composer-earlier-evidence-1"
COMPOSER_CUTOFF_CONTRACT_VERSION = "c23-composer-evidence-cutoff-1"
DONOR_MANIFEST_VERSION = "c23a-composed-donor-manifest-1"
DONOR_LEDGER_VERSION = "c23a-composed-donor-ledger-1"
DONOR_SOURCE_VERIFICATION_CONTRACT_VERSION = "d23-donor-source-verification-1"
RESIDUAL_LEDGER_VERSION = "c23b-composed-residual-ledger-1"

REPRESENTATION_RESCOREABLE_BOX = "rescoreable_box_complete_16_field_line"
REPRESENTATION_SCORE_ONLY = "score_only_distribution"
ALLOWED_REPRESENTATIONS = frozenset({
    REPRESENTATION_RESCOREABLE_BOX,
    "rescoreable_box",
    "complete_line_16_field",
    "complete_coherent_16_field_box_line",
    "minutes_and_box_line",
})

_REAL_EVIDENCE_KINDS = frozenset({"real", "observed_real", "genuine_real",
                                  "real_oof"})
_FIXTURE_TOKEN_RE = re.compile(r"(synthetic|fixture|mock|stub|diagnostic)",
                               re.IGNORECASE)
_FIXTURE_KEY_MARKERS = (
    "syntheticonly", "syntheticfixture", "syntheticfixtureonly",
    "syntheticfixtureonlynotrealoof", "notrealevidence", "notrealevidenceonly",
    "nonrealevidence", "fixtureonly", "contractfixtureonly", "fixturemock",
    "mockonly", "diagnosticonly", "diagnosticfixture", "fixturestub",
    "stubnonproduction", "syntheticcontractfixture",
)
_FIXTURE_IDENTITY_KEYS = frozenset({
    "source", "sourcename", "sourcekind", "sourcetype", "sourcelabel",
    "provider", "providerkind", "producer", "producerkind", "builder",
    "buildername", "generator", "revisionSource", "revisionsource",
    "fixtureVersion", "fixtureversion", "componentVersion", "modelVersion",
    "candidateVersion", "evidenceKind", "evidence_kind", "exportKind",
    "exportkind",
})


class ComposerEvidenceError(ValueError):
    """Typed shared composed-evidence contract rejection."""

    def __init__(self, message, *, code="composer_evidence_error", details=None):
        super().__init__(message)
        self.code = str(code)
        self.details = dict(details or {})


def _norm_key(key):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key))
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def canonical_sha256(value):
    return replay.canonical_sha256(value)


def is_fixture_or_diagnostic_kind(value):
    text = str(value or "").strip().casefold()
    if not text:
        return False
    if text in _REAL_EVIDENCE_KINDS:
        return False
    return bool(_FIXTURE_TOKEN_RE.search(text))


def normalize_evidence_kind(value):
    text = str(value or "").strip().casefold()
    if not text:
        return "unspecified"
    compact = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if compact in _REAL_EVIDENCE_KINDS or (
            "real" in compact.split("_")
            and not any(token in compact for token in (
                "not_real", "non_real", "unreal", "fixture", "synthetic"))):
        return "real"
    if "contract" in compact and "fixture" in compact:
        return "contract_fixture"
    if "diagnostic" in compact:
        return "diagnostic_fixture"
    if any(token in compact for token in ("fixture", "synthetic", "mock", "stub")):
        return "synthetic_fixture"
    return compact


def _fallback_scan_markers(document, *, root="package"):
    markers = set()
    real_claims = []
    seen = set()

    def _positive(key, value):
        norm = _norm_key(key)
        if norm in ("realevidence", "isrealevidence", "realobservations"):
            if value is False:
                return True
            return False
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        if isinstance(value, (int, float)):
            return value != 0
        if isinstance(value, str):
            return bool(value.strip()) and value.strip().casefold() not in (
                "false", "0", "no", "none", "null", "n/a", "off")
        return bool(value)

    def _visit(value, path, depth=0):
        if depth > 40:
            return
        if isinstance(value, dict):
            obj_id = id(value)
            if obj_id in seen:
                return
            seen.add(obj_id)
            for key, item in value.items():
                norm = _norm_key(key)
                child = f"{path}.{key}"
                if norm in _FIXTURE_KEY_MARKERS and _positive(key, item):
                    markers.add(child)
                if norm == "evidencekind" and not norm.startswith("declared"):
                    if is_fixture_or_diagnostic_kind(item):
                        markers.add(child)
                if norm in ("realevidence", "isrealevidence") and item is True:
                    real_claims.append(child)
                if norm in _FIXTURE_IDENTITY_KEYS and isinstance(item, str):
                    tokens = [t for t in re.split(r"[^a-zA-Z0-9]+", item.casefold())
                              if t]
                    if any(t in ("synthetic", "fixture", "mock", "stub")
                           for t in tokens):
                        markers.add(f"{child}={item}")
                if isinstance(item, (dict, list, tuple)):
                    _visit(item, child, depth + 1)
                elif isinstance(item, str) and norm in (
                        "realclaim", "declaredevidencekind"):
                    if item.strip().casefold() in _REAL_EVIDENCE_KINDS:
                        real_claims.append(child)
            seen.discard(obj_id)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                _visit(item, f"{path}[{index}]", depth + 1)

    _visit(document, root)
    return sorted(markers), sorted(real_claims)


def collect_fixture_markers(document, *, root_label="package"):
    """Return canonical sorted fixture/diagnostic markers (C02 when present)."""
    try:
        from . import ml_evidence_kind as mek
        return sorted(mek.collect_evidence_markers(document, root_label=root_label))
    except Exception:
        markers, _claims = _fallback_scan_markers(document, root=root_label)
        return markers


def inspect_evidence_document(document, *, requested_evidence_kind=None,
                             context="", validation_mode="production",
                             root_label="package", source_verifier=None):
    """Return a compact deterministic evidence disposition summary.

    Delegates to the shared C02 module when integration has supplied it; the
    standalone fallback emits the same essential non-authority fields so C23a
    never treats fixture-marked data as real evidence on its own track.
    """
    markers = collect_fixture_markers(document, root_label=root_label)
    try:
        from . import ml_evidence_kind as mek
        disposition = mek.inspect_evidence(
            document, requested_evidence_kind=requested_evidence_kind,
            context=context, validation_mode=validation_mode,
            root_label=root_label, source_verifier=source_verifier)
        return mek.disposition_summary(disposition)
    except Exception:
        pass
    _markers, real_claims = _fallback_scan_markers(document, root=root_label)
    declared = None
    if isinstance(document, dict):
        declared = document.get("evidenceKind")
        if declared is None:
            declared = document.get("evidence_kind")
    fixture = bool(markers)
    kind = "unspecified"
    if fixture:
        kind = "diagnostic_fixture" if any(
            "diagnostic" in marker.casefold() for marker in markers
        ) else "synthetic_fixture"
        if any("contract" in marker.casefold() for marker in markers):
            kind = "contract_fixture"
    elif is_fixture_or_diagnostic_kind(declared):
        fixture = True
        kind = "synthetic_fixture"
    elif str(declared or "").strip().casefold() in _REAL_EVIDENCE_KINDS:
        kind = "real"
    elif real_claims:
        kind = "unverified_real_claim"
    declared_real = any(
        str(item).strip().casefold() in _REAL_EVIDENCE_KINDS
        for item in (declared, requested_evidence_kind) if item)
    conflict = bool(fixture and (real_claims or declared_real))
    blockers = []
    if conflict:
        blockers.append("synthetic_real_evidence_conflict")
    elif fixture:
        blockers.append("explicit_fixture_or_diagnostic_marker")
    if kind == "unspecified":
        blockers.append("missing_real_provenance_binding")
    authoritative_eligible = bool(
        not fixture and not conflict and kind == "real"
        and validation_mode != "contract_fixture")
    return {
        "evidenceKind": kind,
        "declaredEvidenceKind": declared,
        "requestedEvidenceKind": requested_evidence_kind,
        "validationMode": validation_mode,
        "syntheticOnly": bool(fixture and "contract" not in str(kind)),
        "notRealEvidence": bool(fixture or conflict),
        "fixtureOnly": bool(fixture),
        "contractFixtureOnly": kind == "contract_fixture",
        "diagnosticOnly": bool(fixture),
        "structuralValidationOnly": validation_mode == "contract_fixture",
        "authoritativeEligible": authoritative_eligible,
        "realEvidenceBound": False,
        "sourceIdentityVerified": False,
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "realModeRequested": str(requested_evidence_kind or "").strip().casefold()
        in _REAL_EVIDENCE_KINDS,
        "markerNames": sorted({str(marker).split(".")[-1]
                               for marker in markers})[:128],
        "markers": list(markers),
        "markerCount": len(markers),
        "blockerCodes": blockers,
        "blockers": blockers,
        "conflict": conflict,
        "sourceVersions": {},
        "manifestIdentities": {},
    }


# ---------------------------------------------------------------------------
# Availability and cutoff semantics shared with C23b
def classify_availability(value):
    """Classify an observation availability value into strict/diagnostic kinds.

    Only an exact timestamp (not a bare ``YYYY-MM-DD`` date) qualifies for a
    strict-earlier claim.  Date-only values conservatively map to the last
    representable instant of the UTC day for diagnostics; unknown/invalid
    values never establish availability.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return {
            "availabilityKind": "unknown",
            "value": None,
            "canonical": None,
            "availableAt": None,
            "latestAllowedAvailability": None,
            "dateOnly": False,
            "strictEarlierEligible": False,
            "reason": "missing_observation_timestamp",
        }
    if replay._is_date_only_cutoff(value):
        resolved = replay.resolve_cutoff(value, label="availability")
        latest = resolved["latestAllowedInputAvailability"]
        return {
            "availabilityKind": "date_only",
            "value": resolved["value"],
            "canonical": None,
            "availableAt": latest,
            "latestAllowedAvailability": latest,
            "dateOnly": True,
            "strictEarlierEligible": False,
            "reason": "date_only_availability_diagnostic_only",
            "resolved": resolved,
        }
    try:
        canonical = replay.canonical_timestamp(value, label="availability")
    except (TypeError, ValueError):
        return {
            "availabilityKind": "invalid",
            "value": str(value),
            "canonical": None,
            "availableAt": None,
            "latestAllowedAvailability": None,
            "dateOnly": False,
            "strictEarlierEligible": False,
            "reason": "invalid_observation_timestamp",
        }
    return {
        "availabilityKind": "exact_timestamp",
        "value": canonical,
        "canonical": canonical,
        "availableAt": canonical,
        "latestAllowedAvailability": canonical,
        "dateOnly": False,
        "strictEarlierEligible": True,
        "reason": None,
    }


def require_exact_observation_timestamp(value, *, label="observation timestamp"):
    info = classify_availability(value)
    if info["availabilityKind"] != "exact_timestamp":
        raise ComposerEvidenceError(
            f"{label} must be an exact observation timestamp; got {value!r} "
            f"({info['reason']})",
            code=info["reason"] or "date_only_or_unknown_availability",
            details={"availabilityKind": info["availabilityKind"],
                     "raw": str(value)})
    return info["canonical"]


def resolve_evidence_cutoff(value, *, label="fit information cutoff",
                            require_exact=False):
    """Resolve a fit cutoff and record its exact inclusive boundary semantics.

    ``require_exact=True`` rejects date-only cutoffs because they cannot bind
    exact revision availability for authoritative composed evidence.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ComposerEvidenceError(f"{label} is required",
                                    code="missing_cutoff")
    if replay.is_placeholder_cutoff(value):
        raise ComposerEvidenceError(
            f"{label} placeholder {value!r} is not valid evidence",
            code="placeholder_cutoff")
    try:
        resolved = replay.resolve_cutoff(value, label=label)
    except ValueError as error:
        raise ComposerEvidenceError(str(error), code="invalid_cutoff") from error
    if require_exact and resolved.get("dateOnly"):
        raise ComposerEvidenceError(
            f"{label} {value!r} is date-only; exact UTC cutoff required for "
            "authoritative composed evidence",
            code="date_only_cutoff_non_authoritative",
            details={"cutoff": resolved.get("value")})
    latest = resolved.get("latestAllowedInputAvailability")
    return {
        "raw": resolved.get("raw"),
        "value": resolved["value"],
        "boundary": resolved["boundary"],
        "boundaryDate": resolved["boundaryDate"],
        "dateOnly": bool(resolved.get("dateOnly")),
        "semantics": resolved.get("semantics"),
        "latestIncludedDate": resolved.get("latestIncludedDate"),
        "latestAllowedAvailability": latest,
        "inclusiveAtCutoff": True,
        "strictBeforeOrigins": True,
        "boundaryBoundary": replay.parse_timestamp(
            resolved["boundary"]).isoformat(),
    }


def combine_source_cutoff_boundaries(sources, *, label="composed evidence",
                                     require_exact=False):
    """Compute the effective cutoff as the minimum of all selected sources.

    Each source mapping accepts ``name``, ``cutoff`` (or
    ``trainingCutoff``/``fitInformationCutoff``) and optional
    ``maxInputAvailability``.  Every supplied boundary is validated; the
    earliest resolved instant wins so no selected source's own information
    boundary is bypassed by a later maximum cutoff.
    """
    resolved_sources = []
    blockers = []
    for index, raw_source in enumerate(sources or ()):
        if not isinstance(raw_source, dict):
            raw_source = {"name": f"source_{index}", "cutoff": raw_source}
        name = str(raw_source.get("name") or raw_source.get("kind")
                   or f"source_{index}")
        raw_cutoff = raw_source.get("cutoff")
        if raw_cutoff in (None, ""):
            raw_cutoff = raw_source.get("trainingCutoff")
        if raw_cutoff in (None, ""):
            raw_cutoff = raw_source.get("fitInformationCutoff")
        entry = {"name": name, "cutoff": None, "cutoffBoundary": None,
                 "cutoffLatestAllowed": None,
                 "maxInputAvailability": None,
                 "maxInputAvailabilityBoundary": None,
                 "maxInputLatestAllowed": None,
                 "effectiveBoundary": None, "dateOnly": False,
                 "errors": []}
        boundaries = []
        if raw_cutoff in (None, ""):
            entry["errors"].append("missing_source_fit_cutoff")
            blockers.append(f"{name}:missing_source_fit_cutoff")
        else:
            try:
                resolved = resolve_evidence_cutoff(
                    raw_cutoff, label=f"{name} fit cutoff",
                    require_exact=require_exact)
                entry["cutoff"] = resolved["value"]
                entry["cutoffBoundary"] = resolved["boundary"]
                entry["cutoffLatestAllowed"] = resolved[
                    "latestAllowedAvailability"]
                entry["dateOnly"] = bool(
                    entry["dateOnly"] or resolved["dateOnly"])
                boundaries.append((replay.parse_timestamp(
                    resolved["boundary"]), resolved["boundary"], "fitCutoff"))
            except ComposerEvidenceError as error:
                entry["errors"].append(error.code)
                blockers.append(f"{name}:{error.code}")
        max_input = raw_source.get("maxInputAvailability")
        if max_input not in (None, ""):
            try:
                if replay._is_date_only_cutoff(max_input):
                    resolved_avail = replay.resolve_cutoff(
                        max_input, label=f"{name} maxInputAvailability")
                    if require_exact:
                        raise ComposerEvidenceError(
                            f"{name} maxInputAvailability is date-only",
                            code="date_only_max_input_availability")
                    avail_boundary = resolved_avail[
                        "latestAllowedInputAvailability"]
                    avail_value = resolved_avail["value"]
                    avail_date_only = True
                else:
                    avail_value = replay.canonical_timestamp(
                        max_input, label=f"{name} maxInputAvailability")
                    avail_boundary = avail_value
                    avail_date_only = False
                entry["maxInputAvailability"] = avail_value
                entry["maxInputAvailabilityBoundary"] = avail_boundary
                entry["maxInputLatestAllowed"] = (
                    avail_boundary if avail_date_only else avail_value)
                entry["dateOnly"] = bool(
                    entry["dateOnly"] or avail_date_only)
                boundaries.append((
                    replay.parse_timestamp(avail_boundary), avail_boundary,
                    "maxInputAvailability"))
            except (ComposerEvidenceError, TypeError, ValueError) as error:
                code = getattr(error, "code", "invalid_max_input_availability")
                entry["errors"].append(code)
                blockers.append(f"{name}:{code}")
        if boundaries:
            boundaries.sort(key=lambda item: (item[0], item[2], item[1]))
            earliest = boundaries[0]
            entry["effectiveBoundary"] = earliest[1]
            entry["effectiveBoundarySource"] = earliest[2]
            entry["effectiveBoundaryBoundary"] = earliest[0].isoformat()
        resolved_sources.append(entry)
    valid = bool(resolved_sources) and not blockers and all(
        entry["effectiveBoundary"] for entry in resolved_sources)
    effective = None
    if valid:
        ordered = sorted(
            resolved_sources,
            key=lambda entry: (replay.parse_timestamp(entry["effectiveBoundary"]),
                               entry["name"]))
        winner = ordered[0]
        effective = {
            "value": winner["cutoff"] if winner["effectiveBoundarySource"] == "fitCutoff"
            else winner["maxInputAvailability"],
            "latestAllowedAvailability": (
                winner.get("cutoffLatestAllowed")
                if winner["effectiveBoundarySource"] == "fitCutoff"
                else winner.get("maxInputLatestAllowed")),
            "boundary": winner["effectiveBoundary"],
            "boundaryBoundary": replay.parse_timestamp(
                winner["effectiveBoundary"]).isoformat(),
            "source": winner["name"],
            "sourceBoundaryKind": winner["effectiveBoundarySource"],
            "dateOnly": bool(any(entry["dateOnly"] for entry in resolved_sources)),
            "semantics": "minimum_of_all_selected_source_information_boundaries",
            "inclusiveAtCutoff": True,
            "strictBeforeOrigins": True,
        }
    return {
        "valid": bool(valid),
        "cutoff": effective,
        "sources": resolved_sources,
        "blockers": sorted(set(blockers)),
        "sourceName": winner["name"] if valid else None,
        "sourceCount": len(resolved_sources),
        "dateOnly": bool(any(entry["dateOnly"] for entry in resolved_sources)),
    }


def validate_cutoff_before_origins(cutoff, origins, *, label="cutoff"):
    """Return strict-before validation against every supplied evaluated origin.

    Cutoff eligibility is inclusive at the cutoff instant; every evaluated
    origin must be strictly later (equality is rejected).
    """
    parsed_cutoff = cutoff
    if isinstance(cutoff, dict):
        raw = cutoff.get("boundary") or cutoff.get("value")
        parsed_cutoff = raw
    if parsed_cutoff in (None, ""):
        return {
            "valid": False,
            "checked": False,
            "reason": "missing_cutoff",
            "originCount": 0,
        }
    try:
        cutoff_dt = replay.parse_timestamp(parsed_cutoff)
        cutoff_iso = cutoff_dt.isoformat()
    except (TypeError, ValueError):
        return {
            "valid": False,
            "checked": False,
            "reason": "invalid_cutoff",
            "originCount": 0,
        }
    normalized = []
    failures = []
    for index, origin in enumerate(origins or ()):
        if origin in (None, ""):
            failures.append({"index": index, "reason": "missing_origin"})
            continue
        try:
            origin_iso = replay.canonical_origin(origin)
            origin_dt = replay.parse_timestamp(origin_iso)
        except (TypeError, ValueError):
            failures.append({"index": index, "raw": str(origin),
                             "reason": "invalid_origin"})
            continue
        normalized.append((origin_dt, origin_iso))
        if origin_dt <= cutoff_dt:
            failures.append({
                "index": index, "origin": origin_iso,
                "reason": ("same_origin_equality"
                           if origin_dt == cutoff_dt
                           else "origin_before_cutoff"),
            })
    if not normalized:
        return {
            "valid": False,
            "checked": False,
            "reason": "no_evaluated_origins",
            "cutoff": cutoff_iso,
            "originCount": 0,
            "failures": failures,
        }
    normalized.sort(key=lambda item: (item[0], item[1]))
    earliest_dt, earliest_iso = normalized[0]
    return {
        "valid": not failures and cutoff_dt < earliest_dt,
        "checked": True,
        "reason": None if (not failures and cutoff_dt < earliest_dt) else (
            failures[0]["reason"] if failures else "origin_not_after_cutoff"),
        "cutoff": cutoff_iso,
        "cutoffBoundary": cutoff_iso,
        "earliestEvaluatedOrigin": earliest_iso,
        "latestEvaluatedOrigin": normalized[-1][1],
        "originCount": len(normalized),
        "failures": failures,
        "rule": "fit cutoff boundary must be strictly earlier than every evaluated origin",
        "label": str(label),
    }


# ---------------------------------------------------------------------------
# Outcome revision / completion / scoring evidence
def extract_revision_metadata(outcome):
    """Extract explicit revision identity/availability without fabricating it."""
    if not isinstance(outcome, dict):
        return {
            "revisionId": None, "revisionHash": None, "revisionSource": None,
            "knownRaw": None, "availability": classify_availability(None),
            "authoritative": False, "diagnosticOnly": True,
            "conflicts": ["outcome_not_a_mapping"],
        }
    prov = outcome.get("revisionProvenance") if isinstance(
        outcome.get("revisionProvenance"), dict) else {}
    revision_id = None
    for value in (
            outcome.get("revisionId"), outcome.get("outcomeRevisionId"),
            prov.get("revisionId")):
        if value not in (None, ""):
            revision_id = str(value)
            break
    revision_hash = None
    hash_source = None
    hash_candidates = (
        ("outcome", outcome.get("revisionHash")),
        ("outcome", outcome.get("bodySha256")),
        ("outcome", outcome.get("outcomeBodySha256")),
        ("outcome", outcome.get("outcomeRevisionSha256")),
        ("outcome", outcome.get("revisionBodySha256")),
        ("revisionProvenance", prov.get("bodySha256")),
        ("revisionProvenance", prov.get("revisionHash")),
        ("revisionProvenance", prov.get("hash")),
    )
    for source, value in hash_candidates:
        if value not in (None, ""):
            revision_hash = str(value)
            hash_source = source
            break
    revision_source = None
    for value in (
            outcome.get("revisionSource"), prov.get("source"),
            prov.get("revisionSource"), outcome.get("sourceTable")):
        if value not in (None, ""):
            revision_source = str(value)
            break
    known_candidates = []
    for label, value in (
            ("revisionKnownFrom", outcome.get("revisionKnownFrom")),
            ("knownFrom", outcome.get("knownFrom")),
            ("availableFrom", outcome.get("availableFrom")),
            ("revisionAvailableAt", outcome.get("revisionAvailableAt")),
            ("revisionProvenance.knownFrom", prov.get("knownFrom")),
            ("revisionProvenance.availableAt", prov.get("availableAt"))):
        if value not in (None, ""):
            known_candidates.append((label, value))
    known_label = None
    known_raw = None
    conflicts = []
    if known_candidates:
        known_label, known_raw = known_candidates[0]
        primary_info = classify_availability(known_raw)
        primary_canonical = primary_info.get("canonical") or primary_info.get(
            "latestAllowedAvailability")
        for other_label, other_value in known_candidates[1:]:
            other_info = classify_availability(other_value)
            other_canonical = other_info.get("canonical") or other_info.get(
                "latestAllowedAvailability")
            if (primary_canonical and other_canonical
                    and primary_canonical != other_canonical):
                conflicts.append(
                    f"conflicting_observation_timestamps:{known_label}!={other_label}")
            if other_info["availabilityKind"] != "exact_timestamp" and \
                    primary_info["availabilityKind"] == "exact_timestamp":
                conflicts.append(
                    f"non_exact_secondary_observation_timestamp:{other_label}")
    availability = classify_availability(known_raw)
    diagnostic_flag = bool(
        outcome.get("diagnosticOnly") is True
        or outcome.get("diagnostic_only") is True
        or outcome.get("notRealEvidence") is True
        or outcome.get("syntheticOnly") is True)
    authoritative = bool(
        outcome.get("authoritative") is True and not diagnostic_flag)
    return {
        "revisionId": revision_id,
        "revisionHash": revision_hash,
        "revisionHashSource": hash_source,
        "revisionSource": revision_source,
        "knownRaw": known_raw,
        "knownFromField": known_label,
        "availability": availability,
        "authoritative": authoritative,
        "diagnosticOnly": diagnostic_flag,
        "authoritativeFlag": outcome.get("authoritative"),
        "conflicts": sorted(set(conflicts)),
    }


def completion_evidence_ok(outcome, *, completion_check=None, cutoff=None):
    """Check final completion evidence without fabricating missing finals.

    A verified played outcome record from a frozen revision store carries its
    completion through the shared result classifier; explicit pending/stale/
    incomplete/unverified final metadata always fails.  An optional
    ``completion_check`` callable may supply the C09 completion hook.
    """
    if not isinstance(outcome, dict):
        return False, "outcome_not_a_mapping"
    if callable(completion_check):
        try:
            result = completion_check(outcome)
        except TypeError:
            try:
                result = completion_check(outcome, cutoff)
            except Exception as error:
                return False, f"completion_check_error:{type(error).__name__}"
        except Exception as error:
            return False, f"completion_check_error:{type(error).__name__}"
        if isinstance(result, bool):
            if not result:
                return False, "completion_check_rejected"
        elif isinstance(result, dict):
            if result.get("eligibleForGrading") is False or \
                    result.get("blocksScoring") is True:
                return False, "completion_blocked"
            block_kind = str(result.get("blockKind") or "").casefold()
            if block_kind in ("pending", "unavailable"):
                return False, f"completion_block_{block_kind}"
            state = str(result.get("completionState")
                        or result.get("resultState") or "").casefold()
            if state in ("pending_completion", "pending_player_coverage",
                         "pending_other", "stale", "incomplete", "failed",
                         "not_final", "unverified", "legacy_unverified",
                         "missing_final", "unknown_incomplete",
                         "corrupt_contradictory"):
                return False, f"completion_state_{state}"
            if result.get("verified") is False or result.get("ok") is False:
                return False, "completion_check_rejected"
    grading = outcome.get("gradingFinal")
    if isinstance(grading, dict):
        if grading.get("finalVerified") is False:
            return False, "grading_final_not_verified"
        if grading.get("authoritative") is False or \
                grading.get("diagnosticOnly") is True:
            return False, "grading_final_non_authoritative"
        state = str(grading.get("completionState")
                    or grading.get("state") or "").casefold()
        if state in ("pending", "pending_completion", "unavailable", "stale",
                     "incomplete", "failed", "not_final", "unverified"):
            return False, f"grading_final_state_{state}"
        if grading.get("eligibleForGrading") is False or \
                grading.get("blocksScoring") is True:
            return False, "grading_final_blocked"
    for key in ("verifiedCompletion", "completion"):
        block = outcome.get(key)
        if isinstance(block, dict):
            if block.get("eligibleForGrading") is False or \
                    block.get("blocksScoring") is True:
                return False, f"{key}_blocked"
            block_kind = str(block.get("blockKind") or "").casefold()
            if block_kind in ("pending", "unavailable"):
                return False, f"{key}_block_{block_kind}"
            state = str(block.get("completionState") or "").casefold()
            if state in ("pending_completion", "pending_player_coverage",
                         "pending_other", "stale", "incomplete", "failed",
                         "not_final", "unverified"):
                return False, f"{key}_state_{state}"
    state = str(outcome.get("completionState")
                or outcome.get("finalCompletionState") or "").casefold()
    if state in ("pending", "pending_completion", "pending_player_coverage",
                 "unavailable", "stale", "incomplete", "failed", "not_final",
                 "unverified", "legacy_unverified"):
        return False, f"completion_state_{state}"
    result_state = str(outcome.get("resultState") or "").casefold()
    if result_state in ("missing_final", "pending_missing_final",
                        "unknown_incomplete", "corrupt_contradictory"):
        return False, f"result_state_{result_state}"
    if outcome.get("playedVerified") is not True:
        return False, "played_not_verified"
    return True, None


def scoring_config_metadata(scoring_weights):
    """Return exact scoring identity metadata or raise on invalid weights."""
    if not isinstance(scoring_weights, dict) or not scoring_weights:
        raise ComposerEvidenceError(
            "authoritative composed evidence requires explicit scoring weights",
            code="missing_scoring_config")
    weights = dict(scoring_weights)
    try:
        scoring_version = model_module.scoring_version(weights)
        discipline_required = bool(ge.is_discipline_required(weights))
        required_inputs = list(ge.required_scoring_inputs(weights))
    except Exception as error:
        raise ComposerEvidenceError(
            f"invalid scoring configuration: {error}",
            code="invalid_scoring_config") from error
    weights_sha = canonical_sha256(weights)
    return {
        "scoringWeights": weights,
        "scoringVersion": str(scoring_version),
        "scoringWeightsSha256": weights_sha,
        "disciplineRequired": discipline_required,
        "requiredInputs": required_inputs,
        "configVersion": "a17a-scoring-config-1",
    }


def validate_outcome_scoring_identity(outcome, scoring_info, *,
                                      expected_scoring_version=None,
                                      expected_model_version=None,
                                      expected_scope=None, league=None):
    errors = []
    if not isinstance(scoring_info, dict):
        errors.append("missing_scoring_config")
        return errors
    expected_version = str(expected_scoring_version
                           or scoring_info.get("scoringVersion") or "")
    expected_weights_sha = str(scoring_info.get("scoringWeightsSha256") or "")
    if isinstance(outcome, dict):
        declared_version = outcome.get("scoringVersion")
        if declared_version not in (None, "") and expected_version and \
                str(declared_version) != expected_version:
            errors.append("scoring_version_mismatch")
        declared_sha = outcome.get("scoringWeightsSha256")
        if declared_sha in (None, "") and isinstance(outcome.get("scoringConfig"), dict):
            declared_sha = outcome["scoringConfig"].get("scoringWeightsSha256")
        if declared_sha in (None, "") and isinstance(outcome.get("scoring"), dict):
            declared_sha = outcome["scoring"].get("scoringWeightsSha256")
        if declared_sha not in (None, "") and expected_weights_sha and \
                str(declared_sha) != expected_weights_sha:
            errors.append("scoring_config_hash_mismatch")
        weights_declared = None
        for key in ("scoringWeights", "weights"):
            if isinstance(outcome.get(key), dict):
                weights_declared = outcome.get(key)
                break
        if weights_declared is None and isinstance(outcome.get("scoring"), dict):
            if isinstance(outcome["scoring"].get("weights"), dict):
                weights_declared = outcome["scoring"]["weights"]
        if isinstance(weights_declared, dict) and expected_weights_sha:
            if canonical_sha256(weights_declared) != expected_weights_sha:
                errors.append("scoring_weights_mismatch")
        if expected_model_version not in (None, ""):
            declared_model = None
            for key in ("modelVersion", "trainingModelVersion",
                        "candidateVersion"):
                if outcome.get(key) not in (None, ""):
                    declared_model = str(outcome.get(key))
                    break
            if isinstance(outcome.get("model"), dict) and \
                    outcome["model"].get("modelVersion") not in (None, ""):
                declared_model = declared_model or str(
                    outcome["model"]["modelVersion"])
            if declared_model not in (None, "") and \
                    declared_model != str(expected_model_version):
                errors.append("model_version_mismatch")
            if declared_model in (None, "") and expected_model_version not in (
                    None, "", "unspecified"):
                # Direct outcome rows are data revisions, not model outputs;
                # a supplied expected model only rejects conflicting claims.
                pass
        if league not in (None, "") and outcome.get("league") not in (None, ""):
            if str(outcome.get("league")) != str(league):
                errors.append("league_scope_mismatch")
        if isinstance(expected_scope, dict):
            exp_league = expected_scope.get("leagueId") or expected_scope.get("league")
            if exp_league not in (None, "") and \
                    outcome.get("league") not in (None, "") and \
                    str(outcome.get("league")) != str(exp_league):
                errors.append("scope_league_mismatch")
            exp_season = expected_scope.get("season")
            if exp_season not in (None, ""):
                declared_season = outcome.get("season")
                if declared_season in (None, ""):
                    target_day = str(outcome.get("targetDate") or "")[:10]
                    if target_day:
                        try:
                            declared_season = mf.season_for_date(target_day)
                        except Exception:
                            declared_season = None
                if declared_season not in (None, "") and \
                        str(declared_season) != str(exp_season):
                    errors.append("scope_season_mismatch")
    return sorted(set(errors))


def validate_authoritative_outcome(outcome, *, scoring_info, cutoff=None,
                                   require_revision_identity=True,
                                   require_hash=True,
                                   expected_scoring_version=None,
                                   expected_model_version=None,
                                   expected_scope=None, league=None,
                                   completion_check=None,
                                   allow_fixture=False):
    """Validate one outcome row as authoritative earlier evidence.

    Returns ``(valid, reasons, metadata)``.  Never mutates or fabricates
    revision identity/hash/timestamp evidence.
    """
    reasons = []
    if not isinstance(outcome, dict):
        return False, ["outcome_not_a_mapping"], {}
    for field in ("outcomeId", "gameId", "playerId", "targetDate"):
        if outcome.get(field) in (None, ""):
            reasons.append(f"missing_identity:{field}")
    target_day = str(outcome.get("targetDate") or "")[:10]
    game_id = outcome.get("gameId")
    player_id = outcome.get("playerId")
    outcome_id_value = str(outcome.get("outcomeId") or "")
    if target_day and game_id not in (None, "") and player_id not in (
            None, "") and outcome_id_value:
        try:
            canonical_oid = mf.outcome_id(target_day, game_id, player_id)
        except Exception:
            canonical_oid = None
        if canonical_oid and outcome_id_value != canonical_oid:
            reasons.append("outcome_identity_mismatch")
    markers = collect_fixture_markers(outcome, root_label="outcome")
    if markers and not allow_fixture:
        reasons.append("fixture_marker_rejected")
    if outcome.get("diagnosticOnly") is True or outcome.get("notRealEvidence") is True:
        reasons.append("diagnostic_only_outcome")
    revision = extract_revision_metadata(outcome)
    if revision["conflicts"]:
        reasons.extend(revision["conflicts"])
    if require_revision_identity and not revision["revisionId"]:
        reasons.append("missing_revision_identity")
    if require_hash and not revision["revisionHash"]:
        reasons.append("missing_outcome_revision_hash")
    if not revision["authoritative"]:
        reasons.append("missing_authoritative_binding")
    availability = revision["availability"]
    if availability["availabilityKind"] == "date_only":
        reasons.append("date_only_observation_timestamp")
    elif availability["availabilityKind"] == "unknown":
        reasons.append("missing_observation_timestamp")
    elif availability["availabilityKind"] == "invalid":
        reasons.append("invalid_observation_timestamp")
    else:
        if cutoff is not None:
            try:
                cutoff_info = resolve_evidence_cutoff(
                    cutoff, label="outcome fit cutoff", require_exact=False)
                if availability["canonical"] > cutoff_info["latestAllowedAvailability"]:
                    reasons.append("outcome_after_fit_cutoff")
            except ComposerEvidenceError:
                reasons.append("invalid_fit_cutoff")
    completion_ok, completion_reason = completion_evidence_ok(
        outcome, completion_check=completion_check, cutoff=cutoff)
    if not completion_ok:
        reasons.append(completion_reason or "completion_unverified")
    scoring_errors = validate_outcome_scoring_identity(
        outcome, scoring_info,
        expected_scoring_version=expected_scoring_version,
        expected_model_version=expected_model_version,
        expected_scope=expected_scope, league=league)
    reasons.extend(scoring_errors)
    try:
        classification = mf.outcome_evidence(outcome, scoring_info["scoringWeights"])
        evidence_summary = ge.evidence_summary(classification)
        if not ge.is_authoritative_played(classification):
            scoring_reason = (
                evidence_summary.get("scoringReason")
                or evidence_summary.get("reason")
                or "non_authoritative_scoring_evidence")
            reasons.append(f"non_authoritative_scoring_evidence:{scoring_reason}")
        if scoring_info.get("disciplineRequired") and \
                outcome.get("disciplineVerified") is not True:
            # Explicit discipline requirement under active league weights.
            reasons.append("unverified_required_discipline")
    except Exception as error:
        evidence_summary = None
        reasons.append(f"scoring_classification_error:{type(error).__name__}")
    meta = {
        "revision": revision,
        "availability": availability,
        "fixtureMarkers": markers,
        "evidenceSummary": evidence_summary,
        "classificationAuthoritative": bool(
            evidence_summary and evidence_summary.get("authoritativeEligible")),
        "completionVerified": bool(completion_ok),
    }
    return not reasons, sorted(set(reasons)), meta


def outcome_store_skeleton(source):
    """Return ``(store, outcome_identity_skeleton_map)`` for a revision source.

    Supports an ``OutcomeRevisionStore`` (or any object exposing
    ``resolve_as_of``), raw row collections, dict row sources and SQLite
    connections.  Skeleton entries carry only canonical identity keys so the
    actual earlier revision body is always resolved from the store as-of
    cutoff, never taken from a current outcome map.
    """
    if source is None:
        return None, {}
    if hasattr(source, "resolve_as_of"):
        store = source
        revisions = (store.all_revisions()
                     if callable(getattr(store, "all_revisions", None))
                     else [])
    elif hasattr(source, "execute"):
        try:
            store = mf.OutcomeRevisionStore(source)
        except Exception:
            return None, {}
        revisions = store.all_revisions()
    elif isinstance(source, dict) and (
            "rows" in source or "appearances" in source
            or "appearance_revisions" in source):
        try:
            store = mf.OutcomeRevisionStore(source)
        except Exception:
            return None, {}
        revisions = store.all_revisions()
    elif isinstance(source, (list, tuple)):
        try:
            store = mf.OutcomeRevisionStore({"rows": list(source)})
        except Exception:
            return None, {}
        revisions = store.all_revisions()
    else:
        return None, {}
    skeletons = {}
    for rev in revisions:
        if not isinstance(rev, dict):
            continue
        target = str(rev.get("targetDate") or "")[:10]
        game = rev.get("gameId")
        player = rev.get("playerId")
        oid = rev.get("outcomeId")
        if oid in (None, "") and target and game not in (None, "") and \
                player not in (None, ""):
            try:
                oid = mf.outcome_id(target, game, player)
            except Exception:
                oid = None
        if oid in (None, "") or str(oid) in skeletons:
            continue
        skeletons[str(oid)] = {
            "outcomeId": str(oid), "gameId": game, "playerId": player,
            "targetDate": target,
        }
    return store, skeletons


def resolve_outcome_from_revision_store(store, identity, *, cutoff, league=None,
                                        season=None, require_authoritative=True):
    """Resolve an actual earlier outcome revision from a frozen store.

    ``identity`` may be an outcome mapping or a mapping with ``gameId``/
    ``playerId``/``targetDate``.  The revision store selected revision at the
    cutoff is returned (never the latest corrected row in a current map).
    """
    if store is None:
        return None, {"resolved": False, "reason": "missing_revision_store"}
    if not isinstance(identity, dict):
        identity = {}
    target_day = str(identity.get("targetDate")
                     or identity.get("date") or "")[:10]
    game = identity.get("gameId") or identity.get("game")
    player = identity.get("playerId") or identity.get("player")
    if not target_day or game in (None, "") or player in (None, ""):
        return None, {"resolved": False, "reason": "missing_outcome_identity",
                      "authoritative": False, "externalVerified": False}
    # Accept OutcomeRevisionStore or raw row/DB sources.
    outcome_store = store
    if not hasattr(outcome_store, "resolve_as_of"):
        try:
            outcome_store = mf.OutcomeRevisionStore(store)
        except Exception as error:
            return None, {"resolved": False,
                          "reason": f"revision_store_invalid:{type(error).__name__}",
                          "authoritative": False, "externalVerified": False}
    try:
        resolved = outcome_store.resolve_as_of(
            str(game), str(player), target_day, cutoff,
            league=league, season=season,
            require_authoritative=bool(require_authoritative),
            include_diagnostic=not bool(require_authoritative))
    except Exception as error:
        return None, {"resolved": False,
                      "reason": f"revision_resolution_error:{type(error).__name__}",
                      "detail": str(error),
                      "authoritative": False, "externalVerified": False}
    store_external_verified = bool(
        getattr(outcome_store, "authority_eligible", False)
        and not getattr(outcome_store, "source_fixture_markers", None))
    store_authority_reasons = list(
        getattr(outcome_store, "authority_reasons", None) or [])
    if not isinstance(resolved, dict) or resolved.get("status") != "resolved" or \
            not isinstance(resolved.get("outcome"), dict):
        return None, {
            "resolved": False,
            "reason": str((resolved or {}).get("status")
                          or "revision_unavailable"),
            "diagnosticOnly": bool((resolved or {}).get("diagnosticOnly")),
            "authoritative": bool((resolved or {}).get("authoritative")),
            "externalVerified": False,
            "authorityReasons": store_authority_reasons,
        }
    outcome = copy.deepcopy(resolved["outcome"])
    selected = resolved.get("selectedRevision") or {}
    resolved_authoritative = bool(
        resolved.get("authoritative") and not resolved.get("diagnosticOnly")
        and store_external_verified)
    if require_authoritative:
        if not resolved_authoritative:
            return None, {
                "resolved": False,
                "reason": "non_authoritative_revision_selected",
                "authoritative": False,
                "diagnosticOnly": True,
                "externalVerified": False,
                "authorityReasons": sorted(set(
                    store_authority_reasons
                    + list(resolved.get("authorityReasons") or [])
                    + list(outcome.get("authorityReasons") or [])
                    + ["revision_not_externally_verified"]))
                or ["revision_not_externally_verified"],
            }
        if selected.get("dateOnly") or not selected.get("availableAt"):
            return None, {
                "resolved": False,
                "reason": "date_only_or_missing_revision_availability",
                "authoritative": False,
                "diagnosticOnly": True,
                "externalVerified": False,
            }
    return outcome, {
        "resolved": True,
        "authoritative": bool(resolved_authoritative),
        "diagnosticOnly": bool(not resolved_authoritative),
        "externalVerified": bool(store_external_verified),
        "externalVerification": copy.deepcopy(
            getattr(outcome_store, "external_verification", None)),
        "sourceBasis": getattr(outcome_store, "source_basis", None),
        "authorityReasons": store_authority_reasons,
        "resolutionSource": "frozen_outcome_revision_store_as_of_cutoff",
        "selectionBasis": resolved.get("selectionBasis"),
        "cutoff": resolved.get("cutoff"),
        "cutoffBoundary": resolved.get("cutoffBoundary"),
        "selectedRevision": copy.deepcopy(selected),
        "revisionKnownFrom": selected.get("availableAt"),
        "revisionId": selected.get("revisionId")
        or outcome.get("revisionId"),
        "revisionHash": selected.get("bodySha256")
        or (outcome.get("revisionProvenance") or {}).get("bodySha256"),
        "revisionSource": selected.get("source")
        or outcome.get("revisionSource"),
        "candidateCount": resolved.get("candidateCount"),
        "laterCorrectionExcluded": bool(resolved.get("laterCorrectionExcluded")),
        "excludedFutureRevisionIds": list(
            resolved.get("excludedFutureRevisionIds") or []),
        "excludedSupersededRevisionIds": list(
            resolved.get("excludedSupersededRevisionIds") or []),
        "storeDigest": getattr(outcome_store, "digest", None),
    }


# ---------------------------------------------------------------------------
# D23 independent donor-source resolution/verification
def _parse_canonical_outcome_identity(outcome_id_value=None, *,
                                      target_date=None, game_id=None,
                                      player_id=None):
    oid = str(outcome_id_value or "")
    parts = oid.split("|")
    parsed = {}
    if len(parts) == 3 and parts[0] and parts[1] and parts[2]:
        parsed = {"targetDate": parts[0][:10], "gameId": parts[1],
                  "playerId": parts[2]}
    target = str(target_date or parsed.get("targetDate") or "")[:10]
    game = str(game_id if game_id not in (None, "")
               else parsed.get("gameId") or "")
    player = str(player_id if player_id not in (None, "")
                 else parsed.get("playerId") or "")
    canonical = (mf.outcome_id(target, game, player)
                 if target and game and player else None)
    return {
        "outcomeId": oid or canonical,
        "targetDate": target or None,
        "gameId": game or None,
        "playerId": player or None,
        "canonicalOutcomeId": canonical,
        "parsedFromOutcomeId": bool(parsed),
    }


def _source_manifest_rows(manifest):
    rows = []
    for raw in manifest.get("entries") or ():
        if not isinstance(raw, dict):
            continue
        row = copy.deepcopy(raw.get("rowBody") or {})
        if not isinstance(row, dict):
            continue
        row.setdefault("game", raw.get("gameId"))
        row.setdefault("player", raw.get("playerId"))
        row.setdefault("date", raw.get("targetDate"))
        row["sourceTable"] = raw.get("sourceTable") or "appearance_revisions"
        if raw.get("knownFromRaw") not in (None, ""):
            row["known_from"] = raw.get("knownFromRaw")
        if raw.get("knownUntilRaw") not in (None, ""):
            row["known_until"] = raw.get("knownUntilRaw")
        row["current"] = bool(raw.get("current"))
        rows.append(row)
    return rows


def _resolve_retained_source_store(source):
    if source is None:
        return None, None
    if hasattr(source, "resolve_as_of"):
        return source, None
    if isinstance(source, dict):
        if source.get("manifestVersion") == \
                mf.TRAINING_LABEL_SOURCE_MANIFEST_VERSION:
            rows = _source_manifest_rows(source)
            if not rows:
                return None, "revision_source_manifest_empty"
            try:
                return mf.OutcomeRevisionStore({"rows": rows}), None
            except Exception as error:
                return None, f"revision_source_invalid:{type(error).__name__}"
        try:
            return mf.OutcomeRevisionStore(source), None
        except Exception as error:
            return None, f"revision_source_invalid:{type(error).__name__}"
    try:
        store, _skeleton = outcome_store_skeleton(source)
        if store is not None and hasattr(store, "resolve_as_of"):
            return store, None
    except Exception as error:
        return None, f"revision_source_invalid:{type(error).__name__}"
    try:
        store = mf.OutcomeRevisionStore(source)
        if hasattr(store, "resolve_as_of"):
            return store, None
    except Exception as error:
        return None, f"revision_source_invalid:{type(error).__name__}"
    return None, "revision_source_unsupported"


def _source_store_summary(store):
    if store is None:
        return None
    summary = None
    if callable(getattr(store, "summary", None)):
        try:
            summary = store.summary()
        except Exception:
            summary = None
    if not isinstance(summary, dict):
        summary = {}
    compact = {}
    for key in ("sourceKind", "sourceEvidenceKind", "sourceFixtureMarkers",
                "revisionCount", "currentRowCount",
                "historicalRevisionRowCount", "distinctOutcomeKeys", "digest",
                "revisionContractVersion",
                "trainingLabelSourceContractVersion"):
        if key in summary:
            compact[key] = copy.deepcopy(summary[key])
    compact.setdefault("sourceKind", getattr(store, "source_kind", None))
    compact.setdefault("digest", getattr(store, "digest", None))
    compact.setdefault(
        "revisionCount", len(getattr(store, "revisions", []) or []))
    return compact


def _preverified_source_verdict(raw_source):
    if raw_source is None:
        return None
    candidates = []
    if isinstance(raw_source, dict):
        for key in ("sourceVerification", "donorSourceVerification",
                    "externalVerification", "verification"):
            value = raw_source.get(key)
            if isinstance(value, dict):
                candidates.append(value)
    else:
        for attr in ("source_verification", "donor_source_verification",
                     "external_verification", "verification",
                     "source_manifest_validation"):
            value = getattr(raw_source, attr, None)
            if isinstance(value, dict):
                candidates.append(value)
    for candidate in candidates:
        if candidate.get("externalVerified") is True or \
                candidate.get("independentVerified") is True:
            return candidate
    return None


def _call_donor_source_verifier(verifier, request):
    if verifier is None:
        return None, "missing_source_verifier"
    target = verifier
    if not callable(target):
        verify_method = getattr(target, "verify", None)
        if callable(verify_method):
            target = verify_method
    if not callable(target):
        return None, "donor_source_verifier_not_callable"
    try:
        try:
            sig = inspect.signature(target)
        except (TypeError, ValueError):
            sig = None
        if sig is not None:
            params = list(sig.parameters.values())
            names = {p.name for p in params}
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
                return target(**request), None
            if "request" in names and len(params) == 1:
                return target(request), None
            matched = {name: request[name] for name in names
                       if name in request}
            unmatched = [p for p in params if p.name not in matched]
            if matched and not any(
                    p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                               inspect.Parameter.VAR_POSITIONAL)
                    or p.default is inspect.Parameter.empty
                    for p in unmatched):
                return target(**matched), None
            positional = [p for p in params if p.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD)]
            if len(positional) == 1 and len(params) == 1:
                return target(request), None
        return target(request), None
    except Exception as error:
        return None, f"donor_source_verifier_error:{type(error).__name__}"


def _source_verification_base(**overrides):
    base = {
        "contractVersion": DONOR_SOURCE_VERIFICATION_CONTRACT_VERSION,
        "verified": False,
        "externalVerified": False,
        "flagVerified": False,
        "reviewableBinding": False,
        "method": None,
        "sourceDigest": None,
        "verifiedRevisionIds": None,
        "records": None,
        "outcomes": None,
        "blockers": [],
        "reason": None,
        "verifierInvoked": False,
        "preverifiedSourceDisposition": False,
    }
    base.update(overrides)
    return base


def _normalize_source_verdict(verdict, *, missing_reason=None):
    if verdict is None:
        reason = missing_reason or "missing_independent_donor_source_verification"
        return _source_verification_base(blockers=[reason], reason=reason)
    if not isinstance(verdict, dict):
        return _source_verification_base(
            blockers=["donor_source_verifier_result_invalid"],
            reason="donor_source_verifier_result_invalid")
    blockers = []
    if isinstance(verdict.get("blockers"), (list, tuple, set)):
        blockers.extend(str(item) for item in verdict.get("blockers") if item)
    flag = verdict.get("independentVerified")
    if flag is None:
        flag = verdict.get("verified")
    flag_ok = bool(flag)
    if verdict.get("fixtureOnly") is True or \
            verdict.get("syntheticOnly") is True or \
            verdict.get("diagnosticOnly") is True:
        flag_ok = False
        blockers.append("donor_source_verification_fixture_or_diagnostic")
    method = str(verdict.get("method")
                 or verdict.get("verificationMethod") or "").strip()
    low = method.casefold()
    method_ok = bool(method) and "unverified" not in low and \
        not low.startswith("self") and "self_comparison" not in low and \
        "self-comparison" not in low
    if not method_ok:
        blockers.append("donor_source_verification_method_invalid")
    records = verdict.get("entries")
    if not isinstance(records, (list, tuple)):
        records = verdict.get("records")
    if not isinstance(records, (list, tuple)):
        records = verdict.get("verifiedRevisions")
    if not isinstance(records, (list, tuple)):
        records = verdict.get("resolvedEntries")
    outcomes = verdict.get("outcomes")
    if not isinstance(outcomes, dict):
        outcomes = verdict.get("verifiedOutcomes")
    if not isinstance(outcomes, dict):
        outcomes = None
    source_digest = None
    for key in ("sourceDigest", "retainedSourceDigest", "storeDigest",
                "sourceManifestSha256", "artifactDigest"):
        if verdict.get(key) not in (None, ""):
            source_digest = str(verdict[key])
            break
    verified_ids = verdict.get("verifiedRevisionIds")
    if isinstance(verified_ids, (list, tuple, set)):
        verified_ids = sorted(str(item) for item in verified_ids)
    elif verified_ids not in (None, ""):
        verified_ids = [str(verified_ids)]
    else:
        verified_ids = None
    reviewable = bool(
        (isinstance(records, (list, tuple)) and len(records) > 0)
        or (outcomes is not None and len(outcomes) > 0)
        or (source_digest and verified_ids))
    if not reviewable:
        blockers.append("donor_source_verification_not_reviewable")
    verifier_reason = verdict.get("reason")
    if not flag_ok:
        blockers.append("donor_source_verifier_rejected")
    verified = bool(flag_ok and method_ok and reviewable and not blockers)
    unique_blockers = sorted(set(blockers))
    return _source_verification_base(
        verified=verified,
        externalVerified=verified,
        flagVerified=bool(flag_ok),
        reviewableBinding=reviewable,
        method=method or None,
        sourceDigest=source_digest,
        verifiedRevisionIds=verified_ids,
        records=(copy.deepcopy(list(records))
                 if isinstance(records, (list, tuple)) else None),
        outcomes=(copy.deepcopy(outcomes)
                  if isinstance(outcomes, dict) else None),
        blockers=unique_blockers,
        reason=(str(verifier_reason)
                if verifier_reason not in (None, "") and not verified
                else (unique_blockers[0] if unique_blockers else None)),
    )


def _validate_verdict_against_entries(normalized, *, entries,
                                      resolved_entries, source_store):
    blockers = list(normalized.get("blockers") or [])
    if not normalized.get("verified"):
        if blockers:
            normalized["blockers"] = sorted(set(blockers))
            normalized["reason"] = (normalized.get("reason")
                                    or normalized["blockers"][0])
        return normalized
    store_digest = getattr(source_store, "digest", None) \
        if source_store is not None else None
    source_digest = normalized.get("sourceDigest")
    if source_digest and store_digest and \
            str(source_digest) != str(store_digest):
        blockers.append("donor_source_digest_mismatch")
    records = normalized.get("records")
    outcomes = normalized.get("outcomes")
    verified_ids = normalized.get("verifiedRevisionIds")
    entry_list = [item for item in (entries or ())
                  if isinstance(item, dict)]
    resolved_map = resolved_entries if isinstance(resolved_entries, dict) \
        else {}

    def _entry_rev(entry):
        rev_id = entry.get("revisionId")
        if not rev_id and isinstance(entry.get("revisionProvenance"), dict):
            rev_id = entry["revisionProvenance"].get("revisionId")
        rev_hash = _manifest_entry_hash(entry)
        return (str(rev_id) if rev_id not in (None, "") else None,
                str(rev_hash) if rev_hash not in (None, "") else None)

    if records is not None:
        by_id = {}
        for rec in records:
            if not isinstance(rec, dict):
                continue
            oid = rec.get("outcomeId")
            if oid in (None, ""):
                oid = rec.get("id")
            if oid not in (None, ""):
                by_id[str(oid)] = rec
        for entry in entry_list:
            oid = str(entry.get("outcomeId") or entry.get("id") or "")
            rec = by_id.get(oid)
            if rec is None:
                blockers.append(f"donor_source_verifier_missing_entry:{oid}")
                continue
            exp_rev, exp_hash = _entry_rev(entry)
            rec_rev = rec.get("revisionId")
            rec_hash = _manifest_entry_hash(rec)
            if exp_rev and rec_rev not in (None, "") and \
                    str(rec_rev) != exp_rev:
                blockers.append(
                    f"donor_source_verifier_revision_mismatch:{oid}")
            if exp_hash and rec_hash not in (None, "") and \
                    str(rec_hash) != exp_hash:
                blockers.append(
                    f"donor_source_verifier_hash_mismatch:{oid}")
        for oid, resolved in resolved_map.items():
            if not isinstance(resolved, dict) or not resolved:
                continue
            rec = by_id.get(str(oid))
            if rec is None:
                blockers.append(
                    f"donor_source_verifier_missing_resolved_entry:{oid}")
                continue
            exp_hash = resolved.get("revisionHash")
            rec_hash = _manifest_entry_hash(rec)
            if exp_hash and rec_hash not in (None, "") and \
                    str(rec_hash) != str(exp_hash):
                blockers.append(
                    f"donor_source_verifier_resolved_hash_mismatch:{oid}")
            rec_rev = rec.get("revisionId")
            if resolved.get("revisionId") and rec_rev not in (None, "") and \
                    str(rec_rev) != str(resolved["revisionId"]):
                blockers.append(
                    f"donor_source_verifier_resolved_revision_mismatch:{oid}")
    elif outcomes is not None:
        outcome_ids = {str(key) for key in outcomes}
        for entry in entry_list:
            oid = str(entry.get("outcomeId") or entry.get("id") or "")
            if oid not in outcome_ids:
                blockers.append(f"donor_source_verifier_missing_entry:{oid}")
        for oid, outcome in outcomes.items():
            if not isinstance(outcome, dict):
                continue
            resolved = resolved_map.get(str(oid))
            if isinstance(resolved, dict) and resolved:
                exp_hash = resolved.get("revisionHash")
                if exp_hash and not _outcome_hash_matches(outcome, exp_hash):
                    blockers.append(
                        f"donor_source_verifier_hash_mismatch:{oid}")
    elif verified_ids is not None:
        id_set = set(str(item) for item in verified_ids)
        for entry in entry_list:
            exp_rev, _exp_hash = _entry_rev(entry)
            oid = str(entry.get("outcomeId") or entry.get("id") or "")
            if exp_rev and exp_rev not in id_set:
                blockers.append(
                    f"donor_source_verifier_missing_revision:{oid}")
    else:
        blockers.append("donor_source_verification_not_reviewable")
    if blockers:
        normalized["verified"] = False
        normalized["externalVerified"] = False
        normalized["blockers"] = sorted(set(blockers))
        normalized["reason"] = normalized["blockers"][0]
    return normalized


def donor_source_record(outcome_id, outcome, *, identity=None,
                        resolution=None):
    """Compact reviewable record for donor source verification requests."""
    if not isinstance(outcome, dict):
        return None
    identity = identity if isinstance(identity, dict) else {}
    resolution = resolution if isinstance(resolution, dict) else {}
    meta = extract_revision_metadata(outcome)
    prov = (outcome.get("revisionProvenance")
            if isinstance(outcome.get("revisionProvenance"), dict) else {})
    availability = meta.get("availability") or {}
    return {
        "outcomeId": str(outcome.get("outcomeId") or outcome_id or ""),
        "targetDate": str(outcome.get("targetDate")
                          or identity.get("targetDate") or "")[:10] or None,
        "gameId": (outcome.get("gameId")
                   if outcome.get("gameId") not in (None, "")
                   else identity.get("gameId")),
        "playerId": (outcome.get("playerId")
                     if outcome.get("playerId") not in (None, "")
                     else identity.get("playerId")),
        "revisionId": meta.get("revisionId") or resolution.get("revisionId"),
        "revisionHash": (meta.get("revisionHash")
                         or resolution.get("revisionHash")),
        "revisionSource": (meta.get("revisionSource")
                           or resolution.get("revisionSource")),
        "revisionKnownFrom": (meta.get("knownRaw")
                              or resolution.get("revisionKnownFrom")),
        "availabilityKind": availability.get("availabilityKind"),
        "sourceObservationId": (outcome.get("sourceObservationId")
                                or prov.get("sourceObservationId")),
        "lineSha256": canonical_sha256(outcome.get("boxScore") or {}),
        "minutes": outcome.get("minutes"),
    }


def verify_donor_revision_source(
        *, retained_source=None, revision_store=None, verifier=None,
        source_verifier=None, donor_verifier=None, manifest=None,
        entries=None, resolved_entries=None, cutoff=None, scope=None,
        scoring_info=None, require_authoritative=False):
    """Establish whether a donor revision source/verifier has strict authority.

    Structural resolution from a caller-supplied raw outcomes map or embedded
    manifest body is never sufficient: strict authority requires an explicit
    trusted verifier with a reviewable per-entry binding (or a source object
    carrying an external verification disposition from the D02 contract).
    """
    raw_source = retained_source if retained_source is not None \
        else revision_store
    store, source_error = _resolve_retained_source_store(raw_source)
    blockers = []
    if source_error:
        blockers.append(source_error)
    verifier_obj = None
    for candidate in (source_verifier, verifier, donor_verifier):
        if candidate is not None:
            verifier_obj = candidate
            break
    scoring_summary = None
    if isinstance(scoring_info, dict):
        scoring_summary = {
            key: scoring_info.get(key)
            for key in ("scoringVersion", "scoringWeightsSha256",
                        "disciplineRequired")
            if key in scoring_info}
    request = {
        "contractVersion": DONOR_SOURCE_VERIFICATION_CONTRACT_VERSION,
        "manifest": manifest,
        "entries": copy.deepcopy(list(entries or ())),
        "resolvedEntries": copy.deepcopy(resolved_entries or {}),
        "source": store,
        "retainedSource": raw_source,
        "sourceKind": (getattr(store, "source_kind", None)
                       if store is not None else None),
        "sourceSummary": _source_store_summary(store),
        "sourceDigest": (getattr(store, "digest", None)
                         if store is not None else None),
        "cutoff": cutoff,
        "scope": copy.deepcopy(scope or {}),
        "scoringConfig": scoring_summary,
        "requireAuthoritative": bool(require_authoritative),
    }
    if verifier_obj is not None:
        verdict, verr = _call_donor_source_verifier(verifier_obj, request)
        if verr:
            blockers.append(verr)
            normalized = _normalize_source_verdict(None, missing_reason=verr)
            normalized["blockers"] = sorted(set([verr]))
            normalized["reason"] = verr
            normalized["verifierInvoked"] = True
        else:
            normalized = _normalize_source_verdict(verdict)
            normalized["verifierInvoked"] = True
    else:
        pre = _preverified_source_verdict(raw_source)
        if pre is not None:
            normalized = _normalize_source_verdict(pre)
            normalized["preverifiedSourceDisposition"] = True
        else:
            if raw_source is None:
                missing_reason = "missing_independent_donor_source"
            elif store is None:
                missing_reason = (source_error
                                  or "missing_retained_donor_source")
            else:
                missing_reason = \
                    "missing_independent_donor_source_verification"
            normalized = _normalize_source_verdict(
                None, missing_reason=missing_reason)
    if store is None:
        missing_source = ("missing_independent_donor_source"
                          if raw_source is None
                          else (source_error
                                or "missing_retained_donor_source"))
        blockers.append(missing_source)
        normalized["verified"] = False
        normalized["externalVerified"] = False
        normalized["blockers"] = sorted(set(
            list(normalized.get("blockers") or []) + blockers))
        normalized["reason"] = normalized["blockers"][0]
    else:
        source_kind = normalize_evidence_kind(
            getattr(store, "source_evidence_kind", None))
        source_markers = list(
            getattr(store, "source_fixture_markers", None) or [])
        if require_authoritative and (
                source_markers or source_kind in (
                    "synthetic_fixture", "contract_fixture",
                    "diagnostic_fixture")):
            blockers.append("fixture_source_cannot_supply_authority")
            normalized["verified"] = False
            normalized["externalVerified"] = False
        if blockers:
            normalized["verified"] = False
            normalized["externalVerified"] = False
            normalized["blockers"] = sorted(set(
                list(normalized.get("blockers") or []) + blockers))
            normalized["reason"] = normalized["blockers"][0]
        if normalized.get("verified"):
            normalized = _validate_verdict_against_entries(
                normalized, entries=entries if entries is not None else [],
                resolved_entries=resolved_entries, source_store=store)
    return {
        "store": store,
        "rawSource": raw_source,
        "verified": bool(normalized.get("verified")),
        "verification": normalized,
        "blockers": sorted(set(normalized.get("blockers") or [])),
        "sourceSummary": request.get("sourceSummary"),
        "sourceDigest": request.get("sourceDigest"),
    }


def compact_source_verification(verification):
    if not isinstance(verification, dict):
        return None
    keys = (
        "contractVersion", "verified", "externalVerified", "flagVerified",
        "reviewableBinding", "method", "sourceDigest",
        "verifiedRevisionIds", "blockers", "reason", "verifierInvoked",
        "preverifiedSourceDisposition",
    )
    compact = {}
    for key in keys:
        if key not in verification:
            continue
        value = verification[key]
        if isinstance(value, (list, dict)):
            compact[key] = copy.deepcopy(value)
        elif value is not None:
            compact[key] = value
    compact["verified"] = bool(verification.get("verified"))
    compact["externalVerified"] = bool(verification.get("externalVerified"))
    return compact


def _diagnostic_manifest_outcome(embedded, *, outcome_id, entry, known_info,
                                 resolution_source):
    resolved = copy.deepcopy(embedded)
    revision = extract_revision_metadata(embedded)
    resolved["outcomeId"] = str(embedded.get("outcomeId") or outcome_id)
    resolved["revisionId"] = str(
        entry.get("revisionId") or revision.get("revisionId")
        or f"manifest:{outcome_id}")
    resolved["revisionHash"] = str(
        _manifest_entry_hash(entry) or revision.get("revisionHash") or "")
    resolved["revisionKnownFrom"] = known_info["canonical"]
    resolved["revisionAvailableAt"] = known_info["canonical"]
    resolved["revisionSource"] = str(
        entry.get("revisionSource") or "unverified_donor_manifest_body")
    resolved["authoritative"] = False
    resolved["diagnosticOnly"] = True
    resolved["revisionProvenance"] = {
        "source": resolved["revisionSource"],
        "revisionId": resolved["revisionId"],
        "bodySha256": resolved["revisionHash"],
        "knownFrom": known_info["canonical"],
        "availableAt": known_info["canonical"],
        "authoritative": False,
        "diagnosticOnly": True,
        "resolutionSource": resolution_source,
    }
    resolved["resolutionSource"] = resolution_source
    return resolved


# ---------------------------------------------------------------------------
# Compact donor ledger / identity helpers
def compact_donor_ledger_entry(donor):
    """Build a compact immutable-data-reference ledger entry for one donor."""
    if not isinstance(donor, dict):
        return {}
    line = donor.get("line") if isinstance(donor.get("line"), dict) else {}
    revision = extract_revision_metadata(donor)
    availability = donor.get("availabilityKind")
    if not availability:
        availability = classify_availability(
            donor.get("revisionKnownFrom") or donor.get("knownFrom"))[
                "availabilityKind"]
    outcome_id = donor.get("outcomeId")
    if outcome_id in (None, ""):
        donor_id = str(donor.get("donorId") or "")
        outcome_id = donor_id.split(":", 1)[-1] if ":" in donor_id else donor_id
    return {
        "donorId": str(donor.get("donorId")),
        "outcomeId": str(outcome_id) if outcome_id not in (None, "") else None,
        "revisionId": donor.get("revisionId") or revision.get("revisionId"),
        "revisionHash": (donor.get("revisionHash")
                         or donor.get("bodySha256")
                         or revision.get("revisionHash")),
        "revisionSource": (donor.get("revisionSource")
                           or revision.get("revisionSource")),
        "revisionKnownFrom": donor.get("revisionKnownFrom"),
        "availabilityKind": availability,
        "targetDate": str(donor.get("targetDate") or "")[:10] or None,
        "gameId": donor.get("gameId"),
        "playerId": donor.get("playerId"),
        "league": donor.get("league"),
        "season": donor.get("season"),
        "minutes": donor.get("minutes"),
        "starter": donor.get("starter"),
        "disciplineVerified": bool(donor.get("disciplineVerified")),
        "disciplineComplete": bool(donor.get("disciplineComplete")),
        "disciplineMissingFields": list(
            donor.get("disciplineMissingFields") or []),
        "authoritative": bool(donor.get("authoritative")),
        "diagnosticOnly": bool(donor.get("diagnosticOnly")),
        "strictEarlierEligible": bool(donor.get("strictEarlierEligible")),
        "evidenceKind": donor.get("evidenceKind"),
        "scoringVersion": donor.get("scoringVersion"),
        "completionVerified": bool(donor.get("completionVerified")),
        "lineSha256": canonical_sha256(line) if line else None,
        "source": donor.get("source"),
        "sourceManifestSha256": donor.get("sourceManifestSha256"),
        "sourceObservationId": donor.get("sourceObservationId"),
        "resolutionSource": donor.get("resolutionSource"),
        "sourceVerified": bool(donor.get("sourceVerified")),
    }


def donor_ledger(donors):
    entries = [compact_donor_ledger_entry(donor) for donor in (donors or ())]
    entries.sort(key=lambda item: (
        str(item.get("targetDate") or ""), str(item.get("gameId") or ""),
        str(item.get("playerId") or ""), str(item.get("donorId") or "")))
    return entries


def donor_ledger_sha256(entries):
    return canonical_sha256(entries)


def compact_donor_identity(identity):
    """Compact reference to a block donor identity (drops full ledger list)."""
    if not isinstance(identity, dict):
        return None
    keys = (
        "available", "blockId", "contractVersion", "ledgerVersion",
        "donorManifestVersion", "sourceType", "source", "policy",
        "authoritative", "diagnosticOnly", "evidenceKind", "syntheticOnly",
        "notRealEvidence", "fitInformationCutoff",
        "donorFitInformationCutoff", "fitInformationCutoffBoundary",
        "fitInformationCutoffSource", "maxInputAvailability",
        "donorMaxAvailability", "donorOutcomeIdsSha256",
        "donorCount", "completeDisciplineDonorCount", "ledgerSha256",
        "manifestSha256", "scope", "scoreConfig", "representation",
        "model", "cutoffStrictlyBeforeAllEvaluatedOrigins",
        "evaluationMembershipDisjoint", "headTrainingIntersectionCount",
        "headTrainingUnionUsed", "missingSharedDonorSet", "reason",
        "blockers", "fixtureMarkers", "evidenceDisposition",
        "selectedRevisionCount", "selectedRevisionIdsSha256",
        "sourceVerification", "sourceVerificationContractVersion",
        "independentSourceVerified", "retainedSourceDigest",
        "sourceResolution",
    )
    compact = {}
    for key in keys:
        if key in identity:
            compact[key] = copy.deepcopy(identity[key])
    return compact


# ---------------------------------------------------------------------------
# Verified donor manifest validation/building (independent donor set)
def _manifest_entry_hash(entry):
    if not isinstance(entry, dict):
        return None
    for key in ("revisionHash", "bodySha256", "outcomeBodySha256",
                "outcomeRevisionSha256", "revisionBodySha256",
                "outcomeHash"):
        if entry.get(key) not in (None, ""):
            return str(entry[key])
    for nested in ("revisionProvenance", "provenance"):
        block = entry.get(nested)
        if isinstance(block, dict):
            for key in ("bodySha256", "revisionHash", "hash"):
                if block.get(key) not in (None, ""):
                    return str(block[key])
    return None


def _manifest_entry_known(entry):
    if not isinstance(entry, dict):
        return None
    for key in ("revisionKnownFrom", "knownFrom", "availableAt",
                "revisionAvailableAt"):
        if entry.get(key) not in (None, ""):
            return entry[key]
    return None


def _attach_revision_evidence(outcome, *, revision_id, revision_hash,
                              revision_source, known_from):
    resolved = copy.deepcopy(outcome)
    resolved["revisionId"] = str(revision_id)
    resolved["revisionSource"] = str(revision_source or "verified_donor_manifest")
    resolved["revisionKnownFrom"] = known_from
    resolved["revisionAvailableAt"] = known_from
    resolved["revisionHash"] = str(revision_hash)
    resolved["authoritative"] = True
    resolved["diagnosticOnly"] = False
    resolved["notRealEvidence"] = False
    resolved["syntheticOnly"] = False
    resolved["revisionProvenance"] = {
        "source": resolved["revisionSource"],
        "revisionId": str(revision_id),
        "bodySha256": str(revision_hash),
        "knownFrom": known_from,
        "availableAt": known_from,
        "authoritative": True,
        "diagnosticOnly": False,
    }
    return resolved


def _build_manifest_outcome_from_entry(entry, *, outcomes_map, scope):
    """Materialize one manifest donor outcome from embedded body/outcome refs."""
    outcome_id = entry.get("outcomeId") or entry.get("id")
    embedded = entry.get("outcome")
    if embedded is None and isinstance(entry.get("body"), dict):
        raw_body = copy.deepcopy(entry["body"])
        league = (scope or {}).get("leagueId") or (scope or {}).get("league")
        season = (scope or {}).get("season")
        try:
            embedded = mf.build_outcome_record(raw_body, league=league,
                                               season=season)
        except Exception:
            embedded = None
    if embedded is None and isinstance(outcomes_map, dict):
        embedded = outcomes_map.get(str(outcome_id))
    if embedded is None:
        embedded = entry.get("row")
    if not isinstance(embedded, dict):
        return None, "donor_revision_body_unavailable"
    return copy.deepcopy(embedded), None


def _outcome_hash_matches(outcome, expected_hash):
    if expected_hash in (None, ""):
        return False
    expected = str(expected_hash)
    candidates = set()
    for key in ("revisionHash", "bodySha256", "outcomeBodySha256",
                "outcomeRevisionSha256", "revisionBodySha256"):
        if outcome.get(key) not in (None, ""):
            candidates.add(str(outcome[key]))
    prov = outcome.get("revisionProvenance")
    if isinstance(prov, dict):
        for key in ("bodySha256", "revisionHash", "hash"):
            if prov.get(key) not in (None, ""):
                candidates.add(str(prov[key]))
    if expected in candidates:
        return True
    try:
        if canonical_sha256(outcome) == expected:
            return True
    except Exception:
        pass
    # Also allow a raw body digest carried separately in the fixture manifest.
    body = outcome.get("body")
    if isinstance(body, dict):
        try:
            if canonical_sha256(body) == expected:
                return True
        except Exception:
            pass
    return False


def validate_donor_manifest(manifest, *, expected_scoring_weights=None,
                            expected_scoring_version=None,
                            expected_model_version=None,
                            expected_scope=None,
                            evaluation_outcome_ids=None,
                            evaluated_origins=None,
                            outcomes=None, revision_store=None,
                            retained_source=None, source_verifier=None,
                            donor_verifier=None, verifier=None,
                            require_authoritative=False,
                            require_cutoff_before_origins=True):
    """Validate an independently declared earlier donor manifest.

    Returns a normalized mapping with ``valid``/``errors``/``outcomes``/
    ``ledger`` and cutoff/membership/provenance checks.  Invalid manifests
    never yield usable authoritative donors.  D23: a self-hashed manifest with
    embedded outcomes, or a compatible caller raw outcomes mapping, is
    diagnostic only; strict authority requires each consumed donor to resolve
    from an independently verified retained revision source/verifier.
    """
    errors = []
    if not isinstance(manifest, dict):
        return {"valid": False, "authoritative": False,
                "diagnosticOnly": True,
                "errors": ["donor_manifest_not_a_mapping"], "outcomes": {},
                "ledger": [], "blockers": ["donor_manifest_not_a_mapping"],
                "sourceVerification": None,
                "sourceVerificationContractVersion":
                    DONOR_SOURCE_VERIFICATION_CONTRACT_VERSION,
                "independentSourceVerified": False}
    if isinstance(manifest.get("donorManifest"), dict):
        manifest = manifest["donorManifest"]
    markers = collect_fixture_markers(manifest, root_label="donorManifest")
    disposition = inspect_evidence_document(
        manifest, requested_evidence_kind="real" if require_authoritative else None,
        context="C23a donor manifest",
        validation_mode="production",
        root_label="donorManifest")
    if markers:
        errors.append("fixture_marker_rejected")
    if disposition.get("conflict"):
        errors.append("synthetic_real_evidence_conflict")
    version = manifest.get("manifestVersion") or manifest.get("donorManifestVersion")
    if version != DONOR_MANIFEST_VERSION:
        errors.append("unsupported_or_missing_donor_manifest_version")
    declared_manifest_sha = manifest.get("manifestSha256")
    computed_manifest_sha = canonical_sha256(
        {key: value for key, value in manifest.items()
         if key != "manifestSha256"})
    if declared_manifest_sha in (None, ""):
        if require_authoritative:
            errors.append("missing_donor_manifest_hash")
    elif str(declared_manifest_sha) != computed_manifest_sha:
        errors.append("donor_manifest_hash_mismatch")
    evidence_kind = manifest.get("evidenceKind") or manifest.get("evidence_kind")
    normalized_kind = normalize_evidence_kind(evidence_kind)
    fixture_claim = bool(
        manifest.get("syntheticOnly") is True
        or manifest.get("notRealEvidence") is True
        or manifest.get("diagnosticOnly") is True
        or is_fixture_or_diagnostic_kind(evidence_kind)
        or markers)
    authoritative_flag = bool(
        manifest.get("authoritative") is True and not fixture_claim
        and normalized_kind == "real")
    if require_authoritative:
        if not authoritative_flag:
            errors.append("non_authoritative_donor_manifest")
        if normalized_kind != "real":
            errors.append("missing_or_non_real_evidence_kind")
    # Fit information cutoff.
    raw_cutoff = (manifest.get("donorFitInformationCutoff")
                  or manifest.get("fitInformationCutoff"))
    cutoff_info = None
    if raw_cutoff in (None, ""):
        errors.append("missing_donor_fit_information_cutoff")
    else:
        try:
            cutoff_info = resolve_evidence_cutoff(
                raw_cutoff, label="donor manifest fit information cutoff",
                require_exact=bool(require_authoritative))
        except ComposerEvidenceError as error:
            errors.append(error.code)
    max_input = manifest.get("maxInputAvailability")
    max_input_info = None
    if max_input not in (None, ""):
        avail = classify_availability(max_input)
        if avail["availabilityKind"] != "exact_timestamp" and \
                require_authoritative:
            errors.append("date_only_or_unknown_donor_max_availability")
        elif avail["availabilityKind"] == "exact_timestamp":
            max_input_info = avail
            if cutoff_info is not None and avail["canonical"] > \
                    cutoff_info["latestAllowedAvailability"]:
                errors.append("donor_max_availability_after_fit_cutoff")
    elif require_authoritative:
        errors.append("missing_donor_max_availability")
    # Scoring/model/scope/representation identity.
    scoring_block = manifest.get("scoringConfig")
    if not isinstance(scoring_block, dict):
        scoring_block = manifest.get("scoring")
    if not isinstance(scoring_block, dict):
        scoring_block = {}
    manifest_weights = scoring_block.get("weights")
    if not isinstance(manifest_weights, dict):
        manifest_weights = manifest.get("scoringWeights")
    manifest_scoring_version = (
        scoring_block.get("scoringVersion")
        or manifest.get("scoringVersion"))
    manifest_weights_sha = (
        scoring_block.get("scoringWeightsSha256")
        or manifest.get("scoringWeightsSha256"))
    expected_scoring_info = None
    if expected_scoring_weights is not None:
        try:
            expected_scoring_info = scoring_config_metadata(
                expected_scoring_weights)
        except ComposerEvidenceError as error:
            errors.append(error.code)
    if expected_scoring_info is not None:
        expected_version = str(expected_scoring_version
                               or expected_scoring_info["scoringVersion"])
        if manifest_scoring_version not in (None, "") and \
                str(manifest_scoring_version) != expected_version:
            errors.append("scoring_version_mismatch")
        if manifest_weights_sha not in (None, "") and \
                str(manifest_weights_sha) != expected_scoring_info[
                    "scoringWeightsSha256"]:
            errors.append("scoring_config_hash_mismatch")
        if isinstance(manifest_weights, dict) and \
                canonical_sha256(manifest_weights) != expected_scoring_info[
                    "scoringWeightsSha256"]:
            errors.append("scoring_weights_mismatch")
        if require_authoritative and manifest_scoring_version in (None, "") \
                and not isinstance(manifest_weights, dict):
            errors.append("missing_scoring_identity")
    elif require_authoritative and manifest_scoring_version in (None, "") and \
            manifest_weights_sha in (None, "") and not isinstance(
                manifest_weights, dict):
        errors.append("missing_scoring_identity")
    if isinstance(manifest_weights, dict):
        computed_version = None
        try:
            computed_version = str(model_module.scoring_version(manifest_weights))
        except Exception:
            errors.append("invalid_scoring_weights")
        computed_sha = canonical_sha256(manifest_weights)
        if manifest_weights_sha not in (None, "") and \
                str(manifest_weights_sha) != computed_sha:
            errors.append("scoring_weights_hash_mismatch")
        if manifest_scoring_version not in (None, "") and computed_version and \
                str(manifest_scoring_version) != computed_version:
            errors.append("scoring_version_mismatch")
    model_block = manifest.get("model") if isinstance(
        manifest.get("model"), dict) else {}
    manifest_model_version = (
        manifest.get("modelVersion")
        or model_block.get("modelVersion")
        or model_block.get("version"))
    if expected_model_version not in (None, "") and \
            manifest_model_version not in (None, "") and \
            str(manifest_model_version) != str(expected_model_version):
        errors.append("model_version_mismatch")
    if require_authoritative and manifest_model_version in (None, ""):
        errors.append("missing_model_identity")
    scope = manifest.get("scope")
    if not isinstance(scope, dict):
        scope = {}
    for key in ("leagueId", "league", "season", "rosterId"):
        if manifest.get(key) not in (None, "") and key not in scope:
            scope[key] = manifest.get(key)
    if expected_scope and isinstance(expected_scope, dict):
        for key in ("leagueId", "league", "season", "rosterId"):
            exp_val = expected_scope.get(key)
            if exp_val in (None, ""):
                continue
            actual = scope.get(key)
            if actual in (None, "") and key == "league":
                actual = scope.get("leagueId")
            if actual in (None, ""):
                continue
            if str(actual) != str(exp_val):
                errors.append(f"scope_{key}_mismatch")
    if require_authoritative and not (
            (scope.get("leagueId") or scope.get("league"))
            and scope.get("season") not in (None, "")):
        errors.append("missing_scope_identity")
    representation = (
        manifest.get("representation")
        or manifest.get("outputKind")
        or manifest.get("representationKind"))
    if require_authoritative:
        if representation in (None, ""):
            errors.append("missing_representation_identity")
        elif str(representation) not in ALLOWED_REPRESENTATIONS and \
                "box" not in str(representation).casefold():
            errors.append("invalid_representation_identity")
    # Membership and ledger.
    ledger_raw = manifest.get("donorLedger")
    if not isinstance(ledger_raw, list):
        ledger_raw = manifest.get("ledger")
    if not isinstance(ledger_raw, list):
        ledger_raw = manifest.get("entries")
    if not isinstance(ledger_raw, list):
        ledger_raw = manifest.get("donorEntries")
    manifest_outcomes = manifest.get("outcomes")
    if not isinstance(manifest_outcomes, dict):
        manifest_outcomes = {}
    caller_outcomes = outcomes if isinstance(outcomes, dict) else {}
    # Strict authority never materializes donors from a caller raw map; that
    # map remains usable for explicitly diagnostic comparisons only.
    diagnostic_outcomes_map = dict(manifest_outcomes)
    if not require_authoritative:
        diagnostic_outcomes_map.update(caller_outcomes)
    outcomes_map = diagnostic_outcomes_map
    membership_block = manifest.get("membership") if isinstance(
        manifest.get("membership"), dict) else {}
    evaluation_ids = set(str(item) for item in (evaluation_outcome_ids or ()))
    for key in ("evaluationOutcomeIds", "evaluatedOutcomeIds",
                "validationOutcomeIds", "heldoutOutcomeIds"):
        for item in (membership_block.get(key)
                     or manifest.get(key) or ()):
            evaluation_ids.add(str(item))
    if isinstance(manifest.get("evaluationOutcomeIds"), (list, tuple)):
        evaluation_ids.update(str(item) for item in
                              manifest.get("evaluationOutcomeIds"))
    if not ledger_raw and manifest_outcomes:
        # Structural manifest ledger derived from its own embedded outcomes;
        # strict mode still resolves every body from the retained source.
        ledger_raw = []
        for oid, outcome in manifest_outcomes.items():
            if not isinstance(outcome, dict):
                continue
            rev = extract_revision_metadata(outcome)
            ledger_raw.append({
                "outcomeId": str(oid),
                "revisionId": rev.get("revisionId"),
                "revisionHash": rev.get("revisionHash"),
                "revisionKnownFrom": rev.get("knownRaw"),
                "revisionSource": rev.get("revisionSource"),
                "outcome": outcome,
            })
    elif not ledger_raw and not require_authoritative and caller_outcomes:
        ledger_raw = []
        for oid, outcome in caller_outcomes.items():
            if not isinstance(outcome, dict):
                continue
            rev = extract_revision_metadata(outcome)
            ledger_raw.append({
                "outcomeId": str(oid),
                "revisionId": rev.get("revisionId"),
                "revisionHash": rev.get("revisionHash"),
                "revisionKnownFrom": rev.get("knownRaw"),
                "revisionSource": rev.get("revisionSource"),
                "outcome": outcome,
            })
    if not isinstance(ledger_raw, list) or not ledger_raw:
        errors.append("missing_donor_ledger")
        ledger_raw = []
    normalized_ledger = []
    normalized_outcomes = {}
    seen_outcomes = set()
    pending_entries = []
    for index, raw_entry in enumerate(ledger_raw):
        if not isinstance(raw_entry, dict):
            errors.append(f"invalid_donor_ledger_entry:{index}")
            continue
        entry = copy.deepcopy(raw_entry)
        outcome_id = str(entry.get("outcomeId") or entry.get("id") or "")
        if not outcome_id:
            errors.append(f"missing_donor_outcome_id:{index}")
            continue
        if outcome_id in seen_outcomes:
            errors.append(f"duplicate_donor_outcome:{outcome_id}")
            continue
        seen_outcomes.add(outcome_id)
        if outcome_id in evaluation_ids:
            errors.append(f"donor_evaluation_membership_overlap:{outcome_id}")
        revision_id = entry.get("revisionId") or (
            (entry.get("revisionProvenance") or {}).get("revisionId")
            if isinstance(entry.get("revisionProvenance"), dict) else None)
        revision_hash = _manifest_entry_hash(entry)
        known_raw = _manifest_entry_known(entry)
        known_info = classify_availability(known_raw)
        if not revision_id:
            errors.append(f"missing_donor_revision_identity:{outcome_id}")
        if not revision_hash:
            errors.append(f"missing_donor_revision_hash:{outcome_id}")
        if known_info["availabilityKind"] != "exact_timestamp":
            errors.append(f"invalid_donor_observation_timestamp:{outcome_id}")
        if cutoff_info is not None and known_info["availabilityKind"] == \
                "exact_timestamp" and known_info["canonical"] > \
                cutoff_info["latestAllowedAvailability"]:
            errors.append(f"donor_revision_after_fit_cutoff:{outcome_id}")
        identity = _parse_canonical_outcome_identity(
            outcome_id, target_date=entry.get("targetDate"),
            game_id=entry.get("gameId"), player_id=entry.get("playerId"))
        if require_authoritative:
            if not identity["canonicalOutcomeId"]:
                errors.append(f"donor_identity_incomplete:{outcome_id}")
            elif identity["outcomeId"] != identity["canonicalOutcomeId"]:
                errors.append(
                    f"donor_canonical_outcome_id_mismatch:{outcome_id}")
        pending_entries.append({
            "entry": entry,
            "outcome_id": outcome_id,
            "identity": identity,
            "revision_id": (str(revision_id)
                            if revision_id not in (None, "") else None),
            "revision_hash": (str(revision_hash)
                              if revision_hash not in (None, "") else None),
            "known_info": known_info,
            "known_raw": known_raw,
        })

    # Resolve every ledger entry independently from the retained revision
    # source (if supplied) and establish its source verification disposition.
    source_raw = retained_source if retained_source is not None \
        else revision_store
    source_store, source_error = _resolve_retained_source_store(source_raw)
    resolved_pairs = {}
    if source_store is not None:
        for item in pending_entries:
            ident = item["identity"]
            if not (ident["targetDate"] and ident["gameId"]
                    and ident["playerId"]):
                resolved_pairs[item["outcome_id"]] = (
                    None, {"resolved": False,
                           "reason": "missing_outcome_identity"})
                continue
            resolved_outcome, resolution = resolve_outcome_from_revision_store(
                source_store,
                {"gameId": ident["gameId"],
                 "playerId": ident["playerId"],
                 "targetDate": ident["targetDate"]},
                cutoff=raw_cutoff,
                league=scope.get("leagueId") or scope.get("league"),
                season=scope.get("season"),
                require_authoritative=True)
            resolved_pairs[item["outcome_id"]] = (resolved_outcome, resolution)
    resolved_records = {}
    for item in pending_entries:
        resolved_outcome, resolution = resolved_pairs.get(
            item["outcome_id"], (None, {}))
        record = donor_source_record(
            item["outcome_id"], resolved_outcome,
            identity=item["identity"], resolution=resolution)
        if record is not None:
            resolved_records[item["outcome_id"]] = record
    source_info = verify_donor_revision_source(
        retained_source=source_raw,
        verifier=verifier, source_verifier=source_verifier,
        donor_verifier=donor_verifier,
        manifest=manifest,
        entries=[item["entry"] for item in pending_entries],
        resolved_entries=resolved_records,
        cutoff=raw_cutoff, scope=scope,
        scoring_info=expected_scoring_info,
        require_authoritative=require_authoritative)
    verification = source_info["verification"]
    independent_verified = bool(source_info["verified"])
    if source_store is None and source_error:
        errors.append(source_error)
    if require_authoritative:
        for blocker in list(verification.get("blockers") or []):
            errors.append(blocker)
    elif source_store is not None and source_error:
        errors.append(source_error)

    for item in pending_entries:
        outcome_id = item["outcome_id"]
        entry = item["entry"]
        ident = item["identity"]
        known_info = item["known_info"]
        revision_id = item["revision_id"]
        revision_hash = item["revision_hash"]
        resolved_outcome, resolution = resolved_pairs.get(
            outcome_id, (None, {}))
        embedded, body_reason = _build_manifest_outcome_from_entry(
            entry, outcomes_map=outcomes_map, scope=scope)
        materialized = None
        if resolved_outcome is not None:
            resolved_meta = extract_revision_metadata(resolved_outcome)
            resolved_id = (resolved_meta.get("revisionId")
                           or resolution.get("revisionId"))
            resolved_hash = (resolved_meta.get("revisionHash")
                             or resolution.get("revisionHash"))
            resolved_source = (resolved_meta.get("revisionSource")
                               or resolution.get("revisionSource"))
            resolved_avail = (
                resolved_meta.get("availability", {}).get("canonical")
                or resolution.get("revisionKnownFrom"))
            if revision_id and str(resolved_id or "") != str(revision_id):
                errors.append(f"donor_revision_id_mismatch:{outcome_id}")
            if revision_hash and str(resolved_hash or "") != \
                    str(revision_hash):
                errors.append(f"donor_revision_hash_mismatch:{outcome_id}")
            if resolved_avail and known_info["canonical"] and \
                    str(resolved_avail) != str(known_info["canonical"]):
                errors.append(f"donor_availability_mismatch:{outcome_id}")
            entry_source = (
                entry.get("revisionSource") or entry.get("sourceTable")
                or (((entry.get("revisionProvenance") or {}).get("source"))
                    if isinstance(entry.get("revisionProvenance"), dict)
                    else None))
            if entry_source not in (None, "") and \
                    resolved_source not in (None, "") and \
                    str(entry_source) != str(resolved_source):
                errors.append(
                    f"donor_source_identity_mismatch:{outcome_id}:source")
            entry_observation_id = entry.get("sourceObservationId")
            if entry_observation_id in (None, "") and isinstance(
                    entry.get("revisionProvenance"), dict):
                entry_observation_id = entry[
                    "revisionProvenance"].get("sourceObservationId")
            resolved_observation_id = resolved_outcome.get(
                "sourceObservationId")
            if resolved_observation_id in (None, "") and isinstance(
                    resolved_outcome.get("revisionProvenance"), dict):
                resolved_observation_id = resolved_outcome[
                    "revisionProvenance"].get("sourceObservationId")
            if entry_observation_id not in (None, "") and \
                    str(entry_observation_id) != str(
                        resolved_observation_id or ""):
                errors.append(
                    f"donor_source_identity_mismatch:{outcome_id}:"
                    "sourceObservationId")
            resolved_canonical = resolved_outcome.get("outcomeId")
            if resolved_canonical not in (None, "") and \
                    ident["canonicalOutcomeId"] and \
                    str(resolved_canonical) != str(
                        ident["canonicalOutcomeId"]):
                errors.append(
                    f"donor_outcome_identity_mismatch:{outcome_id}")
            if embedded is not None:
                emb_box = canonical_sha256(embedded.get("boxScore") or {})
                res_box = canonical_sha256(
                    resolved_outcome.get("boxScore") or {})
                if emb_box != res_box or \
                        embedded.get("minutes") != \
                        resolved_outcome.get("minutes"):
                    errors.append(f"donor_raw_body_mismatch:{outcome_id}")
            verified_authority = bool(
                independent_verified and authoritative_flag
                and not fixture_claim)
            materialized = copy.deepcopy(resolved_outcome)
            materialized["outcomeId"] = str(
                resolved_canonical or ident["canonicalOutcomeId"] or outcome_id)
            materialized["revisionId"] = str(
                resolved_id or revision_id or "")
            materialized["revisionHash"] = str(
                resolved_hash or revision_hash or "")
            materialized["revisionKnownFrom"] = (
                resolved_avail or known_info["canonical"])
            materialized["revisionAvailableAt"] = (
                resolved_avail or known_info["canonical"])
            materialized["revisionSource"] = str(
                entry.get("revisionSource") or resolved_source
                or "retained_revision_source")
            materialized["authoritative"] = verified_authority
            materialized["diagnosticOnly"] = not verified_authority
            materialized["resolutionSource"] = (
                "independently_verified_retained_revision_source"
                if verified_authority
                else "unverified_manifest_body_diagnostic_only")
        else:
            if source_store is not None:
                errors.append(
                    f"donor_retained_source_unavailable:{outcome_id}:"
                    f"{resolution.get('reason') or 'unavailable'}")
            elif require_authoritative:
                if embedded is not None:
                    materialized = _diagnostic_manifest_outcome(
                        embedded, outcome_id=outcome_id, entry=entry,
                        known_info=known_info,
                        resolution_source=(
                            "unverified_manifest_body_diagnostic_only"))
                else:
                    errors.append(f"{body_reason}:{outcome_id}")
            else:
                if embedded is None:
                    errors.append(f"{body_reason}:{outcome_id}")
                else:
                    if revision_hash and not _outcome_hash_matches(
                            embedded, revision_hash):
                        errors.append(
                            f"donor_revision_hash_mismatch:{outcome_id}")
                    materialized = _diagnostic_manifest_outcome(
                        embedded, outcome_id=outcome_id, entry=entry,
                        known_info=known_info,
                        resolution_source=(
                            "unverified_manifest_body_diagnostic_only"))
        if materialized is None:
            continue
        # Verify identity against ledger and apply manifest authority binding.
        out_meta = extract_revision_metadata(materialized)
        if out_meta["availability"]["availabilityKind"] != "exact_timestamp":
            errors.append(
                f"invalid_materialized_observation_timestamp:{outcome_id}")
        for field in ("gameId", "playerId"):
            if entry.get(field) not in (None, "") and \
                    materialized.get(field) not in (None, "") and \
                    str(entry.get(field)) != str(materialized.get(field)):
                errors.append(f"donor_identity_mismatch:{outcome_id}:{field}")
        if entry.get("targetDate") not in (None, "") and \
                str(entry.get("targetDate"))[:10] != str(
                    materialized.get("targetDate") or "")[:10]:
            errors.append(f"donor_identity_mismatch:{outcome_id}:targetDate")
        if require_authoritative and ident["canonicalOutcomeId"] and \
                materialized.get("outcomeId") not in (None, "") and \
                str(materialized.get("outcomeId")) != \
                str(ident["canonicalOutcomeId"]):
            errors.append(
                f"donor_outcome_identity_mismatch:{outcome_id}")
        if entry.get("scoringVersion") not in (None, "") and \
                expected_scoring_info is not None and \
                str(entry.get("scoringVersion")) != str(
                    expected_scoring_info["scoringVersion"]):
            errors.append(f"donor_scoring_version_mismatch:{outcome_id}")
        if entry.get("modelVersion") not in (None, "") and \
                expected_model_version not in (None, "") and \
                str(entry.get("modelVersion")) != str(expected_model_version):
            errors.append(f"donor_model_version_mismatch:{outcome_id}")
        expected_line_sha = entry.get("lineSha256")
        if expected_line_sha not in (None, "") and \
                canonical_sha256(materialized.get("boxScore") or {}) != \
                str(expected_line_sha):
            errors.append(f"donor_line_hash_mismatch:{outcome_id}")
        if require_authoritative and independent_verified:
            check_scoring = expected_scoring_info
            if check_scoring is None and isinstance(manifest_weights, dict):
                try:
                    check_scoring = scoring_config_metadata(manifest_weights)
                except ComposerEvidenceError:
                    check_scoring = None
            if check_scoring is not None:
                valid_outcome, outcome_reasons, _outcome_meta = (
                    validate_authoritative_outcome(
                        materialized, scoring_info=check_scoring,
                        cutoff=raw_cutoff,
                        expected_scoring_version=expected_scoring_version,
                        expected_model_version=expected_model_version,
                        expected_scope=expected_scope or scope,
                        league=(scope.get("leagueId")
                                or scope.get("league"))))
                for reason in outcome_reasons:
                    errors.append(
                        f"donor_outcome_rejected:{outcome_id}:{reason}")
            if not isinstance(materialized.get("boxScore"), dict) or \
                    materialized.get("minutes") is None or \
                    not materialized.get("playedVerified"):
                errors.append(
                    f"donor_box_or_minutes_missing:{outcome_id}")
        normalized_outcomes[outcome_id] = materialized
        resolved_obs = materialized.get("sourceObservationId")
        if resolved_obs in (None, "") and isinstance(
                materialized.get("revisionProvenance"), dict):
            resolved_obs = materialized["revisionProvenance"].get(
                "sourceObservationId")
        resolved_source_name = (
            materialized.get("revisionSource")
            or out_meta.get("revisionSource"))
        normalized_ledger.append({
            "outcomeId": outcome_id,
            "revisionId": revision_id,
            "revisionHash": revision_hash,
            "revisionKnownFrom": known_info["canonical"],
            "revisionSource": (entry.get("revisionSource")
                               or resolved_source_name),
            "sourceObservationId": (entry.get("sourceObservationId")
                                    or resolved_obs),
            "resolutionSource": materialized.get("resolutionSource"),
            "sourceVerified": bool(
                independent_verified
                and materialized.get("authoritative") is True),
            "targetDate": str(entry.get("targetDate")
                              or materialized.get("targetDate") or "")[:10],
            "gameId": entry.get("gameId") or materialized.get("gameId"),
            "playerId": entry.get("playerId") or materialized.get("playerId"),
            "minutes": materialized.get("minutes"),
            "lineSha256": canonical_sha256(
                materialized.get("boxScore") or {}),
            "scoringVersion": entry.get("scoringVersion"),
            "modelVersion": entry.get("modelVersion"),
            "source": entry.get("source"),
        })
    declared_fit_ids = set()
    for key in ("fitOutcomeIds", "donorOutcomeIds", "trainingOutcomeIds"):
        values = membership_block.get(key)
        if not values:
            values = manifest.get(key)
        if isinstance(values, (list, tuple, set)):
            declared_fit_ids.update(str(item) for item in values)
    fit_ids = set(declared_fit_ids)
    fit_ids.update(normalized_outcomes)
    overlap = sorted(fit_ids & evaluation_ids)
    if overlap:
        errors.append(f"donor_evaluation_membership_overlap:{overlap[0]}")
    if require_authoritative and declared_fit_ids:
        for oid in sorted(set(normalized_outcomes) - declared_fit_ids):
            errors.append(f"donor_not_in_manifest_membership:{oid}")
    declared_donor_ids = manifest.get("donorOutcomeIds")
    if require_authoritative and isinstance(
            declared_donor_ids, (list, tuple, set)):
        if sorted(str(item) for item in declared_donor_ids) != \
                sorted(normalized_outcomes):
            errors.append("donor_manifest_outcome_ids_mismatch")
    if membership_block.get("disjointFromEvaluation") is False or \
            manifest.get("disjointFromEvaluation") is False:
        errors.append("donor_membership_not_disjoint")
    # Cutoff strictly before every evaluated origin.
    origins = list(evaluated_origins or ())
    for key in ("evaluatedOrigins", "evaluationOrigins"):
        if isinstance(manifest.get(key), (list, tuple)):
            origins.extend(manifest.get(key))
    origin_check = None
    if cutoff_info is not None:
        origin_check = validate_cutoff_before_origins(
            cutoff_info, origins, label="donor manifest cutoff")
        if require_cutoff_before_origins and require_authoritative and \
                not origin_check["valid"]:
            errors.append(
                "donor_cutoff_not_before_evaluated_origins:"
                f"{origin_check.get('reason')}")
    # Cutoff max availability vs actual donor availabilities.
    donor_max = None
    for outcome in normalized_outcomes.values():
        rev = extract_revision_metadata(outcome)
        avail = rev["availability"].get("canonical")
        if avail and (donor_max is None or avail > donor_max):
            donor_max = avail
    if cutoff_info is not None and donor_max and \
            donor_max > cutoff_info["latestAllowedAvailability"]:
        errors.append("donor_availability_after_manifest_cutoff")
    errors = sorted(set(errors))
    valid = not errors
    authoritative = bool(valid and authoritative_flag
                         and not fixture_claim
                         and normalized_kind == "real"
                         and independent_verified)
    source_verification_summary = compact_source_verification(verification)
    return {
        "valid": valid,
        "authoritative": authoritative,
        "diagnosticOnly": bool(not authoritative),
        "syntheticOnly": bool(fixture_claim),
        "notRealEvidence": bool(fixture_claim),
        "errors": errors,
        "blockers": list(errors),
        "sourceVerification": source_verification_summary,
        "sourceVerificationContractVersion":
            DONOR_SOURCE_VERIFICATION_CONTRACT_VERSION,
        "independentSourceVerified": bool(independent_verified),
        "retainedSourceDigest": source_info.get("sourceDigest"),
        "sourceResolution": (
            "independently_verified_retained_revision_source"
            if independent_verified
            else ("diagnostic_unverified_manifest_body"
                  if normalized_outcomes else "unavailable")),
        "verificationBlockers": list(verification.get("blockers") or []),
        "manifestVersion": version,
        "manifestSha256": computed_manifest_sha,
        "declaredManifestSha256": declared_manifest_sha,
        "evidenceKind": str(evidence_kind or ("real" if authoritative else "unspecified")),
        "normalizedEvidenceKind": normalized_kind,
        "fixtureMarkers": markers,
        "evidenceDisposition": disposition,
        "fitInformationCutoff": cutoff_info,
        "maxInputAvailability": max_input_info,
        "donorMaxAvailability": donor_max,
        "originCheck": origin_check,
        "ledger": normalized_ledger,
        "outcomes": normalized_outcomes,
        "scope": scope,
        "scoringConfig": {
            "scoringVersion": manifest_scoring_version,
            "scoringWeightsSha256": manifest_weights_sha,
            "weightsPresent": isinstance(manifest_weights, dict),
            "weights": copy.deepcopy(manifest_weights)
            if isinstance(manifest_weights, dict) else None,
            "expected": expected_scoring_info,
        },
        "model": {"modelVersion": manifest_model_version},
        "representation": representation,
        "membership": {
            "fitOutcomeIds": sorted(fit_ids),
            "fitOutcomeIdsSha256": canonical_sha256(sorted(fit_ids)),
            "evaluationOutcomeIds": sorted(evaluation_ids),
            "evaluationOutcomeIdsSha256": canonical_sha256(
                sorted(evaluation_ids)),
            "disjointFromEvaluation": not overlap,
            "overlapCount": len(overlap),
        },
        "sourceType": "independently_declared_earlier_donor_manifest",
    }


def build_donor_evidence_manifest(donor_outcomes, *, fit_information_cutoff,
                                  scoring_weights, membership, scope,
                                  model_version,
                                  representation=REPRESENTATION_RESCOREABLE_BOX,
                                  evidence_kind="real",
                                  source="frozen_outcome_revision_store",
                                  embed_outcomes=False, ledger_entries=None,
                                  generated_at_utc=None):
    """Build a hash-bound compact donor manifest from verified outcomes.

    By default ledger entries are compact references (revision id/hash/date/
    availability/line hash) and no raw outcome bodies are duplicated; callers
    resolve them from the frozen revision store at the cutoff.  Set
    ``embed_outcomes=True`` only for small standalone contract fixtures.
    """
    cutoff = resolve_evidence_cutoff(
        fit_information_cutoff, label="donor manifest fit cutoff",
        require_exact=True)
    scoring_info = scoring_config_metadata(scoring_weights)
    outcomes_iter = (donor_outcomes.items()
                     if isinstance(donor_outcomes, dict)
                     else [(str(item.get("outcomeId")), item)
                           for item in (donor_outcomes or ())])
    entries = []
    max_available = None
    ids = []
    for oid, outcome in sorted(outcomes_iter, key=lambda item: str(item[0])):
        if not isinstance(outcome, dict):
            raise ComposerEvidenceError(
                f"donor outcome {oid} must be a mapping",
                code="invalid_donor_outcome")
        rev = extract_revision_metadata(outcome)
        availability = rev["availability"]
        if availability["availabilityKind"] != "exact_timestamp":
            raise ComposerEvidenceError(
                f"donor outcome {oid} lacks exact observation timestamp",
                code="missing_or_date_only_observation_timestamp")
        if not rev.get("revisionId") or not rev.get("revisionHash"):
            raise ComposerEvidenceError(
                f"donor outcome {oid} lacks revision identity/hash",
                code="missing_donor_revision_identity")
        available = availability["canonical"]
        if available > cutoff["latestAllowedAvailability"]:
            raise ComposerEvidenceError(
                f"donor outcome {oid} available after donor fit cutoff",
                code="donor_after_fit_cutoff")
        if max_available is None or available > max_available:
            max_available = available
        line = outcome.get("boxScore") or {}
        entry = {
            "outcomeId": str(oid),
            "revisionId": rev["revisionId"],
            "revisionHash": rev["revisionHash"],
            "revisionKnownFrom": available,
            "revisionSource": rev.get("revisionSource") or source,
            "targetDate": str(outcome.get("targetDate") or "")[:10],
            "gameId": outcome.get("gameId"),
            "playerId": outcome.get("playerId"),
            "minutes": outcome.get("minutes"),
            "lineSha256": canonical_sha256(line),
            "scoringVersion": scoring_info["scoringVersion"],
            "modelVersion": str(model_version),
            "source": source,
        }
        prov = (outcome.get("revisionProvenance")
                if isinstance(outcome.get("revisionProvenance"), dict) else {})
        source_observation_id = (outcome.get("sourceObservationId")
                                 or prov.get("sourceObservationId"))
        if source_observation_id not in (None, ""):
            entry["sourceObservationId"] = str(source_observation_id)
        source_table = (outcome.get("revisionSource")
                        or prov.get("source"))
        if source_table not in (None, ""):
            entry["sourceTable"] = str(source_table)
        if embed_outcomes:
            entry["outcome"] = copy.deepcopy(outcome)
        entries.append(entry)
        ids.append(str(oid))
    if ledger_entries is not None:
        entries = copy.deepcopy(list(ledger_entries))
    fit_ids = membership.get("fitOutcomeIds") if isinstance(membership, dict) else None
    eval_ids = (membership.get("evaluationOutcomeIds")
                if isinstance(membership, dict) else None)
    if fit_ids is None:
        fit_ids = ids
    if eval_ids is None:
        eval_ids = []
    normalized_scope = dict(scope or {})
    manifest = {
        "manifestVersion": DONOR_MANIFEST_VERSION,
        "contractVersion": COMPOSER_EVIDENCE_CONTRACT_VERSION,
        "cutoffContractVersion": COMPOSER_CUTOFF_CONTRACT_VERSION,
        "ledgerVersion": DONOR_LEDGER_VERSION,
        "generatedAtUtc": generated_at_utc,
        "evidenceKind": str(evidence_kind),
        "authoritative": bool(
            str(evidence_kind).strip().casefold() in _REAL_EVIDENCE_KINDS),
        "syntheticOnly": bool(is_fixture_or_diagnostic_kind(evidence_kind)),
        "notRealEvidence": bool(is_fixture_or_diagnostic_kind(evidence_kind)),
        "diagnosticOnly": bool(is_fixture_or_diagnostic_kind(evidence_kind)),
        "source": str(source),
        "fitInformationCutoff": cutoff["value"],
        "donorFitInformationCutoff": cutoff["value"],
        "fitInformationCutoffBoundary": cutoff["boundary"],
        "fitInformationCutoffSemantics": cutoff["semantics"],
        "fitInformationCutoffDateOnly": False,
        "maxInputAvailability": max_available,
        "scope": normalized_scope,
        "scoringConfig": {
            "scoringVersion": scoring_info["scoringVersion"],
            "scoringWeightsSha256": scoring_info["scoringWeightsSha256"],
            "disciplineRequired": scoring_info["disciplineRequired"],
            "weights": copy.deepcopy(scoring_info["scoringWeights"]),
        },
        "model": {"modelVersion": str(model_version)},
        "modelVersion": str(model_version),
        "representation": str(representation),
        "membership": {
            "fitOutcomeIds": sorted(str(item) for item in fit_ids),
            "evaluationOutcomeIds": sorted(str(item) for item in eval_ids),
            "disjointFromEvaluation": not (
                set(str(item) for item in fit_ids)
                & set(str(item) for item in eval_ids)),
        },
        "donorOutcomeIds": sorted(ids),
        "ledger": entries,
    }
    manifest["manifestSha256"] = canonical_sha256(manifest)
    return manifest


__all__ = [
    "ALLOWED_REPRESENTATIONS",
    "COMPOSER_CUTOFF_CONTRACT_VERSION",
    "COMPOSER_EVIDENCE_CONTRACT_VERSION",
    "ComposerEvidenceError",
    "DONOR_LEDGER_VERSION",
    "DONOR_MANIFEST_VERSION",
    "DONOR_SOURCE_VERIFICATION_CONTRACT_VERSION",
    "REPRESENTATION_RESCOREABLE_BOX",
    "REPRESENTATION_SCORE_ONLY",
    "RESIDUAL_LEDGER_VERSION",
    "build_donor_evidence_manifest",
    "canonical_sha256",
    "classify_availability",
    "collect_fixture_markers",
    "combine_source_cutoff_boundaries",
    "compact_donor_identity",
    "compact_donor_ledger_entry",
    "compact_source_verification",
    "completion_evidence_ok",
    "donor_ledger",
    "donor_ledger_sha256",
    "donor_source_record",
    "extract_revision_metadata",
    "inspect_evidence_document",
    "is_fixture_or_diagnostic_kind",
    "normalize_evidence_kind",
    "outcome_store_skeleton",
    "require_exact_observation_timestamp",
    "resolve_evidence_cutoff",
    "resolve_outcome_from_revision_store",
    "scoring_config_metadata",
    "validate_authoritative_outcome",
    "validate_cutoff_before_origins",
    "validate_donor_manifest",
    "validate_outcome_scoring_identity",
    "verify_donor_revision_source",
]
