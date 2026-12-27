"""Consumed-input ledger for ensemble weight, lambda and calibration fits.

Assignment B04 - bind ensemble weights, tuning and calibration to actual
available inputs.

The ledger is the provenance contract between the A10a/B03 validated earlier
fold cases and the A10b fitted artifacts (weights, lambda selection and
threshold/calibration metadata).  It records, for every consumed fit/tuning
case:

* canonical case/outcome/origin/fold identity and case weight,
* the B03 validated per-case input provenance identity, availability and
  digest,
* the actual observed verified outcome revision identity and timestamp
  (including any declared final/discipline/correction observation time; a
  target date is never substituted for an observation time),
* component predictive artifact versions/hashes and each component's fit
  manifest identity/cutoff/input availability,
* the exact case/fold membership digest and selected case weights,
* per-validation-fold expanding lambda tuning dependencies (the data-dependent
  lambda scale is derived only from that fold's earlier training inputs), and
* calibration/threshold provenance dependencies.

Two hashes are deterministic:

* ``consumedInputDigest`` covers the consumed inputs, membership, tuning and
  calibration dependencies (it excludes the historical recomputation time and
  artifact bindings), and
* ``ledgerSha256`` covers the complete ledger including the historical
  recomputation timestamp and artifact bindings.

The historical recomputation timestamp (``historicalRecomputationUtc``) is
stored separately and is never treated as information availability.

A ledger containing missing input identity/availability is diagnostic-only;
real evidence fitting requires an authoritative complete ledger.  Synthetic
fixture runs remain explicitly synthetic/diagnostic even when a caller asks
for real evidence.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import date, datetime, timedelta, timezone

from . import ml_evidence_kind as mek
from . import replay_origin as replay

FIT_LEDGER_VERSION = "a10b-fit-consumed-input-ledger-1"
FIT_LEDGER_CONTRACT_VERSION = "a10b-fit-input-ledger-contract-1"
FIT_LEDGER_ROLES = ("ensemble_weights", "threshold_grid")
FIT_LEDGER_BINDING_VERSION = "a10b-fit-artifact-binding-1"
FIT_LEDGER_MANIFEST_FIELDS = (
    "fitLedgerVersion",
    "fitLedgerContractVersion",
    "fitLedgerRole",
    "fitLedgerSha256",
    "fitLedgerInputDigest",
    "fitLedgerCaseMembershipSha256",
    "fitLedgerOutcomeIdsSha256",
    "fitLedgerAuthoritative",
    "fitLedgerDiagnosticOnly",
    "fitLedgerSyntheticOnly",
)
FIT_LEDGER_CASE_MEMBERSHIP_FIELDS = (
    "folds", "allCaseIds", "allOutcomeIds", "caseWeights",
    "exactMembershipSha256", "caseWeightsSha256", "outcomeIdsSha256",
)

_OBSERVATION_TIMESTAMP_KEYS = (
    "revisionAvailableAt", "revisionKnownFrom",
    "verifiedOutcomeAvailableAt", "outcomeObservedAt",
    "outcomeRevisionAvailableAt", "outcomeAvailableAt",
    "observationAvailableAt", "observedAvailableAt",
    "finalObservedAt", "finalVerifiedAt", "finalAvailableAt",
    "outcomeFinalObservedAt",
    "disciplineObservedAt", "disciplineVerifiedAt", "disciplineAvailableAt",
    "outcomeDisciplineObservedAt",
    "correctionObservedAt", "correctedObservedAt",
    "correctionAvailableAt", "correctedAvailableAt",
    "finalizedAt", "verifiedAt", "publishedAt", "statusPublishedAt",
)


class FitLedgerError(ValueError):
    """Typed B04 fit-ledger/provenance blocker."""

    def __init__(self, code, message, **details):
        self.code = str(code)
        self.reason = self.code
        self.message = str(message)
        self.details = details or {}
        text = f"{self.code}: {self.message}" if self.message else self.code
        super().__init__(text)

    def to_dict(self):
        return {
            "code": self.code,
            "reason": self.reason,
            "message": self.message,
            "details": json_safe(self.details),
        }


def _fail(code, message, **details):
    raise FitLedgerError(code, message, **details)


# ---------------------------------------------------------------------------
# Canonical helpers

def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def sha256_json(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(json_safe(item) for item in value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    # numpy scalar / array without importing numpy eagerly
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return json_safe(value.tolist())
        except Exception:
            pass
    return str(value)


def _is_date_only(value):
    if isinstance(value, datetime):
        return False
    if isinstance(value, date):
        return True
    if isinstance(value, str):
        text = value.strip()
        if len(text) != 10 or text[4] != "-" or text[7] != "-":
            return False
        try:
            date.fromisoformat(text)
        except ValueError:
            return False
        return True
    return False


def _canonical_ts(value, *, label="timestamp"):
    if value in (None, ""):
        return None, False
    if _is_date_only(value):
        resolved = replay.resolve_cutoff(str(value)[:10], label=label)
        return resolved["latestAllowedInputAvailability"], True
    try:
        return replay.canonical_timestamp(value, label=label), False
    except ValueError as error:
        raise FitLedgerError(
            "invalid_input_availability",
            f"{label} is not a valid ISO date/timestamp: {value!r} ({error})",
        ) from error


def _parse_ts(value):
    return replay.parse_timestamp(value)


def _max_timestamp(values):
    items = [value for value in values if value not in (None, "")]
    if not items:
        return None
    return max(items, key=_parse_ts)


def _first_present(mapping, keys):
    if not isinstance(mapping, dict):
        return None, None
    for key in keys:
        value = mapping.get(key)
        if value not in (None, ""):
            return value, key
    return None, None


# ---------------------------------------------------------------------------
# Case input provenance / universe

def _extract_case_provenance(case):
    if not isinstance(case, dict):
        return None
    for source in (case, case.get("case") if isinstance(case.get("case"), dict) else None):
        if not isinstance(source, dict):
            continue
        for key in ("inputProvenance", "input_provenance"):
            value = source.get(key)
            if isinstance(value, dict):
                return value
    return None


def _extract_case_universe(case):
    if not isinstance(case, dict):
        return None
    for source in (case, case.get("case") if isinstance(case.get("case"), dict) else None):
        if not isinstance(source, dict):
            continue
        for key in ("caseUniverse", "case_universe", "universe"):
            value = source.get(key)
            if isinstance(value, dict):
                return value
    return None


def _normalize_source_entry(entry, *, role=None):
    if not isinstance(entry, dict):
        return {
            "source": None, "revisionId": None, "availableAt": None,
            "dateOnly": False, "evidenceQuality": "unknown",
            "authoritative": False, "diagnosticOnly": True, "role": role,
            "invalid": True,
        }
    source = str(entry.get("source") or entry.get("sourceName") or "").strip() or None
    revision = entry.get("revisionId", entry.get("sourceRevision",
                                                  entry.get("revision")))
    revision = str(revision).strip() if revision not in (None, "") else None
    raw_available = entry.get("availableAt")
    if raw_available in (None, ""):
        raw_available = entry.get("knownFrom", entry.get("known_from"))
    available = None
    date_only = False
    if raw_available not in (None, ""):
        available, date_only = _canonical_ts(
            raw_available, label=f"input[{source or '?'}].availableAt")
        if entry.get("dateOnly") is True:
            date_only = True
    quality = str(entry.get("evidenceQuality")
                  or entry.get("quality") or "").strip() or "unknown"
    declared_authoritative = entry.get("authoritative")
    authoritative_quality = quality in replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES
    authoritative = bool(
        available is not None and not date_only and authoritative_quality
        and declared_authoritative is not False
        and entry.get("diagnosticOnly") is not True)
    if declared_authoritative is True and not authoritative:
        authoritative = False
    fit_cutoff_raw = entry.get("fitInformationCutoff",
                               entry.get("fitCutoff"))
    fit_cutoff = None
    fit_cutoff_date_only = False
    if fit_cutoff_raw not in (None, ""):
        fit_cutoff, fit_cutoff_date_only = _canonical_ts(
            fit_cutoff_raw,
            label=f"input[{source or '?'}].fitInformationCutoff")
    return {
        "source": source,
        "revisionId": revision,
        "availableAt": available,
        "dateOnly": bool(date_only),
        "fitInformationCutoff": fit_cutoff,
        "fitInformationCutoffDateOnly": bool(fit_cutoff_date_only),
        "evidenceQuality": quality,
        "authoritative": authoritative,
        "diagnosticOnly": bool(not authoritative),
        "role": entry.get("role") or role,
    }


def _validate_case_provenance(prov, *, origin_iso, case_label,
                              require_authoritative):
    """Validate and compact one case's B03 input provenance."""
    missing_identity = []
    missing_availability = []
    non_authoritative = []
    normalized = []
    validation_result = None
    if not isinstance(prov, dict):
        missing_identity.append({
            "case": case_label, "source": "inputProvenance",
            "reason": "missing_input_provenance"})
        return {
            "present": False,
            "digest": None,
            "inputs": [],
            "normalizedInputs": [],
            "maxInputAvailability": None,
            "declaredMaxInputAvailability": None,
            "availabilityComplete": False,
            "authoritative": False,
            "missingInputIdentity": missing_identity,
            "missingInputAvailability": missing_availability,
            "nonAuthoritativeInputs": non_authoritative,
            "validation": None,
            "block": None,
        }
    raw_inputs = prov.get("inputs")
    if not isinstance(raw_inputs, list) or not raw_inputs:
        missing_identity.append({
            "case": case_label, "source": "inputProvenance.inputs",
            "reason": "no_inputs_recorded"})
        raw_inputs = []
    for index, raw in enumerate(raw_inputs):
        entry = _normalize_source_entry(raw, role="case_input")
        entry["inputIndex"] = index
        normalized.append(entry)
        if not entry["source"]:
            missing_identity.append({
                "case": case_label, "index": index, "source": None,
                "reason": "missing_input_source_identity"})
        if not entry["revisionId"]:
            missing_identity.append({
                "case": case_label, "index": index,
                "source": entry["source"],
                "reason": "missing_input_revision_identity"})
        if entry["dateOnly"]:
            missing_availability.append({
                "case": case_label, "source": entry["source"],
                "availableAt": entry["availableAt"],
                "reason": "date_only_availability_not_exact"})
        elif entry["availableAt"] is None:
            missing_availability.append({
                "case": case_label, "source": entry["source"],
                "reason": "missing_input_availability"})
        if not entry["authoritative"]:
            non_authoritative.append({
                "case": case_label, "source": entry["source"],
                "reason": "non_authoritative_input",
                "evidenceQuality": entry["evidenceQuality"]})
    computed_max = _max_timestamp(
        [entry["availableAt"] for entry in normalized
         if entry["availableAt"] is not None and not entry["dateOnly"]])
    declared_max_raw = prov.get("maxInputAvailability")
    declared_max = None
    if declared_max_raw not in (None, ""):
        declared_max, declared_date_only = _canonical_ts(
            declared_max_raw, label=f"{case_label}.maxInputAvailability")
        if declared_date_only:
            missing_availability.append({
                "case": case_label, "source": "maxInputAvailability",
                "availableAt": declared_max,
                "reason": "date_only_max_availability_not_exact"})
        if computed_max is not None and declared_max is not None and (
                _parse_ts(declared_max) != _parse_ts(computed_max)):
            _fail("input_provenance_max_mismatch",
                  f"{case_label}: declared maxInputAvailability "
                  f"{declared_max} disagrees with computed input maximum "
                  f"{computed_max}")
        if computed_max is None and declared_max is not None:
            # Declared max cannot establish availability when no input carries
            # an exact timestamp (derived bound is not authoritative).
            missing_availability.append({
                "case": case_label, "source": "maxInputAvailability",
                "availableAt": declared_max,
                "reason": "declared_max_without_exact_input_timestamps"})
    elif computed_max is not None:
        # For authoritative real evidence the canonical provenance block must
        # carry its aggregate maximum; allow legacy fixture shape to continue
        # only as diagnostic (handled below through authoritative=False).
        non_authoritative.append({
            "case": case_label, "source": "maxInputAvailability",
            "reason": "missing_declared_max_input_availability"})

    # Origin check on every input timestamp; future/equal origin is rejected
    # regardless of evidence kind (it is a hard leakage condition).
    origin_dt = _parse_ts(origin_iso)
    for entry in normalized:
        if entry["availableAt"] is None:
            continue
        available_dt = _parse_ts(entry["availableAt"])
        if available_dt > origin_dt:
            _fail("input_provenance_after_origin",
                  f"{case_label}: input {entry['source']} availability "
                  f"{entry['availableAt']} is after origin {origin_iso}")
        fit_cutoff = entry.get("fitInformationCutoff")
        if fit_cutoff not in (None, ""):
            if _parse_ts(fit_cutoff) > origin_dt:
                _fail("input_fit_cutoff_after_origin",
                      f"{case_label}: input {entry['source']} "
                      f"fitInformationCutoff {fit_cutoff} is after origin "
                      f"{origin_iso}")
            if entry.get("fitInformationCutoffDateOnly") and (
                    _parse_ts(fit_cutoff) >= origin_dt):
                _fail("input_fit_cutoff_after_origin",
                      f"{case_label}: input {entry['source']} date-only "
                      f"fitInformationCutoff {fit_cutoff} is not strictly "
                      f"before origin {origin_iso}")
    if declared_max is not None and _parse_ts(declared_max) > origin_dt:
        _fail("input_provenance_after_origin",
              f"{case_label}: maxInputAvailability {declared_max} is after "
              f"origin {origin_iso}")

    # Use the shared B01/B03 validators when available.  B03a owns canonical
    # recomputation; B04 additionally checks the universe eligibility fields
    # from B03b so a tampered aggregate flag alone cannot authorize a fit.
    try:
        from . import ml_features as mf
        validation_result = mf.validate_case_input_provenance(
            prov, origin=origin_iso,
            require_authoritative=bool(require_authoritative),
            allow_diagnostic=True,
            raise_on_leakage=False,
            raise_on_non_authoritative=False)
    except Exception as error:  # pragma: no cover - defensive seam
        if isinstance(error, FitLedgerError):
            raise
        validation_result = {
            "authoritative": False,
            "status": "validator_error",
            "error": str(error),
        }
        non_authoritative.append({
            "case": case_label, "source": "inputProvenance",
            "reason": f"provenance_validator_error:{error}"})
    if validation_result is not None:
        if validation_result.get("leakage"):
            _fail("input_provenance_after_origin",
                  f"{case_label}: provenance leakage "
                  f"{validation_result.get('leakageSources')}")
        if not validation_result.get("inputCutoffValid", True):
            _fail("input_provenance_after_origin",
                  f"{case_label}: input cutoff invalid")
        if validation_result.get("status") == "no_input_provenance_recorded":
            missing_identity.append({
                "case": case_label, "source": "inputProvenance",
                "reason": "no_input_provenance_recorded"})
        if not validation_result.get("authoritative"):
            non_authoritative.append({
                "case": case_label, "source": "inputProvenance",
                "reason": "validator_non_authoritative",
                "status": validation_result.get("status")})

    # Explicit aggregate flag must agree with recomputed provenance; a caller
    # cannot merely flip authoritative=True on date-only provenance.
    declared_authoritative = prov.get("authoritative")
    computed_authoritative = bool(
        normalized
        and not missing_identity
        and not missing_availability
        and not any(not entry["authoritative"] for entry in normalized)
        and computed_max is not None
        and declared_max is not None
        and _parse_ts(declared_max) == _parse_ts(computed_max)
        and prov.get("diagnosticOnly") is not True
        and (validation_result is None
             or (validation_result.get("authoritative")
                 and validation_result.get("status") == "authoritative_eligible")))
    if declared_authoritative is True and not computed_authoritative:
        missing_availability_or_reason = (
            "authoritative_flag_disagrees_with_recomputed_provenance")
        non_authoritative.append({
            "case": case_label, "source": "inputProvenance",
            "reason": missing_availability_or_reason})

    availability_complete = bool(
        normalized and not missing_identity and not missing_availability
        and computed_max is not None)
    authoritative = bool(computed_authoritative and availability_complete)
    if not computed_max and not missing_availability:
        missing_availability.append({
            "case": case_label, "source": "inputProvenance",
            "reason": "no_exact_input_availability"})

    digest = sha256_json(prov)
    return {
        "present": True,
        "digest": digest,
        "inputs": copy.deepcopy(raw_inputs),
        "normalizedInputs": normalized,
        "maxInputAvailability": computed_max if availability_complete else None,
        "partialMaxInputAvailability": computed_max,
        "declaredMaxInputAvailability": declared_max,
        "availabilityComplete": availability_complete,
        "authoritative": authoritative,
        "missingInputIdentity": missing_identity,
        "missingInputAvailability": missing_availability,
        "nonAuthoritativeInputs": non_authoritative,
        "validation": json_safe(validation_result) if validation_result else None,
        "block": copy.deepcopy(prov),
    }


def _validate_case_universe(universe, *, case_label):
    """Apply B03b origin-universe eligibility to a consumed fit case."""
    missing = []
    if not isinstance(universe, dict):
        return {
            "present": False,
            "eligible": False,
            "block": None,
            "missing": [{
                "case": case_label, "source": "caseUniverse",
                "reason": "missing_case_universe"}],
        }
    forecast_opportunity = universe.get("forecastOpportunity")
    activation_eligible = universe.get("authoritativeActivationEligible")
    if forecast_opportunity is not True:
        missing.append({
            "case": case_label, "source": "caseUniverse.forecastOpportunity",
            "reason": "forecast_opportunity_not_true",
            "value": forecast_opportunity})
    if activation_eligible is not True:
        missing.append({
            "case": case_label,
            "source": "caseUniverse.authoritativeActivationEligible",
            "reason": "authoritative_activation_eligible_not_true",
            "value": activation_eligible})
    if universe.get("diagnosticRetrospective") is True:
        missing.append({
            "case": case_label,
            "source": "caseUniverse.diagnosticRetrospective",
            "reason": "diagnostic_retrospective_universe"})
    if universe.get("retrospectiveMatchedCohort") is True:
        missing.append({
            "case": case_label,
            "source": "caseUniverse.retrospectiveMatchedCohort",
            "reason": "retrospective_matched_cohort_not_origin_universe"})
    for flag in ("authoritativeTeamClaimEligible", "authoritativeMatchupClaimEligible",
                 "originIdentityCertified", "originMatchupCertified"):
        if flag in universe and universe.get(flag) is not True:
            missing.append({
                "case": case_label, "source": f"caseUniverse.{flag}",
                "reason": f"{flag}_not_true", "value": universe.get(flag)})
    return {
        "present": True,
        "eligible": not missing,
        "block": copy.deepcopy(universe),
        "missing": missing,
    }


# ---------------------------------------------------------------------------
# Outcome revision observation evidence

def extract_outcome_revision_evidence(outcome, *, record=None, case_obj=None):
    """Extract observed verified outcome revision identity and timestamps.

    Only explicit observation/publication/verification timestamps are used.
    The target date is never used as an availability timestamp.  Any declared
    final/discipline/correction observation time participates in the maximum
    availability so an earlier-dated outcome whose final/corrected value was
    observed after an evaluation origin is rejected.
    """
    outcome = outcome if isinstance(outcome, dict) else {}
    record = record if isinstance(record, dict) else {}
    case_obj = case_obj if isinstance(case_obj, dict) else {}
    provenance = {}
    for source in (outcome, record, case_obj):
        value = source.get("revisionProvenance") if isinstance(source, dict) else None
        if isinstance(value, dict) and not provenance:
            provenance = value
    if not provenance and isinstance(outcome.get("revisionProvenance"), dict):
        provenance = outcome["revisionProvenance"]
    nested_outcome_evidence = outcome.get("outcomeEvidence")
    if not isinstance(nested_outcome_evidence, dict):
        nested_outcome_evidence = record.get("outcomeEvidence") if isinstance(
            record.get("outcomeEvidence"), dict) else {}
    revision_id, revision_key = _first_present(
        outcome, ("revisionId", "outcomeRevisionId", "sourceRevisionId"))
    if revision_id is None:
        revision_id, revision_key = _first_present(
            provenance, ("revisionId", "sourceRevisionId"))
    if revision_id is None:
        revision_id, revision_key = _first_present(
            nested_outcome_evidence,
            ("revisionId", "outcomeRevisionId", "sourceRevisionId"))
    if revision_id is None:
        revision_id, revision_key = _first_present(
            record, ("outcomeRevisionId", "outcome_revision_id"))
    if revision_id is None:
        revision_id, revision_key = _first_present(
            case_obj, ("outcomeRevisionId", "outcome_revision_id"))
    revision_id = str(revision_id) if revision_id not in (None, "") else None

    observations = []

    def collect(mapping, label, keys=_OBSERVATION_TIMESTAMP_KEYS):
        if not isinstance(mapping, dict):
            return
        for key in keys:
            if key not in mapping or mapping.get(key) in (None, ""):
                continue
            raw = mapping[key]
            available, date_only = _canonical_ts(
                raw, label=f"outcome[{label}.{key}]")
            observations.append({
                "source": f"{label}.{key}",
                "raw": raw if isinstance(raw, str) else str(raw),
                "availableAt": available,
                "dateOnly": bool(date_only),
            })

    collect(outcome, "outcome")
    collect(provenance, "revisionProvenance")
    collect(nested_outcome_evidence, "outcomeEvidence")
    # Explicit outcome-specific evidence blocks (never revisionChain, which
    # may retain later audit revisions not used by the selected outcome).
    for block_key in ("gradingFinal", "gradingEvidence", "finalCoverage",
                      "disciplineEvidence", "finalEvidence",
                      "disciplineVerification", "correctionEvidence"):
        block = outcome.get(block_key)
        if isinstance(block, dict):
            collect(block, f"outcome.{block_key}")
    for key in ("outcomeRevisionAvailableAt", "outcomeObservedAt",
                "verifiedOutcomeAvailableAt", "outcomeAvailableAt",
                "outcomeFinalObservedAt", "outcomeDisciplineObservedAt",
                "outcomeCorrectionObservedAt", "outcomeEvidenceQuality"):
        if key == "outcomeEvidenceQuality":
            continue
        if record.get(key) not in (None, ""):
            raw = record[key]
            available, date_only = _canonical_ts(
                raw, label=f"record.{key}")
            observations.append({
                "source": f"record.{key}",
                "raw": str(raw), "availableAt": available,
                "dateOnly": bool(date_only),
            })
        if case_obj.get(key) not in (None, ""):
            raw = case_obj[key]
            available, date_only = _canonical_ts(
                raw, label=f"case.{key}")
            observations.append({
                "source": f"case.{key}",
                "raw": str(raw), "availableAt": available,
                "dateOnly": bool(date_only),
            })

    # Deduplicate observations by (source, availableAt) preserving order.
    deduped = []
    seen = set()
    for item in observations:
        token = (item["source"], item["availableAt"], item["dateOnly"])
        if token in seen:
            continue
        seen.add(token)
        deduped.append(item)
    observations = deduped
    exact = [item["availableAt"] for item in observations
             if item["availableAt"] is not None and not item["dateOnly"]]
    observed_max = _max_timestamp(exact)
    any_date_only = any(item["dateOnly"] for item in observations)
    missing_identity = []
    missing_availability = []
    if revision_id is None:
        missing_identity.append({
            "source": "outcomeRevision",
            "reason": "missing_verified_outcome_revision_id"})
    if observations:
        if observed_max is None:
            missing_availability.append({
                "source": "outcomeRevision",
                "reason": "outcome_observation_only_date_level_approximation"})
    else:
        missing_availability.append({
            "source": "outcomeRevision",
            "reason": "missing_observed_outcome_revision_timestamp"})
    if any_date_only:
        missing_availability.append({
            "source": "outcomeRevision",
            "reason": "date_only_outcome_observation_not_exact"})

    quality = None
    for source in (provenance, outcome, nested_outcome_evidence, record, case_obj):
        if not isinstance(source, dict):
            continue
        found = (source.get("evidenceQuality") or source.get("quality")
                 or source.get("outcomeEvidenceQuality"))
        if found not in (None, ""):
            quality = str(found)
            break
    if quality is None:
        quality = "recorded_observation" if observed_max else "unknown"
    authoritative_flag = None
    for source in (provenance, outcome, nested_outcome_evidence):
        if isinstance(source, dict) and source.get("authoritative") is not None:
            authoritative_flag = bool(source.get("authoritative"))
            if authoritative_flag:
                break
    diagnostic_flag = bool(
        outcome.get("diagnosticOnly") is True
        or provenance.get("diagnosticOnly") is True)
    authoritative = bool(
        revision_id is not None and observed_max is not None
        and not any_date_only
        and quality in replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES
        and authoritative_flag is True
        and not diagnostic_flag)
    revision_source = None
    for source in (outcome, provenance, record, case_obj):
        if not isinstance(source, dict):
            continue
        for key in ("revisionSource", "outcomeRevisionSource", "source"):
            value = source.get(key)
            if value not in (None, ""):
                revision_source = str(value)
                break
        if revision_source:
            break
    return {
        "revisionId": revision_id,
        "revisionIdentityKey": revision_key,
        "revisionSource": revision_source,
        "observedAvailableAt": observed_max,
        "observations": observations,
        "dateOnly": any_date_only,
        "evidenceQuality": quality,
        "authoritative": authoritative,
        "declaredAuthoritative": authoritative_flag,
        "diagnosticOnly": diagnostic_flag or not authoritative,
        "missingInputIdentity": missing_identity,
        "missingInputAvailability": missing_availability,
        "provenanceBlock": copy.deepcopy(provenance) if provenance else None,
        "revisionContractVersion": (
            outcome.get("revisionContractVersion")
            or outcome.get("outcomeRevisionVersion")),
    }


# ---------------------------------------------------------------------------
# Component predictive artifact evidence

def _raw_component_bundle(package, component_id):
    if not isinstance(package, dict):
        return {}
    components = package.get("components")
    if components is None:
        components = package.get("bundles")
    if isinstance(components, dict):
        bundle = components.get(component_id)
        return bundle if isinstance(bundle, dict) else {}
    if isinstance(components, list):
        for bundle in components:
            if isinstance(bundle, dict) and str(
                    bundle.get("componentId") or "") == str(component_id):
                return bundle
    return {}


def _component_fit_summaries(comp):
    summaries = comp.get("fitManifestSummaries")
    if isinstance(summaries, list) and summaries:
        return [copy.deepcopy(item) for item in summaries
                if isinstance(item, dict)]
    manifest = comp.get("fitManifest")
    if isinstance(manifest, dict):
        return [{
            "fitManifestSha256": sha256_json(manifest),
            "fitInformationCutoff": manifest.get("fitInformationCutoff"),
            "maxInputAvailability": manifest.get("maxInputAvailability"),
            "maxInputAvailabilitySource": manifest.get("maxInputAvailabilitySource"),
            "maxInputAvailabilityEvidenceQuality": manifest.get(
                "maxInputAvailabilityEvidenceQuality"),
            "authoritative": manifest.get("authoritative"),
            "inputs": copy.deepcopy(manifest.get("inputs") or []),
        }]
    manifests = comp.get("fitManifests")
    if isinstance(manifests, dict):
        result = []
        for item in manifests.values():
            if isinstance(item, dict):
                result.append({
                    "fitManifestSha256": sha256_json(item),
                    "fitInformationCutoff": item.get("fitInformationCutoff"),
                    "maxInputAvailability": item.get("maxInputAvailability"),
                    "maxInputAvailabilitySource": item.get(
                        "maxInputAvailabilitySource"),
                    "maxInputAvailabilityEvidenceQuality": item.get(
                        "maxInputAvailabilityEvidenceQuality"),
                    "authoritative": item.get("authoritative"),
                    "inputs": copy.deepcopy(item.get("inputs") or []),
                })
        if result:
            return result
    return []


def _build_component_evidence(*, case, component_id, package):
    comp = (case.get("components") or {}).get(component_id)
    comp = comp if isinstance(comp, dict) else {}
    bundle = _raw_component_bundle(package, component_id)
    component_version = (
        comp.get("componentVersion") or bundle.get("componentVersion")
        or case.get("componentVersion"))
    component_role = comp.get("componentRole") or bundle.get("componentRole")
    output_kind = comp.get("outputKind") or bundle.get("outputKind")
    bundle_version = comp.get("bundleVersion") or bundle.get("bundleVersion")
    source_versions = comp.get("sourceVersions") or bundle.get("sourceVersions")
    summaries = _component_fit_summaries(comp)
    if not summaries:
        # Fall back to component-level validated fields propagated by A10a.
        if comp.get("fitManifestHashes") or comp.get("trainingCutoff"):
            summaries = [{
                "fitManifestSha256": None,
                "fitManifestHashes": list(comp.get("fitManifestHashes") or []),
                "fitInformationCutoff": comp.get("trainingCutoff"),
                "maxInputAvailability": comp.get("fitMaxInputAvailability"),
                "maxInputAvailabilitySource": comp.get(
                    "fitMaxInputAvailabilitySource"),
                "maxInputAvailabilityEvidenceQuality": comp.get(
                    "fitMaxInputAvailabilityEvidenceQuality"),
                "authoritative": comp.get("fitManifestAuthoritative"),
                "inputs": copy.deepcopy(comp.get("fitInputs") or []),
            }]
    hashes = []
    declared_hashes = list(comp.get("fitManifestHashes") or [])
    declared_hashes.extend(
        item.get("fitManifestSha256") for item in summaries
        if item.get("fitManifestSha256"))
    declared_hashes.extend(
        h for item in summaries for h in (item.get("fitManifestHashes") or []))
    for value in declared_hashes:
        if value not in (None, "") and str(value) not in hashes:
            hashes.append(str(value))
    hashes.sort()
    cutoffs = []
    max_availabilities = []
    max_availability_source = None
    max_availability_quality = None
    fit_authoritative = bool(summaries) and all(
        item.get("authoritative") is True for item in summaries)
    fit_inputs = []
    missing_identity = []
    missing_availability = []
    non_authoritative = []
    for item in summaries:
        cutoff = item.get("fitInformationCutoff")
        if cutoff not in (None, ""):
            cutoffs.append(cutoff)
        source = str(item.get("maxInputAvailabilitySource") or "")
        quality = item.get("maxInputAvailabilityEvidenceQuality")
        max_avail = item.get("maxInputAvailability")
        if max_avail not in (None, ""):
            max_availabilities.append(max_avail)
            parsed_avail = max_avail
            if max_availability_source is None or (
                    _parse_ts(parsed_avail) >= _parse_ts(max_availability_source[0])):
                max_availability_source = (parsed_avail, source or None)
                max_availability_quality = quality
        if ("derived" in source.casefold() or "conservative_bound" in source.casefold()
                or str(quality or "").casefold() in (
                    "derived_conservative_bound", "date_level_approximation",
                    "unknown")):
            if max_avail is not None:
                missing_availability.append({
                    "component": component_id,
                    "reason": "component_fit_availability_is_derived_bound",
                    "maxInputAvailabilitySource": source,
                    "maxInputAvailabilityEvidenceQuality": quality,
                })
        if not item.get("authoritative"):
            non_authoritative.append({
                "component": component_id,
                "reason": "component_fit_manifest_not_authoritative"})
        for raw_input in item.get("inputs") or []:
            normalized = _normalize_source_entry(
                raw_input, role=f"component_fit:{component_id}")
            fit_inputs.append(normalized)
            if normalized["availableAt"] and normalized["dateOnly"]:
                missing_availability.append({
                    "component": component_id,
                    "source": normalized["source"],
                    "reason": "date_only_component_fit_input_availability"})
    if not component_version:
        missing_identity.append({
            "component": component_id,
            "reason": "missing_component_predictive_artifact_version"})
    if not hashes and not comp.get("fitManifestHashes"):
        missing_identity.append({
            "component": component_id,
            "reason": "missing_component_fit_manifest_hash"})
    if not summaries:
        missing_identity.append({
            "component": component_id,
            "reason": "missing_component_fit_manifest_evidence"})
        missing_availability.append({
            "component": component_id,
            "reason": "missing_component_fit_input_availability"})
    max_fit_cutoff = _max_timestamp(cutoffs)
    max_fit_availability = _max_timestamp(max_availabilities)
    # Component artifact descriptor binds predictive artifact identity and
    # the fold/case fit-manifest hashes.
    descriptor = {
        "componentId": str(component_id),
        "componentVersion": str(component_version) if component_version else None,
        "componentRole": component_role,
        "outputKind": output_kind,
        "bundleVersion": bundle_version,
        "sourceVersions": source_versions,
        "fitManifestHashes": list(hashes),
        "fitInformationCutoffMax": max_fit_cutoff,
    }
    component_artifact_sha256 = sha256_json(descriptor)
    declared_artifact_sha = None
    for source in (comp, bundle):
        if not isinstance(source, dict):
            continue
        for key in ("predictiveArtifactSha256", "componentArtifactSha256",
                    "artifactSha256", "modelArtifactSha256"):
            value = source.get(key)
            if value not in (None, ""):
                declared_artifact_sha = str(value)
                break
        if declared_artifact_sha:
            break
    normalized_fit_inputs = [{
        "source": entry["source"], "revisionId": entry["revisionId"],
        "availableAt": entry["availableAt"],
        "evidenceQuality": entry["evidenceQuality"],
        "authoritative": entry["authoritative"],
        "dateOnly": entry["dateOnly"], "role": entry["role"],
    } for entry in fit_inputs]
    # Deduplicate deterministic input list.
    seen = set()
    compact_inputs = []
    for entry in sorted(normalized_fit_inputs,
                        key=lambda item: (
                            str(item["source"]), str(item["revisionId"]),
                            str(item["availableAt"]), str(item["role"]),
                            str(item["evidenceQuality"]))):
        token = canonical_json(entry)
        if token in seen:
            continue
        seen.add(token)
        compact_inputs.append(entry)
    return {
        "componentId": str(component_id),
        "componentVersion": str(component_version) if component_version else None,
        "componentRole": component_role,
        "outputKind": output_kind,
        "bundleVersion": bundle_version,
        "sourceVersions": json_safe(source_versions),
        "fitManifestHashes": hashes,
        "fitInformationCutoff": max_fit_cutoff,
        "fitMaxInputAvailability": (
            max_fit_availability if summaries else None),
        "fitMaxInputAvailabilitySource": (
            max_availability_source[1] if max_availability_source else None),
        "fitMaxInputAvailabilityEvidenceQuality": max_availability_quality,
        "fitManifestAuthoritative": bool(fit_authoritative),
        "fitInputs": compact_inputs,
        "componentArtifactSha256": component_artifact_sha256,
        "declaredPredictiveArtifactSha256": declared_artifact_sha,
        "missingInputIdentity": missing_identity,
        "missingInputAvailability": missing_availability,
        "nonAuthoritativeInputs": non_authoritative,
    }


def _component_descriptor_from_fields(comp):
    if not isinstance(comp, dict):
        comp = {}
    return {
        "componentId": str(comp.get("componentId") or ""),
        "componentVersion": (
            str(comp.get("componentVersion"))
            if comp.get("componentVersion") not in (None, "") else None),
        "componentRole": comp.get("componentRole"),
        "outputKind": comp.get("outputKind"),
        "bundleVersion": comp.get("bundleVersion"),
        "sourceVersions": comp.get("sourceVersions"),
        "fitManifestHashes": sorted(
            str(item) for item in (comp.get("fitManifestHashes") or [])
            if item not in (None, "")),
        "fitInformationCutoffMax": comp.get("fitInformationCutoff"),
    }


# ---------------------------------------------------------------------------
# Case record construction

def _case_component_descriptor(case, component_id):
    comp = (case.get("components") or {}).get(component_id)
    if not isinstance(comp, dict):
        comp = {}
    descriptor = {
        "componentId": str(component_id),
        "componentVersion": str(comp.get("componentVersion")) if comp.get(
            "componentVersion") not in (None, "") else None,
        "componentRole": comp.get("componentRole"),
        "outputKind": comp.get("outputKind"),
        "bundleVersion": comp.get("bundleVersion"),
        "sourceVersions": comp.get("sourceVersions"),
        "fitManifestHashes": sorted(str(h) for h in (
            comp.get("fitManifestHashes") or []) if h not in (None, "")),
        "fitInformationCutoffMax": comp.get("trainingCutoff"),
    }
    return descriptor


def _outcome_info_for_case(case):
    raw = case.get("outcome")
    if isinstance(raw, dict) and (
            raw.get("revisionId") or raw.get("revisionAvailableAt")
            or raw.get("revisionProvenance")
            or raw.get("observedAvailableAt") or raw.get("observations")):
        return extract_outcome_revision_evidence(raw)
    stored = case.get("outcomeEvidence")
    if isinstance(stored, dict) and (
            stored.get("revisionId") or stored.get("observedAvailableAt")
            or stored.get("observations")):
        observations = [
            item for item in (stored.get("observations") or [])
            if isinstance(item, dict)]
        observed = stored.get("observedAvailableAt")
        date_only = bool(stored.get("dateOnly"))
        if not observations and observed not in (None, ""):
            observations = [{
                "source": "outcomeEvidence.observedAvailableAt",
                "availableAt": observed,
                "dateOnly": date_only,
            }]
        exact = [item.get("availableAt") for item in observations
                 if item.get("availableAt") is not None
                 and not item.get("dateOnly")]
        if not date_only and observed is not None:
            exact.append(observed)
        observed_max = _max_timestamp(exact) if not date_only else None
        missing_identity = []
        missing_availability = []
        if not stored.get("revisionId"):
            missing_identity.append({
                "source": "outcomeRevision",
                "reason": "missing_verified_outcome_revision_id"})
        if observed_max is None:
            missing_availability.append({
                "source": "outcomeRevision",
                "reason": ("date_only_outcome_observation_not_exact"
                           if date_only or any(
                               item.get("dateOnly") for item in observations)
                           else "missing_observed_outcome_revision_timestamp")})
        quality = str(stored.get("evidenceQuality") or "unknown")
        declared_auth = stored.get("declaredAuthoritative")
        revision_auth = stored.get("revisionAuthoritative")
        if revision_auth is None:
            revision_auth = bool(
                stored.get("authoritative") and declared_auth is not False)
        authoritative = bool(
            stored.get("revisionId") and observed_max is not None
            and not date_only
            and quality in replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES
            and revision_auth is True
            and stored.get("diagnosticOnly") is not True)
        return {
            "revisionId": stored.get("revisionId"),
            "revisionSource": stored.get("revisionSource"),
            "observedAvailableAt": observed_max,
            "observations": observations,
            "dateOnly": date_only,
            "evidenceQuality": quality,
            "authoritative": authoritative,
            "declaredAuthoritative": declared_auth,
            "diagnosticOnly": bool(
                stored.get("diagnosticOnly") or not authoritative),
            "missingInputIdentity": missing_identity,
            "missingInputAvailability": missing_availability,
            "provenanceBlock": stored.get("revisionProvenance"),
            "revisionContractVersion": None,
        }
    return extract_outcome_revision_evidence(
        raw if isinstance(raw, dict) else {}, record=case)


def _build_consumed_case(case, *, component_ids, package, roles):
    case_id = str(case.get("caseId") or "")
    outcome_id = str(case.get("outcomeId") or "")
    origin_iso = replay.canonical_origin(case.get("origin"),
                                         context=f"ledger case {case_id}")
    target_date = str(case.get("targetDate") or "")[:10]
    game_id = str(case.get("gameId") or "")
    player_id = str(case.get("playerId") or "")
    expected_case_id = replay.case_id(origin_iso, target_date, player_id, game_id)
    expected_outcome_id = "|".join(
        (target_date, game_id, player_id))
    identity_problems = []
    if not case_id or case_id != expected_case_id:
        identity_problems.append({
            "reason": "case_id_mismatch",
            "caseId": case_id, "expected": expected_case_id})
    if not outcome_id or outcome_id != expected_outcome_id:
        identity_problems.append({
            "reason": "outcome_id_mismatch",
            "outcomeId": outcome_id, "expected": expected_outcome_id})
    case_weight_raw = case.get("caseWeight", 1.0)
    try:
        case_weight = float(case_weight_raw)
    except (TypeError, ValueError):
        case_weight = 0.0
        identity_problems.append({
            "reason": "invalid_case_weight", "value": case_weight_raw})
    if not math.isfinite(case_weight) or case_weight <= 0:
        identity_problems.append({
            "reason": "nonpositive_case_weight", "value": case_weight})

    prov = _extract_case_provenance(case)
    prov_info = _validate_case_provenance(
        prov, origin_iso=origin_iso, case_label=case_id,
        require_authoritative=False)
    universe = _extract_case_universe(case)
    universe_info = _validate_case_universe(universe, case_label=case_id)
    outcome_info = _outcome_info_for_case(case)

    missing_identity = list(identity_problems)
    missing_identity.extend(prov_info["missingInputIdentity"])
    missing_identity.extend(universe_info["missing"])
    missing_identity.extend(outcome_info["missingInputIdentity"])
    missing_availability = list(prov_info["missingInputAvailability"])
    missing_availability.extend(outcome_info["missingInputAvailability"])
    non_authoritative = list(prov_info["nonAuthoritativeInputs"])
    if not universe_info["eligible"]:
        non_authoritative.extend([
            {"case": case_id, "source": item["source"], "reason": item["reason"]}
            for item in universe_info["missing"]])
    if not outcome_info["authoritative"]:
        non_authoritative.append({
            "case": case_id, "source": "outcomeRevision",
            "reason": "non_authoritative_outcome_revision_evidence",
            "evidenceQuality": outcome_info["evidenceQuality"],
            "declaredAuthoritative": outcome_info["declaredAuthoritative"]})

    source_entries = []
    for entry in prov_info["normalizedInputs"]:
        entry_copy = dict(entry)
        entry_copy["role"] = "case_input"
        source_entries.append(entry_copy)
    compact_observations = []
    seen_obs = set()
    for obs in outcome_info.get("observations") or []:
        obs_token = (obs.get("availableAt"), bool(obs.get("dateOnly")))
        if obs_token in seen_obs:
            continue
        seen_obs.add(obs_token)
        compact_observations.append({
            "source": obs.get("source"),
            "availableAt": obs.get("availableAt"),
            "dateOnly": bool(obs.get("dateOnly")),
        })
    if compact_observations:
        for obs in compact_observations:
            source_entries.append({
                "source": "verified_outcome_revision",
                "revisionId": outcome_info["revisionId"],
                "availableAt": obs["availableAt"],
                "dateOnly": obs["dateOnly"],
                "evidenceQuality": outcome_info["evidenceQuality"],
                "authoritative": bool(
                    outcome_info["authoritative"] and not obs["dateOnly"]),
                "diagnosticOnly": bool(
                    obs["dateOnly"] or not outcome_info["authoritative"]),
                "role": "outcome_observation",
            })
    elif outcome_info["revisionId"] or outcome_info["missingInputIdentity"]:
        source_entries.append({
            "source": "verified_outcome_revision",
            "revisionId": outcome_info["revisionId"],
            "availableAt": None,
            "dateOnly": False,
            "evidenceQuality": outcome_info["evidenceQuality"],
            "authoritative": False,
            "diagnosticOnly": True,
            "role": "outcome_observation",
        })

    component_results = {}
    for cid in component_ids:
        comp_evidence = _build_component_evidence(
            case=case, component_id=cid, package=package)
        component_results[cid] = comp_evidence
        missing_identity.extend(
            {"case": case_id, **item}
            for item in comp_evidence["missingInputIdentity"])
        missing_availability.extend(
            {"case": case_id, **item}
            for item in comp_evidence["missingInputAvailability"])
        non_authoritative.extend(
            {"case": case_id, **item}
            for item in comp_evidence["nonAuthoritativeInputs"])
        source_entries.extend({
            "source": entry.get("source"),
            "revisionId": entry.get("revisionId"),
            "availableAt": entry.get("availableAt"),
            "dateOnly": bool(entry.get("dateOnly")),
            "evidenceQuality": entry.get("evidenceQuality") or "unknown",
            "authoritative": bool(entry.get("authoritative")),
            "diagnosticOnly": bool(entry.get("diagnosticOnly")
                                   if "diagnosticOnly" in entry
                                   else not entry.get("authoritative")),
            "role": entry.get("role"),
        } for entry in comp_evidence["fitInputs"])
        if comp_evidence["fitMaxInputAvailability"] is None and not any(
                item.get("component") == cid
                and "availability" in str(item.get("reason"))
                for item in comp_evidence["missingInputAvailability"]):
            missing_availability.append({
                "case": case_id, "component": cid,
                "reason": "missing_component_fit_max_input_availability"})

    # Explicit exact availability only from non-date-only observed entries.
    exact_entries = [entry for entry in source_entries
                     if entry.get("availableAt") is not None
                     and not entry.get("dateOnly")]
    partial_max = _max_timestamp([entry["availableAt"] for entry in exact_entries])
    availability_complete = bool(
        not missing_identity and not missing_availability
        and exact_entries and partial_max is not None)
    max_availability = partial_max if availability_complete else None
    max_availability_quality = "unknown"
    if partial_max is not None:
        for entry in exact_entries:
            if _parse_ts(entry["availableAt"]) == _parse_ts(partial_max):
                quality = str(entry.get("evidenceQuality") or "unknown")
                if quality in replay.INPUT_EVIDENCE_QUALITIES:
                    max_availability_quality = quality
                if entry.get("authoritative"):
                    break

    # Authoritative case requires canonical provenance, universe eligibility,
    # observed verified outcome revision, and authoritative component fit
    # evidence.  Synthetic/legacy diagnostic evidence remains non-authoritative.
    components_authoritative = bool(component_results) and all(
        comp["fitManifestAuthoritative"]
        and not comp["missingInputIdentity"]
        and not comp["missingInputAvailability"]
        and not comp["nonAuthoritativeInputs"]
        for comp in component_results.values())
    authoritative = bool(
        not identity_problems
        and prov_info["authoritative"]
        and universe_info["eligible"]
        and outcome_info["authoritative"]
        and components_authoritative
        and availability_complete
        and not non_authoritative)
    # Compact deterministic source input records (deduplicated).
    seen = set()
    compact_source_entries = []
    for entry in sorted(source_entries, key=lambda item: (
            str(item.get("source")), str(item.get("revisionId")),
            str(item.get("availableAt")), str(item.get("role")),
            str(item.get("evidenceQuality")))):
        token = canonical_json(entry)
        if token in seen:
            continue
        seen.add(token)
        compact_source_entries.append(entry)

    fold_raw = case.get("fold")
    try:
        fold = int(fold_raw) if fold_raw not in (None, "") else None
    except (TypeError, ValueError):
        fold = fold_raw

    return {
        "caseId": case_id,
        "outcomeId": outcome_id,
        "fold": fold,
        "split": case.get("split"),
        "origin": origin_iso,
        "targetDate": target_date,
        "gameId": game_id,
        "playerId": player_id,
        "caseWeight": case_weight,
        "baselineScaleEligible": bool(case.get("_baselineScaleEligible")),
        "ledgerRoles": sorted(set(roles)),
        "inputProvenanceDigest": prov_info["digest"],
        "inputProvenance": prov_info["block"],
        "inputProvenanceAuthoritative": bool(prov_info["authoritative"]),
        "inputProvenanceMaxInputAvailability": prov_info["maxInputAvailability"],
        "caseUniverse": universe_info["block"],
        "caseUniverseEligible": bool(universe_info["eligible"]),
        "outcomeEvidence": {
            "revisionId": outcome_info["revisionId"],
            "revisionSource": outcome_info["revisionSource"],
            "observedAvailableAt": outcome_info["observedAvailableAt"],
            "observations": compact_observations,
            "dateOnly": outcome_info["dateOnly"],
            "evidenceQuality": outcome_info["evidenceQuality"],
            "authoritative": outcome_info["authoritative"],
            "declaredAuthoritative": outcome_info["declaredAuthoritative"],
            "diagnosticOnly": outcome_info["diagnosticOnly"],
            "revisionContractVersion": outcome_info["revisionContractVersion"],
        },
        "components": component_results,
        "missingInputIdentity": missing_identity,
        "missingInputAvailability": missing_availability,
        "nonAuthoritativeInputs": non_authoritative,
        "partialMaxInputAvailability": partial_max,
        "maxInputAvailability": max_availability,
        "maxInputAvailabilityEvidenceQuality": max_availability_quality,
        "availabilityComplete": availability_complete,
        "authoritative": authoritative,
        "diagnosticOnly": bool(not authoritative),
    }


# ---------------------------------------------------------------------------
# Ledger construction / hashing

def _membership_block(consumed_cases):
    folds = {}
    fold_by_case = {}
    case_weights = {}
    outcome_ids = set()
    for case in consumed_cases:
        fold = case.get("fold")
        fold_key = str(fold) if fold is not None else "unfolded"
        bucket = folds.setdefault(fold_key, {
            "fold": fold, "caseIds": [], "outcomeIds": [],
            "caseWeights": {},
        })
        bucket["caseIds"].append(case["caseId"])
        bucket["outcomeIds"].append(case["outcomeId"])
        bucket["caseWeights"][case["caseId"]] = float(case["caseWeight"])
        fold_by_case[case["caseId"]] = fold_key
        case_weights[case["caseId"]] = float(case["caseWeight"])
        outcome_ids.add(case["outcomeId"])
    fold_summaries = {}
    for fold_key in sorted(folds, key=lambda key: (
            int(key) if str(key).lstrip("-").isdigit() else 10**9, str(key))):
        bucket = folds[fold_key]
        case_ids = sorted(set(bucket["caseIds"]))
        outcome_list = sorted(set(bucket["outcomeIds"]))
        fold_max = _max_timestamp(
            [case["maxInputAvailability"] for case in consumed_cases
             if str(case.get("fold")) == fold_key
             and case.get("maxInputAvailability") is not None])
        fold_cutoff = _max_timestamp(
            [comp.get("fitInformationCutoff")
             for case in consumed_cases
             if str(case.get("fold")) == fold_key
             for comp in (case.get("components") or {}).values()
             if comp.get("fitInformationCutoff")])
        fold_summaries[fold_key] = {
            "fold": bucket["fold"],
            "caseIds": case_ids,
            "caseIdsSha256": sha256_json(case_ids),
            "caseCount": len(case_ids),
            "outcomeIds": outcome_list,
            "outcomeIdsSha256": sha256_json(outcome_list),
            "outcomeCount": len(outcome_list),
            "caseWeights": {cid: bucket["caseWeights"][cid]
                            for cid in sorted(bucket["caseWeights"])},
            "caseWeightSum": float(sum(bucket["caseWeights"].values())),
            "maxInputAvailability": fold_max,
            "fitInformationCutoffMax": fold_cutoff,
        }
    all_case_ids = sorted(case_weights)
    all_outcome_ids = sorted(outcome_ids)
    weighted_cases = {
        "caseWeights": {cid: case_weights[cid] for cid in all_case_ids},
        "foldByCase": {cid: fold_by_case[cid] for cid in all_case_ids},
        "outcomeByCase": {case["caseId"]: case["outcomeId"]
                          for case in sorted(consumed_cases,
                                             key=lambda item: item["caseId"])},
    }
    exact_payload = {
        "caseIds": all_case_ids,
        "outcomeIds": all_outcome_ids,
        "foldByCase": weighted_cases["foldByCase"],
        "outcomeByCase": weighted_cases["outcomeByCase"],
        "caseWeights": weighted_cases["caseWeights"],
    }
    return {
        "folds": fold_summaries,
        "allCaseIds": all_case_ids,
        "allCaseIdsSha256": sha256_json(all_case_ids),
        "allOutcomeIds": all_outcome_ids,
        "outcomeIdsSha256": sha256_json(all_outcome_ids),
        "caseWeights": weighted_cases["caseWeights"],
        "caseWeightsSha256": sha256_json(weighted_cases["caseWeights"]),
        "foldByCase": weighted_cases["foldByCase"],
        "outcomeByCase": weighted_cases["outcomeByCase"],
        "exactMembershipSha256": sha256_json(exact_payload),
        "caseCount": len(all_case_ids),
        "outcomeCount": len(all_outcome_ids),
    }


def _input_content_payload(ledger):
    """Deterministic content covered by consumedInputDigest.

    Excludes the historical recomputation timestamp and artifact bindings.
    """
    excluded = {
        "ledgerSha256", "consumedInputDigest", "artifactBindings",
        "historicalRecomputationUtc", "executionTimestamp", "createdUtc",
        "recomputationNote", "recomputationTimeSemantics",
    }
    return {key: copy.deepcopy(value) for key, value in ledger.items()
            if key not in excluded}


def _finalize_ledger(ledger):
    """Recompute deterministic digests after building/updating a ledger."""
    ledger = json_safe(copy.deepcopy(ledger))
    ledger["artifactBindings"] = sorted(
        ledger.get("artifactBindings") or [],
        key=lambda item: (str(item.get("role")), str(item.get("bindingVersion"))))
    ledger["consumedInputDigest"] = sha256_json(_input_content_payload(ledger))
    payload = {key: value for key, value in ledger.items()
               if key != "ledgerSha256"}
    ledger["ledgerSha256"] = sha256_json(payload)
    return ledger


def _aggregate_component_descriptors(consumed_cases, component_ids):
    component_results = {}
    for cid in component_ids:
        entries = []
        hashes = set()
        cutoffs = []
        availabilities = []
        versions = set()
        roles = set()
        output_kinds = set()
        authoritative = True
        missing_identity = []
        missing_availability = []
        for case in consumed_cases:
            comp = (case.get("components") or {}).get(cid)
            if not isinstance(comp, dict):
                missing_identity.append({
                    "component": cid, "caseId": case.get("caseId"),
                    "reason": "missing_component_case_evidence"})
                authoritative = False
                continue
            hashes.update(comp.get("fitManifestHashes") or [])
            if comp.get("fitInformationCutoff"):
                cutoffs.append(comp["fitInformationCutoff"])
            if comp.get("fitMaxInputAvailability"):
                availabilities.append(comp["fitMaxInputAvailability"])
            if comp.get("componentVersion"):
                versions.add(str(comp["componentVersion"]))
            if comp.get("componentRole"):
                roles.add(str(comp["componentRole"]))
            if comp.get("outputKind"):
                output_kinds.add(str(comp["outputKind"]))
            authoritative = authoritative and bool(
                comp.get("fitManifestAuthoritative"))
            missing_identity.extend(comp.get("missingInputIdentity") or [])
            missing_availability.extend(
                comp.get("missingInputAvailability") or [])
            entries.append({
                "caseId": case.get("caseId"),
                "fold": case.get("fold"),
                "componentArtifactSha256": comp.get("componentArtifactSha256"),
                "fitManifestHashes": comp.get("fitManifestHashes"),
                "fitInformationCutoff": comp.get("fitInformationCutoff"),
                "fitMaxInputAvailability": comp.get("fitMaxInputAvailability"),
            })
        component_results[cid] = {
            "componentId": str(cid),
            "componentVersions": sorted(versions),
            "componentRoles": sorted(roles),
            "outputKinds": sorted(output_kinds),
            "fitManifestHashes": sorted(str(h) for h in hashes),
            "fitInformationCutoffMax": _max_timestamp(cutoffs),
            "fitMaxInputAvailability": _max_timestamp(availabilities),
            "authoritative": bool(authoritative and entries),
            "missingInputIdentity": missing_identity,
            "missingInputAvailability": missing_availability,
            "caseArtifactBindingSha256": sha256_json(entries),
        }
    return component_results


def build_fit_consumed_input_ledger(
    *, role, cases, component_ids, evidence_kind,
    execution_timestamp=None, fit_information_cutoff=None,
    earliest_evaluated_origin=None, earliest_evaluated_target=None,
    evaluated_outcome_ids=None, target_date_min=None, target_date_max=None,
    synthetic_only=False, not_real_evidence=False, package=None,
    role_metadata=None, context="fit input ledger",
    validation_mode="production", source_verifier=None,
):
    """Build a consumed-input ledger from validated earlier-fold cases.

    ``cases`` must carry canonical identity/fold/caseWeight, B03-shaped
    ``inputProvenance`` and ``caseUniverse`` plus verified outcome revision
    evidence and component fit evidence (A10a cohort cases or equivalent).
    Explicit fixture/diagnostic provenance remains synthetic/diagnostic in all
    modes; production real mode rejects such input before fit.
    """
    if role not in FIT_LEDGER_ROLES:
        _fail("invalid_fit_ledger_role",
              f"{context}: unknown fit ledger role {role!r}")
    if validation_mode not in mek.VALIDATION_MODES:
        _fail("invalid_fit_ledger_mode",
              f"{context}: unsupported validation_mode {validation_mode!r}")
    component_ids = [str(cid) for cid in (component_ids or [])]
    if not component_ids:
        _fail("missing_fit_component_ids",
              f"{context}: consumed-input ledger requires component_ids")
    evidence_kind = str(evidence_kind or "unspecified")
    case_list = list(cases or [])
    if not case_list:
        _fail("missing_fit_input_cases",
              f"{context}: consumed-input ledger requires earlier-fold cases")
    structural_only = validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE
    initial_disposition = mek.inspect_evidence(
        {"package": package if isinstance(package, dict) else {},
         "cases": case_list},
        requested_evidence_kind=evidence_kind, context=context,
        root_label="fitInput", validation_mode=validation_mode,
        source_verifier=source_verifier)
    if initial_disposition["realModeRequested"] and not structural_only:
        conflict_reason = mek.real_mode_conflict_reason(initial_disposition)
        if conflict_reason is not None:
            _fail("synthetic_real_evidence_conflict",
                  f"{context}: {conflict_reason}",
                  markers=initial_disposition["markers"][:8])
        if not initial_disposition["authoritativeEligible"] and (
                initial_disposition["blockerCodes"]):
            # Production real mode requires independently verified source
            # identity; never treat absent fixture markers as real proof.
            codes = list(initial_disposition["blockerCodes"])
            _fail(codes[0],
                  f"{context}: real evidence consumed-input ledger requires "
                  "independently verified frozen source identity and "
                  f"compatible source/manifest provenance (blockers={codes})")
    synthetic_flag = bool(
        synthetic_only or not_real_evidence or structural_only
        or initial_disposition["fixtureOnly"]
        or initial_disposition["syntheticOnly"]
        or str(evidence_kind).casefold() == "synthetic_fixture"
        or mek.is_fixture_evidence_kind(evidence_kind))
    not_real_flag = bool(
        not_real_evidence or synthetic_flag
        or initial_disposition["notRealEvidence"]
        or not initial_disposition["authoritativeEligible"]
        and initial_disposition["realModeRequested"])
    # Preserve the canonical effective evidence kind on derived ledgers so
    # downstream consumers cannot mistake a fixture/structural ledger for real.
    if structural_only:
        ledger_evidence_kind = "contract_fixture"
    elif synthetic_flag:
        ledger_evidence_kind = (
            initial_disposition["evidenceKind"]
            if initial_disposition["evidenceKind"] in (
                "contract_fixture", "diagnostic_fixture", "synthetic_fixture")
            else ("synthetic_fixture"
                  if str(evidence_kind).casefold() == "synthetic_fixture"
                  else (initial_disposition["evidenceKind"] or "synthetic_fixture")))
    elif initial_disposition["realModeRequested"] and \
            initial_disposition["authoritativeEligible"]:
        ledger_evidence_kind = "real"
    else:
        ledger_evidence_kind = str(evidence_kind)
    roles_by_case = {}
    for case in case_list:
        roles = []
        # Roles are refined by the caller through case['_ledgerRoles'] if set.
        if isinstance(case.get("_ledgerRoles"), (list, tuple, set)):
            roles.extend(str(item) for item in case["_ledgerRoles"])
        if not roles:
            roles.append("weight_fit" if role == "ensemble_weights"
                         else "calibration_consumed_outcome")
        roles_by_case[id(case)] = roles
    consumed = []
    for case in sorted(case_list, key=lambda item: (
            str(item.get("fold", "")), str(item.get("targetDate", "")),
            str(item.get("origin", "")), str(item.get("caseId", "")))):
        consumed.append(_build_consumed_case(
            case, component_ids=component_ids, package=package,
            roles=roles_by_case.get(id(case), [role])))
    # Duplicate case/outcome guard.
    seen_cases = set()
    for case in consumed:
        if case["caseId"] in seen_cases:
            _fail("duplicate_case", f"{context}: duplicate consumed caseId {case['caseId']}")
        seen_cases.add(case["caseId"])
    membership = _membership_block(consumed)
    consumed_components = _aggregate_component_descriptors(consumed, component_ids)

    missing_identity = []
    missing_availability = []
    non_authoritative = []
    for case in consumed:
        missing_identity.extend(case["missingInputIdentity"])
        missing_availability.extend(case["missingInputAvailability"])
        non_authoritative.extend(case["nonAuthoritativeInputs"])
    for comp in consumed_components.values():
        missing_identity.extend(comp["missingInputIdentity"])
        missing_availability.extend(comp["missingInputAvailability"])

    all_availability_complete = bool(
        consumed and all(case["availabilityComplete"] for case in consumed)
        and not missing_identity and not missing_availability)
    max_input_availability = (
        _max_timestamp([case["maxInputAvailability"] for case in consumed
                        if case["maxInputAvailability"] is not None])
        if all_availability_complete else None)
    partial_max = _max_timestamp(
        [case["partialMaxInputAvailability"] for case in consumed
         if case["partialMaxInputAvailability"] is not None])

    # Fit cutoff: authoritative/complete ledger uses actual max input
    # availability (bounded below by target-date end so labels are included);
    # synthetic legacy diagnostic ledgers may retain a labeled target-date
    # derived cutoff without claiming actual availability.
    target_max_day = str(target_date_max)[:10] if target_date_max else None
    target_min_day = str(target_date_min)[:10] if target_date_min else None
    if target_max_day is None and consumed:
        target_max_day = max(case["targetDate"] for case in consumed)
    if target_min_day is None and consumed:
        target_min_day = min(case["targetDate"] for case in consumed)
    fit_cutoff_source = None
    if fit_information_cutoff not in (None, ""):
        cutoff_raw = fit_information_cutoff
        fit_cutoff_source = "caller_supplied"
    elif max_input_availability is not None:
        cutoff_dt = _parse_ts(max_input_availability)
        if target_max_day:
            target_end = datetime.combine(
                date.fromisoformat(target_max_day) + timedelta(days=1),
                datetime.min.time(), tzinfo=timezone.utc) - timedelta(microseconds=1)
            if target_end > cutoff_dt:
                cutoff_dt = target_end
        cutoff_raw = cutoff_dt.isoformat()
        fit_cutoff_source = "actual_max_input_availability"
    elif target_max_day:
        cutoff_raw = target_max_day
        fit_cutoff_source = "derived_target_date_diagnostic_only"
    else:
        _fail("missing_fit_information_cutoff",
              f"{context}: cannot establish fit information cutoff")
    cutoff_res = replay.resolve_cutoff(cutoff_raw, label=f"{context} fit cutoff")
    fit_cutoff = cutoff_res["value"]
    if max_input_availability is not None:
        if _parse_ts(max_input_availability) > _parse_ts(
                cutoff_res["latestAllowedInputAvailability"]):
            _fail("fit_cutoff_before_input_availability",
                  f"{context}: maxInputAvailability {max_input_availability} "
                  f"exceeds fitInformationCutoff {fit_cutoff} allowed "
                  f"availability {cutoff_res['latestAllowedInputAvailability']}")
    if target_max_day and target_max_day > cutoff_res["latestIncludedDate"]:
        _fail("fit_cutoff_before_training_targets",
              f"{context}: training targetDateMax {target_max_day} exceeds "
              f"fitInformationCutoff {fit_cutoff}")

    evaluated_ids = sorted(set(str(item) for item in (evaluated_outcome_ids or [])))
    overlap = sorted(set(membership["allOutcomeIds"]) & set(evaluated_ids))
    if overlap:
        _fail("same_block_fit",
              f"{context}: consumed fit outcomes overlap evaluated outcomes "
              f"{overlap[:3]}")
    boundary = {}
    strict_cutoff = None
    strict_availability = None
    earliest_origin_iso = None
    earliest_target_day = (
        str(earliest_evaluated_target)[:10]
        if earliest_evaluated_target not in (None, "") else None)
    if earliest_evaluated_origin not in (None, ""):
        earliest_origin_iso = replay.canonical_origin(
            earliest_evaluated_origin, context=f"{context} earliest origin")
        strict_cutoff = bool(
            _parse_ts(cutoff_res["boundary"]) < _parse_ts(earliest_origin_iso))
        if max_input_availability is not None:
            strict_availability = bool(
                _parse_ts(max_input_availability) < _parse_ts(earliest_origin_iso))
        else:
            strict_availability = False
        boundary = {
            "earliestEvaluatedOrigin": earliest_origin_iso,
            "earliestEvaluatedTargetDate": earliest_target_day,
            "fitInformationCutoff": fit_cutoff,
            "fitInformationCutoffBoundary": cutoff_res["boundary"],
            "fitCutoffStrictlyBeforeEarliestOrigin": strict_cutoff,
            "maxInputAvailability": max_input_availability,
            "maxInputAvailabilityStrictlyBeforeEarliestOrigin": (
                strict_availability),
        }
    else:
        boundary = {
            "earliestEvaluatedOrigin": None,
            "earliestEvaluatedTargetDate": earliest_target_day,
            "fitInformationCutoff": fit_cutoff,
            "fitInformationCutoffBoundary": cutoff_res["boundary"],
            "fitCutoffStrictlyBeforeEarliestOrigin": None,
            "maxInputAvailability": max_input_availability,
            "maxInputAvailabilityStrictlyBeforeEarliestOrigin": None,
        }

    max_availability_quality = "unknown"
    if max_input_availability is not None:
        for case in consumed:
            if (case.get("maxInputAvailability") is not None
                    and _parse_ts(case["maxInputAvailability"])
                    == _parse_ts(max_input_availability)):
                quality = str(case.get(
                    "maxInputAvailabilityEvidenceQuality") or "unknown")
                if quality in replay.INPUT_EVIDENCE_QUALITIES:
                    max_availability_quality = quality
                    break
    authoritative = bool(
        not synthetic_flag
        and not structural_only
        and not not_real_flag
        and initial_disposition["authoritativeEligible"]
        and all_availability_complete
        and consumed
        and all(case["authoritative"] for case in consumed)
        and all(comp["authoritative"] for comp in consumed_components.values())
        and not missing_identity and not missing_availability
        and not non_authoritative
        and max_input_availability is not None
        and max_availability_quality in replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES
        and fit_cutoff_source != "derived_target_date_diagnostic_only"
        and (earliest_origin_iso is None
             or (strict_cutoff is True and strict_availability is True)))
    diagnostic_only = not authoritative
    if structural_only:
        evidence_class = "contract_fixture_structural_validation_only"
    elif synthetic_flag:
        evidence_class = "synthetic_contract_only"
    elif authoritative:
        evidence_class = "authoritative_real"
    else:
        evidence_class = "diagnostic_non_authoritative"
    if structural_only:
        ledger_evidence_kind = "contract_fixture"
    elif initial_disposition["realModeRequested"] and \
            initial_disposition["sourceIdentityVerified"]:
        ledger_evidence_kind = "real"
    elif synthetic_flag:
        ledger_evidence_kind = "contract_fixture" if initial_disposition.get(
            "contractFixtureOnly") else "synthetic_fixture"
    role_metadata_safe = json_safe(role_metadata or {})
    final_disposition = dict(initial_disposition)
    final_disposition.update({
        "evidenceKind": ledger_evidence_kind,
        "syntheticOnly": bool(synthetic_flag),
        "notRealEvidence": bool(synthetic_flag or not authoritative),
        "fixtureOnly": bool(synthetic_flag),
        "contractFixtureOnly": bool(
            structural_only or initial_disposition.get("contractFixtureOnly")),
        "diagnosticOnly": bool(diagnostic_only),
        "structuralValidationOnly": bool(structural_only),
        "authoritativeEligible": bool(authoritative),
        "realEvidenceBound": bool(authoritative),
        "activationAllowed": False,
        "defaultModelUnchanged": True,
    })
    final_disposition_summary = mek.disposition_summary(final_disposition)
    backing_manifest = {
        "caseManifestKey": role_metadata_safe.get("caseManifestKey"),
        "caseManifestSha256": role_metadata_safe.get("caseManifestSha256"),
        "caseManifestBindings": copy.deepcopy(
            role_metadata_safe.get("caseManifestBindings")),
        "manifestIdentities": copy.deepcopy(
            initial_disposition.get("manifestIdentities") or {}),
    }
    ledger_provenance = {
        "source": "ml_ensemble_fit_ledger",
        "evidenceKind": ledger_evidence_kind,
        "syntheticOnly": bool(synthetic_flag),
        "diagnosticOnly": bool(diagnostic_only),
        "contractFixtureOnly": bool(
            structural_only or initial_disposition.get("contractFixtureOnly")),
        "structuralValidationOnly": bool(structural_only),
        "sourceVersions": copy.deepcopy(
            initial_disposition.get("sourceVersions") or {}),
    }
    if (structural_only
            or initial_disposition.get("contractFixtureOnly")):
        ledger_provenance["contractFixture"] = "ml-evidence-kind-1"
    if role == "ensemble_weights":
        default_metadata = {
            "fitForm": "mean_crps + lambda * ||w - w_equal||^2",
            "lambdaMultipliers": None,
        }
    else:
        default_metadata = {
            "calibrationMode": "predeclared_fixed_thresholds_identity_distribution",
        }
    role_metadata = copy.deepcopy(role_metadata or default_metadata)

    ledger = {
        "ledgerVersion": FIT_LEDGER_VERSION,
        "ledgerContractVersion": FIT_LEDGER_CONTRACT_VERSION,
        "role": role,
        "context": str(context),
        "evidenceKind": ledger_evidence_kind,
        "declaredEvidenceKind": evidence_kind,
        "validationMode": validation_mode,
        "syntheticOnly": bool(synthetic_flag),
        "notRealEvidence": bool(synthetic_flag or not authoritative),
        "fixtureOnly": bool(synthetic_flag),
        "contractFixtureOnly": bool(
            structural_only or initial_disposition.get("contractFixtureOnly")),
        "diagnosticOnly": bool(diagnostic_only),
        "structuralValidationOnly": bool(structural_only),
        "authoritative": bool(authoritative),
        "authoritativeEligible": bool(authoritative),
        "realEvidenceBound": bool(authoritative),
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "evidenceClass": evidence_class,
        "blockerCodes": list(final_disposition_summary.get("blockerCodes") or []),
        "markers": list(final_disposition_summary.get("markers") or []),
        "markerNames": list(final_disposition_summary.get("markerNames") or []),
        "evidenceDisposition": copy.deepcopy(final_disposition_summary),
        "provenance": copy.deepcopy(ledger_provenance),
        "sourceVersions": copy.deepcopy(
            initial_disposition.get("sourceVersions") or {}),
        "sourceIdentityValues": list(
            final_disposition_summary.get("sourceIdentityValues") or []),
        "manifestIdentities": copy.deepcopy(
            final_disposition_summary.get("manifestIdentities") or {}),
        "backingManifest": copy.deepcopy(backing_manifest),
        "fitType": "retrospective_reconstruction",
        "historicalRecomputationUtc": (
            replay.canonical_timestamp(
                execution_timestamp or datetime.now(timezone.utc).isoformat(),
                label="historical recomputation timestamp")),
        "recomputationTimeSemantics": (
            "historical recomputation instant only; never information "
            "availability and never backdated"),
        "fitInformationCutoff": fit_cutoff,
        "fitInformationCutoffBoundary": cutoff_res["boundary"],
        "fitInformationCutoffSemantics": cutoff_res["semantics"],
        "fitInformationCutoffSource": fit_cutoff_source,
        "fitTargetDateMin": target_min_day,
        "fitTargetDateMax": target_max_day,
        "maxInputAvailability": max_input_availability,
        "partialMaxInputAvailability": partial_max,
        "maxInputAvailabilitySource": (
            "consumed_input_ledger" if max_input_availability is not None
            else "unavailable_incomplete_input_availability"),
        "maxInputAvailabilityEvidenceQuality": max_availability_quality,
        "availabilityComplete": bool(all_availability_complete),
        "missingInputIdentity": missing_identity,
        "missingInputAvailability": missing_availability,
        "nonAuthoritativeInputs": non_authoritative,
        "missingInputIdentityCount": len(missing_identity),
        "missingInputAvailabilityCount": len(missing_availability),
        "nonAuthoritativeInputCount": len(non_authoritative),
        "consumedCaseCount": len(consumed),
        "consumedOutcomeCount": len(membership["allOutcomeIds"]),
        "deleteCaseIds": [],
        "caseFoldMembership": membership,
        "caseMembershipSha256": membership["exactMembershipSha256"],
        "consumedCases": consumed,
        "consumedComponents": consumed_components,
        "componentIds": component_ids,
        "evaluationBoundary": boundary,
        "evaluatedOutcomeIdsSha256": sha256_json(evaluated_ids),
        "evaluatedOutcomeCount": len(evaluated_ids),
        "evaluatedOutcomeIdsDisjointFromConsumed": not overlap,
        "noEvaluatedOutcomeIdsInInputs": not overlap,
        "noFutureCorrectionValues": bool(
            max_input_availability is None or earliest_origin_iso is None or
            strict_availability is True),
        "tuningDependencies": {},
        "calibrationDependencies": {},
        "roleMetadata": json_safe(role_metadata),
        "artifactBindings": [],
    }
    ledger = _finalize_ledger(ledger)
    if earliest_origin_iso is not None:
        # Hard leakage checks even for diagnostic records.
        if strict_cutoff is False:
            _fail("fit_cutoff_not_before_evaluation_origin",
                  f"{context}: fitInformationCutoff {fit_cutoff} boundary "
                  f"{cutoff_res['boundary']} is not strictly before earliest "
                  f"evaluation origin {earliest_origin_iso}")
        if max_input_availability is not None and strict_availability is False:
            _fail("fit_input_availability_not_before_evaluation_origin",
                  f"{context}: actual maxInputAvailability "
                  f"{max_input_availability} is not strictly before earliest "
                  f"evaluation origin {earliest_origin_iso}")
    return ledger


# ---------------------------------------------------------------------------
# Ledger mutation helpers (dependencies / artifact bindings)

def attach_fit_ledger_dependencies(ledger, *, tuning_dependencies=None,
                                   calibration_dependencies=None,
                                   role_metadata=None):
    updated = copy.deepcopy(ledger)
    if tuning_dependencies is not None:
        updated["tuningDependencies"] = copy.deepcopy(tuning_dependencies)
    if calibration_dependencies is not None:
        updated["calibrationDependencies"] = copy.deepcopy(
            calibration_dependencies)
    if role_metadata is not None:
        updated["roleMetadata"] = copy.deepcopy(role_metadata)
    return _finalize_ledger(updated)


def build_artifact_binding_payload(role, artifact, ledger):
    """Canonical payload binding weights/lambda/threshold artifacts to ledger."""
    membership_sha = (ledger.get("caseFoldMembership") or {}).get(
        "exactMembershipSha256")
    if role == "ensemble_weights":
        if not isinstance(artifact, dict):
            _fail("invalid_fit_artifact", "weights artifact must be a mapping")
        return {
            "bindingVersion": FIT_LEDGER_BINDING_VERSION,
            "role": role,
            "componentIds": [str(item) for item in artifact.get("componentIds") or []],
            "baselineComponentId": artifact.get("baselineComponentId"),
            "weights": {
                str(key): float(value)
                for key, value in sorted((artifact.get("weights") or {}).items())},
            "weightsVector": [
                float(value) for value in artifact.get("weightsVector") or []],
            "selectedLambda": float(
                (artifact.get("finalFit") or {}).get("lambda", 0.0)),
            "selectedLambdaMultiplier": float(
                (artifact.get("penalty") or {}).get("selection", {}).get(
                    "selectedMultiplier",
                    (artifact.get("finalFit") or {}).get(
                        "selectedLambdaMultiplier", 0.0))),
            "lambdaMultipliers": [
                float(value) for value in (
                    (artifact.get("penalty") or {}).get("selection", {}).get(
                        "lambdaMultipliers") or [])],
            "lambdaScale": float(
                (artifact.get("penalty") or {}).get("lambdaScale", 0.0)),
            "lambdaScaleSourceSha256": sha256_json(
                (artifact.get("penalty") or {}).get("lambdaScaleSource") or {}),
            "selectionSha256": sha256_json(
                (artifact.get("penalty") or {}).get("selection") or {}),
            "fitInformationCutoff": artifact.get("fitInformationCutoff"),
            "targetDateMax": artifact.get("targetDateMax"),
            "caseMembershipSha256": membership_sha,
            "consumedInputDigest": ledger.get("consumedInputDigest"),
        }
    if role == "threshold_grid":
        if not isinstance(artifact, dict):
            _fail("invalid_fit_artifact", "calibration artifact must be a mapping")
        return {
            "bindingVersion": FIT_LEDGER_BINDING_VERSION,
            "role": role,
            "thresholdGrid": [float(value) for value in (
                artifact.get("thresholdGrid") or [])],
            "thresholds": copy.deepcopy(artifact.get("thresholds") or {}),
            "calibrationMode": artifact.get("calibrationMode"),
            "distributionTransform": artifact.get("distributionTransform"),
            "trainingOutcomeIds": sorted({
                str(item) for item in artifact.get("trainingOutcomeIds") or []}),
            "fitInformationCutoff": artifact.get("fitInformationCutoff"),
            "targetDateMax": artifact.get("targetDateMax"),
            "weightFitLedgerSha256": (
                (ledger.get("calibrationDependencies") or {}).get(
                    "weightFitLedgerSha256")),
            "caseMembershipSha256": membership_sha,
            "consumedInputDigest": ledger.get("consumedInputDigest"),
        }
    _fail("invalid_fit_ledger_role", f"unknown artifact binding role {role!r}")


def attach_artifact_binding(ledger, role, artifact):
    updated = copy.deepcopy(ledger)
    payload = build_artifact_binding_payload(role, artifact, updated)
    bindings = [
        item for item in updated.get("artifactBindings") or []
        if item.get("role") != role]
    bindings.append({
        "bindingVersion": FIT_LEDGER_BINDING_VERSION,
        "role": role,
        "payload": json_safe(payload),
        "payloadSha256": sha256_json(payload),
    })
    updated["artifactBindings"] = bindings
    return _finalize_ledger(updated)


# ---------------------------------------------------------------------------
# Validation

def _ledger_cases_map(cases_or_cohort):
    if isinstance(cases_or_cohort, dict):
        if isinstance(cases_or_cohort.get("cases"), list):
            raw_cases = cases_or_cohort.get("cases") or []
        else:
            direct = {}
            for key, case in cases_or_cohort.items():
                if not isinstance(case, dict):
                    continue
                if case.get("origin") is None or case.get("targetDate") is None:
                    continue
                case_id = str(case.get("caseId") or key)
                direct[case_id] = case
            if direct:
                return direct
            raw_cases = []
    else:
        raw_cases = cases_or_cohort or []
    result = {}
    for case in raw_cases:
        if isinstance(case, dict) and case.get("caseId") not in (None, ""):
            result[str(case["caseId"])] = case
    return result


def _validate_manifest_linked(ledger, *, fit_manifest, fit_validated, role,
                              context):
    if not isinstance(fit_manifest, dict):
        _fail("missing_fit_manifest_binding",
              f"{context}: fit manifest required for ledger binding")
    expected_fields = {
        "fitLedgerVersion": ledger.get("ledgerVersion"),
        "fitLedgerContractVersion": ledger.get("ledgerContractVersion"),
        "fitLedgerRole": role,
        "fitLedgerSha256": ledger.get("ledgerSha256"),
        "fitLedgerInputDigest": ledger.get("consumedInputDigest"),
        "fitLedgerCaseMembershipSha256": (
            ledger.get("caseFoldMembership") or {}).get("exactMembershipSha256"),
        "fitLedgerOutcomeIdsSha256": (
            ledger.get("caseFoldMembership") or {}).get("outcomeIdsSha256"),
        "fitLedgerAuthoritative": bool(ledger.get("authoritative")),
        "fitLedgerDiagnosticOnly": bool(ledger.get("diagnosticOnly")),
        "fitLedgerSyntheticOnly": bool(ledger.get("syntheticOnly")),
    }
    for field, expected in expected_fields.items():
        recorded = fit_manifest.get(field)
        if recorded != expected:
            _fail("fit_manifest_ledger_binding_mismatch",
                  f"{context}: fitManifest {field} {recorded!r} disagrees "
                  f"with ledger {expected!r}")
    training_ids = sorted(str(item) for item in (
        fit_manifest.get("trainingOutcomeIds") or []))
    ledger_ids = list((ledger.get("caseFoldMembership") or {}).get(
        "allOutcomeIds") or [])
    if training_ids != ledger_ids:
        _fail("fit_manifest_ledger_training_outcomes_mismatch",
              f"{context}: fitManifest trainingOutcomeIds disagree with "
              "consumed ledger outcomes")
    try:
        manifest_cutoff = replay.resolve_cutoff(
            fit_manifest.get("fitInformationCutoff"),
            label=f"{context} fitManifest cutoff")
        ledger_cutoff = replay.resolve_cutoff(
            ledger.get("fitInformationCutoff"),
            label=f"{context} ledger cutoff")
    except ValueError as error:
        _fail("incompatible_fit_ledger",
              f"{context}: invalid fit/ledger cutoff: {error}")
    if manifest_cutoff["value"] != ledger_cutoff["value"]:
        _fail("fit_manifest_ledger_cutoff_mismatch",
              f"{context}: fitManifest cutoff {manifest_cutoff['value']!r} "
              f"disagrees with ledger cutoff {ledger_cutoff['value']!r}")
    ledger_max = ledger.get("maxInputAvailability")
    manifest_max = fit_manifest.get("maxInputAvailability")
    if ledger_max is not None:
        try:
            if _parse_ts(manifest_max) != _parse_ts(ledger_max):
                _fail("fit_manifest_ledger_availability_mismatch",
                      f"{context}: fitManifest maxInputAvailability "
                      f"{manifest_max!r} disagrees with ledger {ledger_max!r}")
        except (TypeError, ValueError):
            _fail("fit_manifest_ledger_availability_mismatch",
                  f"{context}: fitManifest maxInputAvailability "
                  f"{manifest_max!r} disagrees with ledger {ledger_max!r}")
    elif bool(fit_manifest.get("authoritative")) or bool(
            ledger.get("authoritative")):
        _fail("non_authoritative_fit_ledger",
              f"{context}: authoritative fit manifest requires actual "
              "ledger maxInputAvailability (derived bound cannot qualify)")
    if bool(fit_manifest.get("authoritative")) != bool(ledger.get("authoritative")):
        _fail("fit_manifest_ledger_authoritative_mismatch",
              f"{context}: fitManifest authoritative "
              f"{fit_manifest.get('authoritative')!r} disagrees with ledger "
              f"{ledger.get('authoritative')!r}")
    if fit_validated is not None:
        if bool(fit_validated.get("authoritative")) != bool(
                fit_manifest.get("authoritative")):
            _fail("fit_manifest_ledger_authoritative_mismatch",
                  f"{context}: validated fit manifest authority disagrees")
    return True


def _lambda_selection_dependency(ledger, *, context):
    tuning = ledger.get("tuningDependencies") or {}
    selection_dep = tuning.get("lambdaSelection")
    if not isinstance(selection_dep, dict):
        _fail("missing_lambda_selection_provenance",
              f"{context}: weights ledger requires lambdaSelection tuning "
              "dependencies")
    folds = selection_dep.get("folds")
    if not isinstance(folds, dict) or set(map(str, folds)) != {"2", "3", "4"}:
        _fail("missing_lambda_selection_provenance",
              f"{context}: expanding lambda selection requires folds 2-4, got "
              f"{sorted(map(str, folds or {}))}")
    return selection_dep


def _validate_lambda_fold_dependencies(ledger, *, context):
    selection_dep = _lambda_selection_dependency(ledger, context=context)
    folds = selection_dep["folds"]
    consumed = ledger.get("consumedCases") or []
    cases_by_fold = {}
    for case in consumed:
        cases_by_fold.setdefault(str(case.get("fold")), []).append(case)
    expected_full_scale_cases = sorted(
        case["caseId"] for case in consumed
        if case.get("baselineScaleEligible"))
    expected_full_scale_outcomes = sorted({
        case["outcomeId"] for case in consumed
        if case.get("baselineScaleEligible")})
    if sorted(str(item) for item in (
            selection_dep.get("finalFitScaleSourceCaseIds") or [])) != \
            expected_full_scale_cases:
        _fail("lambda_tuning_input_leakage",
              f"{context}: final fit lambda scale cases disagree with all "
              "consumed training inputs")
    if sorted(str(item) for item in (
            selection_dep.get("finalFitScaleSourceOutcomeIds") or [])) != \
            expected_full_scale_outcomes:
        _fail("lambda_tuning_input_leakage",
              f"{context}: final fit lambda scale outcomes disagree with all "
              "consumed training inputs")
    if selection_dep.get("finalFitScaleSourceCaseIdsSha256") != sha256_json(
            expected_full_scale_cases):
        _fail("lambda_tuning_input_digest_mismatch",
              f"{context}: final fit lambda scale case digest disagrees")
    if selection_dep.get("finalFitScaleSourceOutcomeIdsSha256") != sha256_json(
            expected_full_scale_outcomes):
        _fail("lambda_tuning_input_digest_mismatch",
              f"{context}: final fit lambda scale outcome digest disagrees")
    try:
        final_scale = float(selection_dep.get("finalFitLambdaScale"))
    except (TypeError, ValueError):
        _fail("lambda_tuning_input_digest_mismatch",
              f"{context}: final fit lambda scale invalid")
    if not math.isfinite(final_scale) or final_scale <= 0:
        _fail("lambda_tuning_input_digest_mismatch",
              f"{context}: final fit lambda scale must be positive and finite")
    for validation_fold in ("2", "3", "4"):
        dep = folds[validation_fold]
        if not isinstance(dep, dict):
            _fail("missing_lambda_selection_provenance",
                  f"{context}: fold {validation_fold} lambda dependency missing")
        training_folds = [str(item) for item in dep.get("trainingFolds") or []]
        expected_training = [str(item) for item in range(1, int(validation_fold))]
        if training_folds != expected_training:
            _fail("lambda_tuning_input_leakage",
                  f"{context}: fold {validation_fold} expanding training folds "
                  f"{training_folds} != {expected_training}")
        training_cases = [
            case for fold_label in training_folds
            for case in cases_by_fold.get(fold_label, [])]
        validation_cases = cases_by_fold.get(validation_fold, [])
        expected_scale_cases = sorted(
            case["caseId"] for case in training_cases
            if case.get("baselineScaleEligible"))
        expected_scale_outcomes = sorted({
            case["outcomeId"] for case in training_cases
            if case.get("baselineScaleEligible")})
        expected_validation_outcomes = sorted({
            case["outcomeId"] for case in validation_cases})
        recorded_scale_cases = sorted(
            str(item) for item in dep.get("scaleSourceCaseIds") or [])
        recorded_scale_outcomes = sorted(
            str(item) for item in dep.get("scaleSourceOutcomeIds") or [])
        recorded_val_outcomes = sorted(
            str(item) for item in dep.get("validationTargetOutcomeIds") or [])
        if dep.get("scaleComputedFromTrainingFoldsOnly") is not True:
            _fail("lambda_tuning_input_leakage",
                  f"{context}: fold {validation_fold} scale is not declared "
                  "as computed from earlier training folds only")
        if recorded_scale_cases != expected_scale_cases:
            _fail("lambda_tuning_input_leakage",
                  f"{context}: fold {validation_fold} scale source cases "
                  "disagree with earlier training-fold consumed inputs")
        if recorded_scale_outcomes != expected_scale_outcomes:
            _fail("lambda_tuning_input_leakage",
                  f"{context}: fold {validation_fold} scale source outcomes "
                  "disagree with earlier training-fold consumed outcomes")
        if recorded_val_outcomes != expected_validation_outcomes:
            _fail("lambda_tuning_input_leakage",
                  f"{context}: fold {validation_fold} validation targets "
                  "disagree with consumed fold cases")
        overlap = sorted(set(expected_scale_outcomes)
                         & set(expected_validation_outcomes))
        if overlap:
            _fail("lambda_tuning_input_leakage",
                  f"{context}: fold {validation_fold} validation targets "
                  f"participate in fold tuning inputs: {overlap[:3]}")
        overlap_cases = sorted(set(expected_scale_cases)
                               & {case["caseId"] for case in validation_cases})
        if overlap_cases:
            _fail("lambda_tuning_input_leakage",
                  f"{context}: fold {validation_fold} validation cases "
                  "participate in scale inputs")
        if dep.get("scaleOutcomeIdsSha256") != sha256_json(
                expected_scale_outcomes):
            _fail("lambda_tuning_input_digest_mismatch",
                  f"{context}: fold {validation_fold} scale outcome digest "
                  "disagrees with earlier training inputs")
        if dep.get("scaleCaseIdsSha256") != sha256_json(expected_scale_cases):
            _fail("lambda_tuning_input_digest_mismatch",
                  f"{context}: fold {validation_fold} scale case digest "
                  "disagrees with earlier training inputs")
        scale = dep.get("lambdaScale")
        try:
            scale_value = float(scale)
        except (TypeError, ValueError):
            _fail("lambda_tuning_input_digest_mismatch",
                  f"{context}: fold {validation_fold} lambdaScale invalid")
        if not math.isfinite(scale_value) or scale_value <= 0:
            _fail("lambda_tuning_input_digest_mismatch",
                  f"{context}: fold {validation_fold} lambdaScale must be "
                  "positive and finite")
    return selection_dep


def _validate_lambda_tuning(ledger, artifact, *, context):
    selection_dep = _validate_lambda_fold_dependencies(ledger, context=context)
    folds = selection_dep["folds"]
    # Artifact selection rows must use each validation fold's own scale.
    selection = (artifact.get("penalty") or {}).get("selection") or {}
    if selection_dep.get("selectionSha256") != sha256_json(selection):
        _fail("lambda_selection_binding_mismatch",
              f"{context}: artifact lambda selection disagrees with ledger "
              "tuning dependencies")
    try:
        artifact_scale = float((artifact.get("penalty") or {}).get("lambdaScale"))
        final_scale = float(selection_dep.get("finalFitLambdaScale"))
    except (TypeError, ValueError):
        _fail("lambda_selection_binding_mismatch",
              f"{context}: artifact/final lambdaScale missing or invalid")
    if abs(artifact_scale - final_scale) > 1e-12:
        _fail("lambda_selection_binding_mismatch",
              f"{context}: artifact lambdaScale disagrees with ledger final "
              "fit training-input scale")
    if abs(float(selection.get("selectedMultiplier", 0.0))
           - float(selection_dep.get("selectedMultiplier", 0.0))) > 1e-12:
        _fail("lambda_selection_binding_mismatch",
              f"{context}: selected lambda multiplier disagrees with ledger")
    if abs(float((artifact.get("finalFit") or {}).get("lambda", 0.0))
           - float(selection.get("selectedLambda", 0.0))) > 1e-9:
        _fail("lambda_selection_binding_mismatch",
              f"{context}: final fit lambda disagrees with selected lambda")
    for candidate in selection.get("candidates") or []:
        multiplier = float(candidate.get("multiplier", 0.0))
        for row in candidate.get("folds") or []:
            vf = str(row.get("validationFold"))
            if vf not in folds:
                _fail("lambda_tuning_input_leakage",
                      f"{context}: selection row for unexpected validation fold {vf}")
            dep = folds[vf]
            if [str(item) for item in row.get("trainingFolds") or []] != [
                    str(item) for item in dep.get("trainingFolds") or []]:
                _fail("lambda_tuning_input_leakage",
                      f"{context}: selection row validation fold {vf} uses "
                      "different training folds")
            if row.get("scaleTrainingFolds") is not None and [
                    str(item) for item in row.get("scaleTrainingFolds") or []
            ] != [str(item) for item in dep.get("trainingFolds") or []]:
                _fail("lambda_tuning_input_leakage",
                      f"{context}: selection row validation fold {vf} scale "
                      "training folds disagree")
            recorded_scale = row.get("lambdaScale")
            if recorded_scale is None:
                _fail("lambda_tuning_input_leakage",
                      f"{context}: selection row validation fold {vf} missing "
                      "per-fold lambdaScale")
            if abs(float(recorded_scale) - float(dep["lambdaScale"])) > 1e-12:
                _fail("lambda_selection_binding_mismatch",
                      f"{context}: selection row validation fold {vf} "
                      "lambdaScale disagrees with ledger")
            recorded_lambda = row.get("lambda")
            if recorded_lambda is not None and abs(
                    float(recorded_lambda)
                    - multiplier * float(dep["lambdaScale"])) > 1e-9:
                _fail("lambda_selection_binding_mismatch",
                      f"{context}: selection row validation fold {vf} lambda "
                      "does not use that fold's earlier training scale")
    return True


def _validate_calibration_dependencies(ledger, artifact, *,
                                       earliest_origin_iso,
                                       evaluated_outcome_ids, context):
    deps = ledger.get("calibrationDependencies") or {}
    if not deps:
        _fail("missing_calibration_dependencies",
              f"{context}: calibration ledger requires calibration dependencies")
    thresholds = deps.get("thresholds")
    provenance_by_block = deps.get("thresholdProvenanceByBlock")
    if not isinstance(thresholds, dict) or not isinstance(provenance_by_block, dict):
        _fail("missing_calibration_dependencies",
              f"{context}: calibration ledger missing thresholds/provenance")
    if thresholds != artifact.get("thresholds"):
        _fail("calibration_ledger_binding_mismatch",
              f"{context}: calibration thresholds disagree with ledger")
    block_starts = deps.get("blockStarts") or {}
    for block, prov in provenance_by_block.items():
        if not isinstance(prov, dict):
            _fail("missing_calibration_dependencies",
                  f"{context}: threshold provenance for {block} must be mapping")
        if prov.get("source") == "not_declared_no_block_evaluated":
            continue
        source_through = prov.get("sourceThrough")
        if source_through in (None, ""):
            _fail("missing_calibration_dependencies",
                  f"{context}: threshold provenance {block} requires sourceThrough")
        try:
            source_day = replay.resolve_cutoff(
                source_through, label=f"{context} {block} sourceThrough")
        except ValueError as error:
            _fail("incompatible_calibration_provenance",
                  f"{context}: {error}")
        if source_day["dateOnly"] and source_day["latestIncludedDate"] == "":
            _fail("incompatible_calibration_provenance",
                  f"{context}: invalid sourceThrough")
        start = block_starts.get(block) or prov.get("blockStart")
        if start not in (None, ""):
            if source_day["latestIncludedDate"] >= str(start)[:10]:
                _fail("calibration_threshold_provenance_after_block_start",
                      f"{context}: {block} thresholds sourceThrough "
                      f"{source_through} is not strictly before block start {start}")
        if earliest_origin_iso is not None:
            # A threshold provenance frozen for a prospective future block may
            # legitimately be dated after the development evaluation origin;
            # it must still be frozen before its own block start (checked
            # above) and must never consume evaluated outcomes (checked below).
            block_start_day = str(start)[:10] if start not in (None, "") else None
            if (block_start_day is None
                    or block_start_day <= earliest_origin_iso[:10]):
                if not replay.cutoff_precedes_origin(
                        source_through, earliest_origin_iso,
                        label=f"{context} {block} threshold sourceThrough"):
                    _fail("calibration_threshold_provenance_after_origin",
                          f"{context}: {block} threshold sourceThrough "
                          f"{source_through} is not strictly before earliest "
                          f"evaluation origin {earliest_origin_iso}")
        if prov.get("neverUseEvaluationOutcomes") is False:
            _fail("calibration_threshold_provenance_uses_evaluation",
                  f"{context}: {block} threshold provenance admits evaluation outcomes")
        source_ids = []
        for key in ("sourceOutcomeIds", "evaluationOutcomeIds",
                    "tuningOutcomeIds"):
            values = prov.get(key)
            if isinstance(values, (list, tuple, set)):
                source_ids.extend(str(item) for item in values)
        overlap = sorted(set(source_ids) & set(
            str(item) for item in (evaluated_outcome_ids or [])))
        if overlap:
            _fail("calibration_threshold_provenance_overlap",
                  f"{context}: {block} threshold source outcomes overlap "
                  f"evaluated outcomes {overlap[:3]}")
        dep_ids = deps.get("thresholdSourceOutcomeIdsByBlock", {}).get(block)
        if isinstance(dep_ids, (list, tuple, set)):
            overlap = sorted(set(map(str, dep_ids)) & set(
                str(item) for item in (evaluated_outcome_ids or [])))
            if overlap:
                _fail("calibration_threshold_provenance_overlap",
                      f"{context}: {block} threshold dependency outcomes "
                      f"overlap evaluated outcomes {overlap[:3]}")
    # Threshold source dependency observation timestamps, when explicitly
    # declared for the earliest evaluated block, must also strictly precede
    # the evaluation origin.
    for block, block_entry in (deps.get("thresholdSourceAvailabilityByBlock") or {}).items():
        if not isinstance(block_entry, dict):
            continue
        start = block_starts.get(block)
        if earliest_origin_iso is not None and start not in (None, "") \
                and str(start)[:10] > earliest_origin_iso[:10]:
            continue
        for key, raw in block_entry.items():
            if raw in (None, "") or ("available" not in key.casefold()
                                     and "observed" not in key.casefold()):
                continue
            if earliest_origin_iso is not None:
                try:
                    if _parse_ts(raw) >= _parse_ts(earliest_origin_iso):
                        _fail("calibration_threshold_provenance_after_origin",
                              f"{context}: threshold source availability {raw} "
                              f"is not strictly before origin {earliest_origin_iso}")
                except ValueError as error:
                    _fail("incompatible_calibration_provenance",
                          f"{context}: {error}")
    return True


def _recompute_case_component_evidence(ledger_case, current_case, package,
                                       component_ids):
    """Recompute consumed component evidence from the current case/package."""
    results = {}
    for cid in component_ids:
        comp = _build_component_evidence(
            case=current_case, component_id=cid, package=package)
        results[cid] = {
            "componentArtifactSha256": comp["componentArtifactSha256"],
            "fitManifestHashes": comp["fitManifestHashes"],
            "fitInformationCutoff": comp["fitInformationCutoff"],
            "fitMaxInputAvailability": comp["fitMaxInputAvailability"],
        }
    return results


def validate_fit_consumed_input_ledger(
    ledger, *, expected_role=None, expected_component_ids=None,
    earliest_eval_origin=None, earliest_eval_target=None,
    evaluated_outcome_ids=None, require_authoritative=False,
    required_consumed_case_ids=None, required_fold_by_case=None,
    cases_or_cohort=None, package=None, check_cohort_membership=False,
    validation_mode="production", source_verifier=None,
    context="fit input ledger",
):
    """Validate ledger schema, deterministic hashes, membership and timing."""
    if not isinstance(ledger, dict):
        _fail("missing_fit_input_ledger", f"{context}: ledger must be a mapping")
    if validation_mode not in mek.VALIDATION_MODES:
        _fail("invalid_fit_ledger_mode",
              f"{context}: unsupported validation_mode {validation_mode!r}")
    structural_mode = (
        validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE)
    requested_ledger_kind = (
        "real" if (require_authoritative
                   or mek.is_real_evidence_kind(ledger.get("evidenceKind")))
        else (ledger.get("evidenceKind") or "unspecified"))
    initial_disposition = mek.inspect_evidence(
        {"ledger": ledger,
         "cases": cases_or_cohort if cases_or_cohort is not None else []},
        requested_evidence_kind=requested_ledger_kind, context=context,
        root_label="fitLedger", validation_mode=validation_mode,
        source_verifier=source_verifier)
    if initial_disposition["realModeRequested"] and not structural_mode:
        conflict_reason = mek.real_mode_conflict_reason(initial_disposition)
        if conflict_reason is not None:
            _fail("synthetic_real_evidence_conflict",
                  f"{context}: {conflict_reason}",
                  markers=initial_disposition["markers"][:8])
    if ledger.get("ledgerVersion") != FIT_LEDGER_VERSION:
        _fail("incompatible_fit_ledger",
              f"{context}: ledgerVersion {ledger.get('ledgerVersion')!r} "
              f"does not match {FIT_LEDGER_VERSION!r}")
    if ledger.get("ledgerContractVersion") != FIT_LEDGER_CONTRACT_VERSION:
        _fail("incompatible_fit_ledger",
              f"{context}: ledgerContractVersion disagrees")
    historical_recomputation = ledger.get("historicalRecomputationUtc")
    if historical_recomputation in (None, ""):
        _fail("missing_historical_recomputation_time",
              f"{context}: ledger requires a separate historical "
              "recomputation timestamp")
    try:
        historical_recomputation_ts = _parse_ts(replay.canonical_timestamp(
            historical_recomputation,
            label=f"{context} historicalRecomputationUtc"))
    except ValueError as error:
        _fail("incompatible_fit_ledger",
              f"{context}: invalid historicalRecomputationUtc: {error}")
    role = ledger.get("role")
    if role not in FIT_LEDGER_ROLES:
        _fail("invalid_fit_ledger_role",
              f"{context}: ledger role {role!r} invalid")
    if expected_role is not None and role != expected_role:
        _fail("fit_ledger_role_mismatch",
              f"{context}: ledger role {role!r} != expected {expected_role!r}")
    component_ids = ledger.get("componentIds")
    if not isinstance(component_ids, list) or not component_ids:
        _fail("missing_fit_component_ids",
              f"{context}: ledger requires componentIds")
    if expected_component_ids is not None:
        expected = [str(cid) for cid in expected_component_ids]
        if [str(cid) for cid in component_ids] != expected:
            _fail("fit_ledger_component_mismatch",
                  f"{context}: ledger componentIds disagree with expected")
    recorded_input_digest = ledger.get("consumedInputDigest")
    recomputed_input_digest = sha256_json(_input_content_payload(ledger))
    if recorded_input_digest != recomputed_input_digest:
        _fail("fit_ledger_digest_mismatch",
              f"{context}: consumedInputDigest disagrees with ledger content")
    recorded_ledger_sha = ledger.get("ledgerSha256")
    recomputed_ledger_sha = sha256_json({
        key: value for key, value in ledger.items() if key != "ledgerSha256"})
    if recorded_ledger_sha != recomputed_ledger_sha:
        _fail("fit_ledger_digest_mismatch",
              f"{context}: ledgerSha256 disagrees with ledger content")

    consumed_cases = ledger.get("consumedCases")
    if not isinstance(consumed_cases, list) or not consumed_cases:
        _fail("missing_fit_input_cases",
              f"{context}: ledger has no consumed cases")
    membership = ledger.get("caseFoldMembership")
    if not isinstance(membership, dict):
        _fail("fit_ledger_case_membership_mismatch",
              f"{context}: caseFoldMembership missing")
    recomputed_membership = _membership_block(consumed_cases)
    for field in ("allCaseIds", "allCaseIdsSha256", "allOutcomeIds",
                  "outcomeIdsSha256", "caseWeights", "caseWeightsSha256",
                  "foldByCase", "outcomeByCase", "exactMembershipSha256"):
        if membership.get(field) != recomputed_membership.get(field):
            _fail("fit_ledger_case_membership_mismatch",
                  f"{context}: caseFoldMembership.{field} disagrees with "
                  "consumed cases")
    if ledger.get("caseMembershipSha256") != recomputed_membership[
            "exactMembershipSha256"]:
        _fail("fit_ledger_case_membership_mismatch",
              f"{context}: caseMembershipSha256 disagrees")

    all_case_ids = set(recomputed_membership["allCaseIds"])
    all_outcome_ids = set(recomputed_membership["allOutcomeIds"])
    if required_consumed_case_ids is not None:
        required = set(map(str, required_consumed_case_ids))
        if assigned := (all_case_ids - required):
            _fail("fit_ledger_case_membership_mismatch",
                  f"{context}: ledger contains unexpected consumed cases "
                  f"{sorted(assigned)[:3]}")
        if missing := (required - all_case_ids):
            _fail("fit_ledger_case_membership_mismatch",
                  f"{context}: ledger missing consumed cases "
                  f"{sorted(missing)[:3]}")
    if required_fold_by_case is not None:
        required_folds = {str(k): str(v) for k, v in required_fold_by_case.items()}
        recorded_folds = {str(k): str(v) for k, v in (
            recomputed_membership["foldByCase"] or {}).items()}
        if required_folds != recorded_folds:
            _fail("fit_ledger_case_membership_mismatch",
                  f"{context}: consumed case/fold membership disagrees with "
                  "expected fold assignment")

    evaluated_ids = set(str(item) for item in (evaluated_outcome_ids or []))
    overlap = sorted(all_outcome_ids & evaluated_ids)
    if overlap:
        _fail("same_block_fit",
              f"{context}: consumed outcome IDs overlap evaluated outcomes "
              f"{overlap[:3]}")
    if ledger.get("noEvaluatedOutcomeIdsInInputs") is not True:
        _fail("same_block_fit",
              f"{context}: ledger does not declare disjoint evaluation outcomes")
    if evaluated_ids:
        if ledger.get("evaluatedOutcomeIdsSha256") != sha256_json(sorted(evaluated_ids)):
            _fail("fit_ledger_evaluation_boundary_mismatch",
                  f"{context}: evaluatedOutcomeIdsSha256 disagrees with "
                  "evaluation outcomes")

    earliest_origin_iso = None
    if earliest_eval_origin not in (None, ""):
        earliest_origin_iso = replay.canonical_origin(
            earliest_eval_origin, context=f"{context} earliest origin")
    boundary = ledger.get("evaluationBoundary") or {}
    if earliest_origin_iso is not None:
        try:
            cutoff_res = replay.resolve_cutoff(
                ledger.get("fitInformationCutoff"),
                label=f"{context} fitInformationCutoff")
        except ValueError as error:
            _fail("incompatible_fit_ledger", f"{context}: {error}")
        if not ( _parse_ts(cutoff_res["boundary"])
                < _parse_ts(earliest_origin_iso)):
            _fail("fit_cutoff_not_before_evaluation_origin",
                  f"{context}: fitInformationCutoff "
                  f"{cutoff_res['boundary']} is not strictly before earliest "
                  f"evaluation origin {earliest_origin_iso}")
        if boundary.get("earliestEvaluatedOrigin") not in (None, "") and (
                _parse_ts(boundary["earliestEvaluatedOrigin"])
                != _parse_ts(earliest_origin_iso)):
            _fail("fit_ledger_evaluation_boundary_mismatch",
                  f"{context}: ledger earliestEvaluatedOrigin disagrees")
        if earliest_eval_target not in (None, ""):
            target_day = str(earliest_eval_target)[:10]
            if ledger.get("fitTargetDateMax") and (
                    str(ledger["fitTargetDateMax"])[:10] >= target_day):
                _fail("same_block_fit",
                      f"{context}: fit target date max "
                      f"{ledger['fitTargetDateMax']} is not strictly before "
                      f"earliest evaluation target {target_day}")
            if boundary.get("earliestEvaluatedTargetDate") not in (None, "") and (
                    str(boundary["earliestEvaluatedTargetDate"])[:10]
                    != target_day):
                _fail("fit_ledger_evaluation_boundary_mismatch",
                      f"{context}: ledger earliestEvaluatedTargetDate disagrees")
        max_availability = ledger.get("maxInputAvailability")
        if max_availability is not None:
            if not (_parse_ts(max_availability)
                    < _parse_ts(earliest_origin_iso)):
                _fail("fit_input_availability_not_before_evaluation_origin",
                      f"{context}: actual maxInputAvailability "
                      f"{max_availability} is not strictly before earliest "
                      f"evaluation origin {earliest_origin_iso}")
        elif require_authoritative or ledger.get("authoritative"):
            _fail("missing_actual_input_availability",
                  f"{context}: authoritative real fit requires actual "
                  "maxInputAvailability from consumed inputs")

    # Per-case exact identity, provenance, outcome, component and availability.
    case_map = _ledger_cases_map(cases_or_cohort) if cases_or_cohort is not None else {}
    consumed_case_ids = set()
    recomputed_consumed = []
    for index, case in enumerate(consumed_cases):
        if not isinstance(case, dict):
            _fail("invalid_fit_ledger_case",
                  f"{context}: consumedCases[{index}] must be a mapping")
        case_id = str(case.get("caseId") or "")
        if case_id in consumed_case_ids:
            _fail("duplicate_case",
                  f"{context}: duplicate consumed caseId {case_id}")
        consumed_case_ids.add(case_id)
        outcome_id = str(case.get("outcomeId") or "")
        origin_iso = replay.canonical_origin(
            case.get("origin"), context=f"{context} case {case_id} origin")
        target_date = str(case.get("targetDate") or "")[:10]
        game_id = str(case.get("gameId") or "")
        player_id = str(case.get("playerId") or "")
        expected_case_id = replay.case_id(origin_iso, target_date, player_id, game_id)
        expected_outcome_id = "|".join((target_date, game_id, player_id))
        if case_id != expected_case_id or outcome_id != expected_outcome_id:
            _fail("fit_ledger_case_identity_mismatch",
                  f"{context}: case {case_id!r} canonical identity mismatch")
        if not case.get("inputProvenance") or not case.get("inputProvenanceDigest"):
            if require_authoritative or ledger.get("authoritative"):
                _fail("missing_fit_input_provenance",
                      f"{context}: consumed case {case_id} missing inputProvenance")
            prov_check = _validate_case_provenance(
                case.get("inputProvenance"), origin_iso=origin_iso,
                case_label=case_id, require_authoritative=False)
            if (case.get("inputProvenance") is None
                    and case.get("inputProvenanceDigest") is not None):
                _fail("input_provenance_digest_mismatch",
                      f"{context}: consumed case {case_id} inputProvenance "
                      "digest disagrees")
        else:
            if case.get("inputProvenanceDigest") != sha256_json(
                    case.get("inputProvenance")):
                _fail("input_provenance_digest_mismatch",
                      f"{context}: consumed case {case_id} inputProvenance digest "
                      "disagrees")
            prov_check = _validate_case_provenance(
                case.get("inputProvenance"), origin_iso=origin_iso,
                case_label=case_id,
                require_authoritative=bool(require_authoritative))
            if prov_check["digest"] != case.get("inputProvenanceDigest"):
                _fail("input_provenance_digest_mismatch",
                      f"{context}: consumed case {case_id} input provenance changed")
        if bool(prov_check["authoritative"]) != bool(
                case.get("inputProvenanceAuthoritative")):
            _fail("input_provenance_authority_mismatch",
                  f"{context}: consumed case {case_id} provenance authority "
                  "flag disagrees with recomputation")
        if require_authoritative and not prov_check["authoritative"]:
            _fail("non_authoritative_fit_ledger",
                  f"{context}: consumed case {case_id} input provenance is "
                  "not authoritative",
                  missingIdentity=prov_check["missingInputIdentity"][:5],
                  missingAvailability=prov_check["missingInputAvailability"][:5])
        universe_check = _validate_case_universe(
            case.get("caseUniverse"), case_label=case_id)
        if bool(universe_check["eligible"]) != bool(
                case.get("caseUniverseEligible")):
            _fail("case_universe_authority_mismatch",
                  f"{context}: consumed case {case_id} universe eligibility "
                  "flag disagrees with recomputation")
        if require_authoritative and not universe_check["eligible"]:
            _fail("case_universe_ineligible",
                  f"{context}: consumed case {case_id} is not origin-universe "
                  "eligible: " + str(universe_check["missing"][:2]))
        outcome_info = extract_outcome_revision_evidence(
            case.get("outcomeEvidence") if isinstance(
                case.get("outcomeEvidence"), dict) else {})
        stored_outcome = case.get("outcomeEvidence") if isinstance(
            case.get("outcomeEvidence"), dict) else {}
        # Validate stored outcome revision identity/timestamp directly.
        if not stored_outcome.get("revisionId"):
            _fail("missing_outcome_revision_identity",
                  f"{context}: consumed case {case_id} missing verified "
                  "outcome revision identity")
        observed_raw = stored_outcome.get("observedAvailableAt")
        if observed_raw in (None, ""):
            _fail("missing_outcome_observation_timestamp",
                  f"{context}: consumed case {case_id} missing observed "
                  "verified outcome revision timestamp (target date alone is "
                  "not availability)")
        observed_ts, observed_date_only = _canonical_ts(
            observed_raw, label=f"{context} case {case_id} outcome observation")
        if observed_date_only:
            _fail("date_only_outcome_observation",
                  f"{context}: consumed case {case_id} outcome observation is "
                  "date-only; exact availability required")
        if earliest_origin_iso is not None and not (
                _parse_ts(observed_ts) < _parse_ts(earliest_origin_iso)):
            _fail("fit_input_availability_not_before_evaluation_origin",
                  f"{context}: consumed case {case_id} outcome observed "
                  f"{observed_ts} is not strictly before earliest evaluation "
                  f"origin {earliest_origin_iso}")
        if require_authoritative and not stored_outcome.get("authoritative"):
            _fail("non_authoritative_fit_ledger",
                  f"{context}: consumed case {case_id} outcome revision "
                  "evidence is not authoritative")
        # Recompute source entries and max availability.
        source_entries = []
        for entry in prov_check["normalizedInputs"]:
            entry_copy = dict(entry)
            entry_copy["role"] = "case_input"
            source_entries.append(entry_copy)
        for obs in stored_outcome.get("observations") or []:
            if not isinstance(obs, dict):
                continue
            source_entries.append({
                "source": "verified_outcome_revision",
                "revisionId": stored_outcome.get("revisionId"),
                "availableAt": obs.get("availableAt"),
                "dateOnly": bool(obs.get("dateOnly")),
                "evidenceQuality": stored_outcome.get("evidenceQuality"),
                "authoritative": bool(
                    stored_outcome.get("authoritative")
                    and not obs.get("dateOnly")),
                "diagnosticOnly": bool(
                    obs.get("dateOnly") or not stored_outcome.get("authoritative")),
                "role": f"outcome_observation:{obs.get('source')}",
            })
        components = case.get("components")
        if not isinstance(components, dict):
            _fail("missing_component_evidence",
                  f"{context}: consumed case {case_id} missing component evidence")
        for cid in component_ids:
            comp = components.get(str(cid))
            if not isinstance(comp, dict):
                _fail("missing_component_evidence",
                      f"{context}: consumed case {case_id} missing component {cid}")
            if not comp.get("componentArtifactSha256") or not comp.get(
                    "componentVersion"):
                _fail("missing_component_artifact_identity",
                      f"{context}: consumed case {case_id} component {cid} "
                      "missing predictive artifact version/hash")
            descriptor = _component_descriptor_from_fields(comp)
            if (comp.get("componentArtifactSha256")
                    != sha256_json(descriptor)):
                _fail("component_artifact_hash_mismatch",
                      f"{context}: consumed case {case_id} component {cid} "
                      "artifact hash disagrees with descriptor")
            if not comp.get("fitManifestHashes"):
                _fail("missing_component_fit_manifest",
                      f"{context}: consumed case {case_id} component {cid} "
                      "missing fit manifest hashes")
            if require_authoritative and not comp.get(
                    "fitManifestAuthoritative"):
                _fail("non_authoritative_fit_ledger",
                      f"{context}: consumed case {case_id} component {cid} "
                      "fit manifest is not authoritative")
            if require_authoritative and not comp.get(
                    "fitMaxInputAvailability"):
                _fail("missing_actual_input_availability",
                      f"{context}: consumed case {case_id} component {cid} "
                      "missing actual component fit input availability")
            if require_authoritative and (
                    comp.get("missingInputIdentity")
                    or comp.get("missingInputAvailability")
                    or comp.get("nonAuthoritativeInputs")):
                _fail("non_authoritative_fit_ledger",
                      f"{context}: consumed case {case_id} component {cid} "
                      "has incomplete/non-authoritative fit evidence")
            for entry in comp.get("fitInputs") or []:
                source_entries.append({
                    "source": entry.get("source"),
                    "revisionId": entry.get("revisionId"),
                    "availableAt": entry.get("availableAt"),
                    "dateOnly": bool(entry.get("dateOnly")),
                    "evidenceQuality": entry.get("evidenceQuality"),
                    "authoritative": bool(entry.get("authoritative")),
                    "diagnosticOnly": not bool(entry.get("authoritative")),
                    "role": entry.get("role") or f"component_fit:{cid}",
                })
        exact_timestamps = [entry["availableAt"] for entry in source_entries
                            if entry.get("availableAt") not in (None, "")
                            and not entry.get("dateOnly")]
        case_missing_identity = list(case.get("missingInputIdentity") or [])
        case_missing_availability = list(case.get("missingInputAvailability") or [])
        if require_authoritative and case_missing_identity:
            _fail("missing_fit_input_identity",
                  f"{context}: consumed case {case_id} has missing input "
                  f"identity {case_missing_identity[:2]}",
                  missingIdentity=case_missing_identity[:5])
        if require_authoritative and case_missing_availability:
            _fail("missing_input_availability",
                  f"{context}: consumed case {case_id} has missing input "
                  f"availability {case_missing_availability[:2]}",
                  missingAvailability=case_missing_availability[:5])
        computed_availability_complete = bool(
            not case_missing_identity and not case_missing_availability
            and exact_timestamps)
        computed_max = _max_timestamp(exact_timestamps) if computed_availability_complete else None
        if bool(case.get("availabilityComplete")) != computed_availability_complete:
            _fail("fit_ledger_availability_mismatch",
                  f"{context}: consumed case {case_id} availabilityComplete "
                  "disagrees with recomputed inputs")
        if case.get("maxInputAvailability") != computed_max:
            _fail("fit_ledger_availability_mismatch",
                  f"{context}: consumed case {case_id} maxInputAvailability "
                  "disagrees with recomputed inputs")
        if require_authoritative and not case.get("authoritative"):
            _fail("non_authoritative_fit_ledger",
                  f"{context}: consumed case {case_id} is not authoritative")
        # Check current cohort/package recomputation when supplied.
        if case_map and case_id in case_map:
            current = case_map[case_id]
            current_origin = replay.canonical_origin(
                current.get("origin"), context=f"{context} current case origin")
            if current_origin != origin_iso or str(
                    current.get("targetDate") or "")[:10] != target_date or str(
                    current.get("outcomeId") or "") != outcome_id:
                _fail("fit_ledger_case_membership_mismatch",
                      f"{context}: consumed case {case_id} disagrees with "
                      "current validated cohort case identity")
            if str(current.get("fold")) != str(case.get("fold")):
                _fail("fit_ledger_case_membership_mismatch",
                      f"{context}: consumed case {case_id} fold disagrees "
                      "with current cohort case")
            try:
                current_weight = float(current.get("caseWeight"))
            except (TypeError, ValueError):
                current_weight = None
            if current_weight is not None and abs(
                    current_weight - float(case.get("caseWeight", 0.0))) > 1e-12:
                _fail("fit_ledger_case_membership_mismatch",
                      f"{context}: consumed case {case_id} caseWeight disagrees "
                      "with current cohort case")
            current_prov = current.get("inputProvenance")
            if isinstance(current_prov, dict) and sha256_json(
                    current_prov) != case.get("inputProvenanceDigest"):
                _fail("input_provenance_digest_mismatch",
                      f"{context}: consumed case {case_id} inputProvenance "
                      "disagrees with current cohort case")
            current_universe = current.get("caseUniverse")
            if isinstance(current_universe, dict) and (
                    current_universe != case.get("caseUniverse")):
                _fail("case_universe_authority_mismatch",
                      f"{context}: consumed case {case_id} caseUniverse "
                      "disagrees with current cohort case")
            current_outcome = current.get("outcomeEvidence")
            if isinstance(current_outcome, dict):
                for stored_key, current_key in (
                        ("revisionId", "revisionId"),
                        ("observedAvailableAt", "observedAvailableAt"),
                        ("authoritative", "authoritative")):
                    if current_key in current_outcome and (
                            stored_outcome.get(stored_key)
                            != current_outcome.get(current_key)):
                        _fail("fit_ledger_outcome_evidence_mismatch",
                              f"{context}: consumed case {case_id} outcome "
                              f"{stored_key} disagrees with current cohort case")
            if package is not None:
                recomputed = _recompute_case_component_evidence(
                    case, current, package, component_ids)
                for cid in component_ids:
                    stored = components.get(str(cid)) or {}
                    for key in ("componentArtifactSha256",
                                "fitManifestHashes", "fitInformationCutoff",
                                "fitMaxInputAvailability"):
                        if key in recomputed[cid] and stored.get(key) != recomputed[cid][key]:
                            _fail("component_artifact_hash_mismatch",
                                  f"{context}: consumed case {case_id} "
                                  f"component {cid} {key} disagrees with "
                                  "current validated package evidence")
        recomputed_consumed.append(case)
    if cases_or_cohort is not None and check_cohort_membership:
        # Every consumed case must exist in the provided cohort cases.
        if case_map:
            missing = sorted(consumed_case_ids - set(case_map))
            if missing:
                _fail("fit_ledger_case_membership_mismatch",
                      f"{context}: consumed cases missing from validated cohort "
                      f"{missing[:3]}")

    # Top-level recomputation of missing lists / availability.
    recomputed_missing_identity = []
    recomputed_missing_availability = []
    recomputed_non_authoritative = []
    for case in consumed_cases:
        recomputed_missing_identity.extend(case.get("missingInputIdentity") or [])
        recomputed_missing_availability.extend(
            case.get("missingInputAvailability") or [])
        recomputed_non_authoritative.extend(case.get("nonAuthoritativeInputs") or [])
    if ledger.get("missingInputIdentity") != recomputed_missing_identity:
        _fail("fit_ledger_missing_input_mismatch",
              f"{context}: missingInputIdentity disagrees with consumed cases")
    if ledger.get("missingInputAvailability") != recomputed_missing_availability:
        _fail("fit_ledger_missing_input_mismatch",
              f"{context}: missingInputAvailability disagrees with consumed cases")
    if ledger.get("nonAuthoritativeInputs") != recomputed_non_authoritative:
        _fail("fit_ledger_missing_input_mismatch",
              f"{context}: nonAuthoritativeInputs disagrees with consumed cases")
    all_complete = bool(
        consumed_cases and all(case.get("availabilityComplete")
                               for case in consumed_cases)
        and not recomputed_missing_identity
        and not recomputed_missing_availability)
    if bool(ledger.get("availabilityComplete")) != all_complete:
        _fail("fit_ledger_availability_mismatch",
              f"{context}: top-level availabilityComplete disagrees")
    if all_complete:
        expected_max = _max_timestamp([
            case.get("maxInputAvailability") for case in consumed_cases
            if case.get("maxInputAvailability") is not None])
        if ledger.get("maxInputAvailability") != expected_max:
            _fail("fit_ledger_availability_mismatch",
                  f"{context}: top-level maxInputAvailability disagrees with "
                  "consumed cases")
        if ledger.get("maxInputAvailabilitySource") != "consumed_input_ledger":
            _fail("fit_ledger_availability_source_mismatch",
                  f"{context}: actual maxInputAvailability must be sourced "
                  "from consumed_input_ledger, not a derived bound")
        if ledger.get("fitInformationCutoffSource") not in (
                "actual_max_input_availability", "caller_supplied"):
            _fail("fit_ledger_availability_source_mismatch",
                  f"{context}: authoritative ledger fit cutoff source cannot "
                  "be a derived target-date bound")
        if expected_max is not None and (
                historical_recomputation_ts < _parse_ts(expected_max)):
            _fail("historical_recomputation_before_input_observation",
                  f"{context}: historical recomputation timestamp "
                  f"{historical_recomputation} precedes consumed input "
                  f"availability {expected_max}; observations cannot be "
                  "backdated")
    else:
        if ledger.get("maxInputAvailability") is not None:
            _fail("fit_ledger_availability_mismatch",
                  f"{context}: incomplete input availability cannot claim an "
                  "actual maxInputAvailability")
        if require_authoritative or ledger.get("authoritative"):
            _fail("missing_actual_input_availability",
                  f"{context}: authoritative real fit requires complete exact "
                  "input availability; derived bounds cannot become authoritative",
                  missingIdentity=recomputed_missing_identity[:5],
                  missingAvailability=recomputed_missing_availability[:5])
    # Top-level component aggregate consistency.
    consumed_components = ledger.get("consumedComponents")
    if not isinstance(consumed_components, dict) or set(
            map(str, consumed_components)) != set(map(str, component_ids)):
        _fail("fit_ledger_component_mismatch",
              f"{context}: consumedComponents disagree with componentIds")
    for cid in component_ids:
        comp = consumed_components.get(str(cid))
        if not isinstance(comp, dict):
            _fail("fit_ledger_component_mismatch",
                  f"{context}: consumed component {cid} missing")
        recomputed_hash = sha256_json([
            {
                "caseId": case.get("caseId"),
                "fold": case.get("fold"),
                "componentArtifactSha256": (
                    (case.get("components") or {}).get(str(cid)) or {}).get(
                        "componentArtifactSha256"),
                "fitManifestHashes": (
                    (case.get("components") or {}).get(str(cid)) or {}).get(
                        "fitManifestHashes"),
                "fitInformationCutoff": (
                    (case.get("components") or {}).get(str(cid)) or {}).get(
                        "fitInformationCutoff"),
                "fitMaxInputAvailability": (
                    (case.get("components") or {}).get(str(cid)) or {}).get(
                        "fitMaxInputAvailability"),
            }
            for case in sorted(consumed_cases,
                               key=lambda item: (
                                   str(item.get("fold")), str(item.get("targetDate")),
                                   str(item.get("origin")), str(item.get("caseId"))))
        ])
        if comp.get("caseArtifactBindingSha256") != recomputed_hash:
            _fail("component_artifact_hash_mismatch",
                  f"{context}: component {cid} case artifact binding digest "
                  "disagrees with consumed cases")

    # Authoritative / diagnostic consistency.
    synthetic_flag = bool(
        ledger.get("syntheticOnly") or ledger.get("notRealEvidence")
        or ledger.get("fixtureOnly") or structural_mode
        or initial_disposition["fixtureOnly"]
        or initial_disposition["syntheticOnly"])
    evidence_kind = str(ledger.get("evidenceKind") or "").casefold()
    if not structural_mode and initial_disposition["realModeRequested"]:
        conflict_reason = mek.real_mode_conflict_reason(initial_disposition)
        if conflict_reason is not None:
            _fail("synthetic_real_evidence_conflict",
                  f"{context}: {conflict_reason}",
                  markers=initial_disposition["markers"][:8])
    if synthetic_flag and ledger.get("authoritative"):
        _fail("synthetic_real_evidence_conflict",
              f"{context}: synthetic/fixture ledger cannot be authoritative "
              "real evidence")
    computed_authoritative = bool(
        not synthetic_flag
        and not structural_mode
        and evidence_kind in me_real_evidence_kinds()
        and initial_disposition["authoritativeEligible"]
        and all_complete
        and consumed_cases
        and all(case.get("authoritative") for case in consumed_cases)
        and all((consumed_components.get(str(cid)) or {}).get("authoritative")
                for cid in component_ids))
    if bool(ledger.get("authoritative")) != computed_authoritative:
        _fail("fit_ledger_authority_mismatch",
              f"{context}: ledger authoritative flag disagrees with recomputed "
              "authoritative evidence")
    if require_authoritative and not computed_authoritative:
        structural_override = bool(
            structural_mode
            and ledger.get("structuralValidationOnly") is True
            and ledger.get("diagnosticOnly") is True
            and ledger.get("authoritative") is not True)
        if not structural_override:
            _fail("non_authoritative_fit_ledger",
                  f"{context}: real evidence fitting requires an authoritative "
                  "complete consumed-input ledger",
                  missingIdentity=recomputed_missing_identity[:5],
                  missingAvailability=recomputed_missing_availability[:5],
                  syntheticOnly=synthetic_flag)
    if (initial_disposition["realModeRequested"] and not structural_mode
            and not initial_disposition["authoritativeEligible"]):
        codes = list(initial_disposition.get("blockerCodes") or [
            mek.UNVERIFIED_SOURCE_IDENTITY_CODE])
        _fail(codes[0],
              f"{context}: real evidence ledger requires independently "
              "verified frozen source identity and compatible source/manifest "
              f"provenance (blockers={codes})")
    if synthetic_flag and ledger.get("diagnosticOnly") is not True:
        _fail("synthetic_real_evidence_conflict",
              f"{context}: synthetic ledger must remain diagnostic-only")
    if not computed_authoritative and ledger.get("diagnosticOnly") is not True:
        _fail("fit_ledger_authority_mismatch",
              f"{context}: non-authoritative ledger must be diagnostic-only")

    final_disposition = dict(initial_disposition)
    if structural_mode:
        evidence_kind_out = "contract_fixture"
        final_disposition.update({
            "evidenceKind": "contract_fixture",
            "syntheticOnly": True, "notRealEvidence": True,
            "fixtureOnly": True, "contractFixtureOnly": True,
            "diagnosticOnly": True, "structuralValidationOnly": True,
            "authoritativeEligible": False, "realEvidenceBound": False,
            "activationAllowed": False, "defaultModelUnchanged": True})
    elif computed_authoritative:
        evidence_kind_out = "real"
        final_disposition.update({
            "evidenceKind": "real", "syntheticOnly": False,
            "notRealEvidence": False, "fixtureOnly": False,
            "contractFixtureOnly": False, "diagnosticOnly": False,
            "structuralValidationOnly": False,
            "authoritativeEligible": True, "realEvidenceBound": True,
            "activationAllowed": False, "defaultModelUnchanged": True})
    else:
        evidence_kind_out = str(ledger.get("evidenceKind") or "unspecified")
        final_disposition.update({
            "evidenceKind": evidence_kind_out,
            "syntheticOnly": bool(synthetic_flag),
            "notRealEvidence": True,
            "fixtureOnly": bool(synthetic_flag),
            "diagnosticOnly": True,
            "structuralValidationOnly": False,
            "authoritativeEligible": False,
            "realEvidenceBound": False,
            "activationAllowed": False,
            "defaultModelUnchanged": True})
    final_disposition_summary = mek.disposition_summary(final_disposition)

    # Role-specific tuning/calibration dependencies.
    if role == "ensemble_weights":
        _validate_lambda_fold_dependencies(ledger, context=context)
    if role == "threshold_grid":
        deps = ledger.get("calibrationDependencies") or {}
        _validate_calibration_dependencies(
            ledger, {"thresholds": deps.get("thresholds") or {}},
            earliest_origin_iso=earliest_origin_iso,
            evaluated_outcome_ids=evaluated_ids, context=context)
    return {
        "valid": True,
        "ledgerVersion": ledger.get("ledgerVersion"),
        "ledgerContractVersion": ledger.get("ledgerContractVersion"),
        "role": role,
        "ledgerSha256": ledger.get("ledgerSha256"),
        "consumedInputDigest": ledger.get("consumedInputDigest"),
        "caseMembershipSha256": ledger.get("caseMembershipSha256"),
        "evidenceKind": evidence_kind_out,
        "syntheticOnly": bool(synthetic_flag),
        "diagnosticOnly": bool(ledger.get("diagnosticOnly")),
        "fixtureOnly": bool(final_disposition_summary["fixtureOnly"]),
        "contractFixtureOnly": bool(
            final_disposition_summary["contractFixtureOnly"]),
        "structuralValidationOnly": bool(
            final_disposition_summary["structuralValidationOnly"]),
        "authoritativeEligible": bool(
            final_disposition_summary["authoritativeEligible"]),
        "realEvidenceBound": bool(
            final_disposition_summary["realEvidenceBound"]),
        "activationAllowed": False,
        "evidenceDisposition": copy.deepcopy(final_disposition_summary),
        "blockerCodes": list(final_disposition_summary["blockerCodes"]),
        "markers": list(final_disposition_summary["markers"]),
        "authoritative": bool(ledger.get("authoritative")),
        "availabilityComplete": bool(ledger.get("availabilityComplete")),
        "maxInputAvailability": ledger.get("maxInputAvailability"),
        "fitInformationCutoff": ledger.get("fitInformationCutoff"),
        "fitInformationCutoffBoundary": ledger.get("fitInformationCutoffBoundary"),
        "consumedCaseCount": len(consumed_cases),
        "consumedOutcomeCount": len(recomputed_membership["allOutcomeIds"]),
        "evaluatedOutcomeIdsDisjoint": True,
        "completedInputDigest": recomputed_input_digest,
        "completedLedgerSha256": recomputed_ledger_sha,
    }


def me_real_evidence_kinds():
    # Keep import-free of ml_ensemble (avoid import cycles); the same tuple is
    # owned by ml_ensemble.REAL_EVIDENCE_KINDS.
    return ("real", "observed_real", "genuine_real")


def validate_fit_artifact_ledger(
    artifact, *, role, cases_or_cohort=None, evaluated_outcome_ids=None,
    earliest_eval_origin=None, earliest_eval_target=None,
    require_authoritative=False, component_ids=None, fit_manifest=None,
    fit_validated=None, expected_consumed_case_ids=None,
    expected_fold_by_case=None, check_cohort_membership=False,
    weight_fit_ledger_sha256=None, validated_cohort_cases=None,
    validation_package=None, validation_mode="production",
    source_verifier=None, context="fit artifact ledger",
):
    """Validate an artifact and its embedded consumed-input ledger binding."""
    if not isinstance(artifact, dict):
        _fail("invalid_fit_artifact", f"{context}: artifact must be a mapping")
    if validation_mode not in mek.VALIDATION_MODES:
        _fail("invalid_fit_ledger_mode",
              f"{context}: unsupported validation_mode {validation_mode!r}")
    structural_mode = (
        validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE)
    requested_artifact_kind = (
        "real" if (require_authoritative
                   or mek.is_real_evidence_kind(artifact.get("evidenceKind")))
        else (artifact.get("evidenceKind") or "unspecified"))
    artifact_disposition = mek.inspect_evidence(
        artifact, requested_evidence_kind=requested_artifact_kind,
        context=context, root_label="fitArtifact",
        validation_mode=validation_mode, source_verifier=source_verifier)
    if artifact_disposition["realModeRequested"] and not structural_mode:
        conflict_reason = mek.real_mode_conflict_reason(artifact_disposition)
        if conflict_reason is not None:
            _fail("synthetic_real_evidence_conflict",
                  f"{context}: {conflict_reason}",
                  markers=artifact_disposition["markers"][:8])
    ledger = artifact.get("fitLedger")
    if not isinstance(ledger, dict):
        if require_authoritative or artifact.get("fitLedgerSha256") not in (None, ""):
            _fail("missing_fit_input_ledger",
                  f"{context}: artifact requires embedded consumed-input ledger")
        return {
            "valid": True,
            "ledgerPresent": False,
            "ledgerValidated": False,
            "authoritative": False,
            "diagnosticOnly": True,
            "evidenceKind": artifact_disposition["evidenceKind"],
            "syntheticOnly": bool(artifact_disposition["syntheticOnly"]),
            "structuralValidationOnly": bool(structural_mode),
            "authoritativeEligible": False,
            "realEvidenceBound": False,
            "activationAllowed": False,
            "evidenceDisposition": mek.disposition_summary(
                artifact_disposition),
            "missingLedgerReason": "legacy_synthetic_artifact_without_ledger",
        }
    membership_context = validated_cohort_cases
    membership_check = bool(validated_cohort_cases is not None)
    if membership_context is None:
        membership_context = cases_or_cohort
        membership_check = bool(check_cohort_membership)
    ledger_validation = validate_fit_consumed_input_ledger(
        ledger, expected_role=role, expected_component_ids=component_ids,
        earliest_eval_origin=earliest_eval_origin,
        earliest_eval_target=earliest_eval_target,
        evaluated_outcome_ids=evaluated_outcome_ids,
        require_authoritative=require_authoritative,
        validation_mode=validation_mode,
        source_verifier=source_verifier,
        required_consumed_case_ids=expected_consumed_case_ids,
        required_fold_by_case=expected_fold_by_case,
        cases_or_cohort=membership_context,
        package=validation_package,
        check_cohort_membership=membership_check,
        context=f"{context} consumed-input ledger")
    # Artifact top-level binding fields.
    if artifact.get("fitLedgerVersion") != ledger.get("ledgerVersion"):
        _fail("fit_artifact_ledger_binding_mismatch",
              f"{context}: artifact fitLedgerVersion disagrees")
    if artifact.get("fitLedgerSha256") != ledger.get("ledgerSha256"):
        _fail("fit_artifact_ledger_binding_mismatch",
              f"{context}: artifact fitLedgerSha256 disagrees with ledger")
    if artifact.get("fitLedgerInputDigest") != ledger.get("consumedInputDigest"):
        _fail("fit_artifact_ledger_binding_mismatch",
              f"{context}: artifact fitLedgerInputDigest disagrees with ledger")
    for artifact_key, ledger_key in (
            ("fitLedgerAuthoritative", "authoritative"),
            ("fitLedgerDiagnosticOnly", "diagnosticOnly"),
            ("fitLedgerSyntheticOnly", "syntheticOnly")):
        if artifact_key in artifact and bool(
                artifact.get(artifact_key)) != bool(ledger.get(ledger_key)):
            _fail("fit_artifact_ledger_binding_mismatch",
                  f"{context}: artifact {artifact_key} disagrees with ledger")
    # Any explicit fixture/diagnostic marker on the artifact or its ledger
    # conflicts with a real/non-synthetic ledger claim; structural fixture
    # validation remains non-authoritative.
    artifact_markers = list(artifact_disposition["markers"])
    if (artifact_markers and not ledger.get("syntheticOnly")
            and not ledger.get("structuralValidationOnly")
            and not ledger.get("diagnosticOnly")):
        _fail("synthetic_real_evidence_conflict",
              f"{context}: fixture-marked artifact claims non-synthetic "
              f"ledger (markers={artifact_markers[:6]})")
    if (require_authoritative and not ledger.get("authoritative")
            and not (structural_mode
                     and ledger.get("structuralValidationOnly") is True
                     and ledger.get("diagnosticOnly") is True)):
        _fail("non_authoritative_fit_ledger",
              f"{context}: real artifact requires authoritative ledger")
    if fit_manifest is not None:
        _validate_manifest_linked(
            ledger, fit_manifest=fit_manifest, fit_validated=fit_validated,
            role=role, context=context)
    # Artifact binding payload digest.
    bindings = [item for item in ledger.get("artifactBindings") or []
                if isinstance(item, dict) and item.get("role") == role]
    if len(bindings) != 1:
        _fail("fit_artifact_ledger_binding_mismatch",
              f"{context}: ledger requires exactly one binding for role {role}")
    recomputed_payload = build_artifact_binding_payload(role, artifact, ledger)
    if bindings[0].get("payloadSha256") != sha256_json(recomputed_payload):
        _fail("fit_artifact_ledger_binding_mismatch",
              f"{context}: artifact weights/lambda/thresholds disagree with "
              "ledger binding payload")
    if bindings[0].get("payload") != json_safe(recomputed_payload):
        _fail("fit_artifact_ledger_binding_mismatch",
              f"{context}: ledger binding payload disagrees with artifact")
    # Role-specific tuning / calibration dependencies.
    if role == "ensemble_weights":
        _validate_lambda_tuning(ledger, artifact, context=context)
    elif role == "threshold_grid":
        start_day = str(earliest_eval_target or "")[:10] or None
        if isinstance(artifact.get("thresholds"), dict) and isinstance(
                artifact["thresholds"].get("provenanceByBlock"), dict):
            pass
        _validate_calibration_dependencies(
            ledger, artifact,
            earliest_origin_iso=(
                replay.canonical_origin(earliest_eval_origin,
                                        context=f"{context} earliest origin")
                if earliest_eval_origin not in (None, "") else None),
            evaluated_outcome_ids=evaluated_outcome_ids or [],
            context=context)
        deps = ledger.get("calibrationDependencies") or {}
        if weight_fit_ledger_sha256 is not None:
            if deps.get("weightFitLedgerSha256") != weight_fit_ledger_sha256:
                _fail("calibration_weight_ledger_dependency_mismatch",
                      f"{context}: calibration weight-fit ledger dependency "
                      "disagrees")
    # Evaluation cohort disjointness/identity checks.
    if cases_or_cohort is not None:
        case_map = _ledger_cases_map(cases_or_cohort)
        if case_map:
            eval_case_ids = set(case_map)
            eval_outcomes = {str(case.get("outcomeId")) for case in case_map.values()
                             if case.get("outcomeId") not in (None, "")}
            if evaluated_outcome_ids:
                eval_outcomes.update(map(str, evaluated_outcome_ids))
            consumed_ids = set(
                (ledger.get("caseFoldMembership") or {}).get("allCaseIds") or [])
            consumed_outcomes = set(
                (ledger.get("caseFoldMembership") or {}).get("allOutcomeIds") or [])
            if check_cohort_membership:
                if not consumed_ids <= eval_case_ids:
                    # When explicitly checking fit cohort membership this is
                    # an error; callers validating evaluation cases use
                    # check_cohort_membership=False and the disjoint check.
                    _fail("fit_ledger_case_membership_mismatch",
                          f"{context}: ledger consumed cases missing from cohort")
            else:
                overlap_ids = sorted(consumed_ids & eval_case_ids)
                overlap_outcomes = sorted(consumed_outcomes & eval_outcomes)
                if overlap_ids or overlap_outcomes:
                    _fail("same_block_fit",
                          f"{context}: ledger consumed inputs overlap "
                          "evaluation cohort")
    return {
        **ledger_validation,
        "ledgerPresent": True,
        "ledgerValidated": True,
        "fitLedgerSha256": ledger.get("ledgerSha256"),
        "fitLedgerInputDigest": ledger.get("consumedInputDigest"),
        "bindingRole": role,
    }


# ---------------------------------------------------------------------------
# Manifest helper inputs

def manifest_inputs_from_ledger(ledger, *, include_synthetic_marker=False,
                                include_non_authoritative_marker=False):
    """Return compact manifest input entries derived from a ledger."""
    entries = []
    seen = set()
    def add(item):
        token = canonical_json(item)
        if token in seen:
            return
        seen.add(token)
        entries.append(item)
    for case in ledger.get("consumedCases") or []:
        prov = case.get("inputProvenance")
        if isinstance(prov, dict):
            for raw in prov.get("inputs") or []:
                if not isinstance(raw, dict):
                    continue
                normalized = _normalize_source_entry(raw, role="case_input")
                item = {
                    "source": normalized["source"],
                    "revisionId": normalized["revisionId"],
                    "availableAt": normalized["availableAt"],
                    "evidenceQuality": normalized["evidenceQuality"],
                    "authoritative": bool(normalized["authoritative"]),
                    "dateOnly": bool(normalized["dateOnly"]),
                    "diagnosticOnly": bool(normalized["diagnosticOnly"]),
                }
                if item["dateOnly"]:
                    item["evidenceQuality"] = "date_level_approximation"
                    item["authoritative"] = False
                    item["diagnosticOnly"] = True
                if item["source"] and item["revisionId"]:
                    add(item)
        outcome = case.get("outcomeEvidence") or {}
        if outcome.get("revisionId"):
            observations = outcome.get("observations") or []
            if not observations and outcome.get("observedAvailableAt"):
                observations = [{
                    "availableAt": outcome.get("observedAvailableAt"),
                    "dateOnly": bool(outcome.get("dateOnly"))}]
            for obs in observations:
                if not isinstance(obs, dict):
                    continue
                item = {
                    "source": "verified_outcome_revision",
                    "revisionId": outcome.get("revisionId"),
                    "availableAt": obs.get("availableAt"),
                    "evidenceQuality": outcome.get("evidenceQuality") or "unknown",
                    "authoritative": bool(
                        outcome.get("authoritative")
                        and not obs.get("dateOnly")),
                    "dateOnly": bool(obs.get("dateOnly")),
                    "diagnosticOnly": bool(
                        obs.get("dateOnly") or not outcome.get("authoritative")),
                }
                if item["dateOnly"]:
                    item["evidenceQuality"] = "date_level_approximation"
                    item["authoritative"] = False
                    item["diagnosticOnly"] = True
                add(item)
        for comp in (case.get("components") or {}).values():
            if not isinstance(comp, dict):
                continue
            for entry in comp.get("fitInputs") or []:
                item = {
                    "source": entry.get("source"),
                    "revisionId": entry.get("revisionId"),
                    "availableAt": entry.get("availableAt"),
                    "evidenceQuality": entry.get("evidenceQuality") or "unknown",
                    "authoritative": bool(entry.get("authoritative")),
                    "dateOnly": bool(entry.get("dateOnly")),
                    "diagnosticOnly": bool(
                        entry.get("diagnosticOnly",
                                  not entry.get("authoritative"))),
                }
                if item["dateOnly"]:
                    item["evidenceQuality"] = "date_level_approximation"
                    item["authoritative"] = False
                    item["diagnosticOnly"] = True
                if item["source"] and item["revisionId"]:
                    add(item)
    entries.sort(key=lambda item: (
        str(item.get("source")), str(item.get("revisionId")),
        str(item.get("availableAt")), str(item.get("evidenceQuality"))))
    if include_synthetic_marker or ledger.get("syntheticOnly"):
        entries.append({
            "source": "synthetic_fixture_contract_marker",
            "revisionId": "synthetic_fixture_only_not_real_evidence",
            "evidenceQuality": "unknown",
            "authoritative": False,
            "diagnosticOnly": True,
        })
    elif (include_non_authoritative_marker
          or (ledger.get("diagnosticOnly") is True
              and ledger.get("authoritative") is not True)):
        entries.append({
            "source": "non_authoritative_fit_ledger_marker",
            "revisionId": "ledger_diagnostic_only",
            "evidenceQuality": "unknown",
            "authoritative": False,
            "diagnosticOnly": True,
        })
    return entries


def manifest_extra_fields(ledger):
    membership = ledger.get("caseFoldMembership") or {}
    return {
        "fitLedgerVersion": ledger.get("ledgerVersion"),
        "fitLedgerContractVersion": ledger.get("ledgerContractVersion"),
        "fitLedgerRole": ledger.get("role"),
        "fitLedgerSha256": ledger.get("ledgerSha256"),
        "fitLedgerInputDigest": ledger.get("consumedInputDigest"),
        "fitLedgerCaseMembershipSha256": membership.get("exactMembershipSha256"),
        "fitLedgerOutcomeIdsSha256": membership.get("outcomeIdsSha256"),
        "fitLedgerAuthoritative": bool(ledger.get("authoritative")),
        "fitLedgerDiagnosticOnly": bool(ledger.get("diagnosticOnly")),
        "fitLedgerSyntheticOnly": bool(ledger.get("syntheticOnly")),
        "fitLedgerHistoricalRecomputationUtc": ledger.get(
            "historicalRecomputationUtc"),
        "fitLedgerEvidenceKind": ledger.get("evidenceKind"),
        "fitLedgerStructuralValidationOnly": bool(
            ledger.get("structuralValidationOnly")),
        "fitLedgerContractFixtureOnly": bool(
            ledger.get("contractFixtureOnly")),
        "fitLedgerAuthoritativeEligible": bool(
            ledger.get("authoritativeEligible")),
        "fitLedgerRealEvidenceBound": bool(ledger.get("realEvidenceBound")),
        "fitLedgerBlockers": list(ledger.get("blockerCodes") or []),
        "evidenceDisposition": copy.deepcopy(
            ledger.get("evidenceDisposition")),
        "provenance": copy.deepcopy(ledger.get("provenance")),
        "sourceVersions": copy.deepcopy(ledger.get("sourceVersions")),
        "backingManifest": copy.deepcopy(ledger.get("backingManifest")),
    }


def case_ledger_roles_from_folds(fold_by_case, case_fold):
    """Return standard ledger roles for an earlier-fold fit case."""
    roles = []
    fold = int(case_fold) if case_fold not in (None, "") else None
    if fold is not None:
        if fold in (1, 2, 3, 4):
            roles.append("weight_fit_global_fold")
        if 2 <= fold <= 4:
            roles.append(f"lambda_validation_target_fold_{fold}")
        for validation_fold in (2, 3, 4):
            if fold < validation_fold:
                roles.append(f"lambda_scale_training_fold_{validation_fold}")
    return roles


__all__ = [
    "FIT_LEDGER_VERSION", "FIT_LEDGER_CONTRACT_VERSION", "FIT_LEDGER_ROLES",
    "FIT_LEDGER_BINDING_VERSION", "FIT_LEDGER_MANIFEST_FIELDS",
    "FitLedgerError", "canonical_json", "sha256_json", "json_safe",
    "extract_outcome_revision_evidence",
    "build_fit_consumed_input_ledger", "attach_fit_ledger_dependencies",
    "attach_artifact_binding", "build_artifact_binding_payload",
    "validate_fit_consumed_input_ledger", "validate_fit_artifact_ledger",
    "manifest_inputs_from_ledger", "manifest_extra_fields",
    "case_ledger_roles_from_folds",
]
