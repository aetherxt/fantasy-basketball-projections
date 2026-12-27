"""C13 canonical lead-fit case evidence ledger and validation.

A lead-time calibration fit consumes one row per saved pre-tip forecast
revision and its verified played outcome.  This module owns the contract that
binds every consumed row to:

* an exact saved forecast revision identity/hash and an exact reconstructible
  score distribution (raw draws or the exact stored histogram compressed from
  those draws);
* verified schedule/actual tipoff evidence, precise UTC origin and a recomputed
  strictly-positive lead time/bucket consistent with any supplied values;
* C09 final-completion eligibility and C10a scoring/label evidence with the
  true outcome revision/hash and observation availability at or before the
  inclusive exact fit information cutoff;
* PIT recomputed from the same saved score draws and verified authoritative
  actual FPTS using the deterministic jitter, or an independently verified
  stored PIT derivation proof;
* C02 evidence-kind disposition so fixture/legacy rows remain explicitly
  diagnostic and can never grant real authority.

Calendar-only inputs are normalized to a conservative end-of-UTC-day inclusive
boundary; timestamp inputs retain their exact UTC precision.  Publication
(``availableAt``) is kept separate from consumed information availability
(``maxInputAvailability`` <= ``fitCutoff``).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import date, datetime, time, timezone
from typing import Any

import numpy as np

from . import grading_evidence
from . import result_evidence
from . import schedule as schedule_model
from .calibration import pit as calibration_pit

LEDGER_VERSION = "c13-lead-fit-ledger-1"
CONTRACT_VERSION = "c13-lead-fit-evidence-1"
FIT_MANIFEST_VERSION = "c13-lead-fit-manifest-1"
PRODUCT_VERSION = "lead-rank-v2"
CDF_VERSION = "empirical-rank-grid-v1"
PIT_DERIVATION = "calibration.pit_searchsorted_jitter_v1"
EVIDENCE_VALIDATOR_VERSION = "ml-evidence-kind-1"
SUPPLIED_LEDGER_VERIFICATION_VERSION = "d10a-supplied-ledger-verification-1"
VALIDATED_LEDGER_IDENTITY_VERSION = "d10a-validated-ledger-identity-1"
DEFAULT_LEDGER_VERIFIER_REASON = "independent_ledger_verifier_verified"

VALIDATION_MODES = ("production", "contract_fixture")
TIMING_STATUSES = ("verified_actual", "scheduled_fallback", "unknown", "unresolved")
BUCKET_KEYS = ("nearTip", "twoToFourDays", "fivePlusDays")

# Reason codes are stable diagnostic counters.  The legacy ``excluded`` counters
# retained by fit_lead_artifact map to the same conditions for compatibility.
REASON_CODES = (
    "missingLeague", "missingPlayer", "missingGame", "missingOutcomeDate",
    "missingModelVersion", "missingScoringVersion", "modelVersionMismatch",
    "scoringVersionMismatch", "missingScoringPolicy", "scoringPolicyMismatch",
    "invalidScoringPolicy", "missingForecastRevisionId",
    "missingForecastRevisionHash", "forecastHashMismatch",
    "missingDistributionHash", "distributionHashMismatch",
    "missingDistribution", "invalidDistribution", "expiredDraws",
    "expiredOrEmptyDraws", "officialStatusZero", "unavailableForecast",
    "invalidForecastBasis", "invalidTimestamp", "contradictoryIssuedAt",
    "missingTimestamp", "missingTipoff", "invalidTimingClaim",
    "contradictoryTiming", "timingAuthorityMissing",
    "timingKnownAfterFitCutoff", "invalidLead", "leadNotPositive",
    "leadHoursMismatch", "bucketMismatch", "missingOutcomeAvailability",
    "invalidOutcomeTimestamp", "contradictoryOutcomeAvailability",
    "knownAfterFitCutoff", "knownAfterAvailability", "afterFitCutoff",
    "forecastKnownAfterFitCutoff", "caseCutoffAfterFitCutoff",
    "caseCutoffNotAuthoritative", "maxInputAvailabilityAfterFitCutoff",
    "missingCompletionEvidence", "completionBlocked", "pendingFinal",
    "completionKnownAfterCutoff", "partialFinal", "nonAppearanceDnp",
    "provisionalActual", "unverifiedDiscipline", "unavailableScoringEvidence",
    "corruptOutcome", "contradictoryActual", "missingActual", "dateMismatch",
    "identityMismatch", "missingOutcomeRevisionId", "missingOutcomeRevisionHash",
    "legacyDiagnosticLabel", "labelNotAuthoritative",
    "invalidPit", "invalidPitJitter", "pitMismatch", "pitProofInvalid",
    "missingPit", "duplicateOutcomeRows", "outcomeAliasMismatch",
    "fixtureOrDiagnosticMarker", "syntheticRealEvidenceConflict",
    "independentlyVerifiedSourceIdentityRequired",
    "missingRealProvenanceBinding", "structuralFixtureValidationOnly",
    "suppliedLedgerVersionMismatch", "suppliedLedgerScopeMismatch",
    "suppliedLedgerCutoffMismatch", "suppliedLedgerFlagsNotTrusted",
    "suppliedLedgerEntryInvalid", "suppliedLedgerEntryHashMismatch",
    "suppliedLedgerMembershipMismatch", "suppliedLedgerLedgerHashMismatch",
    "suppliedLedgerPitMismatch", "suppliedLedgerForecastHashMismatch",
    "suppliedLedgerDistributionHashMismatch", "suppliedLedgerScoringMismatch",
    "suppliedLedgerTimingEvidenceInvalid",
    "suppliedLedgerAppearanceEvidenceMissing",
    "suppliedLedgerEligibilityInvalid",
    "suppliedLedgerIndependentVerificationRequired",
    "suppliedLedgerVerifierRefused", "suppliedLedgerVerifierError",
    "suppliedLedgerResolvedInputsMissing",
    "suppliedLedgerResolvedSourceNotAuthoritative",
    "suppliedLedgerConsumedMembersMismatch",
    "suppliedLedgerSourceDispositionMismatch",
)

_LEGACY_EXCLUDED_MAP = {
    "invalidLead": ("invalidLead",),
    "missingTipoff": ("missingTipoff",),
    "missingOutcomeDate": ("missingOutcomeDate",),
    "invalidTimestamp": ("invalidTimestamp",),
    "officialStatusZero": ("officialStatusZero",),
    "unavailableForecast": ("unavailableForecast",),
    "expiredOrEmptyDraws": ("expiredOrEmptyDraws",),
    "unverifiedOrUnknownTiming": (
        "unverifiedOrUnknownTiming", "timingAuthorityMissing", "invalidTimingClaim",
        "contradictoryTiming"),
    "afterFitCutoff": ("afterFitCutoff",),
    "knownAfterAvailability": ("knownAfterAvailability", "knownAfterFitCutoff"),
    "invalidOutcomeTimestamp": ("invalidOutcomeTimestamp",),
}


def _canonical(value):
    def fallback(obj):
        return {"__non_json_type__": f"{type(obj).__module__}.{type(obj).__qualname__}"}
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=fallback)


def digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _safe_float(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _nonempty_str(value):
    if value is None:
        return None
    text = str(value).strip()
    return text or None


# ---------------------------------------------------------------------------
# Time/cutoff normalization


def parse_timestamp(value, label="timestamp"):
    """Parse a timezone-qualified timestamp preserving UTC microsecond precision."""
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as error:
            raise ValueError(f"{label} must be an ISO timestamp: {value!r}") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{label} needs an explicit timezone: {value!r}")
    return parsed.astimezone(timezone.utc)


def normalize_cutoff(value, label="fitCutoff"):
    """Normalize an inclusive information cutoff without losing precision.

    Date-only values use the conservative inclusive last instant of that UTC
    day.  Timestamp inputs keep their exact UTC value and precision.
    """
    if isinstance(value, dict) and "_dt" in value and "boundary" in value:
        return dict(value)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{label} is required")
    if isinstance(value, datetime):
        parsed = parse_timestamp(value, label)
        return {
            "input": value.isoformat(),
            "value": parsed.isoformat(),
            "boundary": parsed.isoformat(),
            "dateOnly": False,
            "precision": "timestamp",
            "semantics": "inclusive_utc_timestamp",
            "date": parsed.date().isoformat(),
            "_dt": parsed,
        }
    if isinstance(value, date):
        return _date_only_cutoff(value, label)
    text = str(value).strip()
    if len(text) == 10:
        try:
            day = date.fromisoformat(text)
        except ValueError as error:
            raise ValueError(f"{label} is not a valid ISO date: {value!r}") from error
        return _date_only_cutoff(day, label, input_text=text)
    parsed = parse_timestamp(text, label)
    return {
        "input": text,
        "value": parsed.isoformat(),
        "boundary": parsed.isoformat(),
        "dateOnly": False,
        "precision": "timestamp",
        "semantics": "inclusive_utc_timestamp",
        "date": parsed.date().isoformat(),
        "_dt": parsed,
    }


def _date_only_cutoff(day, label="fitCutoff", *, input_text=None):
    boundary = datetime.combine(day, time(23, 59, 59, 999999), tzinfo=timezone.utc)
    return {
        "input": input_text if input_text is not None else day.isoformat(),
        "value": day.isoformat(),
        "boundary": boundary.isoformat(),
        "dateOnly": True,
        "precision": "date",
        "semantics": "inclusive_end_of_utc_day",
        "date": day.isoformat(),
        "_dt": boundary,
    }


def cutoff_metadata(cutoff):
    return {key: value for key, value in cutoff.items() if not key.startswith("_")}


def parse_availability(value, label="availability"):
    """Parse an availability timestamp; date-only uses conservative end-of-day.

    Returns ``None`` for missing/blank; raises ``ValueError`` for malformed or
    timezone-naive timestamps.
    """
    if isinstance(value, dict) and "_dt" in value and "boundary" in value:
        return dict(value)
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, datetime):
        parsed = parse_timestamp(value, label)
        return {"value": parsed.isoformat(), "boundary": parsed.isoformat(),
                "dateOnly": False, "precision": "timestamp", "_dt": parsed}
    if isinstance(value, date):
        normalized = _date_only_cutoff(value, label)
        return {"value": normalized["value"], "boundary": normalized["boundary"],
                "dateOnly": True, "precision": "date", "_dt": normalized["_dt"]}
    text = str(value).strip()
    if len(text) == 10:
        try:
            day = date.fromisoformat(text)
        except ValueError as error:
            raise ValueError(f"{label} is not a valid ISO date: {value!r}") from error
        normalized = _date_only_cutoff(day, label, input_text=text)
        return {"value": normalized["value"], "boundary": normalized["boundary"],
                "dateOnly": True, "precision": "date", "_dt": normalized["_dt"]}
    parsed = parse_timestamp(text, label)
    return {"value": parsed.isoformat(), "boundary": parsed.isoformat(),
            "dateOnly": False, "precision": "timestamp", "_dt": parsed}


def _timestamp_or_none(value, label="timestamp"):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return parse_timestamp(value, label)


def _iso_utc(value, label="timestamp"):
    parsed = _timestamp_or_none(value, label)
    return parsed.isoformat() if parsed is not None else None


# ---------------------------------------------------------------------------
# Hashes/identities


def scoring_weights_hash(weights):
    if not isinstance(weights, dict):
        return None
    normalized = {}
    for key, value in weights.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        if not math.isfinite(number):
            return None
        normalized[str(key)] = number
    return digest(normalized)


def distribution_hash(draws):
    values = _extract_draws_list(draws)
    if values is None:
        return None
    return digest({"sampleCount": len(values), "sortedScoreDraws": sorted(values)})


def _extract_draws_list(draws):
    if draws is None or isinstance(draws, (str, bytes, dict)):
        return None
    if isinstance(draws, dict):
        return None
    try:
        array = np.asarray(draws, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        return None
    return [float(value) for value in array]


def _histogram_draws(evidence):
    if not isinstance(evidence, dict):
        return None
    scores = evidence.get("scores")
    frequencies = evidence.get("frequencies")
    if not isinstance(scores, list) or not isinstance(frequencies, list):
        return None
    if not scores or len(scores) != len(frequencies):
        return None
    values = []
    for score, count in zip(scores, frequencies):
        number = _safe_float(score)
        if (number is None or isinstance(count, bool)
                or not isinstance(count, int) or count <= 0):
            return None
        values.extend([number] * count)
    sample_count = evidence.get("sampleCount")
    if isinstance(sample_count, int) and sample_count != len(values):
        return None
    return values if values else None


def forecast_revision_hash(fields):
    """Deterministic hash of the immutable forecast revision identity/content.

    Includes the exact sorted score distribution hash, so mutating ``draws``
    without updating both hashes is detected as a forecast/distribution
    identity mismatch.
    """
    fields = dict(fields or {})
    weights = fields.get("scoringWeights")
    if not isinstance(weights, dict):
        weights = None
    payload = {
        "contractVersion": CONTRACT_VERSION,
        "league": _nonempty_str(fields.get("league")),
        "roster": _nonempty_str(fields.get("roster")),
        "player": _nonempty_str(fields.get("player") or fields.get("playerId")),
        "game": _nonempty_str(fields.get("game") or fields.get("gameId")),
        "targetDate": _nonempty_str(
            fields.get("targetDate") or fields.get("date") or fields.get("outcomeDate")),
        "issuedAt": _iso_utc(
            fields.get("issuedAt") or fields.get("predictionOrigin")
            or fields.get("origin"), "issuedAt")
        if (fields.get("issuedAt") or fields.get("predictionOrigin")
            or fields.get("origin")) else None,
        "tipoff": _iso_utc(fields.get("tipoff"), "tipoff") if fields.get("tipoff") else None,
        "modelVersion": _nonempty_str(fields.get("modelVersion")),
        "scoringVersion": _nonempty_str(fields.get("scoringVersion")),
        "scoringWeights": copy.deepcopy(weights),
        "forecastRevisionId": _nonempty_str(
            fields.get("forecastRevisionId") or fields.get("forecastId")),
        "forecastBasis": _nonempty_str(fields.get("forecastBasis")),
        "distributionHash": _nonempty_str(fields.get("distributionHash")),
        "sampleCount": fields.get("sampleCount"),
    }
    return digest(payload)


def deterministic_jitter(outcome_key, issued_at):
    """The existing deterministic SHA-256 jitter formula for fit PITs."""
    text = f"{outcome_key}|{issued_at}"
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) / 2**32


def canonical_outcome_key(league, player, game, scoring_version, model_version):
    return "|".join(
        "" if value is None else str(value)
        for value in (league, player, game, scoring_version, model_version))


def case_identity_hash(entry):
    payload = {
        "outcomeKey": entry.get("outcomeKey"),
        "forecastRevisionId": entry.get("forecastRevisionId"),
        "forecastRevisionHash": entry.get("forecastRevisionHash"),
        "distributionHash": entry.get("distributionHash"),
        "issuedAt": entry.get("issuedAt"),
        "modelVersion": entry.get("modelVersion"),
        "scoringVersion": entry.get("scoringVersion"),
        "outcomeRevisionId": entry.get("outcomeRevisionId"),
        "outcomeRevisionHash": entry.get("outcomeRevisionHash"),
    }
    return digest(payload)


# ---------------------------------------------------------------------------
# C02 evidence-kind seam with conservative local fallback

_MARKER_TRUE_KEYS = {
    "syntheticonly", "synthetic", "syntheticfixture", "syntheticfixtureonly",
    "syntheticfixtureonlynotrealoof", "notrealevidence", "notrealevidenceonly",
    "nonrealevidence", "mockonly", "syntheticorexcluded", "fixturemock",
    "contractfixtureonly", "contractfixture", "contractfixturemarker",
    "fixturecontract", "contractfixturevalidation", "contractfixtureinput",
    "fixtureonly", "isfixture", "fixturemarked", "fixturemarker",
    "fixturestub", "fixtureversion", "fixtureonlynotrealevidence",
    "diagnosticonly", "diagnosticfixture", "diagnosticmode",
    "revisiondiagnosticonly", "nonproduction", "stubnonproduction",
    "fixturebuilder", "testfixture", "syntheticfixturebuilder",
}
_REAL_CLAIM_KEYS = {
    "realevidence", "isrealevidence", "realobservations", "realdata",
    "realfit", "realobservationevidence", "observedreal", "genuinereal",
}
_IDENTITY_TEXT_KEYS = {
    "source", "provider", "providerkind", "producer", "producerkind",
    "builder", "buildername", "generator", "dataset", "datasource",
    "revisionsource", "sourceversion", "componentversion", "modelversion",
    "candidateversion", "fixtureversion", "version",
}
_NESTED_KEYS = {
    "provenance", "inputprovenance", "revisionprovenance", "sourceprovenance",
    "evidenceprovenance", "sourceversions", "manifest", "manifests",
    "components", "cases", "records", "rows", "outcomes", "outcome",
    "outcomeevidence", "evidence", "metadata", "configuration", "artifact",
    "artifacts", "fitmanifest", "fitledger", "ledger", "calibration",
    "distribution", "label", "targetlabel", "evidenceDisposition",
}
_DATA_KEYS = {
    "draws", "_draws", "scoredraws", "scores", "frequencies", "features",
    "values", "weights", "scoringweights", "boxCountEvidence",
    "fallbackPolicy",
}
_FIXTURE_TOKENS = ("synthetic", "fixture", "mock", "stub")
_NEGATIONS = {"non", "not", "no", "without", "never", "free"}


def _norm_key(key):
    return "".join(ch for ch in str(key).casefold() if ch.isalnum())


def _has_fixture_token(text):
    tokens = [token for token in str(text or "").casefold().replace("-", "_").split("_") if token]
    for token in tokens:
        if any(part in token for part in _FIXTURE_TOKENS):
            # Ignore explicit negations like non_fixture / fixture_free.
            continue
        if any(part in token for part in _FIXTURE_TOKENS):
            return True
    # Tokenizer above is intentionally conservative; do a simple negative-aware scan.
    lowered = str(text or "").casefold()
    for token in _FIXTURE_TOKENS:
        start = 0
        while True:
            index = lowered.find(token, start)
            if index < 0:
                break
            prefix = lowered[max(0, index - 8):index]
            if any(neg in prefix.replace("-", "_").split("_") for neg in _NEGATIONS):
                start = index + len(token)
                continue
            if prefix.endswith(("non", "not")):
                start = index + len(token)
                continue
            return True
    return False


def _positive_marker_value(key, value):
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        text = value.strip().casefold()
        if text in {"", "false", "0", "no", "none", "null", "nil", "n/a", "na", "off",
                    "disabled", "not_applicable", "not-applicable"}:
            return False
        return True
    return bool(value)


def _local_scan(document):
    markers = []
    marker_names = []
    marker_categories = []
    real_claims = []
    source_identities = {}
    source_versions = {}
    manifest_identities = []
    provenance_present = False

    def add_marker(path, key, category):
        name = _nonempty_str(key) or "marker"
        entry = {"path": path, "key": key, "category": category}
        markers.append(entry)
        if name not in marker_names:
            marker_names.append(name)
        if category not in marker_categories:
            marker_categories.append(category)

    def walk(value, path="root", depth=0, seen=None):
        nonlocal provenance_present
        if depth > 14:
            return
        if seen is None:
            seen = set()
        if isinstance(value, dict):
            obj_id = id(value)
            if obj_id in seen:
                return
            seen.add(obj_id)
            for key, item in value.items():
                nkey = _norm_key(key)
                child_path = f"{path}.{key}"
                if nkey in _NESTED_KEYS:
                    if nkey in {"provenance", "inputprovenance", "revisionprovenance",
                                "sourceprovenance", "evidenceprovenance"}:
                        provenance_present = True
                    if nkey == "sourceversions" and isinstance(item, dict):
                        for skey, svalue in item.items():
                            if isinstance(svalue, (str, int, float, bool)):
                                source_versions[str(skey)] = svalue
                    if nkey in {"manifest", "manifests", "fitmanifest",
                                "fitledger", "ledger", "backingmanifest"} and isinstance(
                                    item, (dict, list)):
                        manifest_identities.append({
                            "path": child_path,
                            "sha256": digest(item),
                        })
                    walk(item, child_path, depth + 1, seen)
                    continue
                if nkey in _DATA_KEYS:
                    continue
                if nkey in _MARKER_TRUE_KEYS or "synthetic" in nkey or (
                        "fixture" in nkey and nkey not in {"fixtures"}):
                    if _positive_marker_value(key, item):
                        category = (
                            "contract_fixture" if "contract" in nkey else
                            "diagnostic_fixture" if "diagnostic" in nkey else
                            "synthetic_fixture")
                        add_marker(child_path, str(key), category)
                    elif nkey in {"realevidence", "isrealevidence"} and item is False:
                        add_marker(child_path, str(key), "synthetic_fixture")
                    continue
                if nkey == "evidencedkind" or nkey.endswith("evidencedkind"):
                    continue
                if nkey == "evidencekind":
                    text = str(item or "").strip().casefold()
                    if text and text not in {"real", "observed_real", "genuine_real",
                                             "unspecified", "unverified_real_claim"}:
                        if "contract" in text:
                            cat = "contract_fixture"
                        elif "diagnostic" in text or "fixture" in text or "synthetic" in text:
                            cat = "diagnostic_fixture"
                        else:
                            cat = "synthetic_fixture"
                        add_marker(child_path, str(key), cat)
                    elif text in {"real", "observed_real", "genuine_real"}:
                        real_claims.append({"path": child_path, "key": str(key)})
                    continue
                if nkey in _REAL_CLAIM_KEYS:
                    if item is True:
                        real_claims.append({"path": child_path, "key": str(key)})
                    elif item is False and nkey in {"realevidence", "isrealevidence"}:
                        add_marker(child_path, str(key), "synthetic_fixture")
                    continue
                if nkey in _IDENTITY_TEXT_KEYS and isinstance(item, str):
                    source_identities[child_path] = item
                    if _has_fixture_token(item):
                        add_marker(child_path, str(key), "synthetic_fixture")
                    continue
                if isinstance(item, dict):
                    walk(item, child_path, depth + 1, seen)
                elif isinstance(item, list):
                    for idx, member in enumerate(item[:2000]):
                        if isinstance(member, (dict, list)):
                            walk(member, f"{child_path}[{idx}]", depth + 1, seen)
        elif isinstance(value, list):
            for idx, member in enumerate(value[:2000]):
                if isinstance(member, (dict, list)):
                    walk(member, f"{path}[{idx}]", depth + 1, seen)

    walk(document)
    return {
        "markers": markers,
        "markerNames": marker_names,
        "markerCategories": marker_categories,
        "realClaims": real_claims,
        "sourceIdentities": source_identities,
        "sourceVersions": source_versions,
        "manifestIdentities": manifest_identities,
        "hasProvenanceBinding": provenance_present,
    }


def _local_inspect_evidence(document, *, requested_evidence_kind=None,
                            context="lead_fit_evidence",
                            validation_mode="production",
                            source_verifier=None):
    if validation_mode not in VALIDATION_MODES:
        raise ValueError(f"unsupported validation_mode {validation_mode!r}")
    state = _local_scan(document)
    declared = None
    if isinstance(document, dict):
        declared = document.get("evidenceKind", document.get("evidence_kind"))
    requested_raw = requested_evidence_kind if requested_evidence_kind not in (None, "") else declared
    declared_text = str(declared).strip().casefold() if declared not in (None, "") else None
    requested_text = str(requested_raw).strip().casefold() if requested_raw not in (None, "") else "unspecified"
    structural_only = validation_mode == "contract_fixture"
    markers = list(state["markers"])
    marker_names = list(state["markerNames"])
    marker_categories = list(state["markerCategories"])
    real_claims = list(state["realClaims"])
    real_requested = requested_text in {"real", "observed_real", "genuine_real"} or (
        declared_text in {"real", "observed_real", "genuine_real"})
    fixture_present = bool(markers)
    contract_marker = ("contract_fixture" in marker_categories
                       or validation_mode == "contract_fixture"
                       or (declared_text and "contract" in declared_text)
                       or (requested_text and "contract" in requested_text))
    diagnostic_marker = "diagnostic_fixture" in marker_categories or (
        declared_text and ("diagnostic" in declared_text or "fixture" in declared_text))
    conflicting = bool(fixture_present and (real_claims or real_requested))
    blocker_codes = []
    blockers = []
    if fixture_present and conflicting:
        blocker_codes.append("synthetic_real_evidence_conflict")
        blockers.append({"code": "synthetic_real_evidence_conflict",
                         "detail": "fixture marker conflicts with real evidence claim"})
    elif fixture_present:
        blocker_codes.append("explicit_fixture_or_diagnostic_marker")
        blockers.append({"code": "explicit_fixture_or_diagnostic_marker",
                         "detail": "explicit fixture/diagnostic marker present"})
    if structural_only:
        blocker_codes.append("structural_fixture_validation_only")
        blockers.append({"code": "structural_fixture_validation_only",
                         "detail": "contract_fixture validation is structural only"})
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
    verifier_result = {"verified": False, "reason": "no source verifier supplied",
                       "errors": ["independently_verified_source_identity_required"]}
    if callable(source_verifier):
        try:
            raw = source_verifier(binding)
            if isinstance(raw, dict):
                verifier_result = raw
            elif isinstance(raw, bool):
                verifier_result = {"verified": raw}
        except Exception as error:  # noqa: BLE001 - verifier failures are blockers
            verifier_result = {
                "verified": False,
                "reason": f"source verifier error: {type(error).__name__}: {error}",
                "errors": ["source_identity_verifier_error"],
            }
    verifier_verified = bool(verifier_result.get("verified"))
    verifier_for_authority = verifier_verified and not fixture_present
    if verifier_verified and fixture_present:
        blocker_codes.append("fixture_markers_override_source_verifier")
        blockers.append({"code": "fixture_markers_override_source_verifier",
                         "detail": "fixture markers override a positive verifier"})
    if real_requested and not structural_only and not verifier_for_authority:
        errors = verifier_result.get("errors") or ["independently_verified_source_identity_required"]
        code = errors[0]
        if code not in blocker_codes:
            blocker_codes.append(code)
        blockers.append({"code": code, "detail": verifier_result.get("reason") or
                         "independent frozen source identity verification required"})
    provenance_present = bool(
        state["hasProvenanceBinding"] or state["manifestIdentities"]
        or state["sourceVersions"])
    if real_requested and not structural_only and not provenance_present:
        blocker_codes.append("missing_real_provenance_binding")
        blockers.append({"code": "missing_real_provenance_binding",
                         "detail": "real evidence requires source/manifest provenance"})
    if fixture_present:
        if contract_marker:
            effective_kind = "contract_fixture"
        elif diagnostic_marker:
            effective_kind = "diagnostic_fixture"
        else:
            effective_kind = "synthetic_fixture"
    elif structural_only:
        effective_kind = "contract_fixture"
    elif real_requested:
        effective_kind = "real" if verifier_for_authority else "unverified_real_claim"
    else:
        effective_kind = "unspecified"
    fixture_like = fixture_present or structural_only or effective_kind in {
        "contract_fixture", "synthetic_fixture", "diagnostic_fixture"}
    authoritative = bool(
        not fixture_like and effective_kind == "real"
        and verifier_for_authority and provenance_present
        and not blocker_codes)
    return {
        "validatorVersion": EVIDENCE_VALIDATOR_VERSION,
        "context": context,
        "evidenceKind": effective_kind,
        "declaredEvidenceKind": declared,
        "requestedEvidenceKind": requested_raw,
        "validationMode": validation_mode,
        "syntheticOnly": bool(fixture_present or structural_only or effective_kind in {
            "synthetic_fixture", "contract_fixture"}),
        "notRealEvidence": bool(fixture_like),
        "fixtureOnly": bool(fixture_present or structural_only),
        "contractFixtureOnly": bool(contract_marker),
        "diagnosticOnly": bool(fixture_like or not authoritative),
        "structuralValidationOnly": bool(structural_only),
        "authoritativeEligible": authoritative,
        "realEvidenceBound": authoritative,
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "realModeRequested": bool(real_requested),
        "markerSet": sorted(set(marker_categories)),
        "markerNames": sorted(set(marker_names)),
        "markers": markers,
        "markerCount": len(markers),
        "blockerCodes": sorted(set(blocker_codes)),
        "blockers": blockers,
        "conflict": conflicting,
        "conflictReason": "synthetic_real_evidence_conflict" if conflicting else None,
        "sourceVersions": copy.deepcopy(state["sourceVersions"]),
        "manifestIdentities": copy.deepcopy(state["manifestIdentities"]),
        "sourceIdentities": copy.deepcopy(state["sourceIdentities"]),
        "sourceVerification": {
            "verified": verifier_verified,
            "forAuthority": verifier_for_authority,
            "reason": verifier_result.get("reason"),
            "errors": list(verifier_result.get("errors") or []),
        },
    }


def inspect_evidence(document, *, requested_evidence_kind=None, context="lead_fit_evidence",
                     validation_mode="production", source_verifier=None):
    """C02-compatible disposition; delegates to ml_evidence_kind when present."""
    try:
        from . import ml_evidence_kind as mek
    except Exception:
        mek = None
    if mek is not None:
        return mek.inspect_evidence(
            document, requested_evidence_kind=requested_evidence_kind,
            context=context, validation_mode=validation_mode,
            source_verifier=source_verifier)
    return _local_inspect_evidence(
        document, requested_evidence_kind=requested_evidence_kind,
        context=context, validation_mode=validation_mode,
        source_verifier=source_verifier)


def merge_dispositions(dispositions, *, context="lead_fit_ledger"):
    dispositions = [dict(item) for item in dispositions if isinstance(item, dict)]
    try:
        from . import ml_evidence_kind as mek
    except Exception:
        mek = None
    if mek is not None and dispositions:
        try:
            return mek.merge_dispositions(dispositions, context=context)
        except Exception:
            pass
    if not dispositions:
        return _local_inspect_evidence({}, context=context)
    kinds = [item.get("evidenceKind") for item in dispositions]
    marker_names = sorted({name for item in dispositions
                           for name in item.get("markerNames") or []})
    blocker_codes = sorted({code for item in dispositions
                            for code in item.get("blockerCodes") or []})
    blockers = [blocker for item in dispositions
                for blocker in item.get("blockers") or []]
    any_fixture = any(
        item.get("syntheticOnly") or item.get("fixtureOnly")
        or item.get("contractFixtureOnly") or item.get("diagnosticOnly")
        and item.get("evidenceKind") in {"synthetic_fixture", "diagnostic_fixture",
                                         "contract_fixture"}
        for item in dispositions)
    kind = "real"
    if any(item.get("evidenceKind") == "contract_fixture" for item in dispositions):
        kind = "contract_fixture"
    elif any(item.get("evidenceKind") == "diagnostic_fixture" for item in dispositions):
        kind = "diagnostic_fixture"
    elif any(item.get("evidenceKind") == "synthetic_fixture" for item in dispositions):
        kind = "synthetic_fixture"
    elif any(item.get("evidenceKind") == "unverified_real_claim" for item in dispositions):
        kind = "unverified_real_claim"
    elif not all(item.get("evidenceKind") == "real" for item in dispositions):
        kind = "unspecified"
    authoritative = bool(
        dispositions and all(item.get("authoritativeEligible") for item in dispositions)
        and not any_fixture and kind == "real" and not blocker_codes)
    conflict = any(item.get("conflict") for item in dispositions)
    structural_only = any(item.get("structuralValidationOnly") for item in dispositions)
    return {
        "validatorVersion": EVIDENCE_VALIDATOR_VERSION,
        "context": context,
        "evidenceKind": kind,
        "declaredEvidenceKind": dispositions[0].get("declaredEvidenceKind"),
        "requestedEvidenceKind": dispositions[0].get("requestedEvidenceKind"),
        "validationMode": ("contract_fixture" if structural_only
                           else dispositions[0].get("validationMode") or "production"),
        "syntheticOnly": bool(any_fixture or kind in {
            "synthetic_fixture", "contract_fixture", "diagnostic_fixture"}),
        "notRealEvidence": bool(any_fixture or kind != "real"),
        "fixtureOnly": bool(any(item.get("fixtureOnly") for item in dispositions)),
        "contractFixtureOnly": bool(any(item.get("contractFixtureOnly") for item in dispositions)),
        "diagnosticOnly": bool(any_fixture or kind != "real"),
        "structuralValidationOnly": structural_only,
        "authoritativeEligible": authoritative,
        "realEvidenceBound": authoritative,
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "realModeRequested": any(item.get("realModeRequested") for item in dispositions),
        "markerSet": sorted({cat for item in dispositions
                             for cat in item.get("markerSet") or []}),
        "markerNames": marker_names,
        "markers": [marker for item in dispositions for marker in item.get("markers") or []],
        "markerCount": sum(int(item.get("markerCount") or 0) for item in dispositions),
        "blockerCodes": blocker_codes,
        "blockers": blockers,
        "conflict": conflict,
        "conflictReason": "synthetic_real_evidence_conflict" if conflict else None,
        "sourceVersions": {key: value for item in dispositions
                           for key, value in (item.get("sourceVersions") or {}).items()},
        "manifestIdentities": [value for item in dispositions
                               for value in item.get("manifestIdentities") or []],
        "sourceIdentities": {key: value for item in dispositions
                             for key, value in (item.get("sourceIdentities") or {}).items()},
        "sourceVerification": {
            "verified": bool(authoritative),
            "forAuthority": bool(authoritative),
            "errors": blocker_codes,
        },
        "dispositionCount": len(dispositions),
    }


def disposition_summary(disposition):
    try:
        from . import ml_evidence_kind as mek
    except Exception:
        mek = None
    if mek is not None and hasattr(mek, "disposition_summary"):
        try:
            return mek.disposition_summary(disposition)
        except Exception:
            pass
    disposition = disposition or {}
    return {
        "validatorVersion": disposition.get("validatorVersion", EVIDENCE_VALIDATOR_VERSION),
        "evidenceKind": disposition.get("evidenceKind"),
        "declaredEvidenceKind": disposition.get("declaredEvidenceKind"),
        "requestedEvidenceKind": disposition.get("requestedEvidenceKind"),
        "validationMode": disposition.get("validationMode"),
        "syntheticOnly": bool(disposition.get("syntheticOnly")),
        "notRealEvidence": bool(disposition.get("notRealEvidence")),
        "fixtureOnly": bool(disposition.get("fixtureOnly")),
        "contractFixtureOnly": bool(disposition.get("contractFixtureOnly")),
        "diagnosticOnly": bool(disposition.get("diagnosticOnly")),
        "structuralValidationOnly": bool(disposition.get("structuralValidationOnly")),
        "authoritativeEligible": bool(disposition.get("authoritativeEligible")),
        "realEvidenceBound": bool(disposition.get("realEvidenceBound")),
        "activationAllowed": False,
        "markerNames": list(disposition.get("markerNames") or []),
        "blockerCodes": list(disposition.get("blockerCodes") or []),
        "conflict": bool(disposition.get("conflict")),
        "sourceVerification": copy.deepcopy(disposition.get("sourceVerification") or {}),
    }


# ---------------------------------------------------------------------------
# Case normalization / ledger

def _label_field(case, label, *names):
    for source in (label, case):
        if not isinstance(source, dict):
            continue
        for name in names:
            if name in source and source.get(name) is not None:
                return source.get(name)
    return None


def _extract_target_label(case):
    for key in ("targetLabel", "label", "target_label"):
        value = case.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _normalize_completion(raw, *, fit_cutoff_dt):
    if not isinstance(raw, dict):
        return None
    result = {
        "checked": bool(raw.get("checked")) if "checked" in raw else None,
        "present": bool(raw.get("present")) if "present" in raw else None,
        "verifiedFinal": bool(raw.get("verifiedFinal")) if "verifiedFinal" in raw else None,
        "blocksScoring": bool(raw.get("blocksScoring")) if "blocksScoring" in raw else None,
        "eligibleForGrading": (bool(raw.get("eligibleForGrading"))
                               if "eligibleForGrading" in raw else None),
        "blockKind": raw.get("blockKind"),
        "completionState": raw.get("completionState"),
        "reason": raw.get("reason") or raw.get("completionReason"),
        "finalKnownFrom": raw.get("finalKnownFrom"),
        "finalSource": raw.get("finalSource"),
        "finalRevision": raw.get("finalRevision"),
        "stateRevision": raw.get("stateRevision"),
        "coverageStateRevision": raw.get("coverageRevision"),
        "coverageStatus": raw.get("coverageStatus"),
        "legacy": bool(raw.get("legacy")) if "legacy" in raw else None,
        "legacyAbsent": bool(raw.get("legacyAbsent")) if "legacyAbsent" in raw else None,
        "failedRefetchFallback": raw.get("failedRefetchFallback"),
        "playerCoverage": copy.deepcopy(raw.get("playerCoverage")),
    }
    eligible = result["eligibleForGrading"]
    if eligible is None:
        if (result.get("checked") is not None or result.get("present") is not None
                or result.get("verifiedFinal") is not None):
            eligible = bool(
                result.get("checked") is not False
                and result.get("present") is not False
                and result.get("verifiedFinal") is True
                and result.get("blocksScoring") is not True)
        elif result["blocksScoring"] is not None:
            eligible = not result["blocksScoring"]
        elif result["completionState"]:
            eligible = result["completionState"] in {
                "complete", "complete_failed_refetch_fallback", "complete_legacy",
                "absent_legacy"}
        else:
            eligible = None
    result["eligibleForGrading"] = eligible
    if result["blocksScoring"] is None:
        result["blocksScoring"] = eligible is False
    if result["completionState"] is None and (
            result["checked"] is not None or result["present"] is not None):
        if not result["checked"] or not result["present"]:
            result["completionState"] = "pending_completion"
        elif result["blocksScoring"]:
            result["completionState"] = "pending_completion"
        elif result["verifiedFinal"]:
            result["completionState"] = "complete"
        else:
            result["completionState"] = "unverified"
    if result["reason"] is None and (result["blocksScoring"] or eligible is False):
        result["reason"] = "verified_completion_not_yet_observed"
    result["finalKnownFrom"] = _iso_utc(result["finalKnownFrom"], "finalKnownFrom") \
        if result["finalKnownFrom"] else None
    return result


def _derive_score_policy(case, label, supplied_weights_arg):
    weights = _label_field(case, label, "scoringWeights", "weights", "scorePolicyWeights")
    if isinstance(weights, dict) and "weights" in weights and not any(
            isinstance(v, (int, float)) and not isinstance(v, bool)
            for v in weights.values()):
        weights = weights.get("weights")
    if weights is None and isinstance(case.get("scorePolicy"), dict):
        weights = case["scorePolicy"].get("weights")
        if weights is None:
            weights = case["scorePolicy"]
    if not isinstance(weights, dict):
        weights = None
    policy = {
        "scoringVersion": None,
        "scoringWeights": copy.deepcopy(weights),
        "scoringWeightsHash": scoring_weights_hash(weights) if weights is not None else None,
        "requiredInputs": [],
        "disciplineRequired": False,
        "valid": False,
        "errors": [],
    }
    if weights is not None:
        config = result_evidence.scoring_config_evidence(weights)
        policy.update({
            "scoringVersion": config.get("scoringVersion"),
            "scoringWeightsHash": scoring_weights_hash(weights),
            "requiredInputs": list(config.get("requiredInputs") or []),
            "disciplineRequired": bool(config.get("disciplineRequired")),
            "disciplineWeights": copy.deepcopy(config.get("disciplineWeights") or {}),
            "valid": bool(config.get("valid")),
            "errors": list(config.get("errors") or []),
            "unsupportedNonzeroRules": list(config.get("unsupportedNonzeroRules") or []),
        })
    if supplied_weights_arg is not None:
        expected_hash = scoring_weights_hash(supplied_weights_arg)
        if policy["scoringWeightsHash"] is None:
            config = result_evidence.scoring_config_evidence(supplied_weights_arg)
            policy.update({
                "scoringWeights": copy.deepcopy(supplied_weights_arg),
                "scoringWeightsHash": expected_hash,
                "scoringVersion": config.get("scoringVersion"),
                "requiredInputs": list(config.get("requiredInputs") or []),
                "disciplineRequired": bool(config.get("disciplineRequired")),
                "disciplineWeights": copy.deepcopy(config.get("disciplineWeights") or {}),
                "valid": bool(config.get("valid")),
                "errors": list(config.get("errors") or []),
            })
        elif policy["scoringWeightsHash"] != expected_hash:
            policy["valid"] = False
            policy["errors"] = list(policy["errors"]) + ["scoring_weights_mismatch"]
    return policy


def _extract_draws(case, label):
    draws = None
    source = None
    if case.get("draws") is not None:
        draws = case.get("draws")
        source = "draws"
    elif case.get("_draws") is not None:
        draws = case.get("_draws")
        source = "scoreDraws"
    else:
        distribution = case.get("distribution")
        if isinstance(distribution, dict):
            if distribution.get("draws") is not None:
                draws = distribution.get("draws")
                source = "distribution.draws"
            elif isinstance(distribution.get("evidence"), dict):
                draws = _histogram_draws(distribution.get("evidence"))
                source = "histogram"
            elif distribution.get("scores") is not None:
                draws = _histogram_draws(distribution)
                source = "histogram"
        if draws is None and label.get("draws") is not None:
            draws = label.get("draws")
            source = "label.draws"
    return draws, source


def _extract_timing_evidence(case, label):
    nested = None
    for key in ("timingEvidence", "gradingTiming", "timing"):
        value = case.get(key)
        if isinstance(value, dict):
            if key == "gradingTiming" and isinstance(value.get("grading"), dict):
                nested = value["grading"]
            else:
                nested = value
            break
    source = nested or {}
    def pick(*names):
        for container in (source, label, case):
            if not isinstance(container, dict):
                continue
            for name in names:
                if name in container and container.get(name) is not None:
                    return container.get(name)
        return None
    return {
        "nested": nested,
        "timingStatus": pick("timingStatus", "issueTimingStatus"),
        "timingVerified": pick("timingVerified"),
        "tipoffSource": pick("tipoffSource"),
        "scheduleRevisionId": pick("scheduleRevisionId", "revisionId"),
        "scheduleRevisionSource": pick("scheduleRevisionSource", "revisionSource"),
        "scheduleRevisionKnownFrom": pick(
            "scheduleRevisionKnownFrom", "revisionKnownFrom",
            "timingEvidenceKnownFrom"),
        "tipoff": pick("tipoff", "effectiveTipoff"),
        "verifiedTipoff": pick("verifiedTipoff", "verifiedActualTipoff"),
        "issuedAt": pick("issuedAt"),
        "proofHash": pick("timingProofHash", "proofHash"),
    }


def _entry_reason_add(entry, reason, legacy_counts=None, legacy_key=None):
    if reason and reason not in entry["reasons"]:
        entry["reasons"].append(reason)
    if legacy_key and legacy_counts is not None:
        legacy_counts[legacy_key] = legacy_counts.get(legacy_key, 0) + 1


def _flatten_c10a_case(case):
    """Return a normalized case view with C10a label fields available."""
    view = dict(case)
    label = _extract_target_label(case)
    if label:
        for key, value in label.items():
            if key not in view or view.get(key) is None:
                view[key] = value
        view["targetLabel"] = label
    if "provenance" in view and isinstance(view.get("provenance"), dict):
        for key, value in view["provenance"].items():
            if key not in view or view.get(key) is None:
                view[key] = value
    return view


def classify_case(raw_case, *, index=0, model_version, scoring_version,
                  fit_cutoff, available_at, scoring_weights=None, league=None,
                  diagnostic_mode=False, validation_mode="production",
                  source_verifier=None, requested_evidence_kind=None):
    """Build one canonical ledger entry for a raw/legacy/C10a case.

    The returned entry is always JSON-safe except for private ``_draws`` used
    internally by evaluation.  Eligibility flags distinguish structural
    schema validity, legacy diagnostic arithmetic, and authoritative real
    evidence (which additionally requires a C02 authoritative disposition).
    """
    original = raw_case if isinstance(raw_case, dict) else {}
    case = _flatten_c10a_case(original)
    label = _extract_target_label(case)
    legacy_counts = {}
    reasons = []
    production_blockers = []
    hard_exclude = False
    diagnostic_exclude = False
    production_only_gap = False

    def add(reason, *, legacy_key=None, hard=False, diag=False, prod_gap=False):
        nonlocal hard_exclude, diagnostic_exclude, production_only_gap
        if reason not in reasons:
            reasons.append(reason)
        if legacy_key:
            legacy_counts[legacy_key] = legacy_counts.get(legacy_key, 0) + 1
        if hard:
            hard_exclude = True
        if diag:
            diagnostic_exclude = True
        if prod_gap:
            production_only_gap = True
            if reason not in production_blockers:
                production_blockers.append(reason)

    # C02 disposition per row
    disposition = inspect_evidence(
        case, requested_evidence_kind=requested_evidence_kind,
        context=f"lead_fit_case[{index}]", validation_mode=validation_mode,
        source_verifier=source_verifier)
    if disposition.get("conflict"):
        add("syntheticRealEvidenceConflict", hard=True)
    for code in ("explicit_fixture_or_diagnostic_marker",
                 "structural_fixture_validation_only",
                 "independently_verified_source_identity_required",
                 "missing_real_provenance_binding",
                 "synthetic_real_evidence_conflict"):
        if code in (disposition.get("blockerCodes") or []):
            reason = {
                "explicit_fixture_or_diagnostic_marker": "fixtureOrDiagnosticMarker",
                "structural_fixture_validation_only": "structuralFixtureValidationOnly",
                "independently_verified_source_identity_required":
                    "independentlyVerifiedSourceIdentityRequired",
                "missing_real_provenance_binding": "missingRealProvenanceBinding",
                "synthetic_real_evidence_conflict": "syntheticRealEvidenceConflict",
            }.get(code)
            if reason:
                add(reason, prod_gap=True)
                if reason not in production_blockers:
                    production_blockers.append(reason)

    # Identity/date fields
    player = _nonempty_str(_label_field(case, label, "playerId", "player"))
    game = _nonempty_str(_label_field(case, label, "gameId", "game"))
    row_league = _nonempty_str(_label_field(
        case, label, "league", "leagueId")) or _nonempty_str(league)
    roster = _nonempty_str(_label_field(case, label, "roster", "rosterId"))
    target_date_text = _nonempty_str(_label_field(
        case, label, "targetDate", "date", "outcomeDate"))
    if not player:
        add("missingPlayer", hard=True)
    if not game:
        add("missingGame", hard=True)
    if not row_league:
        add("missingLeague", prod_gap=True)
    # Contradictory alias pairs within the supplied case are never resolved by
    # silently preferring one spelling.
    for first, second, expected in (
            ("player", "playerId", player), ("game", "gameId", game),
            ("league", "leagueId", row_league),
            ("roster", "rosterId", roster)):
        values = {
            _nonempty_str(case.get(first)), _nonempty_str(case.get(second)),
        } - {None}
        if len(values) > 1:
            add("identityMismatch", hard=True)
        if values and expected and any(value != expected for value in values):
            add("identityMismatch", hard=True)
    label_model = _nonempty_str(label.get("modelVersion"))
    label_scoring = _nonempty_str(label.get("scoringVersion"))
    if label_model and _nonempty_str(case.get("modelVersion")) \
            and label_model != _nonempty_str(case.get("modelVersion")):
        add("modelVersionMismatch", hard=True)
    if label_scoring and _nonempty_str(case.get("scoringVersion")) \
            and label_scoring != _nonempty_str(case.get("scoringVersion")):
        add("scoringVersionMismatch", hard=True)
    if not target_date_text:
        add("missingOutcomeDate", legacy_key="missingOutcomeDate", hard=True)
    case_model = _nonempty_str(_label_field(case, label, "modelVersion"))
    case_scoring = _nonempty_str(_label_field(case, label, "scoringVersion"))
    if not case_model:
        add("missingModelVersion", prod_gap=True)
    elif model_version is not None and case_model != str(model_version):
        add("modelVersionMismatch", hard=True)
    if not case_scoring:
        add("missingScoringVersion", prod_gap=True)
    elif scoring_version is not None and case_scoring != str(scoring_version):
        add("scoringVersionMismatch", hard=True)
    if league is not None and row_league and str(row_league) != str(league):
        add("identityMismatch", hard=True)

    target_day = None
    if target_date_text:
        try:
            if len(target_date_text) == 10:
                target_day = date.fromisoformat(target_date_text)
            else:
                parsed_day = parse_timestamp(target_date_text, "targetDate")
                target_day = parsed_day.date()
        except ValueError:
            add("missingOutcomeDate", legacy_key="missingOutcomeDate", hard=True)
            target_day = None
        if target_day is not None and target_day > fit_cutoff["_dt"].date():
            add("afterFitCutoff", legacy_key="afterFitCutoff", hard=True)
        if target_day is not None and target_day > date.fromisoformat(fit_cutoff["date"]):
            # Same condition for timestamp cutoffs; ensure legacy counter once.
            if "afterFitCutoff" not in reasons:
                add("afterFitCutoff", legacy_key="afterFitCutoff", hard=True)
        # Contradictory outcome date fields.
        other_dates = set()
        for field in ("date", "outcomeDate", "targetDate"):
            value = _nonempty_str(case.get(field))
            if value:
                other_dates.add(value[:10])
        if len(other_dates) > 1:
            add("dateMismatch", hard=True)

    # Forecast basis / distribution
    basis = _nonempty_str(_label_field(case, label, "forecastBasis"))
    if basis == "official_status_zero":
        add("officialStatusZero", legacy_key="officialStatusZero", hard=True)
    elif basis == "unavailable":
        add("unavailableForecast", legacy_key="unavailableForecast", hard=True)
    elif basis not in (None, "assumes_playing"):
        add("unavailableForecast", legacy_key="unavailableForecast", hard=True)
    elif basis is None:
        add("invalidForecastBasis", prod_gap=True)

    draws_raw, draws_source = _extract_draws(case, label)
    draws = _extract_draws_list(draws_raw) if draws_raw is not None else None
    draws_expired = bool(_label_field(case, label, "drawsExpired"))
    distribution = case.get("distribution") if isinstance(case.get("distribution"), dict) else {}
    if distribution.get("drawsExpired") or distribution.get("expired"):
        draws_expired = True
    if draws_expired:
        add("expiredDraws", legacy_key="expiredOrEmptyDraws", hard=True)
        add("expiredOrEmptyDraws", hard=True)
    elif draws_raw is not None and draws is None:
        if isinstance(draws_raw, (list, tuple, np.ndarray)) and len(draws_raw) == 0:
            add("expiredOrEmptyDraws", legacy_key="expiredOrEmptyDraws", hard=True)
        else:
            add("invalidDistribution", hard=True)
    elif draws is not None and not draws:
        add("expiredOrEmptyDraws", legacy_key="expiredOrEmptyDraws", hard=True)

    computed_distribution_hash = distribution_hash(draws) if draws is not None else None
    supplied_dist_hashes = []
    for field in ("distributionHash", "drawsHash", "scoreDrawsHash"):
        value = _nonempty_str(_label_field(case, label, field))
        if value:
            supplied_dist_hashes.append(value)
    supplied_dist_hash = None
    if supplied_dist_hashes:
        if len(set(supplied_dist_hashes)) > 1:
            add("distributionHashMismatch", hard=True)
        supplied_dist_hash = supplied_dist_hashes[0]
        if computed_distribution_hash is not None and supplied_dist_hash != computed_distribution_hash:
            add("distributionHashMismatch", hard=True)
    if computed_distribution_hash is None and supplied_dist_hash is None:
        add("missingDistribution", prod_gap=True)
        if draws_raw is None and _label_field(case, label, "pit") is None:
            add("expiredOrEmptyDraws", legacy_key="expiredOrEmptyDraws", hard=True)
    elif computed_distribution_hash is not None and supplied_dist_hash is None:
        add("missingDistributionHash", prod_gap=True)
    if draws is None and computed_distribution_hash is None and basis not in (
            "official_status_zero", "unavailable"):
        # Missing draws are a production blocker; legacy pit-only arithmetic is
        # retained explicitly in diagnostic mode.
        add("missingDistribution", prod_gap=True)

    # Timing/lead recomputation
    issued_values = []
    for field in ("issuedAt", "predictionOrigin", "origin"):
        value = case.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        try:
            issued_values.append(parse_timestamp(value, field))
        except ValueError:
            add("invalidTimestamp", legacy_key="invalidTimestamp", hard=True)
    issued_dt = None
    if issued_values:
        issued_dt = issued_values[0]
        if any(item != issued_dt for item in issued_values[1:]):
            add("contradictoryIssuedAt", hard=True)
    if issued_dt is None and not issues_had_invalid_timestamp(reasons):
        # Missing issue origin is a timing/lead defect.
        add("missingTimestamp", legacy_key="invalidLead", hard=True)
    if issued_dt is not None and issued_dt > fit_cutoff["_dt"]:
        add("forecastKnownAfterFitCutoff", hard=True)

    timing = _extract_timing_evidence(case, label)
    nested_tipoff_raw = (timing.get("nested") or {}).get("tipoff") if isinstance(
        timing.get("nested"), dict) else None
    flat_tipoff_raw = _label_field(case, label, "tipoff", "savedTipoff")
    if nested_tipoff_raw and flat_tipoff_raw:
        try:
            if (parse_timestamp(nested_tipoff_raw, "tipoff")
                    != parse_timestamp(flat_tipoff_raw, "tipoff")):
                add("contradictoryTiming", hard=True)
        except ValueError:
            pass
    tipoff_raw = timing["tipoff"] or flat_tipoff_raw
    tipoff_dt = None
    tipoff_parse_invalid = False
    if tipoff_raw:
        try:
            tipoff_dt = parse_timestamp(tipoff_raw, "tipoff")
        except ValueError:
            add("invalidTimestamp", legacy_key="invalidTimestamp", hard=True)
            tipoff_parse_invalid = True
    verified_tipoff = None
    if timing["verifiedTipoff"]:
        try:
            verified_tipoff = parse_timestamp(timing["verifiedTipoff"], "verifiedTipoff")
        except ValueError:
            add("invalidTimestamp", legacy_key="invalidTimestamp", hard=True)
    proof_known = None
    has_proof = False
    if timing["scheduleRevisionId"] and timing["scheduleRevisionSource"] \
            and timing["scheduleRevisionKnownFrom"] is not None:
        try:
            proof_known = parse_timestamp(timing["scheduleRevisionKnownFrom"],
                                          "scheduleRevisionKnownFrom")
        except ValueError:
            add("invalidTimestamp", legacy_key="invalidTimestamp", hard=True)
        has_proof = bool(
            proof_known is not None
            and timing["tipoffSource"] in {"verified_actual_start",
                                           "scheduled_time_fallback"})
    supplied_status = _nonempty_str(timing["timingStatus"])
    timing_status = None
    timing_authority = "missing"
    timing_verified_flag = False
    if has_proof:
        if proof_known > fit_cutoff["_dt"]:
            add("timingKnownAfterFitCutoff", prod_gap=True)
        if timing["tipoffSource"] == "verified_actual_start":
            if timing["timingVerified"] is False:
                add("contradictoryTiming", hard=True)
            timing_status = "verified_actual"
            timing_verified_flag = True
            timing_authority = "verified_schedule_revision"
            if verified_tipoff is not None:
                tipoff_dt = tipoff_dt or verified_tipoff
                if tipoff_dt != verified_tipoff:
                    add("contradictoryTiming", hard=True)
                tipoff_dt = verified_tipoff
        else:
            if timing["timingVerified"] is True:
                add("contradictoryTiming", hard=True)
            timing_status = "scheduled_fallback"
            timing_verified_flag = False
            timing_authority = "scheduled_fallback_schedule_revision"
        if supplied_status and supplied_status != timing_status:
            add("contradictoryTiming", hard=True)
    else:
        if supplied_status in {"unknown", "unresolved"} or not supplied_status:
            add("missingTipoff", legacy_key="missingTipoff", hard=True)
            add("unverifiedOrUnknownTiming", legacy_key="unverifiedOrUnknownTiming", hard=True)
            timing_status = supplied_status or "unknown"
        elif supplied_status in {"verified_actual", "scheduled_fallback"}:
            # Never treat a supplied status as verified proof.  Legacy
            # diagnostic arithmetic may retain the label explicitly.
            add("timingAuthorityMissing", prod_gap=True)
            timing_status = supplied_status
            timing_verified_flag = False
            timing_authority = "legacy_supplied_diagnostic"
        else:
            add("unverifiedOrUnknownTiming", legacy_key="unverifiedOrUnknownTiming",
                hard=True)
            timing_status = supplied_status
    if tipoff_dt is None and not tipoff_parse_invalid:
        if "missingTipoff" not in reasons:
            add("missingTipoff", legacy_key="missingTipoff", hard=True)
        add("unverifiedOrUnknownTiming", legacy_key="unverifiedOrUnknownTiming", hard=True)

    lead_hours_supplied = _label_field(case, label, "leadHours")
    bucket_supplied = _nonempty_str(_label_field(
        case, label, "bucket", "leadBucket"))
    supplied_lead_number = _safe_float(lead_hours_supplied)
    if lead_hours_supplied is not None and supplied_lead_number is None:
        add("invalidLead", legacy_key="invalidLead", hard=True)
    computed_lead = None
    computed_bucket = None
    if issued_dt is not None and tipoff_dt is not None:
        computed_lead = (tipoff_dt - issued_dt).total_seconds() / 3600.0
        if computed_lead <= 0 or not math.isfinite(computed_lead):
            add("leadNotPositive", legacy_key="invalidLead", hard=True)
            add("invalidLead", hard=True)
            if (supplied_lead_number is not None
                    and abs(supplied_lead_number - computed_lead) > 1e-6):
                add("leadHoursMismatch", hard=True)
            computed_bucket = None
        else:
            computed_bucket = _bucket_for_hours(computed_lead)
            if supplied_lead_number is not None:
                if supplied_lead_number <= 0:
                    add("invalidLead", legacy_key="invalidLead", hard=True)
                elif abs(supplied_lead_number - computed_lead) > 1e-6:
                    add("leadHoursMismatch", legacy_key="invalidLead", hard=True)
                    add("invalidLead", hard=True)
            if bucket_supplied is not None:
                if bucket_supplied != computed_bucket:
                    add("bucketMismatch", legacy_key="invalidLead", hard=True)
                    add("invalidLead", hard=True)
    elif issued_dt is None or tipoff_dt is None:
        # Missing timestamps: supplied non-positive lead still counts as invalid
        # lead; malformed timestamp rows are not double-counted as invalidLead.
        if ("invalidTimestamp" not in reasons and issued_dt is None
                and tipoff_dt is None and supplied_lead_number is not None
                and supplied_lead_number <= 0):
            add("invalidLead", legacy_key="invalidLead", hard=True)
    if computed_bucket is not None and bucket_supplied is not None \
            and bucket_supplied != computed_bucket and "bucketMismatch" not in reasons:
        add("bucketMismatch", legacy_key="invalidLead", hard=True)
    lead_used = computed_lead if computed_lead is not None and computed_lead > 0 else None
    bucket_used = computed_bucket if computed_bucket is not None else (
        None if bucket_supplied not in BUCKET_KEYS else None)

    # Outcome date availability / identity
    availability_values = []
    availability_date_only = False
    invalid_availability = False
    for field in ("outcomeKnownAt", "knownAt", "labelAvailableAt",
                  "outcomeAvailableAt", "gradeAvailableAt",
                  "labelRevisionAvailableAt"):
        value = _label_field(case, label, field)
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        try:
            parsed = parse_availability(value, field)
        except ValueError:
            add("invalidOutcomeTimestamp", legacy_key="invalidOutcomeTimestamp",
                hard=True)
            invalid_availability = True
            continue
        if parsed is not None:
            availability_values.append(parsed)
            availability_date_only = availability_date_only or parsed["dateOnly"]
    outcome_availability = None
    if availability_values:
        outcome_availability = availability_values[0]
        first_boundary = outcome_availability["_dt"]
        if any(item["_dt"] != first_boundary for item in availability_values[1:]):
            add("contradictoryOutcomeAvailability", hard=True)
        if outcome_availability["_dt"] > fit_cutoff["_dt"]:
            add("knownAfterFitCutoff", hard=True)
            add("knownAfterAvailability", legacy_key="knownAfterAvailability", hard=True)
    elif not invalid_availability:
        add("missingOutcomeAvailability", prod_gap=True)

    # C10a fit cutoff compatibility
    case_cutoff_raw = _label_field(
        case, label, "fitInformationCutoff", "caseFitInformationCutoff")
    if case_cutoff_raw is not None:
        try:
            case_cutoff = normalize_cutoff(case_cutoff_raw, "caseFitInformationCutoff")
        except ValueError:
            add("invalidTimestamp", legacy_key="invalidTimestamp", hard=True)
            case_cutoff = None
        if case_cutoff is not None:
            if case_cutoff["_dt"] > fit_cutoff["_dt"]:
                add("caseCutoffAfterFitCutoff", hard=True)
            if _label_field(case, label, "fitInformationCutoffAuthoritative") is False:
                add("caseCutoffNotAuthoritative", prod_gap=True)

    # Completion evidence
    completion_raw = _label_field(case, label, "completionCheck", "completion")
    completion = _normalize_completion(completion_raw, fit_cutoff_dt=fit_cutoff["_dt"])
    completion_eligible = None
    if completion is not None:
        completion_eligible = bool(completion.get("eligibleForGrading"))
        if completion.get("blocksScoring") or not completion_eligible:
            reason = completion.get("reason") or "completion_blocked"
            if str(reason) in {"verified_final_incomplete",
                               "verified_final_missing_player_status",
                               "verified_final_not_complete"}:
                add("partialFinal", hard=True)
            add("completionBlocked", hard=True)
            add("pendingFinal", hard=True)
        if completion.get("eligibleForGrading") is None:
            add("missingCompletionEvidence", prod_gap=True)
        if completion.get("finalKnownFrom"):
            try:
                completion_known = parse_timestamp(
                    completion["finalKnownFrom"], "finalKnownFrom")
            except ValueError:
                add("invalidOutcomeTimestamp", legacy_key="invalidOutcomeTimestamp",
                    hard=True)
            else:
                if completion_known > fit_cutoff["_dt"]:
                    add("completionKnownAfterCutoff", hard=True)
                    add("pendingFinal", hard=True)
    else:
        add("missingCompletionEvidence", prod_gap=True)

    # Score policy
    policy = _derive_score_policy(case, label, scoring_weights)
    if policy["scoringWeights"] is None:
        add("missingScoringPolicy", prod_gap=True)
    elif not policy["valid"]:
        add("invalidScoringPolicy", hard=True)
    if policy["scoringWeights"] is not None and policy["scoringVersion"]:
        if case_scoring and case_scoring != policy["scoringVersion"]:
            add("scoringPolicyMismatch", hard=True)
    if scoring_weights is not None and policy["scoringWeights"] is not None \
            and policy["scoringWeightsHash"] != scoring_weights_hash(scoring_weights):
        add("scoringPolicyMismatch", hard=True)

    # Outcome label/classification fields
    label_status = _nonempty_str(_label_field(case, label, "labelStatus"))
    label_eligibility = _nonempty_str(_label_field(
        case, label, "labelEligibility"))
    label_authoritative = _label_field(case, label, "authoritative")
    label_provisional = bool(_label_field(case, label, "provisional"))
    label_pending = bool(_label_field(case, label, "pending"))
    label_excluded_dnp = bool(_label_field(case, label, "excludedNonappearance"))
    label_diagnostic = bool(_label_field(case, label, "diagnosticOnly"))
    result_state = _nonempty_str(_label_field(case, label, "resultState"))
    grade_availability = _nonempty_str(_label_field(
        case, label, "gradeAvailability"))
    scoring_evidence_status = _nonempty_str(_label_field(
        case, label, "scoringEvidenceStatus", "scoringStatus"))
    discipline_required = bool(policy.get("disciplineRequired"))
    discipline_verified = _label_field(case, label, "disciplineVerified")
    if policy.get("disciplineRequired") and discipline_verified is None:
        # Re-check explicit field if available.
        discipline_verified = case.get("disciplineVerified")
    missing_inputs = list(_label_field(case, label, "missingInputs") or [])
    invalid_inputs = list(_label_field(case, label, "invalidInputs") or [])
    if result_state == "verified_dnp" or label_excluded_dnp or label_status == "excluded_nonappearance":
        add("nonAppearanceDnp", hard=True, diag=True)
        outcome_state = "dnp"
    elif result_state == "corrupt_contradictory" or label_status == "unavailable" \
            and label_eligibility in {"unavailable_corrupt_contradictory",
                                      "unavailable_corrupt"}:
        add("corruptOutcome", hard=True, diag=True)
        outcome_state = "unavailable"
    elif result_state in {"unknown_incomplete", "missing_final"} \
            or label_status == "pending" or label_pending:
        reason = _nonempty_str(_label_field(case, label, "scoringReason", "reason"))
        if missing_inputs or invalid_inputs or "incomplete" in (reason or "").lower() \
                or label_eligibility == "pending_unknown_incomplete":
            add("partialFinal", hard=True, diag=True)
        else:
            add("pendingFinal", hard=True, diag=True)
        outcome_state = "pending"
    elif (result_state == "verified_played" and (
            label_status == "provisional" or label_provisional
            or scoring_evidence_status == "provisional_unverified_discipline"
            or (discipline_required and discipline_verified is not True))):
        add("unverifiedDiscipline", hard=True, diag=True)
        add("provisionalActual", hard=True, diag=True)
        outcome_state = "provisional"
    elif label_status == "legacy_diagnostic" or label_eligibility == "legacy_diagnostic":
        add("legacyDiagnosticLabel", prod_gap=True)
        outcome_state = "legacy_diagnostic"
    elif label_status == "authoritative" or label_authoritative is True:
        if label_status != "authoritative" or label_authoritative is not True:
            add("labelNotAuthoritative", prod_gap=True)
        if result_state is not None and result_state != "verified_played":
            add("partialFinal" if result_state in {"unknown_incomplete", "missing_final"}
                else "nonAppearanceDnp" if result_state == "verified_dnp"
                else "corruptOutcome", hard=True, diag=True)
        if grade_availability is not None and grade_availability != "authoritative":
            add("legacyDiagnosticLabel" if grade_availability in {
                "provisional_summary_only", "legacy_diagnostic"} else "unavailableScoringEvidence",
                prod_gap=(grade_availability == "legacy_diagnostic"), hard=(
                    grade_availability not in {"authoritative", "legacy_diagnostic"}))
        if scoring_evidence_status is not None and scoring_evidence_status not in {
                "verified_complete", "verified"}:
            add("unavailableScoringEvidence", hard=True, diag=True)
        if missing_inputs or invalid_inputs:
            add("partialFinal", hard=False, diag=True)
        if discipline_required and discipline_verified is not True:
            add("unverifiedDiscipline", hard=True, diag=True)
            add("provisionalActual", hard=True, diag=True)
        if availability_values and availability_date_only:
            add("legacyDiagnosticLabel", prod_gap=True)
            if not diagnostic_mode:
                pass
        outcome_state = "authoritative"
    elif label_status == "provisional" or label_provisional:
        add("provisionalActual", hard=True, diag=True)
        add("unverifiedDiscipline" if discipline_required else "provisionalActual",
            hard=True, diag=True)
        outcome_state = "provisional"
    elif label_status in {"pending"} or label_pending:
        add("pendingFinal", hard=False, diag=True)
        outcome_state = "pending"
    elif label_status == "excluded_nonappearance":
        add("nonAppearanceDnp", hard=True, diag=True)
        outcome_state = "dnp"
    elif label_status in {"unavailable"}:
        if missing_inputs or invalid_inputs:
            add("partialFinal", hard=True, diag=True)
        add("unavailableScoringEvidence", hard=False, diag=True)
        outcome_state = "unavailable"
    elif label_status is None:
        outcome_state = "legacy_absent"
    else:
        add("labelNotAuthoritative", prod_gap=True)
        outcome_state = "legacy_diagnostic"

    # Outcome identity fields if provided by the caller
    outcome_identity = case.get("outcomeIdentity") or case.get("outcome")
    if isinstance(outcome_identity, dict):
        for field, expected in (("game", game), ("player", player),
                                ("gameId", game), ("playerId", player)):
            value = _nonempty_str(outcome_identity.get(field))
            if value and expected and value != expected:
                add("identityMismatch", hard=True)
        outcome_day = _nonempty_str(outcome_identity.get("date"))
        if outcome_day and target_day is not None and outcome_day[:10] != target_day.isoformat():
            add("dateMismatch", hard=True)

    # Authoritative actual value selection
    authoritative_fpts = _safe_float(_label_field(
        case, label, "authoritativeFpts", "labelValue"))
    provisional_fpts = _safe_float(_label_field(case, label, "provisionalFpts"))
    computed_fpts = _safe_float(_label_field(case, label, "computedFpts"))
    explicit_actual_raw = _label_field(case, label, "actualFpts", "actual")
    explicit_actual = _safe_float(explicit_actual_raw) if explicit_actual_raw is not None else None
    if explicit_actual_raw is not None and explicit_actual is None:
        add("contradictoryActual" if outcome_state == "authoritative" else
            "missingActual", hard=True if outcome_state == "authoritative" else False)
    actual = None
    if outcome_state == "authoritative":
        actual = authoritative_fpts
        if explicit_actual is not None and actual is not None \
                and abs(explicit_actual - actual) > 1e-9:
            add("contradictoryActual", hard=True)
        if actual is None and explicit_actual is not None:
            add("unavailableScoringEvidence", hard=True)
            actual = explicit_actual
        if actual is None:
            add("missingActual", prod_gap=True)
        if label_status == "authoritative" and not availability_values:
            add("missingOutcomeAvailability", prod_gap=True)
        if outcome_availability is not None and outcome_availability["dateOnly"]:
            add("legacyDiagnosticLabel", prod_gap=True)
        if completion is not None and not completion_eligible:
            add("completionBlocked", hard=True)
    elif outcome_state in {"legacy_diagnostic", "legacy_absent"}:
        actual = authoritative_fpts if authoritative_fpts is not None else (
            computed_fpts if computed_fpts is not None else explicit_actual)
    elif outcome_state == "provisional":
        actual = provisional_fpts if provisional_fpts is not None else computed_fpts
    else:
        actual = explicit_actual

    if availability_values and outcome_availability is not None \
            and outcome_availability["_dt"] > fit_cutoff["_dt"]:
        pass  # already recorded
    if outcome_availability is None and outcome_state == "authoritative":
        add("missingOutcomeAvailability", prod_gap=True)

    # Outcome revision IDs/hashes
    outcome_revision_id = _nonempty_str(_label_field(
        case, label, "outcomeRevisionId", "labelRevisionId", "revisionId"))
    outcome_revision_hash = _nonempty_str(_label_field(
        case, label, "outcomeRevisionHash", "labelRevisionHash"))
    if outcome_state == "authoritative":
        if not outcome_revision_id:
            add("missingOutcomeRevisionId", prod_gap=True)
        if not outcome_revision_hash:
            add("missingOutcomeRevisionHash", prod_gap=True)
    if outcome_revision_hash:
        # Recompute from an explicit outcome body when supplied.
        outcome_body = case.get("outcomeBody")
        if isinstance(outcome_body, dict):
            expected_outcome_hash = digest(outcome_body)
            if expected_outcome_hash != outcome_revision_hash:
                add("identityMismatch", hard=True)

    # Forecast revision identity fields
    forecast_revision_id = _nonempty_str(_label_field(
        case, label, "forecastRevisionId", "forecastId"))
    forecast_basis_for_hash = basis or "assumes_playing"
    expected_forecast_hash = forecast_revision_hash({
        "league": row_league,
        "roster": roster,
        "player": player,
        "game": game,
        "targetDate": target_day.isoformat() if target_day else None,
        "issuedAt": issued_dt.isoformat() if issued_dt else None,
        "tipoff": tipoff_dt.isoformat() if tipoff_dt else None,
        "modelVersion": case_model,
        "scoringVersion": case_scoring,
        "scoringWeights": policy.get("scoringWeights"),
        "forecastRevisionId": forecast_revision_id,
        "forecastBasis": forecast_basis_for_hash,
        "distributionHash": computed_distribution_hash or supplied_dist_hash,
        "sampleCount": len(draws) if draws is not None else None,
    })
    supplied_forecast_hash = _nonempty_str(_label_field(
        case, label, "forecastRevisionHash", "revisionHash"))
    if supplied_forecast_hash:
        if supplied_forecast_hash != expected_forecast_hash:
            add("forecastHashMismatch", hard=True)
    elif outcome_state == "authoritative":
        add("missingForecastRevisionHash", prod_gap=True)
    if not forecast_revision_id and outcome_state == "authoritative":
        add("missingForecastRevisionId", prod_gap=True)

    # PIT binding
    supplied_pit_raw = _label_field(case, label, "pit", "pitValue")
    supplied_pit = None
    if supplied_pit_raw is not None:
        if isinstance(supplied_pit_raw, bool):
            add("invalidPit", hard=True)
        else:
            supplied_pit = _safe_float(supplied_pit_raw)
            if supplied_pit is None or supplied_pit < 0.0 or supplied_pit > 1.0:
                add("invalidPit", hard=True)
                supplied_pit = None
    jitter_raw = _label_field(case, label, "pitJitter", "jitter")
    jitter = None
    if jitter_raw is not None:
        if isinstance(jitter_raw, bool):
            add("invalidPitJitter", hard=True)
        else:
            jitter = _safe_float(jitter_raw)
            if jitter is None or jitter < 0.0 or jitter > 1.0:
                add("invalidPitJitter", hard=True)
                jitter = None
    outcome_key = canonical_outcome_key(
        row_league, player, game, case_scoring, case_model)
    if jitter is None:
        jitter = deterministic_jitter(outcome_key, issued_dt.isoformat() if issued_dt else "")
    pit_value = None
    pit_derivation = None
    if draws is not None and actual is not None:
        recomputed = float(calibration_pit(
            np.sort(np.asarray(draws, dtype=float)), float(actual), float(jitter)))
        if supplied_pit is None:
            pit_value = recomputed
            pit_derivation = "recomputed"
        elif abs(supplied_pit - recomputed) <= 1e-9:
            pit_value = recomputed
            pit_derivation = "recomputed_match"
        else:
            proof = _label_field(case, label, "pitProof", "pitDerivationProof")
            proof_valid = False
            if isinstance(proof, dict):
                formula = _nonempty_str(proof.get("formula") or proof.get("method"))
                proof_draws_hash = _nonempty_str(
                    proof.get("drawsHash") or proof.get("distributionHash"))
                proof_pit = _safe_float(proof.get("pit"))
                proof_actual = _safe_float(proof.get("actual"))
                proof_jitter = _safe_float(proof.get("jitter"))
                proof_recomputed = _safe_float(
                    proof.get("recomputedPit") or proof.get("expectedPit"))
                verified_flag = bool(proof.get("derivationVerified", proof.get("verified")))
                if (verified_flag and formula in {PIT_DERIVATION, "calibration.pit"}
                        and proof_draws_hash == computed_distribution_hash
                        and proof_pit is not None and abs(proof_pit - supplied_pit) <= 1e-9
                        and proof_actual is not None and abs(proof_actual - float(actual)) <= 1e-9
                        and proof_jitter is not None and abs(proof_jitter - float(jitter)) <= 1e-12
                        and proof_recomputed is not None
                        and abs(proof_recomputed - recomputed) <= 1e-9):
                    proof_valid = True
            if proof_valid:
                pit_value = supplied_pit
                pit_derivation = "verified_stored_proof"
            else:
                add("pitProofInvalid" if isinstance(proof, dict) else "pitMismatch",
                    hard=True)
                pit_value = None
    else:
        # No reconstructible draws/actual: only legacy diagnostic arithmetic may
        # carry a precomputed PIT; it never becomes structural/authoritative.
        if supplied_pit is not None:
            pit_value = supplied_pit
            pit_derivation = "legacy_supplied_diagnostic"
            add("missingDistribution" if draws is None else "missingActual",
                prod_gap=True)
        elif "invalidPit" not in reasons:
            add("missingPit", prod_gap=True)
            if "expiredOrEmptyDraws" not in reasons:
                add("expiredOrEmptyDraws", legacy_key="expiredOrEmptyDraws",
                    hard=False)
    if pit_value is None and "invalidPit" not in reasons and "invalidPitJitter" not in reasons:
        if "missingPit" not in reasons:
            add("missingPit", prod_gap=True)

    if outcome_state == "authoritative":
        if availability_values and availability_date_only:
            production_only_gap = True
            if "legacyDiagnosticLabel" not in production_blockers:
                production_blockers.append("legacyDiagnosticLabel")
        if label_status == "authoritative" and label_authoritative is not True:
            production_only_gap = True
            if "labelNotAuthoritative" not in production_blockers:
                production_blockers.append("labelNotAuthoritative")
    if outcome_state in {"legacy_diagnostic", "legacy_absent"}:
        production_only_gap = True
        if "legacyDiagnosticLabel" not in production_blockers:
            production_blockers.append("legacyDiagnosticLabel")

    # Max input availability (consumed information, separate from publication)
    input_times = []
    if issued_dt is not None:
        input_times.append(("issuedAt", issued_dt))
    if proof_known is not None:
        input_times.append(("scheduleRevisionKnownFrom", proof_known))
    forecast_avail_raw = _label_field(case, label, "forecastAvailableAt",
                                      "forecastKnownAt", "recordedAt")
    forecast_avail = None
    if forecast_avail_raw is not None:
        try:
            parsed_forecast_avail = parse_availability(
                forecast_avail_raw, "forecastAvailableAt")
        except ValueError:
            add("invalidTimestamp", legacy_key="invalidTimestamp", hard=True)
        else:
            if parsed_forecast_avail is not None:
                forecast_avail = parsed_forecast_avail
                input_times.append(("forecastAvailableAt",
                                    parsed_forecast_avail["_dt"]))
                if parsed_forecast_avail["_dt"] > fit_cutoff["_dt"]:
                    add("forecastKnownAfterFitCutoff", hard=True)
    if outcome_availability is not None:
        input_times.append(("outcomeAvailability", outcome_availability["_dt"]))
    if outcome_availability is not None and outcome_availability["_dt"] > fit_cutoff["_dt"]:
        pass
    elif outcome_availability is None:
        # Missing outcome availability: diagnosis-only gap already recorded.
        pass
    if completion and completion.get("finalKnownFrom"):
        try:
            completion_dt = parse_timestamp(completion["finalKnownFrom"], "finalKnownFrom")
            input_times.append(("completionKnownFrom", completion_dt))
        except ValueError:
            pass
    if completion and completion.get("eligibleForGrading") is False:
        pass
    max_input_label = None
    max_input_dt = None
    if input_times:
        max_input_label, max_input_dt = max(input_times, key=lambda item: item[1])
        if max_input_dt > fit_cutoff["_dt"]:
            add("maxInputAvailabilityAfterFitCutoff", hard=True)
    if max_input_dt is not None and max_input_dt > fit_cutoff["_dt"]:
        add("maxInputAvailabilityAfterFitCutoff", hard=True)

    if outcome_state == "dnp":
        pass  # dnp reason already added
    if outcome_state == "unavailable":
        if missing_inputs or invalid_inputs:
            add("partialFinal", hard=True, diag=True)
        add("unavailableScoringEvidence", hard=False, diag=True)
    if outcome_state == "pending":
        if "pendingFinal" not in reasons and "partialFinal" not in reasons:
            add("pendingFinal", hard=False, diag=True)

    # Legacy outcomes: missing outcome availability/actual/distribution only
    # prevents structural/authoritative eligibility; diagnostic arithmetic is
    # explicitly allowed when no hard/outcome exclusion applied.
    structural_eligible = bool(
        not hard_exclude
        and row_league
        and outcome_state == "authoritative"
        and outcome_availability is not None
        and not availability_date_only
        and completion is not None and completion_eligible
        and policy["scoringWeights"] is not None and policy["valid"]
        and draws is not None and computed_distribution_hash is not None
        and supplied_dist_hash == computed_distribution_hash
        and forecast_revision_id and supplied_forecast_hash == expected_forecast_hash
        and outcome_revision_id and outcome_revision_hash
        and actual is not None and pit_value is not None
        and pit_derivation in {"recomputed", "recomputed_match", "verified_stored_proof"}
        and computed_lead is not None and computed_lead > 0
        and has_proof and timing_status in {"verified_actual", "scheduled_fallback"})
    # Structural rows may still be non-authoritative due to fixture/source
    # disposition; eligibilityForAuthoritative adds that authority requirement.
    authoritative_disposition = bool(disposition.get("authoritativeEligible"))
    eligible_for_authoritative = bool(
        structural_eligible and authoritative_disposition
        and outcome_state == "authoritative"
        and label_status == "authoritative" and label_authoritative is True
        and not production_blockers and not production_only_gap)
    legacy_diagnostic_eligible = bool(
        not hard_exclude and not diagnostic_exclude
        and outcome_state in {"legacy_diagnostic", "legacy_absent"}
        and pit_value is not None)
    eligible_for_diagnostic = bool(
        not hard_exclude and not diagnostic_exclude
        and (structural_eligible or legacy_diagnostic_eligible)
        and pit_value is not None)
    # In an explicit diagnostic/test fit, structurally valid rows are usable
    # for arithmetic even though C02 authority is false.  Fixture-marked rows
    # likewise remain diagnostic-only and never authoritative.
    if diagnostic_mode:
        eligible_for_diagnostic = bool(
            not hard_exclude and not diagnostic_exclude and pit_value is not None
            and (structural_eligible or legacy_diagnostic_eligible
                 or (outcome_state == "authoritative" and outcome_availability is not None
                     and draws is not None and actual is not None
                     and supplied_dist_hash == computed_distribution_hash
                     and forecast_revision_id and supplied_forecast_hash == expected_forecast_hash
                     and has_proof and timing_status in {"verified_actual",
                                                          "scheduled_fallback"}
                     and computed_lead is not None and computed_lead > 0)))
    production_eligible = bool(eligible_for_authoritative and not diagnostic_mode)
    reasons_sorted = sorted(set(reasons))
    production_blockers_sorted = sorted(set(production_blockers))

    # Case id immutable from identity/hashes/issue
    case_id = "leadfit:" + case_identity_hash({
        "outcomeKey": outcome_key,
        "forecastRevisionId": forecast_revision_id,
        "forecastId": forecast_revision_id,
        "forecastRevisionHash": supplied_forecast_hash or expected_forecast_hash,
        "distributionHash": computed_distribution_hash or supplied_dist_hash,
        "issuedAt": issued_dt.isoformat() if issued_dt else None,
        "modelVersion": case_model,
        "scoringVersion": case_scoring,
        "outcomeRevisionId": outcome_revision_id,
        "outcomeRevisionHash": outcome_revision_hash,
    })[:24]

    entry = {
        "ledgerVersion": LEDGER_VERSION,
        "contractVersion": CONTRACT_VERSION,
        "rowIndex": int(index),
        "caseId": case_id,
        "outcomeKey": outcome_key,
        "suppliedOutcomeKey": _nonempty_str(case.get("outcomeKey")),
        "league": row_league,
        "roster": roster,
        "player": player,
        "game": game,
        "playerId": player,
        "gameId": game,
        "targetDate": target_day.isoformat() if target_day else None,
        "date": target_day.isoformat() if target_day else _nonempty_str(
            case.get("date") or case.get("outcomeDate")),
        "week": _label_field(case, label, "week"),
        "modelVersion": case_model,
        "scoringVersion": case_scoring,
        "scorePolicy": policy,
        "forecastRevisionId": forecast_revision_id,
        "forecastId": forecast_revision_id,
        "forecastRevisionHash": supplied_forecast_hash or expected_forecast_hash,
        "forecastRevisionHashExpected": expected_forecast_hash,
        "forecastRevisionHashSupplied": supplied_forecast_hash,
        "distributionId": (
            "dist:" + computed_distribution_hash[:24]
            if computed_distribution_hash else None),
        "distributionHash": computed_distribution_hash or supplied_dist_hash,
        "distributionHashComputed": computed_distribution_hash,
        "distributionHashSupplied": supplied_dist_hash,
        "distributionSource": draws_source,
        "sampleCount": len(draws) if draws is not None else None,
        "forecastBasis": basis,
        "drawsExpired": bool(draws_expired),
        "issuedAt": issued_dt.isoformat() if issued_dt else None,
        "predictionOrigin": issued_dt.isoformat() if issued_dt else None,
        "origin": issued_dt.isoformat() if issued_dt else None,
        "tipoff": tipoff_dt.isoformat() if tipoff_dt else None,
        "verifiedTipoff": verified_tipoff.isoformat() if verified_tipoff else None,
        "leadHoursSupplied": lead_hours_supplied,
        "bucketSupplied": bucket_supplied,
        "leadHours": lead_used,
        "bucket": bucket_used,
        "timingStatus": timing_status,
        "timingVerified": bool(timing_verified_flag),
        "scheduledFallback": timing_status == "scheduled_fallback",
        "timingAuthority": timing_authority,
        "timingEvidence": {
            "timingStatus": timing_status,
            "timingVerified": bool(timing_verified_flag),
            "tipoffSource": timing["tipoffSource"],
            "scheduleRevisionId": timing["scheduleRevisionId"],
            "scheduleRevisionSource": timing["scheduleRevisionSource"],
            "scheduleRevisionKnownFrom": (
                proof_known.isoformat() if proof_known else None),
            "issueTipoff": _iso_utc(tipoff_raw, "tipoff") if tipoff_raw and not tipoff_parse_invalid else None,
            "effectiveTipoff": tipoff_dt.isoformat() if tipoff_dt else None,
            "proofHash": timing.get("proofHash") or digest({
                "timingStatus": timing_status,
                "tipoffSource": timing["tipoffSource"],
                "scheduleRevisionId": timing["scheduleRevisionId"],
                "scheduleRevisionSource": timing["scheduleRevisionSource"],
                "scheduleRevisionKnownFrom": (
                    proof_known.isoformat() if proof_known else None),
                "effectiveTipoff": tipoff_dt.isoformat() if tipoff_dt else None,
            }),
        },
        "scheduleRevisionId": timing["scheduleRevisionId"],
        "scheduleRevisionSource": timing["scheduleRevisionSource"],
        "scheduleRevisionKnownFrom": (
            proof_known.isoformat() if proof_known else None),
        "outcomeKnownAt": (
            outcome_availability["value"] if outcome_availability else None),
        "labelAvailableAt": (
            outcome_availability["value"] if outcome_availability else None),
        "outcomeAvailability": (
            {key: value for key, value in outcome_availability.items()
             if not key.startswith("_")}
            if outcome_availability else None),
        "caseFitInformationCutoff": case_cutoff_raw,
        "caseFitCutoffDateOnly": bool(
            _label_field(case, label, "fitInformationCutoffDateOnly")),
        "outcomeId": f"{game}|{player}" if game and player else None,
        "outcomeRevisionId": outcome_revision_id,
        "outcomeRevisionHash": outcome_revision_hash,
        "labelRevisionId": _nonempty_str(_label_field(
            case, label, "labelRevisionId")) or outcome_revision_id,
        "labelRevisionHash": _nonempty_str(_label_field(
            case, label, "labelRevisionHash")) or outcome_revision_hash,
        "labelStatus": label_status or (
            "authoritative" if outcome_state == "authoritative" else
            "legacy_diagnostic" if outcome_state in {"legacy_diagnostic", "legacy_absent"} else
            "provisional" if outcome_state == "provisional" else
            "excluded_nonappearance" if outcome_state == "dnp" else
            "pending" if outcome_state == "pending" else
            "unavailable" if outcome_state == "unavailable" else None),
        "labelEligibility": label_eligibility,
        "authoritative": bool(label_authoritative is True or outcome_state == "authoritative"
                              and label_status == "authoritative"),
        "diagnosticOnlyLabel": bool(label_diagnostic),
        "resultState": result_state,
        "gradeAvailability": grade_availability,
        "scoringEvidenceStatus": scoring_evidence_status,
        "disciplineRequired": bool(policy.get("disciplineRequired")),
        "disciplineVerified": discipline_verified,
        "completionCheck": completion,
        "completionState": completion.get("completionState") if completion else None,
        "completionEligible": completion_eligible,
        "completionBlocked": bool(completion.get("blocksScoring")) if completion else None,
        "completionKnownFrom": completion.get("finalKnownFrom") if completion else None,
        "completionRevision": completion.get("finalRevision") if completion else None,
        "completionStateRevision": completion.get("stateRevision") if completion else None,
        "maxInputAvailability": max_input_dt.isoformat() if max_input_dt else None,
        "maxInputAvailabilitySource": max_input_label,
        "authoritativeFpts": authoritative_fpts,
        "provisionalFpts": provisional_fpts,
        "computedFpts": computed_fpts,
        "actual": actual,
        "pit": pit_value,
        "pitJitter": float(jitter) if jitter is not None else None,
        "pitDerivation": pit_derivation,
        "reasons": reasons_sorted,
        "reasonCodes": reasons_sorted,
        "productionBlockers": production_blockers_sorted,
        "legacyExcludedCounts": dict(sorted(legacy_counts.items())),
        "outcomeState": outcome_state,
        "diagnosticEligible": eligible_for_diagnostic,
        "eligibleForDiagnostic": eligible_for_diagnostic,
        "structuralEligible": structural_eligible,
        "eligibleForAuthoritative": eligible_for_authoritative,
        "authoritativeEligible": bool(eligible_for_authoritative and not diagnostic_mode),
        "productionEligible": production_eligible,
        "diagnosticOnly": bool(not eligible_for_authoritative or diagnostic_mode
                               or disposition.get("diagnosticOnly")
                               or disposition.get("evidenceKind") != "real"),
        "evidenceKind": disposition.get("evidenceKind"),
        "evidenceDisposition": disposition_summary(disposition),
        "markers": list(disposition.get("markerNames") or []),
        "source": _nonempty_str(case.get("source")),
    }
    if draws is not None:
        entry["draws"] = list(draws)
    entry["entryHash"] = digest({key: value for key, value in entry.items()
                                 if not key.startswith("_") and key != "entryHash"})
    return entry


def issues_had_invalid_timestamp(reasons):
    return "invalidTimestamp" in reasons


def _bucket_for_hours(hours):
    if hours is None or isinstance(hours, bool):
        return None
    try:
        value = float(hours)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    if value < 48.0:
        return "nearTip"
    if value < 120.0:
        return "twoToFourDays"
    return "fivePlusDays"


def public_entry(entry):
    return {key: copy.deepcopy(value) for key, value in entry.items()
            if not key.startswith("_")}


def _preference_key(entry):
    issued = entry.get("issuedAt")
    try:
        issued_stamp = parse_timestamp(issued, "issuedAt").timestamp() if issued else float("-inf")
    except ValueError:
        issued_stamp = float("-inf")
    lead = _safe_float(entry.get("leadHours"))
    return (-issued_stamp, float(lead) if lead is not None else float("inf"),
            str(entry.get("forecastRevisionId") or entry.get("issuedAt") or ""))


def _unique_outcome_entries(entries):
    """Canonical dedup: one preferred row per canonical outcome + lead bucket.

    Pooled fitting later selects one preferred row per canonical outcome across
    buckets; bucket fitting legitimately keeps the same outcome at different
    horizons.  An arbitrary caller-supplied ``outcomeKey`` never creates a
    second outcome.
    """
    selected = {}
    duplicates = 0
    alias_mismatches = 0
    for entry in sorted(entries, key=_preference_key):
        key = (entry.get("outcomeKey"), entry.get("bucket"))
        supplied = entry.get("suppliedOutcomeKey")
        if key in selected:
            duplicates += 1
            previous = selected[key]
            if (supplied and previous.get("suppliedOutcomeKey")
                    and supplied != previous.get("suppliedOutcomeKey")):
                alias_mismatches += 1
            elif (supplied and supplied != entry.get("outcomeKey")
                  and previous.get("suppliedOutcomeKey") != entry.get("outcomeKey")):
                alias_mismatches += 1
            continue
        selected[key] = entry
    return list(selected.values()), duplicates, alias_mismatches


def ledger_from_cases(cases, *, model_version, scoring_version, fit_cutoff,
                      available_at, scoring_weights=None, league=None,
                      diagnostic_mode=False, validation_mode="production",
                      source_verifier=None, requested_evidence_kind=None,
                      include_draws=False):
    cutoff = normalize_cutoff(fit_cutoff, "fitCutoff")
    available = parse_availability(available_at, "availableAt")
    if available is None:
        raise ValueError("availableAt is required")
    if available["_dt"] < cutoff["_dt"]:
        raise ValueError("availableAt cannot precede fitCutoff")
    if validation_mode not in VALIDATION_MODES:
        raise ValueError(f"unsupported validation_mode {validation_mode!r}")
    raw_cases = list(cases or [])
    effective_requested = (requested_evidence_kind if requested_evidence_kind is not None
                           else ("real" if validation_mode == "production"
                                 and not diagnostic_mode else None))
    entries = []
    dispositions = []
    reason_counts = {}
    legacy_totals = {
        "invalidLead": 0, "missingTipoff": 0, "missingOutcomeDate": 0,
        "invalidTimestamp": 0, "officialStatusZero": 0, "unavailableForecast": 0,
        "expiredOrEmptyDraws": 0, "unverifiedOrUnknownTiming": 0,
        "afterFitCutoff": 0, "knownAfterAvailability": 0,
        "invalidOutcomeTimestamp": 0,
    }
    for index, raw in enumerate(raw_cases):
        entry = classify_case(
            raw, index=index, model_version=model_version,
            scoring_version=scoring_version, fit_cutoff=cutoff,
            available_at=available, scoring_weights=scoring_weights,
            league=league, diagnostic_mode=diagnostic_mode,
            validation_mode=validation_mode, source_verifier=source_verifier,
            requested_evidence_kind=effective_requested)
        for reason in entry["reasons"]:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        for key, value in (entry.get("legacyExcludedCounts") or {}).items():
            legacy_totals[key] = legacy_totals.get(key, 0) + int(value)
        entries.append(entry)
        dispositions.append(entry.get("evidenceDisposition") or {})

    ledger_document = {
        "ledgerVersion": LEDGER_VERSION,
        "contractVersion": CONTRACT_VERSION,
        "modelVersion": str(model_version),
        "scoringVersion": str(scoring_version),
        "fitCutoff": cutoff["boundary"],
        "fitCutoffInput": cutoff["input"],
        "fitCutoffBoundary": cutoff["boundary"],
        "fitCutoffSemantics": cutoff["semantics"],
        "fitCutoffDateOnly": bool(cutoff["dateOnly"]),
        "availableAt": available["value"],
        "entries": [{key: value for key, value in public_entry(entry).items()
                     if key not in {
                         "evidenceDisposition", "diagnosticOnly", "evidenceKind",
                         "markers", "authoritativeEligible", "productionEligible",
                         "eligibleForAuthoritative", "diagnosticEligible",
                         "reasons", "productionBlockers", "legacyExcludedCounts",
                         "outcomeState", "pitDerivation", "labelStatus",
                         "labelEligibility", "authoritative", "diagnosticOnlyLabel",
                     }}
                    for entry in entries],
        "source": {
            "classification": ("synthetic_contract_fixture_not_real_evidence"
                               if validation_mode == "contract_fixture" else
                               "production_requested"),
            "diagnosticMode": bool(diagnostic_mode),
        },
        "evidenceKind": ("contract_fixture" if validation_mode == "contract_fixture"
                         else requested_evidence_kind or "unspecified"),
    }
    if requested_evidence_kind or validation_mode == "contract_fixture":
        ledger_disposition = inspect_evidence(
            ledger_document, requested_evidence_kind=requested_evidence_kind,
            context="lead_fit_ledger", validation_mode=validation_mode,
            source_verifier=source_verifier)
    else:
        ledger_disposition = merge_dispositions(dispositions, context="lead_fit_ledger")
        if validation_mode == "contract_fixture":
            ledger_disposition["structuralValidationOnly"] = True
    dispositions.append(ledger_disposition)
    disposition = merge_dispositions(dispositions, context="lead_fit_ledger")
    if validation_mode == "contract_fixture":
        disposition["structuralValidationOnly"] = True
        disposition["evidenceKind"] = "contract_fixture"
        disposition["syntheticOnly"] = True
        disposition["notRealEvidence"] = True
        disposition["fixtureOnly"] = True
        disposition["contractFixtureOnly"] = True
        disposition["diagnosticOnly"] = True
        disposition["authoritativeEligible"] = False
        disposition["realEvidenceBound"] = False
        disposition["activationAllowed"] = False
        if "structural_fixture_validation_only" not in disposition["blockerCodes"]:
            disposition["blockerCodes"] = sorted(
                set(disposition["blockerCodes"]) | {"structural_fixture_validation_only"})
    ledger_authoritative = bool(
        disposition.get("authoritativeEligible") and not diagnostic_mode
        and validation_mode == "production")
    for entry in entries:
        if not ledger_authoritative:
            entry["authoritativeEligible"] = False
            entry["eligibleForAuthoritative"] = False
        if diagnostic_mode:
            entry["authoritativeEligible"] = False
            entry["productionEligible"] = False
        entry["diagnosticOnly"] = bool(
            entry["diagnosticOnly"] or not ledger_authoritative)
        entry["entryHash"] = digest({key: value for key, value in entry.items()
                                     if not key.startswith("_") and key != "entryHash"})

    diagnostic_entries = [entry for entry in entries if entry["eligibleForDiagnostic"]]
    authoritative_entries = [entry for entry in entries if entry["eligibleForAuthoritative"]
                             and ledger_authoritative and not diagnostic_mode]
    # Dedup counters on the selected arithmetic set (and authoritative set).
    unique_diag, diag_dupes, diag_alias = _unique_outcome_entries(diagnostic_entries)
    unique_auth, auth_dupes, auth_alias = _unique_outcome_entries(authoritative_entries)
    if diag_dupes or auth_dupes:
        reason_counts["duplicateOutcomeRows"] = max(diag_dupes, auth_dupes)
    if diag_alias or auth_alias:
        reason_counts["outcomeAliasMismatch"] = max(diag_alias, auth_alias)
    for entry in entries:
        entry["entryHash"] = digest({
            key: value for key, value in entry.items()
            if not key.startswith("_") and key != "entryHash"})

    diagnostic_outcome_keys = sorted({entry["outcomeKey"] for entry in diagnostic_entries})
    authoritative_outcome_keys = sorted({entry["outcomeKey"] for entry in authoritative_entries})
    max_input_values = [
        parse_timestamp(entry["maxInputAvailability"], "maxInputAvailability")
        for entry in (authoritative_entries or diagnostic_entries)
        if entry.get("maxInputAvailability")]
    max_input_availability = (
        max(max_input_values).isoformat() if max_input_values else None)
    public_entries = [public_entry(entry) for entry in entries]
    membership = {
        "rowCount": len(entries),
        "diagnosticEligibleRows": len(diagnostic_entries),
        "authoritativeEligibleRows": len(authoritative_entries),
        "diagnosticUniqueRows": len(unique_diag),
        "authoritativeUniqueRows": len(unique_auth),
        "excludedRows": sum(1 for entry in entries
                            if not entry["eligibleForDiagnostic"]
                            and not entry["eligibleForAuthoritative"]),
        "outcomeKeys": authoritative_outcome_keys,
        "diagnosticOutcomeKeys": diagnostic_outcome_keys,
        "forecastRevisionIds": sorted({
            entry["forecastRevisionId"] for entry in authoritative_entries
            if entry.get("forecastRevisionId")}),
        "diagnosticForecastRevisionIds": sorted({
            entry["forecastRevisionId"] for entry in diagnostic_entries
            if entry.get("forecastRevisionId")}),
        "entryHashes": sorted(entry["entryHash"] for entry in entries),
        "authoritativeEntryHashes": sorted(entry["entryHash"] for entry in authoritative_entries),
        "diagnosticEntryHashes": sorted(entry["entryHash"] for entry in diagnostic_entries),
    }
    ledger = {
        "ledgerVersion": LEDGER_VERSION,
        "contractVersion": CONTRACT_VERSION,
        "productVersion": PRODUCT_VERSION,
        "cdfVersion": CDF_VERSION,
        "fitManifestVersion": FIT_MANIFEST_VERSION,
        "modelVersion": str(model_version),
        "scoringVersion": str(scoring_version),
        "fitCutoff": cutoff["boundary"],
        "fitCutoffInput": cutoff["input"],
        "fitCutoffBoundary": cutoff["boundary"],
        "fitCutoffSemantics": cutoff["semantics"],
        "fitCutoffDateOnly": bool(cutoff["dateOnly"]),
        "fitCutoffTimestampPrecision": cutoff["precision"],
        "availableAt": available["value"],
        "knownFrom": available["value"],
        "maxInputAvailability": max_input_availability,
        "diagnosticMode": bool(diagnostic_mode),
        "validationMode": validation_mode,
        "entries": public_entries if include_draws else [
            {key: value for key, value in entry.items() if key != "draws"}
            for entry in public_entries],
        "diagnosticEntries": [public_entry(entry) for entry in diagnostic_entries],
        "authoritativeEntries": [public_entry(entry) for entry in authoritative_entries],
        "counts": {
            "inputRows": len(entries),
            "diagnosticEligibleRows": len(diagnostic_entries),
            "authoritativeEligibleRows": len(authoritative_entries),
            "structuralEligibleRows": sum(1 for entry in entries
                                          if entry["structuralEligible"]),
            "excludedRows": membership["excludedRows"],
            "duplicateOutcomeRows": max(diag_dupes, auth_dupes),
            "outcomeAliasMismatch": max(diag_alias, auth_alias),
            "uniqueDiagnosticOutcomes": len(diagnostic_outcome_keys),
            "uniqueAuthoritativeOutcomes": len(authoritative_outcome_keys),
        },
        "reasonCounts": dict(sorted(reason_counts.items())),
        "legacyExcludedCounts": legacy_totals,
        "membership": membership,
        "ledgerHash": digest({
            "ledgerVersion": LEDGER_VERSION,
            "modelVersion": str(model_version),
            "scoringVersion": str(scoring_version),
            "fitCutoff": cutoff["boundary"],
            "availableAt": available["value"],
            "entryHashes": membership["entryHashes"],
            "authoritativeEntryHashes": membership["authoritativeEntryHashes"],
        }),
        "evidenceKind": disposition.get("evidenceKind"),
        "evidenceDisposition": disposition_summary(disposition),
        "evidenceDispositionFull": disposition,
        "diagnosticOnly": bool(disposition.get("diagnosticOnly") or diagnostic_mode
                               or not ledger_authoritative),
        "structuralValidationOnly": bool(disposition.get("structuralValidationOnly")),
        "authoritativeEligible": bool(ledger_authoritative and authoritative_entries),
        "activationAllowed": False,
        "blockers": list(disposition.get("blockerCodes") or []),
        "markers": list(disposition.get("markerNames") or []),
        "requestedEvidenceKind": requested_evidence_kind,
        "source": "cases",
    }
    if not ledger["authoritativeEligible"] and not ledger["blockers"]:
        ledger["blockers"] = ["no_authoritative_lead_fit_outcomes"]
    return ledger


# ---------------------------------------------------------------------------
# D10a: independent verification of supplied/prebuilt lead-fit ledgers


def _entry_hash(entry):
    return digest({key: value for key, value in entry.items()
                   if not str(key).startswith("_") and key != "entryHash"})


def _strip_draws(entry):
    if not isinstance(entry, dict):
        return entry
    return {key: value for key, value in entry.items()
            if key not in {"draws", "_draws"}}


def _sorted_entry_key(entry):
    return (int(entry.get("rowIndex", 0)) if isinstance(entry.get("rowIndex"), int)
            else 0, str(entry.get("caseId") or ""), str(entry.get("outcomeKey") or ""))


def _entry_math_reasons(entry, *, model_version, scoring_version, fit_cutoff,
                        scoring_weights, league):
    """Recompute consumed-member evidence equations without trusting flags."""
    if not isinstance(entry, dict):
        return ["suppliedLedgerEntryInvalid"]
    reasons = []
    if str(entry.get("modelVersion")) != str(model_version):
        reasons.append("modelVersionMismatch")
    if str(entry.get("scoringVersion")) != str(scoring_version):
        reasons.append("scoringVersionMismatch")
    if league is not None and entry.get("league") is not None \
            and str(entry.get("league")) != str(league):
        reasons.append("suppliedLedgerScopeMismatch")
    if not entry.get("league"):
        reasons.append("missingLeague")
    for field in ("player", "game", "targetDate", "issuedAt", "tipoff",
                  "forecastRevisionId", "distributionHash",
                  "outcomeRevisionId", "outcomeRevisionHash"):
        if entry.get(field) in (None, ""):
            reasons.append("suppliedLedgerEntryInvalid")
            break
    # Scoring policy must be a valid exact scoring config matching fit args.
    policy = entry.get("scorePolicy")
    if not isinstance(policy, dict) or not isinstance(policy.get("scoringWeights"), dict):
        reasons.append("missingScoringPolicy")
        weights_hash = None
    else:
        weights = policy.get("scoringWeights")
        weights_hash = scoring_weights_hash(weights)
        if (weights_hash is None or policy.get("scoringWeightsHash") != weights_hash
                or policy.get("valid") is not True):
            reasons.append("suppliedLedgerScoringMismatch")
        if str(policy.get("scoringVersion") or "") != str(entry.get("scoringVersion")):
            reasons.append("suppliedLedgerScoringMismatch")
        config = result_evidence.scoring_config_evidence(weights)
        if (not config.get("valid")
                or str(config.get("scoringVersion")) != str(entry.get("scoringVersion"))):
            reasons.append("suppliedLedgerScoringMismatch")
    if scoring_weights is not None:
        fit_hash = scoring_weights_hash(scoring_weights)
        if fit_hash is None or weights_hash != fit_hash:
            reasons.append("suppliedLedgerScoringMismatch")
    # Canonical outcome identity.
    expected_outcome_key = canonical_outcome_key(
        entry.get("league"), entry.get("player"), entry.get("game"),
        entry.get("scoringVersion"), entry.get("modelVersion"))
    if entry.get("outcomeKey") != expected_outcome_key:
        reasons.append("suppliedLedgerEntryInvalid")
    # Exact distribution hash from draws (required for consumed rows).
    draws_raw = entry.get("draws") if entry.get("draws") is not None else entry.get("_draws")
    draws = _extract_draws_list(draws_raw)
    if draws is None:
        reasons.append("missingDistribution")
    else:
        dist_hash = distribution_hash(draws)
        if entry.get("distributionHash") != dist_hash \
                or entry.get("distributionHashComputed") != dist_hash \
                or entry.get("sampleCount") != len(draws):
            reasons.append("suppliedLedgerDistributionHashMismatch")
        if isinstance(entry.get("distributionSource"), str) and not entry.get("distributionSource"):
            reasons.append("suppliedLedgerEntryInvalid")
    # Recompute forecast revision hash from exact consumed fields.
    try:
        issued_dt = parse_timestamp(entry.get("issuedAt"), "issuedAt")
        tipoff_dt = parse_timestamp(entry.get("tipoff"), "tipoff")
    except ValueError:
        reasons.append("invalidTimestamp")
        issued_dt = None
        tipoff_dt = None
    if issued_dt is not None:
        if issued_dt > fit_cutoff["_dt"]:
            reasons.append("afterFitCutoff")
    expected_forecast_hash = None
    if issued_dt is not None and tipoff_dt is not None:
        try:
            expected_forecast_hash = forecast_revision_hash({
                "league": entry.get("league"), "roster": entry.get("roster"),
                "player": entry.get("player"), "game": entry.get("game"),
                "targetDate": entry.get("targetDate") or entry.get("date"),
                "issuedAt": issued_dt.isoformat(),
                "tipoff": tipoff_dt.isoformat(),
                "modelVersion": entry.get("modelVersion"),
                "scoringVersion": entry.get("scoringVersion"),
                "scoringWeights": (policy.get("scoringWeights")
                                   if isinstance(policy, dict) else None),
                "forecastRevisionId": entry.get("forecastRevisionId"),
                "forecastBasis": entry.get("forecastBasis") or "assumes_playing",
                "distributionHash": entry.get("distributionHash"),
                "sampleCount": entry.get("sampleCount"),
            })
        except ValueError:
            expected_forecast_hash = None
    if (expected_forecast_hash is None
            or entry.get("forecastRevisionHash") != expected_forecast_hash
            or entry.get("forecastRevisionHashExpected") != expected_forecast_hash):
        reasons.append("suppliedLedgerForecastHashMismatch")
    # Verified timing evidence with explicit timestamps and recomputed lead.
    timing = entry.get("timingEvidence")
    timing_ok = isinstance(timing, dict)
    proof_known_dt = None
    if timing_ok:
        for key in ("scheduleRevisionId", "scheduleRevisionSource",
                    "scheduleRevisionKnownFrom", "tipoffSource"):
            if timing.get(key) in (None, ""):
                timing_ok = False
                break
        if timing_ok:
            try:
                proof_known_dt = parse_timestamp(
                    timing.get("scheduleRevisionKnownFrom"),
                    "scheduleRevisionKnownFrom")
            except ValueError:
                timing_ok = False
                proof_known_dt = None
    if not timing_ok or proof_known_dt is None:
        reasons.append("suppliedLedgerTimingEvidenceInvalid")
    elif proof_known_dt > fit_cutoff["_dt"]:
        reasons.append("timingKnownAfterFitCutoff")
    if entry.get("timingStatus") not in {"verified_actual", "scheduled_fallback"}:
        reasons.append("timingAuthorityMissing")
    if entry.get("timingStatus") == "verified_actual":
        if entry.get("timingAuthority") != "verified_schedule_revision":
            reasons.append("timingAuthorityMissing")
        if not (timing_ok and timing.get("timingVerified") is True
                and timing.get("tipoffSource") == "verified_actual_start"):
            reasons.append("suppliedLedgerTimingEvidenceInvalid")
    elif entry.get("timingStatus") == "scheduled_fallback":
        if entry.get("timingAuthority") != "scheduled_fallback_schedule_revision":
            reasons.append("timingAuthorityMissing")
        if not (timing_ok and timing.get("tipoffSource") == "scheduled_time_fallback"):
            reasons.append("suppliedLedgerTimingEvidenceInvalid")
    if issued_dt is not None and tipoff_dt is not None:
        computed_lead = (tipoff_dt - issued_dt).total_seconds() / 3600.0
        lead = _safe_float(entry.get("leadHours"))
        if computed_lead <= 0 or lead is None or abs(lead - computed_lead) > 1e-6:
            reasons.append("suppliedLedgerTimingEvidenceInvalid")
        if entry.get("bucket") != _bucket_for_hours(computed_lead):
            reasons.append("suppliedLedgerTimingEvidenceInvalid")
    # Timestamped appearance/outcome evidence at or before exact cutoff.
    try:
        outcome_known = parse_timestamp(entry.get("outcomeKnownAt"), "outcomeKnownAt")
    except ValueError:
        outcome_known = None
    try:
        label_avail = parse_timestamp(entry.get("labelAvailableAt"), "labelAvailableAt")
    except ValueError:
        label_avail = None
    availability = entry.get("outcomeAvailability")
    if outcome_known is None or label_avail is None \
            or not isinstance(availability, dict) \
            or availability.get("dateOnly") is not False:
        reasons.append("suppliedLedgerAppearanceEvidenceMissing")
    else:
        if outcome_known > fit_cutoff["_dt"] or label_avail > fit_cutoff["_dt"]:
            reasons.append("knownAfterFitCutoff")
        try:
            avail_value = parse_timestamp(
                availability.get("value"), "outcomeAvailability.value")
        except ValueError:
            avail_value = None
        if avail_value is None or avail_value != outcome_known:
            reasons.append("suppliedLedgerAppearanceEvidenceMissing")
    # C09/C10a eligibility shape recomputed from evidence fields.
    if (entry.get("labelStatus") != "authoritative"
            or entry.get("authoritative") is not True
            or entry.get("outcomeState") != "authoritative"
            or entry.get("completionEligible") is not True
            or entry.get("structuralEligible") is not True
            or entry.get("eligibleForAuthoritative") is not True
            or entry.get("authoritativeEligible") is not True
            or entry.get("productionEligible") is not True
            or entry.get("diagnosticOnly") is not False
            or entry.get("evidenceKind") != "real"):
        reasons.append("suppliedLedgerEligibilityInvalid")
    completion = entry.get("completionCheck")
    if not isinstance(completion, dict) or (
            completion.get("eligibleForGrading") is not True
            and not (completion.get("verifiedFinal") is True
                     and completion.get("blocksScoring") is not True
                     and completion.get("checked") is not False
                     and completion.get("present") is not False)):
        reasons.append("missingCompletionEvidence")
    completion_known_dt = None
    if isinstance(completion, dict) and completion.get("finalKnownFrom"):
        try:
            completion_known_dt = parse_timestamp(
                completion.get("finalKnownFrom"), "finalKnownFrom")
        except ValueError:
            reasons.append("invalidOutcomeTimestamp")
    if completion_known_dt is not None and completion_known_dt > fit_cutoff["_dt"]:
        reasons.append("completionKnownAfterCutoff")
    actual = _safe_float(entry.get("actual"))
    if actual is None:
        reasons.append("missingActual")
    elif entry.get("authoritativeFpts") is not None:
        auth_actual = _safe_float(entry.get("authoritativeFpts"))
        if auth_actual is None or abs(auth_actual - actual) > 1e-9:
            reasons.append("contradictoryActual")
    # Recompute PIT from exact draws, verified actual and deterministic jitter.
    pit_value = _safe_float(entry.get("pit"))
    jitter = _safe_float(entry.get("pitJitter"))
    if jitter is None:
        jitter = deterministic_jitter(
            expected_outcome_key,
            issued_dt.isoformat() if issued_dt is not None else "")
    if draws is not None and actual is not None and pit_value is not None:
        if not (0.0 <= jitter <= 1.0) or not (0.0 <= pit_value <= 1.0):
            reasons.append("suppliedLedgerPitMismatch")
        else:
            recomputed_pit = float(calibration_pit(
                np.sort(np.asarray(draws, dtype=float)), float(actual), float(jitter)))
            if abs(pit_value - recomputed_pit) > 1e-9 \
                    and entry.get("pitDerivation") != "verified_stored_proof":
                reasons.append("suppliedLedgerPitMismatch")
    else:
        reasons.append("suppliedLedgerPitMismatch")
    if entry.get("pitDerivation") not in {
            "recomputed", "recomputed_match", "verified_stored_proof"}:
        reasons.append("suppliedLedgerPitMismatch")
    # Consumed information availability recomputed and checked against cutoff.
    input_dts = [dt for dt in (issued_dt, proof_known_dt, outcome_known,
                               completion_known_dt) if dt is not None]
    max_input_raw = entry.get("maxInputAvailability")
    try:
        max_input_dt = parse_timestamp(max_input_raw, "maxInputAvailability") \
            if max_input_raw else None
    except ValueError:
        max_input_dt = None
    if max_input_dt is None:
        reasons.append("suppliedLedgerTimingEvidenceInvalid")
    else:
        if max_input_dt > fit_cutoff["_dt"]:
            reasons.append("maxInputAvailabilityAfterFitCutoff")
        required_max = max(input_dts) if input_dts else None
        source_label = entry.get("maxInputAvailabilitySource")
        if source_label == "forecastAvailableAt":
            if required_max is not None and max_input_dt < required_max:
                reasons.append("suppliedLedgerTimingEvidenceInvalid")
        elif required_max is not None and max_input_dt != required_max:
            reasons.append("suppliedLedgerTimingEvidenceInvalid")
    if entry.get("activationAllowed") is True:
        reasons.append("suppliedLedgerFlagsNotTrusted")
    return sorted(set(reasons))


def _ledger_disposition_view(disposition):
    disposition = disposition if isinstance(disposition, dict) else {}
    verification = disposition.get("sourceVerification")
    verification = verification if isinstance(verification, dict) else {}
    return {
        "evidenceKind": disposition.get("evidenceKind"),
        "syntheticOnly": bool(disposition.get("syntheticOnly")),
        "notRealEvidence": bool(disposition.get("notRealEvidence")),
        "fixtureOnly": bool(disposition.get("fixtureOnly")),
        "contractFixtureOnly": bool(disposition.get("contractFixtureOnly")),
        "diagnosticOnly": bool(disposition.get("diagnosticOnly")),
        "structuralValidationOnly": bool(disposition.get("structuralValidationOnly")),
        "authoritativeEligible": bool(disposition.get("authoritativeEligible")),
        "realEvidenceBound": bool(disposition.get("realEvidenceBound")),
        "conflict": bool(disposition.get("conflict")),
        "blockerCodes": sorted(disposition.get("blockerCodes") or []),
        "markerNames": sorted(disposition.get("markerNames") or []),
        "sourceVerificationVerified": bool(verification.get("verified")),
        "sourceVerificationForAuthority": bool(
            verification.get("forAuthority", verification.get("verified"))),
    }


def _validate_supplied_ledger_structure(ledger, *, model_version, scoring_version,
                                         fit_cutoff, available_at,
                                         scoring_weights, league):
    reasons = []
    if not isinstance(ledger, dict):
        return ["suppliedLedgerEntryInvalid"], {}
    if ledger.get("ledgerVersion") != LEDGER_VERSION:
        reasons.append("suppliedLedgerVersionMismatch")
    if ledger.get("contractVersion") != CONTRACT_VERSION:
        reasons.append("suppliedLedgerVersionMismatch")
    for field, expected in (("productVersion", PRODUCT_VERSION),
                            ("cdfVersion", CDF_VERSION),
                            ("fitManifestVersion", FIT_MANIFEST_VERSION)):
        if ledger.get(field) is not None and ledger.get(field) != expected:
            reasons.append("suppliedLedgerVersionMismatch")
    if str(ledger.get("modelVersion")) != str(model_version):
        reasons.append("suppliedLedgerScopeMismatch")
    if str(ledger.get("scoringVersion")) != str(scoring_version):
        reasons.append("suppliedLedgerScopeMismatch")
    try:
        ledger_cutoff = normalize_cutoff(ledger.get("fitCutoff"), "ledger.fitCutoff")
        if ledger_cutoff["_dt"] != fit_cutoff["_dt"]:
            reasons.append("suppliedLedgerCutoffMismatch")
    except ValueError:
        reasons.append("suppliedLedgerCutoffMismatch")
    try:
        ledger_avail = parse_availability(ledger.get("availableAt"), "ledger.availableAt")
        if ledger_avail is None or ledger_avail["_dt"] != available_at["_dt"]:
            reasons.append("suppliedLedgerCutoffMismatch")
    except ValueError:
        reasons.append("suppliedLedgerCutoffMismatch")
    if ledger.get("diagnosticMode") is not False:
        reasons.append("suppliedLedgerFlagsNotTrusted")
    if ledger.get("validationMode") != "production":
        reasons.append("suppliedLedgerFlagsNotTrusted")
    if ledger.get("activationAllowed") is True:
        reasons.append("suppliedLedgerFlagsNotTrusted")
    if ledger.get("diagnosticOnly") is not False \
            or ledger.get("structuralValidationOnly") is not False \
            or ledger.get("authoritativeEligible") is not True:
        reasons.append("suppliedLedgerEligibilityInvalid")
    if ledger.get("evidenceKind") != "real" or ledger.get("blockers") or ledger.get("markers"):
        reasons.append("suppliedLedgerEligibilityInvalid")
    disposition = ledger.get("evidenceDispositionFull")
    if not isinstance(disposition, dict):
        reasons.append("suppliedLedgerSourceDispositionMismatch")
    else:
        view = _ledger_disposition_view(disposition)
        if (view["evidenceKind"] != "real" or view["authoritativeEligible"] is not True
                or view["diagnosticOnly"] is not False
                or view["structuralValidationOnly"] is not False
                or view["fixtureOnly"] or view["syntheticOnly"]
                or view["conflict"] or view["blockerCodes"]
                or not view["sourceVerificationVerified"]):
            reasons.append("suppliedLedgerSourceDispositionMismatch")
    entries = ledger.get("entries")
    authoritative = ledger.get("authoritativeEntries")
    diagnostic = ledger.get("diagnosticEntries")
    if not isinstance(entries, list) or not isinstance(authoritative, list) \
            or not isinstance(diagnostic, list) or not authoritative:
        reasons.append("suppliedLedgerEntryInvalid")
        return sorted(set(reasons)), {}
    auth_reasons = []
    for entry in authoritative:
        auth_reasons.extend(_entry_math_reasons(
            entry, model_version=model_version, scoring_version=scoring_version,
            fit_cutoff=fit_cutoff, scoring_weights=scoring_weights, league=league))
        if isinstance(entry, dict):
            if entry.get("entryHash") != _entry_hash(entry):
                auth_reasons.append("suppliedLedgerEntryHashMismatch")
            if entry.get("caseId") not in {
                    item.get("caseId") for item in entries if isinstance(item, dict)}:
                auth_reasons.append("suppliedLedgerMembershipMismatch")
    diag_reasons = []
    for entry in diagnostic:
        if not isinstance(entry, dict) or entry.get("entryHash") != _entry_hash(entry):
            diag_reasons.append("suppliedLedgerEntryHashMismatch")
    entry_full = {}
    for entry in list(authoritative) + list(diagnostic):
        if isinstance(entry, dict):
            entry_full[(entry.get("rowIndex"), entry.get("caseId"))] = entry
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("entryHash"):
            reasons.append("suppliedLedgerEntryInvalid")
            continue
        full = entry_full.get((entry.get("rowIndex"), entry.get("caseId")))
        if full is not None:
            if _strip_draws(full) != _strip_draws(entry):
                reasons.append("suppliedLedgerEntryInvalid")
        if (str(entry.get("modelVersion")) != str(model_version)
                or str(entry.get("scoringVersion")) != str(scoring_version)):
            reasons.append("suppliedLedgerScopeMismatch")
    # Recompute canonical dedup/counts/membership/ledgerHash.
    try:
        unique_diag, diag_dupes, diag_alias = _unique_outcome_entries(diagnostic)
        unique_auth, auth_dupes, auth_alias = _unique_outcome_entries(authoritative)
        excluded = sum(
            1 for entry in entries
            if isinstance(entry, dict)
            and not entry.get("eligibleForDiagnostic")
            and not entry.get("eligibleForAuthoritative"))
        expected_counts = {
            "inputRows": len(entries),
            "diagnosticEligibleRows": len(diagnostic),
            "authoritativeEligibleRows": len(authoritative),
            "structuralEligibleRows": sum(
                1 for entry in entries
                if isinstance(entry, dict) and entry.get("structuralEligible")),
            "excludedRows": excluded,
            "duplicateOutcomeRows": max(diag_dupes, auth_dupes),
            "outcomeAliasMismatch": max(diag_alias, auth_alias),
            "uniqueDiagnosticOutcomes": len({e.get("outcomeKey") for e in diagnostic}),
            "uniqueAuthoritativeOutcomes": len({e.get("outcomeKey") for e in authoritative}),
        }
        expected_membership = {
            "rowCount": len(entries),
            "diagnosticEligibleRows": len(diagnostic),
            "authoritativeEligibleRows": len(authoritative),
            "diagnosticUniqueRows": len(unique_diag),
            "authoritativeUniqueRows": len(unique_auth),
            "excludedRows": excluded,
            "outcomeKeys": sorted({e.get("outcomeKey") for e in authoritative}),
            "diagnosticOutcomeKeys": sorted({e.get("outcomeKey") for e in diagnostic}),
            "forecastRevisionIds": sorted({
                e.get("forecastRevisionId") for e in authoritative
                if e.get("forecastRevisionId")}),
            "diagnosticForecastRevisionIds": sorted({
                e.get("forecastRevisionId") for e in diagnostic
                if e.get("forecastRevisionId")}),
            "entryHashes": sorted(e.get("entryHash") for e in entries),
            "authoritativeEntryHashes": sorted(e.get("entryHash") for e in authoritative),
            "diagnosticEntryHashes": sorted(e.get("entryHash") for e in diagnostic),
        }
        if ledger.get("counts") != expected_counts:
            reasons.append("suppliedLedgerMembershipMismatch")
        if ledger.get("membership") != expected_membership:
            reasons.append("suppliedLedgerMembershipMismatch")
        expected_ledger_hash = digest({
            "ledgerVersion": LEDGER_VERSION,
            "modelVersion": str(model_version),
            "scoringVersion": str(scoring_version),
            "fitCutoff": fit_cutoff["boundary"],
            "availableAt": available_at["value"],
            "entryHashes": expected_membership["entryHashes"],
            "authoritativeEntryHashes": expected_membership["authoritativeEntryHashes"],
        })
        if ledger.get("ledgerHash") != expected_ledger_hash:
            reasons.append("suppliedLedgerLedgerHashMismatch")
    except Exception:  # noqa: BLE001 - malformed supplied ledger fails closed
        reasons.append("suppliedLedgerEntryInvalid")
    max_inputs = []
    for entry in authoritative:
        raw = entry.get("maxInputAvailability") if isinstance(entry, dict) else None
        try:
            parsed = parse_timestamp(raw, "maxInputAvailability") if raw else None
        except ValueError:
            parsed = None
        if parsed is not None:
            max_inputs.append(parsed)
    if max_inputs:
        recomputed_max = max(max_inputs).isoformat()
        if ledger.get("maxInputAvailability") != recomputed_max:
            reasons.append("suppliedLedgerMembershipMismatch")
        if max(max_inputs) > fit_cutoff["_dt"]:
            reasons.append("maxInputAvailabilityAfterFitCutoff")
    else:
        reasons.append("suppliedLedgerEntryInvalid")
    reasons.extend(auth_reasons)
    reasons.extend(diag_reasons)
    details = {
        "expectedCounts": locals().get("expected_counts"),
        "expectedMembership": locals().get("expected_membership"),
        "expectedLedgerHash": locals().get("expected_ledger_hash"),
    }
    return sorted(set(reasons)), details


def independent_ledger_verifier_source(binding):
    """Canonical C02 source disposition when the ledger verifier is the source."""
    return {"verified": True, "reason": DEFAULT_LEDGER_VERIFIER_REASON,
            "errors": []}


def _combined_source_verifier(source_verifier, verifier_reason):
    if source_verifier is not None:
        return source_verifier
    return independent_ledger_verifier_source


def _compare_supplied_and_resolved(supplied, resolved):
    reasons = []
    if resolved.get("ledgerHash") != supplied.get("ledgerHash"):
        reasons.append("suppliedLedgerLedgerHashMismatch")
    if resolved.get("counts") != supplied.get("counts"):
        reasons.append("suppliedLedgerMembershipMismatch")
    if resolved.get("membership") != supplied.get("membership"):
        reasons.append("suppliedLedgerMembershipMismatch")
    if resolved.get("maxInputAvailability") != supplied.get("maxInputAvailability"):
        reasons.append("suppliedLedgerMembershipMismatch")
    for field in ("modelVersion", "scoringVersion", "fitCutoff", "availableAt"):
        if resolved.get(field) != supplied.get(field):
            reasons.append("suppliedLedgerScopeMismatch")
    def normal(entries, strip=False):
        rows = []
        for entry in entries or []:
            if not isinstance(entry, dict):
                continue
            value = _strip_draws(entry) if strip else entry
            rows.append((_sorted_entry_key(entry), value))
        rows.sort(key=lambda item: item[0])
        return [value for _, value in rows]
    if _canonical(normal(resolved.get("authoritativeEntries"))) != _canonical(
            normal(supplied.get("authoritativeEntries"))):
        reasons.append("suppliedLedgerConsumedMembersMismatch")
    if _canonical(normal(resolved.get("diagnosticEntries"))) != _canonical(
            normal(supplied.get("diagnosticEntries"))):
        reasons.append("suppliedLedgerConsumedMembersMismatch")
    if _canonical(normal(resolved.get("entries"), strip=True)) != _canonical(
            normal(supplied.get("entries"), strip=True)):
        reasons.append("suppliedLedgerConsumedMembersMismatch")
    if (_ledger_disposition_view(resolved.get("evidenceDispositionFull"))
            != _ledger_disposition_view(supplied.get("evidenceDispositionFull"))):
        reasons.append("suppliedLedgerSourceDispositionMismatch")
    if resolved.get("evidenceKind") != supplied.get("evidenceKind"):
        reasons.append("suppliedLedgerSourceDispositionMismatch")
    if list(resolved.get("blockers") or []) != list(supplied.get("blockers") or []):
        reasons.append("suppliedLedgerSourceDispositionMismatch")
    if list(resolved.get("markers") or []) != list(supplied.get("markers") or []):
        reasons.append("suppliedLedgerSourceDispositionMismatch")
    return sorted(set(reasons))


def verify_supplied_ledger(ledger, *, model_version, scoring_version, fit_cutoff,
                           available_at, scoring_weights=None, league=None,
                           ledger_verifier=None, source_verifier=None,
                           requested_evidence_kind=None):
    """Independently verify a prebuilt C13 lead-fit ledger.

    Production authority requires a trusted ``ledger_verifier`` that resolves
    the exact same inputs from a retained source.  The resolved cases are run
    through the shared C13 producer (``ledger_from_cases``) so membership, PIT
    inputs, forecast/distribution hashes, scoring policy, timestamped
    appearance/timing evidence and source disposition are all recomputed rather
    than read from the supplied ledger's flags.  The validated ledger identity
    exported for D10b never confers holdout/release authority.
    """
    cutoff = normalize_cutoff(fit_cutoff, "fitCutoff")
    available = parse_availability(available_at, "availableAt")
    if available is None:
        raise ValueError("availableAt is required")
    if available["_dt"] < cutoff["_dt"]:
        raise ValueError("availableAt cannot precede fitCutoff")
    reasons, _details = _validate_supplied_ledger_structure(
        ledger, model_version=model_version, scoring_version=scoring_version,
        fit_cutoff=cutoff, available_at=available,
        scoring_weights=scoring_weights, league=league)
    verification = {
        "verificationVersion": SUPPLIED_LEDGER_VERIFICATION_VERSION,
        "verified": False,
        "verificationMethod": None,
        "sourceId": None,
        "sourceVerifier": None,
        "resolvedInputsFromSource": False,
        "membershipRecomputed": False,
        "pitRecomputed": False,
        "appearanceTimingVerified": False,
        "forecastHashesVerified": False,
        "scoringVerified": False,
        "cutoffAndScopeVerified": False,
        "sourceDispositionRecomputed": False,
        "holdoutAuthority": False,
        "holdoutVerified": False,
        "releaseRequired": True,
        "activationAllowed": False,
        "reasons": list(reasons),
        "blockers": list(reasons),
    }
    if reasons:
        return {"verified": False, "reasons": reasons, "blockers": list(reasons),
                "resolvedLedger": None, "identity": None,
                "verification": verification}
    if not callable(ledger_verifier):
        code = "suppliedLedgerIndependentVerificationRequired"
        verification["reasons"] = [code]
        verification["blockers"] = [code]
        return {"verified": False, "reasons": [code], "blockers": [code],
                "resolvedLedger": None, "identity": None,
                "verification": verification}
    binding = {
        "verificationVersion": SUPPLIED_LEDGER_VERIFICATION_VERSION,
        "ledger": ledger,
        "ledgerHash": ledger.get("ledgerHash"),
        "membershipDigest": digest(ledger.get("membership") or {}),
        "modelVersion": str(model_version),
        "scoringVersion": str(scoring_version),
        "fitCutoff": cutoff["boundary"],
        "availableAt": available["value"],
        "scoringWeights": copy.deepcopy(scoring_weights),
        "scoringWeightsHash": (scoring_weights_hash(scoring_weights)
                               if scoring_weights is not None else None),
        "league": str(league) if league is not None else None,
        "requestedEvidenceKind": requested_evidence_kind,
        "authoritativeCaseIds": [entry.get("caseId")
                                 for entry in ledger.get("authoritativeEntries") or []
                                 if isinstance(entry, dict)],
        "authoritativeEntryHashes": [entry.get("entryHash")
                                     for entry in ledger.get("authoritativeEntries") or []
                                     if isinstance(entry, dict)],
    }
    try:
        verifier_result = ledger_verifier(binding)
    except Exception as error:  # noqa: BLE001 - verifier failure fails closed
        code = "suppliedLedgerVerifierError"
        verification["reasons"] = [code]
        verification["blockers"] = [code]
        verification["verifierError"] = f"{type(error).__name__}: {error}"
        return {"verified": False, "reasons": [code], "blockers": [code],
                "resolvedLedger": None, "identity": None,
                "verification": verification}
    if isinstance(verifier_result, bool):
        verifier_result = {"verified": verifier_result}
    if not isinstance(verifier_result, dict):
        verifier_result = {"verified": False, "reason": "invalid verifier result"}
    if verifier_result.get("verified") is not True:
        code = "suppliedLedgerVerifierRefused"
        errors = [str(item) for item in (verifier_result.get("errors") or [])]
        reasons = [code] + [item for item in errors if item]
        verification["reasons"] = sorted(set(reasons))
        verification["blockers"] = sorted(set(reasons))
        if verifier_result.get("reason"):
            verification["reason"] = str(verifier_result.get("reason"))
        return {"verified": False, "reasons": verification["reasons"],
                "blockers": verification["blockers"],
                "resolvedLedger": None, "identity": None,
                "verification": verification}
    resolved_cases = verifier_result.get("resolvedCases")
    if not isinstance(resolved_cases, list) or not resolved_cases:
        code = "suppliedLedgerResolvedInputsMissing"
        verification["reasons"] = [code]
        verification["blockers"] = [code]
        return {"verified": False, "reasons": [code], "blockers": [code],
                "resolvedLedger": None, "identity": None,
                "verification": verification}
    verifier_reason = str(verifier_result.get("reason")
                          or DEFAULT_LEDGER_VERIFIER_REASON)
    combined_verifier = _combined_source_verifier(source_verifier, verifier_reason)
    try:
        resolved = ledger_from_cases(
            resolved_cases, model_version=model_version,
            scoring_version=scoring_version, fit_cutoff=cutoff,
            available_at=available, scoring_weights=scoring_weights,
            league=league, diagnostic_mode=False, validation_mode="production",
            source_verifier=combined_verifier,
            requested_evidence_kind=requested_evidence_kind)
    except Exception as error:  # noqa: BLE001 - resolved source fails closed
        code = "suppliedLedgerResolvedSourceNotAuthoritative"
        verification["reasons"] = [code]
        verification["blockers"] = [code]
        verification["resolvedError"] = f"{type(error).__name__}: {error}"
        return {"verified": False, "reasons": [code], "blockers": [code],
                "resolvedLedger": None, "identity": None,
                "verification": verification}
    resolved_authoritative = bool(
        resolved.get("authoritativeEligible") is True
        and resolved.get("diagnosticOnly") is False
        and resolved.get("structuralValidationOnly") is False
        and resolved.get("evidenceKind") == "real"
        and resolved.get("validationMode") == "production"
        and resolved.get("diagnosticMode") is False
        and list(resolved.get("authoritativeEntries") or [])
        and not resolved.get("blockers") and not resolved.get("markers"))
    disposition = resolved.get("evidenceDispositionFull") or {}
    disposition_view = _ledger_disposition_view(disposition)
    if not resolved_authoritative or disposition_view["authoritativeEligible"] is not True \
            or disposition_view["sourceVerificationVerified"] is not True \
            or not disposition_view["sourceVerificationForAuthority"]:
        blockers = sorted(set(
            list(resolved.get("blockers") or [])
            + list(disposition.get("blockerCodes") or [])
            + ["suppliedLedgerResolvedSourceNotAuthoritative"]))
        verification["reasons"] = blockers
        verification["blockers"] = blockers
        verification["resolvedSourceReasons"] = copy.deepcopy(
            resolved.get("reasonCounts") or {})
        return {"verified": False, "reasons": blockers, "blockers": blockers,
                "resolvedLedger": None, "identity": None,
                "verification": verification}
    compare_reasons = _compare_supplied_and_resolved(ledger, resolved)
    if compare_reasons:
        verification["reasons"] = compare_reasons
        verification["blockers"] = compare_reasons
        return {"verified": False, "reasons": compare_reasons,
                "blockers": compare_reasons, "resolvedLedger": None,
                "identity": None, "verification": verification}
    method = str(verifier_result.get("method") or "ledger_verifier_resolved_cases")
    source_id = str(verifier_result.get("sourceId")
                    or verifier_result.get("source")
                    or verifier_result.get("verifier")
                    or "independent_ledger_verifier")
    identity_verification = {
        "verificationVersion": SUPPLIED_LEDGER_VERIFICATION_VERSION,
        "verified": True,
        "method": method,
        "sourceId": source_id,
        "sourceVerifier": ("external_source_verifier+ledger_verifier"
                           if source_verifier is not None else "ledger_verifier"),
        "resolvedInputsFromSource": True,
        "membershipRecomputed": True,
        "pitRecomputed": True,
        "appearanceTimingVerified": True,
        "forecastHashesVerified": True,
        "scoringVerified": True,
        "cutoffAndScopeVerified": True,
        "sourceDispositionRecomputed": True,
        "holdoutAuthority": False,
        "holdoutVerified": False,
        "releaseRequired": True,
        "activationAllowed": False,
    }
    weights_hash = scoring_weights_hash(scoring_weights) \
        if scoring_weights is not None else None
    if weights_hash is None:
        hashes = {((entry.get("scorePolicy") or {}).get("scoringWeightsHash"))
                  for entry in resolved.get("authoritativeEntries") or []
                  if isinstance(entry, dict)}
        hashes.discard(None)
        if len(hashes) == 1:
            weights_hash = next(iter(hashes))
    identity_core = {
        "identityVersion": VALIDATED_LEDGER_IDENTITY_VERSION,
        "ledgerVersion": resolved.get("ledgerVersion"),
        "contractVersion": resolved.get("contractVersion"),
        "productVersion": resolved.get("productVersion"),
        "cdfVersion": resolved.get("cdfVersion"),
        "fitManifestVersion": resolved.get("fitManifestVersion"),
        "modelVersion": str(model_version),
        "scoringVersion": str(scoring_version),
        "league": str(league) if league is not None else None,
        "scoringWeightsHash": weights_hash,
        "fitCutoff": cutoff["boundary"],
        "fitCutoffSemantics": cutoff["semantics"],
        "fitCutoffDateOnly": bool(cutoff["dateOnly"]),
        "availableAt": available["value"],
        "maxInputAvailability": resolved.get("maxInputAvailability"),
        "ledgerHash": resolved.get("ledgerHash"),
        "membershipDigest": digest(resolved.get("membership") or {}),
        "ledgerMembershipDigest": digest(resolved.get("membership") or {}),
        "membership": copy.deepcopy(resolved.get("membership") or {}),
        "counts": copy.deepcopy(resolved.get("counts") or {}),
        "consumedMemberCount": len(resolved.get("authoritativeEntries") or []),
        "consumedCaseIds": sorted(
            entry.get("caseId") for entry in resolved.get("authoritativeEntries") or []
            if isinstance(entry, dict)),
        "consumedEntryHashes": sorted(
            entry.get("entryHash") for entry in resolved.get("authoritativeEntries") or []
            if isinstance(entry, dict)),
        "consumedOutcomeKeys": sorted({
            entry.get("outcomeKey") for entry in resolved.get("authoritativeEntries") or []
            if isinstance(entry, dict) and entry.get("outcomeKey")}),
        "evidenceKind": "real",
        "sourceDisposition": {
            "evidenceKind": "real",
            "authoritativeEligible": True,
            "diagnosticOnly": False,
            "structuralValidationOnly": False,
            "syntheticOnly": False,
            "notRealEvidence": False,
            "fixtureOnly": False,
            "conflict": False,
            "blockerCodes": [],
            "markerNames": [],
            "sourceVerificationVerified": True,
            "sourceVerificationForAuthority": True,
        },
        "verification": copy.deepcopy(identity_verification),
        "holdoutAuthority": False,
        "holdoutVerified": False,
        "releaseRequired": True,
        "activationAllowed": False,
    }
    identity = dict(identity_core)
    identity["identityHash"] = digest(identity_core)
    verification = {
        **identity_verification,
        "verified": True,
        "reasons": [],
        "blockers": [],
    }
    return {
        "verified": True,
        "reasons": [],
        "blockers": [],
        "resolvedLedger": resolved,
        "identity": identity,
        "verification": verification,
    }


def validated_ledger_identity_valid(identity, *, ledger_hash=None,
                                    membership_digest=None, model_version=None,
                                    scoring_version=None, fit_cutoff=None,
                                    available_at=None):
    if not isinstance(identity, dict):
        return False, "validated_ledger_identity_missing"
    if identity.get("identityVersion") != VALIDATED_LEDGER_IDENTITY_VERSION:
        return False, "validated_ledger_identity_version"
    if identity.get("verification", {}).get("verified") is not True or \
            identity.get("verification", {}).get("holdoutAuthority") is not False:
        return False, "validated_ledger_identity_unverified"
    if identity.get("holdoutAuthority") is not False \
            or identity.get("holdoutVerified") is not False \
            or identity.get("releaseRequired") is not True \
            or identity.get("activationAllowed") is not False:
        return False, "validated_ledger_identity_authority"
    core = {key: value for key, value in identity.items()
            if key != "identityHash"}
    if identity.get("identityHash") != digest(core):
        return False, "validated_ledger_identity_hash"
    if ledger_hash is not None and identity.get("ledgerHash") != ledger_hash:
        return False, "validated_ledger_identity_ledger_hash"
    if membership_digest is not None \
            and identity.get("membershipDigest") != membership_digest \
            and identity.get("ledgerMembershipDigest") != membership_digest:
        return False, "validated_ledger_identity_membership_digest"
    if model_version is not None \
            and str(identity.get("modelVersion")) != str(model_version):
        return False, "validated_ledger_identity_scope"
    if scoring_version is not None \
            and str(identity.get("scoringVersion")) != str(scoring_version):
        return False, "validated_ledger_identity_scope"
    if fit_cutoff is not None and identity.get("fitCutoff") != fit_cutoff:
        return False, "validated_ledger_identity_cutoff"
    if available_at is not None and identity.get("availableAt") != available_at:
        return False, "validated_ledger_identity_cutoff"
    return True, None


# ---------------------------------------------------------------------------
# Database saved-revision ledger builder


def _completion_check_for(db, game, player, as_of_iso, *, final_resolution=None):
    if final_resolution is None:
        from . import final_resolution
    raw = None
    if hasattr(final_resolution, "completion_check_at"):
        try:
            raw = final_resolution.completion_check_at(
                db, game, player, as_of_iso)
        except Exception:
            raw = None
    if raw is None and hasattr(final_resolution, "final_completion_at"):
        try:
            raw = final_resolution.final_completion_at(
                db, game, player, as_of_iso)
        except Exception:
            raw = None
    return _normalize_completion(raw, fit_cutoff_dt=parse_timestamp(
        as_of_iso, "asOf")) if raw is not None else None


def _resolve_outcome_for_db(db, revision, *, fit_cutoff, scoring_weights,
                            weights_valid, scoring_version_value, model_version):
    """Resolve C09/C10a-style outcome evidence as of the exact fit cutoff."""
    from . import final_resolution
    cutoff_iso = fit_cutoff["boundary"]
    game = str(revision["game"])
    player = str(revision["player"])
    source = "appearance_revisions"
    appearance_res = final_resolution.resolve_appearance_at(
        db, [game], player, cutoff_iso)
    if appearance_res.get("status") != "available":
        return {
            "missingOutcome": True,
            "reason": "missingFinal",
            "appearanceResolution": {
                "status": appearance_res.get("status"),
                "reason": appearance_res.get("resolutionReason"),
                "futureUnknown": appearance_res.get("futureUnknown"),
                "expired": appearance_res.get("expired"),
            },
        }
    body = appearance_res.get("appearance") or {}
    known_from_raw = appearance_res.get("knownFrom")
    known_from = parse_availability(known_from_raw, "knownFrom") if known_from_raw else None
    known_until_raw = appearance_res.get("knownUntil")
    known_until = _iso_utc(known_until_raw, "knownUntil") if known_until_raw else None
    if appearance_res.get("legacyBlank") or not known_from_raw:
        availability_quality = "blank"
        known_for_classifier = None
    elif known_from and known_from["dateOnly"]:
        availability_quality = "date_only"
        known_for_classifier = known_from["value"]
    elif known_from:
        availability_quality = "explicit"
        known_for_classifier = known_from["value"]
    else:
        availability_quality = "invalid"
        known_for_classifier = None
    source_body = appearance_res.get("source") or source
    classification = grading_evidence.classify(
        body, scoring_weights=scoring_weights,
        source=source_body, known_from=known_for_classifier,
        known_until=known_until)
    summary = grading_evidence.evidence_summary(classification)
    completion = _completion_check_for(
        db, game, player, cutoff_iso, final_resolution=final_resolution)
    outcome_day = _nonempty_str(body.get("date")) or _nonempty_str(revision.get("date"))
    body_game = _nonempty_str(body.get("game"))
    body_player = _nonempty_str(body.get("player"))
    identity_ok = ((not body_game or body_game == game)
                   and (not body_player or body_player == player))
    result_state = summary.get("resultState")
    scoring_status = summary.get("scoringEvidenceStatus")
    grade_avail = summary.get("gradeAvailability")
    discipline_required = bool(summary.get("disciplineRequired"))
    discipline_verified = summary.get("disciplineVerified")
    label_status = "unavailable"
    label_eligibility = "unavailable"
    authoritative_value = summary.get("authoritativeFpts")
    provisional_value = summary.get("provisionalFpts")
    computed_value = summary.get("computedFpts")
    reason = summary.get("scoringReason") or summary.get("reason") or (
        summary.get("reasons") or [None])[0]
    # Consume the canonical C09 grading-evidence resolver when present; the
    # local composition above remains a compatible fallback for frozen tracks.
    contract_resolution = None
    if hasattr(final_resolution, "resolve_grading_evidence_at"):
        try:
            contract_resolution = final_resolution.resolve_grading_evidence_at(
                db, game_ids=[game], requested_game_id=game, player_id=player,
                as_of=cutoff_iso, scoring_weights=scoring_weights)
        except Exception:
            contract_resolution = None
    if isinstance(contract_resolution, dict):
        contract_appearance = contract_resolution.get("appearance")
        if isinstance(contract_appearance, dict):
            if contract_appearance.get("revisionId"):
                appearance_res = {**appearance_res,
                                  "revisionId": contract_appearance.get("revisionId")}
            if contract_appearance.get("bodySha256"):
                appearance_res = {**appearance_res,
                                  "bodySha256": contract_appearance.get("bodySha256")}
        contract_evidence = contract_resolution.get("evidence")
        if isinstance(contract_evidence, dict):
            for key in ("missingInputs", "invalidInputs", "reasons"):
                if contract_evidence.get(key) is not None:
                    summary[key] = contract_evidence.get(key)
        if contract_resolution.get("resultState") is not None:
            result_state = contract_resolution.get("resultState")
        if contract_resolution.get("gradeAvailability") is not None:
            grade_avail = contract_resolution.get("gradeAvailability")
        if contract_resolution.get("scoringEvidenceStatus") is not None:
            scoring_status = contract_resolution.get("scoringEvidenceStatus")
        if "authoritativeFpts" in contract_resolution:
            authoritative_value = contract_resolution.get("authoritativeFpts")
        if "provisionalFpts" in contract_resolution:
            provisional_value = contract_resolution.get("provisionalFpts")
        if "computedFpts" in contract_resolution:
            computed_value = contract_resolution.get("computedFpts")
        if contract_resolution.get("scoringEvidenceReason") is not None:
            reason = contract_resolution.get("scoringEvidenceReason")
        elif contract_resolution.get("reason") is not None:
            reason = contract_resolution.get("reason")
        if (contract_resolution.get("gradingAllowed") is False
                or contract_resolution.get("blockKind") in {"pending", "unavailable"}
                or contract_resolution.get("mismatch")):
            label_status = ("pending" if contract_resolution.get("blockKind") == "pending"
                            else "unavailable")
            label_eligibility = (contract_resolution.get("reason")
                                 or "pending_final_completion")
            if completion is None:
                completion = {
                    "checked": True, "present": True, "verifiedFinal": False,
                    "blocksScoring": True,
                    "eligibleForGrading": False,
                    "blockKind": contract_resolution.get("blockKind"),
                    "completionState": "pending_other",
                    "reason": contract_resolution.get("reason"),
                    "finalKnownFrom": None, "finalSource": None,
                    "finalRevision": None, "stateRevision": None,
                    "legacy": None, "legacyAbsent": None,
                    "failedRefetchFallback": None, "playerCoverage": None,
                }
            else:
                completion = {**completion, "blocksScoring": True,
                              "eligibleForGrading": False,
                              "reason": completion.get("reason")
                              or contract_resolution.get("reason")}
    # C09 integration: legacy absence of explicit final-coverage evidence is
    # allowed for historical scorecard/EOD consumers with a legacy label, but
    # the lead-fit contract still requires observed completion evidence;
    # legacy-absent rows remain explicitly pending/unsupported here.
    if completion is not None and (
            completion.get("legacyAbsent")
            or not completion.get("checked")
            or not completion.get("present")):
        completion = {
            **completion,
            "blocksScoring": True,
            "eligibleForGrading": False,
            "completionState": "pending_completion",
            "reason": (completion.get("reason")
                       or "verified_completion_not_yet_observed"),
        }
    if completion is not None and (completion.get("blocksScoring")
                                  or completion.get("eligibleForGrading") is False):
        label_status = "pending"
        label_eligibility = "pending_final_completion"
        reason = completion.get("reason") or "verified_completion_not_yet_observed"
    elif not identity_ok:
        label_status = "unavailable"
        label_eligibility = "unavailable_corrupt_contradictory"
        reason = "OUTCOME_IDENTITY_MISMATCH"
    elif result_state == "verified_dnp":
        label_status = "excluded_nonappearance"
        label_eligibility = "excluded_nonappearance"
    elif result_state in {"unknown_incomplete", "missing_final"}:
        label_status = "pending"
        label_eligibility = "pending_unknown_incomplete"
    elif result_state == "corrupt_contradictory":
        label_status = "unavailable"
        label_eligibility = "unavailable_corrupt_contradictory"
    elif result_state == "verified_played":
        if scoring_status == "provisional_unverified_discipline" or (
                discipline_required and discipline_verified is not True):
            label_status = "provisional"
            label_eligibility = "provisional_diagnostic"
            reason = "DISCIPLINE_UNVERIFIED_REQUIRED"
        elif grade_avail == "authoritative" and authoritative_value is not None:
            if availability_quality == "explicit":
                label_status = "authoritative"
                label_eligibility = "authoritative"
            else:
                label_status = "legacy_diagnostic"
                label_eligibility = "legacy_diagnostic"
        else:
            label_status = "unavailable"
            label_eligibility = "unavailable_scoring_evidence"
    return {
        "missingOutcome": False,
        "appearance": body,
        "outcomeBody": body,
        "outcomeRevisionId": (appearance_res.get("revisionId")
                              or f"appearance:{game}:{player}:{appearance_res.get('knownFrom')}"),
        "outcomeRevisionHash": appearance_res.get("bodySha256"),
        "knownFrom": appearance_res.get("knownFrom"),
        "knownUntil": appearance_res.get("knownUntil"),
        "labelAvailableAt": (known_from["value"] if known_from and not known_from["dateOnly"]
                             else None),
        "availabilityQuality": availability_quality,
        "legacyBlank": bool(appearance_res.get("legacyBlank")),
        "source": source_body,
        "completionCheck": completion,
        "classificationEvidence": summary,
        "resultState": result_state,
        "gradeAvailability": grade_avail,
        "scoringEvidenceStatus": scoring_status,
        "scoringReason": reason,
        "disciplineRequired": discipline_required,
        "disciplineVerified": discipline_verified,
        "authoritativeFpts": authoritative_value,
        "provisionalFpts": provisional_value,
        "computedFpts": computed_value,
        "labelStatus": label_status,
        "labelEligibility": label_eligibility,
        "outcomeDate": outcome_day,
    }


def _build_lead_fit_cases_from_db(db, league, *, model_version, scoring_version,
                                  fit_cutoff, available_at, scoring_weights=None,
                                  roster=None, revision_limit=None,
                                  requested_evidence_kind=None):
    from . import scorecard

    cutoff = normalize_cutoff(fit_cutoff, "fitCutoff")
    available = parse_availability(available_at, "availableAt")
    if available is None:
        raise ValueError("availableAt is required")
    if available["_dt"] < cutoff["_dt"]:
        raise ValueError("availableAt cannot precede fitCutoff")
    revisions = scorecard._all_revisions(db, str(league), roster)
    if revision_limit is not None:
        revisions = revisions[:int(revision_limit)]
    input_recorded_at = {}
    try:
        for row in db.execute(
                """SELECT player,game,scoring_version,model_version,issued_at,recorded_at
                   FROM scorecard_inputs WHERE league=?""", (str(league),)):
            input_recorded_at[(str(row[0]), str(row[1]), str(row[2]),
                               str(row[3]), str(row[4]))] = row[5]
    except Exception:
        input_recorded_at = {}
    cases = []
    pre_ledger = {
        "revisionCount": len(revisions),
        "missingDistribution": 0,
        "missingOutcome": 0,
        "missingSchedule": 0,
        "latePublicationExcluded": 0,
    }
    for revision in revisions:
        game = str(revision["game"])
        player = str(revision["player"])
        publication_reason = scorecard._publication_availability_exclusion(
            revision)
        if publication_reason:
            pre_ledger["latePublicationExcluded"] += 1
            continue
        revision_model = _nonempty_str(revision.get("modelVersion"))
        revision_scoring = _nonempty_str(revision.get("scoringVersion"))
        weights = revision.get("scoringWeights")
        if not isinstance(weights, dict):
            weights = None
        fit_weights = scoring_weights if scoring_weights is not None else weights
        # Distribution: exact raw draws, exact compact histogram, or retained
        # matching snapshot draws.  No quantile-only approximation is allowed.
        distribution = scorecard._distribution_from_revision(db, revision)
        draws = None
        distribution_source = distribution.get("source")
        if distribution_source in {"draws", "snapshot"} and distribution.get("draws") is not None:
            draws = [float(value) for value in np.sort(
                np.asarray(distribution["draws"], dtype=float))]
        elif distribution_source == "histogram" and isinstance(
                distribution.get("evidence"), dict):
            draws = _histogram_draws(distribution["evidence"])
            if draws is not None:
                draws = sorted(draws)
        if draws is None:
            pre_ledger["missingDistribution"] += 1
            draws_payload = None
        else:
            draws_payload = draws
        distribution_hash_value = distribution_hash(draws_payload) if draws_payload else None
        # Schedule timing as of exact fit cutoff (no supplied authority flag).
        issued_raw = revision.get("issuedAt")
        saved = {
            "date": revision.get("savedDate", revision.get("date")),
            "week": revision.get("savedWeek", revision.get("week")),
            "tipoff": revision.get("savedTipoff", revision.get("tipoff")),
            "weekAssignmentSource": revision.get("weekAssignmentSource"),
            "weekAssignmentVerified": bool(revision.get("weekAssignmentVerified", False)),
        }
        issue_timing = None
        grading_timing = None
        try:
            issued_dt = parse_timestamp(issued_raw, "issuedAt")
            issue_res = schedule_model.resolve_game(
                db, str(league), game, cutoff=issued_dt.isoformat(),
                saved=saved, actual=False)
            grade_res = schedule_model.resolve_game(
                db, str(league), game, saved=saved, actual=True,
                as_of=cutoff["boundary"])
            issue_timing = _timing_from_resolution(issue_res)
            grading_timing = _timing_from_resolution(grade_res)
        except Exception:
            pre_ledger["missingSchedule"] += 1
            issue_timing = None
            grading_timing = None
        forecast_revision_id = _nonempty_str(
            revision.get("forecastId")) or (
            "forecast:" + digest({
                "league": str(league), "roster": str(revision.get("roster")),
                "player": player, "game": game,
                "issuedAt": revision.get("issuedAt"),
                "modelVersion": revision_model,
                "scoringVersion": revision_scoring,
                "distributionHash": distribution_hash_value,
            })[:24])
        # Outcome evidence as of exact fit cutoff.
        weights_for_outcome = fit_weights
        outcome = None
        if revision_model == str(model_version) and revision_scoring == str(scoring_version):
            try:
                outcome = _resolve_outcome_for_db(
                    db, revision, fit_cutoff=cutoff,
                    scoring_weights=weights_for_outcome,
                    weights_valid=bool(weights_for_outcome),
                    scoring_version_value=revision_scoring,
                    model_version=revision_model)
            except Exception as error:  # noqa: BLE001 - classify as unavailable
                outcome = {"missingOutcome": True,
                           "reason": f"OUTCOME_RESOLUTION_ERROR:{type(error).__name__}"}
        else:
            outcome = {"missingOutcome": True, "reason": "identity_not_evaluated"}
        if outcome.get("missingOutcome"):
            pre_ledger["missingOutcome"] += 1
        outcome_day = (outcome or {}).get("outcomeDate") or revision.get("date")
        schedule_day = None
        if grading_timing is not None:
            schedule_day = grading_timing.get("date") or None
        case_target_day = schedule_day or outcome_day
        forecast_recorded = input_recorded_at.get((
            player, game, str(revision_scoring), str(revision_model),
            str(revision.get("issuedAt"))))
        case = {
            "evidenceKind": requested_evidence_kind,
            "league": str(league),
            "roster": str(revision.get("roster")) if revision.get("roster") is not None else None,
            "player": player,
            "game": game,
            "targetDate": case_target_day,
            "date": case_target_day,
            "week": (revision.get("week")
                     if grading_timing is None or grading_timing.get("week") is None
                     else grading_timing.get("week")),
            "modelVersion": revision_model,
            "scoringVersion": revision_scoring,
            "scoringWeights": weights_for_outcome,
            "forecastRevisionId": forecast_revision_id,
            "forecastBasis": revision.get("forecastBasis"),
            "draws": draws_payload,
            "distributionSource": distribution_source,
            "drawsExpired": bool(revision.get("drawsExpired")),
            "source": "saved_revision_db",
            "issuedAt": revision.get("issuedAt"),
            "publishedAt": (revision.get("publicationAvailability") or {}).get(
                "publishedAt"),
            "availableAt": (revision.get("publicationAvailability") or {}).get(
                "availableAt"),
            "availabilityBasis": (revision.get("publicationAvailability") or {}).get(
                "availabilityBasis"),
            "publicationAvailabilityVerified": bool(
                (revision.get("publicationAvailability") or {}).get(
                    "availabilityVerified")),
            "publicationAvailability": dict(
                revision.get("publicationAvailability") or {}),
            "tipoff": (grading_timing.get("tipoff") if grading_timing else
                       revision.get("tipoff")),
            "leadHours": revision.get("leadHours"),
            "bucket": revision.get("leadBucket") or revision.get("leadHoursField"),
        }
        if distribution_hash_value:
            case["distributionHash"] = distribution_hash_value
        if grading_timing is not None:
            case["timingEvidence"] = {
                "timingStatus": grading_timing.get("timingStatus"),
                "timingVerified": grading_timing.get("timingVerified"),
                "tipoffSource": grading_timing.get("tipoffSource"),
                "scheduleRevisionId": grading_timing.get("scheduleRevisionId"),
                "scheduleRevisionSource": grading_timing.get("scheduleRevisionSource"),
                "scheduleRevisionKnownFrom": grading_timing.get(
                    "scheduleRevisionKnownFrom"),
                "tipoff": grading_timing.get("tipoff"),
                "issuedAt": revision.get("issuedAt"),
                "issueTimingStatus": (issue_timing or {}).get("timingStatus"),
                "issueTipoff": (issue_timing or {}).get("tipoff"),
                "rescheduled": bool((issue_timing or {}).get("rescheduled")
                                    or (grading_timing or {}).get("rescheduled")),
            }
            case["scheduleRevisionId"] = grading_timing.get("scheduleRevisionId")
            case["scheduleRevisionSource"] = grading_timing.get("scheduleRevisionSource")
            case["scheduleRevisionKnownFrom"] = grading_timing.get(
                "scheduleRevisionKnownFrom")
            case["timingStatus"] = None  # derived from proof, never supplied
        if outcome and not outcome.get("missingOutcome"):
            case.update({
                "outcomeKnownAt": _outcome_availability_value(outcome),
                "labelAvailableAt": _outcome_availability_value(outcome),
                "outcomeRevisionId": outcome.get("outcomeRevisionId"),
                "outcomeRevisionHash": outcome.get("outcomeRevisionHash"),
                "labelRevisionId": outcome.get("outcomeRevisionId"),
                "labelRevisionHash": outcome.get("outcomeRevisionHash"),
                "completionCheck": outcome.get("completionCheck"),
                "resultState": outcome.get("resultState"),
                "gradeAvailability": outcome.get("gradeAvailability"),
                "scoringEvidenceStatus": outcome.get("scoringEvidenceStatus"),
                "scoringReason": outcome.get("scoringReason"),
                "disciplineRequired": outcome.get("disciplineRequired"),
                "disciplineVerified": outcome.get("disciplineVerified"),
                "authoritativeFpts": outcome.get("authoritativeFpts"),
                "provisionalFpts": outcome.get("provisionalFpts"),
                "computedFpts": outcome.get("computedFpts"),
                "labelStatus": outcome.get("labelStatus"),
                "labelEligibility": outcome.get("labelEligibility"),
                "missingInputs": list((outcome.get("classificationEvidence") or {}).get(
                    "missingInputs") or []),
                "invalidInputs": list((outcome.get("classificationEvidence") or {}).get(
                    "invalidInputs") or []),
                "authoritative": outcome.get("labelStatus") == "authoritative",
                "labelContractVersion": "c10a-target-label-1",
                "caseLabelContractVersion": "c10a-case-label-1",
                "outcomeIdentity": {
                    "game": (outcome.get("outcomeBody") or {}).get("game") or game,
                    "player": (outcome.get("outcomeBody") or {}).get("player") or player,
                    "date": outcome_day,
                },
                "outcomeBody": outcome.get("outcomeBody"),
            })
            if outcome.get("labelStatus") == "authoritative":
                case["authoritativeFpts"] = outcome.get("authoritativeFpts")
            # C10a-style cutoff metadata reflects this exact call cutoff.
            case["fitInformationCutoff"] = cutoff["boundary"]
            case["fitInformationCutoffDateOnly"] = bool(cutoff["dateOnly"])
            case["fitInformationCutoffAuthoritative"] = not bool(cutoff["dateOnly"])
        if forecast_recorded:
            case["forecastAvailableAt"] = forecast_recorded
        # Compute immutable forecast revision hash from the revision content.
        case["forecastRevisionHash"] = forecast_revision_hash({
            "league": case.get("league"), "roster": case.get("roster"),
            "player": player, "game": game, "targetDate": case_target_day,
            "issuedAt": case.get("issuedAt"), "tipoff": case.get("tipoff"),
            "modelVersion": revision_model, "scoringVersion": revision_scoring,
            "scoringWeights": weights_for_outcome,
            "forecastRevisionId": forecast_revision_id,
            "forecastBasis": case.get("forecastBasis"),
            "distributionHash": distribution_hash_value,
            "sampleCount": len(draws_payload) if draws_payload else None,
        })
        case["timingStatus"] = None
        cases.append(case)
    return cases, pre_ledger, cutoff, available


def build_lead_fit_cases_from_db(db, league, *, model_version, scoring_version,
                                 fit_cutoff, available_at, scoring_weights=None,
                                 roster=None, revision_limit=None,
                                 requested_evidence_kind=None):
    """Resolve raw canonical lead-fit case inputs from a retained SQLite DB.

    Exposed so a trusted D10a ledger verifier can resolve the exact same
    inputs and replay them through the shared C13 producer.
    """
    cases, _pre_ledger, _cutoff, _available = _build_lead_fit_cases_from_db(
        db, league, model_version=model_version, scoring_version=scoring_version,
        fit_cutoff=fit_cutoff, available_at=available_at,
        scoring_weights=scoring_weights, roster=roster,
        revision_limit=revision_limit,
        requested_evidence_kind=requested_evidence_kind)
    return cases


def build_lead_fit_ledger_from_db(db, league, *, model_version, scoring_version,
                                  fit_cutoff, available_at, scoring_weights=None,
                                  roster=None, validation_mode="production",
                                  source_verifier=None, requested_evidence_kind=None,
                                  diagnostic_mode=False, revision_limit=None):
    """Build the canonical saved-revision lead-fit ledger from a SQLite DB.

    Reads scorecard saved revisions/snapshots, exact stored distribution
    evidence (draws/histogram/snapshot), verified schedule timing as of the
    exact fit cutoff, C09 completion and C10a-style verified label/scoring
    evidence.  No row is inferred authoritative from a supplied timing status.
    """
    cases, pre_ledger, cutoff, available = _build_lead_fit_cases_from_db(
        db, league, model_version=model_version, scoring_version=scoring_version,
        fit_cutoff=fit_cutoff, available_at=available_at,
        scoring_weights=scoring_weights, roster=roster,
        revision_limit=revision_limit,
        requested_evidence_kind=requested_evidence_kind)
    effective_requested = (requested_evidence_kind if requested_evidence_kind is not None
                           else ("real" if validation_mode == "production"
                                 and not diagnostic_mode else None))
    ledger = ledger_from_cases(
        cases, model_version=model_version, scoring_version=scoring_version,
        fit_cutoff=cutoff, available_at=available, scoring_weights=scoring_weights,
        league=str(league), diagnostic_mode=diagnostic_mode,
        validation_mode=validation_mode, source_verifier=source_verifier,
        requested_evidence_kind=effective_requested)
    ledger["source"] = "saved_revision_db"
    ledger["preLedgerCounts"] = pre_ledger
    ledger["league"] = str(league)
    ledger["roster"] = roster
    return ledger


def _outcome_availability_value(outcome):
    """Return the exact recorded outcome availability timestamp or None.

    Date-only/blank legacy availability is not promoted to an authoritative
    timestamp here; C10a treats blank as null and date-only conservatively.
    """
    if not isinstance(outcome, dict):
        return None
    known = outcome.get("labelAvailableAt")
    if known:
        return known
    raw = outcome.get("knownFrom")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    parsed = parse_availability(raw, "knownFrom")
    if parsed is None or parsed["dateOnly"]:
        # Keep conservative date-only boundary visible as availability, but
        # labelStatus is legacy_diagnostic in the outcome resolver.
        return parsed["boundary"] if parsed is not None else None
    return parsed["value"]


def _timing_from_resolution(resolution):
    resolution = resolution or {}
    effective = resolution.get("tipoff")
    saved = resolution.get("savedTipoff")
    verified = bool(resolution.get("verifiedTipoff") or resolution.get("timingVerified"))
    unresolved = bool(resolution.get("rescheduleUnresolved"))
    if unresolved and not verified:
        status = "unresolved"
    elif not effective:
        status = "unknown"
    elif verified:
        status = "verified_actual"
    else:
        status = "scheduled_fallback"
    return {
        "tipoff": _iso_utc(effective, "tipoff") if effective else None,
        "savedTipoff": _iso_utc(saved, "savedTipoff") if saved else None,
        "timingStatus": status,
        "timingVerified": status == "verified_actual",
        "scheduledFallback": status == "scheduled_fallback",
        "tipoffSource": ("verified_actual_start" if status == "verified_actual" else
                         "scheduled_time_fallback" if status == "scheduled_fallback"
                         else "missing"),
        "scheduleRevisionId": resolution.get("revisionId"),
        "scheduleRevisionSource": resolution.get("revisionSource"),
        "scheduleRevisionKnownFrom": resolution.get("revisionKnownFrom"),
        "date": resolution.get("date"),
        "week": resolution.get("week"),
        "rescheduled": bool(resolution.get("rescheduled", False)),
        "postponed": bool(resolution.get("postponed", False)),
    }


def build_lead_fit_ledger(db=None, league=None, *, cases=None, **kwargs):
    """Build a canonical ledger from a DB or from explicit case records."""
    if db is not None and not isinstance(db, (list, tuple)):
        return build_lead_fit_ledger_from_db(db, league, **kwargs)
    raw_cases = cases if cases is not None else (
        list(db) if isinstance(db, (list, tuple)) else [])
    return ledger_from_cases(raw_cases, **kwargs)
