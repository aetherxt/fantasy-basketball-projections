"""Lead-time empirical rank calibration for forecast score distributions.

Lead time is ``tipoff - issuedAt`` in UTC hours.  Three exact buckets are used:
``(0, 48)`` (``nearTip``), ``[48, 120)`` (``twoToFourDays``) and
``[120, infinity)`` (``fivePlusDays``).  Rest between games is deliberately not
part of this module.

The calibration family compares the existing pooled empirical rank map with
bucket-specific monotone rank maps shrunk toward that pooled map.  An optional
Gaussian kernel in log-lead space is provided as a development-time candidate.
Every map reweights complete simulated lines through their fantasy-score ranks;
no marginal quantile is edited directly.  Sparse or unverified buckets, missing
or unresolved tipoffs, rejected artifacts and inactive candidates fall back to
the pooled map with an explicit reason.

Task 5's corrected shared point-in-time origin/artifact harness is not present
in this frozen track.  :func:`build_origin_record` is the handoff seam: it
wraps a resolved issue-time origin and validates calibration artifact cutoffs.
Reconstructed history in :mod:`fantasy_projections.lead_calibration_replay` is
explicitly diagnostic until that harness is merged and rerun.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import date, datetime, time, timezone
from typing import Any, Callable, Iterable

import numpy as np

from . import lead_fit_evidence as evidence
from . import lead_release_evidence as release_evidence
from . import schedule as schedule_model
from .calibration import GRID, fit_map, pit, score_thresholds, weighted_draws

SCHEMA_VERSION = 2
KIND = "lead_time_rank_calibration"
VERSION_PREFIX = "lead-rank-v2"
PRODUCT_VERSION = evidence.PRODUCT_VERSION
CDF_VERSION = evidence.CDF_VERSION
EVIDENCE_CONTRACT_VERSION = evidence.CONTRACT_VERSION
LEDGER_VERSION = evidence.LEDGER_VERSION
FIT_MANIFEST_VERSION = evidence.FIT_MANIFEST_VERSION

# C14 handoff: fit artifacts are never directly activatable by a Boolean.
FALLBACK_ARTIFACT_DIAGNOSTIC = "ARTIFACT_DIAGNOSTIC_ONLY"
FALLBACK_ARTIFACT_NOT_AUTHORITATIVE = "ARTIFACT_REJECTED_NOT_AUTHORITATIVE"
FALLBACK_ARTIFACT_METADATA = "ARTIFACT_REJECTED_INVALID_EVIDENCE_METADATA"
FALLBACK_ARTIFACT_RELEASE_REQUIRED = "ARTIFACT_REJECTED_RELEASE_PROOF_REQUIRED"
FIT_STATUS_PENDING = "PENDING_AUTHORITATIVE_LEAD_OUTCOME_SUPPORT"
FIT_STATUS_DIAGNOSTIC = "diagnostic_test_mode"
FIT_STATUS_AUTHORITATIVE = "authoritative_fit_pending_release"

# Public ledger builders (C13 contract, consumed by C14 and readiness).
build_lead_fit_ledger = evidence.build_lead_fit_ledger
build_lead_fit_cases_from_db = evidence.build_lead_fit_cases_from_db
ledger_from_cases = evidence.ledger_from_cases
normalize_fit_cutoff = evidence.normalize_cutoff
verify_supplied_ledger = evidence.verify_supplied_ledger
VALIDATED_LEDGER_IDENTITY_VERSION = evidence.VALIDATED_LEDGER_IDENTITY_VERSION
MIN_BUCKET_EVIDENCE = 40
MIN_BUCKET_BLOCKS = 4
MIN_BUCKET_VERIFIED_CASES = 30
MIN_HOLDOUT_CASES = 150
MIN_HOLDOUT_BUCKET_CASES = 40
MIN_HOLDOUT_WEEK_BLOCKS = 4
MIN_HOLDOUT_DATE_BLOCKS = 6
MIN_TIMING_COVERAGE = 0.80
MIN_CONTINUOUS_ESS = 20.0
BOOTSTRAP_RESAMPLES = 1000
PRIOR_GRID = (50, 100, 200)
SHRINKAGE_GRID = (0.25, 0.50, 0.75, 1.0)
CONTINUOUS_BANDWIDTH_GRID = (0.25, 0.50, 1.0)
DEFAULT_PRIOR = 100
DEFAULT_SHRINKAGE = 0.50
DEFAULT_HYPERPARAMETERS = {
    "prior": DEFAULT_PRIOR,
    "shrinkage": DEFAULT_SHRINKAGE,
    "continuousBandwidth": None,
}

LEAD_BUCKETS = (
    {"key": "nearTip", "label": "Near tip (0 to 48 hours)",
     "minHours": 0.0, "maxHours": 48.0,
     "minExclusive": True, "maxInclusive": False},
    {"key": "twoToFourDays", "label": "2 to under 5 days (48 to 120 hours)",
     "minHours": 48.0, "maxHours": 120.0,
     "minExclusive": False, "maxInclusive": False},
    {"key": "fivePlusDays", "label": "5 or more days (120+ hours)",
     "minHours": 120.0, "maxHours": None,
     "minExclusive": False, "maxInclusive": False},
)
BUCKET_BY_KEY = {bucket["key"]: bucket for bucket in LEAD_BUCKETS}

TIMING_STATUSES = ("verified_actual", "scheduled_fallback", "unknown", "unresolved")

# Explicit, never silent fallback reasons.
FALLBACK_CANDIDATE_INACTIVE = "POOLED_BASELINE_ACTIVE_CANDIDATE"
FALLBACK_NO_ARTIFACT = "POOLED_BASELINE_ACTIVE_CANDIDATE"
FALLBACK_INVALID_LEAD = "INVALID_LEAD"
FALLBACK_MISSING_TIPOFF = "MISSING_OR_UNRESOLVED_TIPOFF"
FALLBACK_INVALID_TIMESTAMP = "INVALID_TIMESTAMP"
FALLBACK_SPARSE_BUCKET = "SPARSE_BUCKET"
FALLBACK_UNVERIFIED_TIMING = "UNVERIFIED_LEAD_TIMING"
FALLBACK_CONTINUOUS_SPARSE = "CONTINUOUS_KERNEL_SPARSE"
FALLBACK_NO_POOLED_MAP = "NO_POOLED_MAP"
FALLBACK_ARTIFACT_MODEL = "ARTIFACT_REJECTED_MODEL_MISMATCH"
FALLBACK_ARTIFACT_SCORING = "ARTIFACT_REJECTED_SCORING_MISMATCH"
FALLBACK_ARTIFACT_FUTURE = "ARTIFACT_REJECTED_FUTURE_ARTIFACT"
FALLBACK_ARTIFACT_CUTOFF = "ARTIFACT_REJECTED_FIT_CUTOFF"
FALLBACK_ARTIFACT_INVALID = "ARTIFACT_INVALID"
FALLBACK_ARTIFACT_KEY = "ARTIFACT_REJECTED_KEY_MISMATCH"
FALLBACK_DIAGNOSTIC_ARTIFACT = "ARTIFACT_DIAGNOSTIC_ONLY"
FALLBACK_LEGACY_POINTER = "LEGACY_ARTIFACT_POINTER_UNVERIFIED"
FALLBACK_RELEASE_REQUIRED = "ARTIFACT_RELEASE_PROOF_REQUIRED"
FALLBACK_RELEASE_INVALID = "ARTIFACT_RELEASE_INVALID"
FALLBACK_RELEASE_MISMATCH = "ARTIFACT_RELEASE_MISMATCH"
FALLBACK_RELEASE_FUTURE = "ARTIFACT_RELEASE_NOT_KNOWN_AT_ORIGIN"
FALLBACK_RELEASE_CUTOFF = "ARTIFACT_RELEASE_CUTOFF_INVALID"
FALLBACK_RELEASE_EVIDENCE = "ARTIFACT_RELEASE_EVIDENCE_INVALID"
FALLBACK_RELEASE_EVIDENCE_UNVERIFIED = "ARTIFACT_RELEASE_EVIDENCE_UNVERIFIED"
FALLBACK_RELEASE_ARTIFACT = "ARTIFACT_RELEASE_ARTIFACT_MISSING"

# Research artifacts and deployment selections are separate persisted records.
RELEASE_SCHEMA_VERSION = 1
RELEASE_KIND = "lead_time_calibration_release"
RELEASE_PREFIX = "lead-release-v1"
RELEASE_INPUT_PREFIX = "lead_calibration_release"
SELECTION_INPUT_PREFIX = "lead_calibration_selection"
SELECTION_POINTER_KIND = "lead_calibration_selection_pointer"
RELEASE_DECISIONS = ("release", "release_approved", "approved")
INTERNAL_ARTIFACT_KEYS = ("_release", "_legacyPointer", "_releaseStatus")


def _canonical(value):
    def fallback(obj):
        return {"__non_json_type__": f"{type(obj).__module__}.{type(obj).__qualname__}"}

    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=fallback)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _parse_utc(value, label="timestamp"):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return schedule_model.parse_timestamp(value, label)


def _iso_utc(value, label="timestamp"):
    parsed = _parse_utc(value, label)
    return parsed.isoformat() if parsed is not None else None


def lead_hours(issued_at, tipoff):
    """Return UTC lead hours, or ``None`` when either timestamp is missing.

    Raises ``ValueError`` when a timestamp is present but lacks an explicit
    timezone or is not a valid ISO timestamp.
    """
    issued = _parse_utc(issued_at, "issuedAt")
    target = _parse_utc(tipoff, "tipoff")
    if issued is None or target is None:
        return None
    return (target - issued).total_seconds() / 3600.0


def lead_bucket(hours):
    """Return the exact bucket key for positive lead hours.

    Edges are ``0 < h < 48``, ``48 <= h < 120`` and ``h >= 120``.  Zero,
    negative, missing and non-finite leads are not assigned a bucket.
    """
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


def bucket_definition(key):
    bucket = BUCKET_BY_KEY.get(key)
    return dict(bucket) if bucket else None


def bucket_contains(key, hours):
    return lead_bucket(hours) == key


def _resolution_timing(resolution, *, issued_at=None, grade=False):
    resolution = resolution or {}
    saved_tipoff = resolution.get("savedTipoff")
    effective = resolution.get("tipoff")
    unresolved = bool(resolution.get("rescheduleUnresolved"))
    verified = bool(resolution.get("verifiedTipoff") or resolution.get("timingVerified"))
    if unresolved and not verified:
        status = "unresolved"
        effective = None if not resolution.get("verifiedTipoff") else resolution.get("verifiedTipoff")
    elif not effective:
        status = "unknown"
    elif verified:
        status = "verified_actual"
    else:
        status = "scheduled_fallback"
    lead = lead_hours(issued_at, effective) if issued_at is not None and effective else None
    bucket = lead_bucket(lead)
    return {
        "tipoff": _iso_utc(effective) if effective else None,
        "savedTipoff": _iso_utc(saved_tipoff) if saved_tipoff else None,
        "tipoffSource": resolution.get("tipoffSource") or (
            "verified_actual_start" if status == "verified_actual" else
            "scheduled_time_fallback" if status == "scheduled_fallback" else "missing"),
        "timingStatus": status,
        "timingVerified": status == "verified_actual",
        "scheduledFallback": status == "scheduled_fallback",
        "unknown": status == "unknown",
        "unresolved": status == "unresolved",
        "gradingEligible": bool(status in {"verified_actual", "scheduled_fallback"}),
        "leadHours": round(lead, 6) if lead is not None else None,
        "leadBucket": bucket,
        "scheduleRevisionId": resolution.get("revisionId"),
        "scheduleRevisionKnownFrom": resolution.get("revisionKnownFrom"),
        "scheduleRevisionSource": resolution.get("revisionSource"),
        "date": resolution.get("date"),
        "week": resolution.get("week"),
        "weekAssignmentSource": resolution.get("weekAssignmentSource"),
        "weekAssignmentVerified": bool(resolution.get("weekAssignmentVerified", False)),
        "rescheduleUnresolved": unresolved,
        "rescheduled": bool(resolution.get("rescheduled", False)),
        "postponed": bool(resolution.get("postponed", False)),
        "gradeTiming": bool(grade),
    }


def resolve_issue_timing(db, league, game_id, issued_at, saved=None):
    """Resolve tipoff, lead and bucket using only schedule revisions known at issue.

    Future schedule revisions can never change the issue-time tipoff, lead,
    bucket or schedule version captured here.
    """
    issued = _parse_utc(issued_at, "issuedAt")
    if issued is None:
        raise ValueError("issuedAt is required for lead timing")
    saved = dict(saved or {})
    resolution = schedule_model.resolve_game(
        db, str(league), str(game_id), cutoff=issued.isoformat(), saved=saved, actual=False)
    result = _resolution_timing(resolution, issued_at=issued.isoformat())
    result["issuedAt"] = issued.isoformat()
    result["resolutionMode"] = "issue_cutoff"
    return result


def resolve_grading_timing(db, league, game_id, issued_at, saved=None, as_of=None):
    """Resolve issue-time and grading timing separately.

    Grading uses verified actual tipoff when available, otherwise reports the
    scheduled-time fallback.  The issue-time selected bucket is preserved in
    ``"issue"`` even if a later schedule revision moves the game.
    """
    saved = dict(saved or {})
    issue = resolve_issue_timing(db, league, game_id, issued_at, saved=saved)
    resolution = schedule_model.resolve_game(
        db, str(league), str(game_id), saved=saved, actual=True, as_of=as_of)
    grading = _resolution_timing(resolution, issued_at=issued_at, grade=True)
    grading["asOf"] = _iso_utc(as_of) if as_of else None
    grading["resolutionMode"] = "grading_latest_or_as_of"
    return {"issue": issue, "grading": grading}


def build_origin_record(*, case_key, issued_at, tipoff, history_cutoff=None,
                        schedule_version=None, scoring_version, model_version,
                        tipoff_status=None, calibration_version=None):
    """Task 5 handoff seam: one frozen point-in-time forecast origin record.

    The corrected shared task 5 origin builder should call this (or produce an
    equivalent mapping) after loading its point-in-time evidence.  The record
    separates origin timing from eventual target outcomes.
    """
    issued = _parse_utc(issued_at, "issuedAt")
    if issued is None:
        raise ValueError("issuedAt is required")
    target = _parse_utc(tipoff, "tipoff") if tipoff else None
    if tipoff_status is None:
        if target is None:
            tipoff_status = "unknown"
        else:
            tipoff_status = "scheduled_fallback"
    hours = (target - issued).total_seconds() / 3600.0 if target else None
    return {
        "caseKey": str(case_key),
        "issuedAt": issued.isoformat(),
        "tipoff": target.isoformat() if target else None,
        "tipoffStatus": tipoff_status,
        "leadHours": round(hours, 6) if hours is not None else None,
        "leadBucket": lead_bucket(hours),
        "historyCutoff": history_cutoff,
        "scheduleVersion": schedule_version,
        "scoringVersion": scoring_version,
        "modelVersion": model_version,
        "calibrationVersion": calibration_version,
    }


def _monotone_cdf(values):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not len(array):
        return None
    array = np.maximum.accumulate(np.clip(array, 0.0, 1.0))
    array[0], array[-1] = 0.0, 1.0
    return array


def weighted_fit_map(values, weights=None, prior=DEFAULT_PRIOR, grid=GRID):
    """Monotone empirical CDF on ``grid``; optional nonnegative row weights."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return list(grid)
    prior = float(prior)
    if prior < 0 or not math.isfinite(prior):
        raise ValueError("prior must be a nonnegative finite number")
    if weights is None:
        # Preserve the exact existing pooled calibration semantics on GRID;
        # custom grids use the same formula evaluated on their own points.
        if np.array_equal(np.asarray(grid, dtype=float), GRID):
            return fit_map(values, prior=prior)
        sorted_values = np.sort(values)
        points = np.asarray(grid, dtype=float)
        cdf = (np.searchsorted(sorted_values, points, side="right")
               + prior * points) / (len(sorted_values) + prior)
        return _monotone_cdf(cdf).tolist()
    weights = np.asarray(weights, dtype=float)
    if weights.shape != values.shape or (weights < 0).any() or not np.isfinite(weights).all():
        raise ValueError("weights must be finite, nonnegative and align with values")
    total = float(weights.sum())
    if total <= 0:
        return list(grid)
    cdf = []
    for point in grid:
        observed = float(weights[values <= point].sum())
        cdf.append((observed + prior * float(point)) / (total + prior))
    cdf = np.asarray(cdf, dtype=float)
    return _monotone_cdf(cdf).tolist()


def shrink_maps(pooled_cdf, bucket_cdf, shrinkage):
    """Convex combination of monotone maps, pinned at 0 and 1."""
    pooled = np.asarray(pooled_cdf, dtype=float)
    bucket = np.asarray(bucket_cdf, dtype=float)
    if pooled.shape != bucket.shape:
        raise ValueError("pooled and bucket maps must have the same grid length")
    lam = float(shrinkage)
    if not math.isfinite(lam) or not 0.0 <= lam <= 1.0:
        raise ValueError("shrinkage must be between 0 and 1")
    combined = (1.0 - lam) * pooled + lam * bucket
    return _monotone_cdf(combined).tolist()


def _block_for_case(case):
    week = case.get("week")
    if week is not None:
        return ("week", str(week))
    return ("date", str(case.get("date") or case.get("outcomeDate")))


def _unique_outcome_key(case, fallback_index=0):
    """Canonical outcome key from verified identity, never caller aliases."""
    player = case.get("playerId") or case.get("player")
    game = case.get("gameId") or case.get("game")
    scoring = case.get("scoringVersion")
    model = case.get("modelVersion")
    if player and game and scoring is not None and model is not None:
        return evidence.canonical_outcome_key(
            case.get("league"), player, game, scoring, model)
    key = case.get("outcomeKey")
    if key is not None:
        return key if isinstance(key, str) else _canonical(key)
    return _canonical([player, game, scoring, model]) + f"#{fallback_index}"


def _preference_key(case, lead):
    """Frozen selection order: latest issue, smallest lead, smallest forecast ID."""
    issued = case.get("issuedAt")
    if issued:
        try:
            issued_stamp = _parse_utc(issued, "issuedAt").timestamp()
        except ValueError:
            issued_stamp = float("-inf")
    else:
        issued_stamp = float("-inf")
    return (-issued_stamp, float(lead),
            str(case.get("forecastRevisionId") or case.get("forecastId") or issued or ""))


def _bucket_evidence(cases, bucket_key):
    subset = []
    for index, case in enumerate(cases):
        if case.get("bucket") != bucket_key:
            continue
        lead = case.get("leadHours")
        if lead is None:
            lead = lead_hours(case.get("issuedAt"), case.get("tipoff"))
        if lead is None or lead_bucket(lead) != bucket_key:
            continue
        if case.get("pit") is None or not case.get("usable", True):
            continue
        subset.append((case, float(lead)))
    seen = set()
    unique = []
    for case, lead in sorted(subset, key=lambda item: _preference_key(*item)):
        key = _unique_outcome_key(case)
        if key in seen:
            continue
        seen.add(key)
        unique.append((case, lead))
    unique.sort(key=lambda item: (_issue_timestamp(item[0].get("issuedAt")), item[1]))
    return unique


def _compact_ledger_for_artifact(ledger, *, authoritative_override=None,
                                 diagnostic_override=None):
    """Artifact ledger view with immutable identities/hashes and counters."""
    def strip_draws(entry):
        if not isinstance(entry, dict):
            return entry
        return {key: copy.deepcopy(value) for key, value in entry.items()
                if key not in {"draws", "_draws"}}
    return {
        "ledgerVersion": ledger.get("ledgerVersion"),
        "contractVersion": ledger.get("contractVersion"),
        "productVersion": ledger.get("productVersion"),
        "cdfVersion": ledger.get("cdfVersion"),
        "fitManifestVersion": ledger.get("fitManifestVersion"),
        "modelVersion": ledger.get("modelVersion"),
        "scoringVersion": ledger.get("scoringVersion"),
        "fitCutoff": ledger.get("fitCutoff"),
        "fitCutoffInput": ledger.get("fitCutoffInput"),
        "fitCutoffBoundary": ledger.get("fitCutoffBoundary"),
        "fitCutoffSemantics": ledger.get("fitCutoffSemantics"),
        "fitCutoffDateOnly": ledger.get("fitCutoffDateOnly"),
        "availableAt": ledger.get("availableAt"),
        "maxInputAvailability": ledger.get("maxInputAvailability"),
        "diagnosticMode": bool(ledger.get("diagnosticMode")),
        "validationMode": ledger.get("validationMode"),
        "ledgerHash": ledger.get("ledgerHash"),
        "counts": copy.deepcopy(ledger.get("counts") or {}),
        "reasonCounts": copy.deepcopy(ledger.get("reasonCounts") or {}),
        "legacyExcludedCounts": copy.deepcopy(ledger.get("legacyExcludedCounts") or {}),
        "membership": copy.deepcopy(ledger.get("membership") or {}),
        "entries": [strip_draws(entry) for entry in (ledger.get("entries") or [])],
        "authoritativeEntries": [
            strip_draws(entry) for entry in (ledger.get("authoritativeEntries") or [])],
        "diagnosticEntries": [
            strip_draws(entry) for entry in (ledger.get("diagnosticEntries") or [])],
        "evidenceKind": ledger.get("evidenceKind"),
        "evidenceDisposition": copy.deepcopy(ledger.get("evidenceDisposition") or {}),
        "diagnosticOnly": bool(ledger.get("diagnosticOnly")),
        "structuralValidationOnly": bool(ledger.get("structuralValidationOnly")),
        "authoritativeEligible": (
            bool(authoritative_override) if authoritative_override is not None
            else bool(ledger.get("authoritativeEligible"))),
        "productionEligible": (
            bool(authoritative_override) if authoritative_override is not None
            else bool(ledger.get("authoritativeEligible"))),
        "diagnosticOnly": (
            bool(diagnostic_override) if diagnostic_override is not None
            else bool(ledger.get("diagnosticOnly"))),
        "activationAllowed": False,
        "blockers": list(ledger.get("blockers") or []),
        "markers": list(ledger.get("markers") or []),
    }


def fit_lead_artifact(cases, *, model_version, scoring_version, fit_cutoff,
                      available_at, prior=DEFAULT_PRIOR, shrinkage=DEFAULT_SHRINKAGE,
                      continuous_bandwidth=None, active=False, grid=GRID,
                      min_bucket_evidence=MIN_BUCKET_EVIDENCE,
                      min_bucket_blocks=MIN_BUCKET_BLOCKS,
                      min_verified_cases=MIN_BUCKET_VERIFIED_CASES,
                      metadata=None, scoring_weights=None, league=None,
                      diagnostic_mode=False, validation_mode="production",
                      source_verifier=None, requested_evidence_kind=None,
                      ledger=None, ledger_verifier=None):
    """Fit pooled and shrunk lead-specific monotone maps from verified cases.

    Production mode consumes only authoritative ledger rows (verified saved
    pre-tip revision, exact distribution/hash, verified timing/lead, C09/C10a
    label at or before the exact inclusive fit cutoff, bound PIT and C02
    authority).  ``diagnostic_mode=True`` or ``validation_mode="contract_fixture"``
    is the explicit labelled inactive mode for legacy/fixture/structural
    arithmetic; its artifact is always diagnostic-only, non-authoritative and
    never activatable.  A supplied prebuilt ``ledger`` in production mode is
    never trusted from its flags: it must be independently verified through
    ``ledger_verifier`` resolving the exact inputs from a retained source and
    replayed through the shared C13 producer.
    """
    if continuous_bandwidth is not None:
        continuous_bandwidth = float(continuous_bandwidth)
        if not math.isfinite(continuous_bandwidth) or continuous_bandwidth <= 0:
            raise ValueError("continuous bandwidth must be positive or None")
    prior = float(prior)
    shrinkage = float(shrinkage)
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be between 0 and 1")
    if prior < 0:
        raise ValueError("prior must be nonnegative")
    for label, value, minimum in (
            ("min_bucket_evidence", min_bucket_evidence, MIN_BUCKET_EVIDENCE),
            ("min_bucket_blocks", min_bucket_blocks, MIN_BUCKET_BLOCKS),
            ("min_verified_cases", min_verified_cases, MIN_BUCKET_VERIFIED_CASES)):
        if isinstance(value, bool):
            raise ValueError(f"{label} must be a number >= {minimum}")
        try:
            numeric = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{label} must be a number >= {minimum}") from error
        if not math.isfinite(numeric) or numeric < minimum:
            raise ValueError(f"{label} must be >= predeclared minimum {minimum}")
    cutoff = evidence.normalize_cutoff(fit_cutoff, "fitCutoff")
    available = evidence.parse_availability(available_at, "availableAt")
    if available is None:
        raise ValueError("availableAt is required")
    if available["_dt"] < cutoff["_dt"]:
        raise ValueError("availableAt cannot precede fitCutoff")
    if validation_mode not in evidence.VALIDATION_MODES:
        raise ValueError(f"unsupported validation_mode {validation_mode!r}")

    supplied_ledger = ledger is not None
    validated_identity = None
    supplied_verification = None
    if ledger_verifier is not None and not callable(ledger_verifier):
        raise ValueError("ledger_verifier must be callable")
    if ledger is None:
        ledger = evidence.ledger_from_cases(
            cases, model_version=model_version, scoring_version=scoring_version,
            fit_cutoff=cutoff, available_at=available,
            scoring_weights=scoring_weights, league=league,
            diagnostic_mode=bool(diagnostic_mode), validation_mode=validation_mode,
            source_verifier=source_verifier,
            requested_evidence_kind=requested_evidence_kind)
        ledger_authoritative = bool(
            (ledger.get("evidenceDispositionFull") or {}).get("authoritativeEligible")
            and ledger.get("authoritativeEligible"))
    else:
        if not isinstance(ledger, dict):
            raise ValueError("ledger must be a mapping")
        if str(ledger.get("modelVersion")) != str(model_version):
            raise ValueError("ledger modelVersion does not match fit")
        if str(ledger.get("scoringVersion")) != str(scoring_version):
            raise ValueError("ledger scoringVersion does not match fit")
        if evidence.normalize_cutoff(ledger.get("fitCutoff"), "ledger.fitCutoff")["_dt"] != cutoff["_dt"]:
            raise ValueError("ledger fitCutoff does not match fit")
        available_ledger = evidence.parse_availability(ledger.get("availableAt"), "ledger.availableAt")
        if available_ledger is None or available_ledger["_dt"] != available["_dt"]:
            raise ValueError("ledger availableAt does not match fit")
        if diagnostic_mode or validation_mode == "contract_fixture":
            # Explicitly inactive diagnostic/structural fitting mode: supplied
            # ledgers may be used for labelled arithmetic, never authority.
            ledger_authoritative = False
            mode = ("explicit_diagnostic_mode" if diagnostic_mode
                    else "explicit_structural_fixture_mode")
            supplied_verification = {
                "verificationVersion": evidence.SUPPLIED_LEDGER_VERIFICATION_VERSION,
                "verified": False,
                "verificationMethod": mode,
                "sourceId": None,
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
                "reasons": ["supplied_ledger_unverified_explicit_inactive_mode"],
                "blockers": ["supplied_ledger_unverified_explicit_inactive_mode"],
                "mode": mode,
            }
        else:
            verdict = evidence.verify_supplied_ledger(
                ledger, model_version=model_version,
                scoring_version=scoring_version, fit_cutoff=cutoff,
                available_at=available, scoring_weights=scoring_weights,
                league=league, ledger_verifier=ledger_verifier,
                source_verifier=source_verifier,
                requested_evidence_kind=requested_evidence_kind)
            supplied_verification = copy.deepcopy(verdict["verification"])
            if verdict["verified"]:
                ledger = verdict["resolvedLedger"]
                ledger_authoritative = True
                validated_identity = copy.deepcopy(verdict["identity"])
            else:
                ledger_authoritative = False
                validated_identity = None

    if diagnostic_mode:
        selected_entries = list(ledger.get("diagnosticEntries") or [])
        if not selected_entries:
            selected_entries = [entry for entry in (ledger.get("entries") or [])
                                if entry.get("eligibleForDiagnostic")]
    else:
        selected_entries = list(ledger.get("authoritativeEntries") or [])
        if not ledger_authoritative:
            selected_entries = []

    usable = []
    status_counts = {status: 0 for status in TIMING_STATUSES}
    for raw in selected_entries:
        if not isinstance(raw, dict):
            continue
        case = dict(raw)
        status = case.get("timingStatus")
        if status in status_counts:
            status_counts[status] += 1
        lead = case.get("leadHours")
        if lead is None:
            try:
                lead = lead_hours(case.get("issuedAt"), case.get("tipoff"))
            except ValueError:
                lead = None
        if lead is None or not math.isfinite(float(lead)) or float(lead) <= 0:
            continue
        lead = float(lead)
        bucket = lead_bucket(lead)
        if bucket is None:
            continue
        if case.get("pit") is None:
            continue
        if case.get("date") is None:
            case["date"] = case.get("targetDate") or case.get("outcomeDate")
        case["leadHours"] = lead
        case["bucket"] = bucket
        case["outcomeKey"] = _unique_outcome_key(case)
        if case.get("timingStatus") is None:
            case["timingStatus"] = "scheduled_fallback"
        usable.append(case)

    # Pooled fit: one row per canonical outcome, preferring latest issue /
    # smallest lead / lexicographically smallest forecast ID on exact ties.
    pooled_by_outcome = {}
    for case in usable:
        key = case["outcomeKey"]
        current = pooled_by_outcome.get(key)
        if current is None or _preference_key(case, case["leadHours"]) < \
                _preference_key(current, current["leadHours"]):
            pooled_by_outcome[key] = case
    pooled_cases = list(pooled_by_outcome.values())
    pooled_pits = [case["pit"] for case in pooled_cases]
    pooled_cdf = weighted_fit_map(pooled_pits, prior=DEFAULT_PRIOR, grid=grid)

    bucket_entries = {}
    for bucket in LEAD_BUCKETS:
        key = bucket["key"]
        unique = _bucket_evidence(usable, key)
        unique_cases = [item[0] for item in unique]
        leads = [item[1] for item in unique]
        outcomes = len({case["outcomeKey"] for case in unique_cases})
        blocks = len({_block_for_case(case) for case in unique_cases})
        verified = sum(
            1 for case in unique_cases
            if case.get("timingStatus") == "verified_actual"
            and (diagnostic_mode
                 or case.get("timingAuthority") == "verified_schedule_revision"))
        scheduled = sum(1 for case in unique_cases
                        if case.get("timingStatus") == "scheduled_fallback")
        sample = {
            "fitOutcomes": outcomes,
            "fitRows": len(unique_cases),
            "fitBlocks": blocks,
            "verifiedTimingCases": verified,
            "scheduledFallbackCases": scheduled,
            "minFitOutcomes": int(min_bucket_evidence),
            "minFitBlocks": int(min_bucket_blocks),
            "minVerifiedTimingCases": int(min_verified_cases),
        }
        fit_supported = outcomes >= min_bucket_evidence and blocks >= min_bucket_blocks
        verified_supported = verified >= min_verified_cases
        supported = bool(fit_supported and verified_supported)
        fallback_reason = None
        if not fit_supported:
            fallback_reason = FALLBACK_SPARSE_BUCKET
        elif not verified_supported:
            fallback_reason = FALLBACK_UNVERIFIED_TIMING
        if fit_supported:
            pits = [case["pit"] for case in unique_cases]
            bucket_cdf = weighted_fit_map(pits, prior=prior, grid=grid)
            candidate_cdf = shrink_maps(pooled_cdf, bucket_cdf, shrinkage)
            fit_pits = [float(case["pit"]) for case in unique_cases]
            fit_leads = [float(lead) for lead in leads]
        else:
            candidate_cdf = None
            fit_pits = []
            fit_leads = []
        cdf = candidate_cdf if supported else list(pooled_cdf)
        authoritative_supported = bool(
            supported and not diagnostic_mode and ledger_authoritative
            and not ledger.get("structuralValidationOnly"))
        bucket_entries[key] = {
            **bucket,
            "source": "lead_specific" if supported else "pooled_fallback",
            "fitSource": "lead_specific" if fit_supported else "pooled_fallback",
            "supported": bool(supported),
            "fitSupported": bool(fit_supported),
            "verifiedTimingSupported": bool(verified_supported),
            "authoritativeSupported": authoritative_supported,
            "productionSupported": authoritative_supported,
            "diagnosticSupported": bool(fit_supported and diagnostic_mode),
            "structuralSupported": bool(
                fit_supported and (diagnostic_mode
                                   or validation_mode == "contract_fixture")),
            "candidateAvailable": bool(fit_supported),
            "diagnosticCandidateAvailable": bool(fit_supported and not verified_supported),
            "candidateMapAvailable": bool(fit_supported),
            "fallbackReason": fallback_reason,
            "cdf": cdf,
            "candidateCdf": candidate_cdf,
            "fitPits": fit_pits,
            "fitLeadHours": fit_leads,
            "sampleSizes": sample,
            "hyperparameters": {
                "prior": prior,
                "pooledPrior": DEFAULT_PRIOR,
                "shrinkage": shrinkage,
                "continuousBandwidth": continuous_bandwidth,
            },
        }

    counts = {key: 0 for key in BUCKET_BY_KEY}
    for case in usable:
        counts[case["bucket"]] += 1
    supplied_unverified_production = bool(
        supplied_ledger and supplied_verification is not None
        and supplied_verification.get("verified") is not True
        and not diagnostic_mode and validation_mode == "production")
    diagnostic_only = bool(diagnostic_mode or ledger.get("diagnosticOnly")
                           or not ledger_authoritative
                           or ledger.get("structuralValidationOnly")
                           or validation_mode == "contract_fixture"
                           or supplied_unverified_production)
    structural_only = bool(validation_mode == "contract_fixture"
                           or ledger.get("structuralValidationOnly")
                           or supplied_unverified_production)
    authoritative_eligible = bool(
        ledger_authoritative and not diagnostic_mode and not structural_only
        and usable and not diagnostic_only)
    if diagnostic_mode:
        fit_status = FIT_STATUS_DIAGNOSTIC
    elif authoritative_eligible:
        fit_status = FIT_STATUS_AUTHORITATIVE
    else:
        fit_status = FIT_STATUS_PENDING
    verification_blockers = (
        list(supplied_verification.get("blockers")
             or supplied_verification.get("reasons") or [])
        if supplied_unverified_production and supplied_verification else [])
    blockers = list(dict.fromkeys(
        list(ledger.get("blockers") or [])
        + verification_blockers
        + ([] if authoritative_eligible or diagnostic_mode else ["no_authoritative_lead_fit_outcomes"])))
    score_policy = None
    if ledger.get("authoritativeEntries") or ledger.get("diagnosticEntries"):
        sample_entry = ((ledger.get("authoritativeEntries") or [])
                        or (ledger.get("diagnosticEntries") or []))[0]
        score_policy = copy.deepcopy(sample_entry.get("scorePolicy"))
    # Membership used by this fit (diagnostic rows in explicit test mode, or
    # authoritative rows in production mode).
    membership_entries = usable
    by_bucket_membership = {key: [] for key in BUCKET_BY_KEY}
    for case in membership_entries:
        by_bucket_membership.setdefault(case.get("bucket"), []).append(case)
    manifest_membership = {
        "outcomeKeys": sorted({case["outcomeKey"] for case in membership_entries}),
        "forecastRevisionIds": sorted({
            str(case.get("forecastRevisionId")) for case in membership_entries
            if case.get("forecastRevisionId")}),
        "entryHashes": sorted({
            case.get("entryHash") for case in membership_entries
            if case.get("entryHash")}),
        "byBucket": {
            key: {
                "outcomeKeys": sorted({
                    case["outcomeKey"] for case in cases_list}),
                "entryHashes": sorted({
                    case.get("entryHash") for case in cases_list
                    if case.get("entryHash")}),
                "rowCount": len(cases_list),
            } for key, cases_list in by_bucket_membership.items()
        },
        "rowCount": len(membership_entries),
        "uniqueOutcomes": len(pooled_cases),
    }
    manifest_membership["membershipDigest"] = evidence.digest(manifest_membership)
    fit_manifest = {
        "manifestVersion": FIT_MANIFEST_VERSION,
        "productVersion": PRODUCT_VERSION,
        "cdfVersion": CDF_VERSION,
        "evidenceContractVersion": EVIDENCE_CONTRACT_VERSION,
        "ledgerVersion": LEDGER_VERSION,
        "schemaVersion": SCHEMA_VERSION,
        "modelVersion": str(model_version),
        "scoringVersion": str(scoring_version),
        "scorePolicy": score_policy,
        "fitCutoff": cutoff["boundary"],
        "fitCutoffInput": cutoff["input"],
        "fitCutoffBoundary": cutoff["boundary"],
        "fitCutoffSemantics": cutoff["semantics"],
        "fitCutoffDateOnly": bool(cutoff["dateOnly"]),
        "fitCutoffTimestampPrecision": cutoff["precision"],
        "availableAt": available["value"],
        "maxInputAvailability": ledger.get("maxInputAvailability"),
        "fitStatus": fit_status,
        "pending": not authoritative_eligible and not diagnostic_mode,
        "diagnosticOnly": diagnostic_only,
        "structuralValidationOnly": structural_only,
        "authoritativeEligible": authoritative_eligible,
        "productionEligible": authoritative_eligible,
        "activationAllowed": False,
        "releaseRequired": True,
        "evidenceKind": ledger.get("evidenceKind"),
        "markers": list(ledger.get("markers") or []),
        "blockers": blockers,
        "membership": manifest_membership,
        "counts": copy.deepcopy(ledger.get("counts") or {}),
        "reasonCounts": copy.deepcopy(ledger.get("reasonCounts") or {}),
        "legacyExcludedCounts": copy.deepcopy(
            ledger.get("legacyExcludedCounts") or {}),
        "ledgerHash": ledger.get("ledgerHash"),
        "cacheKeyComponents": {
            "ledgerHash": ledger.get("ledgerHash"),
            "membershipDigest": manifest_membership["membershipDigest"],
            "fitCutoff": cutoff["boundary"],
            "availableAt": available["value"],
            "modelVersion": str(model_version),
            "scoringVersion": str(scoring_version),
            "productVersion": PRODUCT_VERSION,
            "cdfVersion": CDF_VERSION,
            "evidenceContractVersion": EVIDENCE_CONTRACT_VERSION,
        },
    }
    if validated_identity is not None:
        fit_manifest["validatedLedgerIdentityHash"] = validated_identity["identityHash"]
        fit_manifest["cacheKeyComponents"]["validatedLedgerIdentityHash"] = (
            validated_identity["identityHash"])
    if supplied_verification is not None:
        fit_manifest["suppliedLedgerVerified"] = bool(
            supplied_verification.get("verified"))
    artifact = {
        "schemaVersion": SCHEMA_VERSION,
        "kind": KIND,
        "method": "shrunk_empirical_lead_rank_maps",
        "productVersion": PRODUCT_VERSION,
        "cdfVersion": CDF_VERSION,
        "evidenceContractVersion": EVIDENCE_CONTRACT_VERSION,
        "ledgerVersion": LEDGER_VERSION,
        "fitManifestVersion": FIT_MANIFEST_VERSION,
        "modelVersion": str(model_version),
        "scoringVersion": str(scoring_version),
        "scorePolicy": score_policy,
        "fitCutoff": cutoff["boundary"],
        "fitCutoffInput": cutoff["input"],
        "fitCutoffBoundary": cutoff["boundary"],
        "fitCutoffSemantics": cutoff["semantics"],
        "fitCutoffDateOnly": bool(cutoff["dateOnly"]),
        "fitCutoffTimestampPrecision": cutoff["precision"],
        "availableAt": available["value"],
        "knownFrom": available["value"],
        "maxInputAvailability": ledger.get("maxInputAvailability"),
        "active": bool(active),
        "requestedActive": bool(active),
        "activationAllowed": False,
        "releaseRequired": True,
        "diagnosticOnly": diagnostic_only,
        "structuralValidationOnly": structural_only,
        "authoritativeEligible": authoritative_eligible,
        "productionEligible": authoritative_eligible,
        "fitStatus": fit_status,
        "pending": not authoritative_eligible and not diagnostic_mode,
        "blockers": blockers,
        "evidenceKind": ledger.get("evidenceKind"),
        "evidenceDisposition": copy.deepcopy(ledger.get("evidenceDisposition") or {}),
        "markers": list(ledger.get("markers") or []),
        "grid": [float(value) for value in grid],
        "pooledCdf": pooled_cdf,
        "buckets": bucket_entries,
        "hyperparameters": {
            "prior": prior,
            "pooledPrior": DEFAULT_PRIOR,
            "shrinkage": shrinkage,
            "continuousBandwidth": continuous_bandwidth,
        },
        "support": {
            "evidenceMode": "diagnostic" if diagnostic_mode else "production",
            "usableRows": len(usable),
            "realEligibleRows": len(ledger.get("authoritativeEntries") or []),
            "authoritativeEligibleRows": len(ledger.get("authoritativeEntries") or []),
            "diagnosticEligibleRows": len(ledger.get("diagnosticEntries") or []),
            "inputRows": (ledger.get("counts") or {}).get("inputRows", 0),
            "uniqueOutcomes": len(pooled_cases),
            "bucketRows": counts,
            "timingStatusCounts": status_counts,
            "excluded": copy.deepcopy(ledger.get("legacyExcludedCounts") or {}),
            "reasonCounts": copy.deepcopy(ledger.get("reasonCounts") or {}),
            "counts": copy.deepcopy(ledger.get("counts") or {}),
            "diagnosticOnly": diagnostic_only,
            "structuralValidationOnly": structural_only,
            "authoritativeEligible": authoritative_eligible,
            "productionEligible": authoritative_eligible,
        },
        "sampleSizes": {
            "fitRows": len(usable),
            "uniqueFitOutcomes": len(pooled_cases),
            "byBucket": {key: bucket_entries[key]["sampleSizes"] for key in BUCKET_BY_KEY},
        },
        "fallbackPolicy": {
            "sparseBucket": FALLBACK_SPARSE_BUCKET,
            "unverifiedTiming": FALLBACK_UNVERIFIED_TIMING,
            "continuousKernelSparse": FALLBACK_CONTINUOUS_SPARSE,
            "inactiveCandidate": FALLBACK_CANDIDATE_INACTIVE,
            "diagnosticOnly": FALLBACK_ARTIFACT_DIAGNOSTIC,
            "notAuthoritative": FALLBACK_ARTIFACT_NOT_AUTHORITATIVE,
        },
        "ledger": _compact_ledger_for_artifact(
            ledger, authoritative_override=authoritative_eligible,
            diagnostic_override=diagnostic_only),
        "cacheKeyComponents": copy.deepcopy(
            fit_manifest.get("cacheKeyComponents")),
        "fitManifest": fit_manifest,
        "metadata": dict(metadata or {}),
    }
    if validated_identity is not None:
        artifact["validatedLedgerIdentity"] = copy.deepcopy(validated_identity)
    if supplied_verification is not None:
        artifact["suppliedLedgerVerification"] = copy.deepcopy(supplied_verification)
    identity = {key: value for key, value in artifact.items() if key != "calibrationVersion"}
    artifact["calibrationVersion"] = f"{VERSION_PREFIX}:{_digest(identity)[:16]}"
    return artifact


def _issue_timestamp(value):
    parsed = _parse_utc(value, "timestamp") if value else None
    return parsed.timestamp() if parsed is not None else float("-inf")


def _fit_date(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).date() if value.tzinfo else value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    if len(text) == 10:
        try:
            return date.fromisoformat(text)
        except ValueError:
            return None
    try:
        return _parse_utc(text, "date").date()
    except ValueError:
        return None


def _artifact_view(artifact):
    """Artifact identity view excluding loader/selection-only internal fields."""
    if not isinstance(artifact, dict):
        return artifact
    return {key: value for key, value in artifact.items()
            if str(key) not in INTERNAL_ARTIFACT_KEYS
            and not str(key).startswith("_")}


def artifact_digest(artifact):
    return hashlib.sha256(_canonical(_artifact_view(artifact)).encode()).hexdigest()


def _release_digest(record):
    view = {key: value for key, value in record.items()
            if key != "releaseVersion" and not str(key).startswith("_")}
    return hashlib.sha256(_canonical(view).encode()).hexdigest()


def _first_value(mapping, keys):
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        value = mapping.get(key)
        if value is not None and value != "":
            return value
    return None


def _normalized_key(value):
    return "".join(character for character in str(value).lower()
                   if character.isalnum())


_FIXTURE_MARKER_KEYS = {
    "syntheticonly", "synthetic", "syntheticfixture", "syntheticfixtureonly",
    "syntheticfixtureonlynotrealoof", "notrealevidence", "notrealevidenceonly",
    "nonrealevidence", "mockonly", "syntheticorexcluded", "fixturemock",
    "contractfixtureonly", "contractfixture", "contractfixturemarker",
    "fixturecontract", "contractfixturevalidation", "contractfixtureinput",
    "fixtureonly", "isfixture", "fixturemarked", "fixturemarker",
    "fixturestub", "fixtureversion", "fixtureonlynotrealevidence",
    "diagnosticonly", "diagnosticfixture", "diagnosticmode",
    "revisiondiagnosticonly", "nonproduction", "stubnonproduction",
    "fixture",
}
_FIXTURE_MARKER_TOKENS = ("fixture", "synthetic", "diagnostic", "mock", "stub")


def _fixture_markers(value, *, _path="evidence", _depth=0):
    """Conservative local fixture/diagnostic marker scan for evidence documents."""
    markers = []
    if _depth > 12:
        return markers
    if isinstance(value, dict):
        for key, item in value.items():
            norm = _normalized_key(key)
            path = f"{_path}.{key}"
            if norm == "fallbackpolicy":
                # Policy constant tables map reason names to reason codes;
                # their keys are not evidence markers.
                continue
            if norm == "realevidence":
                if item is False or (isinstance(item, str)
                                     and item.strip().lower() in {"false", "0", "no"}):
                    markers.append(path)
            elif norm in _FIXTURE_MARKER_KEYS:
                truthy = (
                    item is True
                    or (isinstance(item, str)
                        and item.strip().lower() not in {"", "false", "0", "no", "none"})
                    or (isinstance(item, (list, dict)) and bool(item))
                    or (isinstance(item, (int, float))
                        and not isinstance(item, bool) and item != 0))
                if truthy:
                    markers.append(path)
            if norm == "evidencekind" or norm.endswith("evidencekind"):
                if isinstance(item, str):
                    low = item.strip().lower()
                    if any(token in low for token in _FIXTURE_MARKER_TOKENS):
                        markers.append(path)
            if norm == "sourceversions" and isinstance(item, dict):
                for source_key in item:
                    if any(token in str(source_key).lower()
                           for token in _FIXTURE_MARKER_TOKENS):
                        markers.append(f"{path}.{source_key}")
            markers.extend(_fixture_markers(item, _path=path, _depth=_depth + 1))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            markers.extend(_fixture_markers(
                item, _path=f"{_path}[{index}]", _depth=_depth + 1))
    return sorted(set(markers))


def _inspect_evidence_markers(document, label):
    markers = _fixture_markers(document, _path=label)
    if markers:
        return markers
    try:
        from . import ml_evidence_kind as evidence_kind
    except Exception:
        return []
    try:
        disposition = evidence_kind.inspect_evidence(
            document, context=label, validation_mode="production")
    except Exception:
        return [f"{label}.evidence_disposition_error"]
    kind = str(disposition.get("evidenceKind") or "")
    explicit_markers = bool(
        disposition.get("markers") or disposition.get("markerNames")
        or disposition.get("markerCount"))
    if (disposition.get("conflict")
            or kind in {"contract_fixture", "synthetic_fixture",
                        "diagnostic_fixture"}
            or disposition.get("fixtureOnly")
            or disposition.get("syntheticOnly")
            or disposition.get("contractFixtureOnly")
            or disposition.get("structuralValidationOnly")
            or explicit_markers):
        return [f"{label}.disposition:{kind or 'fixture'}"]
    return []


def _parse_cutoff_boundary(value, label="cutoff"):
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{label} is required")
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError(f"{label} needs an explicit timezone")
        return value.astimezone(timezone.utc)
    if isinstance(value, date):
        return datetime.combine(value, time.max, tzinfo=timezone.utc)
    text = str(value).strip()
    if len(text) == 10:
        return datetime.combine(date.fromisoformat(text), time.max,
                                tzinfo=timezone.utc)
    return _parse_utc(text, label)


def _is_sha256_text(value):
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdefABCDEF"
                    for character in value))


def _validate_artifact_binding(document, artifact, artifact_sha, model_version,
                               scoring_version, label):
    if not isinstance(document, dict):
        return False, f"{label}_not_mapping"
    binding = document.get("artifactBinding")
    if not isinstance(binding, dict):
        binding = document.get("binding")
    if not isinstance(binding, dict):
        binding = {}
    version_values = []
    for source in (document, binding):
        for key in ("artifactVersion", "calibrationVersion",
                    "deploymentArtifactVersion", "releasedArtifactVersion",
                    "artifactCalibrationVersion"):
            if source.get(key) is not None:
                version_values.append(str(source.get(key)))
    if str(artifact.get("calibrationVersion")) not in version_values:
        return False, f"{label}_artifact_version_unbound"
    hash_values = []
    for source in (document, binding):
        for key in ("artifactSha256", "artifactDigest", "artifactHash",
                    "calibrationArtifactSha256", "artifactContentSha256",
                    "artifactContentDigest"):
            value = source.get(key)
            if isinstance(value, str) and value:
                hash_values.append(value.lower())
        nested = source.get("artifact")
        if isinstance(nested, dict):
            for key in ("sha256", "digest", "artifactSha256",
                        "artifactDigest"):
                value = nested.get(key)
                if isinstance(value, str) and value:
                    hash_values.append(value.lower())
    if artifact_sha not in hash_values:
        return False, f"{label}_artifact_digest_unbound"
    model_values = []
    scoring_values = []
    for source in (document, binding):
        if source.get("modelVersion") is not None:
            model_values.append(str(source.get("modelVersion")))
        if source.get("scoringVersion") is not None:
            scoring_values.append(str(source.get("scoringVersion")))
    if (not model_values
            or any(value != str(model_version) for value in model_values)):
        return False, f"{label}_model_mismatch"
    if (not scoring_values
            or any(value != str(scoring_version) for value in scoring_values)):
        return False, f"{label}_scoring_mismatch"
    return True, None


def _ledger_cases(document):
    for key in ("eligibleCases", "cases", "fitCases", "rows", "members"):
        value = document.get(key)
        if isinstance(value, list):
            return value
    return None


def _validate_fit_ledger(fit_ledger, artifact, artifact_sha, model_version,
                         scoring_version, release_cutoff):
    markers = _inspect_evidence_markers(fit_ledger, "fitLedger")
    if markers:
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "markers": markers, "error": "fixture_or_diagnostic_fit_ledger"}
    if not isinstance(fit_ledger, dict):
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "fit_ledger_not_mapping"}
    ledger_version = _first_value(
        fit_ledger, ("fitLedgerVersion", "ledgerVersion", "evidenceVersion",
                     "version"))
    if not isinstance(ledger_version, str) or not ledger_version.strip():
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "fit_ledger_version"}
    ok, reason = _validate_artifact_binding(
        fit_ledger, artifact, artifact_sha, model_version, scoring_version,
        "fitLedger")
    if not ok:
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": reason}
    fit_cutoff_value = _first_value(
        fit_ledger, ("fitCutoff", "fitInformationCutoff", "trainingCutoff"))
    if fit_cutoff_value is None:
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "fit_ledger_cutoff"}
    try:
        fit_date = _fit_date(fit_cutoff_value)
        artifact_fit_date = _fit_date(artifact.get("fitCutoff"))
        fit_boundary = _parse_cutoff_boundary(fit_cutoff_value, "fitCutoff")
    except (TypeError, ValueError):
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "fit_ledger_cutoff"}
    if fit_date is None or artifact_fit_date is None or fit_date != artifact_fit_date:
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "fit_ledger_cutoff_mismatch"}
    max_availability_value = _first_value(
        fit_ledger, ("maxInputAvailability", "maxInputAvailabilityAt",
                     "informationCutoff", "inputCutoff"))
    if max_availability_value is None:
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "fit_ledger_max_input_availability"}
    try:
        max_availability = _parse_cutoff_boundary(
            max_availability_value, "maxInputAvailability")
    except (TypeError, ValueError):
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "fit_ledger_invalid_max_input_availability"}
    if max_availability > release_cutoff:
        return False, FALLBACK_RELEASE_CUTOFF, {
            "error": "fit_ledger_input_after_release_cutoff"}
    if fit_boundary >= release_cutoff:
        return False, FALLBACK_RELEASE_CUTOFF, {
            "error": "fit_ledger_cutoff_not_before_release_cutoff"}
    cases = _ledger_cases(fit_ledger)
    if not isinstance(cases, list) or not cases:
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "fit_ledger_cases_missing"}
    unique_outcomes = set()
    eligible_rows = 0
    bucket_rows = {key: 0 for key in BUCKET_BY_KEY}
    outcome_sets = {key: set() for key in BUCKET_BY_KEY}
    block_sets = {key: set() for key in BUCKET_BY_KEY}
    verified_counts = {key: 0 for key in BUCKET_BY_KEY}
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": f"fit_ledger_case_{index}_not_mapping"}
        if case.get("usable") is False:
            continue
        timing = case.get("timingStatus") or case.get("issueTimingStatus")
        if timing not in TIMING_STATUSES:
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": f"fit_ledger_case_{index}_timing_status"}
        model_value = case.get("modelVersion")
        scoring_value = case.get("scoringVersion")
        if str(model_value) != str(model_version):
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": f"fit_ledger_case_{index}_model_mismatch"}
        if str(scoring_value) != str(scoring_version):
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": f"fit_ledger_case_{index}_scoring_mismatch"}
        outcome_key = _first_value(
            case, ("outcomeKey", "outcomeId", "outcome_key"))
        player = _first_value(case, ("playerId", "player", "player_id"))
        game = _first_value(case, ("gameId", "game", "game_id"))
        if outcome_key is None:
            if player is None or game is None:
                return False, FALLBACK_RELEASE_EVIDENCE, {
                    "error": f"fit_ledger_case_{index}_identity"}
            outcome_key = _canonical([
                str(player), str(game), str(model_value), str(scoring_value)])
        bucket = case.get("bucket") or case.get("leadBucket")
        lead_value = case.get("leadHours")
        if bucket is None and lead_value is not None:
            bucket = lead_bucket(lead_value)
        if bucket not in BUCKET_BY_KEY:
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": f"fit_ledger_case_{index}_bucket"}
        if lead_value is not None and lead_bucket(lead_value) != bucket:
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": f"fit_ledger_case_{index}_lead_bucket_mismatch"}
        if timing in {"unknown", "unresolved"}:
            continue
        block = None
        if case.get("week") is not None:
            block = ("week", str(case.get("week")))
        else:
            date_value = case.get("date") or case.get("outcomeDate")
            if date_value is None:
                return False, FALLBACK_RELEASE_EVIDENCE, {
                    "error": f"fit_ledger_case_{index}_block"}
            block = ("date", str(date_value))
        eligible_rows += 1
        unique_outcomes.add(_canonical(outcome_key))
        bucket_rows[bucket] += 1
        outcome_sets[bucket].add(_canonical(outcome_key))
        block_sets[bucket].add(block)
        if timing == "verified_actual":
            verified_counts[bucket] += 1
    if eligible_rows == 0:
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "fit_ledger_no_eligible_cases"}
    support = artifact.get("support")
    if not isinstance(support, dict):
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "artifact_support_missing"}
    try:
        if int(support.get("usableRows")) != eligible_rows:
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": "artifact_usable_rows_not_backed_by_ledger"}
        if int(support.get("uniqueOutcomes")) != len(unique_outcomes):
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": "artifact_unique_outcomes_not_backed_by_ledger"}
        recorded_bucket_rows = support.get("bucketRows")
        if not isinstance(recorded_bucket_rows, dict):
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": "artifact_bucket_rows_missing"}
        for key in BUCKET_BY_KEY:
            if int(recorded_bucket_rows.get(key, 0)) != bucket_rows[key]:
                return False, FALLBACK_RELEASE_EVIDENCE, {
                    "error": f"artifact_bucket_rows_mismatch:{key}"}
    except (TypeError, ValueError):
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "artifact_support_counts_invalid"}
    sample_sizes = artifact.get("sampleSizes") or {}
    try:
        if int(sample_sizes.get("fitRows")) != eligible_rows:
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": "artifact_fit_rows_not_backed_by_ledger"}
        if int(sample_sizes.get("uniqueFitOutcomes")) != len(unique_outcomes):
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": "artifact_unique_fit_outcomes_not_backed_by_ledger"}
    except (TypeError, ValueError):
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "artifact_sample_sizes_invalid"}
    by_bucket = sample_sizes.get("byBucket") or {}
    artifact_buckets = artifact.get("buckets") or {}
    recomputed = {}
    for key in BUCKET_BY_KEY:
        counts = {
            "fitOutcomes": len(outcome_sets[key]),
            "fitRows": bucket_rows[key],
            "fitBlocks": len(block_sets[key]),
            "verifiedTimingCases": verified_counts[key],
            "scheduledFallbackCases": bucket_rows[key] - verified_counts[key],
        }
        recomputed[key] = counts
        ledger_bucket = by_bucket.get(key)
        if not isinstance(ledger_bucket, dict):
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": f"artifact_bucket_sample_sizes_missing:{key}"}
        try:
            for field in ("fitOutcomes", "fitBlocks", "verifiedTimingCases"):
                if int(ledger_bucket.get(field)) != counts[field]:
                    return False, FALLBACK_RELEASE_EVIDENCE, {
                        "error": f"artifact_bucket_counts_not_backed_by_ledger:{key}:{field}"}
        except (TypeError, ValueError):
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": f"artifact_bucket_counts_invalid:{key}"}
        entry = artifact_buckets.get(key) or {}
        if entry.get("supported"):
            if not entry.get("fitSupported") or not entry.get("verifiedTimingSupported"):
                return False, FALLBACK_RELEASE_EVIDENCE, {
                    "error": f"artifact_supported_bucket_flags_inconsistent:{key}"}
            if (counts["fitOutcomes"] < MIN_BUCKET_EVIDENCE
                    or counts["fitBlocks"] < MIN_BUCKET_BLOCKS
                    or counts["verifiedTimingCases"] < MIN_BUCKET_VERIFIED_CASES):
                return False, FALLBACK_RELEASE_EVIDENCE, {
                    "error": f"artifact_supported_bucket_below_minimums:{key}"}
        if entry.get("fitSupported"):
            if (counts["fitOutcomes"] < MIN_BUCKET_EVIDENCE
                    or counts["fitBlocks"] < MIN_BUCKET_BLOCKS):
                return False, FALLBACK_RELEASE_EVIDENCE, {
                    "error": f"artifact_fit_supported_bucket_below_minimums:{key}"}
    return True, None, {
        "ledgerVersion": ledger_version,
        "sha256": hashlib.sha256(_canonical(fit_ledger).encode()).hexdigest(),
        "fitCutoff": _iso_or_text(fit_cutoff_value),
        "maxInputAvailability": max_availability.isoformat(),
        "eligibleRows": eligible_rows,
        "uniqueOutcomes": len(unique_outcomes),
        "buckets": recomputed,
    }


def _iso_or_text(value):
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("timestamp needs explicit timezone")
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _validate_holdout_gate(holdout_gate, artifact, artifact_sha, model_version,
                           scoring_version, release_cutoff, fit_summary):
    markers = _inspect_evidence_markers(holdout_gate, "holdoutGate")
    if markers:
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "markers": markers, "error": "fixture_or_diagnostic_holdout_gate"}
    if not isinstance(holdout_gate, dict):
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "holdout_gate_not_mapping"}
    gate_version = _first_value(
        holdout_gate, ("holdoutGateVersion", "gateVersion", "gateId",
                       "version", "kind"))
    if not isinstance(gate_version, str) or not gate_version.strip():
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "holdout_gate_version"}
    ok, reason = _validate_artifact_binding(
        holdout_gate, artifact, artifact_sha, model_version, scoring_version,
        "holdoutGate")
    if not ok:
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": reason}
    fit_cutoff_value = _first_value(
        holdout_gate, ("fitCutoff", "fitInformationCutoff"))
    if fit_cutoff_value is None:
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "holdout_gate_fit_cutoff"}
    try:
        fit_date = _fit_date(fit_cutoff_value)
        artifact_fit_date = _fit_date(artifact.get("fitCutoff"))
        fit_boundary = _parse_cutoff_boundary(fit_cutoff_value, "fitCutoff")
    except (TypeError, ValueError):
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "holdout_gate_invalid_fit_cutoff"}
    if fit_date is None or artifact_fit_date is None or fit_date != artifact_fit_date:
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "holdout_gate_fit_cutoff_mismatch"}
    holdout_cutoff_value = _first_value(
        holdout_gate, ("holdoutCutoff", "evaluatedThrough", "holdoutEnd",
                       "cutoff"))
    if holdout_cutoff_value is None:
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "holdout_gate_cutoff"}
    try:
        holdout_cutoff = _parse_cutoff_boundary(holdout_cutoff_value, "holdoutCutoff")
    except (TypeError, ValueError):
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "holdout_gate_invalid_cutoff"}
    if holdout_cutoff > release_cutoff:
        return False, FALLBACK_RELEASE_CUTOFF, {
            "error": "holdout_cutoff_after_release_cutoff"}
    holdout_start_value = _first_value(
        holdout_gate, ("holdoutStart", "holdoutOrigin", "origin", "forecastOrigin"))
    if holdout_start_value is None:
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "holdout_gate_start_missing"}
    try:
        holdout_start = _parse_cutoff_boundary(holdout_start_value, "holdoutStart")
    except (TypeError, ValueError):
        return False, FALLBACK_RELEASE_EVIDENCE, {"error": "holdout_gate_invalid_start"}
    if fit_boundary >= holdout_start:
        return False, FALLBACK_RELEASE_CUTOFF, {
            "error": "fit_cutoff_not_before_holdout_start"}
    artifact_available = None
    try:
        artifact_available = _parse_utc(artifact.get("availableAt"), "availableAt")
        if artifact.get("knownFrom") is not None:
            artifact_available = max(
                artifact_available,
                _parse_utc(artifact.get("knownFrom"), "knownFrom"))
    except ValueError:
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "artifact_availability_invalid"}
    if artifact_available is None or artifact_available > holdout_start:
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "artifact_not_available_before_holdout"}
    artifact_validation = validate_artifact(
        artifact, model_version=model_version, scoring_version=scoring_version,
        origin=holdout_start_value, target_date=holdout_gate.get("targetDate"))
    if not artifact_validation["valid"]:
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "artifact_invalid_at_holdout_start",
            "artifactValidationReason": artifact_validation.get("reason")}
    supplied_validation = holdout_gate.get("artifactValidation")
    if supplied_validation is not None and not (
            isinstance(supplied_validation, dict)
            and supplied_validation.get("valid")):
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "supplied_artifact_validation_failed"}
    supported_buckets = holdout_gate.get("supportedBuckets")
    sparse_buckets = holdout_gate.get("sparseBuckets")
    if (not isinstance(supported_buckets, list) or not supported_buckets
            or any(key not in BUCKET_BY_KEY for key in supported_buckets)
            or len(set(supported_buckets)) != len(supported_buckets)):
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "holdout_gate_supported_buckets_invalid"}
    if (not isinstance(sparse_buckets, list)
            or any(key not in BUCKET_BY_KEY for key in sparse_buckets)
            or len(set(sparse_buckets)) != len(sparse_buckets)):
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "holdout_gate_sparse_buckets_invalid"}
    artifact_supported = {
        key for key, entry in (artifact.get("buckets") or {}).items()
        if isinstance(entry, dict) and entry.get("supported")}
    if set(supported_buckets) != artifact_supported:
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "holdout_gate_supported_buckets_not_artifact_support"}
    if set(supported_buckets) & set(sparse_buckets):
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "holdout_gate_buckets_overlap"}
    if set(sparse_buckets) != set(BUCKET_BY_KEY) - set(supported_buckets):
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "holdout_gate_sparse_buckets_incomplete"}
    for key in supported_buckets:
        counts = (fit_summary.get("buckets") or {}).get(key) or {}
        if (counts.get("fitOutcomes", 0) < MIN_BUCKET_EVIDENCE
                or counts.get("fitBlocks", 0) < MIN_BUCKET_BLOCKS
                or counts.get("verifiedTimingCases", 0) < MIN_BUCKET_VERIFIED_CASES):
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": f"holdout_supported_bucket_without_fit_ledger_support:{key}"}
    pooled_metrics = (_first_value(holdout_gate, ("pooledMetrics",))
                      or holdout_gate.get("pooled"))
    candidate_metrics = (_first_value(holdout_gate, ("candidateMetrics",))
                         or holdout_gate.get("candidate"))
    uncertainty = (_first_value(holdout_gate, ("uncertainty",))
                   or holdout_gate.get("pairedDifference"))
    provenance = holdout_gate.get("provenance")
    timing_coverage = (_first_value(holdout_gate, ("timingCoverage",))
                       or holdout_gate.get("timing_coverage"))
    for label, value in (("pooled_metrics", pooled_metrics),
                         ("candidate_metrics", candidate_metrics),
                         ("uncertainty", uncertainty),
                         ("provenance", provenance),
                         ("timing_coverage", timing_coverage)):
        if not isinstance(value, dict):
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": f"holdout_gate_{label}_missing"}
    candidate_applied_to_sparse = bool(
        holdout_gate.get("candidateAppliedToSparse", False))
    try:
        gate_result = release_gate(
            pooled_metrics, candidate_metrics, uncertainty,
            provenance=provenance, timing_coverage=timing_coverage,
            supported_buckets=list(supported_buckets),
            sparse_buckets=list(sparse_buckets),
            candidate_applied_to_sparse=candidate_applied_to_sparse,
            artifact_validation=artifact_validation)
    except Exception as error:
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": f"release_gate_error:{type(error).__name__}"}
    if not gate_result.get("passed") or gate_result.get("blockers"):
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "release_gate_failed",
            "blockers": list(gate_result.get("blockers") or [])}
    if holdout_gate.get("passed") is False:
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "holdout_gate_marked_failed"}
    if holdout_gate.get("blockers"):
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "holdout_gate_has_blockers"}
    return True, None, {
        "gateVersion": gate_version,
        "sha256": hashlib.sha256(_canonical(holdout_gate).encode()).hexdigest(),
        "holdoutCutoff": holdout_cutoff.isoformat(),
        "holdoutStart": holdout_start.isoformat(),
        "supportedBuckets": list(supported_buckets),
        "sparseBuckets": list(sparse_buckets),
        "gatePassed": True,
        "blockers": [],
        "artifactValidation": dict(artifact_validation),
        "provenanceCaseCount": int(provenance.get("holdoutCases") or 0),
        "timingCoverageOverall": (
            timing_coverage.get("overall") if isinstance(timing_coverage, dict)
            else None),
    }


def _validate_source_evidence(source_evidence, artifact, artifact_sha,
                              model_version, scoring_version, release_cutoff):
    markers = _inspect_evidence_markers(source_evidence, "sourceEvidence")
    if markers:
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "markers": markers, "error": "fixture_or_diagnostic_source_evidence"}
    if not isinstance(source_evidence, dict):
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "source_evidence_not_mapping"}
    if source_evidence.get("verified") is not True:
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "source_evidence_not_verified"}
    source_id = _first_value(
        source_evidence, ("sourceId", "holdoutId", "evidenceId",
                          "sourceManifestId"))
    if not isinstance(source_id, str) or not source_id.strip():
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "source_evidence_id_required"}
    source_kind = _first_value(
        source_evidence, ("sourceKind", "kind", "evidenceType", "sourceType"))
    if not isinstance(source_kind, str) or not source_kind.strip():
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "source_evidence_kind_required"}
    manifest_sha = _first_value(
        source_evidence, ("sourceManifestSha256", "manifestSha256",
                          "sourceSha256", "manifestDigest", "digest"))
    if not _is_sha256_text(manifest_sha):
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "source_evidence_manifest_sha256_required"}
    verifier = _first_value(
        source_evidence, ("verifiedBy", "independentVerifier", "verifier",
                          "verificationSource"))
    if not verifier:
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "source_evidence_verifier_required"}
    verified_at_value = _first_value(
        source_evidence, ("verifiedAt", "observedAt", "maxAvailability",
                          "availableAt"))
    if verified_at_value is None:
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "source_evidence_verified_at_required"}
    try:
        verified_at = _parse_cutoff_boundary(verified_at_value, "verifiedAt")
    except (TypeError, ValueError):
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "source_evidence_verified_at_invalid"}
    if verified_at > release_cutoff:
        return False, FALLBACK_RELEASE_CUTOFF, {
            "error": "source_evidence_verified_after_release_cutoff"}
    version_value = _first_value(
        source_evidence, ("artifactVersion", "calibrationVersion"))
    if version_value is not None and str(version_value) != str(
            artifact.get("calibrationVersion")):
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "source_evidence_artifact_version_mismatch"}
    evidence_sha = _first_value(
        source_evidence, ("artifactSha256", "artifactDigest", "artifactHash"))
    if evidence_sha is not None and str(evidence_sha).lower() != artifact_sha:
        return False, FALLBACK_RELEASE_EVIDENCE, {
            "error": "source_evidence_artifact_digest_mismatch"}
    evidence_kind = source_evidence.get("evidenceKind")
    if isinstance(evidence_kind, str):
        low = evidence_kind.strip().lower()
        if any(token in low for token in _FIXTURE_MARKER_TOKENS):
            return False, FALLBACK_RELEASE_EVIDENCE, {
                "error": "source_evidence_fixture_kind"}
    return True, None, {
        "sourceId": str(source_id),
        "sourceKind": str(source_kind),
        "manifestSha256": manifest_sha.lower(),
        "verified": True,
        "verifiedBy": verifier if isinstance(verifier, str) else _canonical(verifier),
        "verifiedAt": verified_at.isoformat(),
        "sha256": hashlib.sha256(_canonical(source_evidence).encode()).hexdigest(),
    }


def _validate_c12_selection_binding(document, *, model_version, scoring_version):
    """Optionally gate embedded C12 released-calibration selection evidence.

    C14 does not change released pooled calibration selection, but if a lead
    release document embeds C12 selection/release-check/manifest evidence it
    must be a real predeclared non-retained release-check selection with frozen
    predictions preserved and no synthetic/historical/deployment-refit claim.
    """
    if not isinstance(document, dict):
        return True, None, {}
    if not any(key in document for key in (
            "releaseCheck", "fitManifest", "selectionGate", "deploymentRefit")):
        return True, None, {}
    selection_gate = document.get("selectionGate")
    if not isinstance(selection_gate, dict):
        selection_gate = {}
    release_check = document.get("releaseCheck")
    if not isinstance(release_check, dict):
        release_check = selection_gate.get("releaseCheck")
    fit_manifest = document.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        fit_manifest = selection_gate.get("fitManifest")
    if not isinstance(release_check, dict):
        return False, "c12_release_check_mapping_required", {}
    if not isinstance(fit_manifest, dict):
        return False, "c12_fit_manifest_mapping_required", {}
    if (release_check.get("gatePassed") is not True
            or release_check.get("failedReasons")):
        return False, "c12_release_check_gate_not_passed", {}
    if release_check.get("retainedDefault") is not False:
        return False, "c12_release_check_default_retained", {}
    evidence_class = str(release_check.get("evidenceClass") or "")
    if (evidence_class != "predeclared_release_check"
            or release_check.get("syntheticFixture") is True
            or release_check.get("historicalRetrospective") is True
            or release_check.get("untouchedReleaseCheck") is False):
        return False, (
            "c12_release_check_evidence_class_invalid:"
            f"{evidence_class or 'missing'}"), {}
    if (release_check.get("realEvidence") is not True
            or release_check.get("independentPerformanceEstimate") is not True):
        return False, "c12_release_check_real_evidence_required", {}
    if release_check.get("frozenPredictionsPreserved") is False:
        return False, "c12_release_check_frozen_predictions_not_preserved", {}
    if (release_check.get("releaseCheckOutcomesUsedInSelection") is True
            or release_check.get("releaseCheckOutcomesUsedInFrozenPredictions")
            is True):
        return False, "c12_release_check_outcome_leakage", {}
    manifest_sha = _first_value(
        fit_manifest, ("manifestSha256", "fitManifestSha256"))
    if not _is_sha256_text(manifest_sha):
        return False, "c12_fit_manifest_sha256_required", {}
    release_manifest_sha = _first_value(
        release_check, ("manifestSha256", "fitManifestSha256"))
    if (release_manifest_sha is not None
            and str(release_manifest_sha) != str(manifest_sha)):
        return False, "c12_fit_manifest_identity_mismatch", {}
    predeclaration_sha = _first_value(
        release_check, ("predeclarationSha256",))
    if (predeclaration_sha is not None
            and not _is_sha256_text(predeclaration_sha)):
        return False, "c12_predeclaration_sha256_invalid", {}
    for source in (fit_manifest, release_check):
        if (source.get("modelVersion") is not None
                and str(source.get("modelVersion")) != str(model_version)):
            return False, "c12_model_mismatch", {}
        if (source.get("scoringVersion") is not None
                and str(source.get("scoringVersion")) != str(scoring_version)):
            return False, "c12_scoring_mismatch", {}
    deployment_refit = document.get("deploymentRefit")
    if deployment_refit is None:
        deployment_refit = release_check.get("deploymentRefit")
    if isinstance(deployment_refit, dict):
        if deployment_refit.get("releaseCheckMetricsDescribeDeploymentRefit") is True:
            return False, "c12_deployment_refit_claims_release_check_metrics", {}
        if (deployment_refit.get("performed") is True
                and deployment_refit.get("usesReleaseCheckOutcomes") is True
                and deployment_refit.get("performanceClaim")
                != "none_requires_future_outcomes"):
            return False, "c12_deployment_refit_performance_claim_invalid", {}
    return True, None, {
        "c12FitManifestSha256": str(manifest_sha),
        "c12PredeclarationSha256": (str(predeclaration_sha)
                                    if predeclaration_sha else None),
        "c12ReleaseCheckEvidenceClass": evidence_class,
        "c12ReleaseCheckGatePassed": True,
        "c12DeploymentRefitPresent": isinstance(deployment_refit, dict),
    }


def _validate_reviewer(reviewer):
    if not isinstance(reviewer, dict):
        return False, "reviewer_decision_mapping_required"
    approved = reviewer.get("approved")
    decision = str(reviewer.get("decision") or "").strip().lower()
    if approved is not True or decision not in RELEASE_DECISIONS:
        return False, "explicit_reviewer_release_approval_required"
    identity = _first_value(
        reviewer, ("id", "reviewer", "reviewerId", "name", "role"))
    if not isinstance(identity, str) or not identity.strip():
        return False, "reviewer_identity_required"
    return True, None


def validate_release_selection(release, *, artifact=None, model_version=None,
                               scoring_version=None, origin=None,
                               target_date=None):
    """Validate a persisted reviewer release record and its artifact binding."""
    if not isinstance(release, dict):
        return {"valid": False, "reason": FALLBACK_RELEASE_INVALID}
    if (release.get("schemaVersion") != RELEASE_SCHEMA_VERSION
            or release.get("kind") != RELEASE_KIND):
        return {"valid": False, "reason": FALLBACK_RELEASE_INVALID}
    expected_version = f"{RELEASE_PREFIX}:{_release_digest(release)[:16]}"
    if release.get("releaseVersion") != expected_version:
        return {"valid": False, "reason": FALLBACK_RELEASE_MISMATCH}
    if (release.get("status") != "released"
            or release.get("validationMode", "production") != "production"
            or release.get("activationAllowed") is not True
            or release.get("structuralValidationOnly") is True
            or release.get("evidenceKind") not in (None, "real")):
        return {"valid": False, "reason": FALLBACK_RELEASE_EVIDENCE}
    gate = release.get("gate")
    if (not isinstance(gate, dict) or gate.get("passed") is not True
            or gate.get("blockers")):
        return {"valid": False, "reason": FALLBACK_RELEASE_EVIDENCE}
    binding = release.get("evidenceBinding")
    if (not isinstance(binding, dict)
            or binding.get("artifactSha256") != release.get("artifactSha256")
            or binding.get("calibrationVersion")
            != release.get("calibrationVersion")
            or binding.get("gatePassed") is not True):
        return {"valid": False, "reason": FALLBACK_RELEASE_EVIDENCE}
    reviewer = release.get("reviewer")
    ok, _ = _validate_reviewer(reviewer)
    if not ok:
        return {"valid": False, "reason": FALLBACK_RELEASE_INVALID}
    try:
        selected_at = _parse_utc(release.get("selectedAt"), "selectedAt")
        release_cutoff = _parse_utc(release.get("releaseCutoff"), "releaseCutoff")
    except ValueError:
        return {"valid": False, "reason": FALLBACK_RELEASE_CUTOFF}
    if selected_at is None or release_cutoff is None or release_cutoff > selected_at:
        return {"valid": False, "reason": FALLBACK_RELEASE_CUTOFF}
    if model_version is not None and str(release.get("modelVersion")) != str(model_version):
        return {"valid": False, "reason": FALLBACK_RELEASE_MISMATCH}
    if scoring_version is not None and str(release.get("scoringVersion")) != str(scoring_version):
        return {"valid": False, "reason": FALLBACK_RELEASE_MISMATCH}
    if artifact is not None:
        if not isinstance(artifact, dict):
            return {"valid": False, "reason": FALLBACK_RELEASE_ARTIFACT}
        if artifact_digest(artifact) != release.get("artifactSha256"):
            return {"valid": False, "reason": FALLBACK_RELEASE_MISMATCH}
        if str(release.get("calibrationVersion")) != str(
                artifact.get("calibrationVersion")):
            return {"valid": False, "reason": FALLBACK_RELEASE_MISMATCH}
        if str(release.get("modelVersion")) != str(artifact.get("modelVersion")):
            return {"valid": False, "reason": FALLBACK_RELEASE_MISMATCH}
        if str(release.get("scoringVersion")) != str(artifact.get("scoringVersion")):
            return {"valid": False, "reason": FALLBACK_RELEASE_MISMATCH}
        if _fit_date(release.get("fitCutoff")) != _fit_date(artifact.get("fitCutoff")):
            return {"valid": False, "reason": FALLBACK_RELEASE_MISMATCH}
        try:
            artifact_available = _parse_utc(artifact.get("availableAt"), "availableAt")
            if artifact.get("knownFrom") is not None:
                artifact_available = max(
                    artifact_available,
                    _parse_utc(artifact.get("knownFrom"), "knownFrom"))
            fit_boundary = _parse_cutoff_boundary(
                artifact.get("fitCutoff"), "fitCutoff")
        except ValueError:
            return {"valid": False, "reason": FALLBACK_RELEASE_CUTOFF}
        if artifact_available is None or artifact_available > release_cutoff:
            return {"valid": False, "reason": FALLBACK_RELEASE_CUTOFF}
        if fit_boundary >= release_cutoff:
            return {"valid": False, "reason": FALLBACK_RELEASE_CUTOFF}
        if origin is not None:
            try:
                origin_dt = _parse_utc(origin, "origin")
            except ValueError:
                return {"valid": False, "reason": FALLBACK_ARTIFACT_CUTOFF}
            if origin_dt is None:
                return {"valid": False, "reason": FALLBACK_ARTIFACT_CUTOFF}
            if selected_at > origin_dt or release_cutoff > origin_dt:
                return {"valid": False, "reason": FALLBACK_RELEASE_FUTURE}
            validation = validate_artifact(
                artifact, model_version=model_version,
                scoring_version=scoring_version, origin=origin,
                target_date=target_date)
            if not validation["valid"]:
                return {"valid": False, "reason": validation["reason"]}
    chain_validation = release_evidence.validate_evidence_chain(
        release, artifact=artifact, model_version=model_version,
        scoring_version=scoring_version)
    if not chain_validation["valid"]:
        reason = (FALLBACK_RELEASE_EVIDENCE_UNVERIFIED
                  if chain_validation.get("reason") == "unverified"
                  else FALLBACK_RELEASE_EVIDENCE)
        return {
            "valid": False,
            "reason": reason,
            "evidenceDetail": chain_validation.get("detail"),
        }
    return {
        "valid": True,
        "reason": None,
        "releaseVersion": release.get("releaseVersion"),
        "selectedAt": selected_at.isoformat(),
        "releaseCutoff": release_cutoff.isoformat(),
        "artifactSha256": release.get("artifactSha256"),
        "evidenceVersion": chain_validation.get("evidenceVersion"),
        "evidenceChainSha256": chain_validation.get("evidenceChainSha256"),
    }


def validate_artifact(artifact, *, model_version=None, scoring_version=None,
                      origin=None, target_date=None):
    """Validate structure, evidence metadata, keys and causal cutoffs."""
    if not isinstance(artifact, dict):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
    if artifact.get("schemaVersion") != SCHEMA_VERSION or artifact.get("kind") != KIND:
        return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
    if model_version is not None and str(artifact.get("modelVersion")) != str(model_version):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_MODEL}
    if scoring_version is not None and str(artifact.get("scoringVersion")) != str(scoring_version):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_SCORING}
    grid = artifact.get("grid")
    pooled = artifact.get("pooledCdf")
    buckets = artifact.get("buckets")
    if (not isinstance(grid, list) or len(grid) < 2 or not isinstance(pooled, list)
            or len(pooled) != len(grid) or not isinstance(buckets, dict)):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
    try:
        grid_values = [float(value) for value in grid]
    except (TypeError, ValueError):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
    if (not all(math.isfinite(value) for value in grid_values)
            or any(right <= left for left, right in zip(grid_values, grid_values[1:]))
            or abs(grid_values[0]) > 1e-9 or abs(grid_values[-1] - 1.0) > 1e-9
            or len(grid_values) != len(GRID)
            or any(abs(left - right) > 1e-9
                   for left, right in zip(grid_values, GRID.tolist()))):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}

    def valid_map(values):
        if not isinstance(values, list) or len(values) != len(GRID):
            return False
        try:
            numbers = [float(value) for value in values]
        except (TypeError, ValueError):
            return False
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in numbers):
            return False
        if any(right < left - 1e-12 for left, right in zip(numbers, numbers[1:])):
            return False
        return abs(numbers[0]) <= 1e-9 and abs(numbers[-1] - 1.0) <= 1e-9

    if not valid_map(pooled):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
    for bucket in LEAD_BUCKETS:
        entry = buckets.get(bucket["key"])
        if not isinstance(entry, dict) or not valid_map(entry.get("cdf")):
            return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
        candidate_map = entry.get("candidateCdf")
        if candidate_map is not None and not valid_map(candidate_map):
            return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
        if entry.get("supported"):
            if not valid_map(entry.get("cdf")) or not valid_map(candidate_map):
                return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
    if not artifact.get("calibrationVersion"):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
    identity = {key: value for key, value in _artifact_view(artifact).items()
                if key != "calibrationVersion"}
    try:
        expected_version = f"{VERSION_PREFIX}:{_digest(identity)[:16]}"
    except (TypeError, ValueError):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
    if artifact.get("calibrationVersion") != expected_version:
        return {"valid": False, "reason": FALLBACK_ARTIFACT_KEY}

    # Evidence contract / metadata consistency (C02/C13/C14 handoff).
    diagnostic_only = bool(artifact.get("diagnosticOnly"))
    authoritative = bool(artifact.get("authoritativeEligible"))
    production_eligible = bool(artifact.get("productionEligible"))
    structural_only = bool(artifact.get("structuralValidationOnly"))
    if artifact.get("activationAllowed") is True:
        return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
    if diagnostic_only and (authoritative or production_eligible):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
    if authoritative and (structural_only or diagnostic_only):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
    evidence_kind = artifact.get("evidenceKind")
    if authoritative and evidence_kind in {"contract_fixture", "synthetic_fixture",
                                           "diagnostic_fixture"}:
        return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
    if authoritative and (artifact.get("markers") or []):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
    for field in ("productVersion", "evidenceContractVersion", "ledgerVersion",
                  "fitManifestVersion"):
        if not artifact.get(field):
            return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
    fit_manifest = artifact.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
    if (fit_manifest.get("manifestVersion") != FIT_MANIFEST_VERSION
            or fit_manifest.get("productVersion") != artifact.get("productVersion")
            or fit_manifest.get("cdfVersion") != artifact.get("cdfVersion")
            or fit_manifest.get("evidenceContractVersion") != artifact.get("evidenceContractVersion")
            or fit_manifest.get("ledgerVersion") != artifact.get("ledgerVersion")
            or str(fit_manifest.get("modelVersion")) != str(artifact.get("modelVersion"))
            or str(fit_manifest.get("scoringVersion")) != str(artifact.get("scoringVersion"))
            or fit_manifest.get("fitCutoff") != artifact.get("fitCutoff")
            or fit_manifest.get("diagnosticOnly") != diagnostic_only
            or fit_manifest.get("authoritativeEligible") != authoritative
            or fit_manifest.get("productionEligible") != production_eligible
            or fit_manifest.get("activationAllowed") is True):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
    membership = fit_manifest.get("membership")
    if not isinstance(membership, dict):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
    expected_membership_digest = evidence.digest({
        key: value for key, value in membership.items()
        if key != "membershipDigest"})
    if membership.get("membershipDigest") != expected_membership_digest:
        return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
    compact_ledger = artifact.get("ledger")
    if not isinstance(compact_ledger, dict):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
    if (compact_ledger.get("fitCutoff") != artifact.get("fitCutoff")
            or str(compact_ledger.get("modelVersion", artifact.get("modelVersion")))
            != str(artifact.get("modelVersion"))
            or str(compact_ledger.get("scoringVersion", artifact.get("scoringVersion")))
            != str(artifact.get("scoringVersion"))
            or compact_ledger.get("ledgerHash") != fit_manifest.get("ledgerHash")
            or compact_ledger.get("authoritativeEligible") != authoritative
            or compact_ledger.get("diagnosticOnly") != diagnostic_only):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
    supplied_verification = artifact.get("suppliedLedgerVerification")
    validated_identity = artifact.get("validatedLedgerIdentity")
    if supplied_verification is not None:
        if not isinstance(supplied_verification, dict) \
                or not isinstance(supplied_verification.get("verified"), bool):
            return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
        if supplied_verification.get("verified") is True:
            if not isinstance(validated_identity, dict) or not authoritative:
                return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
        else:
            if validated_identity is not None or authoritative:
                return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
        if (supplied_verification.get("holdoutAuthority") is True
                or supplied_verification.get("holdoutVerified") is True
                or supplied_verification.get("activationAllowed") is True):
            return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
    if validated_identity is not None:
        ok, _identity_reason = evidence.validated_ledger_identity_valid(
            validated_identity,
            ledger_hash=fit_manifest.get("ledgerHash"),
            membership_digest=evidence.digest(compact_ledger.get("membership") or {}),
            model_version=artifact.get("modelVersion"),
            scoring_version=artifact.get("scoringVersion"),
            fit_cutoff=artifact.get("fitCutoff"),
            available_at=artifact.get("availableAt"))
        if not ok:
            return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
        expected_identity_hash = validated_identity.get("identityHash")
        if (fit_manifest.get("validatedLedgerIdentityHash")
                != expected_identity_hash
                or (fit_manifest.get("cacheKeyComponents") or {}).get(
                    "validatedLedgerIdentityHash") != expected_identity_hash):
            return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
    elif fit_manifest.get("validatedLedgerIdentityHash") is not None:
        return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}
    if (authoritative and isinstance(supplied_verification, dict)
            and supplied_verification.get("verified") is not True):
        return {"valid": False, "reason": FALLBACK_ARTIFACT_METADATA}

    try:
        cutoff = evidence.normalize_cutoff(artifact.get("fitCutoff"), "fitCutoff")
        available = evidence.parse_availability(artifact.get("availableAt"), "availableAt")
        known_from = None
        if artifact.get("knownFrom") is not None:
            known_from = evidence.parse_availability(artifact.get("knownFrom"), "knownFrom")
    except ValueError:
        return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
    if available is None:
        return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
    if available["_dt"] < cutoff["_dt"]:
        return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
    effective_available = (max(available["_dt"], known_from["_dt"])
                           if known_from is not None else available["_dt"])
    max_input = fit_manifest.get("maxInputAvailability")
    if max_input is not None:
        try:
            max_input_dt = evidence.parse_timestamp(max_input, "maxInputAvailability")
        except ValueError:
            return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
        if max_input_dt > cutoff["_dt"]:
            return {"valid": False, "reason": FALLBACK_ARTIFACT_CUTOFF}
    if origin is not None:
        origin_date = None
        origin_dt = None
        try:
            if isinstance(origin, datetime) or len(str(origin).strip()) > 10:
                origin_dt = _parse_utc(origin, "origin")
                origin_date = origin_dt.date()
            else:
                origin_date = _fit_date(origin)
        except ValueError:
            return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
        if origin_date is None:
            return {"valid": False, "reason": FALLBACK_ARTIFACT_INVALID}
        if origin_dt is not None:
            if cutoff["_dt"] >= origin_dt:
                return {"valid": False, "reason": FALLBACK_ARTIFACT_CUTOFF}
        elif cutoff["_dt"].date() >= origin_date:
            return {"valid": False, "reason": FALLBACK_ARTIFACT_CUTOFF}
        if origin_dt is not None:
            if effective_available > origin_dt:
                return {"valid": False, "reason": FALLBACK_ARTIFACT_FUTURE}
        elif effective_available.date() > origin_date:
            return {"valid": False, "reason": FALLBACK_ARTIFACT_FUTURE}
        if target_date is not None:
            target = _fit_date(target_date)
            if target is not None and cutoff["_dt"].date() >= target:
                return {"valid": False, "reason": FALLBACK_ARTIFACT_CUTOFF}
    elif target_date is not None:
        target = _fit_date(target_date)
        if target is not None and cutoff["_dt"].date() >= target:
            return {"valid": False, "reason": FALLBACK_ARTIFACT_CUTOFF}
    return {
        "valid": True,
        "reason": None,
        "authoritativeEligible": authoritative,
        "productionEligible": production_eligible,
        "diagnosticOnly": diagnostic_only,
        "structuralValidationOnly": structural_only,
        "fitCutoff": cutoff["boundary"],
        "fitCutoffDateOnly": bool(cutoff["dateOnly"]),
        "fitCutoffSemantics": cutoff["semantics"],
        "availableAt": available["value"],
        "maxInputAvailability": max_input,
        "evidenceKind": evidence_kind,
        "markers": list(artifact.get("markers") or []),
    }


def _kernel_map(entry, lead, prior, bandwidth):
    leads = np.asarray(entry.get("fitLeadHours") or [], dtype=float)
    pits = np.asarray(entry.get("fitPits") or [], dtype=float)
    if not len(leads) or len(pits) != len(leads):
        return None, 0.0
    log_lead = math.log(max(float(lead), 1e-9))
    distances = np.log(np.maximum(leads, 1e-9)) - log_lead
    weights = np.exp(-0.5 * (distances / float(bandwidth)) ** 2)
    total = float(weights.sum())
    if total <= 0 or not math.isfinite(total):
        return None, 0.0
    ess = total * total / float(np.dot(weights, weights))
    if ess < MIN_CONTINUOUS_ESS:
        return None, ess
    return weighted_fit_map(pits, weights=weights, prior=prior), ess


def _validate_release_proof(artifact, release_proof):
    """Validate an explicit deployment release binding for C14 handoff.

    A fit artifact's ``active`` Boolean, self-asserted sample/support counts
    and research tuning mode never constitute a release.  Deployment requires
    an explicit reviewer-approved proof bound to the exact immutable artifact
    version, ledger hash and fit manifest product/CDF versions.
    """
    if not isinstance(release_proof, dict):
        return {"valid": False, "reason": "release_proof_required"}
    if artifact.get("authoritativeEligible") is not True \
            or artifact.get("productionEligible") is not True \
            or artifact.get("diagnosticOnly") or artifact.get("structuralValidationOnly"):
        return {"valid": False, "reason": "artifact_not_authoritative"}
    if artifact.get("activationAllowed") is True:
        return {"valid": False, "reason": "artifact_activation_flag_not_allowed"}
    approved = (release_proof.get("approved") is True
                or release_proof.get("releaseApproved") is True)
    if not approved:
        return {"valid": False, "reason": "explicit_reviewer_approval_required"}
    if release_proof.get("calibrationVersion") != artifact.get("calibrationVersion"):
        return {"valid": False, "reason": "release_calibration_version_mismatch"}
    manifest = artifact.get("fitManifest") if isinstance(artifact.get("fitManifest"), dict) else {}
    expected_ledger_hash = manifest.get("ledgerHash") or (
        artifact.get("ledger") or {}).get("ledgerHash")
    if expected_ledger_hash and release_proof.get("ledgerHash") != expected_ledger_hash:
        return {"valid": False, "reason": "release_ledger_hash_mismatch"}
    if release_proof.get("productVersion") is not None \
            and release_proof.get("productVersion") != artifact.get("productVersion"):
        return {"valid": False, "reason": "release_product_version_mismatch"}
    if release_proof.get("fitManifestVersion") is not None \
            and release_proof.get("fitManifestVersion") != artifact.get("fitManifestVersion"):
        return {"valid": False, "reason": "release_fit_manifest_version_mismatch"}
    gate_passed = (release_proof.get("gatePassed") is True
                   or release_proof.get("releaseGatePassed") is True
                   or release_proof.get("validationPassed") is True)
    if not gate_passed:
        return {"valid": False, "reason": "release_gate_validation_required"}
    reviewer = release_proof.get("approvedBy") or release_proof.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        return {"valid": False, "reason": "release_reviewer_required"}
    try:
        approved_at = evidence.parse_timestamp(
            release_proof.get("approvedAt"), "release.approvedAt")
    except ValueError:
        return {"valid": False, "reason": "release_approval_timestamp_invalid"}
    if approved_at is None:
        return {"valid": False, "reason": "release_approval_timestamp_required"}
    return {
        "valid": True,
        "reason": None,
        "approvedBy": reviewer.strip(),
        "approvedAt": approved_at.isoformat(),
        "calibrationVersion": release_proof.get("calibrationVersion"),
        "ledgerHash": release_proof.get("ledgerHash"),
        "gatePassed": True,
    }


def _selection_base_metadata(artifact, *, issued_iso, timing_issued, timing,
                             tipoff, model_version, scoring_version,
                             external_pooled, pooled_version):
    return {
        "calibrationVersion": None,
        "candidateVersion": (artifact.get("calibrationVersion")
                             if isinstance(artifact, dict) else None),
        "candidateActive": False,
        "candidateApplied": False,
        "diagnosticOnly": False,
        "modelVersion": model_version,
        "scoringVersion": scoring_version,
        "leadHours": None,
        "leadBucket": None,
        "selectionSource": "pooled_baseline",
        "fallbackStatus": "pooled_baseline",
        "fallbackReason": FALLBACK_NO_ARTIFACT,
        "pooledMapAvailable": external_pooled is not None,
        "pooledCalibrationVersion": pooled_version,
        "artifactPresent": bool(artifact is not None),
        "fallback": True,
        "sampleSizes": None,
        "bucketFallbackReason": None,
        "fitCutoff": None,
        "availableAt": None,
        "rejectionReason": None,
        "issuedAt": issued_iso or timing_issued,
        "timingStatus": (timing or {}).get("timingStatus"),
        "tipoffSource": (timing or {}).get("tipoffSource"),
        "tipoff": (timing or {}).get("tipoff") or (_iso_utc(tipoff) if tipoff else None),
        "scheduledFallback": bool((timing or {}).get("scheduledFallback", False)),
        "timingVerified": bool((timing or {}).get("timingVerified", False)),
        "scheduleRevisionId": (timing or {}).get("scheduleRevisionId"),
        "scheduleRevisionKnownFrom": (timing or {}).get("scheduleRevisionKnownFrom"),
        "candidateSupport": None,
    }


def _extend_release_metadata(metadata):
    """Add release/applied-map metadata only when a lead artifact is involved.

    Ordinary no-artifact forecasts keep the exact legacy metadata shape so
    existing default forecast/snapshot digests remain unchanged.
    """
    metadata.setdefault("candidateRejectionReason", None)
    metadata.setdefault("appliedMapSource", "none")
    metadata.setdefault("appliedMapVersion", None)
    metadata.setdefault("releaseVersion", None)
    metadata.setdefault("releaseSelectedAt", None)
    metadata.setdefault("releaseCutoff", None)
    metadata.setdefault("releaseSource", None)
    metadata.setdefault("releaseValid", False)
    metadata.setdefault("releaseRejectionReason", None)
    metadata.setdefault("releaseEvidenceVersion", None)
    metadata.setdefault("releaseEvidenceChainVerified", False)
    metadata.setdefault("activationAllowed", False)
    metadata.setdefault("latestCandidateVersion", metadata.get("candidateVersion"))


def _normalize_external_pooled(pooled_cdf):
    if pooled_cdf is None:
        return None
    try:
        return list(pooled_cdf)
    except TypeError:
        # Preserve non-sequence sentinels/opaque maps for callers that
        # forward the pooled value to a custom draw resampler.
        return pooled_cdf


def _select_calibration_production(artifact, *, issued_at=None, tipoff=None,
                                   lead_hours_value=None, pooled_cdf=None,
                                   model_version=None, scoring_version=None,
                                   timing=None, target_date=None, active=None,
                                   release=None, pooled_version=None):
    """Production selection: only an explicitly released artifact can apply.

    All fallback paths use only the externally supplied released pooled CDF
    (or ``None``).  A research artifact's own ``pooledCdf`` is never used as an
    ordinary default forecast fallback.
    """
    external_pooled = _normalize_external_pooled(pooled_cdf)
    issued_iso = None
    if issued_at:
        try:
            issued_iso = _iso_utc(issued_at)
        except ValueError:
            issued_iso = None
    timing_issued = (timing or {}).get("issuedAt") if isinstance(timing, dict) else None
    metadata = _selection_base_metadata(
        artifact, issued_iso=issued_iso, timing_issued=timing_issued,
        timing=timing, tipoff=tipoff, model_version=model_version,
        scoring_version=scoring_version, external_pooled=external_pooled,
        pooled_version=pooled_version)
    if artifact is not None or release is not None:
        _extend_release_metadata(metadata)

    def result(cdf, *, reason, status="pooled_baseline", source="pooled_baseline",
               fallback=True, candidate_applied=False, candidate_active=None):
        metadata["fallbackReason"] = reason
        metadata["fallbackStatus"] = status
        metadata["selectionSource"] = source
        metadata["fallback"] = bool(fallback)
        metadata["candidateApplied"] = bool(candidate_applied)
        if candidate_active is not None:
            metadata["candidateActive"] = bool(candidate_active)
        if candidate_applied:
            metadata["calibrationVersion"] = (
                artifact.get("calibrationVersion") if isinstance(artifact, dict)
                else None)
            if "appliedMapSource" in metadata:
                metadata["appliedMapSource"] = "released_lead_specific"
                metadata["appliedMapVersion"] = metadata["calibrationVersion"]
        else:
            metadata["calibrationVersion"] = None
            if "appliedMapSource" in metadata:
                if cdf is not None:
                    metadata["appliedMapSource"] = "released_pooled"
                    metadata["appliedMapVersion"] = pooled_version
                else:
                    metadata["appliedMapSource"] = "none"
                    metadata["appliedMapVersion"] = None
        return {"cdf": cdf, "metadata": metadata}

    if timing:
        metadata["timingStatus"] = timing.get("timingStatus")
        metadata["tipoffSource"] = timing.get("tipoffSource")
        metadata["tipoff"] = timing.get("tipoff") or metadata["tipoff"]
        metadata["scheduledFallback"] = bool(timing.get("scheduledFallback", False))
        metadata["timingVerified"] = bool(timing.get("timingVerified", False))
        metadata["scheduleRevisionId"] = timing.get("scheduleRevisionId")
        metadata["scheduleRevisionKnownFrom"] = timing.get("scheduleRevisionKnownFrom")
    if timing and timing.get("timingStatus") in {"unknown", "unresolved"}:
        return result(external_pooled, reason=FALLBACK_MISSING_TIPOFF)
    if lead_hours_value is None:
        if timing and timing.get("leadHours") is not None:
            lead_hours_value = timing.get("leadHours")
        elif issued_at is not None and tipoff is not None:
            try:
                lead_hours_value = lead_hours(issued_at, tipoff)
            except ValueError:
                return result(external_pooled, reason=FALLBACK_INVALID_TIMESTAMP)
        elif not metadata.get("tipoff"):
            return result(external_pooled, reason=FALLBACK_MISSING_TIPOFF)
        else:
            return result(external_pooled, reason=FALLBACK_INVALID_LEAD)
    try:
        h = float(lead_hours_value)
    except (TypeError, ValueError):
        h = None
    metadata["leadHours"] = round(h, 6) if h is not None and math.isfinite(h) else None
    bucket = lead_bucket(h)
    metadata["leadBucket"] = bucket
    if h is None or not math.isfinite(h) or h <= 0 or bucket is None:
        return result(external_pooled, reason=FALLBACK_INVALID_LEAD)

    # Even with no lead artifact the released pooled map (or none) is the
    # published default.
    if artifact is None:
        reason = (FALLBACK_NO_POOLED_MAP if external_pooled is None
                  else FALLBACK_NO_ARTIFACT)
        return result(external_pooled, reason=reason)

    origin_value = metadata.get("issuedAt")
    validation = validate_artifact(
        artifact, model_version=model_version, scoring_version=scoring_version,
        origin=origin_value, target_date=target_date)
    if (validation["valid"] and origin_value is None
            and isinstance(artifact, dict)
            and (artifact.get("active") or active is True
                 or release is not None or artifact.get("_release") is not None)):
        validation = {"valid": False, "reason": FALLBACK_ARTIFACT_CUTOFF}
    metadata["fitCutoff"] = (artifact.get("fitCutoff")
                             if isinstance(artifact, dict) else None)
    metadata["availableAt"] = (artifact.get("availableAt")
                               if isinstance(artifact, dict) else None)
    if isinstance(artifact, dict):
        metadata["fitCutoffDateOnly"] = bool(artifact.get("fitCutoffDateOnly"))
        metadata["fitCutoffSemantics"] = artifact.get("fitCutoffSemantics")
        metadata["diagnosticSelection"] = False
        metadata["releaseRequired"] = True
        metadata["artifactDiagnosticOnly"] = bool(artifact.get("diagnosticOnly"))
        metadata["artifactAuthoritativeEligible"] = bool(artifact.get("authoritativeEligible"))
        metadata["artifactProductionEligible"] = bool(artifact.get("productionEligible"))
        metadata["artifactEvidenceKind"] = artifact.get("evidenceKind")
        metadata["artifactStructuralValidationOnly"] = bool(
            artifact.get("structuralValidationOnly"))
        metadata["evidenceContractVersion"] = artifact.get("evidenceContractVersion")
        metadata["productVersion"] = artifact.get("productVersion")
        metadata["fitManifestVersion"] = artifact.get("fitManifestVersion")
        metadata["maxInputAvailability"] = artifact.get("maxInputAvailability")
        metadata["artifactBlockers"] = list(artifact.get("blockers") or [])
        metadata["artifactMarkers"] = list(artifact.get("markers") or [])
    metadata["candidateSupport"] = {
        key: {"supported": bool((entry or {}).get("supported")),
              "fitSupported": bool((entry or {}).get("fitSupported")),
              "verifiedTimingSupported": bool((entry or {}).get("verifiedTimingSupported")),
              "source": (entry or {}).get("source"),
              "fallbackReason": (entry or {}).get("fallbackReason"),
              "sampleSizes": (entry or {}).get("sampleSizes")}
        for key, entry in (artifact.get("buckets") or {}).items()
    } if isinstance(artifact, dict) and isinstance(artifact.get("buckets"), dict) else {}
    if "latestCandidateVersion" in metadata:
        metadata["latestCandidateVersion"] = metadata.get("candidateVersion")
    if artifact.get("_legacyPointer") if isinstance(artifact, dict) else False:
        reason = FALLBACK_LEGACY_POINTER
        metadata["rejectionReason"] = reason
        metadata["candidateRejectionReason"] = reason
        return result(external_pooled, reason=reason, status="pooled_fallback",
                      source="pooled_fallback", candidate_active=False)
    if not validation["valid"]:
        metadata["rejectionReason"] = validation["reason"]
        if "candidateRejectionReason" in metadata:
            metadata["candidateRejectionReason"] = validation["reason"]
        # Preserve the specific rejection (model/scoring/future/cutoff/key)
        # even when no external pooled map is available; pooledMapAvailable
        # and cdf=None already report that no map could be applied.
        return result(external_pooled, reason=validation["reason"],
                      status="pooled_fallback", source="pooled_fallback")
    artifact_markers = _inspect_evidence_markers(
        _artifact_view(artifact), "artifact")
    if artifact_markers:
        reason = FALLBACK_DIAGNOSTIC_ARTIFACT
        metadata["rejectionReason"] = reason
        metadata["candidateRejectionReason"] = reason
        metadata["artifactMarkers"] = artifact_markers
        return result(external_pooled, reason=reason, status="pooled_fallback",
                      source="pooled_fallback")
    effective_release = release
    if effective_release is None and isinstance(artifact, dict):
        effective_release = artifact.get("_release")
    if isinstance(effective_release, dict):
        metadata["releaseVersion"] = effective_release.get("releaseVersion")
        metadata["releaseSelectedAt"] = effective_release.get("selectedAt")
        metadata["releaseCutoff"] = effective_release.get("releaseCutoff")
        metadata["releaseSource"] = (
            effective_release.get("source")
            or (effective_release.get("reviewer") or {}).get("id")
            if isinstance(effective_release.get("reviewer"), dict)
            else effective_release.get("source"))
    if not isinstance(effective_release, dict):
        if artifact.get("active") or active is True:
            reason = FALLBACK_RELEASE_REQUIRED
            status = "pooled_fallback"
            source = "pooled_fallback"
        else:
            reason = (FALLBACK_CANDIDATE_INACTIVE if external_pooled is not None
                      else FALLBACK_NO_POOLED_MAP)
            status = "pooled_baseline"
            source = "pooled_baseline"
        metadata["candidateRejectionReason"] = (
            FALLBACK_RELEASE_REQUIRED if artifact.get("active") or active is True
            else FALLBACK_CANDIDATE_INACTIVE)
        metadata["rejectionReason"] = metadata["candidateRejectionReason"]
        return result(external_pooled, reason=reason, status=status,
                      source=source, candidate_active=False)
    release_validation = validate_release_selection(
        effective_release, artifact=artifact, model_version=model_version,
        scoring_version=scoring_version, origin=origin_value,
        target_date=target_date)
    if not release_validation["valid"]:
        reason = release_validation["reason"]
        metadata["releaseRejectionReason"] = reason
        metadata["rejectionReason"] = reason
        metadata["candidateRejectionReason"] = reason
        metadata["releaseEvidenceChainVerified"] = False
        return result(external_pooled, reason=reason, status="pooled_fallback",
                      source="pooled_fallback", candidate_active=False)
    metadata["releaseValid"] = True
    metadata["releaseRejectionReason"] = None
    metadata["releaseEvidenceVersion"] = release_validation.get("evidenceVersion")
    metadata["releaseEvidenceChainVerified"] = bool(
        release_validation.get("evidenceVersion"))
    entry = (artifact.get("buckets") or {}).get(bucket) or {}
    metadata["sampleSizes"] = entry.get("sampleSizes")
    metadata["bucketFallbackReason"] = entry.get("fallbackReason")
    # The production fallback map is always the externally supplied released
    # pooled CDF; never the research artifact's own pooledCdf.
    fallback_cdf = external_pooled
    if not entry.get("supported") or not entry.get("verifiedTimingSupported", True):
        reason = entry.get("fallbackReason") or FALLBACK_SPARSE_BUCKET
        metadata["candidateRejectionReason"] = reason
        return result(fallback_cdf, reason=reason, status="pooled_fallback",
                      source="pooled_fallback", candidate_active=True)
    effective_entry = entry
    hyper = artifact.get("hyperparameters") or {}
    bandwidth = hyper.get("continuousBandwidth")
    if bandwidth is not None:
        kernel_cdf, ess = _kernel_map(entry, h, hyper.get("prior", DEFAULT_PRIOR),
                                      bandwidth)
        metadata["continuousEffectiveSampleSize"] = round(float(ess), 4)
        if kernel_cdf is None:
            metadata["calibrationVersion"] = artifact.get("calibrationVersion")
            return result(
                effective_entry["cdf"], reason=FALLBACK_CONTINUOUS_SPARSE,
                status="bucket_fallback",
                source="released_lead_specific_bucket_fallback",
                fallback=True, candidate_applied=True, candidate_active=True)
        shrunk = shrink_maps(artifact.get("pooledCdf"), kernel_cdf,
                             hyper.get("shrinkage", DEFAULT_SHRINKAGE))
        metadata["calibrationVersion"] = artifact.get("calibrationVersion")
        return result(
            shrunk, reason=None, status="applied",
            source="continuous_lead_specific", fallback=False,
            candidate_applied=True, candidate_active=True)
    metadata["calibrationVersion"] = artifact.get("calibrationVersion")
    return result(
        effective_entry["cdf"], reason=None, status="applied",
        source="lead_specific_bucket", fallback=False,
        candidate_applied=True, candidate_active=True)


def _select_calibration_diagnostic(artifact, *, issued_at=None, tipoff=None,
                                   lead_hours_value=None, pooled_cdf=None,
                                   model_version=None, scoring_version=None,
                                   timing=None, target_date=None, active=None,
                                   allow_unverified_timing=False,
                                   pooled_version=None):
    """Explicit diagnostic/research selection path; never used by refresh."""
    external_pooled = _normalize_external_pooled(pooled_cdf)
    issued_iso = None
    if issued_at:
        try:
            issued_iso = _iso_utc(issued_at)
        except ValueError:
            issued_iso = None
    timing_issued = (timing or {}).get("issuedAt") if isinstance(timing, dict) else None
    metadata = _selection_base_metadata(
        artifact, issued_iso=issued_iso, timing_issued=timing_issued,
        timing=timing, tipoff=tipoff, model_version=model_version,
        scoring_version=scoring_version, external_pooled=external_pooled,
        pooled_version=pooled_version)
    if artifact is not None:
        _extend_release_metadata(metadata)
    metadata["diagnosticOnly"] = True
    if "activationAllowed" in metadata:
        metadata["activationAllowed"] = False
    else:
        metadata["activationAllowed"] = False

    def result(cdf, *, reason, status="diagnostic_pooled_baseline",
               source="diagnostic_pooled", fallback=True,
               candidate_applied=False, candidate_active=False):
        metadata["fallbackReason"] = reason
        metadata["fallbackStatus"] = status
        metadata["selectionSource"] = source
        metadata["fallback"] = bool(fallback)
        metadata["candidateApplied"] = bool(candidate_applied)
        metadata["candidateActive"] = bool(candidate_active)
        metadata["activationAllowed"] = False
        if candidate_applied:
            metadata["calibrationVersion"] = (
                artifact.get("calibrationVersion") if isinstance(artifact, dict)
                else None)
            if "appliedMapSource" in metadata:
                metadata["appliedMapSource"] = "diagnostic_research"
                metadata["appliedMapVersion"] = metadata["calibrationVersion"]
        else:
            metadata["calibrationVersion"] = None
            if "appliedMapSource" in metadata:
                if cdf is not None:
                    metadata["appliedMapSource"] = (
                        "diagnostic_artifact_pooled"
                        if artifact is not None and external_pooled is None
                        else "diagnostic_pooled")
                    metadata["appliedMapVersion"] = (
                        artifact.get("calibrationVersion")
                        if artifact is not None and external_pooled is None
                        and isinstance(artifact, dict) else pooled_version)
                else:
                    metadata["appliedMapSource"] = "none"
                    metadata["appliedMapVersion"] = None
        return {"cdf": cdf, "metadata": metadata}

    if timing:
        metadata["timingStatus"] = timing.get("timingStatus")
        metadata["tipoffSource"] = timing.get("tipoffSource")
        metadata["tipoff"] = timing.get("tipoff") or metadata["tipoff"]
        metadata["scheduledFallback"] = bool(timing.get("scheduledFallback", False))
        metadata["timingVerified"] = bool(timing.get("timingVerified", False))
        metadata["scheduleRevisionId"] = timing.get("scheduleRevisionId")
        metadata["scheduleRevisionKnownFrom"] = timing.get("scheduleRevisionKnownFrom")
    if timing and timing.get("timingStatus") in {"unknown", "unresolved"}:
        return result(external_pooled, reason=FALLBACK_MISSING_TIPOFF)
    if lead_hours_value is None:
        if timing and timing.get("leadHours") is not None:
            lead_hours_value = timing.get("leadHours")
        elif issued_at is not None and tipoff is not None:
            try:
                lead_hours_value = lead_hours(issued_at, tipoff)
            except ValueError:
                return result(external_pooled, reason=FALLBACK_INVALID_TIMESTAMP)
        elif not metadata.get("tipoff"):
            return result(external_pooled, reason=FALLBACK_MISSING_TIPOFF)
        else:
            return result(external_pooled, reason=FALLBACK_INVALID_LEAD)
    try:
        h = float(lead_hours_value)
    except (TypeError, ValueError):
        h = None
    metadata["leadHours"] = round(h, 6) if h is not None and math.isfinite(h) else None
    bucket = lead_bucket(h)
    metadata["leadBucket"] = bucket
    if h is None or not math.isfinite(h) or h <= 0 or bucket is None:
        return result(external_pooled, reason=FALLBACK_INVALID_LEAD)
    if artifact is None:
        reason = (FALLBACK_NO_POOLED_MAP if external_pooled is None
                  else FALLBACK_NO_ARTIFACT)
        return result(external_pooled, reason=reason)
    origin_value = metadata.get("issuedAt")
    validation = validate_artifact(
        artifact, model_version=model_version, scoring_version=scoring_version,
        origin=origin_value, target_date=target_date)
    if (validation["valid"] and origin_value is None
            and isinstance(artifact, dict)
            and (artifact.get("active") or active is True)):
        validation = {"valid": False, "reason": FALLBACK_ARTIFACT_CUTOFF}
    metadata["fitCutoff"] = (artifact.get("fitCutoff")
                             if isinstance(artifact, dict) else None)
    metadata["availableAt"] = (artifact.get("availableAt")
                               if isinstance(artifact, dict) else None)
    metadata["candidateSupport"] = {
        key: {"supported": bool((entry or {}).get("supported")),
              "fitSupported": bool((entry or {}).get("fitSupported")),
              "verifiedTimingSupported": bool((entry or {}).get("verifiedTimingSupported")),
              "source": (entry or {}).get("source"),
              "fallbackReason": (entry or {}).get("fallbackReason"),
              "sampleSizes": (entry or {}).get("sampleSizes")}
        for key, entry in (artifact.get("buckets") or {}).items()
    } if isinstance(artifact, dict) and isinstance(artifact.get("buckets"), dict) else {}
    if not validation["valid"]:
        metadata["rejectionReason"] = validation["reason"]
        return result(external_pooled, reason=validation["reason"],
                      status="diagnostic_pooled_fallback",
                      source="diagnostic_pooled_fallback")
    if active is None:
        active = bool(artifact.get("active"))
    entry = (artifact.get("buckets") or {}).get(bucket) or {}
    metadata["sampleSizes"] = entry.get("sampleSizes")
    metadata["bucketFallbackReason"] = entry.get("fallbackReason")
    artifact_pooled = artifact.get("pooledCdf")
    fallback_cdf = external_pooled if external_pooled is not None else artifact_pooled
    metadata["pooledMapAvailable"] = fallback_cdf is not None
    if not active:
        reason = (FALLBACK_NO_POOLED_MAP if fallback_cdf is None
                  else FALLBACK_CANDIDATE_INACTIVE)
        return result(fallback_cdf, reason=reason,
                      status="diagnostic_pooled_baseline",
                      source="diagnostic_pooled_baseline")
    unverified_research = (allow_unverified_timing
                           and entry.get("fitSupported")
                           and not entry.get("verifiedTimingSupported"))
    if not entry.get("supported") and not unverified_research:
        reason = entry.get("fallbackReason") or FALLBACK_SPARSE_BUCKET
        if fallback_cdf is None:
            reason = FALLBACK_NO_POOLED_MAP
        return result(fallback_cdf, reason=reason,
                      status="diagnostic_pooled_fallback",
                      source="diagnostic_pooled_fallback")
    effective_entry = entry
    if unverified_research:
        metadata["diagnosticTimingWaiver"] = True
        effective_entry = dict(entry)
        effective_entry["cdf"] = entry.get("candidateCdf") or fallback_cdf
    hyper = artifact.get("hyperparameters") or {}
    bandwidth = hyper.get("continuousBandwidth")
    if bandwidth is not None:
        kernel_cdf, ess = _kernel_map(entry, h, hyper.get("prior", DEFAULT_PRIOR),
                                      bandwidth)
        metadata["continuousEffectiveSampleSize"] = round(float(ess), 4)
        if kernel_cdf is None:
            metadata["calibrationVersion"] = artifact.get("calibrationVersion")
            return result(
                effective_entry["cdf"], reason=FALLBACK_CONTINUOUS_SPARSE,
                status="diagnostic_bucket_fallback",
                source="diagnostic_lead_specific_bucket_fallback",
                fallback=True, candidate_applied=True, candidate_active=False)
        shrunk = shrink_maps(artifact.get("pooledCdf"), kernel_cdf,
                             hyper.get("shrinkage", DEFAULT_SHRINKAGE))
        metadata["calibrationVersion"] = artifact.get("calibrationVersion")
        return result(
            shrunk, reason=None, status="diagnostic_only",
            source=("diagnostic_continuous_lead_specific"
                    if not unverified_research
                    else "diagnostic_continuous_unverified_timing"),
            fallback=False, candidate_applied=True, candidate_active=False)
    metadata["calibrationVersion"] = artifact.get("calibrationVersion")
    return result(
        effective_entry["cdf"], reason=None, status="diagnostic_only",
        source=("diagnostic_lead_specific_bucket"
                if not unverified_research
                else "diagnostic_lead_specific_unverified_timing"),
        fallback=False, candidate_applied=True, candidate_active=False)


def select_calibration(artifact, *, issued_at=None, tipoff=None,
                       lead_hours_value=None, pooled_cdf=None,
                       model_version=None, scoring_version=None,
                       timing=None, target_date=None, active=None,
                       allow_unverified_timing=False, release=None,
                       diagnostic_only=False, pooled_version=None,
                       allow_research_fallback=False, diagnostic_mode=False,
                       release_proof=None):
    """Choose the whole-line CDF for one forecast-time lead.

    Ordinary production selection applies a lead-specific map only when a
    validated reviewer release record is bound to the exact artifact and the
    forecast origin is after the release selection.  Inactive, unreleased,
    invalid, future, wrong-model/scoring, unsupported or legacy-pointer
    artifacts fall back to the externally supplied released pooled CDF (or
    ``None``), never to the research artifact's own pooled map.  Explicit
    ``diagnostic_only``/``allow_unverified_timing`` calls use the separate
    internal research path and mark metadata ``diagnosticOnly=True``.
    """
    if (diagnostic_only or diagnostic_mode or allow_unverified_timing
            or allow_research_fallback):
        return _select_calibration_diagnostic(
            artifact, issued_at=issued_at, tipoff=tipoff,
            lead_hours_value=lead_hours_value, pooled_cdf=pooled_cdf,
            model_version=model_version, scoring_version=scoring_version,
            timing=timing, target_date=target_date, active=active,
            allow_unverified_timing=allow_unverified_timing,
            pooled_version=pooled_version)
    return _select_calibration_production(
        artifact, issued_at=issued_at, tipoff=tipoff,
        lead_hours_value=lead_hours_value, pooled_cdf=pooled_cdf,
        model_version=model_version, scoring_version=scoring_version,
        timing=timing, target_date=target_date, active=active,
        release=release, pooled_version=pooled_version)


def select_diagnostic_calibration(artifact, *, issued_at=None, tipoff=None,
                                  lead_hours_value=None, pooled_cdf=None,
                                  model_version=None, scoring_version=None,
                                  timing=None, target_date=None, active=None,
                                  allow_unverified_timing=False,
                                  pooled_version=None):
    """Separate internal diagnostic/research lead-map selector."""
    return _select_calibration_diagnostic(
        artifact, issued_at=issued_at, tipoff=tipoff,
        lead_hours_value=lead_hours_value, pooled_cdf=pooled_cdf,
        model_version=model_version, scoring_version=scoring_version,
        timing=timing, target_date=target_date, active=active,
        allow_unverified_timing=allow_unverified_timing,
        pooled_version=pooled_version)

def pooled_calibration_version(calibration):
    """Deterministic version label for the legacy pooled validation record."""
    if not isinstance(calibration, dict):
        return None
    identity = {key: calibration.get(key) for key in
                ("modelVersion", "through", "method", "cdf", "matchupEnabled",
                 "historicalWeight", "countStats", "boxScoreCountStats")}
    if not any(value is not None for value in identity.values()):
        return None
    return f"pooled-rank-v1:{_digest(identity)[:16]}"


def artifact_input_name(scoring_version, model_version, calibration_version=None):
    base = f"lead_calibration:{scoring_version}:{model_version}"
    return base if calibration_version is None else f"{base}:{calibration_version}"


def _escape_like(value):
    return (str(value).replace("\\", "\\\\")
            .replace("%", "\\%").replace("_", "\\_"))


def _input_rows_with_prefix(db, prefix):
    pattern = _escape_like(prefix) + "%"
    return list(db.execute(
        "SELECT name, body FROM inputs WHERE name LIKE ? ESCAPE '\\'",
        (pattern,)))


def _timestamp_sort_value(value):
    try:
        parsed = _parse_utc(value, "timestamp")
    except (TypeError, ValueError):
        parsed = None
    return parsed.timestamp() if parsed is not None else float("-inf")


def store_artifact(db, artifact):
    """Append an immutable research artifact version without touching deployment.

    Research/experimental artifacts are stored only under their versioned input
    name.  They are inactive by default and can never update the live selection;
    only :func:`release_artifact` updates the reviewer release selection.
    """
    from .service import pack, unpack

    if not isinstance(artifact, dict):
        raise ValueError("lead calibration artifact must be a mapping")
    clean = _artifact_view(artifact)
    validation = validate_artifact(clean)
    if not validation["valid"]:
        raise ValueError(f"cannot store invalid lead calibration artifact: {validation['reason']}")
    version = clean["calibrationVersion"]
    scoring = str(clean["scoringVersion"])
    model = str(clean["modelVersion"])
    name = artifact_input_name(scoring, model, version)
    row = db.execute("SELECT body FROM inputs WHERE name=?", (name,)).fetchone()
    if row:
        try:
            existing = unpack(row[0])
        except Exception as error:
            raise ValueError(
                f"immutable lead calibration artifact version conflict: {version}") from error
        if (isinstance(existing, dict)
                and _canonical(_artifact_view(existing)) == _canonical(clean)):
            return {
                "calibrationVersion": version,
                "inputName": name,
                "versionedInputName": name,
                "legacyPointerName": artifact_input_name(scoring, model),
                "artifactSha256": artifact_digest(clean),
                "liveSelectionUpdated": False,
                "stored": True,
                "idempotent": True,
            }
        raise ValueError(
            f"immutable lead calibration artifact version conflict: {version}")
    db.execute("INSERT INTO inputs(name, body) VALUES (?,?)",
               (name, pack(clean)))
    db.commit()
    return {
        "calibrationVersion": version,
        "inputName": name,
        "versionedInputName": name,
        "legacyPointerName": artifact_input_name(scoring, model),
        "artifactSha256": artifact_digest(clean),
        "liveSelectionUpdated": False,
        "stored": True,
        "idempotent": False,
    }


def list_artifact_versions(db, scoring_version, model_version):
    from .service import unpack

    scoring = str(scoring_version)
    model = str(model_version)
    prefix = artifact_input_name(scoring, model) + ":"
    records = []
    for name, body in _input_rows_with_prefix(db, prefix):
        suffix = str(name)[len(prefix):]
        if not suffix:
            continue
        try:
            raw = unpack(body)
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue
        if raw.get("kind") != KIND or raw.get("schemaVersion") != SCHEMA_VERSION:
            continue
        if str(raw.get("scoringVersion")) != scoring or str(raw.get("modelVersion")) != model:
            continue
        records.append({
            "inputName": name,
            "calibrationVersion": raw.get("calibrationVersion") or suffix,
            "artifact": raw,
            "availableAt": raw.get("availableAt"),
            "fitCutoff": raw.get("fitCutoff"),
            "artifactSha256": artifact_digest(raw),
        })
    return records


def load_legacy_pointer(db, scoring_version, model_version):
    """Read an old unversioned research pointer as diagnostic/unavailable."""
    from .service import unpack

    name = artifact_input_name(scoring_version, model_version)
    row = db.execute("SELECT body FROM inputs WHERE name=?", (name,)).fetchone()
    if not row:
        return None
    try:
        raw = unpack(row[0])
    except Exception:
        return None
    if not isinstance(raw, dict) or raw.get("kind") != KIND:
        return None
    artifact = dict(raw)
    artifact["_legacyPointer"] = True
    return artifact


def load_latest_artifact(db, scoring_version, model_version):
    """Return the latest stored research artifact for diagnostics only."""
    records = list_artifact_versions(db, scoring_version, model_version)
    if records:
        record = max(records, key=lambda item: (
            _timestamp_sort_value(item.get("availableAt")),
            str(item.get("availableAt") or ""),
            str(item.get("fitCutoff") or ""),
            str(item.get("calibrationVersion") or ""),
            str(item.get("inputName") or "")))
        return dict(record["artifact"])
    return load_legacy_pointer(db, scoring_version, model_version)


def load_artifact(db, scoring_version, model_version, *, calibration_version=None,
                  origin=None):
    """Load an explicit research artifact version or the released deployment.

    Without ``calibration_version`` this returns only a reviewer-released
    artifact valid as of ``origin`` (with its release proof attached).  Research
    artifacts and legacy unversioned pointers never count as deployment.
    """
    from .service import unpack

    if calibration_version is not None:
        name = artifact_input_name(scoring_version, model_version,
                                   calibration_version)
        row = db.execute("SELECT body FROM inputs WHERE name=?", (name,)).fetchone()
        if not row:
            return None
        return unpack(row[0])
    selection = load_release_selection(
        db, scoring_version, model_version, origin=origin)
    if selection.get("available"):
        return selection["artifact"]
    return None


def selection_input_name(scoring_version, model_version):
    return f"{SELECTION_INPUT_PREFIX}:{scoring_version}:{model_version}"


def release_input_name(scoring_version, model_version, release_version):
    return f"{RELEASE_INPUT_PREFIX}:{scoring_version}:{model_version}:{release_version}"


def list_release_records(db, scoring_version, model_version):
    from .service import unpack

    scoring = str(scoring_version)
    model = str(model_version)
    prefix = f"{RELEASE_INPUT_PREFIX}:{scoring}:{model}:"
    records = []
    for name, body in _input_rows_with_prefix(db, prefix):
        try:
            raw = unpack(body)
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue
        records.append({
            "inputName": name,
            "release": raw,
            "releaseVersion": raw.get("releaseVersion"),
            "calibrationVersion": raw.get("calibrationVersion"),
            "selectedAt": raw.get("selectedAt"),
            "releaseCutoff": raw.get("releaseCutoff"),
        })
    return records


def load_selection_pointer(db, scoring_version, model_version):
    from .service import unpack

    name = selection_input_name(scoring_version, model_version)
    row = db.execute("SELECT body FROM inputs WHERE name=?", (name,)).fetchone()
    if not row:
        return None
    try:
        raw = unpack(row[0])
    except Exception:
        return None
    return raw if isinstance(raw, dict) else None


def _attach_release(artifact, release):
    annotated = dict(artifact)
    annotated["_release"] = release
    return annotated


def load_release_selection(db, scoring_version, model_version, *, origin=None):
    """Resolve the reviewer-released lead artifact valid at ``origin``.

    Release records are immutable and append-only.  A future release selection
    is never visible to an earlier historical origin, and a later release never
    erases earlier records.  Legacy unversioned pointers without a release
    record remain diagnostic/unavailable.
    """
    from .service import unpack

    scoring = str(scoring_version)
    model = str(model_version)
    origin_dt = None
    origin_iso = None
    if origin is not None:
        try:
            origin_dt = _parse_utc(origin, "origin")
            origin_iso = origin_dt.isoformat() if origin_dt else None
        except ValueError:
            origin_dt = None
            origin_iso = None
        if origin_dt is None:
            return {
                "available": False, "status": "unavailable",
                "reason": FALLBACK_INVALID_TIMESTAMP, "artifact": None,
                "release": None, "releaseVersion": None,
                "calibrationVersion": None, "modelVersion": model,
                "scoringVersion": scoring, "origin": origin,
                "candidates": [], "futureRelease": None,
                "diagnosticReleases": [],
                "legacyPointerPresent": bool(
                    load_legacy_pointer(db, scoring, model) is not None),
            }
    candidates = []
    eligible = []
    future = []
    diagnostic_releases = []
    for record in list_release_records(db, scoring, model):
        release = record["release"]
        calibration_version = release.get("calibrationVersion")
        artifact = None
        if calibration_version:
            exact_name = artifact_input_name(
                scoring, model, calibration_version)
            row = db.execute(
                "SELECT body FROM inputs WHERE name=?", (exact_name,)).fetchone()
            if row:
                try:
                    loaded = unpack(row[0])
                except Exception:
                    loaded = None
                if isinstance(loaded, dict):
                    artifact = loaded
        if artifact is None:
            validation = {"valid": False,
                          "reason": FALLBACK_RELEASE_ARTIFACT}
        else:
            validation = validate_release_selection(
                release, artifact=artifact, model_version=model,
                scoring_version=scoring, origin=origin_iso)
        diagnostic_only = bool(
            artifact is not None and not validation.get("valid")
            and validation.get("reason") != FALLBACK_RELEASE_FUTURE)
        candidate = {
            "inputName": record["inputName"],
            "releaseVersion": release.get("releaseVersion"),
            "calibrationVersion": calibration_version,
            "selectedAt": release.get("selectedAt"),
            "releaseCutoff": release.get("releaseCutoff"),
            "artifactPresent": artifact is not None,
            "eligible": bool(validation.get("valid")),
            "reason": validation.get("reason"),
            "diagnosticOnly": diagnostic_only,
            "readable": True,
            "evidenceChainPresent": isinstance(
                release.get("evidenceChain"), dict),
        }
        candidates.append(candidate)
        selected_stamp = _timestamp_sort_value(release.get("selectedAt"))
        release_key = str(release.get("releaseVersion") or "")
        if validation.get("valid") and artifact is not None:
            eligible.append((selected_stamp, release_key,
                             _attach_release(artifact, release), release))
        elif (validation.get("reason") == FALLBACK_RELEASE_FUTURE
              and artifact is not None):
            future.append((selected_stamp, release_key,
                           _attach_release(artifact, release), release))
        elif diagnostic_only:
            diagnostic_releases.append({
                "inputName": record["inputName"],
                "releaseVersion": release.get("releaseVersion"),
                "calibrationVersion": calibration_version,
                "selectedAt": release.get("selectedAt"),
                "releaseCutoff": release.get("releaseCutoff"),
                "reason": validation.get("reason"),
                "evidenceDetail": validation.get("evidenceDetail"),
                "diagnosticOnly": True,
                "readable": True,
                "release": copy.deepcopy(release),
                "artifact": _attach_release(artifact, release),
            })
    legacy = load_legacy_pointer(db, scoring, model)
    if eligible:
        eligible.sort(key=lambda item: (item[0], item[1]))
        _, _, artifact, release = eligible[-1]
        return {
            "available": True,
            "status": "released",
            "reason": None,
            "artifact": artifact,
            "release": release,
            "releaseVersion": release.get("releaseVersion"),
            "calibrationVersion": release.get("calibrationVersion"),
            "artifactSha256": release.get("artifactSha256"),
            "selectedAt": release.get("selectedAt"),
            "releaseCutoff": release.get("releaseCutoff"),
            "releaseSource": release.get("source"),
            "modelVersion": model,
            "scoringVersion": scoring,
            "origin": origin_iso,
            "candidates": candidates,
            "futureRelease": None,
            "diagnosticReleases": diagnostic_releases,
            "legacyPointerPresent": legacy is not None,
            "evidenceChainVersion": (release.get("evidenceBinding") or {}).get(
                "evidenceChainVersion") if isinstance(
                    release.get("evidenceBinding"), dict) else None,
            "evidenceChainSha256": (release.get("evidenceBinding") or {}).get(
                "evidenceChainSha256") if isinstance(
                    release.get("evidenceBinding"), dict) else None,
        }
    future_payload = None
    if future:
        future.sort(key=lambda item: (item[0], item[1]))
        _, _, artifact, release = future[0]
        future_payload = {
            "artifact": artifact,
            "release": release,
            "releaseVersion": release.get("releaseVersion"),
            "calibrationVersion": release.get("calibrationVersion"),
            "selectedAt": release.get("selectedAt"),
            "releaseCutoff": release.get("releaseCutoff"),
            "reason": FALLBACK_RELEASE_FUTURE,
        }
        reason = FALLBACK_RELEASE_FUTURE
    else:
        rejected = [entry for entry in candidates if not entry["eligible"]]
        if rejected:
            rejected.sort(key=lambda entry: (
                _timestamp_sort_value(entry.get("selectedAt")),
                str(entry.get("releaseVersion") or "")))
            reason = rejected[-1].get("reason") or FALLBACK_RELEASE_INVALID
        elif legacy is not None:
            reason = FALLBACK_LEGACY_POINTER
        else:
            reason = FALLBACK_NO_ARTIFACT
    return {
        "available": False,
        "status": "unavailable",
        "reason": reason,
        "artifact": None,
        "release": None,
        "releaseVersion": None,
        "calibrationVersion": None,
        "artifactSha256": None,
        "selectedAt": None,
        "releaseCutoff": None,
        "releaseSource": None,
        "modelVersion": model,
        "scoringVersion": scoring,
        "origin": origin_iso,
        "candidates": candidates,
        "futureRelease": future_payload,
        "diagnosticReleases": diagnostic_releases,
        "legacyPointerPresent": legacy is not None,
    }


def release_artifact(db, calibration_version, *, scoring_version, model_version,
                     fit_ledger, holdout_gate, source_evidence, reviewer,
                     selected_at, release_cutoff, source_verifier=None,
                     validation_mode="production", evidence_resolver=None,
                     fit_ledger_verification=None):
    """Authorized reviewer release selection for one exact artifact version.

    This is the only operation that updates the live deployment selection.  It
    validates the artifact, immutable C13 fit-ledger membership/identity,
    frozen holdout gate result and source evidence, independently resolves the
    exact retained fit-ledger identity (D10a) and holdout evidence (matched
    saved distributions and finals), recomputes coverage/timing/disjointness/
    blockwise uncertainty/frozen metrics and the full release gate, then
    appends an immutable release record with the verified evidence chain.
    An artifact Boolean, self-asserted support counts, declared aggregate
    holdout metrics or research ``active=True`` cannot release itself.
    """
    from .service import pack, unpack

    if validation_mode != "production":
        raise ValueError("lead release requires production validation mode")
    scoring = str(scoring_version)
    model = str(model_version)
    exact_name = artifact_input_name(scoring, model, calibration_version)
    row = db.execute("SELECT body FROM inputs WHERE name=?", (exact_name,)).fetchone()
    if not row:
        raise ValueError(
            f"lead calibration artifact version is not stored: {calibration_version}")
    artifact = unpack(row[0])
    if not isinstance(artifact, dict):
        raise ValueError("stored lead calibration artifact body is invalid")
    artifact = _artifact_view(artifact)
    if (str(artifact.get("modelVersion")) != model
            or str(artifact.get("scoringVersion")) != scoring):
        raise ValueError("artifact model/scoring identity does not match release request")
    validation = validate_artifact(artifact, model_version=model,
                                   scoring_version=scoring)
    if not validation["valid"]:
        raise ValueError(
            f"lead release artifact invalid: {validation['reason']}")
    try:
        selected_dt = _parse_utc(selected_at, "selectedAt")
        release_dt = _parse_utc(release_cutoff, "releaseCutoff")
    except ValueError as error:
        raise ValueError(str(error)) from error
    if selected_dt is None or release_dt is None:
        raise ValueError("selected_at and release_cutoff are required")
    if release_dt > selected_dt:
        raise ValueError("release_cutoff must not be after selected_at")
    selected_iso = selected_dt.isoformat()
    release_iso = release_dt.isoformat()
    validation_at_selection = validate_artifact(
        artifact, model_version=model, scoring_version=scoring,
        origin=selected_iso)
    if not validation_at_selection["valid"]:
        raise ValueError(
            f"artifact not valid at reviewer selection time: "
            f"{validation_at_selection['reason']}")
    try:
        artifact_available = _parse_utc(artifact.get("availableAt"), "availableAt")
        if artifact.get("knownFrom") is not None:
            artifact_available = max(
                artifact_available,
                _parse_utc(artifact.get("knownFrom"), "knownFrom"))
        fit_boundary = _parse_cutoff_boundary(
            artifact.get("fitCutoff"), "fitCutoff")
    except ValueError as error:
        raise ValueError(str(error)) from error
    if artifact_available is None or artifact_available > release_dt:
        raise ValueError("artifact is not available by release_cutoff")
    if fit_boundary >= release_dt:
        raise ValueError("artifact fit cutoff must be before release_cutoff")
    artifact_markers = _inspect_evidence_markers(
        _artifact_view(artifact), "artifact")
    if artifact_markers:
        raise ValueError(
            f"fixture/diagnostic artifact cannot be released: {artifact_markers[0]}")
    source_verifier_result = None
    if source_verifier is not None:
        if not callable(source_verifier):
            raise ValueError("source_verifier must be callable")
        try:
            source_verifier_result = source_verifier({
                "modelVersion": model, "scoringVersion": scoring,
                "calibrationVersion": calibration_version,
                "artifactSha256": artifact_digest(artifact),
                "sourceEvidence": source_evidence,
            }, "lead_release")
        except Exception as error:
            raise ValueError(
                f"source verifier error: {type(error).__name__}") from error
        if (not isinstance(source_verifier_result, dict)
                or source_verifier_result.get("verified") is not True):
            raise ValueError("source verifier did not verify lead release evidence")
    artifact_sha = artifact_digest(artifact)
    ok, reason, fit_summary = _validate_fit_ledger(
        fit_ledger, artifact, artifact_sha, model, scoring, release_dt)
    if not ok:
        raise ValueError(
            f"lead release fit ledger rejected: "
            f"{fit_summary.get('error') or reason}")
    ok, reason, gate_summary = _validate_holdout_gate(
        holdout_gate, artifact, artifact_sha, model, scoring, release_dt,
        fit_summary)
    if not ok:
        raise ValueError(
            f"lead release holdout gate rejected: "
            f"{gate_summary.get('error') or reason}")
    ok, reason, source_summary = _validate_source_evidence(
        source_evidence, artifact, artifact_sha, model, scoring, release_dt)
    if not ok:
        raise ValueError(
            f"lead release source evidence rejected: "
            f"{source_summary.get('error') or reason}")
    c12_binding_summary = {}
    for label, document in (("holdoutGate", holdout_gate),
                            ("sourceEvidence", source_evidence)):
        ok, error, c12_summary = _validate_c12_selection_binding(
            document, model_version=model, scoring_version=scoring)
        if not ok:
            raise ValueError(
                f"lead release {label} rejected: c12 binding: {error}")
        if c12_summary:
            c12_binding_summary[label] = c12_summary
    if source_verifier_result is not None:
        source_summary["sourceVerifier"] = (
            source_verifier_result if isinstance(source_verifier_result, dict)
            else {"verified": True})
    ok, reason = _validate_reviewer(reviewer)
    if not ok:
        raise ValueError(reason)
    decision_record = {
        "approved": True,
        "decision": reviewer.get("decision"),
        "reference": (reviewer.get("reference")
                      or reviewer.get("decisionReference")),
        "source": (reviewer.get("id") or reviewer.get("reviewer")
                   or reviewer.get("name") or reviewer.get("role")),
    }
    try:
        evidence_chain, chain_binding = release_evidence.build_release_evidence(
            artifact=artifact, artifact_sha=artifact_sha,
            fit_ledger=fit_ledger, fit_summary=fit_summary,
            holdout_gate=holdout_gate, gate_summary=gate_summary,
            source_evidence=source_evidence, source_summary=source_summary,
            reviewer=reviewer, decision_record=decision_record,
            selected_iso=selected_iso, release_iso=release_iso,
            model_version=model, scoring_version=scoring,
            evidence_resolver=evidence_resolver,
            fit_ledger_verification=fit_ledger_verification)
    except release_evidence.ReleaseEvidenceError as error:
        raise ValueError(f"lead release evidence rejected: {error}") from error
    evidence_binding = {
        "artifactSha256": artifact_sha,
        "calibrationVersion": str(calibration_version),
        "modelVersion": model,
        "scoringVersion": scoring,
        "fitCutoff": _iso_or_text(artifact.get("fitCutoff")),
        "fitLedgerVersion": fit_summary.get("ledgerVersion"),
        "fitLedgerSha256": fit_summary.get("sha256"),
        "maxInputAvailability": fit_summary.get("maxInputAvailability"),
        "fitEligibleRows": fit_summary.get("eligibleRows"),
        "fitUniqueOutcomes": fit_summary.get("uniqueOutcomes"),
        "holdoutGateVersion": gate_summary.get("gateVersion"),
        "holdoutGateSha256": gate_summary.get("sha256"),
        "holdoutCutoff": gate_summary.get("holdoutCutoff"),
        "holdoutStart": gate_summary.get("holdoutStart"),
        "supportedBuckets": list(gate_summary.get("supportedBuckets") or []),
        "sparseBuckets": list(gate_summary.get("sparseBuckets") or []),
        "sourceEvidenceId": source_summary.get("sourceId"),
        "sourceEvidenceSha256": source_summary.get("sha256"),
        "sourceManifestSha256": source_summary.get("manifestSha256"),
        "gatePassed": True,
    }
    evidence_binding.update(chain_binding)
    if c12_binding_summary:
        evidence_binding["c12SelectionBinding"] = c12_binding_summary
    record = {
        "schemaVersion": RELEASE_SCHEMA_VERSION,
        "kind": RELEASE_KIND,
        "modelVersion": model,
        "scoringVersion": scoring,
        "calibrationVersion": str(calibration_version),
        "artifactSha256": artifact_sha,
        "fitCutoff": _iso_or_text(artifact.get("fitCutoff")),
        "selectedAt": selected_iso,
        "releaseCutoff": release_iso,
        "reviewer": dict(reviewer),
        "decision": decision_record,
        "source": str(reviewer.get("source") or reviewer.get("id")
                      or reviewer.get("reviewer") or reviewer.get("name")
                      or reviewer.get("role") or "reviewing_codex_release"),
        "status": "released",
        "validationMode": "production",
        "structuralValidationOnly": False,
        "activationAllowed": True,
        "gate": {
            "passed": True,
            "blockers": [],
            "rule": ("all predeclared accuracy, calibration, sharpness, "
                     "timing and authority gates must pass"),
        },
        "evidenceBinding": evidence_binding,
        "evidenceChain": evidence_chain,
        "evidenceSummary": {
            "fitLedger": {
                "version": fit_summary.get("ledgerVersion"),
                "sha256": fit_summary.get("sha256"),
                "eligibleRows": fit_summary.get("eligibleRows"),
                "uniqueOutcomes": fit_summary.get("uniqueOutcomes"),
                "maxInputAvailability": fit_summary.get("maxInputAvailability"),
            },
            "holdoutGate": {
                "version": gate_summary.get("gateVersion"),
                "sha256": gate_summary.get("sha256"),
                "holdoutCutoff": gate_summary.get("holdoutCutoff"),
                "holdoutStart": gate_summary.get("holdoutStart"),
                "supportedBuckets": gate_summary.get("supportedBuckets"),
                "sparseBuckets": gate_summary.get("sparseBuckets"),
                "provenanceCaseCount": gate_summary.get("provenanceCaseCount"),
                "timingCoverageOverall": gate_summary.get("timingCoverageOverall"),
            },
            "sourceEvidence": {
                "sourceId": source_summary.get("sourceId"),
                "sourceKind": source_summary.get("sourceKind"),
                "manifestSha256": source_summary.get("manifestSha256"),
                "verified": True,
                "verifiedBy": source_summary.get("verifiedBy"),
                "verifiedAt": source_summary.get("verifiedAt"),
                "sha256": source_summary.get("sha256"),
            },
        },
    }
    record["releaseVersion"] = (
        f"{RELEASE_PREFIX}:{_release_digest(record)[:16]}")
    final_validation = validate_release_selection(
        record, artifact=artifact, model_version=model, scoring_version=scoring)
    if not final_validation["valid"]:
        raise ValueError(
            f"constructed lead release record invalid: "
            f"{final_validation['reason']}")
    input_name = release_input_name(scoring, model, record["releaseVersion"])
    existing = db.execute(
        "SELECT body FROM inputs WHERE name=?", (input_name,)).fetchone()
    live_updated = False
    if existing:
        try:
            existing_record = unpack(existing[0])
        except Exception as error:
            raise ValueError(
                f"immutable lead release conflict: {record['releaseVersion']}") from error
        if not isinstance(existing_record, dict) or _canonical(existing_record) != _canonical(record):
            raise ValueError(
                f"immutable lead release conflict: {record['releaseVersion']}")
    else:
        db.execute("INSERT INTO inputs(name, body) VALUES (?,?)",
                   (input_name, pack(record)))
        pointer_name = selection_input_name(scoring, model)
        pointer = load_selection_pointer(db, scoring, model)
        replace_pointer = True
        if pointer:
            old_stamp = _timestamp_sort_value(pointer.get("selectedAt"))
            new_stamp = selected_dt.timestamp()
            old_key = str(pointer.get("releaseVersion") or "")
            if (new_stamp, record["releaseVersion"]) < (old_stamp, old_key):
                replace_pointer = False
        if replace_pointer:
            compact_pointer = {
                "schemaVersion": RELEASE_SCHEMA_VERSION,
                "kind": SELECTION_POINTER_KIND,
                "modelVersion": model,
                "scoringVersion": scoring,
                "releaseVersion": record["releaseVersion"],
                "calibrationVersion": record["calibrationVersion"],
                "artifactSha256": record["artifactSha256"],
                "selectedAt": record["selectedAt"],
                "releaseCutoff": record["releaseCutoff"],
                "releaseSource": record["source"],
                "reviewer": dict(reviewer),
                "releaseInputName": input_name,
                "source": "reviewer_release_selection",
            }
            db.execute("INSERT OR REPLACE INTO inputs(name, body) VALUES (?,?)",
                       (pointer_name, pack(compact_pointer)))
            live_updated = True
        db.commit()
    return {
        "releaseVersion": record["releaseVersion"],
        "inputName": input_name,
        "selectionInputName": selection_input_name(scoring, model),
        "calibrationVersion": str(calibration_version),
        "artifactSha256": artifact_sha,
        "selectedAt": selected_iso,
        "releaseCutoff": release_iso,
        "releaseSource": record["source"],
        "selected": True,
        "liveSelectionUpdated": live_updated,
        "record": record,
        "artifact": artifact,
    }

def baseline_calibration_summary(pooled_calibration, *, model_version=None,
                                  scoring_version=None):
    """Additive metadata summary when no released lead-specific artifact exists."""
    version = pooled_calibration_version(pooled_calibration)
    return {
        "calibrationVersion": version,
        "pooledCalibrationVersion": version,
        "candidateVersion": None,
        "latestCandidateVersion": None,
        "candidateActive": False,
        "candidateApplied": False,
        "releasedArtifactVersion": None,
        "artifactStatus": "none",
        "modelVersion": model_version,
        "scoringVersion": scoring_version,
        "fitCutoff": (pooled_calibration or {}).get("through")
        if isinstance(pooled_calibration, dict) else None,
        "availableAt": None,
        "active": False,
        "validAtOrigin": True,
        "rejectionReason": None,
        "releaseRejectionReason": None,
        "fallbackStatus": "pooled_baseline",
        "fallbackReason": FALLBACK_NO_ARTIFACT,
        "releaseValid": False,
        "releaseVersion": None,
        "releaseSelectedAt": None,
        "releaseCutoff": None,
        "releaseSource": None,
        "structuralValidationOnly": False,
        "appliedMapSource": "released_pooled" if version else "none",
        "appliedMapVersion": version,
        "sampleSizes": None,
        "buckets": {
            key: {
                "source": "pooled_baseline",
                "supported": False,
                "fitSupported": False,
                "verifiedTimingSupported": False,
                "fallbackReason": FALLBACK_NO_ARTIFACT,
                "sampleSizes": None,
            } for key in BUCKET_BY_KEY
        },
        "hyperparameters": None,
        "evidenceContractVersion": EVIDENCE_CONTRACT_VERSION,
        "productVersion": PRODUCT_VERSION,
        "fitManifestVersion": FIT_MANIFEST_VERSION,
        "diagnosticOnly": False,
        "structuralValidationOnly": False,
        "authoritativeEligible": False,
        "productionEligible": False,
        "activationAllowed": False,
        "releaseRequired": True,
        "evidenceKind": None,
        "markers": [],
        "blockers": [],
        "fitStatus": FIT_STATUS_PENDING,
        "pending": True,
    }


def public_artifact_summary(artifact, *, origin=None, model_version=None,
                           scoring_version=None, release=None,
                           pooled_calibration=None, candidate=None,
                           latest_candidate_version=None,
                           selection_reason=None):
    """Compact public snapshot summary for an artifact or deployment candidate."""
    if artifact is None:
        return None
    validation = validate_artifact(
        artifact, model_version=model_version, scoring_version=scoring_version,
        origin=origin)
    buckets = {}
    for key in BUCKET_BY_KEY:
        entry = (artifact.get("buckets") or {}).get(key) or {}
        buckets[key] = {
            "source": entry.get("source"),
            "supported": bool(entry.get("supported")),
            "fitSupported": bool(entry.get("fitSupported")),
            "verifiedTimingSupported": bool(entry.get("verifiedTimingSupported")),
            "authoritativeSupported": bool(entry.get("authoritativeSupported")),
            "productionSupported": bool(entry.get("productionSupported")),
            "diagnosticSupported": bool(entry.get("diagnosticSupported")),
            "fallbackReason": entry.get("fallbackReason"),
            "sampleSizes": entry.get("sampleSizes"),
        }
    effective_release = release
    if effective_release is None and isinstance(artifact, dict):
        effective_release = artifact.get("_release")
    release_validation = None
    if isinstance(effective_release, dict):
        release_validation = validate_release_selection(
            effective_release, artifact=artifact, model_version=model_version,
            scoring_version=scoring_version, origin=origin)
    release_valid = bool(release_validation and release_validation.get("valid"))
    legacy_pointer = bool(artifact.get("_legacyPointer"))
    valid_at_origin = bool(validation["valid"])
    rejection_reason = None
    release_rejection = (release_validation.get("reason")
                         if release_validation is not None
                         and not release_validation.get("valid") else None)
    if not valid_at_origin:
        fallback_status = "pooled_fallback"
        fallback_reason = validation["reason"]
        rejection_reason = validation["reason"]
    elif release_valid:
        fallback_status = "candidate"
        fallback_reason = None
    elif isinstance(effective_release, dict):
        fallback_status = "pooled_fallback"
        fallback_reason = release_rejection or FALLBACK_RELEASE_INVALID
        rejection_reason = fallback_reason
    elif legacy_pointer:
        fallback_status = "pooled_baseline"
        fallback_reason = FALLBACK_LEGACY_POINTER
        rejection_reason = FALLBACK_LEGACY_POINTER
    elif artifact.get("active"):
        fallback_status = "pooled_fallback"
        fallback_reason = FALLBACK_RELEASE_REQUIRED
        rejection_reason = FALLBACK_RELEASE_REQUIRED
    else:
        fallback_status = "pooled_baseline"
        fallback_reason = FALLBACK_CANDIDATE_INACTIVE
    if selection_reason is not None and not release_valid:
        fallback_status = "pooled_baseline" if selection_reason in {
            FALLBACK_CANDIDATE_INACTIVE, FALLBACK_NO_ARTIFACT,
            FALLBACK_NO_POOLED_MAP, FALLBACK_LEGACY_POINTER} else "pooled_fallback"
        fallback_reason = selection_reason
        if rejection_reason is None:
            rejection_reason = selection_reason
    pooled_version = pooled_calibration_version(pooled_calibration)
    candidate_artifact = candidate if isinstance(candidate, dict) else artifact
    candidate_version = (latest_candidate_version
                         or candidate_artifact.get("calibrationVersion"))
    if release_valid:
        calibration_version = artifact.get("calibrationVersion")
        applied_source = "released_lead_specific"
        applied_version = artifact.get("calibrationVersion")
        artifact_status = "released"
    else:
        calibration_version = pooled_version
        applied_source = "released_pooled" if pooled_version else "none"
        applied_version = pooled_version
        artifact_status = ("legacy_unreleased_pointer" if legacy_pointer
                           else "research_inactive")
    return {
        "calibrationVersion": calibration_version,
        "pooledCalibrationVersion": pooled_version,
        "candidateVersion": (artifact.get("calibrationVersion")
                             if release_valid else candidate_version),
        "latestCandidateVersion": candidate_version,
        "candidateActive": bool(release_valid),
        "candidateApplied": False,
        "releasedArtifactVersion": (
            artifact.get("calibrationVersion") if release_valid else None),
        "artifactStatus": artifact_status,
        "modelVersion": artifact.get("modelVersion"),
        "scoringVersion": artifact.get("scoringVersion"),
        "fitCutoff": artifact.get("fitCutoff"),
        "fitCutoffDateOnly": bool(artifact.get("fitCutoffDateOnly")),
        "fitCutoffSemantics": artifact.get("fitCutoffSemantics"),
        "maxInputAvailability": artifact.get("maxInputAvailability"),
        "availableAt": artifact.get("availableAt"),
        "active": bool(release_valid),
        "validAtOrigin": valid_at_origin,
        "rejectionReason": rejection_reason,
        "releaseRejectionReason": release_rejection,
        "fallbackStatus": fallback_status,
        "fallbackReason": fallback_reason,
        "releaseValid": bool(release_valid),
        "releaseVersion": (effective_release.get("releaseVersion")
                           if isinstance(effective_release, dict) else None),
        "releaseSelectedAt": (effective_release.get("selectedAt")
                              if isinstance(effective_release, dict) else None),
        "releaseCutoff": (effective_release.get("releaseCutoff")
                          if isinstance(effective_release, dict) else None),
        "releaseSource": (effective_release.get("source")
                          if isinstance(effective_release, dict) else None),
        "structuralValidationOnly": bool(
            isinstance(effective_release, dict)
            and effective_release.get("structuralValidationOnly")),
        "appliedMapSource": applied_source,
        "appliedMapVersion": applied_version,
        "sampleSizes": artifact.get("sampleSizes"),
        "buckets": buckets,
        "hyperparameters": artifact.get("hyperparameters"),
    }

def reweight_lines(lines, weights, cdf, *, seed=None):
    """Reweight whole coherent simulated lines through FPTS rank selection.

    Returns ``(selected_lines, indices)``.  When ``seed`` is supplied the
    selected indices are deterministically permuted, matching
    :func:`fantasy_projections.model.forecast`.
    """
    from .model import score

    lines = list(lines)
    if cdf is None:
        indices = np.arange(len(lines), dtype=int)
        return lines, indices
    raw = [float(score(line, weights)) for line in lines]
    indices = np.asarray(weighted_draws(raw, cdf), dtype=int)
    if seed is not None:
        indices = np.random.default_rng(seed).permutation(indices)
    return [lines[int(index)] for index in indices], indices


def threshold_probabilities(draws, thresholds, *, strict=True):
    """Task 13 handoff: probabilities from the same reweighted whole draws.

    ``strict=True`` is the Lock-In rule ``FPTS > threshold``; inclusive
    attainment (``FPTS >= threshold``) must be requested separately.
    """
    values = np.asarray(draws, dtype=float)
    output = []
    for threshold in thresholds:
        t = float(threshold)
        probability = ((values > t) if strict else (values >= t)).mean() if len(values) else None
        output.append({
            "threshold": t,
            "rule": "strict_greater" if strict else "inclusive_at_least",
            "probability": round(float(probability), 6) if probability is not None else None,
        })
    return output


def threshold_probabilities_payload(draws, thresholds, *, strict=True,
                                    calibration_metadata=None):
    """Task 13 handoff payload tying threshold odds to calibration provenance."""
    metadata = calibration_metadata if isinstance(calibration_metadata, dict) else {}
    return {
        "probabilities": threshold_probabilities(draws, thresholds, strict=strict),
        "calibrationVersion": metadata.get("calibrationVersion"),
        "pooledCalibrationVersion": metadata.get("pooledCalibrationVersion"),
        "leadBucket": metadata.get("leadBucket"),
        "sampleSizes": metadata.get("sampleSizes"),
        "fallbackStatus": metadata.get("fallbackStatus"),
        "fallbackReason": metadata.get("fallbackReason"),
        "leadHours": metadata.get("leadHours"),
        "scoringVersion": metadata.get("scoringVersion"),
        "modelVersion": metadata.get("modelVersion"),
    }


# ---------------------------------------------------------------------------
# Metrics, paired block uncertainty, tuning and predeclared release gate


METRIC_KEYS = (
    "crps", "medianAbsError", "interval50Coverage", "interval50Width",
    "interval80Coverage", "interval80Width", "beatBrier",
)


def _crps(draws, actual):
    values = np.sort(np.asarray(draws, dtype=float))
    n = len(values)
    if not n:
        return None
    return float(np.abs(values - actual).mean()
                 - np.dot(2 * np.arange(n) - n + 1, values) / (n * n))


def selected_draws(draws, cdf):
    values = np.asarray(draws, dtype=float)
    if cdf is None:
        return values
    raw = np.sort(values)
    return raw[np.asarray(weighted_draws(raw, cdf), dtype=int)]


def case_metrics(draws, actual, *, thresholds=()):
    """Per-case CRPS, median error, 50/80 coverage+width and strict Brier."""
    values = np.sort(np.asarray(draws, dtype=float))
    actual = float(actual)
    if not len(values):
        return {key: None for key in METRIC_KEYS}
    q10, q25, q50, q75, q90 = np.quantile(values, [.10, .25, .50, .75, .90])
    result = {
        "crps": _crps(values, actual),
        "medianAbsError": abs(float(q50) - actual),
        "interval50Coverage": float(q25 <= actual <= q75),
        "interval50Width": float(q75 - q25),
        "interval80Coverage": float(q10 <= actual <= q90),
        "interval80Width": float(q90 - q10),
        "beatBrier": None,
    }
    if thresholds:
        errors = []
        for threshold in thresholds:
            t = float(threshold)
            prob = float((values > t).mean())  # strict FPTS > threshold; ties do not beat
            errors.append((prob - float(actual > t)) ** 2)
        result["beatBrier"] = float(np.mean(errors))
    return result


def _aggregate_metric_dicts(rows):
    if not rows:
        return {key: None for key in METRIC_KEYS}
    output = {}
    for key in METRIC_KEYS:
        values = [row[key] for row in rows if row.get(key) is not None]
        output[key] = round(float(np.mean(values)), 6) if values else None
    output["n"] = len(rows)
    return output


def _cdf_for_case(candidate, case, pooled_cdf, *, diagnostic_mode=False):
    """Resolve a candidate map: list CDF, callable, or artifact."""
    if callable(candidate):
        value = candidate(case)
        return value.get("cdf") if isinstance(value, dict) else value
    if isinstance(candidate, dict) and candidate.get("kind") == KIND:
        lead = case.get("leadHours")
        if lead is None:
            lead = lead_hours(case.get("issuedAt"), case.get("tipoff"))
        selection = select_diagnostic_calibration(
            candidate, lead_hours_value=lead,
            pooled_cdf=pooled_cdf, active=case.get("_artifactActive"),
            issued_at=case.get("origin") or case.get("issuedAt"),
            target_date=case.get("date"))
        return selection["cdf"]
    return candidate


def _derive_evaluation_cutoff(cases):
    dates = []
    for case in cases or []:
        if not isinstance(case, dict):
            continue
        for field in ("outcomeKnownAt", "labelAvailableAt", "knownAt",
                      "targetDate", "date", "outcomeDate"):
            value = case.get(field)
            if not value:
                continue
            try:
                parsed = evidence.parse_availability(value, field)
            except ValueError:
                continue
            if parsed is not None:
                dates.append(parsed["_dt"])
    if not dates:
        raise ValueError("evaluation_cutoff is required for evaluation cases")
    return max(dates).isoformat()


def _evaluation_ledger(cases, *, model_version, scoring_version,
                       evaluation_cutoff=None, fit_cutoff=None,
                       available_at=None, scoring_weights=None, league=None,
                       diagnostic_mode=False, validation_mode="production",
                       source_verifier=None, requested_evidence_kind=None,
                       ledger=None):
    if ledger is not None:
        return ledger
    cutoff_raw = evaluation_cutoff or fit_cutoff
    if cutoff_raw is None:
        if not diagnostic_mode:
            raise ValueError(
                "evaluation_cutoff is required for authoritative evaluation")
        cutoff_raw = _derive_evaluation_cutoff(cases)
    cutoff = evidence.normalize_cutoff(cutoff_raw, "evaluationCutoff")
    if available_at is not None:
        available = evidence.parse_availability(available_at, "availableAt")
        if available is None:
            raise ValueError("availableAt is required")
        if available["_dt"] < cutoff["_dt"]:
            # Evaluation execution/publication is separate from the consumed
            # information cutoff; execution cannot precede its cutoff.
            available_text = cutoff["boundary"]
        else:
            available_text = available["value"]
    else:
        available_text = cutoff["boundary"]
    return evidence.ledger_from_cases(
        cases, model_version=(model_version if model_version is not None else ""),
        scoring_version=(scoring_version if scoring_version is not None else ""),
        fit_cutoff=cutoff, available_at=available_text,
        scoring_weights=scoring_weights, league=league,
        diagnostic_mode=bool(diagnostic_mode), validation_mode=validation_mode,
        source_verifier=source_verifier,
        requested_evidence_kind=requested_evidence_kind)


def _evaluation_entries(ledger, diagnostic_mode):
    if diagnostic_mode:
        return list(ledger.get("diagnosticEntries") or [])
    if ((ledger.get("evidenceDispositionFull") or {}).get("authoritativeEligible")
            and ledger.get("authoritativeEligible")):
        return list(ledger.get("authoritativeEntries") or [])
    return []


def evaluate_arm(cases, cdf_for_case, *, thresholds=(), diagnostic_mode=False,
                 evaluation_cutoff=None, fit_cutoff=None, available_at=None,
                 model_version=None, scoring_version=None, scoring_weights=None,
                 league=None, validation_mode="production", source_verifier=None,
                 requested_evidence_kind=None, ledger=None):
    """Evaluate per-case metrics for one map selector using the shared ledger.

    Production evaluation consumes only authoritative ledger rows under the
    same observed-outcome policy as fitting.  Explicit diagnostic mode uses the
    labelled diagnostic ledger arithmetic.
    """
    ledger = _evaluation_ledger(
        cases, model_version=model_version, scoring_version=scoring_version,
        evaluation_cutoff=evaluation_cutoff, fit_cutoff=fit_cutoff,
        available_at=available_at, scoring_weights=scoring_weights,
        league=league, diagnostic_mode=diagnostic_mode,
        validation_mode=validation_mode, source_verifier=source_verifier,
        requested_evidence_kind=requested_evidence_kind, ledger=ledger)
    per_case = []
    for case in _evaluation_entries(ledger, diagnostic_mode):
        draws = case.get("draws") if case.get("draws") is not None else case.get("_draws")
        if draws is None or not len(draws):
            continue
        actual = case.get("actual")
        if actual is None:
            continue
        if not case.get("usable", True):
            continue
        cdf = cdf_for_case(case) if callable(cdf_for_case) else cdf_for_case
        selected = selected_draws(draws, cdf)
        metrics = case_metrics(selected, actual, thresholds=thresholds)
        per_case.append({
            "outcomeKey": case.get("outcomeKey") or _unique_outcome_key(case),
            "caseId": case.get("caseId"),
            "entryHash": case.get("entryHash"),
            "date": case.get("date"),
            "week": case.get("week"),
            "leadBucket": case.get("bucket") or lead_bucket(
                case.get("leadHours") or lead_hours(case.get("issuedAt"), case.get("tipoff"))),
            "timingStatus": case.get("timingStatus") or "scheduled_fallback",
            **metrics,
        })
    overall = _aggregate_metric_dicts(per_case)
    buckets = {}
    for bucket in LEAD_BUCKETS:
        key = bucket["key"]
        subset = [row for row in per_case if row["leadBucket"] == key]
        buckets[key] = _aggregate_metric_dicts(subset)
    return {
        "overall": overall,
        "buckets": buckets,
        "cases": per_case,
        "evidence": {
            "ledgerVersion": ledger.get("ledgerVersion"),
            "ledgerHash": ledger.get("ledgerHash"),
            "diagnosticMode": bool(diagnostic_mode),
            "diagnosticOnly": bool(ledger.get("diagnosticOnly") or diagnostic_mode),
            "authoritativeEligible": bool(ledger.get("authoritativeEligible")),
            "evaluationCutoff": ledger.get("fitCutoff"),
            "evaluationCutoffDateOnly": bool(ledger.get("fitCutoffDateOnly")),
            "counts": copy.deepcopy(ledger.get("counts") or {}),
            "reasonCounts": copy.deepcopy(ledger.get("reasonCounts") or {}),
            "evidenceKind": ledger.get("evidenceKind"),
            "blockers": list(ledger.get("blockers") or []),
        },
    }


def _block_key(row):
    if row.get("week") is not None:
        return ("week", str(row["week"]))
    return ("date", str(row.get("date")))


def _bootstrap_seed(scoring_version, model_version):
    text = f"lead-calibration-bootstrap-v1:{scoring_version}:{model_version}"
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def paired_block_bootstrap(pooled_rows, candidate_rows, *, scoring_version, model_version,
                           resamples=BOOTSTRAP_RESAMPLES, seed=None):
    """Paired date/week block bootstrap of candidate minus pooled metrics."""
    if len(pooled_rows) != len(candidate_rows):
        raise ValueError("paired rows must align")
    paired = []
    for pooled, candidate in zip(pooled_rows, candidate_rows):
        pooled_key = pooled.get("outcomeKey")
        candidate_key = candidate.get("outcomeKey")
        if pooled_key is not None and candidate_key is not None and pooled_key != candidate_key:
            raise ValueError("paired rows must align by outcomeKey")
        paired.append((pooled, candidate))
    use_week = all(row.get("week") is not None for row, _ in paired)
    blocks = {}
    for pooled, candidate in paired:
        key = _block_key(pooled)
        blocks.setdefault(key, []).append((pooled, candidate))
    groups = list(blocks.values())
    result = {
        "method": "paired_week_block_bootstrap" if use_week else "paired_date_block_bootstrap",
        "blockKey": "week" if use_week else "date",
        "blockCount": len(groups),
        "resamples": int(resamples),
        "adequateBlocks": len(groups) >= 2,
        "metrics": {},
        "buckets": {},
    }
    if seed is None:
        seed = _bootstrap_seed(scoring_version, model_version)
    result["seed"] = int(seed)
    if len(groups) < 2 or resamples <= 0:
        return result

    def summarize(subset):
        output = {}
        for key in METRIC_KEYS:
            pooled_values = [p.get(key) for p, _ in subset]
            candidate_values = [c.get(key) for _, c in subset]
            valid_pairs = [(p, c) for p, c in zip(pooled_values, candidate_values)
                           if p is not None and c is not None]
            if not valid_pairs:
                output[key] = {"pooled": None, "candidate": None,
                               "candidateMinusPooled": None, "ci95": None}
                continue
            pooled_mean = float(np.mean([p for p, _ in valid_pairs]))
            candidate_mean = float(np.mean([c for _, c in valid_pairs]))
            delta = candidate_mean - pooled_mean
            output[key] = {
                "pooled": round(pooled_mean, 6),
                "candidate": round(candidate_mean, 6),
                "candidateMinusPooled": round(delta, 6),
                "ci95": None,
            }
        return output

    overall = summarize(paired)
    bucket_subsets = {}
    for bucket in LEAD_BUCKETS:
        key = bucket["key"]
        subset = [(p, c) for p, c in paired if p.get("leadBucket") == key]
        bucket_subsets[key] = summarize(subset)

    rng = np.random.default_rng(int(seed))
    samples = {key: [] for key in METRIC_KEYS}
    bucket_samples = {bucket["key"]: {key: [] for key in METRIC_KEYS}
                      for bucket in LEAD_BUCKETS}
    for _ in range(int(resamples)):
        chosen = rng.integers(0, len(groups), len(groups))
        picked = [pair for index in chosen for pair in groups[int(index)]]
        for key in METRIC_KEYS:
            pairs = [(p.get(key), c.get(key)) for p, c in picked
                     if p.get(key) is not None and c.get(key) is not None]
            if pairs:
                samples[key].append(float(np.mean([c - p for p, c in pairs])))
        for bucket in LEAD_BUCKETS:
            bkey = bucket["key"]
            for key in METRIC_KEYS:
                pairs = [(p.get(key), c.get(key)) for p, c in picked
                         if p.get("leadBucket") == bkey
                         and p.get(key) is not None and c.get(key) is not None]
                if pairs:
                    bucket_samples[bkey][key].append(
                        float(np.mean([c - p for p, c in pairs])))

    def attach(target, sample_map):
        for key, values in sample_map.items():
            if values:
                target[key]["ci95"] = [
                    round(float(np.quantile(values, .025)), 6),
                    round(float(np.quantile(values, .975)), 6),
                ]
        return target

    attach(overall, samples)
    for bucket in LEAD_BUCKETS:
        key = bucket["key"]
        attach(bucket_subsets[key], bucket_samples[key])
    result["metrics"] = overall
    result["buckets"] = bucket_subsets
    return result


def compare_arms(cases, pooled_cdf, candidate, *, thresholds=(), scoring_version="",
                 model_version="", resamples=BOOTSTRAP_RESAMPLES,
                 diagnostic_mode=False, evaluation_cutoff=None, fit_cutoff=None,
                 available_at=None, scoring_weights=None, league=None,
                 validation_mode="production", source_verifier=None,
                 requested_evidence_kind=None, ledger=None):
    """Paired pooled vs candidate metrics under the shared evidence policy."""
    ledger = _evaluation_ledger(
        cases, model_version=model_version, scoring_version=scoring_version,
        evaluation_cutoff=evaluation_cutoff, fit_cutoff=fit_cutoff,
        available_at=available_at, scoring_weights=scoring_weights,
        league=league, diagnostic_mode=diagnostic_mode,
        validation_mode=validation_mode, source_verifier=source_verifier,
        requested_evidence_kind=requested_evidence_kind, ledger=ledger)
    pooled_rows = []
    candidate_rows = []
    for case in _evaluation_entries(ledger, diagnostic_mode):
        draws = case.get("draws") if case.get("draws") is not None else case.get("_draws")
        if draws is None or not len(draws) or case.get("actual") is None:
            continue
        bucket = case.get("bucket") or lead_bucket(
            case.get("leadHours") or lead_hours(case.get("issuedAt"), case.get("tipoff")))
        base = {
            "outcomeKey": case.get("outcomeKey") or _unique_outcome_key(case),
            "caseId": case.get("caseId"),
            "date": case.get("date"),
            "week": case.get("week"),
            "leadBucket": bucket,
            "timingStatus": case.get("timingStatus") or "scheduled_fallback",
        }
        pooled_sel = selected_draws(draws, pooled_cdf)
        candidate_cdf = _cdf_for_case(
            candidate, case, pooled_cdf, diagnostic_mode=diagnostic_mode)
        candidate_sel = selected_draws(draws, candidate_cdf)
        pooled_rows.append({**base, **case_metrics(
            pooled_sel, case["actual"], thresholds=thresholds)})
        candidate_rows.append({**base, **case_metrics(
            candidate_sel, case["actual"], thresholds=thresholds)})
    pooled = {"overall": _aggregate_metric_dicts(pooled_rows),
              "buckets": {bucket["key"]: _aggregate_metric_dicts([
                  row for row in pooled_rows if row["leadBucket"] == bucket["key"]])
                  for bucket in LEAD_BUCKETS}}
    candidate_summary = {"overall": _aggregate_metric_dicts(candidate_rows),
                         "buckets": {bucket["key"]: _aggregate_metric_dicts([
                             row for row in candidate_rows if row["leadBucket"] == bucket["key"]])
                             for bucket in LEAD_BUCKETS}}
    uncertainty = paired_block_bootstrap(
        pooled_rows, candidate_rows, scoring_version=scoring_version,
        model_version=model_version, resamples=resamples)
    return {
        "pooled": pooled,
        "candidate": candidate_summary,
        "pairedDifference": uncertainty,
        "caseCounts": {
            "overall": len(pooled_rows),
            "byBucket": {bucket["key"]: sum(
                1 for row in pooled_rows if row["leadBucket"] == bucket["key"])
                for bucket in LEAD_BUCKETS},
            "byTimingStatus": {
                status: sum(1 for row in pooled_rows if row["timingStatus"] == status)
                for status in TIMING_STATUSES},
        },
        "evidence": {
            "ledgerVersion": ledger.get("ledgerVersion"),
            "ledgerHash": ledger.get("ledgerHash"),
            "diagnosticMode": bool(diagnostic_mode),
            "diagnosticOnly": bool(ledger.get("diagnosticOnly") or diagnostic_mode),
            "authoritativeEligible": bool(ledger.get("authoritativeEligible")),
            "evaluationCutoff": ledger.get("fitCutoff"),
            "evaluationCutoffDateOnly": bool(ledger.get("fitCutoffDateOnly")),
            "counts": copy.deepcopy(ledger.get("counts") or {}),
            "reasonCounts": copy.deepcopy(ledger.get("reasonCounts") or {}),
            "evidenceKind": ledger.get("evidenceKind"),
            "blockers": list(ledger.get("blockers") or []),
        },
    }


def tune_lead_calibration(fit_cases, tune_cases, *, model_version, scoring_version,
                          fit_cutoff, available_at, thresholds=(),
                          prior_grid=PRIOR_GRID, shrinkage_grid=SHRINKAGE_GRID,
                          bandwidth_grid=(None, *CONTINUOUS_BANDWIDTH_GRID),
                          min_verified_cases=MIN_BUCKET_VERIFIED_CASES,
                          allow_unverified_timing=False, metadata=None,
                          diagnostic_mode=False, validation_mode="production",
                          source_verifier=None, requested_evidence_kind=None,
                          scoring_weights=None, league=None,
                          evaluation_cutoff=None, ledger=None, tune_ledger=None):
    """Tune pooling/continuous settings on development dates only.

    Fit and tune/evaluation ledgers are constructed under the same evidence
    policy with distinct exact information cutoffs.  Production mode requires
    authoritative rows; diagnostic mode is explicitly labelled and never
    publishes an activatable artifact.
    """
    if isinstance(min_verified_cases, bool):
        raise ValueError(
            f"min_verified_cases must be >= predeclared minimum {MIN_BUCKET_VERIFIED_CASES}")
    try:
        verified_numeric = float(min_verified_cases)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"min_verified_cases must be >= predeclared minimum {MIN_BUCKET_VERIFIED_CASES}"
        ) from error
    if not math.isfinite(verified_numeric) or verified_numeric < MIN_BUCKET_VERIFIED_CASES:
        raise ValueError(
            f"min_verified_cases must be >= predeclared minimum {MIN_BUCKET_VERIFIED_CASES}")
    cutoff = evidence.normalize_cutoff(fit_cutoff, "fitCutoff")
    available = evidence.parse_availability(available_at, "availableAt")
    if available is None:
        raise ValueError("availableAt is required")
    if available["_dt"] < cutoff["_dt"]:
        raise ValueError("availableAt cannot precede fitCutoff")
    if ledger is None:
        ledger = evidence.ledger_from_cases(
            fit_cases, model_version=model_version, scoring_version=scoring_version,
            fit_cutoff=cutoff, available_at=available,
            scoring_weights=scoring_weights, league=league,
            diagnostic_mode=diagnostic_mode, validation_mode=validation_mode,
            source_verifier=source_verifier,
            requested_evidence_kind=requested_evidence_kind)
    if evaluation_cutoff is None:
        if diagnostic_mode:
            evaluation_cutoff = _derive_evaluation_cutoff(tune_cases)
        else:
            evaluation_cutoff = available["value"]
    eval_cutoff = evidence.normalize_cutoff(evaluation_cutoff, "evaluationCutoff")
    eval_available = (max(available["_dt"], eval_cutoff["_dt"])).isoformat()
    if tune_ledger is None:
        tune_ledger = evidence.ledger_from_cases(
            tune_cases, model_version=model_version, scoring_version=scoring_version,
            fit_cutoff=eval_cutoff, available_at=eval_available,
            scoring_weights=scoring_weights, league=league,
            diagnostic_mode=diagnostic_mode, validation_mode=validation_mode,
            source_verifier=source_verifier,
            requested_evidence_kind=requested_evidence_kind)
    fits = []
    for prior in prior_grid:
        for shrinkage in shrinkage_grid:
            for bandwidth in bandwidth_grid:
                artifact = fit_lead_artifact(
                    fit_cases, model_version=model_version, scoring_version=scoring_version,
                    fit_cutoff=fit_cutoff, available_at=available_at, prior=prior,
                    shrinkage=shrinkage, continuous_bandwidth=bandwidth,
                    active=bool(diagnostic_mode),
                    min_verified_cases=min_verified_cases, metadata=metadata,
                    scoring_weights=scoring_weights, league=league,
                    diagnostic_mode=diagnostic_mode, validation_mode=validation_mode,
                    source_verifier=source_verifier,
                    requested_evidence_kind=requested_evidence_kind, ledger=ledger)
                evaluation = evaluate_arm(
                    tune_cases,
                    lambda case, art=artifact: select_diagnostic_calibration(
                        art, lead_hours_value=case.get("leadHours") or lead_hours(
                            case.get("issuedAt"), case.get("tipoff")),
                        pooled_cdf=art["pooledCdf"], active=True,
                        issued_at=case.get("origin") or case.get("issuedAt"),
                        target_date=case.get("date"),
                        allow_unverified_timing=allow_unverified_timing)["cdf"],
                    thresholds=thresholds, diagnostic_mode=diagnostic_mode,
                    evaluation_cutoff=eval_cutoff, available_at=eval_available,
                    model_version=model_version, scoring_version=scoring_version,
                    scoring_weights=scoring_weights, league=league,
                    validation_mode=validation_mode,
                    source_verifier=source_verifier,
                    requested_evidence_kind=requested_evidence_kind,
                    ledger=tune_ledger)
                fits.append({
                    "hyperparameters": artifact["hyperparameters"],
                    "tuneCrps": evaluation["overall"]["crps"],
                    "artifact": artifact,
                    "evaluation": evaluation,
                })
    if not fits:
        raise ValueError("no calibration candidates to tune")
    baseline_artifact = fit_lead_artifact(
        fit_cases, model_version=model_version, scoring_version=scoring_version,
        fit_cutoff=fit_cutoff, available_at=available_at, active=False,
        min_verified_cases=min_verified_cases, metadata=metadata,
        scoring_weights=scoring_weights, league=league,
        diagnostic_mode=diagnostic_mode, validation_mode=validation_mode,
        source_verifier=source_verifier,
        requested_evidence_kind=requested_evidence_kind, ledger=ledger)
    pooled_eval = evaluate_arm(
        tune_cases, baseline_artifact["pooledCdf"], thresholds=thresholds,
        diagnostic_mode=diagnostic_mode, evaluation_cutoff=eval_cutoff,
        available_at=eval_available, model_version=model_version,
        scoring_version=scoring_version, scoring_weights=scoring_weights,
        league=league, validation_mode=validation_mode,
        source_verifier=source_verifier,
        requested_evidence_kind=requested_evidence_kind, ledger=tune_ledger)
    baseline_crps = pooled_eval["overall"]["crps"]
    eligible = [fit for fit in fits if fit["tuneCrps"] is not None]
    pending_reason = (
        FIT_STATUS_PENDING if (
            not diagnostic_mode
            and not ((ledger.get("evidenceDispositionFull") or {}).get(
                "authoritativeEligible") and ledger.get("authoritativeEligible")))
        else "INSUFFICIENT_TUNING_EVIDENCE")
    if not eligible or baseline_crps is None:
        selected = {"mode": "pooled", "hyperparameters": None,
                    "reason": (pending_reason if not diagnostic_mode
                               else "INSUFFICIENT_TUNING_EVIDENCE"),
                    "tuneCrps": baseline_crps, "pooledTuneCrps": baseline_crps,
                    "artifact": baseline_artifact, "evaluation": pooled_eval}
        return {"selected": selected, "candidates": fits,
                "diagnosticOnly": bool(diagnostic_mode
                                       or baseline_artifact.get("diagnosticOnly")),
                "authoritativeEligible": bool(baseline_artifact.get(
                    "authoritativeEligible") and not diagnostic_mode),
                "productionEligible": bool(baseline_artifact.get(
                    "productionEligible") and not diagnostic_mode),
                "activationAllowed": False,
                "fitCutoff": cutoff["boundary"],
                "evaluationCutoff": eval_cutoff["boundary"],
                "evaluationCutoffDateOnly": bool(eval_cutoff["dateOnly"]),
                "evidenceContractVersion": EVIDENCE_CONTRACT_VERSION,
                "ledgerHash": ledger.get("ledgerHash"),
                "tuneLedgerHash": tune_ledger.get("ledgerHash"),
                "evidence": pooled_eval.get("evidence"),
                "pooled": {"tuneCrps": baseline_crps, "evaluation": pooled_eval}}

    def rank(item):
        hp = item["hyperparameters"]
        return (round(float(item["tuneCrps"]), 12),
                hp["continuousBandwidth"] is not None,
                hp["shrinkage"], hp["prior"])

    eligible.sort(key=rank)
    best = eligible[0]
    if best["tuneCrps"] >= baseline_crps * 0.999:
        selected = {"mode": "pooled", "hyperparameters": None,
                    "reason": "NO_IMPROVEMENT_OVER_POOLED_WITHIN_0.1_PERCENT",
                    "tuneCrps": baseline_crps, "pooledTuneCrps": baseline_crps,
                    "artifact": baseline_artifact, "evaluation": pooled_eval}
    else:
        selected = {"mode": "lead_specific", "hyperparameters": best["hyperparameters"],
                    "reason": "LOWEST_DEVELOPMENT_CRPS",
                    "tuneCrps": best["tuneCrps"], "pooledTuneCrps": baseline_crps,
                    "artifact": best["artifact"], "evaluation": best["evaluation"]}
    return {"selected": selected, "candidates": fits,
            "diagnosticOnly": bool(diagnostic_mode
                                   or baseline_artifact.get("diagnosticOnly")),
            "authoritativeEligible": bool(
                baseline_artifact.get("authoritativeEligible") and not diagnostic_mode),
            "productionEligible": bool(
                baseline_artifact.get("productionEligible") and not diagnostic_mode),
            "activationAllowed": False,
            "fitCutoff": cutoff["boundary"],
            "evaluationCutoff": eval_cutoff["boundary"],
            "evaluationCutoffDateOnly": bool(eval_cutoff["dateOnly"]),
            "evidenceContractVersion": EVIDENCE_CONTRACT_VERSION,
            "ledgerHash": ledger.get("ledgerHash"),
            "tuneLedgerHash": tune_ledger.get("ledgerHash"),
            "evidence": pooled_eval.get("evidence"),
            "pooled": {"tuneCrps": baseline_crps, "evaluation": pooled_eval}}


def tune_hyperparameters(fit_cases, tune_cases, **kwargs):
    """Compatibility alias for :func:`tune_lead_calibration`."""
    return tune_lead_calibration(fit_cases, tune_cases, **kwargs)


def _ratio_ok(candidate, pooled, multiplier):
    if candidate is None or pooled is None:
        return False
    if pooled == 0:
        return candidate <= 0
    return candidate <= pooled * multiplier


def release_gate(pooled_metrics, candidate_metrics, uncertainty, *, provenance,
                 timing_coverage, supported_buckets, sparse_buckets,
                 candidate_applied_to_sparse=False, artifact_validation=None):
    """Apply the frozen accuracy/calibration/timing release gate.

    ``provenance`` carries booleans/counts describing the holdout.  The gate
    fails closed: any missing evidence, authority gap or metric failure keeps
    the pooled calibration active.
    """
    blockers = []
    checks = {}

    def check(name, condition, blocker):
        checks[name] = bool(condition)
        if not condition:
            blockers.append(blocker)

    required_provenance = (
        ("authoritativeSavedProspectiveHoldout", "EVIDENCE_NOT_AUTHORITATIVE_SAVED_HOLDOUT"),
        ("untouchedHoldout", "HOLDOUT_NOT_UNTOUCHED"),
        ("fitCutoffStrictlyBeforeHoldout", "FIT_CUTOFF_NOT_BEFORE_HOLDOUT"),
        ("artifactKeysAndCutoffValid", "ARTIFACT_VALIDATION_FAILED"),
        ("noTuningOnHoldout", "TUNING_LEAKAGE_INTO_HOLDOUT"),
        ("task5CorrectedReplayHarness", "CORRECTED_TASK5_REPLAY_HARNESS_PENDING"),
    )
    for key, blocker in required_provenance:
        check(key, bool(provenance.get(key)), blocker)
    holdout_cases = int(provenance.get("holdoutCases") or 0)
    check("minimumHoldoutCases", holdout_cases >= MIN_HOLDOUT_CASES,
          "HOLDOUT_SAMPLE_BELOW_MINIMUM")
    holdout_buckets = provenance.get("holdoutCasesByBucket") or {}
    for bucket_key in supported_buckets:
        check(f"minimumHoldoutCases:{bucket_key}",
              int(holdout_buckets.get(bucket_key) or 0) >= MIN_HOLDOUT_BUCKET_CASES,
              f"HOLDOUT_BUCKET_SAMPLE_BELOW_MINIMUM:{bucket_key}")
    weeks = provenance.get("holdoutWeeks") or []
    dates = provenance.get("holdoutDates") or []
    check("holdoutBlocks",
          len(set(weeks)) >= MIN_HOLDOUT_WEEK_BLOCKS
          or (not weeks and len(set(dates)) >= MIN_HOLDOUT_DATE_BLOCKS),
          "HOLDOUT_BLOCKS_BELOW_MINIMUM")
    if isinstance(timing_coverage, (int, float)):
        timing_coverage = {"overall": timing_coverage}
    overall_coverage = (timing_coverage or {}).get("overall")
    check("verifiedTimingCoverageOverall",
          overall_coverage is not None and overall_coverage >= MIN_TIMING_COVERAGE,
          "VERIFIED_TIMING_COVERAGE_BELOW_MINIMUM:overall")
    bucket_coverage = (timing_coverage or {}).get("buckets") or {}
    for bucket_key in supported_buckets:
        coverage = bucket_coverage.get(bucket_key)
        check(f"verifiedTimingCoverage:{bucket_key}",
              coverage is not None and coverage >= MIN_TIMING_COVERAGE,
              f"VERIFIED_TIMING_COVERAGE_BELOW_MINIMUM:{bucket_key}")
    check("artifactValidation",
          isinstance(artifact_validation, dict)
          and bool(artifact_validation.get("valid")),
          "ARTIFACT_VALIDATION_FAILED")
    check("noCandidateOnSparseBuckets", not candidate_applied_to_sparse,
          "CANDIDATE_APPLIED_TO_SPARSE_OR_UNVERIFIED_BUCKET")

    pooled_overall = (pooled_metrics or {}).get("overall") or {}
    candidate_overall = (candidate_metrics or {}).get("overall") or {}
    pooled_buckets = (pooled_metrics or {}).get("buckets") or {}
    candidate_buckets = (candidate_metrics or {}).get("buckets") or {}
    diff = (uncertainty or {}).get("metrics") or {}
    bucket_diff = (uncertainty or {}).get("buckets") or {}

    def ci_upper(container, key="crps"):
        entry = (container or {}).get(key) or {}
        ci = entry.get("ci95")
        return ci[1] if isinstance(ci, list) and len(ci) == 2 else None

    # 2. Overall CRPS improvement and paired upper bound below zero.
    check("overallCrpsImprovement",
          _ratio_ok(candidate_overall.get("crps"), pooled_overall.get("crps"), 0.995),
          "OVERALL_CRPS_IMPROVEMENT_INSUFFICIENT")
    upper = ci_upper(diff, "crps")
    check("overallCrpsPairedUpper", upper is not None and upper < 0,
          "OVERALL_CRPS_PAIRED_INTERVAL_NOT_NEGATIVE")
    check("overallBeatBrierImprovement",
          _ratio_ok(candidate_overall.get("beatBrier"), pooled_overall.get("beatBrier"), 0.995),
          "OVERALL_BEAT_BRIER_IMPROVEMENT_INSUFFICIENT")
    upper = ci_upper(diff, "beatBrier")
    check("overallBeatBrierPairedUpper", upper is not None and upper < 0,
          "OVERALL_BEAT_BRIER_PAIRED_INTERVAL_NOT_NEGATIVE")

    # 3. At least one supported bucket materially improves; all are non-inferior.
    improved_bucket = False
    for bucket_key in supported_buckets:
        p = pooled_buckets.get(bucket_key) or {}
        c = candidate_buckets.get(bucket_key) or {}
        if (_ratio_ok(c.get("crps"), p.get("crps"), 0.99)
                and (ci_upper(bucket_diff.get(bucket_key), "crps") is not None
                     and ci_upper(bucket_diff.get(bucket_key), "crps") < 0)):
            improved_bucket = True
        check(f"bucketCrpsNonInferior:{bucket_key}",
              _ratio_ok(c.get("crps"), p.get("crps"), 1.01),
              f"BUCKET_CRPS_WORSE_THAN_POOLED:{bucket_key}")
        check(f"bucketMedianMaeNonInferior:{bucket_key}",
              _ratio_ok(c.get("medianAbsError"), p.get("medianAbsError"), 1.03),
              f"BUCKET_MEDIAN_ERROR_WORSE_THAN_POOLED:{bucket_key}")
        check(f"bucketBeatBrierNonInferior:{bucket_key}",
              _ratio_ok(c.get("beatBrier"), p.get("beatBrier"), 1.02),
              f"BUCKET_BEAT_BRIER_WORSE_THAN_POOLED:{bucket_key}")
    check("atLeastOneBucketImproves", improved_bucket,
          "NO_SUPPORTED_BUCKET_CRPS_IMPROVEMENT")

    # 5. Coverage and sharpness, overall and every bucket.
    scopes = [("overall", pooled_overall, candidate_overall)]
    scopes.extend((key, pooled_buckets.get(key) or {}, candidate_buckets.get(key) or {})
                  for key in supported_buckets)
    for scope, pooled, candidate in scopes:
        for level, low, high in (("50", 0.45, 0.55), ("80", 0.74, 0.86)):
            cov_key = f"interval{level}Coverage"
            width_key = f"interval{level}Width"
            coverage = candidate.get(cov_key)
            check(f"coverage{level}:{scope}",
                  coverage is not None and low <= coverage <= high,
                  f"INTERVAL_{level}_COVERAGE_OUT_OF_RANGE:{scope}")
            if pooled.get(cov_key) is not None and coverage is not None:
                check(f"coverageErrorVsPooled{level}:{scope}",
                      abs(coverage - (low + high) / 2.0)
                      <= abs(pooled[cov_key] - (low + high) / 2.0) + 0.02 + 1e-12,
                      f"INTERVAL_{level}_COVERAGE_ERROR_WORSE_THAN_POOLED:{scope}")
            else:
                check(f"coverageErrorVsPooled{level}:{scope}", False,
                      f"INTERVAL_{level}_COVERAGE_MISSING:{scope}")
            check(f"width{level}:{scope}",
                  _ratio_ok(candidate.get(width_key), pooled.get(width_key), 1.10),
                  f"INTERVAL_{level}_WIDTH_WORSE_THAN_POOLED:{scope}")

    return {
        "passed": len(blockers) == 0,
        "blockers": blockers,
        "checks": checks,
        "supportedBuckets": list(supported_buckets),
        "sparseBuckets": list(sparse_buckets),
        "rule": "all predeclared accuracy, calibration, sharpness, timing and authority gates must pass",
    }
