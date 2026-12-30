"""A09c: corrected fold-specific boosted non-shooting count-head OOF artifacts.

This module owns the corrected fold-specific non-shooting count head slice
(OREB/DREB/AST/STL/BLK/TOV) required by the corrective audit.  It reuses the
original Part II task 6 rate/count model (exposure-weighted Poisson
HistGradientBoosting per-minute rate heads with role-pooled Gamma-Poisson
fallback and Gamma-Poisson dispersion), but fits and calibrates each rolling
fold only on strictly earlier point-in-time evidence:

* training labels are resolved as of the fold's corrected static fit cutoff
  (A01b ``build_corrected_split_manifest`` / A01a-A01b training-label
  snapshot semantics, A12b origin-only feature contract);
* only authoritative verified-played outcome revisions with actual positive
  minutes and a complete canonical box line (A16a/A17b evidence classifier,
  including the authoritative vs provisional-discipline split) are used;
* training cases must have origins and input provenance strictly before the
  fold fit cutoff (A01c consumer evidence contract);
* HGB settings, per-stat boosted-vs-role-pooled fallback and Gamma-Poisson
  dispersion are selected on deterministic earlier expanding-window OOF folds
  carved only from the fold's already-available training labels; no later
  fold, validation or future outcome is ever read for fitting/calibration;
* verified opportunity heads are fitted only from origin-valid, verified
  opportunity evidence available at or before the fold cutoff.  When the
  opportunity table is empty or the case lacks forecastable pregame
  opportunity exposure, the per-minute head is explicitly retained with
  ``opportunity_available`` / ``opportunityTableAvailable`` / fallback
  provenance -- no opportunity evidence is fabricated;
* inference consumes A09a shared sampled minutes (the shared
  ``shared-exposure-1`` fixture contract validated with A05 physical bounds);
  no independent minutes sampler is used and missing shared exposure is a
  structured excluded outcome (unless an explicit generated fallback is
  requested for fixture diagnostics);
* artifacts use the A06/A01a portable checksummed artifact contract
  (``artifact_manifest.json`` + ``payload.json`` + ``arrays.npz``) with
  corrected fit manifests and fold/bundle metadata for A09d/A10.

The module is experimental and inactive: no default forecast, service, API or
production scoring path imports or calls it.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import pickle
import platform
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import grading_evidence as ge
from . import ml_counts as mc
from . import ml_features as mf
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import model as model_module
from . import opportunity_denominator as od
from . import replay_origin as replay
from . import scoring_line as sl

# ---------------------------------------------------------------------------
# Versions / contract constants
MODULE_VERSION = "goal-corrective-a09c-counts-oof-1"
CANDIDATE_ID = "a09c_boosted_count_oof_heads"
CANDIDATE_VERSION = "goal-corrective-a09c-count-oof-1"
FOLD_ARTIFACT_VERSION = "goal-corrective-a09c-fold-count-artifact-1"
ARTIFACT_KIND = "goal-corrective-a09c-fold-count-oof-artifact-1"
BUNDLE_VERSION = "goal-corrective-a09c-count-oof-bundle-1"
BUNDLE_KIND = "goal-corrective-a09c-fold-count-oof-bundle"
FOLD_PLAN_VERSION = "goal-corrective-a09c-fold-plan-1"
DISPERSION_PROTOCOL_VERSION = "goal-corrective-a09c-earlier-oof-dispersion-1"
TUNING_VERSION = "goal-corrective-a09c-earlier-oof-tuning-1"
EVALUATION_VERSION = "goal-corrective-a09c-fold-evaluation-1"
SYNTHETIC_FIXTURE_VERSION = "a09c-synthetic-fold-fixture-1"
SYNTHETIC_EVIDENCE_KIND = "synthetic_fixture_only_not_real_oof"
AUTHORITATIVE_EVIDENCE_KIND = "authoritative_point_in_time_fold_oof"

SUPPORTED_FOLD_ARTIFACT_VERSIONS = (FOLD_ARTIFACT_VERSION,)
SUPPORTED_BUNDLE_VERSIONS = (BUNDLE_VERSION,)
LEGACY_VERSION_PREFIXES = ("part2-task6-", "part2-task5-", "part2-task4-")
DEFAULT_PREPROCESSING_VERSION = "a09c_counts_preprocessing_1"
DEFAULT_EARLIER_OOF_FOLDS = 2
DEFAULT_EXPOSURE_SAMPLES = 32
DEFAULT_FEATURE_LEVEL = "full"
DEFAULT_OPPORTUNITY_MIN_ROWS = mc.MIN_OPPORTUNITY_ROWS
STATS = tuple(mc.COUNT_STATS)
OUTPUT_KIND = mc.OUTPUT_KIND
MODES = ("boosted_poisson", "role_pooled_prior", "role_pooled_fallback")
SHARED_EXPOSURE_CONTRACT = mr.EXPOSURE_CONTRACT_VERSION
A09A_EXPOSURE_SOURCE = "a09a_shared_sampled_minutes_fixture"
GENERATED_EXPOSURE_SOURCE = "generated_pregame_exposure_fallback_not_a09a"
MEAN_MINUTE_FALLBACK_SOURCE = "pregame_mean_minutes_point_fallback"
SYNTHETIC_EXPOSURE_SOURCE = "a09a_shared_sampled_minutes_fixture_synthetic"

# Predeclared fold-fit and authoritative-run expectations recorded in blocked
# reports; these are the genuine inputs absent at checkpoint 3.
AUTHORITATIVE_INPUT_REQUIREMENTS = (
    "A01b corrected dataset (pit-ml-features-2 / origin-only-feature-contract-1) "
    "with origin-valid inputProvenance strictly before each fold static cutoff",
    "A13a appearance_revisions with recorded authoritative known_from timestamps "
    "for played outcome labels available at each fold static cutoff "
    "(provisional unverified-discipline rows are excluded from authoritative fit)",
    "A05/A09a shared sampled minutes exposure fixtures "
    "(shared-exposure-1 + A05 physical bounds) for earlier-OOF and fold cases",
    "optional origin-valid verified opportunity rows/features available at or "
    "before each fold cutoff; when absent per-minute heads are retained explicitly",
)


class CountOOFBlockerError(ValueError):
    """Structured blocker raised when a fold cannot be fitted honestly."""

    def __init__(self, message, *, code="a09c_fold_fit_blocked", details=None):
        super().__init__(str(message))
        self.code = str(code)
        self.details = copy.deepcopy(details or {})
        self.cli_details = True

    def to_dict(self):
        return {
            "code": self.code,
            "message": str(self),
            "details": copy.deepcopy(self.details),
        }


class MissingSharedExposureError(mr.ConsumerEvidenceError):
    def __init__(self, message, *, details=None):
        super().__init__("missing_shared_exposure", str(message),
                         **(details or {}))


# ---------------------------------------------------------------------------
# C19b: canonical count-head training/prediction case eligibility + evidence
C19B_BINDING_VERSION = "goal-corrective-c19b-count-head-case-binding-1"
C19B_SELECTION_CONTRACT_VERSION = "goal-corrective-c19b-count-case-eligibility-1"
EVIDENCE_VALIDATION_MODES = ("production", "contract_fixture")
C19B_REQUIRED_CASE_BINDING_FIELDS = (
    "caseId", "outcomeId", "origin", "targetDate", "gameId", "playerId",
    "caseWeight", "featureRowDigest", "inputProvenanceDigest",
    "caseUniverseDigest", "outcomeDataDigest",
)

try:  # C02 canonical evidence-kind module (available after C02 integration).
    from . import ml_evidence_kind as _c19b_mek
except Exception:  # pragma: no cover - standalone baseline compatibility
    _c19b_mek = None

_C19B_MARKER_KEYS = frozenset({
    "syntheticonly", "synthetic", "syntheticfixture", "syntheticfixtureonly",
    "syntheticfixtureonlynotrealoof", "notrealevidence", "notrealevidenceonly",
    "nonrealevidence", "mockonly", "fixturemock", "fixtureonly", "fixture",
    "isfixture", "fixturemarked", "fixturemarker", "fixturestub",
    "contractfixtureonly", "contractfixture", "contractfixturemarker",
    "fixturecontract", "contractfixturevalidation", "contractfixtureinput",
    "diagnosticonly", "diagnosticfixture", "diagnosticmode",
    "diagnosticonlyrecord", "revisiondiagnosticonly", "structuralvalidationonly",
})
_C19B_DATA_KEYS = frozenset({
    "features", "featurevector", "missingness", "weightsvector", "values",
    "draws", "array", "arrays", "scoredraws", "boxscoredraws", "minutesdraws",
    "gameMinutes", "regulationMinutes", "overtimeMinutes", "featureColumns",
    "trainingOutcomeIds", "outcomeIds", "caseIds", "componentRevisionIds",
})
_C19B_IDENTITY_KEYS = frozenset({
    "source", "sourcename", "sourcekind", "sourcetype", "sourceid",
    "provider", "providerkind", "producer", "producername", "builder",
    "componentversion", "modelversion", "candidateversion", "bundleversion",
    "fixtureversion", "revisionsource", "datasource", "datasetsource",
})


def _c19b_norm_key(key):
    import re as _re
    text = _re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key))
    return _re.sub(r"[^a-z0-9]", "", text.casefold())


def _c19b_fallback_markers(document):
    """Minimal standalone marker scan used only when C02 module is absent.

    After C02 integration this is never used; all marker classification goes
    through the canonical ``ml_evidence_kind`` module.
    """
    markers = []
    seen = 0

    def _walk(value, label, depth=0):
        nonlocal seen
        if seen > 100000 or depth > 10:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                seen += 1
                nk = _c19b_norm_key(key)
                path = f"{label}.{key}"
                if nk in _C19B_MARKER_KEYS:
                    if isinstance(item, bool):
                        if item:
                            markers.append(nk)
                    elif isinstance(item, (int, float)):
                        if item:
                            markers.append(nk)
                    elif isinstance(item, str):
                        if item.strip().casefold() not in (
                                "", "false", "0", "no", "none", "null",
                                "off", "not_applicable"):
                            markers.append(nk)
                elif nk == "evidencekind" and isinstance(item, str):
                    kind = item.casefold()
                    if any(token in kind for token in (
                            "synthetic", "fixture", "mock", "diagnostic",
                            "contract_fixture")):
                        markers.append(f"evidenceKind={item}")
                elif nk in _C19B_IDENTITY_KEYS and isinstance(item, str):
                    text = item.casefold()
                    if any(token in text for token in (
                            "synthetic", "fixture", "mock", "stub")) and \
                            not any(neg in text for neg in (
                                "non_fixture", "fixture-free", "fixture_free",
                                "not_synthetic", "not_synthetic")):
                        markers.append(f"{key}={item}")
                if nk in _C19B_DATA_KEYS:
                    continue
                _walk(item, path, depth + 1)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value[:5000]):
                _walk(item, f"{label}[{index}]", depth + 1)

    _walk(document, "count_document")
    return sorted(set(markers))


def _c19b_collect_markers(document):
    if _c19b_mek is not None:
        try:
            return sorted(set(
                str(item) for item in _c19b_mek.collect_evidence_markers(
                    document, root_label="count_oof")))
        except Exception:
            pass
    return _c19b_fallback_markers(document)


def _c19b_disposition_summary(disposition):
    keys = (
        "evidenceKind", "declaredEvidenceKind", "requestedEvidenceKind",
        "validationMode", "realModeRequested", "syntheticOnly",
        "notRealEvidence", "fixtureOnly", "contractFixtureOnly",
        "diagnosticOnly", "structuralValidationOnly",
        "authoritativeEligible", "realEvidenceBound", "sourceIdentityVerified",
        "conflict", "conflictReason", "activationAllowed",
        "defaultModelUnchanged", "manifestIdentities", "sourceVersions",
    )
    summary = {}
    for key in keys:
        if key in disposition:
            summary[key] = copy.deepcopy(disposition[key])
    summary["markerNames"] = [
        str(item) for item in (disposition.get("markerNames")
                               or disposition.get("markers") or [])][:64]
    summary["markerCount"] = int(disposition.get("markerCount")
                                 or len(summary["markerNames"]))
    summary["blockerCodes"] = sorted(set(
        str(item) for item in (disposition.get("blockerCodes") or [])))
    summary["blockers"] = copy.deepcopy(
        (disposition.get("blockers") or [])[:16])
    summary["activationAllowed"] = False
    summary["defaultModelUnchanged"] = True
    if "markerSet" in disposition:
        summary["markerSet"] = list(disposition["markerSet"])
    return summary


def _c19b_inspect_evidence(document, *, requested_evidence_kind=None,
                           context="count head evidence",
                           validation_mode="production",
                           source_verifier=None):
    if validation_mode not in EVIDENCE_VALIDATION_MODES:
        raise ValueError(
            f"unsupported evidence validation mode {validation_mode!r}; "
            f"expected one of {list(EVIDENCE_VALIDATION_MODES)}")
    if _c19b_mek is not None:
        disposition = _c19b_mek.inspect_evidence(
            document,
            requested_evidence_kind=requested_evidence_kind,
            context=context, root_label="count_oof",
            validation_mode=validation_mode,
            source_verifier=source_verifier)
        return _c19b_disposition_summary(disposition)
    markers = _c19b_fallback_markers(document)
    requested = str(requested_evidence_kind or "unspecified")
    req_norm = requested.casefold()
    real_requested = bool(
        "real" in req_norm and not any(
            token in req_norm for token in ("synthetic", "fixture", "mock")))
    structural = validation_mode == "contract_fixture"
    blocker_codes = []
    if markers:
        if real_requested:
            blocker_codes.append("synthetic_real_evidence_conflict")
        else:
            blocker_codes.append("explicit_fixture_or_diagnostic_marker")
    if structural:
        blocker_codes.append("structural_fixture_validation_only")
    if real_requested and not structural and source_verifier is None:
        blocker_codes.append("independently_verified_source_identity_required")
    fixture_markers = bool(markers)
    declared_real = bool(
        isinstance(document, dict)
        and str(document.get("evidenceKind") or "").casefold() in (
            "real", "observed_real", "genuine_real"))
    if structural:
        kind = "contract_fixture"
    elif fixture_markers:
        if any("contract" in item.casefold() for item in markers):
            kind = "contract_fixture"
        elif any("diagnostic" in item.casefold() for item in markers):
            kind = "diagnostic_fixture"
        else:
            kind = "synthetic_fixture"
    elif real_requested or declared_real:
        kind = "unverified_real_claim"
    elif any(token in req_norm for token in (
            "synthetic", "fixture", "diagnostic")):
        kind = req_norm if req_norm in (
            "synthetic_fixture", "diagnostic_fixture", "contract_fixture") \
            else "diagnostic_fixture"
    else:
        kind = "unspecified"
    synthetic_only = bool(
        fixture_markers or structural or kind in (
            "synthetic_fixture", "diagnostic_fixture", "contract_fixture"))
    authoritative_eligible = bool(
        not structural and real_requested and not fixture_markers
        and source_verifier is not None)
    if authoritative_eligible:
        blocker_codes = []
    summary = {
        "evidenceKind": kind,
        "declaredEvidenceKind": (
            document.get("evidenceKind") if isinstance(document, dict) else None),
        "requestedEvidenceKind": requested,
        "validationMode": validation_mode,
        "realModeRequested": real_requested,
        "syntheticOnly": synthetic_only,
        "notRealEvidence": not authoritative_eligible,
        "fixtureOnly": bool(fixture_markers or structural),
        "contractFixtureOnly": bool(
            structural or any("contract" in item.casefold()
                              for item in markers)),
        "diagnosticOnly": not authoritative_eligible,
        "structuralValidationOnly": structural,
        "authoritativeEligible": authoritative_eligible,
        "realEvidenceBound": authoritative_eligible,
        "sourceIdentityVerified": bool(
            authoritative_eligible and source_verifier is not None),
        "sourceVersions": {},
        "manifestIdentities": {},
        "markerNames": markers[:64],
        "markerCount": len(markers),
        "blockerCodes": sorted(set(blocker_codes)),
        "blockers": [{"code": item} for item in sorted(set(blocker_codes))],
        "conflict": bool(fixture_markers and real_requested),
        "conflictReason": (
            "fixture/diagnostic markers conflict with real evidence request"
            if fixture_markers and real_requested else None),
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "markerSet": sorted({
            "contract_fixture" if "contract" in item.casefold()
            else "diagnostic_fixture" if "diagnostic" in item.casefold()
            else "synthetic_fixture" for item in markers}),
    }
    return summary


def _c19b_case_feature_row_digest(case):
    """Compute the canonical C01 feature-row digest (compat fallback)."""
    digest_fn = getattr(mf, "canonical_case_feature_row_digest", None)
    if callable(digest_fn):
        try:
            return str(digest_fn(case))
        except (TypeError, ValueError, KeyError):
            pass
    payload = {
        "contractVersion": "c19b-count-case-feature-row-fallback-1",
        "caseId": case.get("caseId"),
        "outcomeId": case.get("outcomeId"),
        "origin": case.get("origin"),
        "targetDate": str(case.get("targetDate", ""))[:10],
        "gameId": str(case.get("gameId")),
        "playerId": str(case.get("playerId")),
        "featureVersion": case.get("featureVersion"),
        "featureColumnsSha256": case.get("featureColumnsSha256"),
        "features": _json_clean(list(case.get("features") or [])),
        "missingness": case.get("missingness"),
        "missingnessFlags": case.get("missingnessFlags") or {},
        "inputProvenanceDigest": (
            (case.get("inputProvenance") or {}).get("revisionDigest")
            if isinstance(case.get("inputProvenance"), dict) else None),
        "caseUniverseSha256": (
            canonical_sha256(case.get("caseUniverse"))
            if case.get("caseUniverse") is not None else None),
    }
    return canonical_sha256(payload)


def _c19b_validate_feature_row_hash(case):
    """Check exact feature identity/hash when a frozen row digest is supplied."""
    try:
        digest = _c19b_case_feature_row_digest(case)
    except Exception:
        return False, None, "invalid_case_feature_row"
    declared = case.get("featureRowDigest")
    if declared not in (None, "") and str(declared) != digest:
        return False, digest, "case_feature_row_hash_mismatch"
    feature_row = case.get("featureRow")
    if isinstance(feature_row, dict):
        row_digest = feature_row.get("rowDigest")
        if row_digest not in (None, "") and str(row_digest) != digest:
            return False, digest, "case_feature_row_hash_mismatch"
        row_features = feature_row.get("features")
        case_features = case.get("features")
        if row_features is not None and case_features is not None:
            if _json_clean(list(row_features)) != _json_clean(list(case_features)):
                return False, digest, "case_feature_row_hash_mismatch"
    return True, digest, None


def _c19b_universe_validation(case, origin_iso):
    try:
        validation = mf.validate_case_universe(
            case, origin=origin_iso,
            player_id=case.get("playerId"), game_id=case.get("gameId"),
            target_date=str(case.get("targetDate", ""))[:10],
            require_authoritative=False, allow_diagnostic=True)
    except Exception:
        return False, "case_universe_invalid", {}
    issues = validation.get("issues") or []
    status = str(validation.get("status") or "")
    invalid = bool(
        issues or status in ("case_universe_invalid", "missing_case_universe"))
    return invalid, (status or "case_universe_invalid"), validation


def _c19b_scope_issues(case, *, scoring_weights):
    """Validate C24 origin scope fields carried by source provenance entries."""
    issues = []
    case_league = case.get("league")
    case_season = case.get("season")
    case_scoring = case.get("scoringVersion")
    expected_scoring = (model_module.scoring_version(scoring_weights)
                        if isinstance(scoring_weights, dict) and scoring_weights
                        else None)
    if case_scoring not in (None, "") and expected_scoring and \
            str(case_scoring) != str(expected_scoring):
        issues.append("scoring_version_mismatch")
    weights_sha = (canonical_sha256(scoring_weights)
                   if isinstance(scoring_weights, dict) and scoring_weights
                   else None)
    prov = case.get("inputProvenance")
    entries = prov.get("inputs") if isinstance(prov, dict) else None
    if not isinstance(entries, list):
        return issues
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        source = str(entry.get("source") or "")
        entry_league = entry.get("leagueId", entry.get("league"))
        if case_league not in (None, "") and entry_league not in (None, ""):
            if str(entry_league) != str(case_league):
                issues.append("source_scope_league_mismatch")
        entry_season = entry.get("season")
        if case_season not in (None, "") and entry_season not in (None, ""):
            if str(entry_season)[:4] != str(case_season)[:4]:
                issues.append("source_scope_season_mismatch")
        if source == "scoring":
            entry_scoring = entry.get("scoringVersion")
            if case_scoring not in (None, "") and entry_scoring not in (None, ""):
                if str(entry_scoring) != str(case_scoring):
                    issues.append("scoring_version_mismatch")
            entry_sha = entry.get("scoringWeightsSha256")
            if weights_sha and entry_sha not in (None, ""):
                if str(entry_sha) != weights_sha:
                    issues.append("scoring_weights_hash_mismatch")
            if entry.get("strictPointInTime") is False or \
                    str(entry.get("scoringMode") or "") in (
                        "explicit_override", "predeclared_fallback"):
                issues.append("non_authoritative_scoring_scope")
            if str(entry.get("source") or "") == "origin_snapshot" and \
                    entry.get("strictPointInTime") is False:
                issues.append("non_authoritative_scoring_scope")
    return sorted(set(issues))


def _c19b_case_evidence_markers(case, *, extra_context=None):
    document = {"case": case}
    if extra_context is not None:
        document["context"] = extra_context
    return _c19b_collect_markers(document)


# ---------------------------------------------------------------------------
# Generic helpers
def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _json_clean(value):
    return mc._json_clean(value)


def canonical_sha256(value):
    return mr.canonical_sha256(value)


def _raw_file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, payload, *, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(_json_clean(payload), ensure_ascii=False,
                          allow_nan=False, sort_keys=True,
                          separators=(",", ":")) + "\n"
    else:
        text = json.dumps(_json_clean(payload), ensure_ascii=False,
                          allow_nan=False, sort_keys=True, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": _raw_file_sha256(path)}


def _scoring_weights_for_name(name):
    label = str(name or "primary").strip().casefold()
    if label in ("primary", "primary_sleeper"):
        return dict(mr.PRIMARY_WEIGHTS), "primary"
    if label in ("alternate", "alternate_weighted"):
        return dict(mr.ALTERNATE_WEIGHTS), "alternate"
    if label in ("minute", "minute_weighted", "minute_weights"):
        return dict(mr.MINUTE_WEIGHTS), "minute_weighted"
    raise ValueError(f"unsupported scoring label: {name!r}")


def _case_identity(case):
    return {field: case[field]
            for field in ("caseId", "outcomeId", "playerId", "gameId", "origin")}


def _outcome_map(outcomes):
    if isinstance(outcomes, dict):
        return {str(key): value for key, value in outcomes.items()
                if isinstance(value, dict)}
    return {str(record["outcomeId"]): record
            for record in (outcomes or [])
            if isinstance(record, dict) and record.get("outcomeId")}


def _canonical_case_valid(case):
    try:
        origin_iso = replay.canonical_origin(case.get("origin"))
        target_day = replay._date(case.get("targetDate")).isoformat()
        player = str(case.get("playerId"))
        game = str(case.get("gameId"))
        expected_case_id = replay.case_id(origin_iso, target_day, player, game)
        expected_outcome_id = mf.outcome_id(target_day, game, player)
        if str(case.get("caseId")) != expected_case_id:
            return False, "case_id_mismatch"
        if str(case.get("outcomeId")) != expected_outcome_id:
            return False, "outcome_id_mismatch"
    except Exception:
        return False, "invalid_identity"
    return True, None


# ---------------------------------------------------------------------------
# Exposure fixtures (A09a shared sampled minutes / A05 bounds)
def normalize_exposure_fixtures(exposure_fixtures):
    """Normalize an exposure fixture collection to ``{caseId: fixture}``."""
    if exposure_fixtures in (None, ""):
        return {}
    if isinstance(exposure_fixtures, (str, Path)):
        return normalize_exposure_fixtures(
            json.loads(Path(exposure_fixtures).read_text(encoding="utf-8")))
    if isinstance(exposure_fixtures, dict):
        if "exposureByCaseId" in exposure_fixtures:
            return normalize_exposure_fixtures(
                exposure_fixtures["exposureByCaseId"])
        if "exposureFixtures" in exposure_fixtures:
            return normalize_exposure_fixtures(
                exposure_fixtures["exposureFixtures"])
        if "contractVersion" in exposure_fixtures and "caseId" in exposure_fixtures:
            fixture = exposure_fixtures
            return {str(fixture["caseId"]): fixture}
        result = {}
        for key, value in exposure_fixtures.items():
            if not isinstance(value, dict):
                raise ValueError(
                    f"exposure fixture for {key!r} must be a mapping")
            fixture = value
            fixture_case_id = fixture.get("caseId")
            if fixture_case_id not in (None, "") and str(fixture_case_id) != str(key):
                raise ValueError(
                    f"exposure fixture caseId {fixture_case_id!r} disagrees "
                    f"with map key {key!r}")
            result[str(fixture_case_id or key)] = fixture
        return result
    if isinstance(exposure_fixtures, (list, tuple)):
        result = {}
        for fixture in exposure_fixtures:
            if not isinstance(fixture, dict):
                raise ValueError("exposure fixtures must be mappings")
            case_id = fixture.get("caseId")
            if not case_id:
                raise ValueError("exposure fixture missing caseId")
            if str(case_id) in result:
                raise ValueError(
                    f"duplicate exposure fixture for caseId {case_id!r}")
            result[str(case_id)] = fixture
        return result
    raise ValueError("unsupported exposure fixture container")


def validate_shared_exposure_for_case(case, exposure, *,
                                      expected_draw_count=None,
                                      require_physical_bounds=True,
                                      require_authoritative=False):
    """Validate a shared A09a exposure fixture for one case (A16a + A05).

    The shared ``shared-exposure-1`` identity/scenario contract is checked by
    ``ml_replay.validate_exposure_fixture`` and the physical regulation /
    overtime / quarter-profile bounds are checked through A05's
    ``ml_minutes.validate_minutes_exposure``.  C19b also consumes the C02
    evidence-kind classifier on the exposure fixture: an authoritative count
    path rejects fixture/diagnostic-marked exposure.  The exposure is never
    mutated.
    """
    if not isinstance(exposure, dict):
        raise ValueError("exposure must be a shared exposure fixture dict")
    if require_authoritative:
        exposure_markers = _c19b_collect_markers({"exposure": exposure})
        if exposure_markers:
            raise mr.ConsumerEvidenceError(
                "synthetic_real_evidence_conflict",
                "authoritative count prediction requires non-fixture exposure "
                f"evidence; markers={exposure_markers[:5]}")
    identity = _case_identity(case)
    base = mc.validate_exposure_for_case(
        case, exposure, expected_draw_count=expected_draw_count)
    report = dict(base)
    if require_physical_bounds:
        from . import ml_minutes as mm
        physical = mm.validate_minutes_exposure(
            exposure, expected_draw_count=expected_draw_count,
            expected_identity=identity)
        report.update({
            "physicalBoundsValid": bool(physical.get("physicalBoundsValid")),
            "regulationMaxMinutesObserved": physical.get(
                "regulationMaxMinutesObserved"),
            "overtimeMaxMinutesObserved": physical.get(
                "overtimeMaxMinutesObserved"),
            "maxTotalMinutesObserved": physical.get("maxTotalMinutesObserved"),
            "allTotalsAbove48HaveCompatibleOvertime": bool(
                physical.get("allTotalsAbove48HaveCompatibleOvertime")),
        })
        report["a05PhysicalBoundsValidated"] = True
    else:
        report["a05PhysicalBoundsValidated"] = False
    return exposure, report


def build_a09c_synthetic_exposure(case, *, draw_count=8, seed=None,
                                  role_minutes=None):
    """Build a deterministic A09a-compatible shared exposure fixture (synthetic only)."""
    n = int(draw_count)
    if n <= 0:
        raise ValueError("draw_count must be positive")
    if seed is None:
        seed = int(case.get("seed", 0))
    seed = int(seed)
    fixture = mr.build_deterministic_exposure_fixture(
        case, draw_count=n, seed=seed)
    fixture["fixtureVersion"] = "a09a-shared-exposure-synthetic-fixture-1"
    fixture["sourceFlags"] = [SYNTHETIC_EXPOSURE_SOURCE] * n
    fixture["fallbackFlags"] = [False] * n
    fixture["provenance"] = {
        "source": SYNTHETIC_EXPOSURE_SOURCE,
        "a09aCompatible": True,
        "syntheticOnly": True,
        "notRealEvidence": True,
        "note": ("synthetic A09a-compatible shared sampled minutes fixture; "
                 "never real exposure evidence"),
    }
    fixture["rng"] = {
        "algorithm": "numpy.random.Generator(PCG64)",
        "seed": seed,
        "stream": "a09a-shared-exposure-synthetic-fixture-1",
        "deterministic": True,
    }
    validate_shared_exposure_for_case(case, fixture, expected_draw_count=n)
    return fixture


# ---------------------------------------------------------------------------
# Opportunity evidence (strict origin-valid verified only)
_OPPORTUNITY_CONTAINER_NAMES = (
    "opportunityExposure", "opportunities", "opportunityExposures",
    "verifiedOpportunityExposure",
)
_OPPORTUNITY_AVAILABILITY_KEYS = (
    "opportunityAvailableFrom", "opportunityAvailableAt",
    "opportunityExposureAvailableAt", "opportunityKnownFrom",
)


def _opportunity_value_from_outcome(outcome, stat, *, cutoff=None,
                                    source_verifier=None):
    """Return a genuine source-bound opportunity denominator, or ``None``.

    C20: realized target-stat fields (``ast``/``oreb``/``dreb``/``stl``/
    ``blk``), legacy aliases and per-100 rate fields are never denominators.
    """
    result = od.inspect_opportunity_evidence(
        outcome, stat, cutoff=cutoff,
        strict_availability=cutoff not in (None, ""),
        source_verifier=source_verifier, allow_fixture=True,
        require_independent_source=False)
    if result.get("eligible"):
        return float(result["exposure"])
    return None


def _opportunity_availability_raw(outcome):
    for key in _OPPORTUNITY_AVAILABILITY_KEYS:
        value = outcome.get(key)
        if value not in (None, ""):
            return value
    for container_name in ("opportunityProvenance", "opportunityEvidence",
                           "verifiedOpportunityProvenance"):
        container = outcome.get(container_name)
        if isinstance(container, dict):
            for key in ("availableAt", "availableFrom", "knownFrom",
                        "opportunityAvailableFrom"):
                value = container.get(key)
                if value not in (None, ""):
                    return value
    verified = outcome.get("opportunityVerified")
    if isinstance(verified, dict):
        for key in ("availableAt", "availableFrom", "knownFrom"):
            value = verified.get(key)
            if value not in (None, ""):
                return value
    container = outcome.get("opportunityExposure")
    if isinstance(container, dict):
        provenance = container.get("provenance")
        if isinstance(provenance, dict):
            for key in ("availableAt", "availableFrom", "knownFrom"):
                value = provenance.get(key)
                if value not in (None, ""):
                    return value
    return None


def outcome_has_opportunity_evidence(outcome):
    return od.has_opportunity_evidence(outcome)


def extract_verified_opportunity_exposure(
        outcome, stat, *, cutoff=None, strict_availability=True,
        source_verifier=None, allow_fixture=True,
        require_independent_source=False, expected_identity=None,
        realized_event_count=None):
    """Return ``(exposure, reason)`` for structured source-bound opportunity rows.

    C20: requires a structured opportunity-evidence record with source id,
    revision, source/content digests, observed availability, canonical
    game/player/team/date identity, explicit game-count units and sanity/subset
    checks.  Never uses the realized target-stat field, legacy aliases or
    per-100 rate fields as a game-count denominator.  A genuine zero-opportunity
    / zero-event row returns ``(0.0, None)`` (informative zero); all unavailable
    or invalid rows return ``(None, reason)`` and callers retain per-minute
    fallback.
    """
    evidence = od.resolve_opportunity_stat_evidence(
        outcome, stat, claims=(), cutoff=cutoff,
        strict_availability=strict_availability,
        source_verifier=source_verifier,
        expected_identity=expected_identity,
        realized_event_count=realized_event_count,
        allow_fixture=allow_fixture,
        require_independent_source=require_independent_source)
    if evidence.get("eligible"):
        return float(evidence["exposure"]), None
    return None, evidence.get("reason")


# ---------------------------------------------------------------------------
# Outcome classification and training row selection
def classify_count_outcome(outcome, *, cutoff, scoring_weights,
                           require_authoritative=True,
                           include_provisional_diagnostic=False,
                           enforce_cutoff=True):
    """Classify one outcome record for count-head label eligibility.

    Returns a mapping with ``included``, ``reason``, ``authoritative``,
    ``diagnosticOnly``, ``minutes``, ``counts`` (length 6), ``line`` (complete
    canonical 16-count line), ``evidence`` (A17b summary) and evidence state.
    """
    result = {
        "included": False, "reason": None, "authoritative": False,
        "diagnosticOnly": True, "minutes": None, "counts": None,
        "line": None, "evidence": None, "evidenceState": None,
        "classification": None,
    }
    if not isinstance(outcome, dict):
        result["reason"] = "missing_outcome"
        return result
    if not mf.is_regular_season_game(outcome.get("gameId")):
        result["reason"] = "non_regular_season_outcome"
        return result
    classification = ge.ml_outcome_classification(outcome, scoring_weights)
    summary = ge.evidence_summary(classification)
    result["classification"] = classification
    result["evidence"] = summary
    result["evidenceState"] = {
        "resultState": classification.get("resultState"),
        "gradeAvailability": summary.get("gradeAvailability"),
        "gradeStatus": summary.get("gradeStatus"),
        "scoringEvidenceStatus": summary.get("scoringEvidenceStatus"),
        "authoritativeEligible": bool(summary.get("authoritativeEligible")),
        "provisionalSummaryEligible": bool(
            summary.get("provisionalSummaryEligible")),
        "scoringReason": summary.get("scoringReason"),
        "reasons": list(summary.get("reasons") or []),
        "evidenceFingerprint": summary.get("evidenceFingerprint"),
    }
    result_state = classification.get("resultState")
    if result_state == "verified_dnp":
        result["reason"] = "non_played_outcome"
        return result
    if result_state in ("unknown_incomplete", "corrupt_contradictory",
                        "missing_final"):
        result["reason"] = f"outcome_evidence_{result_state}"
        return result
    if result_state != "verified_played":
        result["reason"] = "outcome_not_verified_played"
        return result
    authoritative = ge.is_authoritative_played(classification)
    provisional = ge.is_provisional_played(classification)
    if authoritative:
        result["authoritative"] = True
        result["diagnosticOnly"] = False
    elif provisional:
        if not include_provisional_diagnostic:
            result["reason"] = "provisional_unverified_discipline"
            return result
        if require_authoritative:
            result["reason"] = "provisional_unverified_discipline"
            return result
        result["reason"] = None
        result["authoritative"] = False
        result["diagnosticOnly"] = True
    else:
        reason = (summary.get("scoringReason")
                  or summary.get("reason") or "unavailable_scoring_evidence")
        result["reason"] = f"outcome_evidence_{reason}"
        return result

    # Actual positive minutes are mandatory; zero-minute/DNP rows never train.
    if outcome.get("playedVerified") is not True:
        result["reason"] = "played_not_verified"
        return result
    if outcome.get("positiveMinutes") is False:
        result["reason"] = "zero_or_nonpositive_minutes"
        return result
    raw_minutes = outcome.get("minutes")
    try:
        minutes = sl.validate_minutes_value(
            raw_minutes, label="outcome minutes", allow_zero=False)
    except (TypeError, ValueError, sl.ScoringLineError):
        result["reason"] = ("zero_or_nonpositive_minutes"
                            if raw_minutes is not None else "missing_minutes")
        return result
    if minutes <= 0:
        result["reason"] = "zero_or_nonpositive_minutes"
        return result

    # Complete canonical A16a box line (points/rebounds/assists identities,
    # integer nonnegative counts, no aliases/minutes inside counts).
    try:
        line = mf.outcome_line_for_scoring(outcome)
    except sl.ScoringLineError as error:
        result["reason"] = f"invalid_box_{getattr(error, 'code', 'line')}"
        return result
    if line is None:
        result["reason"] = "incomplete_or_nonplayed_box_score"
        return result
    counts = np.asarray([float(line[stat]) for stat in STATS], dtype=float)
    if np.any(~np.isfinite(counts)) or np.any(counts < 0) or \
            np.any(np.abs(counts - np.rint(counts)) > 1e-9):
        result["reason"] = "invalid_count_values"
        return result

    # Revision availability: the selected training label must be known at the
    # fold cutoff (snapshot already enforces; re-assert defensively).
    if enforce_cutoff and cutoff not in (None, ""):
        cutoff_res = replay.resolve_cutoff(cutoff, label="count fit cutoff")
        allowed = cutoff_res["latestAllowedInputAvailability"]
        raw_known = outcome.get("revisionKnownFrom")
        if raw_known in (None, "") and not require_authoritative \
                and outcome.get("diagnosticOnly") is True:
            # D02: fixture-downgraded snapshots keep the recorded row
            # availability in revisionAvailableAt while withholding
            # recorded-observation authority.  Diagnostic-only synthetic
            # fixture fits may use that availability to enforce the fold
            # cutoff; blank/date-only rows and authoritative fits never take
            # this branch.
            labels = {str(item) for item in
                      (outcome.get("approximationLabels") or [])}
            provenance = outcome.get("revisionProvenance") or {}
            source_issues = [str(item) for item in
                             (provenance.get("sourceIssues") or [])]
            fixture_only_downgrade = bool(
                "C02_FIXTURE_SOURCE_DIAGNOSTIC_ONLY" in labels
                and not any(
                    label.startswith(("SOURCE_VALIDATION:",
                                      "SOURCE_BINDING_INVALID"))
                    or label in (
                        "LEGACY_BLANK_KNOWN_FROM_DATE_LEVEL_APPROXIMATION",
                        "DATE_ONLY_OUTCOME_REVISION_APPROXIMATION",
                        "DIAGNOSTIC_COHORT_ONLY")
                    for label in labels)
                and all(issue.startswith("fixture")
                        for issue in source_issues))
            if fixture_only_downgrade:
                raw_known = outcome.get("revisionAvailableAt")
        if raw_known in (None, ""):
            result["reason"] = "missing_revision_known_from_timestamp"
            return result
        if replay._is_date_only_cutoff(raw_known):
            result["reason"] = "date_only_revision_non_authoritative"
            return result
        try:
            known = replay.canonical_timestamp(
                raw_known, label="outcome revisionKnownFrom")
        except (TypeError, ValueError):
            result["reason"] = "invalid_revision_known_from_timestamp"
            return result
        if replay.parse_timestamp(known) > replay.parse_timestamp(allowed):
            result["reason"] = "later_revision_than_fit_cutoff"
            return result

    result.update({
        "included": True, "reason": None, "minutes": float(minutes),
        "counts": counts, "line": dict(line),
    })
    return result


def _case_inputs_before_cutoff(case, cutoff_value):
    cutoff_res = replay.resolve_cutoff(cutoff_value, label="input cutoff")
    boundary_dt = replay.parse_timestamp(cutoff_res["boundary"])
    prov = case.get("inputProvenance")
    if not isinstance(prov, dict) or not prov.get("inputs"):
        return False, "missing_input_provenance"
    for entry in prov.get("inputs") or ():
        raw = entry.get("availableAt")
        if raw in (None, ""):
            return False, "input_missing_availability"
        try:
            available = (replay.resolve_cutoff(
                raw, label="case input")["latestAllowedInputAvailability"]
                if replay._is_date_only_cutoff(raw)
                else replay.canonical_timestamp(raw, label="case input"))
        except (TypeError, ValueError):
            return False, "invalid_input_availability"
        if replay.parse_timestamp(available) >= boundary_dt:
            return False, "input_not_before_cutoff"
    max_avail = prov.get("maxInputAvailability")
    if max_avail not in (None, ""):
        try:
            max_iso = (replay.resolve_cutoff(
                max_avail, label="case max input")[
                    "latestAllowedInputAvailability"]
                if replay._is_date_only_cutoff(max_avail)
                else replay.canonical_timestamp(
                    max_avail, label="case max input"))
        except (TypeError, ValueError):
            return False, "invalid_max_input_availability"
        if replay.parse_timestamp(max_iso) >= boundary_dt:
            return False, "max_input_not_before_cutoff"
    return True, None


def _maybe_merge_provisional_diagnostic(snapshot, include_provisional,
                                        *, scoring_weights=None):
    if not include_provisional:
        return snapshot
    cohort = snapshot.get("provisionalScoringCohort") or {}
    prov_outcomes = cohort.get("outcomes") or {}
    if not prov_outcomes:
        return snapshot
    merged = dict(snapshot.get("outcomes") or {})
    merged.update(prov_outcomes)
    result = dict(snapshot)
    result["outcomes"] = merged
    result["outcomeIds"] = sorted(merged)
    result["trainingOutcomeIds"] = sorted(merged)
    result["provisionalDiagnosticIncludedInPrimary"] = True
    result["provisionalDiagnosticOutcomeIds"] = sorted(prov_outcomes)
    result["scoringWeights"] = copy.deepcopy(scoring_weights)
    return result


def resolve_training_label_snapshot(outcomes, *, cutoff, revision_store=None,
                                    scoring_weights=None,
                                    require_authoritative=True,
                                    include_provisional_diagnostic=False):
    """Resolve strictly earlier training labels as of ``cutoff`` (A01b/A17b)."""
    cutoff_res = replay.resolve_cutoff(cutoff, label="fold fit cutoff")
    start_day = str(mf.SPLIT_TRAINING[0])[:10]
    end_day = cutoff_res["latestIncludedDate"]
    if end_day < start_day:
        end_day = start_day
    if revision_store is not None:
        snapshot = mf.build_training_label_snapshot(
            store=revision_store, fit_cutoff=cutoff,
            date_range=(start_day, end_day),
            include_diagnostic_cohort=False,
            require_authoritative=require_authoritative,
            scoring_weights=scoring_weights)
        snapshot["snapshotSource"] = "appearance_revisions_as_of_fit_cutoff"
        snapshot["trainingDateBounds"] = {"from": start_day, "to": end_day}
        return _maybe_merge_provisional_diagnostic(
            snapshot, include_provisional_diagnostic,
            scoring_weights=scoring_weights)
    fallback = getattr(mr, "_fallback_training_label_snapshot", None)
    if callable(fallback):
        snapshot = fallback(
            _outcome_map(outcomes), fit_cutoff=cutoff,
            training_start=start_day, training_end=end_day,
            require_authoritative=require_authoritative,
            scoring_weights=scoring_weights)
        snapshot["snapshotSource"] = (
            "outcomes_revisionKnownFrom_fallback_no_revision_store")
        snapshot["trainingDateBounds"] = {"from": start_day, "to": end_day}
        return _maybe_merge_provisional_diagnostic(
            snapshot, include_provisional_diagnostic,
            scoring_weights=scoring_weights)
    raise CountOOFBlockerError(
        "no revision store or outcome revision fallback available",
        code="missing_training_label_snapshot_source",
        details={"cutoff": cutoff_res["value"]})


def _select_training_rows(cases, outcomes, snapshot, *, cutoff,
                          feature_columns, scoring_weights,
                          require_authoritative=True,
                          require_input_provenance=True,
                          include_provisional_diagnostic=False,
                          opportunity_min_rows=DEFAULT_OPPORTUNITY_MIN_ROWS,
                          opportunity_evidence=None,
                          validation_mode="production",
                          source_verifier=None,
                          diagnostic_fixture=False,
                          evidence_disposition=None,
                          opportunity_source_verifier=None,
                          synthetic_only=False):
    """Select strictly earlier played rows with canonical case authority.

    C19b consumes the shared canonical case classifier
    (``ml_replay._classify_case_input``: C01 source/feature row + identity
    validation and B03b/C01 origin-universe classification), C24 source scope
    and C02 evidence-kind markers.  Real authoritative selection rejects any
    case/outcome with fixture/diagnostic markers and any case that is not
    authoritative under both input provenance and origin-universe authority.
    Explicit diagnostic/fixture selection (``diagnostic_fixture=True`` or
    ``require_authoritative=False``) may include non-authoritative rows but
    reports them as diagnostic-only with no authoritative claims.
    """
    if validation_mode not in EVIDENCE_VALIDATION_MODES:
        raise ValueError(
            f"unsupported evidence validation mode {validation_mode!r}; "
            f"expected one of {list(EVIDENCE_VALIDATION_MODES)}")
    cutoff_res = replay.resolve_cutoff(cutoff, label="fold fit cutoff")
    cutoff_value = cutoff_res["value"]
    cutoff_boundary_dt = replay.parse_timestamp(cutoff_res["boundary"])
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    snapshot_cutoff_raw = snapshot.get("fitInformationCutoff")
    if snapshot_cutoff_raw not in (None, ""):
        try:
            snapshot_cutoff = replay.resolve_cutoff(
                snapshot_cutoff_raw, label="training label snapshot cutoff")
        except (TypeError, ValueError) as error:
            raise CountOOFBlockerError(
                f"training label snapshot cutoff is invalid: {error}",
                code="training_label_snapshot_cutoff_invalid",
                details={"cutoff": cutoff_value,
                         "snapshotCutoff": snapshot_cutoff_raw}) from error
        if snapshot_cutoff["value"] != cutoff_value:
            raise CountOOFBlockerError(
                "training label snapshot cutoff disagrees with actual fold "
                "fit cutoff",
                code="training_label_snapshot_cutoff_mismatch",
                details={"cutoff": cutoff_value,
                         "snapshotCutoff": snapshot_cutoff["value"]})
    strict_authority = bool(require_authoritative) and not bool(diagnostic_fixture)
    snapshot_authoritative = snapshot.get("authoritative")
    snapshot_explicitly_non_authoritative = (
        snapshot_authoritative is False
        or snapshot.get("diagnosticOnly") is True
        or snapshot.get("structuralValidationOnly") is True
        or str(snapshot.get("evidenceKind") or "").casefold() in (
            "synthetic_fixture", "contract_fixture", "diagnostic_fixture"))
    cases_by_outcome = defaultdict(list)
    case_exclusion_reasons = Counter()
    case_scope_reasons = Counter()
    seen_case_ids = set()
    duplicate_case_count = 0
    for case in cases:
        if not isinstance(case, dict):
            case_exclusion_reasons["invalid_case_record"] += 1
            continue
        oid = case.get("outcomeId")
        if oid in (None, ""):
            case_exclusion_reasons["missing_outcome_id"] += 1
            continue
        case_id = case.get("caseId")
        if case_id not in (None, "") and str(case_id) in seen_case_ids:
            duplicate_case_count += 1
            case_exclusion_reasons["duplicate_case_id"] += 1
            continue
        if case_id not in (None, ""):
            seen_case_ids.add(str(case_id))
        cases_by_outcome[str(oid)].append(case)
    snapshot_outcomes = snapshot.get("outcomes") or {}
    passed_outcomes = _outcome_map(outcomes)
    supplied_opportunity = _outcome_map(opportunity_evidence) \
        if opportunity_evidence is not None else {}
    outcome_exclusion_reasons = Counter()
    rows = []
    included_cases = []
    included_outcome_ids = []
    fixture_markers_seen = set()
    opportunity_summary = {
        "contractVersion": od.CONTRACT_VERSION,
        "definitionVersion": od.DENOMINATOR_DEFINITION_VERSION,
        "denominatorContracts": od.denominator_contracts_summary(),
        "rowCountSeen": 0,
        "rowsWithAnyOpportunityEvidence": 0,
        "eligibleRowsByStat": {stat: 0 for stat in STATS},
        "verifiedRowsByStat": {stat: 0 for stat in STATS},
        "informativeZeroRowsByStat": {stat: 0 for stat in STATS},
        "rejectedReasonsByStat": {stat: {} for stat in STATS},
        "unverifiedReasonsByStat": {stat: {} for stat in STATS},
        "evidenceKinds": {},
        "evidenceSources": {},
        "tableAvailable": False,
        "verifiedAvailable": False,
        "authoritativeOpportunitySourceAvailableInRepository": (
            od.AUTHORITATIVE_OPPORTUNITY_SOURCE_AVAILABLE),
        "perMinuteFallbackRetained": True,
        "source": "outcome_opportunity_exposure_as_of_fit_cutoff",
        "ledgerVersion": od.LEDGER_VERSION,
    }
    opportunity_ledger_entries = []
    allow_fixture_opportunity = not (
        require_authoritative and not synthetic_only)
    provisional_summary = snapshot.get("provisionalScoringCohort") or {}
    diagnostic_summary = snapshot.get("diagnosticCohort") or {}
    included_authoritative_outcomes = 0
    included_diagnostic_outcomes = 0
    for outcome_id in sorted(snapshot_outcomes):
        outcome = snapshot_outcomes[outcome_id]
        raw_outcome = passed_outcomes.get(str(outcome_id))
        opportunity_summary["rowCountSeen"] += 1
        # Opportunity evidence is a separate origin-validated evidence seam.
        # Snapshot, explicitly supplied and passed outcome claims are all
        # inspected; disagreeing available revisions are rejected rather than
        # silently preferring one seam, while a late-observed correction is
        # ignored only when an earlier matching revision is available.
        opportunity_claims = []
        opportunity_sources = []
        if outcome_has_opportunity_evidence(outcome):
            opportunity_sources.append("as_of_cutoff_snapshot_outcome")
        if outcome_id in supplied_opportunity and \
                outcome_has_opportunity_evidence(supplied_opportunity[outcome_id]):
            opportunity_claims.append((
                "supplied_opportunity_evidence_at_cutoff",
                supplied_opportunity[outcome_id]))
            opportunity_sources.append(
                "supplied_opportunity_evidence_at_cutoff")
        if outcome_id in passed_outcomes and \
                passed_outcomes[outcome_id] is not outcome and \
                outcome_has_opportunity_evidence(passed_outcomes[outcome_id]):
            opportunity_claims.append((
                "passed_outcome_opportunity_evidence_at_cutoff",
                passed_outcomes[outcome_id]))
            opportunity_sources.append(
                "passed_outcome_opportunity_evidence_at_cutoff")
        if opportunity_sources:
            opportunity_summary["rowsWithAnyOpportunityEvidence"] += 1
            for opportunity_source in opportunity_sources:
                opportunity_summary["evidenceSources"][opportunity_source] = (
                    opportunity_summary["evidenceSources"].get(
                        opportunity_source, 0) + 1)

        # First classify every candidate case for this outcome so case-level
        # exclusion reasons are recorded independently of outcome/label
        # rejection (including fixture-marked synthetic fixture outcomes).
        candidate_cases = cases_by_outcome.get(str(outcome_id)) or []
        outcome_day = str(
            (raw_outcome or outcome).get("targetDate", ""))[:10]
        eligible_cases = []
        case_fixture_marked_ids = set()
        for case in candidate_cases:
            case_markers = _c19b_case_evidence_markers(case)
            if case_markers:
                fixture_markers_seen.update(case_markers)
            if str(case.get("targetDate", ""))[:10] != outcome_day:
                case_exclusion_reasons["case_target_date_mismatch"] += 1
                continue
            ok, reason = _canonical_case_valid(case)
            if not ok:
                case_exclusion_reasons[reason] += 1
                continue
            try:
                origin_iso = replay.canonical_origin(case.get("origin"))
            except (TypeError, ValueError):
                case_exclusion_reasons["invalid_origin"] += 1
                continue
            if replay.parse_timestamp(origin_iso) >= cutoff_boundary_dt:
                case_exclusion_reasons["origin_not_before_fit_cutoff"] += 1
                continue
            try:
                mf.validate_feature_case(case)
            except (TypeError, ValueError):
                case_exclusion_reasons["invalid_or_stale_feature_case"] += 1
                continue
            ok_row_hash, _feature_digest, row_hash_reason = \
                _c19b_validate_feature_row_hash(case)
            if not ok_row_hash:
                case_exclusion_reasons[row_hash_reason or
                                       "case_feature_row_hash_mismatch"] += 1
                continue
            # Exact outcome record identity must match the canonical case.
            if isinstance(outcome, dict):
                identity_mismatch = False
                if outcome.get("outcomeId") not in (None, "") and \
                        str(outcome.get("outcomeId")) != str(outcome_id):
                    identity_mismatch = True
                for field in ("gameId", "playerId"):
                    o_value = outcome.get(field)
                    c_value = case.get(field)
                    if o_value not in (None, "") and c_value not in (None, "") \
                            and str(o_value) != str(c_value):
                        identity_mismatch = True
                o_day = str(outcome.get("targetDate", ""))[:10]
                c_day = str(case.get("targetDate", ""))[:10]
                if o_day and c_day and o_day != c_day:
                    identity_mismatch = True
                if identity_mismatch:
                    case_exclusion_reasons[
                        "case_outcome_identity_mismatch"] += 1
                    continue
            universe_invalid, universe_status, universe_check = \
                _c19b_universe_validation(case, origin_iso)
            if universe_invalid:
                case_exclusion_reasons["case_universe_invalid"] += 1
                continue
            scope_issues = _c19b_scope_issues(
                case, scoring_weights=scoring_weights)
            hard_scope = [
                item for item in scope_issues
                if item != "non_authoritative_scoring_scope"]
            for item in scope_issues:
                case_scope_reasons[item] += 1
            if hard_scope:
                case_exclusion_reasons[hard_scope[0]] += 1
                continue
            case_diagnostic = bool(scope_issues)
            feature_row = mc.case_feature_row(case, feature_columns)
            if feature_row is None or np.all(~np.isfinite(feature_row)):
                case_exclusion_reasons["missing_or_empty_features"] += 1
                continue
            prov = case.get("inputProvenance")
            validation = None
            try:
                classifier = mr._classify_case_input(
                    case, origin=origin_iso,
                    allow_diagnostic=not strict_authority,
                    require_authoritative=strict_authority)
            except (TypeError, ValueError):
                case_exclusion_reasons["invalid_input_provenance"] += 1
                continue
            category = classifier.get("category")
            input_validation = classifier.get("inputValidation") or {}
            missing_required = list(
                input_validation.get("missingRequiredSources")
                or classifier.get("inputReasons") or [])
            if category == "input_leakage":
                case_exclusion_reasons["input_provenance_leakage"] += 1
                continue
            if category == "missing_input_provenance":
                if require_input_provenance or strict_authority:
                    case_exclusion_reasons["missing_input_provenance"] += 1
                    continue
                validation = None
            elif category == "input_provenance_invalid":
                if missing_required and strict_authority:
                    case_exclusion_reasons["missing_required_input_sources"] += 1
                else:
                    case_exclusion_reasons["invalid_input_provenance"] += 1
                continue
            elif category == "synthetic_real_evidence_conflict":
                if strict_authority and case_markers:
                    case_exclusion_reasons["synthetic_real_evidence_conflict"] += 1
                else:
                    case_exclusion_reasons["invalid_input_provenance"] += 1
                continue
            elif category == "unverified_real_evidence":
                case_exclusion_reasons["non_authoritative_input"] += 1
                continue
            elif category == "case_universe_invalid":
                case_exclusion_reasons["case_universe_invalid"] += 1
                continue
            elif category == "case_identity_invalid":
                reasons = list(classifier.get("identityReasons") or [])
                case_exclusion_reasons[
                    reasons[0] if reasons else "case_identity_invalid"] += 1
                continue
            elif category == "feature_row_invalid":
                reasons = list(classifier.get("featureRowReasons") or [])
                case_exclusion_reasons[
                    reasons[0] if reasons else "case_feature_row_hash_mismatch"] += 1
                continue
            elif category == "case_scope_invalid":
                reasons = list(classifier.get("scopeReasons") or [])
                case_exclusion_reasons[
                    reasons[0] if reasons else "case_scope_invalid"] += 1
                continue
            elif category == "case_membership_invalid":
                reasons = list(classifier.get("membershipReasons") or [])
                case_exclusion_reasons[
                    reasons[0] if reasons else "case_membership_invalid"] += 1
                continue
            elif category == "diagnostic_non_authoritative":
                if strict_authority:
                    if missing_required:
                        case_exclusion_reasons[
                            "missing_required_input_sources"] += 1
                    elif not classifier.get("inputEligibleAuthoritative"):
                        case_exclusion_reasons["non_authoritative_input"] += 1
                    else:
                        case_exclusion_reasons["case_universe_ineligible"] += 1
                    continue
                case_diagnostic = True
                validation = input_validation
            elif category != "authoritative":
                case_exclusion_reasons["invalid_input_provenance"] += 1
                continue
            else:
                validation = input_validation
            if validation is not None:
                if validation.get("leakage") or not validation.get(
                        "inputCutoffValid", True):
                    case_exclusion_reasons["input_provenance_leakage"] += 1
                    continue
                if strict_authority and not validation.get("authoritative"):
                    if validation.get("missingRequiredSources"):
                        case_exclusion_reasons[
                            "missing_required_input_sources"] += 1
                    else:
                        case_exclusion_reasons["non_authoritative_input"] += 1
                    continue
                if not validation.get("eligible", True):
                    case_exclusion_reasons["input_provenance_ineligible"] += 1
                    continue
            ok_inputs, input_reason = _case_inputs_before_cutoff(
                case, cutoff_value)
            if not ok_inputs:
                case_exclusion_reasons[input_reason] += 1
                continue
            if strict_authority and case_markers:
                case_exclusion_reasons["synthetic_real_evidence_conflict"] += 1
                continue
            if case_diagnostic or case_markers:
                case_fixture_marked_ids.add(str(case.get("caseId")))
            eligible_cases.append(case)
        if not eligible_cases:
            outcome_exclusion_reasons["no_eligible_cases_for_outcome"] += 1
            continue

        snapshot_outcome_markers = _c19b_collect_markers(
            {"outcome": outcome})
        raw_outcome_markers = []
        if isinstance(raw_outcome, dict):
            raw_outcome_markers = _c19b_collect_markers(
                {"outcome": raw_outcome})
        outcome_markers = sorted(set(
            str(item) for item in
            list(snapshot_outcome_markers) + list(raw_outcome_markers)))
        if outcome_markers:
            fixture_markers_seen.update(outcome_markers)

        if snapshot_explicitly_non_authoritative and strict_authority:
            outcome_exclusion_reasons[
                "non_authoritative_training_label_snapshot"] += 1
            continue
        classification = classify_count_outcome(
            outcome, cutoff=cutoff_value, scoring_weights=scoring_weights,
            require_authoritative=strict_authority,
            include_provisional_diagnostic=include_provisional_diagnostic)
        if not classification["included"]:
            outcome_exclusion_reasons[classification["reason"]] += 1
            continue
        if strict_authority and not classification["authoritative"]:
            outcome_exclusion_reasons["non_authoritative_outcome"] += 1
            continue
        if strict_authority and outcome_markers:
            outcome_exclusion_reasons["synthetic_real_evidence_conflict"] += 1
            continue
        eligible_cases.sort(key=lambda c: (
            str(c.get("origin")), str(c.get("caseId"))))
        weight = 1.0 / float(len(eligible_cases))
        opportunity = {}
        opportunity_reasons = {}
        opportunity_evidence_info = {}
        for stat in STATS:
            realized = None
            if stat in STATS:
                index = STATS.index(stat)
                stat_count = classification["counts"][index]
                if np.isfinite(stat_count) and stat_count >= 0:
                    realized = int(round(float(stat_count)))
            if not opportunity_sources:
                reason = ("opportunity_table_empty" if not
                          opportunity_summary["rowsWithAnyOpportunityEvidence"]
                          else "opportunity_evidence_missing_for_row")
                value = None
                evidence = None
            elif not (mc.OPPORTUNITY_SPECS.get(stat) or {}).get("key"):
                value, reason = None, \
                    "no_verified_opportunity_denominator_defined"
                evidence = None
            else:
                evidence = od.resolve_opportunity_stat_evidence(
                    outcome, stat, claims=opportunity_claims,
                    cutoff=cutoff_value, strict_availability=True,
                    source_verifier=opportunity_source_verifier,
                    realized_event_count=realized,
                    allow_fixture=allow_fixture_opportunity,
                    require_independent_source=True)
                value = (float(evidence["exposure"])
                         if evidence.get("eligible") else None)
                reason = None if value is not None else evidence.get("reason")
            if value is not None:
                opportunity[stat] = float(value)
                opportunity_summary["eligibleRowsByStat"][stat] += 1
                if not evidence.get("informativeZero"):
                    opportunity_summary["verifiedRowsByStat"][stat] += 1
                else:
                    opportunity_summary["informativeZeroRowsByStat"][stat] += 1
                kind = str(evidence.get("evidenceKind"))
                opportunity_summary["evidenceKinds"][kind] = (
                    opportunity_summary["evidenceKinds"].get(kind, 0) + 1)
                opportunity_evidence_info[stat] = {
                    "evidenceKind": kind,
                    "denominator": evidence.get("denominator"),
                    "consumedField": (evidence.get("record") or {}).get(
                        "consumedField"),
                    "value": float(value),
                    "unit": evidence.get("unit"),
                    "scope": evidence.get("scope"),
                    "informativeZero": bool(evidence.get("informativeZero")),
                    "sourceId": (evidence.get("record") or {}).get("sourceId"),
                    "sourceRevisionId": (evidence.get("record") or {}).get(
                        "sourceRevisionId"),
                    "sourceRecordSha256": (evidence.get("record") or {}).get(
                        "sourceRecordSha256"),
                    "contentSha256": (evidence.get("record") or {}).get(
                        "contentSha256"),
                    "observedAt": evidence.get("observedAt"),
                    "claimSource": evidence.get("claimSource"),
                    "lateClaimsIgnored": int(
                        evidence.get("lateClaimsIgnored") or 0),
                    "sourceVerified": bool(evidence.get("sourceVerified")),
                    "authoritativeSourceVerified": bool(
                        evidence.get("authoritativeSourceVerified")),
                    "opportunityAuthority": bool(
                        evidence.get("opportunityAuthority")),
                }
                opportunity_ledger_entries.append(od.ledger_entry(
                    evidence, outcome_id=str(outcome_id), outcome=outcome,
                    cutoff=cutoff_value))
            elif reason is not None:
                opportunity_reasons[stat] = reason
                if reason == "verified_opportunity_not_marked_true":
                    opportunity_summary["unverifiedReasonsByStat"][stat][
                        reason] = opportunity_summary[
                            "unverifiedReasonsByStat"][stat].get(reason, 0) + 1
                elif reason not in (
                        "no_verified_opportunity_denominator_defined",):
                    opportunity_summary["rejectedReasonsByStat"][stat][
                        reason] = opportunity_summary[
                            "rejectedReasonsByStat"][stat].get(reason, 0) + 1
        row_fixture_marked = bool(outcome_markers) or bool(
            case_fixture_marked_ids)
        out_authoritative = False
        for case in eligible_cases:
            case_id = str(case.get("caseId"))
            case_diag = case_id in case_fixture_marked_ids
            row_authoritative = bool(
                classification["authoritative"] and strict_authority
                and not row_fixture_marked and not case_diag
                and not snapshot_explicitly_non_authoritative)
            included_cases.append(case)
            included_outcome_ids.append(str(outcome_id))
            role = mc.role_group(case)
            rows.append({
                "case": case, "outcome": outcome, "outcomeId": str(outcome_id),
                "targetDate": outcome_day,
                "minutes": float(classification["minutes"]),
                "counts": classification["counts"].copy(),
                "line": dict(classification["line"]),
                "caseWeight": float(weight),
                "role": role,
                "group": mc.dispersion_group(case),
                "opportunity": dict(opportunity),
                "opportunityReasons": dict(opportunity_reasons),
                "authoritative": row_authoritative,
                "diagnosticOnly": not row_authoritative,
                "evidenceKind": (
                    "real_authoritative" if row_authoritative else
                    ("synthetic_fixture" if row_fixture_marked
                     else "diagnostic_non_authoritative")),
                "caseAuthority": (
                    "authoritative" if classifier.get("category") ==
                    "authoritative" and not case_diag
                    else str(classifier.get("category"))),
                "selectionContractVersion": C19B_SELECTION_CONTRACT_VERSION,
                "opportunityEvidenceInfo": copy.deepcopy(
                    opportunity_evidence_info),
                "evidence": copy.deepcopy(classification["evidenceState"]),
            })
            if row_authoritative:
                out_authoritative = True
        if out_authoritative:
            included_authoritative_outcomes += 1
        else:
            included_diagnostic_outcomes += 1
    used_outcome_ids = sorted(set(included_outcome_ids))
    if used_outcome_ids:
        weights_by_outcome = defaultdict(float)
        for row in rows:
            weights_by_outcome[row["outcomeId"]] += row["caseWeight"]
    else:
        weights_by_outcome = {}
    opportunity_summary["tableAvailable"] = bool(
        opportunity_summary["rowsWithAnyOpportunityEvidence"] > 0)
    opportunity_summary["verifiedAvailable"] = bool(any(
        value > 0 for value in opportunity_summary["verifiedRowsByStat"].values()))
    consumed_ledger = od.build_opportunity_consumed_ledger(
        opportunity_ledger_entries, fit_cutoff=cutoff_value,
        rejection_reasons=opportunity_summary["rejectedReasonsByStat"])
    opportunity_summary["fitCutoff"] = cutoff_value
    opportunity_summary["ledgerSha256"] = consumed_ledger["ledgerSha256"]
    opportunity_summary["entriesSha256"] = consumed_ledger["entriesSha256"]
    opportunity_summary["consumedRowsByStat"] = {
        stat: (consumed_ledger["byStat"].get(stat) or {}).get(
            "consumedRows", 0) for stat in STATS}
    opportunity_summary["authoritativeRowsByStat"] = {
        stat: (consumed_ledger["byStat"].get(stat) or {}).get(
            "authoritativeRows", 0) for stat in STATS}
    opportunity_summary["fixtureRowsByStat"] = {
        stat: (consumed_ledger["byStat"].get(stat) or {}).get(
            "fixtureRows", 0) for stat in STATS}
    any_authoritative = any(
        value > 0 for value in
        opportunity_summary["authoritativeRowsByStat"].values())
    any_fixture = any(
        value > 0 for value in opportunity_summary["fixtureRowsByStat"].values())
    if consumed_ledger["entryCount"] and not any_authoritative and any_fixture:
        opportunity_summary["evidenceKind"] = "synthetic_fixture"
    elif consumed_ledger["entryCount"] and any_authoritative and any_fixture:
        opportunity_summary["evidenceKind"] = "mixed_fixture_and_verified"
    elif consumed_ledger["entryCount"] and any_authoritative:
        opportunity_summary["evidenceKind"] = "verified_real"
    elif any(
            opportunity_summary["rejectedReasonsByStat"][stat].get(
                "opportunity_source_unverified", 0)
            for stat in STATS):
        opportunity_summary["evidenceKind"] = "unverified_real_claim"
    else:
        opportunity_summary["evidenceKind"] = "unspecified"
    opportunity_summary["opportunityAuthority"] = bool(
        any_authoritative and not any_fixture)
    opportunity_summary["notRealEvidence"] = bool(
        any_fixture and not any_authoritative)
    opportunity_summary["ledgerBinding"] = od.ledger_binding_summary(
        consumed_ledger)
    # Explicit empty-table / rejection reason at dataset level.
    if not opportunity_summary["tableAvailable"]:
        opportunity_summary["reason"] = "opportunity_table_empty"
        opportunity_summary["perMinuteFallbackReason"] = (
            "opportunity_table_empty_per_minute_fallback")
    elif not opportunity_summary["verifiedAvailable"]:
        all_reasons = Counter()
        for stat_reasons in opportunity_summary[
                "rejectedReasonsByStat"].values():
            all_reasons.update(stat_reasons)
        if all_reasons.get("opportunity_source_unverified"):
            opportunity_summary["reason"] = (
                "opportunity_source_unverified_no_authoritative_source")
            opportunity_summary["perMinuteFallbackReason"] = (
                "opportunity_source_unverified_per_minute_fallback")
        elif all_reasons.get(
                "opportunity_fixture_marker_in_authoritative_fit"):
            opportunity_summary["reason"] = (
                "opportunity_fixture_evidence_not_authoritative")
            opportunity_summary["perMinuteFallbackReason"] = (
                "opportunity_fixture_evidence_not_authoritative_per_minute_"
                "fallback")
        elif any(
                opportunity_summary["informativeZeroRowsByStat"][stat] > 0
                for stat in STATS):
            opportunity_summary["reason"] = (
                "opportunity_informative_zero_no_positive_exposure_rows")
            opportunity_summary["perMinuteFallbackReason"] = (
                "informative_zero_opportunity_rows_per_minute_fallback")
        else:
            opportunity_summary["reason"] = (
                "opportunity_evidence_present_but_no_origin_valid_verified_rows")
            opportunity_summary["perMinuteFallbackReason"] = (
                "no_origin_valid_verified_opportunity_rows_per_minute_fallback")
    else:
        opportunity_summary["reason"] = None
    used_dates = sorted({row["targetDate"] for row in rows})
    snapshot_ids = sorted(snapshot.get("trainingOutcomeIds") or
                          snapshot.get("outcomeIds") or [])
    included_case_ids = sorted(str(case["caseId"]) for case in included_cases)
    included_authoritative_case_count = sum(
        1 for row in rows if row.get("authoritative"))
    summary = {
        "selectionContractVersion": C19B_SELECTION_CONTRACT_VERSION,
        "cutoff": cutoff_value,
        "cutoffBoundary": cutoff_res["boundary"],
        "candidateSnapshotOutcomeCount": len(snapshot_outcomes),
        "snapshotTrainingOutcomeCount": len(snapshot_ids),
        "includedOutcomeCount": len(used_outcome_ids),
        "includedCaseCount": len(rows),
        "includedAuthoritativeCaseCount": included_authoritative_case_count,
        "includedDiagnosticCaseCount": len(rows) - included_authoritative_case_count,
        "includedAuthoritativeOutcomeCount": included_authoritative_outcomes,
        "includedDiagnosticOutcomeCount": included_diagnostic_outcomes,
        "includedOutcomeIds": used_outcome_ids,
        "includedOutcomeIdsSha256": canonical_sha256(used_outcome_ids),
        "includedCaseIds": included_case_ids,
        "includedCaseIdsSha256": canonical_sha256(included_case_ids),
        "outcomeExclusionReasons": dict(outcome_exclusion_reasons),
        "caseExclusionReasons": dict(case_exclusion_reasons),
        "caseScopeReasons": dict(case_scope_reasons),
        "duplicateCaseCount": duplicate_case_count,
        "dateRange": {
            "from": used_dates[0] if used_dates else None,
            "to": used_dates[-1] if used_dates else None,
        },
        "outcomeWeightRule": (
            "recomputed 1/eligible_origins_per_outcome; each included "
            "outcome weight sum equals 1"),
        "outcomeWeightSums": {
            oid: round(weights_by_outcome.get(oid, 0.0), 12)
            for oid in used_outcome_ids},
        "allOutcomeWeightSumsOne": bool(
            used_outcome_ids and all(
                abs(weights_by_outcome.get(oid, 0.0) - 1.0) <= 1e-9
                for oid in used_outcome_ids)),
        "provisionalDisciplineExcludedCount": int(
            (snapshot.get("counts") or {}).get(
                "provisionalUnverifiedDisciplineExcluded", 0)),
        "provisionalSummaryOnlyOutcomeIds": list(
            provisional_summary.get("outcomeIds") or []),
        "provisionalSummaryOnlyOutcomeIdsSha256": canonical_sha256(
            sorted(provisional_summary.get("outcomeIds") or [])),
        "diagnosticCohortOutcomeIds": list(
            diagnostic_summary.get("outcomeIds") or []),
        "diagnosticCohortExcludedFromPrimary": True,
        "authoritativeSelection": bool(strict_authority),
        "diagnosticFixtureMode": bool(not strict_authority),
        "snapshotAuthoritative": bool(snapshot_authoritative is True),
        "snapshotExplicitlyNonAuthoritative": bool(
            snapshot_explicitly_non_authoritative),
        "fixtureMarkers": sorted(fixture_markers_seen),
        "evidenceDisposition": copy.deepcopy(evidence_disposition),
        "opportunity": copy.deepcopy(opportunity_summary),
        "opportunityConsumedLedger": copy.deepcopy(consumed_ledger),
        "snapshot": {
            "snapshotSha256": snapshot.get("snapshotSha256"),
            "fitInformationCutoff": snapshot.get("fitInformationCutoff"),
            "fitInformationCutoffBoundary": snapshot.get(
                "fitInformationCutoffBoundary"),
            "maxInputAvailability": snapshot.get("maxInputAvailability"),
            "maxInputAvailabilityEvidenceQuality": snapshot.get(
                "maxInputAvailabilityEvidenceQuality"),
            "authoritative": bool(snapshot.get("authoritative")),
            "diagnosticOnly": bool(snapshot.get("diagnosticOnly")),
            "snapshotSource": snapshot.get("snapshotSource"),
            "trainingDateBounds": snapshot.get("trainingDateBounds"),
            "counts": copy.deepcopy(snapshot.get("counts") or {}),
        },
        "requireAuthoritative": bool(require_authoritative),
        "requireInputProvenance": bool(require_input_provenance),
        "includeProvisionalDiagnostic": bool(
            include_provisional_diagnostic),
    }
    return rows, included_cases, summary


# ---------------------------------------------------------------------------
# Fold plan / cutoff calculation (aligned with A01b)
def fold_static_fit_cutoff(cases, fold_spec):
    """Compute the corrected fold fit cutoff aligned with A01b ``_group_block``."""
    if not isinstance(fold_spec, dict):
        raise ValueError("fold_spec must be a mapping")
    for required in ("validationStart", "validationEnd", "trainEnd"):
        if not fold_spec.get(required):
            raise ValueError(f"fold spec missing {required}")
    validation_start = str(fold_spec["validationStart"])[:10]
    validation_end = str(fold_spec["validationEnd"])[:10]
    train_end = str(fold_spec["trainEnd"])[:10]
    validation_cases = [
        case for case in cases
        if validation_start <= str(case.get("targetDate", ""))[:10] <= validation_end]
    if validation_cases:
        earliest_origin = min(
            (replay.canonical_origin(case.get("origin"))
             for case in validation_cases),
            key=lambda value: replay.parse_timestamp(value))
    else:
        fallback_day = date.fromisoformat(validation_start) - timedelta(days=7)
        earliest_origin = fallback_day.isoformat() + "T12:00:00+00:00"
    natural = (replay.parse_timestamp(earliest_origin)
               - timedelta(microseconds=1))
    train_end_day = date.fromisoformat(train_end)
    fold_limit = (datetime.combine(train_end_day + timedelta(days=1),
                                   datetime.min.time(), tzinfo=timezone.utc)
                  - timedelta(microseconds=1))
    cutoff = min(natural, fold_limit).isoformat()
    cutoff_res = replay.resolve_cutoff(cutoff, label="fold static fit cutoff")
    replay.validate_information_cutoff(
        cutoff_res["value"], origin=earliest_origin,
        label="fold static fit cutoff", context="A09c fold plan")
    return {
        "fold": fold_spec.get("fold"),
        "trainEnd": train_end,
        "validationStart": validation_start,
        "validationEnd": validation_end,
        "earliestValidationOrigin": earliest_origin,
        "staticFitCutoff": cutoff_res["value"],
        "staticFitCutoffBoundary": cutoff_res["boundary"],
        "staticFitCutoffSemantics": cutoff_res["semantics"],
        "staticFitCutoffLatestIncludedDate": cutoff_res["latestIncludedDate"],
        "naturalCutoff": natural.isoformat(),
        "foldTrainEndLimit": fold_limit.isoformat(),
        "validationCaseCount": len(validation_cases),
    }


def build_fold_plan(cases, outcomes, *, revision_store=None, folds=None,
                    scoring_weights=None, require_authoritative=True,
                    execution_timestamp=None, model_version=None,
                    calibration_version=None,
                    preprocessing_version=None,
                    include_membership_entries=False):
    """Build corrected fold plan using A01b's split manifest builder."""
    scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    # Shallow-copy so A01b's manifest builder may attach membership fields
    # without mutating caller data.
    cases_copy = [dict(case) for case in cases]
    outcomes_copy = _outcome_map(outcomes)
    manifest = mr.build_corrected_split_manifest(
        cases_copy, outcomes_copy, folds=folds, store=revision_store,
        scoring_weights=scoring_weights,
        model_version=model_version or CANDIDATE_VERSION,
        calibration_version=calibration_version or DISPERSION_PROTOCOL_VERSION,
        preprocessing_version=preprocessing_version or DEFAULT_PREPROCESSING_VERSION,
        execution_timestamp=execution_timestamp,
        include_outcome_ids=False,
        include_membership_entries=include_membership_entries,
        require_authoritative=require_authoritative,
        include_diagnostic_cohort=False)
    fold_blocks = []
    for block in manifest.get("rollingFolds") or []:
        fold_blocks.append({
            "fold": block.get("fold"),
            "trainEnd": block.get("trainEnd") or block.get(
                "historicalTrainEnd"),
            "validationStart": block.get("validationStart") or block.get(
                "validationStartHistoricalReference"),
            "validationEnd": block.get("validationEnd") or block.get(
                "validationEndHistoricalReference"),
            "staticFitCutoff": block.get("staticFitCutoff"),
            "staticFitCutoffBoundary": block.get("staticFitCutoffBoundary"),
            "staticFitCutoffSemantics": block.get("staticFitCutoffSemantics"),
            "staticFitCutoffLatestIncludedDate": block.get(
                "staticFitCutoffLatestIncludedDate"),
            "earliestValidationOrigin": block.get("earliestValidationOrigin"),
            "fitCutoffStrictlyBeforeEarliestValidationOrigin": bool(
                block.get("fitCutoffStrictlyBeforeEarliestValidationOrigin")),
            "rawCounts": copy.deepcopy(block.get("rawCounts") or {}),
            "eligibleCounts": copy.deepcopy(block.get("eligibleCounts") or {}),
            "trainingBlockSummary": {
                "outcomeCount": (block.get("training") or {}).get("outcomeCount"),
                "caseCount": (block.get("training") or {}).get("caseCount"),
                "outcomeIdsSha256": (block.get("training") or {}).get(
                    "outcomeIdsSha256"),
                "authoritative": (block.get("training") or {}).get(
                    "authoritative"),
                "dateRange": copy.deepcopy(
                    (block.get("training") or {}).get("dateRange")),
            },
            "fitManifestSha256": block.get("fitManifestSha256"),
            "legacyOriginLeakageAudit": copy.deepcopy(
                block.get("legacyOriginLeakageAudit") or {}),
        })
    return {
        "foldPlanVersion": FOLD_PLAN_VERSION,
        "source": "A01b_build_corrected_split_manifest",
        "manifestVersion": manifest.get("splitManifestVersion"),
        "manifestSha256": canonical_sha256(manifest),
        "folds": fold_blocks,
        "manifestRollingFoldCount": len(fold_blocks),
    }


# ---------------------------------------------------------------------------
# Earlier expanding-window OOF tuning / dispersion / rare-event diagnostics
def _rare_event_metrics(probabilities, hits, weights):
    probs = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
    hits = np.asarray(hits, dtype=float)
    weights = np.asarray(weights, dtype=float)
    total = float(weights.sum())
    if not len(probs) or total <= 0:
        return {"cases": 0, "weightSum": 0.0, "predictedMean": None,
                "observedRate": None, "brier": None, "logLoss": None,
                "reliabilityBins": []}
    predicted = float(np.sum(weights * probs) / total)
    observed = float(np.sum(weights * hits) / total)
    brier = float(np.sum(weights * (probs - hits) ** 2) / total)
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    log_loss = float(-np.sum(weights * (
        hits * np.log(clipped) + (1.0 - hits) * np.log(1.0 - clipped))) / total)
    edges = (0.0, 0.25, 0.5, 0.75, 1.0 + 1e-9)
    bins = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (probs >= lower) & (probs < upper)
        weight = float(weights[mask].sum())
        bins.append({
            "lower": lower, "upper": min(upper, 1.0),
            "cases": int(mask.sum()), "weightSum": weight,
            "predictedMean": (float(np.sum(weights[mask] * probs[mask]) / weight)
                              if weight > 0 else None),
            "observedRate": (float(np.sum(weights[mask] * hits[mask]) / weight)
                             if weight > 0 else None),
        })
    return {
        "cases": int(len(probs)), "weightSum": total,
        "predictedMean": predicted, "observedRate": observed,
        "brier": brier, "logLoss": log_loss, "reliabilityBins": bins,
    }


def _rare_event_calibration(means, actuals, weights, groups, selection):
    means = np.asarray(means, dtype=float)
    actuals = np.asarray(actuals, dtype=float)
    weights = np.asarray(weights, dtype=float)
    groups = [str(group) for group in groups]
    if means.ndim == 1:
        means = means[:, None]
    if not len(actuals):
        return {
            "source": "earlier_oof_mixture_analytic_probabilities",
            "cases": 0, "p1Plus": _rare_event_metrics([], [], []),
            "p2Plus": _rare_event_metrics([], [], []),
            "predictedGreaterOrEqualP2PlusLeP1Plus": True,
        }
    labels = [selection["groupShapes"].get(group, selection["pooledShape"])
              for group in groups]
    shape_array = np.asarray([mc.shape_value(label) for label in labels],
                             dtype=float)
    p1, p2 = mc._mixture_zero_one_probs(means, shape_array)
    p1 = np.clip(np.asarray(p1, dtype=float), 0.0, 1.0)
    p2 = np.clip(np.minimum(np.asarray(p2, dtype=float), p1), 0.0, 1.0)
    y = np.rint(actuals)
    return {
        "source": "earlier_oof_mixture_analytic_probabilities",
        "cases": int(len(actuals)),
        "p1Plus": _rare_event_metrics(p1, (y >= 1).astype(float), weights),
        "p2Plus": _rare_event_metrics(p2, (y >= 2).astype(float), weights),
        "predictedGreaterOrEqualP2PlusLeP1Plus": bool(
            np.all(p2 <= p1 + 1e-12)),
        "probabilityClipping": "p2Plus clipped <= p1Plus after analytic mixture",
    }


def _inner_oof_feature_frames(rows, columns):
    features = mc.feature_matrix([row["case"] for row in rows], columns)
    counts = (np.stack([row["counts"] for row in rows], axis=0)
              if rows else np.zeros((0, len(STATS)), dtype=float))
    minutes = np.asarray([row["minutes"] for row in rows], dtype=float)
    weights = np.asarray([row["caseWeight"] for row in rows], dtype=float)
    roles = [row["role"] for row in rows]
    return features, counts, minutes, weights, roles


def _resolve_row_exposure_minutes(rows, *, exposure_fixtures, draw_count,
                                  exposure_fallback, scoring_weights,
                                  context="earlier_oof"):
    """Resolve uniform-draw shared exposure minutes for a row subset."""
    fixtures = normalize_exposure_fixtures(exposure_fixtures)
    selected = {}
    provided_draw_counts = set()
    for row in rows:
        case = row["case"]
        fixture = fixtures.get(str(case["caseId"]))
        if fixture is None:
            continue
        validate_shared_exposure_for_case(case, fixture)
        selected[str(case["caseId"])] = fixture
        provided_draw_counts.add(int(fixture["drawCount"]))
    if len(provided_draw_counts) > 1:
        raise ValueError(
            f"{context}: shared exposure fixtures have differing draw counts "
            f"{sorted(provided_draw_counts)}; a uniform draw count is required")
    if provided_draw_counts:
        # When A09a/shared exposure fixtures are supplied they define the
        # sampled-minute draw count used for earlier-OOF calibration.
        uniform_draws = int(next(iter(provided_draw_counts)))
    else:
        uniform_draws = int(draw_count or DEFAULT_EXPOSURE_SAMPLES)
    if uniform_draws <= 0:
        raise ValueError(f"{context}: exposure draw count must be positive")
    minutes = []
    sources = Counter()
    missing_case_ids = []
    for row in rows:
        case = row["case"]
        case_id = str(case["caseId"])
        fixture = selected.get(case_id)
        if fixture is None:
            if exposure_fallback == "error":
                missing_case_ids.append(case_id)
                continue
            fixture = mc.generated_exposure_fixture(
                case, draw_count=uniform_draws,
                seed=mc.case_seed_for(case, scoring_weights))
            # Validate physical bounds as well; generated stand-in is explicit.
            validate_shared_exposure_for_case(case, fixture)
            sources["generated_pregame_exposure_fallback"] += 1
        else:
            sources["shared_exposure_fixture"] += 1
        minutes.append(np.asarray(fixture["gameMinutes"], dtype=float))
    if missing_case_ids:
        raise CountOOFBlockerError(
            f"{context}: missing shared exposure fixture for "
            f"{len(missing_case_ids)} case(s)",
            code="missing_shared_exposure_fixture",
            details={"caseIds": missing_case_ids[:25],
                     "missingCaseCount": len(missing_case_ids)})
    if not minutes:
        return np.zeros((0, uniform_draws), dtype=float), {
            "drawCount": uniform_draws, "sources": dict(sources),
            "providedFixtures": len(selected),
        }
    matrix = np.stack(minutes, axis=0)
    if matrix.shape[1] != uniform_draws:
        raise ValueError(f"{context}: exposure matrix draw count mismatch")
    return matrix, {
        "drawCount": uniform_draws,
        "sources": dict(sources),
        "providedFixtures": len(selected),
        "missingCaseIds": [],
    }


def _inner_oof_splits(rows, *, earlier_oof_folds, exposure_fixtures,
                      exposure_samples, exposure_fallback, scoring_weights,
                      fold_cutoff):
    """Build expanding-window inner OOF splits strictly before the fold cutoff."""
    if not rows:
        return [], {"reason": "no_training_rows", "innerFoldCount": 0}
    dates_by_row = [str(row["targetDate"])[:10] for row in rows]
    unique_dates = sorted(set(dates_by_row))
    if len(unique_dates) < 2:
        return [], {"reason": "insufficient_distinct_target_dates",
                    "innerFoldCount": 0,
                    "distinctDateCount": len(unique_dates)}
    max_k = min(int(earlier_oof_folds), len(unique_dates) - 1)
    if max_k < 1:
        return [], {"reason": "no_earlier_oof_folds_possible",
                    "innerFoldCount": 0}
    while max_k >= 1:
        blocks = [list(block) for block in np.array_split(
            np.asarray(unique_dates, dtype=object), max_k + 1)]
        if all(len(block) > 0 for block in blocks):
            break
        max_k -= 1
    if max_k < 1:
        return [], {"reason": "no_nonempty_earlier_oof_blocks",
                    "innerFoldCount": 0}
    splits = []
    skipped = []
    cutoff_res = replay.resolve_cutoff(fold_cutoff, label="fold cutoff")
    fold_allowed_dt = replay.parse_timestamp(
        cutoff_res["latestAllowedInputAvailability"])
    for fold_index in range(1, max_k + 1):
        train_dates = {day for block in blocks[:fold_index] for day in block}
        val_dates = set(blocks[fold_index])
        val_rows = [row for row, day in zip(rows, dates_by_row)
                    if day in val_dates]
        train_pool = [row for row, day in zip(rows, dates_by_row)
                      if day in train_dates]
        if not val_rows or not train_pool:
            skipped.append({"innerFold": fold_index,
                            "reason": "empty_train_or_validation_block"})
            continue
        earliest_val_origin = min(
            (replay.canonical_origin(row["case"].get("origin"))
             for row in val_rows),
            key=lambda value: replay.parse_timestamp(value))
        inner_cutoff_dt = (replay.parse_timestamp(earliest_val_origin)
                           - timedelta(microseconds=1))
        inner_cutoff = inner_cutoff_dt.isoformat()
        inner_res = replay.resolve_cutoff(
            inner_cutoff, label="inner OOF fit cutoff")
        inner_boundary_dt = replay.parse_timestamp(inner_res["boundary"])
        inner_allowed_dt = replay.parse_timestamp(
            inner_res["latestAllowedInputAvailability"])
        if inner_boundary_dt >= replay.parse_timestamp(earliest_val_origin):
            skipped.append({"innerFold": fold_index,
                            "reason": "inner_cutoff_not_before_origin"})
            continue
        inner_train = []
        for row in train_pool:
            case = row["case"]
            outcome = row["outcome"]
            try:
                origin_iso = replay.canonical_origin(case.get("origin"))
            except (TypeError, ValueError):
                continue
            if replay.parse_timestamp(origin_iso) >= inner_boundary_dt:
                continue
            raw_known = outcome.get("revisionKnownFrom")
            if raw_known in (None, ""):
                continue
            if replay._is_date_only_cutoff(raw_known):
                continue
            try:
                known = replay.canonical_timestamp(
                    raw_known, label="inner OOF label known_from")
            except (TypeError, ValueError):
                continue
            if replay.parse_timestamp(known) > inner_allowed_dt:
                continue
            if replay.parse_timestamp(known) > fold_allowed_dt:
                continue
            ok_inputs, _ = _case_inputs_before_cutoff(case, inner_cutoff)
            if not ok_inputs:
                continue
            inner_train.append(row)
        if not inner_train:
            skipped.append({"innerFold": fold_index,
                            "reason": "no_inner_training_rows_before_cutoff"})
            continue
        # Recompute outcome weights separately within inner train/validation
        # blocks; repeated lead origins of one outcome share weight.
        train_counts = Counter(row["outcomeId"] for row in inner_train)
        train_rows = []
        for row in inner_train:
            copied = dict(row)
            copied["caseWeight"] = 1.0 / float(train_counts[row["outcomeId"]])
            copied["role"] = row["role"]
            train_rows.append(copied)
        val_counts = Counter(row["outcomeId"] for row in val_rows)
        normalized_val = []
        for row in val_rows:
            copied = dict(row)
            copied["caseWeight"] = 1.0 / float(val_counts[row["outcomeId"]])
            normalized_val.append(copied)
        # Every selected validation label revision must be known by the fold
        # cutoff (already guaranteed by snapshot; assert explicitly).
        max_known = None
        for row in normalized_val:
            raw_known = row["outcome"].get("revisionKnownFrom")
            if raw_known not in (None, ""):
                known = replay.canonical_timestamp(
                    raw_known, label="inner OOF validation label")
                if replay.parse_timestamp(known) > fold_allowed_dt:
                    raise ValueError(
                        "earlier OOF validation label is later than fold cutoff")
                if max_known is None or replay.parse_timestamp(
                        known) > replay.parse_timestamp(max_known):
                    max_known = known
        try:
            exposure_matrix, exposure_info = _resolve_row_exposure_minutes(
                normalized_val, exposure_fixtures=exposure_fixtures,
                draw_count=exposure_samples,
                exposure_fallback=exposure_fallback,
                scoring_weights=scoring_weights,
                context=f"earlier_oof_inner_fold_{fold_index}")
        except CountOOFBlockerError:
            raise
        splits.append({
            "innerFold": fold_index,
            "validationDates": sorted(val_dates),
            "trainDates": sorted(train_dates),
            "earliestValidationOrigin": earliest_val_origin,
            "innerFitCutoff": inner_res["value"],
            "innerFitCutoffBoundary": inner_res["boundary"],
            "innerFitCutoffLatestIncludedDate": inner_res["latestIncludedDate"],
            "maxValidationLabelAvailability": max_known,
            "trainRows": train_rows,
            "valRows": normalized_val,
            "exposureMinutes": exposure_matrix,
            "exposureInfo": exposure_info,
            "trainOutcomeIds": sorted({row["outcomeId"] for row in train_rows}),
            "valOutcomeIds": sorted({row["outcomeId"] for row in normalized_val}),
        })
    meta = {
        "innerFoldCount": len(splits),
        "skipped": skipped,
        "requestedInnerFolds": int(earlier_oof_folds),
        "distinctTrainingDateCount": len(unique_dates),
        "firstTrainingDate": unique_dates[0],
        "lastTrainingDate": unique_dates[-1],
    }
    if not splits:
        meta["reason"] = "no_earlier_oof_splits_constructed"
    return splits, meta


def _prepare_inner_split(split, columns):
    train_rows = split["trainRows"]
    val_rows = split["valRows"]
    train_features, train_counts, train_minutes, train_weights, train_roles = \
        _inner_oof_feature_frames(train_rows, columns)
    val_features, val_counts, _, val_weights, _ = _inner_oof_feature_frames(
        val_rows, columns)
    role_prior = mc.RolePooledGammaPoisson.from_arrays(
        train_roles, train_minutes, train_weights, train_counts,
        cutoff=split["innerFitCutoff"])
    role_rates = {}
    role_shapes = {}
    for stat in STATS:
        rates, shapes = mc._role_prior_rates_for_cases(
            role_prior, stat, [row["case"] for row in val_rows])
        role_rates[stat] = rates
        role_shapes[stat] = shapes
    return {
        **split,
        "trainFeatures": train_features,
        "trainCounts": train_counts,
        "trainMinutes": train_minutes,
        "trainWeights": train_weights,
        "trainRoles": train_roles,
        "valFeatures": val_features,
        "valCounts": val_counts,
        "valWeights": val_weights,
        "valGroups": [row["group"] for row in val_rows],
        "valOutcomeIds": [row["outcomeId"] for row in val_rows],
        "rolePrior": role_prior,
        "roleRates": role_rates,
        "roleShapes": role_shapes,
        "pointMinutes": np.asarray(
            [float(np.mean(arr)) for arr in split["exposureMinutes"]],
            dtype=float),
    }


def _fit_predict_inner_stat(prepared, stat_index, stat, params, seed):
    counts = prepared["trainCounts"][:, stat_index]
    minutes = prepared["trainMinutes"]
    weights = prepared["trainWeights"]
    mask = np.isfinite(counts) & (counts >= 0) & (minutes > 0) & (weights > 0)
    fallback_rates = prepared["roleRates"][stat]
    if not mask.any() or float(counts[mask].sum()) <= 0:
        return np.asarray(fallback_rates, dtype=float), "role_pooled_prior"
    targets = counts[mask] / minutes[mask]
    sample_weight = minutes[mask] * weights[mask]
    estimator = mc._fit_poisson_hgb(
        prepared["trainFeatures"][mask], targets, sample_weight, params,
        seed=seed)
    raw_rates = mc._predict_rates(estimator, prepared["valFeatures"])
    rates = np.empty(len(raw_rates), dtype=float)
    for i, value in enumerate(raw_rates):
        clipped = mc._clip_predicted_rate(float(value))
        rates[i] = clipped if clipped is not None else float(fallback_rates[i])
    return rates, "boosted_poisson"


def run_earlier_oof_tuning(rows, *, columns, fold_cutoff, scoring_weights,
                           seed, base_params, hgb_grid, shape_grid,
                           earlier_oof_folds=DEFAULT_EARLIER_OOF_FOLDS,
                           exposure_fixtures=None,
                           exposure_samples=DEFAULT_EXPOSURE_SAMPLES,
                           exposure_fallback="generated_pregame",
                           progress=None):
    """Run strictly earlier expanding-window OOF tuning and dispersion learning."""
    if progress:
        progress("building strictly earlier OOF splits")
    splits, split_meta = _inner_oof_splits(
        rows, earlier_oof_folds=earlier_oof_folds,
        exposure_fixtures=exposure_fixtures,
        exposure_samples=exposure_samples,
        exposure_fallback=exposure_fallback,
        scoring_weights=scoring_weights, fold_cutoff=fold_cutoff)
    prepared = [_prepare_inner_split(split, columns) for split in splits]
    split_summary = []
    for split in splits:
        split_summary.append({
            "innerFold": split["innerFold"],
            "validationDates": split["validationDates"],
            "trainDates": split["trainDates"],
            "earliestValidationOrigin": split["earliestValidationOrigin"],
            "innerFitCutoff": split["innerFitCutoff"],
            "innerFitCutoffBoundary": split["innerFitCutoffBoundary"],
            "innerFitCutoffLatestIncludedDate": split[
                "innerFitCutoffLatestIncludedDate"],
            "maxValidationLabelAvailability": split[
                "maxValidationLabelAvailability"],
            "trainOutcomeCount": len(split["trainOutcomeIds"]),
            "validationOutcomeCount": len(split["valOutcomeIds"]),
            "trainOutcomeIdsSha256": canonical_sha256(
                split["trainOutcomeIds"]),
            "valOutcomeIdsSha256": canonical_sha256(split["valOutcomeIds"]),
            "trainCaseCount": len(split["trainRows"]),
            "validationCaseCount": len(split["valRows"]),
            "exposureDrawCount": split["exposureInfo"].get("drawCount"),
            "exposureSources": dict(split["exposureInfo"].get("sources") or {}),
            "exposureProvidedFixtureCount": split["exposureInfo"].get(
                "providedFixtures"),
        })
    grid = list(hgb_grid or ({}))
    # 1) HGB config selection on earlier OOF weighted Poisson count log score.
    config_results = []
    if prepared:
        for override in grid:
            params = dict(base_params)
            params.update(override or {})
            params["loss"] = "poisson"
            params["early_stopping"] = False
            per_stat_loss = {stat: 0.0 for stat in STATS}
            per_stat_weight = {stat: 0.0 for stat in STATS}
            if progress:
                progress(f"earlier OOF HGB config {override}")
            for fold in prepared:
                for stat_index, stat in enumerate(STATS):
                    rates, _ = _fit_predict_inner_stat(
                        fold, stat_index, stat, params, seed)
                    actual = fold["valCounts"][:, stat_index]
                    mask = np.isfinite(actual) & (actual >= 0)
                    if not mask.any():
                        continue
                    means = rates[mask] * fold["pointMinutes"][mask]
                    logp = mc.count_logscore_array(
                        actual[mask], means, math.inf)
                    weights = fold["valWeights"][mask]
                    per_stat_loss[stat] += float(-np.sum(weights * logp))
                    per_stat_weight[stat] += float(np.sum(weights))
            per_stat_score = {
                stat: (per_stat_loss[stat] / per_stat_weight[stat]
                       if per_stat_weight[stat] > 0 else None)
                for stat in STATS
            }
            present = [value for value in per_stat_score.values()
                       if value is not None]
            config_results.append({
                "params": _json_clean(params),
                "perStatNegativeLogScore": _json_clean(per_stat_score),
                "meanNegativeLogScore": (float(np.mean(present))
                                         if present else None),
            })
        selected_config = min(
            config_results,
            key=lambda entry: (
                entry["meanNegativeLogScore"]
                if entry["meanNegativeLogScore"] is not None else math.inf))
        selected_params = dict(selected_config["params"])
        selected_params["loss"] = "poisson"
        selected_params["early_stopping"] = False
    else:
        selected_params = dict(base_params)
        selected_params["loss"] = "poisson"
        selected_params["early_stopping"] = False
        config_results.append({
            "params": _json_clean(selected_params),
            "perStatNegativeLogScore": {stat: None for stat in STATS},
            "meanNegativeLogScore": None,
            "note": "no earlier OOF splits available; default HGB params used",
        })

    # 2) Selected-config earlier OOF predictions for dispersion/fallback.
    stat_dev = {stat: {
        "means": [], "role_means": [], "actuals": [], "weights": [],
        "groups": [], "role_shapes": [], "case_groups": [], "case_weights": [],
    } for stat in STATS}
    if progress:
        progress("earlier OOF dispersion predictions")
    for fold in prepared:
        for stat_index, stat in enumerate(STATS):
            rates, _ = _fit_predict_inner_stat(
                fold, stat_index, stat, selected_params, seed)
            actual = fold["valCounts"][:, stat_index]
            weights = fold["valWeights"]
            exposure = fold["exposureMinutes"]
            if exposure.ndim == 1:
                exposure = exposure[:, None]
            means = rates[:, None] * exposure
            role_means = fold["roleRates"][stat][:, None] * exposure
            stat_dev[stat]["means"].append(means)
            stat_dev[stat]["role_means"].append(role_means)
            stat_dev[stat]["actuals"].append(actual)
            stat_dev[stat]["weights"].append(weights)
            stat_dev[stat]["groups"].extend(fold["valGroups"])
            stat_dev[stat]["role_shapes"].append(fold["roleShapes"][stat])
            stat_dev[stat]["case_groups"].extend(fold["valGroups"])
            stat_dev[stat]["case_weights"].extend(weights.tolist())

    exposure_samples_used = (
        prepared[0]["exposureInfo"].get("drawCount") if prepared else 0)
    dispersion_stats = {}
    fallback_by_stat = {}
    fallback_comparison = {}
    rare_event = {}
    for stat in STATS:
        parts = stat_dev[stat]
        if parts["means"]:
            means = np.concatenate(parts["means"], axis=0)
            actuals = np.concatenate(parts["actuals"])
            weights = np.concatenate(parts["weights"])
            role_means = np.concatenate(parts["role_means"], axis=0)
            role_shapes = np.concatenate(parts["role_shapes"])
            groups = list(parts["groups"])
        else:
            samples = int(exposure_samples_used or 0)
            means = np.zeros((0, max(samples, 0)), dtype=float)
            actuals = np.zeros(0, dtype=float)
            weights = np.zeros(0, dtype=float)
            role_means = np.zeros_like(means)
            role_shapes = np.zeros(0, dtype=float)
            groups = []
        if len(actuals):
            selection = mc.select_dispersion_grid(
                stat, means, actuals, weights, groups, grid=shape_grid)
        else:
            selection = {
                "pooledShape": "inf", "groupShapes": {},
                "selectionMethod": "no_earlier_oof_observations_default_poisson",
                "lossByShape": {}, "selectedGroupCounts": {},
            }
        group_counts = {}
        for group in sorted(set(parts["case_groups"])):
            group_weights = [weight for g, weight in zip(
                parts["case_groups"], parts["case_weights"]) if g == group]
            group_counts[str(group)] = {
                "cases": len(group_weights),
                "weightSum": float(sum(group_weights)),
            }
        selection["selectedGroupCounts"] = group_counts
        selection["dispersionEvaluationExposureSamplesPerCase"] = int(
            exposure_samples_used or 0)
        selection["earlierOofCaseCount"] = int(len(actuals))
        selection["earlierOofWeightSum"] = float(weights.sum()) if len(weights) else 0.0
        selection["source"] = DISPERSION_PROTOCOL_VERSION
        dispersion_stats[stat] = selection
        # Per-stat boosted vs role-pooled earlier-OOF mixture log score.
        boosted_terms = np.zeros(len(actuals), dtype=float)
        role_terms = np.zeros(len(actuals), dtype=float)
        if len(actuals):
            group_array = np.asarray(groups, dtype=object)
            for group in sorted(set(groups)):
                indices = np.flatnonzero(group_array == group)
                if not len(indices):
                    continue
                label = selection["groupShapes"].get(
                    group, selection["pooledShape"])
                boosted_terms[indices] = mc.mixture_logscore_array(
                    actuals[indices], means[indices], mc.shape_value(label))
            for role_shape in np.unique(role_shapes):
                indices = np.flatnonzero(role_shapes == role_shape)
                if not len(indices):
                    continue
                shape_value = (float(role_shape)
                               if math.isfinite(float(role_shape)) else math.inf)
                role_terms[indices] = mc.mixture_logscore_array(
                    actuals[indices], role_means[indices], shape_value)
        total_weight = float(weights.sum()) if len(weights) else 0.0
        boosted_loss = (float(-np.sum(weights * boosted_terms) / total_weight)
                        if total_weight > 0 else None)
        role_loss = (float(-np.sum(weights * role_terms) / total_weight)
                     if total_weight > 0 else None)
        if boosted_loss is None or role_loss is None:
            selected_mode = ("role_pooled_prior"
                             if not len(weights) else "boosted_poisson")
        elif boosted_loss <= role_loss:
            selected_mode = "boosted_poisson"
        else:
            selected_mode = "role_pooled_prior"
        fallback_by_stat[stat] = selected_mode
        fallback_comparison[stat] = {
            "boostedLogScore": boosted_loss,
            "rolePooledLogScore": role_loss,
            "selectedMode": selected_mode,
            "selectionRule": (
                "boosted when earlier OOF mixture count log score <= "
                "role-pooled Gamma-Poisson mixture; otherwise role-pooled "
                "fallback"),
            "earlierOofCaseCount": int(len(actuals)),
            "earlierOofWeightSum": total_weight,
        }
        rare_event[stat] = _rare_event_calibration(
            means, actuals, weights, groups, selection)
        if len(actuals):
            rare_event[stat]["groupShapes"] = dict(selection["groupShapes"])
            rare_event[stat]["pooledShape"] = selection["pooledShape"]
    exposure_source_summary = Counter()
    for split in splits:
        for source, count in (split["exposureInfo"].get("sources") or {}).items():
            exposure_source_summary[source] += int(count)
    protocol = {
        "protocolVersion": DISPERSION_PROTOCOL_VERSION,
        "tuningFolds": [split["innerFold"] for split in splits],
        "developmentFolds": [],
        "reservedDiagnosticUsed": False,
        "laterFoldOutcomesUsed": False,
        "validationOutcomesUsedForFit": False,
        "earlierOofSource": (
            "expanding_window_inner_training_oof_strictly_before_fold_cutoff"),
        "foldStaticFitCutoff": replay.resolve_cutoff(
            fold_cutoff, label="fold cutoff")["value"],
        "foldStaticFitCutoffBoundary": replay.resolve_cutoff(
            fold_cutoff, label="fold cutoff")["boundary"],
        "earlierOofSplits": split_summary,
        "earlierOofSplitMeta": split_meta,
        "maxEarlierOofLabelAvailability": max(
            (item["maxValidationLabelAvailability"] for item in split_summary
             if item.get("maxValidationLabelAvailability")),
            default=None),
        "earlierOofOutcomeIdsSha256": canonical_sha256(sorted(
            {oid for split in splits for oid in split["valOutcomeIds"]})),
        "maxEarlierOofValidationDate": max(
            (day for split in splits
             for day in split["validationDates"]), default=None),
        "tuningMetric": (
            "weighted Poisson count log score on earlier OOF validation "
            "blocks using shared exposure mean minutes or pregame point "
            "minutes fallback"),
        "dispersionMetric": (
            "weighted mixed Gamma-Poisson/NB2 count log score over shared "
            "exposure draws on strictly earlier OOF validation predictions"),
        "exposureForTuning": (
            "shared exposure fixture means where supplied; pregame expected "
            "minutes point estimate otherwise"),
        "exposureForDispersionAndFallback": (
            f"shared exposure fixtures where supplied or deterministic "
            f"generated pregame fallback; samples per case={exposure_samples_used}"),
        "exposureSources": dict(exposure_source_summary),
        "exposureFallbackMode": exposure_fallback,
        "frequencyWeighting": (
            "caseWeight recomputed 1/origins per outcome in each inner split "
            "(sum 1 per outcome)"),
        "featureColumns": len(columns),
        "featureColumnsSha256": mf.feature_columns_sha256(columns),
    }
    tuning = {
        "tuningVersion": TUNING_VERSION,
        "moduleVersion": MODULE_VERSION,
        "protocol": protocol,
        "selectedHgbParams": _json_clean(selected_params),
        "hgbGridResults": _json_clean(config_results),
        "dispersionConfig": {
            "grid": [mc.shape_label(value) for value in shape_grid],
            "stats": dispersion_stats,
            "source": "a09c_earlier_oof_mixture_count_log_score",
            "shrinkWeight": mc.DISPERSION_SHRINK_WEIGHT,
            "minGroupWeight": mc.MIN_GROUP_WEIGHT,
            "protocolVersion": DISPERSION_PROTOCOL_VERSION,
        },
        "fallbackByStat": fallback_by_stat,
        "fallbackComparison": _json_clean(fallback_comparison),
        "rareEventCalibration": _json_clean(rare_event),
        "seed": int(seed),
    }
    return tuning, {
        "earlierOofCaseObservationCounts": {
            stat: int(sum(len(part) for part in stat_dev[stat]["actuals"]))
            for stat in STATS},
        "earlierOofSplitMeta": split_meta,
        "earlierOofObservedOutcomeIds": sorted(
            {oid for split in splits for oid in split["valOutcomeIds"]}),
    }


# ---------------------------------------------------------------------------
# Final fold fit (strictly earlier evidence only)
def _strict_opportunity_metadata_base(model, stat, spec, opportunity_summary):
    contract = od.contract_for(stat) or {}
    binding = opportunity_summary.get("ledgerBinding") or {}
    by_stat = (binding.get("byStat") or {}).get(stat) or {}
    return {
        "denominatorContract": contract,
        "denominatorContractVersion": od.CONTRACT_VERSION,
        "definitionVersion": od.DENOMINATOR_DEFINITION_VERSION,
        "unit": "game_count",
        "scope": contract.get("scope"),
        "sourceNativeField": contract.get("sourceNativeField"),
        "denominatorSpec": spec.get("denominator"),
        "description": spec.get("description"),
        "evidenceKind": opportunity_summary.get("evidenceKind"),
        "opportunityAuthority": bool(
            opportunity_summary.get("opportunityAuthority")),
        "authoritativeSourceVerified": bool(
            opportunity_summary.get("opportunityAuthority") and
            by_stat.get("authoritativeRows")),
        "fixtureMarked": bool(by_stat.get("fixtureRows")),
        "notRealEvidence": bool(opportunity_summary.get("notRealEvidence")),
        "consumedLedgerSha256": opportunity_summary.get("ledgerSha256"),
        "consumedLedgerEntriesSha256": opportunity_summary.get(
            "entriesSha256"),
        "consumedLedgerStatEntriesSha256": by_stat.get("entriesSha256"),
        "consumedLedgerFitCutoff": opportunity_summary.get("fitCutoff"),
        "consumedFields": list(by_stat.get("consumedFields") or []),
        "consumedSourceIds": list(by_stat.get("sourceIds") or []),
        "consumedSourceRevisionIds": list(
            by_stat.get("sourceRevisionIds") or []),
        "consumedSourceRecordSha256s": list(
            by_stat.get("sourceRecordSha256s") or []),
        "consumedContentSha256s": list(by_stat.get("contentSha256s") or []),
        "consumedLabelRevisionKnownFromValues": list(
            by_stat.get("labelRevisionKnownFromValues") or []),
        "consumedObservedAtValues": list(
            by_stat.get("observedAtValues") or []),
        "rejectedReasonsByStat": copy.deepcopy(
            (opportunity_summary.get("rejectedReasonsByStat") or {}).get(
                stat) or {}),
        "perMinuteFallbackRetained": True,
        "targetGameOpportunitiesUsedAsPredictors": False,
        "originValidatedAtCutoff": True,
        "opportunityActivationAllowed": False,
        "defaultModelUnchanged": True,
        "evidenceSource": (
            "verified_outcome_opportunity_exposure_as_of_fit_cutoff"),
    }


def _fit_strict_opportunity_head(model, stat, rows, features, hgb_params,
                                 seed, min_rows, opportunity_summary):
    spec = mc.OPPORTUNITY_SPECS.get(stat) or {}
    if not spec.get("key"):
        model.opportunity_metadata[stat] = {
            "available": False,
            "opportunity_available": False,
            "denominator": "per_minute",
            "reason": "no_verified_opportunity_denominator_defined",
            "description": spec.get("description"),
            "denominatorContract": od.contract_for(stat),
            "denominatorContractVersion": od.CONTRACT_VERSION,
            "unit": None,
            "scope": None,
            "opportunityTableAvailable": bool(
                opportunity_summary.get("tableAvailable")),
            "perMinuteFallbackRetained": True,
            "targetGameOpportunitiesUsedAsPredictors": False,
            "consumedLedgerSha256": opportunity_summary.get("ledgerSha256"),
            "evidenceSource": "verified_outcome_opportunity_exposure_as_of_fit_cutoff",
        }
        return
    base = _strict_opportunity_metadata_base(
        model, stat, spec, opportunity_summary)
    values = np.asarray([
        row.get("opportunity", {}).get(stat, np.nan) for row in rows
    ], dtype=float)
    counts = np.asarray([
        row["counts"][STATS.index(stat)] for row in rows
    ], dtype=float)
    minutes = np.asarray([row["minutes"] for row in rows], dtype=float)
    weights = np.asarray([row["caseWeight"] for row in rows], dtype=float)
    valid = np.isfinite(values) & (values > 0) & np.isfinite(counts) & \
        (counts >= 0) & (minutes > 0) & (weights > 0)
    valid_count = int(valid.sum())
    informative_zero_count = int(np.sum(
        np.isfinite(values) & (values == 0) & np.isfinite(counts) &
        (counts == 0)))
    table_available = bool(opportunity_summary.get("tableAvailable"))
    if valid_count < int(min_rows):
        rejections = copy.deepcopy(base.get("rejectedReasonsByStat") or {})
        if rejections.get("opportunity_source_unverified") and \
                not table_available:
            reason = ("opportunity_source_unverified_fail_closed_"
                      "per_minute_fallback")
        elif rejections.get(
                "opportunity_fixture_marker_in_authoritative_fit") and \
                not table_available:
            reason = ("opportunity_fixture_evidence_not_authoritative_"
                      "per_minute_fallback")
        elif not table_available:
            reason = "opportunity_table_empty_per_minute_fallback"
        else:
            reason = "verified_opportunity_denominator_unavailable_or_too_sparse"
        model.opportunity_metadata[stat] = {
            **base,
            "available": False,
            "opportunity_available": False,
            "denominator": "per_minute",
            "reason": reason,
            "verifiedRows": valid_count,
            "requiredRows": int(min_rows),
            "informativeZeroRows": informative_zero_count,
            "opportunityTableAvailable": table_available,
            "informativeZeroLikelihoodHandling": (
                "zero-exposure/zero-event rows are retained as informative "
                "zeros in the ledger and contribute zero Poisson exposure "
                "weight to event-rate fitting; per-minute fallback retained"),
        }
        return
    opp_counts = counts[valid]
    opp_exposure = values[valid]
    opp_minutes = minutes[valid]
    opp_weights = weights[valid]
    opp_features = features[valid]
    if float(opp_counts.sum()) <= 0:
        model.opportunity_metadata[stat] = {
            **base,
            "available": False,
            "opportunity_available": False,
            "denominator": "per_minute",
            "reason": "opportunity_head_zero_events",
            "verifiedRows": valid_count,
            "informativeZeroRows": informative_zero_count,
            "opportunityTableAvailable": table_available,
        }
        return
    event_targets = opp_counts / opp_exposure
    event_weights = opp_exposure * opp_weights
    count_estimator = mc._fit_poisson_hgb(
        opp_features, event_targets, event_weights, hgb_params, seed=seed)
    denominator_estimator = None
    denominator_reason = None
    denominator_target_unit = None
    if spec.get("teamGame"):
        denominator_target_unit = "game_count_per_opponent_team_game"
        denominator_targets = opp_exposure
        denominator_weights = opp_weights
        denominator_estimator = mc._fit_poisson_hgb(
            opp_features, denominator_targets, denominator_weights,
            hgb_params, seed=seed)
    elif np.all(opp_minutes > 0):
        denominator_target_unit = "game_count_per_player_minute"
        denominator_targets = opp_exposure / opp_minutes
        denominator_weights = opp_minutes * opp_weights
        denominator_estimator = mc._fit_poisson_hgb(
            opp_features, denominator_targets, denominator_weights,
            hgb_params, seed=seed)
    else:
        denominator_reason = "invalid_denominator_minutes"
    model.opportunity_heads[stat] = {
        "countEstimator": count_estimator,
        "denominatorEstimator": denominator_estimator,
        "spec": dict(spec),
        "verifiedRows": valid_count,
        "meanExposure": float(np.mean(opp_exposure)),
        "meanEvents": float(np.mean(opp_counts)),
        "denominatorTargetUnit": denominator_target_unit,
    }
    model.opportunity_metadata[stat] = {
        **base,
        "available": True,
        "opportunity_available": True,
        "denominator": spec["denominator"],
        "denominatorFeature": spec.get("feature"),
        "verifiedRows": valid_count,
        "informativeZeroRows": informative_zero_count,
        "trainingExposure": float(opp_exposure.sum()),
        "trainingEvents": float(opp_counts.sum()),
        "denominatorModelFitted": denominator_estimator is not None,
        "denominatorReason": denominator_reason,
        "denominatorTargetUnit": denominator_target_unit,
        "denominatorDistribution": (
            "gamma_25_opponent_team_game_exposure_model"
            if denominator_estimator is not None and spec.get("teamGame")
            else "gamma_25_player_minute_exposure_times_sampled_minutes"
            if denominator_estimator is not None else
            "per_minute_fallback_no_denominator_forecast_model"),
        "targetGameOpportunitiesUsedAsPredictors": False,
        "opportunityTableAvailable": table_available,
        "perMinuteFallbackRetained": True,
        "perMinuteFallbackPolicy": (
            "retain per-minute HGB head whenever verified opportunity "
            "evidence or denominator forecast is unavailable; per-100 "
            "features remain predictors only and are not converted"),
        "perMinuteFeatureFallbackRemoved": True,
        "informativeZeroLikelihoodHandling": (
            "zero-exposure/zero-event rows are retained as informative zeros "
            "in the ledger and contribute zero Poisson exposure weight to "
            "event-rate fitting"),
        "originValidatedAtCutoff": True,
    }


def _filter_snapshot_for_fit_manifest(snapshot, used_outcome_ids):
    filtered = dict(snapshot)
    filtered["trainingOutcomeIds"] = sorted(used_outcome_ids)
    filtered["outcomeIds"] = sorted(used_outcome_ids)
    filtered["outcomes"] = {
        oid: outcome for oid, outcome in (snapshot.get("outcomes") or {}).items()
        if oid in set(used_outcome_ids)
    }
    dates = sorted(str(outcome.get("targetDate", ""))[:10]
                   for outcome in filtered["outcomes"].values()
                   if outcome.get("targetDate"))
    filtered["dateRange"] = {
        "from": dates[0] if dates else None,
        "to": dates[-1] if dates else None,
    }
    return filtered


def _c19b_evidence_diagnostic_input(disposition_summary):
    disposition = disposition_summary if isinstance(disposition_summary, dict) else {}
    digest = canonical_sha256(disposition)
    return {
        "source": "count_head_evidence_disposition",
        "revisionId": f"count-head-evidence-disposition:{digest}",
        "evidenceQuality": "unknown",
        "role": "non_authoritative_evidence_disposition",
        "note": (
            "C02 diagnostic/fixture non-authoritative evidence disposition: "
            f"evidenceKind={disposition.get('evidenceKind')!r} "
            f"markerCount={disposition.get('markerCount', 0)}"),
    }


def _c19b_source_revision_entries(cases):
    entries = []
    for case in cases:
        prov = case.get("inputProvenance") if isinstance(case, dict) else None
        if not isinstance(prov, dict):
            continue
        for entry in prov.get("inputs") or ():
            if not isinstance(entry, dict):
                continue
            entries.append({
                "source": str(entry.get("source") or ""),
                "revisionId": str(entry.get("revisionId") or ""),
                "availableAt": entry.get("availableAt"),
                "evidenceQuality": entry.get("evidenceQuality"),
                "scoringVersion": entry.get("scoringVersion"),
                "leagueId": entry.get("leagueId"),
                "season": entry.get("season"),
                "revisionDigest": entry.get("revisionDigest"),
            })
    entries.sort(key=lambda item: (
        item["source"], item["revisionId"], str(item["availableAt"] or ""),
        str(item["evidenceQuality"] or "")))
    return entries


_C19B_OUTCOME_LABEL_FIELDS = (
    "outcomeId", "targetDate", "gameId", "playerId", "team", "opponent",
    "league", "season", "starter", "status", "playedVerified",
    "positiveMinutes", "minutes", "boxScore", "resultState",
    "disciplineVerified", "revisionId", "revisionKnownFrom",
    "revisionAvailableAt", "revisionSource", "outcomeVersion",
    "outcomeRevisionVersion", "gradingFinal", "source", "note",
    "labelAsOfCutoff", "approximationLabels", "cohortTag",
)


def _c19b_outcome_label_digest(outcome):
    if not isinstance(outcome, dict):
        return None
    payload = {field: _json_clean(outcome.get(field))
               for field in _C19B_OUTCOME_LABEL_FIELDS
               if field in outcome}
    return canonical_sha256({
        "outcomeLabelContract": "goal-corrective-c19b-outcome-label-1",
        "fields": payload,
    })


def _c19b_label_snapshot_data_digest(snapshot, outcome_ids):
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    outcomes = snapshot.get("outcomes") or {}
    selected_outcomes = {
        str(oid): _c19b_outcome_label_digest(outcomes.get(oid))
        for oid in sorted(str(item) for item in outcome_ids)}
    counts = snapshot.get("counts") or {}
    stable_count_keys = (
        "candidateOutcomeCount", "authoritativeRevisionsResolved",
        "includedOutcomeCount", "authoritativeScoringEvidenceIncluded",
        "provisionalUnverifiedDisciplineExcluded",
        "diagnosticExcludedFromPrimary", "unavailableRevisionCount",
        "unverifiedRevisionExcludedOutcomeCount",
    )
    stable_counts = {
        key: copy.deepcopy(counts[key]) for key in stable_count_keys
        if key in counts}
    return canonical_sha256({
        "labelSnapshotBindingVersion": "goal-corrective-c19b-label-snapshot-1",
        "snapshotVersion": snapshot.get("snapshotVersion"),
        "fitInformationCutoff": snapshot.get("fitInformationCutoff"),
        "fitInformationCutoffBoundary": snapshot.get("fitInformationCutoffBoundary"),
        "fitInformationCutoffLatestIncludedDate": snapshot.get(
            "fitInformationCutoffLatestIncludedDate"),
        "maxInputAvailability": snapshot.get("maxInputAvailability"),
        "maxInputAvailabilityEvidenceQuality": snapshot.get(
            "maxInputAvailabilityEvidenceQuality"),
        "authoritative": bool(snapshot.get("authoritative")),
        "diagnosticOnly": bool(snapshot.get("diagnosticOnly")),
        "dateRange": copy.deepcopy(snapshot.get("dateRange") or {}),
        "trainingDateBounds": copy.deepcopy(
            snapshot.get("trainingDateBounds") or {}),
        "stableCounts": stable_counts,
        "outcomeIds": sorted(selected_outcomes),
        "outcomes": selected_outcomes,
        "inputsSha256": canonical_sha256(snapshot.get("inputs") or []),
    })


def _c19b_exposure_evidence_document(exposure_fixtures):
    fixtures = normalize_exposure_fixtures(exposure_fixtures) \
        if exposure_fixtures not in (None, "", {}) else {}
    records = []
    for case_id in sorted(fixtures):
        fixture = fixtures[case_id] if isinstance(fixtures[case_id], dict) else {}
        flags = fixture.get("sourceFlags")
        records.append({
            "caseId": case_id,
            "exposureVersion": fixture.get("fixtureVersion"),
            "contractVersion": fixture.get("contractVersion"),
            "provenance": copy.deepcopy(fixture.get("provenance")),
            "sourceFlags": list(dict.fromkeys(
                str(item) for item in (flags or [])))[:16],
            "rng": copy.deepcopy(fixture.get("rng")),
        })
    return records


def _c19b_build_training_binding(
        rows, included_cases, *, snapshot, cutoff_res, columns,
        scoring_weights, model, row_summary, disposition_summary,
        authoritative, validation_mode, exposure_fixtures=None):
    cutoff_value = cutoff_res["value"]
    cutoff_boundary_dt = replay.parse_timestamp(cutoff_res["boundary"])
    cutoff_latest_day = cutoff_res["latestIncludedDate"]
    case_entries = []
    outcome_data = {}
    for row in sorted(rows, key=lambda item: str(item["case"].get("caseId"))):
        case = row["case"]
        outcome = row["outcome"] if isinstance(row.get("outcome"), dict) else {}
        feature_ok, feature_digest, feature_reason = \
            _c19b_validate_feature_row_hash(case)
        if not feature_ok or not feature_digest:
            raise CountOOFBlockerError(
                f"selected training case {case.get('caseId')!r} has no valid "
                f"canonical feature row digest: {feature_reason}",
                code="invalid_selected_case_feature_row",
                details={"caseId": case.get("caseId")})
        prov = case.get("inputProvenance") \
            if isinstance(case.get("inputProvenance"), dict) else {}
        universe = case.get("caseUniverse")
        coverage = case.get("coverage")
        input_digest = prov.get("revisionDigest") or canonical_sha256(prov)
        universe_digest = (canonical_sha256(universe)
                           if isinstance(universe, dict) else None)
        coverage_digest = (canonical_sha256(coverage)
                           if coverage is not None else None)
        outcome_digest = _c19b_outcome_label_digest(outcome)
        case_id = str(case["caseId"])
        outcome_id = str(row["outcomeId"])
        outcome_data[outcome_id] = outcome_digest
        case_entries.append({
            "caseId": case_id,
            "outcomeId": outcome_id,
            "origin": replay.canonical_origin(case.get("origin")),
            "targetDate": str(case.get("targetDate", ""))[:10],
            "gameId": str(case.get("gameId")),
            "playerId": str(case.get("playerId")),
            "league": case.get("league"),
            "season": case.get("season"),
            "scoringVersion": case.get("scoringVersion"),
            "caseWeight": float(row["caseWeight"]),
            "role": row.get("role"),
            "sampleMembership": "included_training_case",
            "featureRowDigest": feature_digest,
            "inputProvenanceDigest": input_digest,
            "inputProvenanceSha256": canonical_sha256(prov),
            "caseUniverseDigest": universe_digest,
            "coverageDigest": coverage_digest,
            "outcomeDataDigest": outcome_digest,
            "outcomeRevisionId": outcome.get("revisionId"),
            "outcomeRevisionKnownFrom": outcome.get("revisionKnownFrom"),
            "outcomeRevisionSource": outcome.get("revisionSource"),
            "originUniverseVersion": (
                universe.get("version") if isinstance(universe, dict) else None),
            "originUniverseForecastOpportunity": bool(
                (universe or {}).get("forecastOpportunity")
                if isinstance(universe, dict) else False),
            "evidenceKind": row.get("evidenceKind"),
            "caseAuthority": row.get("caseAuthority"),
            "authoritative": bool(row.get("authoritative")),
        })
    case_ids = [entry["caseId"] for entry in case_entries]
    outcome_ids = sorted(set(entry["outcomeId"] for entry in case_entries))
    outcome_weights = {}
    by_outcome = defaultdict(list)
    for entry in case_entries:
        by_outcome[entry["outcomeId"]].append(entry)
    for oid in outcome_ids:
        items = by_outcome[oid]
        weight_sum = float(sum(item["caseWeight"] for item in items))
        origin_count = len(items)
        outcome_weights[oid] = {
            "origins": origin_count,
            "caseIds": sorted(item["caseId"] for item in items),
            "weightSum": round(weight_sum, 12),
            "recomputedWeight": round(1.0 / float(origin_count), 12),
            "allOriginsWeightedEqually": bool(
                all(abs(item["caseWeight"] - 1.0 / float(origin_count)) <= 1e-12
                    for item in items)),
            "weightSumEqualsOne": bool(abs(weight_sum - 1.0) <= 1e-9),
            "outcomeWeightRule": "1/eligible_origins_per_outcome",
        }
    all_weights_one = bool(
        outcome_ids and all(item["weightSumEqualsOne"]
                            for item in outcome_weights.values()))
    source_entries = _c19b_source_revision_entries(included_cases)
    snapshot_filtered = _filter_snapshot_for_fit_manifest(snapshot, outcome_ids)
    label_snapshot_sha = (
        snapshot.get("snapshotSha256")
        or canonical_sha256(snapshot_filtered))
    snapshot_inputs_sha = canonical_sha256(snapshot.get("inputs") or [])
    outcome_data_sha = canonical_sha256(outcome_data)
    case_data_projection = [
        {key: entry.get(key) for key in C19B_REQUIRED_CASE_BINDING_FIELDS}
        for entry in case_entries]
    selected_case_data_sha = canonical_sha256(case_data_projection)
    stat_fallbacks = {}
    for stat in STATS:
        meta = (getattr(model, "stat_metadata", None) or {}).get(stat) or {}
        stat_fallbacks[stat] = {
            "mode": (getattr(model, "modes", None) or {}).get(stat),
            "fallback": bool(meta.get("fallback")),
            "fallbackReason": meta.get("fallbackReason"),
            "opportunity": (getattr(model, "opportunity_metadata", None)
                            or {}).get(stat),
        }
    opportunity = copy.deepcopy(row_summary.get("opportunity") or {})
    opportunity_extensions = {
        key: copy.deepcopy(value) for key, value in row_summary.items()
        if "opportunity" in str(key).casefold() and key != "opportunity"}
    opportunity_ledger = None
    if isinstance(opportunity, dict):
        ledger_candidates = {
            key: copy.deepcopy(value) for key, value in opportunity.items()
            if "ledger" in str(key).casefold()
            or "consumed" in str(key).casefold()}
        if ledger_candidates:
            opportunity_ledger = ledger_candidates
    if opportunity_extensions:
        ledger_candidates = {
            key: copy.deepcopy(value) for key, value in
            opportunity_extensions.items()
            if "ledger" in str(key).casefold()
            or "consumed" in str(key).casefold()}
        if ledger_candidates:
            opportunity_ledger = {
                **(opportunity_ledger or {}), **ledger_candidates}
    exposure = normalize_exposure_fixtures(exposure_fixtures) \
        if exposure_fixtures not in (None, "", {}) else {}
    exposure_sha = None
    if exposure:
        exposure_sha = canonical_sha256({
            case_id: fixture for case_id, fixture in sorted(exposure.items())})
    disposition = copy.deepcopy(disposition_summary or {})
    binding = {
        "bindingVersion": C19B_BINDING_VERSION,
        "selectionContractVersion": C19B_SELECTION_CONTRACT_VERSION,
        "fitCutoff": cutoff_value,
        "fitCutoffBoundary": cutoff_res["boundary"],
        "fitCutoffLatestIncludedDate": cutoff_latest_day,
        "featureVersion": mf.FEATURE_VERSION,
        "featureColumns": list(columns),
        "featureColumnsSha256": mf.feature_columns_sha256(columns),
        "scoringVersion": model_module.scoring_version(scoring_weights),
        "scoringWeights": _json_clean(dict(scoring_weights)),
        "scoringWeightsSha256": canonical_sha256(dict(scoring_weights)),
        "validationMode": str(validation_mode),
        "authoritative": bool(authoritative),
        "diagnosticOnly": not bool(authoritative),
        "syntheticOnly": bool(
            not authoritative or disposition.get("syntheticOnly")),
        "notRealEvidence": bool(
            not authoritative or disposition.get("notRealEvidence", True)),
        "evidenceKind": (
            AUTHORITATIVE_EVIDENCE_KIND if authoritative else
            (str(disposition.get("evidenceKind") or
                 "diagnostic_non_authoritative_fold_oof"))),
        "evidenceDisposition": disposition,
        "evidenceDispositionSha256": canonical_sha256(disposition),
        "selectedCaseCount": len(case_entries),
        "selectedCaseIds": case_ids,
        "selectedCaseIdsSha256": canonical_sha256(case_ids),
        "selectedCases": case_entries,
        "selectedCaseDataSha256": selected_case_data_sha,
        "outcomeIds": outcome_ids,
        "outcomeIdsSha256": canonical_sha256(outcome_ids),
        "outcomeDataSha256": outcome_data_sha,
        "outcomeWeights": outcome_weights,
        "outcomeWeightRule": row_summary.get("outcomeWeightRule"),
        "allOutcomeWeightSumsOne": all_weights_one,
        "sourceRevisionEntryCount": len(source_entries),
        "sourceRevisionEntriesSha256": canonical_sha256(source_entries),
        "labelSnapshotSha256": label_snapshot_sha,
        "labelSnapshotDataSha256": _c19b_label_snapshot_data_digest(
            snapshot, outcome_ids),
        "labelSnapshotInputsSha256": snapshot_inputs_sha,
        "labelSnapshotFitInformationCutoff": snapshot.get(
            "fitInformationCutoff"),
        "labelSnapshotAuthoritative": bool(snapshot.get("authoritative")),
        "statFallbacks": stat_fallbacks,
        "opportunityFallback": {
            "summarySha256": canonical_sha256(opportunity),
            "extensionsSha256": canonical_sha256(opportunity_extensions),
            "C20ConsumedInputLedgerPresent": bool(opportunity_ledger),
            "C20ConsumedInputLedgerSha256": (
                canonical_sha256(opportunity_ledger)
                if opportunity_ledger else None),
            "tableAvailable": bool(opportunity.get("tableAvailable")),
            "verifiedAvailable": bool(opportunity.get("verifiedAvailable")),
            "reason": opportunity.get("reason"),
            "perMinuteFallbackReason": opportunity.get(
                "perMinuteFallbackReason"),
            "source": opportunity.get("source"),
            "verifiedRowsByStat": copy.deepcopy(
                opportunity.get("verifiedRowsByStat") or {}),
            "rejectedReasonsByStat": copy.deepcopy(
                opportunity.get("rejectedReasonsByStat") or {}),
            "unverifiedReasonsByStat": copy.deepcopy(
                opportunity.get("unverifiedReasonsByStat") or {}),
        },
        "exclusionReasons": {
            "case": copy.deepcopy(row_summary.get("caseExclusionReasons") or {}),
            "outcome": copy.deepcopy(
                row_summary.get("outcomeExclusionReasons") or {}),
            "scope": copy.deepcopy(row_summary.get("caseScopeReasons") or {}),
            "duplicateCaseCount": int(
                row_summary.get("duplicateCaseCount", 0)),
        },
        "exposureEvidence": {
            "provided": bool(exposure),
            "count": len(exposure),
            "sha256": exposure_sha,
        },
    }
    # Validate every selected row is strictly earlier than the binding cutoff.
    for entry in case_entries:
        if replay.parse_timestamp(entry["origin"]) >= cutoff_boundary_dt:
            raise CountOOFBlockerError(
                f"selected case {entry['caseId']} origin is not strictly before "
                "fit cutoff",
                code="selected_case_origin_not_before_cutoff",
                details={"caseId": entry["caseId"],
                         "origin": entry["origin"],
                         "fitCutoff": cutoff_value})
        if entry["targetDate"] and entry["targetDate"] > cutoff_latest_day:
            raise CountOOFBlockerError(
                f"selected case {entry['caseId']} target date exceeds fit cutoff",
                code="selected_case_target_after_cutoff",
                details={"caseId": entry["caseId"],
                         "targetDate": entry["targetDate"],
                         "fitCutoff": cutoff_value})
    return binding


def _c19b_validate_training_binding(
        fit_manifest, *, model=None, payload=None,
        require_authoritative=False):
    if not isinstance(fit_manifest, dict):
        raise mr.ConsumerEvidenceError(
            "missing_fit_evidence", "count head fitManifest must be a mapping")
    binding = fit_manifest.get("countHeadTrainingBinding")
    if not isinstance(binding, dict):
        raise mr.ConsumerEvidenceError(
            "missing_count_case_binding",
            "count-head fitManifest missing canonical selected-case binding")
    if binding.get("bindingVersion") != C19B_BINDING_VERSION:
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            f"unsupported count-head case binding version "
            f"{binding.get('bindingVersion')!r}")
    recorded_hash = fit_manifest.get("countHeadTrainingBindingSha256")
    actual_hash = canonical_sha256(binding)
    if recorded_hash != actual_hash:
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head case binding hash mismatch")
    if isinstance(payload, dict) and payload.get(
            "countHeadTrainingBindingSha256") not in (None, "", actual_hash):
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "artifact payload case binding hash disagrees with fitManifest")
    if binding.get("fitCutoff") != fit_manifest.get("fitInformationCutoff"):
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head case binding cutoff disagrees with fitManifest")
    try:
        cutoff_res = replay.resolve_cutoff(
            binding.get("fitCutoff"), label="count binding cutoff")
    except ValueError as error:
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding", str(error)) from error
    cutoff_boundary_dt = replay.parse_timestamp(cutoff_res["boundary"])
    entries = binding.get("selectedCases")
    case_ids = binding.get("selectedCaseIds")
    if not isinstance(entries, list) or not entries:
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head case binding has no selected training cases")
    if not isinstance(case_ids, list) or \
            sorted(str(item) for item in case_ids) != case_ids:
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head case binding selectedCaseIds must be sorted")
    if len(entries) != int(binding.get("selectedCaseCount", -1)):
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head case binding selectedCaseCount disagrees")
    entry_case_ids = sorted(str(entry.get("caseId")) for entry in entries)
    if len(set(entry_case_ids)) != len(entry_case_ids):
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head case binding contains duplicate selected case IDs")
    if entry_case_ids != case_ids or \
            binding.get("selectedCaseIdsSha256") != canonical_sha256(case_ids):
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head case binding selected case IDs/hash mismatch")
    for entry in entries:
        for field in C19B_REQUIRED_CASE_BINDING_FIELDS:
            if field not in entry or entry.get(field) in (None, ""):
                raise mr.ConsumerEvidenceError(
                    "invalid_count_case_binding",
                    f"count-head selected case missing binding field {field}")
        weight = entry.get("caseWeight")
        if not isinstance(weight, (int, float)) or not np.isfinite(weight) \
                or float(weight) <= 0:
            raise mr.ConsumerEvidenceError(
                "invalid_count_case_binding",
                f"count-head selected case {entry.get('caseId')} has invalid "
                "case weight")
        origin_dt = replay.parse_timestamp(
            replay.canonical_origin(entry.get("origin")))
        if origin_dt >= cutoff_boundary_dt:
            raise mr.ConsumerEvidenceError(
                "invalid_count_case_binding",
                f"count-head selected case {entry.get('caseId')} origin is not "
                "strictly before fit cutoff")
        target_day = str(entry.get("targetDate", ""))[:10]
        if not target_day or target_day > cutoff_res["latestIncludedDate"]:
            raise mr.ConsumerEvidenceError(
                "invalid_count_case_binding",
                f"count-head selected case {entry.get('caseId')} target date "
                "exceeds fit cutoff")
    projection = [
        {key: entry.get(key) for key in C19B_REQUIRED_CASE_BINDING_FIELDS}
        for entry in entries]
    if binding.get("selectedCaseDataSha256") != canonical_sha256(projection):
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head selected case data hash mismatch")
    outcome_ids = sorted(set(str(entry.get("outcomeId")) for entry in entries))
    if binding.get("outcomeIds") != outcome_ids or \
            binding.get("outcomeIdsSha256") != canonical_sha256(outcome_ids):
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head binding outcome IDs/hash mismatch")
    if sorted(str(item) for item in
              (fit_manifest.get("trainingOutcomeIds") or [])) != outcome_ids:
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head binding outcome membership disagrees with fitManifest "
            "trainingOutcomeIds")
    outcome_data = {}
    by_outcome = defaultdict(list)
    for entry in entries:
        by_outcome[str(entry["outcomeId"])].append(entry)
        outcome_data[str(entry["outcomeId"])] = entry.get("outcomeDataDigest")
    if binding.get("outcomeDataSha256") != canonical_sha256(outcome_data):
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head binding outcome data hash mismatch")
    weights = binding.get("outcomeWeights")
    if not isinstance(weights, dict) or sorted(weights) != outcome_ids:
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head binding outcome weights incomplete")
    for oid in outcome_ids:
        items = by_outcome[oid]
        total = float(sum(float(item["caseWeight"]) for item in items))
        expected_weight = 1.0 / float(len(items))
        if abs(total - 1.0) > 1e-9:
            raise mr.ConsumerEvidenceError(
                "invalid_count_case_binding",
                f"count-head outcome {oid} case weights do not sum to one")
        if any(abs(float(item["caseWeight"]) - expected_weight) > 1e-12
               for item in items):
            raise mr.ConsumerEvidenceError(
                "invalid_count_case_binding",
                f"count-head outcome {oid} weights are not recomputed equally "
                "over eligible origins")
        recorded = weights[oid]
        if not isinstance(recorded, dict) or \
                abs(float(recorded.get("weightSum", -1.0)) - 1.0) > 1e-9 or \
                int(recorded.get("origins", -1)) != len(items) or \
                recorded.get("caseIds") != sorted(
                    str(item["caseId"]) for item in items) or \
                not recorded.get("weightSumEqualsOne") or \
                not recorded.get("allOriginsWeightedEqually"):
            raise mr.ConsumerEvidenceError(
                "invalid_count_case_binding",
                f"count-head outcome {oid} weight provenance disagrees")
    if binding.get("allOutcomeWeightSumsOne") is not True:
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head binding does not certify recomputed outcome weights")
    if binding.get("featureVersion") != fit_manifest.get("featureVersion"):
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head binding featureVersion disagrees with fitManifest")
    if binding.get("scoringWeightsSha256") != canonical_sha256(
            binding.get("scoringWeights") or {}):
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head binding scoring weights hash mismatch")
    if binding.get("evidenceDispositionSha256") != canonical_sha256(
            binding.get("evidenceDisposition") or {}):
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head binding evidence disposition hash mismatch")
    manifest_authoritative = bool(fit_manifest.get("authoritative"))
    if bool(binding.get("authoritative")) != manifest_authoritative:
        raise mr.ConsumerEvidenceError(
            "invalid_count_case_binding",
            "count-head binding authority disagrees with fitManifest")
    disposition = binding.get("evidenceDisposition") or {}
    if bool(binding.get("syntheticOnly")) and manifest_authoritative:
        raise mr.ConsumerEvidenceError(
            "synthetic_real_evidence_conflict",
            "fixture/diagnostic count-head binding cannot be authoritative")
    if manifest_authoritative and (
            disposition.get("syntheticOnly") is True
            or disposition.get("fixtureOnly") is True
            or disposition.get("diagnosticOnly") is True
            or disposition.get("structuralValidationOnly") is True
            or disposition.get("authoritativeEligible") is False
            or disposition.get("markerCount", 0)):
        raise mr.ConsumerEvidenceError(
            "synthetic_real_evidence_conflict",
            "count-head fit manifest claims authority with fixture/diagnostic "
            "evidence disposition")
    if model is not None:
        if binding.get("featureColumnsSha256") != mf.feature_columns_sha256(
                getattr(model, "feature_columns", [])):
            raise mr.ConsumerEvidenceError(
                "invalid_count_case_binding",
                "count-head binding feature columns hash disagrees with model")
        model_scoring_version = model_module.scoring_version(
            getattr(model, "scoring_weights", {}) or {})
        if binding.get("scoringVersion") != model_scoring_version:
            raise mr.ConsumerEvidenceError(
                "invalid_count_case_binding",
                "count-head binding scoring version disagrees with model")
    if isinstance(payload, dict):
        if payload.get("featureColumnsSha256") not in (None, "") and \
                payload.get("featureColumnsSha256") != binding.get(
                    "featureColumnsSha256"):
            raise mr.ConsumerEvidenceError(
                "invalid_count_case_binding",
                "count-head binding feature columns hash disagrees with payload")
        if payload.get("scoringVersion") not in (None, "") and \
                payload.get("scoringVersion") != binding.get("scoringVersion"):
            raise mr.ConsumerEvidenceError(
                "invalid_count_case_binding",
                "count-head binding scoring version disagrees with payload")
    if require_authoritative and (
            not manifest_authoritative or not binding.get("authoritative")):
        raise mr.ConsumerEvidenceError(
            "non_authoritative_fit",
            "count-head artifact is diagnostic/fixture or non-authoritative "
            "and cannot satisfy an authoritative point-in-time gate")
    return binding


def fit_fold_count_head(
        *, fold_spec, cases, outcomes, revision_store=None,
        exposure_fixtures=None, feature_columns=None,
        feature_level=DEFAULT_FEATURE_LEVEL,
        scoring_weights=None, seed=mc.MODEL_SEED,
        hgb_params=None, hgb_grid=None, tune_hgb=True,
        shape_grid=mc.SHAPE_GRID,
        earlier_oof_folds=DEFAULT_EARLIER_OOF_FOLDS,
        exposure_samples=DEFAULT_EXPOSURE_SAMPLES,
        exposure_fallback="generated_pregame",
        require_authoritative=True, require_input_provenance=True,
        include_provisional_diagnostic=False,
        opportunity_min_rows=DEFAULT_OPPORTUNITY_MIN_ROWS,
        opportunity_evidence=None,
        opportunity_source_verifier=None,
        synthetic_only=False, execution_timestamp=None,
        snapshot=None, progress=None,
        validation_mode="production", source_verifier=None):
    """Fit one fold-specific count head on strictly earlier evidence."""
    scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    if validation_mode not in EVIDENCE_VALIDATION_MODES:
        raise ValueError(
            f"unsupported evidence validation mode {validation_mode!r}; "
            f"expected one of {list(EVIDENCE_VALIDATION_MODES)}")
    if include_provisional_diagnostic and require_authoritative:
        raise ValueError(
            "include_provisional_diagnostic requires "
            "require_authoritative=False; provisional unverified-discipline "
            "outcomes are never authoritative training evidence")
    scoring_version = model_module.scoring_version(scoring_weights)
    columns = mc.resolve_feature_columns(
        feature_columns, feature_level=feature_level)
    fold_spec = dict(fold_spec or {})
    if not fold_spec.get("staticFitCutoff"):
        fold_plan = fold_static_fit_cutoff(cases, fold_spec)
        fold_spec.update(fold_plan)
    cutoff_value = replay.resolve_cutoff(
        fold_spec["staticFitCutoff"], label="fold static fit cutoff")["value"]
    cutoff_res = replay.resolve_cutoff(
        cutoff_value, label="fold static fit cutoff")
    if fold_spec.get("earliestValidationOrigin"):
        if not replay.cutoff_precedes_origin(
                cutoff_value, fold_spec["earliestValidationOrigin"]):
            raise CountOOFBlockerError(
                "fold static fit cutoff is not strictly before earliest "
                "validation origin",
                code="fold_cutoff_leakage",
                details={"fold": fold_spec.get("fold"),
                         "staticFitCutoff": cutoff_value,
                         "earliestValidationOrigin": fold_spec.get(
                             "earliestValidationOrigin")})
    diagnostic_fixture_fallback = bool(
        synthetic_only and revision_store is None and snapshot is None
        and any(
            isinstance(outcome, dict)
            and outcome.get("revisionKnownFrom") not in (None, "")
            for outcome in (outcomes.values()
                            if isinstance(outcomes, dict) else outcomes)))
    snapshot_require_authoritative = bool(
        require_authoritative and not diagnostic_fixture_fallback)
    raw_outcome_map = _outcome_map(outcomes)
    evidence_document = {
        "cases": list(cases or []),
        "outcomes": [raw_outcome_map[oid] for oid in sorted(raw_outcome_map)],
    }
    exposure_evidence = _c19b_exposure_evidence_document(exposure_fixtures)
    if exposure_evidence:
        evidence_document["exposureEvidence"] = exposure_evidence
    requested_real = bool(
        require_authoritative and not synthetic_only
        and validation_mode == "production")
    requested_evidence_kind = (
        "real" if requested_real else
        "contract_fixture" if validation_mode == "contract_fixture" else
        "synthetic_fixture" if synthetic_only else
        "diagnostic_fixture")
    disposition = _c19b_inspect_evidence(
        evidence_document,
        requested_evidence_kind=requested_evidence_kind,
        context=f"A09c fold {fold_spec.get('fold')} count fit evidence",
        validation_mode=validation_mode,
        source_verifier=source_verifier if requested_real else None)
    if requested_real and not disposition.get("authoritativeEligible"):
        blocker_codes = list(disposition.get("blockerCodes") or [])
        marker_present = bool(
            disposition.get("markerCount") or disposition.get("fixtureOnly")
            or disposition.get("syntheticOnly")
            or disposition.get("structuralValidationOnly"))
        code = ("synthetic_real_evidence_conflict" if marker_present
                else (blocker_codes[0] if blocker_codes
                      else "non_authoritative_fit_evidence"))
        raise CountOOFBlockerError(
            f"fold {fold_spec.get('fold')}: count fit requires authoritative "
            f"real evidence; {code}",
            code=code,
            details={
                "fold": fold_spec.get("fold"),
                "staticFitCutoff": cutoff_value,
                "evidenceDisposition": _json_clean(disposition),
                "expectedInputs": list(AUTHORITATIVE_INPUT_REQUIREMENTS),
            })
    effective_authoritative = bool(
        requested_real and disposition.get("authoritativeEligible"))
    diagnostic_fixture_mode = not effective_authoritative
    if snapshot is None:
        snapshot = resolve_training_label_snapshot(
            outcomes, cutoff=cutoff_value,
            revision_store=revision_store,
            scoring_weights=scoring_weights,
            require_authoritative=snapshot_require_authoritative,
            include_provisional_diagnostic=include_provisional_diagnostic)
    rows, included_cases, row_summary = _select_training_rows(
        cases, outcomes, snapshot, cutoff=cutoff_value,
        feature_columns=columns, scoring_weights=scoring_weights,
        require_authoritative=snapshot_require_authoritative,
        require_input_provenance=require_input_provenance,
        include_provisional_diagnostic=include_provisional_diagnostic,
        opportunity_min_rows=opportunity_min_rows,
        opportunity_evidence=opportunity_evidence,
        opportunity_source_verifier=opportunity_source_verifier,
        synthetic_only=synthetic_only,
        validation_mode=validation_mode,
        source_verifier=source_verifier,
        diagnostic_fixture=diagnostic_fixture_mode,
        evidence_disposition=disposition)
    if not rows:
        raise CountOOFBlockerError(
            f"fold {fold_spec.get('fold')}: no eligible strictly earlier "
            + ("authoritative training rows" if effective_authoritative
               else "diagnostic training rows"),
            code="no_eligible_training_rows",
            details={
                "fold": fold_spec.get("fold"),
                "staticFitCutoff": cutoff_value,
                "evidenceDisposition": _json_clean(disposition),
                "rowSummary": _json_clean(row_summary),
                "expectedInputs": list(AUTHORITATIVE_INPUT_REQUIREMENTS),
            })
    base_params = mc._hgb_params(hgb_params)
    if tune_hgb:
        grid = tuple(hgb_grid or mc.HGB_TUNING_GRID)
    else:
        grid = ({"max_leaf_nodes": base_params.get("max_leaf_nodes"),
                 "min_samples_leaf": base_params.get("min_samples_leaf")},)
    tuning, tuning_extra = run_earlier_oof_tuning(
        rows, columns=columns, fold_cutoff=cutoff_value,
        scoring_weights=scoring_weights, seed=int(seed),
        base_params=base_params, hgb_grid=grid, shape_grid=shape_grid,
        earlier_oof_folds=earlier_oof_folds,
        exposure_fixtures=exposure_fixtures,
        exposure_samples=exposure_samples,
        exposure_fallback=exposure_fallback, progress=progress)
    selected_params = dict(tuning["selectedHgbParams"])
    selected_params.setdefault("loss", "poisson")
    selected_params.setdefault("early_stopping", False)
    dispersion_config = tuning["dispersionConfig"]
    fallback_by_stat = dict(tuning["fallbackByStat"])
    model = FoldCountHeadModel(
        feature_level=feature_level, feature_columns=columns,
        hgb_params=selected_params, dispersion_config=dispersion_config,
        seed=int(seed), tuning_metadata=tuning,
        opportunity_min_rows=opportunity_min_rows,
        fold=fold_spec.get("fold"), fold_spec=fold_spec,
        synthetic_only=synthetic_only)
    model.feature_columns = columns
    model.scoring_weights = dict(scoring_weights)
    model.training_cutoff = cutoff_value
    model.static_fit_cutoff = cutoff_value
    model.fold_evidence = {
        "fold": fold_spec.get("fold"),
        "foldPlanVersion": FOLD_PLAN_VERSION,
        "staticFitCutoff": cutoff_value,
        "staticFitCutoffBoundary": cutoff_res["boundary"],
        "validationStart": fold_spec.get("validationStart"),
        "validationEnd": fold_spec.get("validationEnd"),
        "trainEnd": fold_spec.get("trainEnd"),
        "earliestValidationOrigin": fold_spec.get("earliestValidationOrigin"),
    }
    model._fit_execution_timestamp = execution_timestamp or _utc_now()
    model.fitted = False
    model.models = {}
    model.modes = {stat: "unfitted" for stat in STATS}
    model.stat_metadata = {}
    model.opportunity_heads = {}
    model.opportunity_metadata = {}
    opportunity_summary = row_summary["opportunity"]
    consumption_ledger = row_summary.get("opportunityConsumedLedger")
    model.opportunity_ledger = copy.deepcopy(consumption_ledger)
    model.opportunity_ledger_binding = copy.deepcopy(
        opportunity_summary.get("ledgerBinding"))
    model.opportunity_evidence_kind = opportunity_summary.get("evidenceKind")
    model.opportunity_authority = bool(
        opportunity_summary.get("opportunityAuthority"))
    model.opportunity_ledger_validated = True
    model.opportunity_authority_claimed = bool(model.opportunity_authority)
    model.opportunity_authority_verified = bool(model.opportunity_authority)
    model.opportunity_authority_reason = None
    model.opportunity_summary_data = copy.deepcopy(opportunity_summary)
    model.trained_rows = len(rows)
    model.validation_window = {
        "validationStart": fold_spec.get("validationStart"),
        "validationEnd": fold_spec.get("validationEnd"),
        "trainEnd": fold_spec.get("trainEnd"),
        "staticFitCutoff": cutoff_value,
        "staticFitCutoffBoundary": cutoff_res["boundary"],
        "earliestValidationOrigin": fold_spec.get("earliestValidationOrigin"),
    }
    roles = [row["role"] for row in rows]
    minutes = np.asarray([row["minutes"] for row in rows], dtype=float)
    weights = np.asarray([row["caseWeight"] for row in rows], dtype=float)
    counts = np.stack([row["counts"] for row in rows], axis=0)
    model.role_prior = mc.RolePooledGammaPoisson.from_arrays(
        roles, minutes, weights, counts, cutoff=cutoff_value)
    features = mc.feature_matrix([row["case"] for row in rows], columns)
    model.opportunity_table_available = bool(
        opportunity_summary.get("tableAvailable"))
    model.rare_event_calibration = copy.deepcopy(
        tuning.get("rareEventCalibration") or {})
    model.dispersion_protocol = copy.deepcopy(
        (tuning.get("protocol") or {}))
    for stat_index, stat in enumerate(STATS):
        stat_counts = counts[:, stat_index]
        stat_minutes = minutes
        stat_weights = weights
        raw_total = float(stat_counts.sum())
        weighted_total = float(np.sum(stat_weights * stat_counts))
        weighted_minutes = float(np.sum(stat_weights * stat_minutes))
        zero_target = bool(len(stat_counts) == 0 or raw_total <= 0)
        entry = {
            "stat": stat,
            "eligibleRows": int(len(stat_counts)),
            "trainingCountSum": raw_total,
            "trainingMinutes": float(stat_minutes.sum()),
            "weightedCountSum": weighted_total,
            "weightedMinutes": weighted_minutes,
            "weightedMeanRatePerMinute": (
                weighted_total / weighted_minutes if weighted_minutes > 0 else None),
            "rateTarget": "count / positive_minutes",
            "sampleWeightRule": "positive_minutes * caseWeight",
            "zeroTarget": zero_target,
            "selectedEarlierOofMode": fallback_by_stat.get(stat),
            "earlierOofComparison": copy.deepcopy(
                (tuning.get("fallbackComparison") or {}).get(stat)),
        }
        if zero_target:
            model.modes[stat] = "role_pooled_prior"
            entry.update({
                "hgbFitted": False,
                "reason": "zero_training_target_role_pooled_prior",
                "fallback": True,
                "fallbackReason": "zero_training_target_role_pooled_prior",
            })
        elif fallback_by_stat.get(stat) == "role_pooled_prior":
            model.modes[stat] = "role_pooled_prior"
            entry.update({
                "hgbFitted": False,
                "reason": "earlier_oof_log_score_role_pooled_fallback",
                "fallback": True,
                "fallbackReason": "earlier_oof_log_score_role_pooled_fallback",
            })
        else:
            targets = stat_counts / stat_minutes
            sample_weight = stat_minutes * stat_weights
            estimator = mc._fit_poisson_hgb(
                features, targets, sample_weight, selected_params,
                seed=int(seed))
            model.models[stat] = estimator
            model.modes[stat] = "boosted_poisson"
            entry.update({
                "hgbFitted": True,
                "reason": None,
                "fallback": False,
                "fallbackReason": None,
            })
        model.stat_metadata[stat] = entry
        _fit_strict_opportunity_head(
            model, stat, rows, features, selected_params, int(seed),
            opportunity_min_rows, opportunity_summary)

    used_outcome_ids = sorted({row["outcomeId"] for row in rows})
    fit_snapshot = _filter_snapshot_for_fit_manifest(snapshot, used_outcome_ids)
    if include_provisional_diagnostic and not require_authoritative:
        fit_snapshot = dict(fit_snapshot)
        inputs = list(fit_snapshot.get("inputs") or [])
        inputs.append({
            "source": "provisional_diagnostic_outcome_labels",
            "revisionId": "provisional-diagnostic:" + canonical_sha256(
                sorted(row_summary.get("provisionalSummaryOnlyOutcomeIds") or [])),
            "availableAt": cutoff_res["latestAllowedInputAvailability"],
            "evidenceQuality": "date_level_approximation",
            "dateOnly": False,
            "role": "diagnostic_provisional_label_cohort",
        })
        fit_snapshot["inputs"] = inputs
        fit_snapshot["authoritative"] = False
        fit_snapshot["diagnosticOnly"] = True
    if diagnostic_fixture_mode:
        fit_snapshot = dict(fit_snapshot)
        inputs = list(fit_snapshot.get("inputs") or [])
        inputs.append(_c19b_evidence_diagnostic_input(disposition))
        fit_snapshot["inputs"] = inputs
        fit_snapshot["authoritative"] = False
        fit_snapshot["diagnosticOnly"] = True
        if not fit_snapshot.get("syntheticOnly"):
            fit_snapshot["syntheticOnly"] = bool(
                disposition.get("syntheticOnly")
                or disposition.get("fixtureOnly"))
    training_binding = _c19b_build_training_binding(
        rows, included_cases, snapshot=snapshot, cutoff_res=cutoff_res,
        columns=columns, scoring_weights=scoring_weights, model=model,
        row_summary=row_summary, disposition_summary=disposition,
        authoritative=effective_authoritative,
        validation_mode=validation_mode,
        exposure_fixtures=exposure_fixtures)
    fit_manifest = mr.build_corrected_fit_manifest(
        fit_cutoff=cutoff_value, training_label_snapshot=fit_snapshot,
        training_cases=included_cases,
        label_source=revision_store,
        source_verifier=source_verifier,
        model_version=CANDIDATE_VERSION,
        calibration_version=DISPERSION_PROTOCOL_VERSION,
        preprocessing_version=DEFAULT_PREPROCESSING_VERSION,
        fit_type="retrospective_reconstruction",
        execution_timestamp=model._fit_execution_timestamp,
        artifact_cutoffs={role: cutoff_value
                          for role in replay.FIT_ARTIFACT_ROLES},
        calibration_information_cutoff=cutoff_value,
        feature_version=mf.FEATURE_VERSION,
        scoring_weights=scoring_weights)
    fit_manifest = dict(fit_manifest)
    binding_sha = canonical_sha256(training_binding)
    fit_manifest.update({
        "evidenceDisposition": _json_clean(disposition),
        "evidenceKind": (
            str(disposition.get("evidenceKind") or "unspecified")),
        "syntheticOnly": bool(
            disposition.get("syntheticOnly")
            or disposition.get("fixtureOnly") or not effective_authoritative),
        "notRealEvidence": bool(not effective_authoritative),
        "diagnosticOnly": bool(not effective_authoritative),
        "fixtureOnly": bool(disposition.get("fixtureOnly")),
        "contractFixtureOnly": bool(disposition.get("contractFixtureOnly")),
        "structuralValidationOnly": bool(
            disposition.get("structuralValidationOnly")),
        "markerNames": list(disposition.get("markerNames") or []),
        "blockerCodes": list(disposition.get("blockerCodes") or []),
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "countHeadTrainingBinding": training_binding,
        "countHeadTrainingBindingSha256": binding_sha,
    })
    try:
        fit_manifest = replay.validate_fit_manifest(
            fit_manifest, context="A09c fold count fit manifest",
            require_authoritative=bool(effective_authoritative))
    except ValueError as error:
        raise CountOOFBlockerError(
            f"fold {fold_spec.get('fold')}: fit manifest authoritativeness "
            f"gate failed: {error}",
            code="non_authoritative_fit_evidence",
            details={"fold": fold_spec.get("fold"),
                     "staticFitCutoff": cutoff_value,
                     "error": str(error),
                     "evidenceDisposition": _json_clean(disposition),
                     "rowSummary": _json_clean(row_summary)}) from error
    if consumption_ledger is not None:
        fit_manifest["opportunityConsumedLedger"] = copy.deepcopy(
            consumption_ledger)
        fit_manifest["opportunityConsumedLedgerSha256"] = (
            consumption_ledger.get("ledgerSha256"))
        fit_manifest["opportunityEvidenceKind"] = opportunity_summary.get(
            "evidenceKind")
        fit_manifest["opportunityAuthority"] = bool(
            opportunity_summary.get("opportunityAuthority"))
        fit_manifest = replay.validate_fit_manifest(
            fit_manifest, context="A09c fold count fit manifest with C20 "
            "opportunity consumed-source ledger",
            require_authoritative=bool(effective_authoritative))
    model.fit_manifest = fit_manifest
    model.training_binding = training_binding
    model._artifact_available_at = None
    model.artifact_authoritative = bool(
        effective_authoritative and fit_manifest.get("authoritative")
        and not synthetic_only and not diagnostic_fixture_mode)
    model.synthetic_only = bool(
        synthetic_only or disposition.get("syntheticOnly")
        or disposition.get("fixtureOnly"))
    model.evidence_kind = (
        SYNTHETIC_EVIDENCE_KIND if synthetic_only else
        (str(disposition.get("evidenceKind"))
         if disposition.get("evidenceKind") in (
             "contract_fixture", "synthetic_fixture", "diagnostic_fixture")
         and not effective_authoritative else
         (AUTHORITATIVE_EVIDENCE_KIND
          if model.artifact_authoritative else
          "diagnostic_non_authoritative_fold_oof")))
    model.artifact_flags = {
        "syntheticOnly": bool(model.synthetic_only),
        "notRealEvidence": bool(not model.artifact_authoritative),
        "diagnosticOnly": bool(not model.artifact_authoritative),
        "notRealOof": bool(model.synthetic_only),
        "realOofClaim": bool(model.artifact_authoritative),
        "authoritative": model.artifact_authoritative,
        "authoritativeEligible": bool(model.artifact_authoritative),
        "evidenceKind": model.evidence_kind,
        "c02EvidenceKind": str(disposition.get("evidenceKind")),
        "fixtureOnly": bool(disposition.get("fixtureOnly")),
        "contractFixtureOnly": bool(disposition.get("contractFixtureOnly")),
        "structuralValidationOnly": bool(
            disposition.get("structuralValidationOnly")),
        "validationMode": validation_mode,
        "markerNames": list(disposition.get("markerNames") or []),
        "blockerCodes": list(disposition.get("blockerCodes") or []),
        "fitManifestAuthoritative": bool(fit_manifest.get("authoritative")),
        "countHeadTrainingBindingSha256": binding_sha,
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "laterFoldOrValidationOutcomesUsedForFit": False,
        "reservedDiagnosticUsed": False,
    }
    model.evidence_disposition = copy.deepcopy(disposition)
    model.training_metadata = {
        "featureColumns": list(columns),
        "featureLevel": feature_level,
        "featureColumnsSha256": mf.feature_columns_sha256(columns),
        "hgbParams": _json_clean(selected_params),
        "rolePrior": model.role_prior.metadata(),
        "statTraining": _json_clean(model.stat_metadata),
        "opportunity": copy.deepcopy(opportunity_summary),
        "opportunityTableAvailable": bool(
            opportunity_summary.get("tableAvailable")),
        "opportunityLedgerBinding": copy.deepcopy(
            opportunity_summary.get("ledgerBinding")),
        "opportunityLedgerSha256": opportunity_summary.get("ledgerSha256"),
        "opportunityEvidenceKind": opportunity_summary.get("evidenceKind"),
        "opportunityAuthority": bool(
            opportunity_summary.get("opportunityAuthority")),
        "opportunityAvailableByStat": {
            stat: bool((model.opportunity_metadata.get(stat) or {}).get(
                "available")) for stat in STATS},
        "rareEventCalibration": copy.deepcopy(model.rare_event_calibration),
        "dispersionProtocol": copy.deepcopy(model.dispersion_protocol),
        "excludedOutcomeReasons": copy.deepcopy(
            row_summary.get("outcomeExclusionReasons") or {}),
        "excludedCaseReasons": copy.deepcopy(
            row_summary.get("caseExclusionReasons") or {}),
        "foldMembership": {
            "fold": fold_spec.get("fold"),
            "staticFitCutoff": cutoff_value,
            "staticFitCutoffBoundary": cutoff_res["boundary"],
            "validationStart": fold_spec.get("validationStart"),
            "validationEnd": fold_spec.get("validationEnd"),
            "trainEnd": fold_spec.get("trainEnd"),
            "earliestValidationOrigin": fold_spec.get("earliestValidationOrigin"),
            "includedOutcomeIds": used_outcome_ids,
            "includedOutcomeIdsSha256": canonical_sha256(used_outcome_ids),
            "includedCaseIdsSha256": row_summary["includedCaseIdsSha256"],
            "includedOutcomeCount": row_summary["includedOutcomeCount"],
            "includedCaseCount": row_summary["includedCaseCount"],
            "includedCaseIds": list(training_binding["selectedCaseIds"]),
            "includedAuthoritativeCaseCount": row_summary[
                "includedAuthoritativeCaseCount"],
            "includedDiagnosticCaseCount": row_summary[
                "includedDiagnosticCaseCount"],
            "includedAuthoritativeOutcomeCount": row_summary[
                "includedAuthoritativeOutcomeCount"],
            "includedDiagnosticOutcomeCount": row_summary[
                "includedDiagnosticOutcomeCount"],
            "authoritativeSelection": row_summary["authoritativeSelection"],
            "diagnosticFixtureMode": row_summary["diagnosticFixtureMode"],
            "fixtureMarkers": row_summary["fixtureMarkers"],
            "trainingBindingVersion": C19B_BINDING_VERSION,
            "trainingBindingSha256": binding_sha,
            "selectedCaseDataSha256": training_binding[
                "selectedCaseDataSha256"],
            "selectedCaseIdsSha256": training_binding["selectedCaseIdsSha256"],
            "outcomeDataSha256": training_binding["outcomeDataSha256"],
            "sourceRevisionEntriesSha256": training_binding[
                "sourceRevisionEntriesSha256"],
            "labelSnapshotSha256": training_binding["labelSnapshotSha256"],
            "labelSnapshotDataSha256": training_binding[
                "labelSnapshotDataSha256"],
            "caseScopeReasons": row_summary["caseScopeReasons"],
            "duplicateCaseCount": row_summary["duplicateCaseCount"],
            "evidenceDisposition": copy.deepcopy(disposition),
            "outcomeWeightRule": row_summary["outcomeWeightRule"],
            "allOutcomeWeightSumsOne": row_summary["allOutcomeWeightSumsOne"],
            "provisionalDisciplineExcludedCount": row_summary[
                "provisionalDisciplineExcludedCount"],
            "provisionalSummaryOnlyOutcomeIdsSha256": row_summary[
                "provisionalSummaryOnlyOutcomeIdsSha256"],
            "diagnosticCohortExcludedFromPrimary": True,
            "sourceSnapshotSha256": row_summary["snapshot"].get("snapshotSha256"),
            "sourceSnapshotAuthoritative": row_summary["snapshot"].get(
                "authoritative"),
            "sourceSnapshotMaxInputAvailability": row_summary["snapshot"].get(
                "maxInputAvailability"),
            "trainingDateRange": row_summary["dateRange"],
            "outcomeExclusionReasons": row_summary["outcomeExclusionReasons"],
            "caseExclusionReasons": row_summary["caseExclusionReasons"],
        },
        "trainedRows": len(rows),
        "trainingCutoff": cutoff_value,
        "scoringVersion": scoring_version,
        "scoringWeights": _json_clean(scoring_weights),
        "candidateId": CANDIDATE_ID,
        "candidateVersion": CANDIDATE_VERSION,
        "moduleVersion": MODULE_VERSION,
        "foldArtifactVersion": FOLD_ARTIFACT_VERSION,
        "earlierOofObservationCounts": tuning_extra[
            "earlierOofCaseObservationCounts"],
        "earlierOofSplitMeta": tuning_extra["earlierOofSplitMeta"],
        "fitManifestAuthoritative": bool(fit_manifest.get("authoritative")),
        "fitManifestMaxInputAvailability": fit_manifest.get(
            "maxInputAvailability"),
        "fitManifestInputCount": len(fit_manifest.get("inputs") or []),
        "evidenceDisposition": copy.deepcopy(disposition),
        "evidenceKind": model.evidence_kind,
        "authoritative": bool(model.artifact_authoritative),
        "diagnosticOnly": bool(not model.artifact_authoritative),
        "countHeadTrainingBindingSha256": binding_sha,
    }
    model.source_versions = _json_clean({
        "featureVersion": mf.FEATURE_VERSION,
        "featureContractVersion": mf.CORRECTED_FEATURE_CONTRACT_VERSION,
        "countsModuleVersion": MODULE_VERSION,
        "a09cModuleVersion": MODULE_VERSION,
        "foldArtifactVersion": FOLD_ARTIFACT_VERSION,
        "dispersionProtocolVersion": DISPERSION_PROTOCOL_VERSION,
        "tuningVersion": TUNING_VERSION,
        "candidateVersion": CANDIDATE_VERSION,
        "scoringVersion": scoring_version,
        "foldPlanVersion": FOLD_PLAN_VERSION,
        "scoringLineModule": "scoring_line",
        "predictionContractVersion": mpc.CONTRACT_VERSION,
        "countCaseBindingVersion": C19B_BINDING_VERSION,
        "countCaseSelectionContractVersion": C19B_SELECTION_CONTRACT_VERSION,
        "evidenceKindValidatorVersion": getattr(
            _c19b_mek, "EVIDENCE_KIND_VALIDATOR_VERSION",
            "ml-evidence-kind-1-c19b-compat"),
        "inputProvenanceVersion": getattr(
            mf, "INPUT_PROVENANCE_VERSION", None),
        "sourceRequirementContractVersion": getattr(
            mf, "SOURCE_REQUIREMENT_CONTRACT_VERSION", None),
        "caseFeatureRowContractVersion": getattr(
            mf, "CASE_FEATURE_ROW_VERSION", None),
    })
    model.fitted = True
    return model


# ---------------------------------------------------------------------------
# Fold artifact model (experimental/inactive consumer of A09a shared minutes)
class FoldCountHeadModel(mc.CountHeadModel):
    """Corrected fold-specific non-shooting count head model/artifact."""

    candidateId = CANDIDATE_ID
    candidateVersion = CANDIDATE_VERSION
    outputKind = OUTPUT_KIND
    artifactKind = ARTIFACT_KIND

    def __init__(self, *, feature_level=DEFAULT_FEATURE_LEVEL,
                 feature_columns=None, hgb_params=None,
                 dispersion_config=None, seed=mc.MODEL_SEED,
                 tuning_metadata=None,
                 opportunity_min_rows=DEFAULT_OPPORTUNITY_MIN_ROWS,
                 fold=None, fold_spec=None, synthetic_only=False,
                 exposure_by_case=None):
        super().__init__(
            feature_level=feature_level, feature_columns=feature_columns,
            hgb_params=hgb_params, dispersion_config=dispersion_config,
            seed=seed, tuning_metadata=tuning_metadata,
            opportunity_min_rows=opportunity_min_rows)
        self.candidateId = CANDIDATE_ID
        self.candidateVersion = CANDIDATE_VERSION
        self.moduleVersion = MODULE_VERSION
        self.fold = fold
        self.fold_spec = copy.deepcopy(fold_spec or {})
        self.validation_window = {}
        self.static_fit_cutoff = None
        self.exposure_by_case = dict(exposure_by_case or {})
        self.allow_generated_exposure_fallback = False
        self.synthetic_only = bool(synthetic_only)
        self.artifact_authoritative = False
        self.evidence_kind = None
        self.artifact_flags = {}
        self.opportunity_table_available = False
        self.rare_event_calibration = {}
        self.dispersion_protocol = {}
        self.fold_evidence = {}
        self.artifact_manifest_ref = None
        self.artifact_available_at = None
        self.evidence_disposition = {}
        self.training_binding = None
        self._evidence_source_verifier = None

    def _normalize_dispersion(self, config):
        normalized = super()._normalize_dispersion(config)
        if isinstance(config, dict) and config:
            raw_stats = config.get("stats", config)
            if isinstance(raw_stats, dict):
                for stat in STATS:
                    raw = raw_stats.get(stat, {})
                    if not isinstance(raw, dict):
                        continue
                    entry = normalized["stats"].setdefault(stat, {})
                    for key, value in raw.items():
                        if key in ("pooledShape", "groupShapes",
                                   "selectionMethod", "lossByShape",
                                   "selectedGroupCounts", "shrinkWeight",
                                   "minGroupWeight"):
                            continue
                        entry[key] = _json_clean(value)
            for key, value in config.items():
                if key not in ("grid", "stats"):
                    normalized[key] = _json_clean(value)
        return normalized

    def component_descriptor(self):
        """Bundle-level component descriptor for A09d/A10 composition."""
        scoring_version = (model_module.scoring_version(self.scoring_weights)
                           if self.scoring_weights else None)
        fit_sha = (canonical_sha256(self.fit_manifest)
                   if isinstance(self.fit_manifest, dict) else None)
        return _json_clean({
            "bundleVersion": "part2-task8-component-bundle-2",
            "componentId": (
                f"a09c_counts_fold_{self.fold}"
                if self.fold is not None else "a09c_counts_fold"),
            "componentVersion": CANDIDATE_VERSION,
            "componentRole": "non_shooting_counts",
            "sourceCandidateId": self.candidateId,
            "outputKind": self.outputKind,
            "fold": self.fold,
            "foldArtifactVersion": FOLD_ARTIFACT_VERSION,
            "trainingCutoff": self.training_cutoff,
            "staticFitCutoff": self.static_fit_cutoff,
            "validationWindow": copy.deepcopy(self.validation_window),
            "fitManifest": copy.deepcopy(self.fit_manifest),
            "fitManifestSha256": fit_sha,
            "countHeadTrainingBindingSha256": (
                (self.fit_manifest or {}).get(
                    "countHeadTrainingBindingSha256")),
            "evidenceDisposition": copy.deepcopy(
                self.evidence_disposition or
                (self.fit_manifest or {}).get("evidenceDisposition") or {}),
            "featureVersion": mf.FEATURE_VERSION,
            "featureColumns": list(self.feature_columns),
            "featureColumnsSha256": mf.feature_columns_sha256(
                self.feature_columns),
            "scoringVersion": scoring_version,
            "scoringWeights": _json_clean(self.scoring_weights),
            "sourceVersions": _json_clean(self.source_versions),
            "outOfFold": True,
            "syntheticOnly": bool(self.synthetic_only),
            "notRealOof": bool(self.synthetic_only),
            "artifactFlags": copy.deepcopy(self.artifact_flags),
            "modes": dict(self.modes),
            "dispersion": _json_clean(self.dispersion),
            "opportunitySummary": _json_clean(self.opportunity_summary()),
            "opportunityTableAvailable": bool(
                self.opportunity_table_available),
            "rareEventCalibration": _json_clean(self.rare_event_calibration),
            "provenance": {
                "fittedStrictlyEarlierOnly": True,
                "validationOutcomesUsedForFit": False,
                "laterFoldOutcomesUsed": False,
                "sharedMinutesRequired": True,
                "perMinuteFallbackRetained": True,
                "syntheticOnly": bool(self.synthetic_only),
                "notRealOof": bool(self.synthetic_only),
            },
        })

    # -- evidence/validation ------------------------------------------------
    def _validate_prediction_evidence(self, case):
        try:
            mf.validate_feature_case(case)
        except (TypeError, ValueError) as error:
            raise mr.ConsumerEvidenceError(
                "invalid_evidence", str(error)) from error
        try:
            origin_for_universe = replay.canonical_origin(case.get("origin"))
        except (TypeError, ValueError) as error:
            raise mr.ConsumerEvidenceError(
                "invalid_origin", str(error)) from error
        universe_invalid, universe_status, universe_check = \
            _c19b_universe_validation(case, origin_for_universe)
        if universe_invalid:
            raise mr.ConsumerEvidenceError(
                "case_universe_invalid",
                "case origin-universe classification is invalid/missing: "
                f"status={universe_status}")
        prov = case.get("inputProvenance")
        if isinstance(prov, dict) and prov.get("inputs"):
            try:
                validation = mf.validate_case_input_provenance(
                    prov, origin=case.get("origin"),
                    require_authoritative=False, allow_diagnostic=True,
                    raise_on_leakage=True,
                    raise_on_non_authoritative=False, case=case)
            except (TypeError, ValueError) as error:
                reason = mr.classify_consumer_evidence_error(error)
                text = str(error).casefold()
                if "leakage" in text and "input" not in reason:
                    reason = "input_provenance_leakage"
                raise mr.ConsumerEvidenceError(
                    reason, str(error)) from error
            if not validation.get("eligible"):
                raise mr.ConsumerEvidenceError(
                    "invalid_evidence",
                    "case inputProvenance is ineligible at origin "
                    f"{case.get('origin')}: {validation.get('status')}")
        elif self.artifact_authoritative:
            raise mr.ConsumerEvidenceError(
                "missing_input_provenance",
                "authoritative count prediction requires case inputProvenance")
        case_fold = case.get("foldInfo", case.get("fold"))
        if isinstance(case_fold, dict):
            case_fold = case_fold.get("fold")
        if self.fold is not None and case_fold is not None:
            try:
                if int(case_fold) != int(self.fold):
                    raise mr.ConsumerEvidenceError(
                        "fold_violation",
                        f"case fold {case_fold!r} does not match artifact "
                        f"fold {self.fold!r}")
            except (TypeError, ValueError):
                pass
        if self.validation_window:
            target_day = str(case.get("targetDate", ""))[:10]
            start = self.validation_window.get("validationStart")
            end = self.validation_window.get("validationEnd")
            if start and end and target_day:
                if not (str(start)[:10] <= target_day <= str(end)[:10]):
                    raise mr.ConsumerEvidenceError(
                        "fold_violation",
                        f"case targetDate {target_day} is outside fold "
                        f"{self.fold} validation window {start}..{end}")
        evidence = super()._validate_prediction_evidence(case)
        ok_identity, identity_reason = _canonical_case_valid(case)
        if not ok_identity:
            raise mr.ConsumerEvidenceError(
                identity_reason or "invalid_case_identity",
                f"case canonical identity invalid at origin "
                f"{case.get('origin')}: {identity_reason}")
        ok_row_hash, row_digest, row_hash_reason = \
            _c19b_validate_feature_row_hash(case)
        if not ok_row_hash:
            raise mr.ConsumerEvidenceError(
                row_hash_reason or "case_feature_row_hash_mismatch",
                f"case feature row/hash invalid: {row_hash_reason}")
        binding = _c19b_validate_training_binding(
            self.fit_manifest, model=self,
            require_authoritative=bool(self.artifact_authoritative))
        if str(case.get("caseId")) in set(
                str(item) for item in (binding.get("selectedCaseIds") or [])):
            raise mr.ConsumerEvidenceError(
                "fit_case_membership_conflict",
                "prediction case is part of count-head training membership")
        scope_issues = _c19b_scope_issues(
            case, scoring_weights=self.scoring_weights)
        hard_scope = [item for item in scope_issues
                      if item != "non_authoritative_scoring_scope"]
        if hard_scope:
            raise mr.ConsumerEvidenceError(
                hard_scope[0],
                "case source scope violates count-head origin scope: "
                + ", ".join(hard_scope))
        if "non_authoritative_scoring_scope" in scope_issues and \
                self.artifact_authoritative:
            raise mr.ConsumerEvidenceError(
                "non_authoritative_scoring_scope",
                "authoritative count prediction rejects explicit/fallback "
                "scoring scope")
        model_scoring_version = model_module.scoring_version(
            self.scoring_weights or mr.PRIMARY_WEIGHTS)
        case_scoring = case.get("scoringVersion")
        if case_scoring not in (None, "") and \
                str(case_scoring) != str(model_scoring_version):
            raise mr.ConsumerEvidenceError(
                "scoring_version_mismatch",
                f"case scoringVersion {case_scoring!r} disagrees with count "
                f"head {model_scoring_version!r}")
        if self.artifact_authoritative and case_scoring in (None, ""):
            raise mr.ConsumerEvidenceError(
                "missing_scoring_version",
                "authoritative count prediction requires case scoringVersion")
        try:
            classifier = mr._classify_case_input(
                case, origin=case.get("origin"),
                allow_diagnostic=not self.artifact_authoritative)
        except (TypeError, ValueError) as error:
            raise mr.ConsumerEvidenceError(
                "invalid_input_provenance", str(error)) from error
        category = classifier.get("category")
        input_validation = classifier.get("inputValidation") or {}
        if category == "input_leakage":
            raise mr.ConsumerEvidenceError(
                "input_provenance_leakage",
                "case input provenance leaks after origin")
        if category == "case_universe_invalid":
            raise mr.ConsumerEvidenceError(
                "case_universe_invalid",
                "case origin-universe classification is invalid: "
                + ",".join(str(item) for item in
                           (classifier.get("universeReasons") or [])))
        if category == "input_provenance_invalid":
            raise mr.ConsumerEvidenceError(
                "invalid_input_provenance",
                "case input provenance is invalid: "
                + ",".join(str(item) for item in
                           (classifier.get("inputReasons") or [])))
        if category == "missing_input_provenance":
            raise mr.ConsumerEvidenceError(
                "missing_input_provenance",
                "case missing canonical input provenance")
        if category == "diagnostic_non_authoritative":
            if self.artifact_authoritative:
                if input_validation.get("missingRequiredSources"):
                    reason = "missing_required_input_sources"
                elif not classifier.get("inputEligibleAuthoritative"):
                    reason = "non_authoritative_input"
                else:
                    reason = "case_universe_ineligible"
                raise mr.ConsumerEvidenceError(
                    reason,
                    "authoritative count prediction requires authoritative "
                    f"case classification ({category}); reasons="
                    + ",".join(str(item) for item in (
                        classifier.get("rejectionReasons") or [])))
        elif category != "authoritative":
            raise mr.ConsumerEvidenceError(
                "invalid_input_provenance",
                f"unrecognized canonical case classification {category!r}")
        if self.artifact_authoritative and \
                case.get("featureRowDigest") in (None, ""):
            raise mr.ConsumerEvidenceError(
                "missing_case_feature_row_hash",
                "authoritative count prediction requires frozen featureRowDigest")
        case_markers = _c19b_collect_markers({"case": case})
        if case_markers and self.artifact_authoritative:
            raise mr.ConsumerEvidenceError(
                "synthetic_real_evidence_conflict",
                "authoritative count prediction rejects fixture/diagnostic "
                f"marked case; markers={case_markers[:5]}")
        artifact_disposition = (
            self.fit_manifest or {}).get("evidenceDisposition") or {}
        if self.artifact_authoritative and (
                artifact_disposition.get("syntheticOnly") is True
                or artifact_disposition.get("fixtureOnly") is True
                or artifact_disposition.get("diagnosticOnly") is True
                or artifact_disposition.get("structuralValidationOnly") is True
                or artifact_disposition.get("markerCount", 0)):
            raise mr.ConsumerEvidenceError(
                "synthetic_real_evidence_conflict",
                "authoritative count artifact carries fixture/diagnostic "
                "evidence disposition")
        if not isinstance(evidence, dict):
            evidence = {}
        evidence = dict(evidence)
        evidence.update({
            "caseId": case.get("caseId"),
            "outcomeId": case.get("outcomeId"),
            "canonicalCaseId": True,
            "featureRowDigest": row_digest,
            "caseEvidenceMarkers": case_markers,
            "caseEvidenceKind": (
                "synthetic_fixture" if case_markers else
                ("real_authoritative"
                 if category == "authoritative" and self.artifact_authoritative
                 else "diagnostic_non_authoritative")),
            "caseAuthority": category,
            "caseEligibleAuthoritative": bool(
                classifier.get("eligibleAuthoritative")),
            "caseUniverseCategory": classifier.get("universeCategory"),
            "caseInputCategory": classifier.get("inputCategory"),
            "caseRejectionReasons": list(
                classifier.get("rejectionReasons") or []),
            "trainingBindingSha256": self.fit_manifest.get(
                "countHeadTrainingBindingSha256"),
            "artifactEvidenceKind": self.evidence_kind,
            "artifactAuthoritative": bool(self.artifact_authoritative),
            "artifactEvidenceDisposition": copy.deepcopy(artifact_disposition),
        })
        return evidence

    # -- exposure resolution ------------------------------------------------
    def _override_zero_exposure(self, case, draw_count, seed):
        n = int(draw_count)
        case_id = str(case.get("caseId"))
        return {
            "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
            "fixtureVersion": "official-status-zero-internal-exposure-1",
            "caseId": case_id,
            "outcomeId": case["outcomeId"], "playerId": case["playerId"],
            "gameId": case["gameId"], "origin": case["origin"],
            "seed": int(seed), "drawCount": n,
            "gameMinutes": [0.0] * n,
            "regulationMinutes": [0.0] * n,
            "overtimeMinutes": [0.0] * n,
            "scenarioIds": [f"{case_id}::override::{i:04d}" for i in range(n)],
            "fallbackFlags": [False] * n,
            "sourceFlags": ["official_status_zero_override"] * n,
            "periodProfiles": None,
            "rng": {"algorithm": "numpy.random.Generator(PCG64)",
                    "seed": int(seed), "deterministic": True,
                    "stream": "official-status-zero"},
            "provenance": {"source": "official_status_zero_override",
                           "notSharedExposure": True},
        }

    def _resolve_exposure(self, case, exposure=None, *, draw_count=None,
                          seed=None, metadata=None):
        if exposure is not None:
            validate_shared_exposure_for_case(
                case, exposure, expected_draw_count=draw_count,
                require_authoritative=bool(self.artifact_authoritative))
            return exposure, "explicit_shared_exposure"
        if isinstance(metadata, dict):
            if metadata.get("exposure") is not None:
                candidate = metadata["exposure"]
                validate_shared_exposure_for_case(
                    case, candidate, expected_draw_count=draw_count,
                    require_authoritative=bool(self.artifact_authoritative))
                return candidate, "metadata_shared_exposure"
            by_case = metadata.get("exposureByCaseId")
            if isinstance(by_case, dict) and case.get("caseId") in by_case:
                candidate = by_case[case["caseId"]]
                validate_shared_exposure_for_case(
                    case, candidate, expected_draw_count=draw_count,
                    require_authoritative=bool(self.artifact_authoritative))
                return candidate, "metadata_case_exposure"
        if case.get("caseId") in self.exposure_by_case:
            candidate = self.exposure_by_case[case["caseId"]]
            validate_shared_exposure_for_case(
                case, candidate, expected_draw_count=draw_count,
                require_authoritative=bool(self.artifact_authoritative))
            return candidate, "model_case_exposure"
        if mc._is_status_override_case(case):
            n = int(draw_count) if draw_count is not None else 320
            return self._override_zero_exposure(
                case, n, int(seed if seed is not None
                             else mc.case_seed_for(case, self.scoring_weights))
            ), "official_status_zero_internal_exposure"
        if self.allow_generated_exposure_fallback:
            n = int(draw_count) if draw_count is not None else 320
            if seed is None:
                seed = case.get("seed", 0)
            generated = mc.generated_exposure_fixture(
                case, draw_count=n, seed=int(seed))
            return generated, "generated_pregame_exposure_fallback_not_a09a"
        raise MissingSharedExposureError(
            "fold count head inference requires A09a shared sampled minutes "
            "(shared exposure fixture); no independent minutes sampler is "
            "used by default",
            details={"caseId": case.get("caseId")})

    # -- per-stat prediction ------------------------------------------------
    def _predict_stat(self, stat, case, exposure_minutes, features_row,
                      features_available, seed):
        minutes = np.asarray(exposure_minutes, dtype=float)
        n = len(minutes)
        mode = self.modes.get(stat, "unfitted")
        if mode == "unfitted":
            raise ValueError("count head model is not fitted")
        opp_head = self.opportunity_heads.get(stat)
        opp_meta = self.opportunity_metadata.get(stat, {}) or {}
        opp_available = bool(opp_head is not None)
        head_guard_reason = None
        if opp_head is not None:
            allowed, head_guard_reason = self._opportunity_head_allowed(
                stat, opp_meta)
            if not allowed:
                opp_head = None
                opp_available = False
        opp_contract = od.contract_for(stat)
        stat_meta = {
            "mode": mode, "fallback": False, "fallbackReason": None,
            "denominator": "per_minute", "opportunityUsed": False,
            "opportunity_used": False,
            "opportunityAvailable": opp_available,
            "opportunity_available": opp_available,
            "opportunity_evidence_available_for_case": False,
            "per_minute_fallback": True,
            "opportunityFallbackReason": head_guard_reason,
            "opportunityModelReason": opp_meta.get("reason"),
            "denominatorContract": opp_contract,
            "denominatorContractVersion": od.CONTRACT_VERSION,
            "unit": "game_count" if opp_contract else None,
            "scope": (opp_contract or {}).get("scope"),
            "opportunityEvidenceKind": opp_meta.get("evidenceKind"),
            "opportunityAuthority": bool(
                opp_meta.get("opportunityAuthority")),
            "opportunityLedgerSha256": (
                (self.opportunity_ledger or {}).get("ledgerSha256")),
            "consumedFields": copy.deepcopy(opp_meta.get("consumedFields")),
            "consumedSourceIds": copy.deepcopy(
                opp_meta.get("consumedSourceIds")),
            "consumedSourceRevisionIds": copy.deepcopy(
                opp_meta.get("consumedSourceRevisionIds")),
            "consumedSourceRecordSha256s": copy.deepcopy(
                opp_meta.get("consumedSourceRecordSha256s")),
            "consumedContentSha256s": copy.deepcopy(
                opp_meta.get("consumedContentSha256s")),
            "consumedLabelRevisionKnownFromValues": copy.deepcopy(
                opp_meta.get("consumedLabelRevisionKnownFromValues")),
            "consumedObservedAtValues": copy.deepcopy(
                opp_meta.get("consumedObservedAtValues")),
            "consumedLedgerFitCutoff": opp_meta.get(
                "consumedLedgerFitCutoff"),
            "opportunityActivationAllowed": False,
            "predictedOpportunitiesOriginKnownOnly": True,
            "targetGameOpportunitiesUsedAsPredictors": False,
        }
        zero_target = bool(self.stat_metadata.get(stat, {}).get("zeroTarget"))
        role_fallback = (mode in ("role_pooled_prior", "role_pooled_fallback")
                         or zero_target or stat not in self.models
                         or not features_available)
        if role_fallback:
            parameters, role_key = self.role_prior.params_for(stat, case)
            shape = parameters["shape"]
            mean_rate = parameters["meanRatePerMinute"]
            mean_draws = mean_rate * minutes
            rng = mc.stat_rng(seed, stat)
            draws = mc.gamma_poisson_draws(mean_draws, shape, rng)
            p1, p2 = mc._mixture_zero_one_probs(
                mean_draws[None, :],
                math.inf if shape is None else float(shape))
            fallback_reason = (
                "zero_training_target_role_pooled_prior" if zero_target else
                "earlier_oof_log_score_role_pooled_fallback"
                if mode in ("role_pooled_fallback", "role_pooled_prior")
                and features_available else
                "missing_case_features_role_pooled_fallback")
            if opp_available:
                opp_fallback_reason = "role_pooled_fallback_skips_opportunity_head"
            else:
                opp_fallback_reason = head_guard_reason or \
                    self._opportunity_fallback_reason(opp_meta, stat)
            stat_meta.update({
                "denominator": "per_minute_role_pooled_prior",
                "fallback": True,
                "fallbackReason": fallback_reason,
                "dispersion": {
                    "shape": mc.shape_label(shape),
                    "source": "role_pooled_prior_posterior",
                    "group": role_key, "requestedGridShape": None,
                },
                "meanRatePerMinute": float(mean_rate),
                "predictedMean": float(np.mean(mean_draws)),
                "predictedP1Plus": float(np.clip(p1[0], 0.0, 1.0)),
                "predictedP2Plus": float(np.clip(min(p2[0], p1[0]), 0.0, 1.0)),
                "streamTag": mc.STAT_STREAM_TAGS[stat],
                "opportunityAction": "role_pooled_fallback",
                "opportunityFallbackReason": opp_fallback_reason,
            })
            return draws, stat_meta
        estimator = self.models[stat]
        try:
            rate_per_minute = mc._clip_predicted_rate(
                float(mc._predict_rates(estimator, features_row[None, :])[0]))
        except Exception as error:  # pragma: no cover - defensive guard
            rate_per_minute = None
            stat_meta["predictionError"] = f"{type(error).__name__}: {error}"
        if rate_per_minute is None:
            parameters, role_key = self.role_prior.params_for(stat, case)
            shape = parameters["shape"]
            mean_rate = parameters["meanRatePerMinute"]
            mean_draws = mean_rate * minutes
            draws = mc.gamma_poisson_draws(
                mean_draws, shape, mc.stat_rng(seed, stat))
            p1, p2 = mc._mixture_zero_one_probs(
                mean_draws[None, :],
                math.inf if shape is None else float(shape))
            stat_meta.update({
                "denominator": "per_minute_role_pooled_prior",
                "fallback": True,
                "fallbackReason": "invalid_hgb_rate_role_pooled_fallback",
                "dispersion": {
                    "shape": mc.shape_label(shape),
                    "source": "role_pooled_prior_posterior",
                    "group": role_key, "requestedGridShape": None,
                },
                "meanRatePerMinute": float(mean_rate),
                "predictedMean": float(np.mean(mean_draws)),
                "predictedP1Plus": float(np.clip(p1[0], 0.0, 1.0)),
                "predictedP2Plus": float(np.clip(min(p2[0], p1[0]), 0.0, 1.0)),
                "streamTag": mc.STAT_STREAM_TAGS[stat],
                "opportunityAction": "role_pooled_fallback",
                "opportunityFallbackReason": self._opportunity_fallback_reason(
                    opp_meta, stat),
            })
            return draws, stat_meta
        mean_draws = rate_per_minute * minutes
        denominator_info = {
            "denominator": "per_minute",
            "denominatorContract": opp_contract,
            "denominatorContractVersion": od.CONTRACT_VERSION,
            "unit": "game_count" if opp_contract else None,
            "scope": (opp_contract or {}).get("scope"),
            "opportunityUsed": False,
            "opportunity_used": False,
            "opportunityAvailable": opp_available,
            "opportunity_available": opp_available,
            "opportunity_evidence_available_for_case": False,
            "per_minute_fallback": True,
            "opportunityFallbackReason": None,
            "opportunityEvidenceKind": opp_meta.get("evidenceKind"),
            "opportunityAuthority": bool(
                opp_meta.get("opportunityAuthority")),
            "opportunityLedgerSha256": (
                (self.opportunity_ledger or {}).get("ledgerSha256")),
            "predictedOpportunitiesOriginKnownOnly": True,
            "targetGameOpportunitiesUsedAsPredictors": False,
        }
        if opp_head is not None:
            spec = opp_head.get("spec") or {}
            opportunity_usable = False
            opp_rate = None
            case_opp_flag = mc.case_feature_value(case, "opportunity_available")
            if case_opp_flag is not None and float(case_opp_flag) < 0.5:
                denominator_info["opportunityFallbackReason"] = (
                    "case_opportunity_evidence_unavailable")
            else:
                try:
                    opp_rate = mc._clip_predicted_rate(float(mc._predict_rates(
                        opp_head["countEstimator"], features_row[None, :])[0]))
                except Exception:
                    opp_rate = None
                if opp_rate is None:
                    denominator_info["opportunityFallbackReason"] = (
                        "opportunity_event_rate_prediction_unavailable")
                else:
                    # C20: denominator forecast distribution uses only
                    # origin-known case features + sampled game minutes
                    # (player scope) or the opponent team-game exposure model
                    # output (team scope) in compatible physical units.
                    # Per-100 features are predictors only; no direct
                    # conversion to game-count opportunity exposure.
                    denominator_estimator = opp_head.get(
                        "denominatorEstimator")
                    if denominator_estimator is not None:
                        try:
                            denom_rate = mc._clip_predicted_rate(
                                float(mc._predict_rates(
                                    denominator_estimator,
                                    features_row[None, :])[0]))
                        except Exception:
                            denom_rate = None
                        if denom_rate is not None and denom_rate > 0:
                            denom_rng = mc._stream_rng(
                                seed, mc.OPPORTUNITY_DENOM_STREAM_TAGS[stat])
                            team_game_scope = bool(spec.get("teamGame"))
                            if team_game_scope:
                                mean_denom = np.full(
                                    len(minutes), float(denom_rate), dtype=float)
                                distribution = (
                                    "gamma_25_opponent_team_game_exposure_model")
                            else:
                                mean_denom = denom_rate * minutes
                                distribution = (
                                    "gamma_25_player_minute_exposure_model_"
                                    "times_sampled_minutes")
                            shape_denom = mc.OPPORTUNITY_DENOMINATOR_SHAPE
                            denom_draws = denom_rng.gamma(
                                shape=shape_denom,
                                scale=np.maximum(mean_denom, 0.0) / shape_denom)
                            mean_draws = opp_rate * denom_draws
                            denominator_info = {
                                "denominator": spec.get("denominator"),
                                "denominatorContract": opp_contract,
                                "denominatorContractVersion": od.CONTRACT_VERSION,
                                "unit": "game_count",
                                "scope": spec.get("scope"),
                                "opportunityUsed": True,
                                "opportunity_used": True,
                                "opportunityAvailable": True,
                                "opportunity_available": True,
                                "opportunity_evidence_available_for_case": True,
                                "per_minute_fallback": False,
                                "opportunityFallbackReason": None,
                                "denominatorModelUsed": True,
                                "denominatorFeature": spec.get("feature"),
                                "denominatorDistribution": distribution,
                                "denominatorMean": float(np.mean(denom_draws)),
                                "denominatorTargetUnit": opp_head.get(
                                    "denominatorTargetUnit"),
                                "denominatorPhysicsScope": spec.get("scope"),
                                "opportunityEvidenceKind": opp_meta.get(
                                    "evidenceKind"),
                                "opportunityAuthority": bool(
                                    opp_meta.get("opportunityAuthority")),
                                "opportunityLedgerSha256": (
                                    (self.opportunity_ledger or {}).get(
                                        "ledgerSha256")),
                                "predictedOpportunitiesOriginKnownOnly": True,
                                "targetGameOpportunitiesUsedAsPredictors": False,
                            }
                            if team_game_scope:
                                denominator_info[
                                    "denominatorRatePerGame"] = float(denom_rate)
                            else:
                                denominator_info[
                                    "denominatorRatePerMinute"] = float(
                                        denom_rate)
                            opportunity_usable = True
                        else:
                            denominator_info["opportunityFallbackReason"] = (
                                "denominator_forecast_unavailable_or_nonpositive")
                    if not opportunity_usable:
                        feature_column = spec.get("feature")
                        feature_value = (
                            mc.case_feature_value(case, feature_column)
                            if feature_column else None)
                        if feature_value is not None and feature_value > 0:
                            denominator_info["opportunityFallbackReason"] = (
                                "opportunity_per100_feature_retained_as_"
                                "predictor_only_no_verified_possession_"
                                "conversion")
                            denominator_info["per100PredictorFeature"] = {
                                "column": feature_column,
                                "value": float(feature_value),
                                "usedAsDenominator": False,
                                "conversionPerformed": False,
                            }
                        else:
                            denominator_info["opportunityFallbackReason"] = (
                                "no_forecastable_pregame_opportunity_exposure")
            if not opportunity_usable:
                mean_draws = rate_per_minute * minutes
                denominator_info.update({
                    "denominator": "per_minute",
                    "opportunityUsed": False,
                    "opportunity_used": False,
                    "opportunityAvailable": opp_available,
                    "opportunity_available": opp_available,
                    "opportunity_evidence_available_for_case": False,
                    "per_minute_fallback": True,
                    "fallbackReason": denominator_info.get(
                        "opportunityFallbackReason",
                        "opportunity_exposure_unforecastable_per_minute_fallback"),
                })
        else:
            denominator_info.update({
                "opportunityAvailable": False,
                "opportunity_available": False,
                "opportunityFallbackReason": head_guard_reason or
                self._opportunity_fallback_reason(opp_meta, stat),
            })
        shape, shape_lbl, group, shape_source = self.effective_shape(stat, case)
        rng = mc.stat_rng(seed, stat)
        draws = mc.gamma_poisson_draws(mean_draws, shape, rng)
        shape_arr = math.inf if shape is None else float(shape)
        p1, p2 = mc._mixture_zero_one_probs(mean_draws[None, :], shape_arr)
        stat_meta.update({
            **denominator_info,
            "dispersion": {
                "shape": shape_lbl,
                "source": shape_source,
                "group": group,
                "requestedGridShape": shape_lbl,
            },
            "meanRatePerMinute": float(rate_per_minute),
            "predictedMean": float(np.mean(mean_draws)),
            "predictedP1Plus": float(np.clip(p1[0], 0.0, 1.0)),
            "predictedP2Plus": float(np.clip(min(p2[0], p1[0]), 0.0, 1.0)),
            "streamTag": mc.STAT_STREAM_TAGS[stat],
        })
        return draws, stat_meta

    @staticmethod
    def _opportunity_fallback_reason(opp_meta, stat):
        if opp_meta.get("reason"):
            return str(opp_meta["reason"])
        if not opp_meta:
            return "opportunity_table_empty_per_minute_fallback"
        return "verified_opportunity_denominator_unavailable_per_minute_fallback"

    # -- enrichment / prediction entry points ------------------------------
    def _enrich_result(self, result, case, exposure_source=None):
        metadata = result.get("metadata")
        if not isinstance(metadata, dict):
            return result
        metadata["fold"] = self.fold
        metadata["foldArtifactVersion"] = FOLD_ARTIFACT_VERSION
        metadata["staticFitCutoff"] = self.static_fit_cutoff
        metadata["validationWindow"] = copy.deepcopy(self.validation_window)
        metadata["opportunityTableAvailable"] = bool(
            self.opportunity_table_available)
        metadata["opportunityAvailableByStat"] = {
            stat: bool((self.opportunity_metadata.get(stat) or {}).get(
                "available")) for stat in STATS}
        metadata["opportunityTableAvailableByEvidence"] = bool(
            self.opportunity_table_available)
        metadata["rareEventCalibration"] = copy.deepcopy(
            self.rare_event_calibration)
        metadata["artifactFlags"] = copy.deepcopy(self.artifact_flags)
        metadata["realizedTargetMinutesUsedAsPredictor"] = False
        metadata["targetGameOpportunitiesUsedAsPredictors"] = False
        metadata["predictedOpportunitiesGeneratedBeforeTargetOutcomes"] = True
        metadata["opportunityLedger"] = (
            od.ledger_binding_summary(self.opportunity_ledger,
                                      include_entries=True)
            if self.opportunity_ledger is not None else
            copy.deepcopy(self.opportunity_ledger_binding))
        metadata["opportunityActivationAllowed"] = False
        metadata["defaultModelUnchanged"] = True
        metadata["opportunityEvidenceKind"] = self.opportunity_evidence_kind
        metadata["opportunityAuthority"] = bool(self.opportunity_authority)
        metadata["opportunityAuthorityClaimed"] = bool(
            self.opportunity_authority_claimed)
        metadata["opportunityAuthorityVerified"] = bool(
            self.opportunity_authority_verified)
        metadata["opportunityAuthorityReason"] = (
            self.opportunity_authority_reason)
        metadata["opportunityLedgerRevalidated"] = bool(
            self.opportunity_ledger_validated)
        metadata["authoritativeOpportunitySourceAvailableInRepository"] = (
            od.AUTHORITATIVE_OPPORTUNITY_SOURCE_AVAILABLE)
        metadata["opportunityDenominatorContractVersion"] = od.CONTRACT_VERSION
        metadata["opportunityForecastInputs"] = {
            "originKnownCaseFeatures": True,
            "sampledSharedExposureMinutes": True,
            "actualTargetStatsUsed": False,
            "laterOpportunitiesUsed": False,
            "per100FeaturesRole": "predictor_only_never_game_count_exposure",
        }
        metadata["perMinuteFallbackPolicy"] = (
            "per-minute heads retained whenever verified origin-valid "
            "opportunity evidence/forecast exposure is unavailable; per-100 "
            "features remain predictors only and are not converted")
        if isinstance(metadata.get("perStat"), dict):
            for stat, meta in metadata["perStat"].items():
                if isinstance(meta, dict):
                    meta.setdefault("opportunity_available",
                                    bool(meta.get("opportunityAvailable")))
                    meta.setdefault("opportunity_used",
                                    bool(meta.get("opportunityUsed")))
                    meta.setdefault("per_minute_fallback",
                                    not bool(meta.get("opportunityUsed")))
                    meta.setdefault("predictedOpportunitiesOriginKnownOnly",
                                    True)
                    meta.setdefault("targetGameOpportunitiesUsedAsPredictors",
                                    False)
                    meta.setdefault("opportunityLedgerSha256", (
                        (self.opportunity_ledger or {}).get("ledgerSha256")))
                    meta.setdefault("denominatorContract",
                                    od.contract_for(stat))
                    meta.setdefault("denominatorContractVersion",
                                    od.CONTRACT_VERSION)
                    opp_model_meta = self.opportunity_metadata.get(stat) or {}
                    for field in (
                            "consumedFields", "consumedSourceIds",
                            "consumedSourceRevisionIds",
                            "consumedSourceRecordSha256s",
                            "consumedContentSha256s",
                            "consumedLabelRevisionKnownFromValues",
                            "consumedObservedAtValues",
                            "consumedLedgerFitCutoff",
                            "opportunityActivationAllowed"):
                        meta.setdefault(field, copy.deepcopy(
                            opp_model_meta.get(field)))
        component = result.get("componentOutput")
        if isinstance(component, dict):
            component["fold"] = self.fold
            component["foldArtifactVersion"] = FOLD_ARTIFACT_VERSION
            provenance = component.get("provenance")
            if isinstance(provenance, dict):
                provenance.update({
                    "fold": self.fold,
                    "foldArtifactVersion": FOLD_ARTIFACT_VERSION,
                    "staticFitCutoff": self.static_fit_cutoff,
                    "opportunityTableAvailable": bool(
                        self.opportunity_table_available),
                    "opportunityAvailableByStat": metadata[
                        "opportunityAvailableByStat"],
                    "opportunityEvidenceKind": self.opportunity_evidence_kind,
                    "opportunityAuthority": bool(self.opportunity_authority),
                    "opportunityAuthorityClaimed": bool(
                        self.opportunity_authority_claimed),
                    "opportunityAuthorityVerified": bool(
                        self.opportunity_authority_verified),
                    "opportunityAuthorityReason": (
                        self.opportunity_authority_reason),
                    "opportunityLedgerSha256": (
                        (self.opportunity_ledger or {}).get("ledgerSha256")),
                    "predictedOpportunitiesGeneratedBeforeTargetOutcomes": True,
                    "perMinuteFallbackPolicy": metadata[
                        "perMinuteFallbackPolicy"],
                    "artifactFlags": copy.deepcopy(self.artifact_flags),
                    "exposureResolution": exposure_source,
                })
            if exposure_source is not None:
                component["exposureResolution"] = exposure_source
        return result

    def _predict_impl(self, case, exposure, *, seed, scoring_weights=None,
                      base_fields=None, include_component=True):
        result = super()._predict_impl(
            case, exposure, seed=seed, scoring_weights=scoring_weights,
            base_fields=base_fields, include_component=include_component)
        return self._enrich_result(result, case)

    def predict_counts(self, case, exposure, *, seed=None,
                       scoring_weights=None, base_fields=None):
        if self.static_fit_cutoff is None:
            self.static_fit_cutoff = self.training_cutoff
        if seed is None:
            seed = mc.case_seed_for(
                case, scoring_weights or self.scoring_weights)
        if not isinstance(exposure, dict):
            raise ValueError("exposure must be a shared exposure fixture dict")
        validate_shared_exposure_for_case(
            case, exposure,
            require_authoritative=bool(self.artifact_authoritative))
        n = int(exposure.get("drawCount", len(exposure["gameMinutes"])))
        try:
            return self._predict_impl(
                case, exposure, seed=int(seed),
                scoring_weights=scoring_weights, base_fields=base_fields)
        except mr.ConsumerEvidenceError as error:
            return self._excluded_prediction_result(
                case, error, int(seed), int(n),
                scoring_weights=scoring_weights)

    def predict(self, case, draw_count=320, seed=None, scoring_weights=None,
                metadata=None):
        if self.static_fit_cutoff is None:
            self.static_fit_cutoff = self.training_cutoff
        if seed is None:
            seed = mc.case_seed_for(
                case, scoring_weights or self.scoring_weights)
        if not mc._is_status_override_case(case):
            try:
                self._validate_prediction_evidence(case)
            except mr.ConsumerEvidenceError as error:
                return self._excluded_component_output(
                    case, error, int(seed), scoring_weights=scoring_weights)
        try:
            exposure, exposure_source = self._resolve_exposure(
                case, exposure=None, draw_count=int(draw_count),
                seed=int(seed), metadata=metadata)
        except mr.ConsumerEvidenceError as error:
            return self._excluded_component_output(
                case, error, int(seed), scoring_weights=scoring_weights)
        base_fields = None
        if isinstance(metadata, dict):
            base_fields = metadata.get("baseFields")
        try:
            result = self._predict_impl(
                case, exposure, seed=int(seed),
                scoring_weights=scoring_weights, base_fields=base_fields)
        except mr.ConsumerEvidenceError as error:
            return self._excluded_component_output(
                case, error, int(seed), scoring_weights=scoring_weights)
        result = self._enrich_result(result, case, exposure_source)
        output = result["componentOutput"]
        output["exposureResolution"] = exposure_source
        output["countMetadata"]["exposure"]["resolution"] = exposure_source
        return output

    # -- artifact serialization --------------------------------------------
    def fold_summary(self):
        return {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "moduleVersion": self.moduleVersion,
            "foldArtifactVersion": FOLD_ARTIFACT_VERSION,
            "fold": self.fold,
            "staticFitCutoff": self.static_fit_cutoff,
            "validationWindow": copy.deepcopy(self.validation_window),
            "trainingCutoff": self.training_cutoff,
            "trainedRows": self.trained_rows,
            "featureColumnCount": len(self.feature_columns),
            "featureColumnsSha256": mf.feature_columns_sha256(
                self.feature_columns),
            "scoringVersion": model_module.scoring_version(
                self.scoring_weights) if self.scoring_weights else None,
            "hgbParams": _json_clean(self.hgb_params),
            "modes": dict(self.modes),
            "dispersionSummary": {
                stat: {
                    "pooledShape": (self.dispersion.get("stats", {}).get(
                        stat) or {}).get("pooledShape"),
                    "groupShapeCount": len((self.dispersion.get("stats", {}).get(
                        stat) or {}).get("groupShapes") or {}),
                    "selectionMethod": (self.dispersion.get("stats", {}).get(
                        stat) or {}).get("selectionMethod"),
                } for stat in STATS},
            "fallbackByStat": {
                stat: self.modes.get(stat) for stat in STATS},
            "opportunity": _json_clean(self.opportunity_summary()),
            "opportunityTableAvailable": bool(
                self.opportunity_table_available),
            "opportunityLedgerBinding": copy.deepcopy(
                self.opportunity_ledger_binding),
            "opportunityLedgerSha256": (
                (self.opportunity_ledger or {}).get("ledgerSha256")),
            "opportunityEvidenceKind": self.opportunity_evidence_kind,
            "opportunityAuthority": bool(self.opportunity_authority),
            "opportunityAuthorityClaimed": bool(
                self.opportunity_authority_claimed),
            "opportunityAuthorityVerified": bool(
                self.opportunity_authority_verified),
            "opportunityAuthorityReason": self.opportunity_authority_reason,
            "opportunityLedgerRevalidated": bool(
                self.opportunity_ledger_validated),
            "rareEventCalibration": _json_clean(self.rare_event_calibration),
            "artifactFlags": copy.deepcopy(self.artifact_flags),
            "fitManifestSha256": (
                canonical_sha256(self.fit_manifest)
                if isinstance(self.fit_manifest, dict) else None),
            "sourceVersions": _json_clean(self.source_versions),
            "trainingMetadata": copy.deepcopy(self.training_metadata),
        }

    def artifact_payload(self):
        if not self.fitted:
            raise ValueError("cannot export unfitted fold count head model")
        if not isinstance(self.fit_manifest, dict):
            raise mr.ConsumerEvidenceError(
                "missing_fit_evidence",
                "cannot export fold count model without fit manifest")
        scoring_version = (model_module.scoring_version(self.scoring_weights)
                           if self.scoring_weights else None)
        return _json_clean({
            "artifactKind": ARTIFACT_KIND,
            "foldArtifactVersion": FOLD_ARTIFACT_VERSION,
            "moduleVersion": MODULE_VERSION,
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "modelFormat": "pickle_protocol5_sklearn_HGB_histogram_trees",
            "pythonVersion": platform.python_version(),
            "sklearnVersion": mc._sklearn_version(),
            "numpyVersion": np.__version__,
            "featureVersion": mf.FEATURE_VERSION,
            "featureColumns": list(self.feature_columns),
            "featureColumnsSha256": mf.feature_columns_sha256(
                self.feature_columns),
            "featureLevel": self.feature_level,
            "scoringVersion": scoring_version,
            "scoringWeights": copy.deepcopy(self.scoring_weights),
            "hgbParams": _json_clean(self.hgb_params),
            "seed": int(self.seed),
            "fold": self.fold,
            "foldSpec": _json_clean(self.fold_spec),
            "staticFitCutoff": self.static_fit_cutoff,
            "validationWindow": _json_clean(self.validation_window),
            "trainingCutoff": self.training_cutoff,
            "fitManifest": copy.deepcopy(self.fit_manifest),
            "fitManifestSha256": canonical_sha256(self.fit_manifest),
            "countHeadTrainingBindingSha256": (
                self.fit_manifest.get("countHeadTrainingBindingSha256")),
            "evidenceDisposition": _json_clean(
                self.evidence_disposition or
                self.fit_manifest.get("evidenceDisposition") or {}),
            "trainedRows": int(self.trained_rows),
            "modes": dict(self.modes),
            "dispersion": _json_clean(self.dispersion),
            "statMetadata": _json_clean(self.stat_metadata),
            "rolePrior": (_json_clean(self.role_prior.metadata())
                          if self.role_prior else None),
            "opportunityMetadata": _json_clean(self.opportunity_metadata),
            "opportunitySummary": _json_clean(self.opportunity_summary()),
            "opportunityTableAvailable": bool(
                self.opportunity_table_available),
            "opportunityLedger": copy.deepcopy(self.opportunity_ledger),
            "opportunityLedgerBinding": copy.deepcopy(
                self.opportunity_ledger_binding),
            "opportunityLedgerSha256": (
                (self.opportunity_ledger or {}).get("ledgerSha256")),
            "opportunityEvidenceKind": self.opportunity_evidence_kind,
            "opportunityAuthority": bool(self.opportunity_authority),
            "opportunityAuthorityClaimed": bool(
                self.opportunity_authority_claimed),
            "opportunityAuthorityVerified": bool(
                self.opportunity_authority_verified),
            "opportunityAuthorityReason": self.opportunity_authority_reason,
            "opportunityLedgerRevalidated": bool(
                self.opportunity_ledger_validated),
            "opportunitySummaryData": copy.deepcopy(
                self.opportunity_summary_data),
            "rareEventCalibration": _json_clean(self.rare_event_calibration),
            "dispersionProtocol": _json_clean(self.dispersion_protocol),
            "trainingMetadata": _json_clean(self.training_metadata),
            "sourceVersions": _json_clean(self.source_versions),
            "tuningMetadata": _json_clean(self.tuning_metadata),
            "artifactFlags": _json_clean(self.artifact_flags),
            "syntheticOnly": bool(self.synthetic_only),
            "notRealOof": bool(self.synthetic_only),
            "metadataOnlyNoRawTrainingData": True,
            "metadataOnlyNoRawDraws": True,
            "negativeOrInfAssetsSerializedAsString": True,
        })

    def save_artifact(self, path, *, arrays_compress=True):
        if not isinstance(self.fit_manifest, dict):
            raise mr.ConsumerEvidenceError(
                "missing_fit_evidence",
                "cannot save fold artifact without point-in-time fit manifest")
        payload = self.artifact_payload()
        arrays = {}
        for stat in STATS:
            if stat in self.models:
                arrays[f"model_{stat}"] = np.frombuffer(
                    pickle.dumps(self.models[stat], protocol=5),
                    dtype=np.uint8)
            head = self.opportunity_heads.get(stat)
            if head is not None:
                arrays[f"opp_count_{stat}"] = np.frombuffer(
                    pickle.dumps(head["countEstimator"], protocol=5),
                    dtype=np.uint8)
                if head.get("denominatorEstimator") is not None:
                    arrays[f"opp_denom_{stat}"] = np.frombuffer(
                        pickle.dumps(head["denominatorEstimator"], protocol=5),
                        dtype=np.uint8)
        scoring_version = (model_module.scoring_version(self.scoring_weights)
                           if self.scoring_weights else None)
        manifest = mr.save_artifact(
            path, payload, candidate_id=self.candidateId,
            candidate_version=self.candidateVersion,
            training_cutoff=self.training_cutoff,
            fit_manifest=copy.deepcopy(self.fit_manifest),
            source_versions=self.source_versions,
            scoring_version=scoring_version, arrays=arrays)
        self.artifact_manifest_ref = copy.deepcopy(manifest)
        return manifest

    @classmethod
    def load_artifact(cls, path, *, read_only=True, origin=None,
                      target_date=None, fold=None, evaluation_start=None,
                      evaluated_outcome_ids=None, require_authoritative=False,
                      opportunity_evidence_verifier=None):
        return load_fold_artifact(
            path, read_only=read_only, origin=origin, target_date=target_date,
            fold=fold, evaluation_start=evaluation_start,
            evaluated_outcome_ids=evaluated_outcome_ids,
            require_authoritative=require_authoritative,
            opportunity_evidence_verifier=opportunity_evidence_verifier)


def _populate_model_from_payload(payload, arrays, manifest,
                                 require_authoritative=False,
                                 opportunity_evidence_verifier=None):
    fold_version = payload.get("foldArtifactVersion")
    if fold_version != FOLD_ARTIFACT_VERSION:
        raise ValueError(
            f"unsupported fold count artifact version {fold_version!r}; "
            f"expected {FOLD_ARTIFACT_VERSION!r}")
    module_version = payload.get("moduleVersion")
    if module_version != MODULE_VERSION:
        raise ValueError(
            f"unsupported fold count module version {module_version!r}; "
            f"expected {MODULE_VERSION!r}")
    if payload.get("artifactKind") != ARTIFACT_KIND:
        raise ValueError("artifact is not an A09c fold count-head artifact")
    fit_manifest = manifest.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        fit_manifest = payload.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        raise mr.ConsumerEvidenceError(
            "missing_fit_evidence", "fold artifact missing fitManifest")
    if (fit_manifest.get("fitManifestStatus")
            == replay.FIT_MANIFEST_PLACEHOLDER_STATUS
            or replay.is_placeholder_cutoff(fit_manifest.get("fitInformationCutoff"))):
        raise mr.ConsumerEvidenceError(
            "placeholder_artifact",
            "placeholder fold count artifact is rejected")
    try:
        validated_fit = replay.validate_fit_manifest(
            fit_manifest, context="fold count artifact fitManifest")
    except ValueError as error:
        raise mr.ConsumerEvidenceError(
            mr.classify_consumer_evidence_error(error), str(error),
            validatorError=str(error)) from error
    if payload.get("fitManifest") is not None and \
            canonical_sha256(payload["fitManifest"]) != canonical_sha256(
                validated_fit):
        raise mr.ConsumerEvidenceError(
            "invalid_fit_manifest",
            "fold payload fitManifest disagrees with manifest fitManifest")
    recorded_cutoff = payload.get("trainingCutoff") or manifest.get(
        "trainingCutoff")
    if replay.is_placeholder_cutoff(recorded_cutoff):
        raise mr.ConsumerEvidenceError(
            "placeholder_cutoff",
            "fold artifact trainingCutoff is a placeholder")
    try:
        resolved_cutoff = replay.resolve_cutoff(
            recorded_cutoff, label="fold artifact trainingCutoff")
    except ValueError as error:
        raise mr.ConsumerEvidenceError(
            "unresolvable_cutoff", str(error)) from error
    if resolved_cutoff["value"] != validated_fit["fitInformationCutoff"]:
        raise mr.ConsumerEvidenceError(
            "invalid_fit_manifest",
            "fold artifact trainingCutoff disagrees with fitManifest")
    mf.validate_feature_artifact_contract(
        manifest, payload, allow_subset_columns=True,
        context="fold count artifact")
    flags = payload.get("artifactFlags") or {}
    if not isinstance(flags, dict):
        raise ValueError("fold artifact flags must be a mapping")
    if bool(flags.get("syntheticOnly")) != bool(payload.get("syntheticOnly")):
        raise ValueError("fold artifact syntheticOnly flags disagree")
    artifact_disposition = _c19b_inspect_evidence(
        {"artifactManifest": manifest, "payload": payload},
        requested_evidence_kind=None,
        context="A09c fold count artifact evidence")
    artifact_markers = list(artifact_disposition.get("markerNames") or [])
    explicit_fixture_artifact = bool(
        flags.get("syntheticOnly") or payload.get("syntheticOnly")
        or flags.get("fixtureOnly") or flags.get("diagnosticOnly")
        or artifact_disposition.get("syntheticOnly")
        or artifact_disposition.get("fixtureOnly")
        or artifact_disposition.get("diagnosticOnly"))
    if artifact_markers and (
            bool(flags.get("authoritative"))
            or bool(validated_fit.get("authoritative"))
            or not explicit_fixture_artifact):
        raise mr.ConsumerEvidenceError(
            "synthetic_real_evidence_conflict",
            "fold count artifact carries fixture/diagnostic markers while "
            f"claiming authority: {artifact_markers[:5]}")
    if bool(flags.get("authoritative")) and not bool(
            validated_fit.get("authoritative")):
        raise mr.ConsumerEvidenceError(
            "invalid_fit_manifest",
            "fold count artifact flags claim authority but fitManifest is "
            "non-authoritative")
    if bool(flags.get("syntheticOnly")) and bool(
            validated_fit.get("authoritative")):
        raise mr.ConsumerEvidenceError(
            "synthetic_real_evidence_conflict",
            "synthetic count artifact fitManifest cannot be authoritative")
    if require_authoritative and (
            not bool(flags.get("authoritative"))
            or bool(flags.get("syntheticOnly"))):
        raise mr.ConsumerEvidenceError(
            "non_authoritative_fit",
            "fold count artifact is synthetic/diagnostic or non-authoritative "
            "and cannot satisfy an authoritative point-in-time gate")
    feature_columns = payload.get("featureColumns")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("fold artifact payload missing featureColumns")
    mf.validate_feature_columns(
        feature_columns, allow_subset=True,
        context="fold artifact payload.featureColumns")
    scoring_weights = payload.get("scoringWeights")
    if not isinstance(scoring_weights, dict) or not scoring_weights:
        raise ValueError("fold artifact payload missing scoringWeights")
    scoring_version = model_module.scoring_version(scoring_weights)
    if payload.get("scoringVersion") not in (None, "", scoring_version):
        raise ValueError(
            "fold artifact scoringVersion disagrees with scoringWeights")
    modes = payload.get("modes")
    if not isinstance(modes, dict) or set(modes) != set(STATS):
        raise ValueError("fold artifact modes must cover exactly the six count stats")
    for stat, mode in modes.items():
        if mode not in MODES:
            raise ValueError(f"unsupported fold count mode {mode!r} for {stat}")
    if "reb" in modes or "trb" in modes:
        raise ValueError("fold artifact must keep oreb/dreb separate (no reb head)")
    dispersion = payload.get("dispersion")
    if not isinstance(dispersion, dict):
        raise ValueError("fold artifact payload missing dispersion config")
    model = FoldCountHeadModel(
        feature_columns=feature_columns,
        feature_level=payload.get("featureLevel", DEFAULT_FEATURE_LEVEL),
        hgb_params=payload.get("hgbParams"),
        dispersion_config=dispersion,
        seed=payload.get("seed", mc.MODEL_SEED),
        tuning_metadata=payload.get("tuningMetadata"),
        fold=payload.get("fold"),
        fold_spec=payload.get("foldSpec"),
        synthetic_only=bool(flags.get("syntheticOnly")))
    model.feature_columns = [str(column) for column in feature_columns]
    model.models = {}
    model.modes = dict(modes)
    model.stat_metadata = copy.deepcopy(payload.get("statMetadata") or {})
    model.role_prior = None
    role_meta = payload.get("rolePrior")
    if isinstance(role_meta, dict):
        model.role_prior = mc.RolePooledGammaPoisson()
        model.role_prior.prior_shape = float(
            role_meta.get("priorShape", mc.PRIOR_SHAPE))
        model.role_prior.prior_exposure_minutes = float(
            role_meta.get("priorExposureMinutes",
                          mc.PRIOR_EXPOSURE_MINUTES))
        model.role_prior.fitted_rows = int(role_meta.get("fittedRows", 0))
        model.role_prior.training_cutoff = resolved_cutoff["value"]
        model.role_prior.params = copy.deepcopy(role_meta.get("stats") or {})
    if model.role_prior is None:
        raise ValueError("fold artifact missing rolePrior")
    model.opportunity_heads = {}
    model.opportunity_metadata = copy.deepcopy(
        payload.get("opportunityMetadata") or {})
    model.opportunity_table_available = bool(
        payload.get("opportunityTableAvailable"))
    ledger_candidates = [
        payload.get("opportunityLedger"),
        validated_fit.get("opportunityConsumedLedger"),
    ]
    opportunity_ledger = next(
        (item for item in ledger_candidates if isinstance(item, dict)), None)
    any_opp_available = any(
        bool((entry or {}).get("available"))
        for entry in model.opportunity_metadata.values())
    arrays = arrays or {}
    opportunity_arrays = {
        key for key in arrays
        if key.startswith("opp_count_") or key.startswith("opp_denom_")}
    withheld_opportunity_stats = set()
    model.opportunity_ledger_validated = True
    if opportunity_ledger is not None:
        audit = od.audit_opportunity_consumed_ledger(
            opportunity_ledger, fit_cutoff=resolved_cutoff["value"],
            source_verifier=opportunity_evidence_verifier)
        if not audit.get("valid"):
            raise mr.ConsumerEvidenceError(
                "invalid_opportunity_ledger", str(audit.get("reason")))
        metadata_ok, metadata_reason = \
            od.validate_opportunity_ledger_metadata(
                opportunity_ledger, audit, fit_manifest=validated_fit,
                payload=payload,
                opportunity_metadata=model.opportunity_metadata,
                artifact_synthetic_only=bool(
                    flags.get("syntheticOnly")
                    or payload.get("syntheticOnly")
                    or validated_fit.get("syntheticOnly")),
                artifact_authoritative=bool(validated_fit.get("authoritative")))
        if not metadata_ok:
            raise mr.ConsumerEvidenceError(
                "invalid_opportunity_ledger", str(metadata_reason))
        model.opportunity_ledger = copy.deepcopy(opportunity_ledger)
        model.opportunity_ledger_binding = od.ledger_binding_summary(
            opportunity_ledger)
        model.opportunity_evidence_kind = audit.get("derivedEvidenceKind")
        model.opportunity_authority_claimed = bool(
            audit.get("claimsRealAuthority"))
        if model.opportunity_authority_claimed and \
                not audit.get("authorityVerified"):
            reason = (audit.get("authorityReason")
                      or "opportunity_ledger_authority_requires_retained_"
                         "evidence")
            if require_authoritative:
                raise mr.ConsumerEvidenceError(
                    "opportunity_authority_unverified", str(reason))
            model.opportunity_authority = False
            model.opportunity_authority_verified = False
            model.opportunity_authority_reason = str(reason)
            model.opportunity_evidence_kind = "unverified_real_claim"
            for stat in STATS:
                meta = model.opportunity_metadata.get(stat)
                if not isinstance(meta, dict):
                    continue
                stat_summary = (audit.get("byStat") or {}).get(stat) or {}
                if int(stat_summary.get("authoritativeRows") or 0) > 0 or \
                        meta.get("available") or \
                        meta.get("opportunity_available"):
                    withheld_opportunity_stats.add(stat)
                    meta["opportunityAuthority"] = False
                    meta["authoritativeSourceVerified"] = False
                    meta["evidenceKind"] = "unverified_real_claim"
                    meta["available"] = False
                    meta["opportunity_available"] = False
                    meta["denominator"] = "per_minute"
                    meta["reason"] = (
                        "opportunity_authority_requires_retained_evidence_"
                        "per_minute_fallback")
                    meta["authorityWithheldReason"] = str(reason)
        else:
            model.opportunity_authority = bool(
                model.opportunity_authority_claimed and
                audit.get("authorityVerified"))
            model.opportunity_authority_verified = bool(
                audit.get("authorityVerified"))
            model.opportunity_authority_reason = audit.get("authorityReason")
    elif any_opp_available or opportunity_arrays:
        raise mr.ConsumerEvidenceError(
            "missing_opportunity_consumed_ledger",
            "legacy/fixture opportunity head without a C20 consumed-source "
            "ledger is not usable")
    else:
        model.opportunity_ledger = None
        model.opportunity_ledger_binding = None
        model.opportunity_evidence_kind = None
        model.opportunity_authority = False
        model.opportunity_authority_claimed = False
        model.opportunity_authority_verified = False
        model.opportunity_authority_reason = None
    model.opportunity_summary_data = copy.deepcopy(
        payload.get("opportunitySummaryData") or {})
    model.rare_event_calibration = copy.deepcopy(
        payload.get("rareEventCalibration") or {})
    model.dispersion_protocol = copy.deepcopy(
        payload.get("dispersionProtocol") or {})
    model.training_metadata = copy.deepcopy(
        payload.get("trainingMetadata") or {})
    model.source_versions = copy.deepcopy(payload.get("sourceVersions") or {})
    model.tuning_metadata = copy.deepcopy(payload.get("tuningMetadata") or {})
    model.scoring_weights = dict(scoring_weights)
    model.training_cutoff = resolved_cutoff["value"]
    model.static_fit_cutoff = payload.get("staticFitCutoff") or \
        resolved_cutoff["value"]
    model.validation_window = copy.deepcopy(
        payload.get("validationWindow") or {})
    model.fit_manifest = copy.deepcopy(validated_fit)
    model.evidence_disposition = copy.deepcopy(
        (model.fit_manifest or {}).get("evidenceDisposition") or {})
    model._fit_execution_timestamp = validated_fit.get("executionTimestamp")
    if manifest.get("availableAt") not in (None, ""):
        try:
            model._artifact_available_at = replay.canonical_timestamp(
                manifest["availableAt"], label="availableAt")
        except ValueError as error:
            raise mr.ConsumerEvidenceError(
                "invalid_evidence", str(error)) from error
    model.artifact_available_at = model._artifact_available_at
    model.trained_rows = int(payload.get("trainedRows", 0))
    model.candidateId = str(manifest.get("candidateId") or CANDIDATE_ID)
    if model.candidateId != CANDIDATE_ID:
        raise ValueError("artifact is not an A09c fold count-head artifact")
    model.candidateVersion = str(
        payload.get("candidateVersion") or CANDIDATE_VERSION)
    model.moduleVersion = MODULE_VERSION
    training_binding = _c19b_validate_training_binding(
        model.fit_manifest, model=model, payload=payload,
        require_authoritative=bool(require_authoritative))
    model.training_binding = training_binding
    model.artifact_authoritative = bool(
        flags.get("authoritative")
        and validated_fit.get("authoritative")
        and training_binding.get("authoritative")
        and not bool(flags.get("syntheticOnly")))
    model.synthetic_only = bool(flags.get("syntheticOnly"))
    model.evidence_kind = flags.get("evidenceKind")
    model.artifact_flags = copy.deepcopy(flags)
    arrays = arrays or {}
    allowed_array_keys = set()
    for stat in STATS:
        expected_key = f"model_{stat}"
        if model.modes[stat] == "boosted_poisson":
            allowed_array_keys.add(expected_key)
            if expected_key not in arrays:
                raise ValueError(
                    f"fold artifact missing fitted model array for {stat}")
            model.models[stat] = pickle.loads(
                bytes(arrays[expected_key].tobytes()))
        elif expected_key in arrays:
            raise ValueError(
                f"fold artifact has unexpected model array for fallback {stat}")
        opp_key = f"opp_count_{stat}"
        denom_key = f"opp_denom_{stat}"
        meta = model.opportunity_metadata.get(stat) or {}
        meta_available = bool(
            meta.get("available") or meta.get("opportunity_available"))
        if stat in withheld_opportunity_stats:
            for key in (opp_key, denom_key):
                if key in arrays:
                    allowed_array_keys.add(key)
        else:
            if opportunity_ledger is not None:
                if meta_available and opp_key not in arrays:
                    raise mr.ConsumerEvidenceError(
                        "missing_opportunity_estimator",
                        f"fold artifact opportunity metadata for {stat} is "
                        "available but its estimator array is missing")
                if opp_key in arrays and not meta_available:
                    raise mr.ConsumerEvidenceError(
                        "invalid_opportunity_metadata",
                        f"fold artifact opportunity array present for "
                        f"unavailable {stat}")
                if stat == "tov" and (opp_key in arrays or
                                      denom_key in arrays):
                    raise mr.ConsumerEvidenceError(
                        "invalid_opportunity_metadata",
                        "fold artifact carries an opportunity estimator for "
                        "unsupported stat tov")
                if denom_key in arrays and opp_key not in arrays:
                    raise mr.ConsumerEvidenceError(
                        "missing_opportunity_estimator",
                        f"fold artifact denominator estimator for {stat} has "
                        "no count estimator")
                if opp_key in arrays and \
                        meta.get("denominatorModelFitted") is True and \
                        denom_key not in arrays:
                    raise mr.ConsumerEvidenceError(
                        "missing_opportunity_estimator",
                        f"fold artifact denominator estimator for {stat} is "
                        "missing")
                if denom_key in arrays and \
                        meta.get("denominatorModelFitted") is False:
                    raise mr.ConsumerEvidenceError(
                        "invalid_opportunity_metadata",
                        f"fold artifact denominator estimator for {stat} is "
                        "present while metadata marks it unfitted")
            if opp_key in arrays:
                allowed_array_keys.add(opp_key)
                spec = copy.deepcopy(mc.OPPORTUNITY_SPECS.get(stat, {}))
                head = {
                    "countEstimator": pickle.loads(
                        bytes(arrays[opp_key].tobytes())),
                    "denominatorEstimator": None,
                    "spec": spec,
                    "verifiedRows": meta.get("verifiedRows"),
                    "denominatorTargetUnit": meta.get(
                        "denominatorTargetUnit"),
                }
                if denom_key in arrays:
                    allowed_array_keys.add(denom_key)
                    head["denominatorEstimator"] = pickle.loads(
                        bytes(arrays[denom_key].tobytes()))
                if not meta.get("available"):
                    raise ValueError(
                        f"fold artifact opportunity array present for "
                        f"unavailable {stat}")
                model.opportunity_heads[stat] = head
        for key in (opp_key, denom_key):
            if key in arrays and key not in allowed_array_keys:
                raise ValueError(
                    f"fold artifact has unexpected opportunity array {key}")
    unknown = sorted(set(arrays) - allowed_array_keys)
    if unknown:
        raise ValueError(
            f"fold artifact has unexpected arrays: {unknown[:8]}")
    model.fitted = True
    return model


def load_fold_artifact(path, *, read_only=True, origin=None,
                       target_date=None, fold=None, evaluation_start=None,
                       evaluated_outcome_ids=None,
                       require_authoritative=False,
                       opportunity_evidence_verifier=None):
    loaded = mr.load_artifact(
        path, read_only=read_only, origin=origin, target_date=target_date,
        fold=fold, evaluation_start=evaluation_start,
        evaluated_outcome_ids=evaluated_outcome_ids,
        require_authoritative=require_authoritative)
    manifest = loaded["manifest"]
    mr.reject_legacy_artifact_contract(
        manifest, context="fold count artifact")
    payload = loaded["payload"]
    arrays = loaded["arrays"] or {}
    model = _populate_model_from_payload(
        payload, arrays, manifest,
        require_authoritative=require_authoritative,
        opportunity_evidence_verifier=opportunity_evidence_verifier)
    return model, manifest


def save_fold_artifact(model, path):
    if not isinstance(model, FoldCountHeadModel):
        raise ValueError("expected FoldCountHeadModel for fold artifact save")
    return model.save_artifact(path)


def verify_fold_artifact(path, *, origin=None, target_date=None, fold=None,
                         evaluation_start=None, evaluated_outcome_ids=None,
                         require_authoritative=False,
                         opportunity_evidence_verifier=None):
    model, manifest = load_fold_artifact(
        path, origin=origin, target_date=target_date, fold=fold,
        evaluation_start=evaluation_start,
        evaluated_outcome_ids=evaluated_outcome_ids,
        require_authoritative=require_authoritative,
        opportunity_evidence_verifier=opportunity_evidence_verifier)
    return {
        "valid": True,
        "artifactVersion": FOLD_ARTIFACT_VERSION,
        "candidateId": model.candidateId,
        "candidateVersion": model.candidateVersion,
        "fold": model.fold,
        "staticFitCutoff": model.static_fit_cutoff,
        "trainingCutoff": model.training_cutoff,
        "manifestSha256": manifest.get("manifestSha256"),
        "fitManifestSha256": canonical_sha256(model.fit_manifest),
        "filesRawSha256": {
            name: _raw_file_sha256(Path(path) / name)
            for name in sorted((manifest.get("files") or {}))},
        "arrayFile": manifest.get("arrayFile"),
        "featureVersion": mf.FEATURE_VERSION,
        "featureColumnsSha256": mf.feature_columns_sha256(
            model.feature_columns),
        "scoringVersion": model_module.scoring_version(
            model.scoring_weights),
        "modes": dict(model.modes),
        "syntheticOnly": bool(model.synthetic_only),
        "authoritative": bool(model.artifact_authoritative),
        "evidenceKind": model.evidence_kind,
        "summary": model.fold_summary(),
    }


# ---------------------------------------------------------------------------
# Validation evaluation helper (diagnostics; never used for fitting)
def evaluate_fold_model(model, cases, outcomes, *, exposure_fixtures,
                        scoring_weights=None, draw_count=None,
                        thresholds=(10.6, 16.5, 19.95, 22.35),
                        max_cases=None):
    """Evaluate a fold artifact on its validation cases with shared exposure."""
    scoring_weights = dict(scoring_weights or model.scoring_weights
                           or mr.PRIMARY_WEIGHTS)
    outcomes_map = _outcome_map(outcomes)
    fixtures = normalize_exposure_fixtures(exposure_fixtures)
    validation_start = (model.validation_window or {}).get("validationStart")
    validation_end = (model.validation_window or {}).get("validationEnd")
    selected = []
    for case in sorted(cases, key=lambda c: (
            str(c.get("targetDate", ""))[:10], str(c.get("caseId", "")))):
        day = str(case.get("targetDate", ""))[:10]
        if validation_start and validation_end:
            if not (str(validation_start)[:10] <= day <= str(validation_end)[:10]):
                continue
        selected.append(case)
        if max_cases is not None and len(selected) >= int(max_cases):
            break
    counters = Counter()
    per_stat = {stat: {
        "actuals": [], "draws": [], "weights": [], "p1_analytic": [],
        "p2_analytic": [], "p1_empirical": [], "p2_empirical": [],
        "scores": [], "actual_scores": [],
    } for stat in STATS}
    case_entries = []
    validation_failures = []
    for case in selected:
        counters["validationCasesTotal"] += 1
        outcome = outcomes_map.get(str(case.get("outcomeId")))
        if not isinstance(outcome, dict):
            counters["missingOutcomeCases"] += 1
            continue
        classification = classify_count_outcome(
            outcome, cutoff=None, scoring_weights=scoring_weights,
            require_authoritative=True, include_provisional_diagnostic=False,
            enforce_cutoff=False)
        if not classification["included"]:
            counters["ineligibleOutcomeCases"] += 1
            counters[f"ineligible:{classification['reason']}"] += 1
            continue
        counters["eligiblePlayedCases"] += 1
        exposure = fixtures.get(str(case.get("caseId")))
        if exposure is None:
            counters["missingExposureCases"] += 1
            continue
        validate_shared_exposure_for_case(
            case, exposure,
            require_authoritative=bool(model.artifact_authoritative))
        n = int(exposure["drawCount"])
        if draw_count is not None and int(draw_count) != n:
            raise ValueError(
                f"evaluation requested draw_count {draw_count} but exposure "
                f"has drawCount {n}")
        seed = mc.case_seed_for(case, scoring_weights)
        try:
            result = model.predict_counts(
                case, exposure, seed=seed, scoring_weights=scoring_weights)
            component = result["componentOutput"]
            validation = mr.validate_candidate_output(
                component, case, draw_count=n,
                scoring_weights=scoring_weights, expected_seed=seed,
                allow_rescore=True)
        except Exception as error:
            counters["excludedOrInvalidCases"] += 1
            validation_failures.append({
                "caseId": case.get("caseId"),
                "error": f"{type(error).__name__}: {error}",
            })
            continue
        if result.get("excluded") or validation.get("excluded"):
            counters["excludedCases"] += 1
            continue
        counters["scoredCases"] += 1
        weight = float(case.get("caseWeight", 1.0) or 1.0)
        actual_counts = classification["counts"]
        actual_score = mf.score_outcome(outcome, scoring_weights)
        if actual_score is not None:
            actual_score = float(actual_score)
        per_stat_case = {}
        for stat_index, stat in enumerate(STATS):
            draws = np.asarray(result["counts"][stat], dtype=np.int64)
            actual = float(actual_counts[stat_index])
            meta = (result["metadata"].get("perStat") or {}).get(stat) or {}
            p1_analytic = float(meta.get("predictedP1Plus", np.mean(draws >= 1)))
            p2_analytic = float(meta.get("predictedP2Plus", np.mean(draws >= 2)))
            entry = per_stat[stat]
            entry["actuals"].append(actual)
            entry["draws"].append(draws)
            entry["weights"].append(weight)
            entry["p1_analytic"].append(p1_analytic)
            entry["p2_analytic"].append(p2_analytic)
            entry["p1_empirical"].append(float(np.mean(draws >= 1)))
            entry["p2_empirical"].append(float(np.mean(draws >= 2)))
            if actual_score is not None:
                entry["actual_scores"].append(actual_score)
                entry["scores"].append(np.asarray(result["scoreDraws"], dtype=float))
            per_stat_case[stat] = {
                "actual": int(actual),
                "predictedMean": float(draws.mean()),
                "predictedP1Plus": p1_analytic,
                "predictedP2Plus": p2_analytic,
                "empiricalP1Plus": float((draws >= 1).mean()),
                "empiricalP2Plus": float((draws >= 2).mean()),
                "min": int(draws.min()), "max": int(draws.max()),
            }
        case_entries.append({
            "caseId": case.get("caseId"),
            "outcomeId": case.get("outcomeId"),
            "fold": model.fold,
            "seed": seed,
            "drawCount": n,
            "validationStatus": validation.get("predictionStatus"),
            "componentValid": bool(validation.get("valid")),
            "outputKind": component.get("outputKind"),
            "scoringVersion": component.get("scoringVersion"),
            "scoringValidated": True,
            "perStat": per_stat_case,
        })
    stats_summary = {}
    for stat in STATS:
        entry = per_stat[stat]
        if not entry["actuals"]:
            stats_summary[stat] = {"cases": 0}
            continue
        actuals = np.asarray(entry["actuals"], dtype=float)
        weights = np.asarray(entry["weights"], dtype=float)
        draws_matrix = np.stack(entry["draws"], axis=0)
        means = draws_matrix.mean(axis=1)
        total = float(weights.sum())
        crps_values = mc._empirical_crps_matrix(
            draws_matrix.astype(float), actuals)
        p1 = np.asarray(entry["p1_analytic"], dtype=float)
        p2 = np.asarray(entry["p2_analytic"], dtype=float)
        y = actuals
        score_metrics = None
        if entry["scores"]:
            scores_matrix = np.stack(entry["scores"], axis=0)
            actual_scores = np.asarray(entry["actual_scores"], dtype=float)
            crps_scores = mc._empirical_crps_matrix(
                scores_matrix, actual_scores)
            score_metrics = {
                "cases": int(len(actual_scores)),
                "meanCrps": float(np.sum(weights * crps_scores) / total),
                "strictBeatBrier": float(np.sum(weights * np.mean(
                    scores_matrix > actual_scores[:, None], axis=1) ** 2) / total),
                "tiesDoNotBeat": True,
            }
        stats_summary[stat] = {
            "cases": int(len(actuals)),
            "weightSum": total,
            "actualMean": float(np.sum(weights * actuals) / total),
            "predictedMean": float(np.sum(weights * means) / total),
            "bias": float(np.sum(weights * (means - actuals)) / total),
            "meanCrps": float(np.sum(weights * crps_values) / total),
            "empiricalP1PlusMean": float(np.sum(
                weights * np.asarray(entry["p1_empirical"])) / total),
            "empiricalP2PlusMean": float(np.sum(
                weights * np.asarray(entry["p2_empirical"])) / total),
            "rareEventMetrics": {
                "p1Plus": _rare_event_metrics(p1, (y >= 1).astype(float), weights),
                "p2Plus": _rare_event_metrics(p2, (y >= 2).astype(float), weights),
                "predictedGreaterOrEqualP2PlusLeP1Plus": bool(
                    np.all(p2 <= p1 + 1e-12)),
            },
            "integerBoundsValid": bool(
                draws_matrix.dtype.kind in "iu" and np.all(draws_matrix >= 0)),
            "scoreMetrics": score_metrics,
        }
    coverage = {
        "validationWindow": copy.deepcopy(model.validation_window),
        "staticFitCutoff": model.static_fit_cutoff,
        "validationCasesTotal": int(counters.get("validationCasesTotal", 0)),
        "eligiblePlayedCases": int(counters.get("eligiblePlayedCases", 0)),
        "scoredCases": int(counters.get("scoredCases", 0)),
        "excludedCases": int(counters.get("excludedCases", 0)),
        "excludedOrInvalidCases": int(counters.get("excludedOrInvalidCases", 0)),
        "missingOutcomeCases": int(counters.get("missingOutcomeCases", 0)),
        "missingExposureCases": int(counters.get("missingExposureCases", 0)),
        "ineligibleOutcomeCases": int(counters.get("ineligibleOutcomeCases", 0)),
        "ineligibleOutcomeReasons": {
            key.split(":", 1)[1]: value for key, value in counters.items()
            if key.startswith("ineligible:")},
    }
    return _json_clean({
        "evaluationVersion": EVALUATION_VERSION,
        "fold": model.fold,
        "candidateId": model.candidateId,
        "candidateVersion": model.candidateVersion,
        "foldArtifactVersion": FOLD_ARTIFACT_VERSION,
        "syntheticOnly": bool(model.synthetic_only),
        "notRealOof": bool(model.synthetic_only),
        "evidenceKind": model.evidence_kind,
        "artifactAuthoritative": bool(model.artifact_authoritative),
        "trainingCutoff": model.training_cutoff,
        "staticFitCutoff": model.static_fit_cutoff,
        "fitManifestSha256": (canonical_sha256(model.fit_manifest)
                              if isinstance(model.fit_manifest, dict) else None),
        "coverage": coverage,
        "componentValidation": {
            "allValid": len(validation_failures) == 0,
            "failureCount": len(validation_failures),
            "failures": validation_failures,
            "usedForFitting": False,
        },
        "stats": stats_summary,
        "cases": case_entries,
        "caseCount": len(case_entries),
        "casesSha256": canonical_sha256(case_entries),
    })


# ---------------------------------------------------------------------------
# Portable fold bundle for A09d/A10
def _c19b_merge_disposition_summaries(items):
    summaries = [item for item in (items or []) if isinstance(item, dict)]
    if not summaries:
        return {}
    markers = sorted({
        str(marker) for item in summaries
        for marker in (item.get("markerNames") or item.get("markers") or [])})
    blocker_codes = sorted({
        str(code) for item in summaries
        for code in (item.get("blockerCodes") or [])})
    kinds = [str(item.get("evidenceKind") or "") for item in summaries]
    authoritative = bool(
        summaries and all(
            item.get("authoritativeEligible") is True
            and not item.get("syntheticOnly")
            and not item.get("fixtureOnly")
            and not item.get("diagnosticOnly")
            and not item.get("structuralValidationOnly")
            for item in summaries))
    synthetic_only = bool(any(
        item.get("syntheticOnly") or item.get("fixtureOnly")
        or str(item.get("evidenceKind") or "") in (
            "synthetic_fixture", "contract_fixture")
        for item in summaries))
    diagnostic_only = bool(not authoritative)
    if authoritative:
        kind = "real"
    elif any(str(item.get("evidenceKind") or "") == "contract_fixture"
             or item.get("contractFixtureOnly") for item in summaries):
        kind = "contract_fixture"
    elif synthetic_only:
        kind = "synthetic_fixture"
    else:
        kind = "diagnostic_fixture"
    return {
        "evidenceKind": kind,
        "declaredEvidenceKind": None,
        "requestedEvidenceKind": "real" if authoritative else kind,
        "validationMode": (
            "contract_fixture" if kind == "contract_fixture"
            else "production"),
        "realModeRequested": bool(authoritative),
        "syntheticOnly": synthetic_only,
        "notRealEvidence": bool(not authoritative),
        "fixtureOnly": bool(any(
            item.get("fixtureOnly") or item.get("syntheticOnly")
            for item in summaries)),
        "contractFixtureOnly": bool(kind == "contract_fixture"),
        "diagnosticOnly": diagnostic_only,
        "structuralValidationOnly": bool(any(
            item.get("structuralValidationOnly") for item in summaries)),
        "authoritativeEligible": authoritative,
        "realEvidenceBound": authoritative,
        "sourceIdentityVerified": bool(authoritative and all(
            item.get("sourceIdentityVerified") is not False
            for item in summaries)),
        "conflict": bool(any(item.get("conflict") for item in summaries)),
        "conflictReason": next((
            item.get("conflictReason") for item in summaries
            if item.get("conflictReason")), None),
        "markerNames": markers[:64],
        "markerCount": len(markers),
        "markerSet": sorted(set(
            str(item) for summary in summaries
            for item in (summary.get("markerSet") or []))),
        "blockerCodes": blocker_codes,
        "blockers": [{"code": code} for code in blocker_codes],
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "sourceVersions": {},
        "manifestIdentities": {},
        "componentEvidenceKinds": sorted(set(kinds)),
    }


def _safe_relative_dir(name):
    path = Path(str(name))
    if path.is_absolute() or any(part in ("..", "") for part in path.parts):
        raise ValueError(f"unsafe relative artifact directory {name!r}")
    return path.as_posix()


def write_fold_bundle(output_dir, fitted_models, fold_reports=None, *,
                      generated_at_utc=None, synthetic_only=False,
                      metadata=None, overwrite=False):
    """Write fold artifacts + versioned bundle manifest + SHA256SUMS."""
    import shutil
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise ValueError(
                f"output directory {output_dir} is not empty; use overwrite=True")
        for child in list(output_dir.iterdir()):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_reports = {int(entry["fold"]): entry
                    for entry in (fold_reports or [])
                    if entry.get("fold") is not None}
    fitted_models = sorted(fitted_models, key=lambda item: int(item[0]))
    model_dispositions = []
    for _fold, model in fitted_models:
        disposition = getattr(model, "evidence_disposition", None)
        if not isinstance(disposition, dict) or not disposition:
            disposition = ((getattr(model, "fit_manifest", None) or {})
                           .get("evidenceDisposition") or {})
        model_dispositions.append(copy.deepcopy(disposition))
    bundle_disposition = _c19b_merge_disposition_summaries(
        model_dispositions)
    any_synthetic_model = any(
        bool(getattr(model, "synthetic_only", False))
        or bool(((getattr(model, "fit_manifest", None) or {})
                 .get("syntheticOnly"))) for _fold, model in fitted_models)
    effective_synthetic_only = bool(synthetic_only or any_synthetic_model
                                    or bundle_disposition.get("syntheticOnly"))
    if bundle_disposition and not effective_synthetic_only:
        bundle_disposition = copy.deepcopy(bundle_disposition)
        bundle_disposition["syntheticOnly"] = False
    artifacts = []
    fold_entries = []
    scoring_versions = set()
    feature_hashes = set()
    for fold, model in fitted_models:
        fold = int(fold)
        artifact_rel = f"fold_{fold}"
        artifact_dir = output_dir / artifact_rel
        manifest = model.save_artifact(artifact_dir)
        artifact_manifest_sha = _raw_file_sha256(
            artifact_dir / "artifact_manifest.json")
        scoring_versions.add(model_module.scoring_version(
            model.scoring_weights))
        feature_hashes.add(mf.feature_columns_sha256(model.feature_columns))
        artifact_entry = {
            "fold": fold,
            "artifactDir": artifact_rel,
            "artifactKind": ARTIFACT_KIND,
            "artifactVersion": FOLD_ARTIFACT_VERSION,
            "artifactManifestFileSha256": artifact_manifest_sha,
            "artifactManifestSha256": manifest.get("manifestSha256"),
            "fitManifestSha256": canonical_sha256(model.fit_manifest),
            "countHeadTrainingBindingSha256": (
                (model.fit_manifest or {}).get(
                    "countHeadTrainingBindingSha256")),
            "files": {
                name: {
                    "bytes": (artifact_dir / name).stat().st_size,
                    "sha256": _raw_file_sha256(artifact_dir / name),
                } for name in sorted((manifest.get("files") or {}))},
            "modes": dict(model.modes),
            "syntheticOnly": bool(model.synthetic_only),
            "authoritative": bool(model.artifact_authoritative),
            "diagnosticOnly": bool(not model.artifact_authoritative),
            "evidenceKind": model.evidence_kind,
            "evidenceDisposition": copy.deepcopy(
                getattr(model, "evidence_disposition", None) or {}),
        }
        artifacts.append(artifact_entry)
        report = copy.deepcopy(fold_reports.get(fold) or {})
        report.update({
            "fold": fold,
            "status": "fitted",
            "artifactDir": artifact_rel,
            "artifactManifestFileSha256": artifact_manifest_sha,
            "artifactManifestSha256": manifest.get("manifestSha256"),
            "fitManifestSha256": canonical_sha256(model.fit_manifest),
            "staticFitCutoff": model.static_fit_cutoff,
            "trainingCutoff": model.training_cutoff,
            "validationWindow": copy.deepcopy(model.validation_window),
            "modes": dict(model.modes),
            "artifactFlags": copy.deepcopy(model.artifact_flags),
            "evidenceKind": model.evidence_kind,
            "evidenceDisposition": copy.deepcopy(
                getattr(model, "evidence_disposition", None) or {}),
            "authoritative": bool(model.artifact_authoritative),
            "diagnosticOnly": bool(not model.artifact_authoritative),
            "syntheticOnly": bool(model.synthetic_only),
            "countHeadTrainingBindingSha256": (
                (model.fit_manifest or {}).get(
                    "countHeadTrainingBindingSha256")),
            "summary": _compact_fold_payload(model.fold_summary()),
        })
        fold_entries.append(report)
    for fold, report in sorted(fold_reports.items()):
        if fold in {int(entry[0]) for entry in fitted_models}:
            continue
        blocked = copy.deepcopy(report)
        blocked.setdefault("status", "blocked")
        fold_entries.append(blocked)
    fold_entries.sort(key=lambda entry: int(entry.get("fold", 0)))
    total_requested = len(fold_entries)
    fitted_count = len(artifacts)
    if fitted_count == 0:
        status = "blocked"
    elif fitted_count < total_requested:
        status = "partial"
    else:
        status = "fitted"
    common_scoring = (next(iter(scoring_versions))
                      if len(scoring_versions) == 1 else None)
    common_feature_hash = (next(iter(feature_hashes))
                           if len(feature_hashes) == 1 else None)
    blockers = []
    for entry in fold_entries:
        if entry.get("status") != "fitted":
            blockers.append({
                "fold": entry.get("fold"),
                "status": entry.get("status"),
                "blocker": copy.deepcopy(entry.get("blocker")),
                "blockers": copy.deepcopy(entry.get("blockers") or []),
            })
    bundle_manifest = _json_clean({
        "bundleVersion": BUNDLE_VERSION,
        "bundleKind": BUNDLE_KIND,
        "moduleVersion": MODULE_VERSION,
        "candidateId": CANDIDATE_ID,
        "candidateVersion": CANDIDATE_VERSION,
        "foldArtifactVersion": FOLD_ARTIFACT_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "featureContractVersion": mf.CORRECTED_FEATURE_CONTRACT_VERSION,
        "featureColumnsSha256": common_feature_hash,
        "scoringVersion": common_scoring,
        "generatedAtUtc": generated_at_utc or _utc_now(),
        "status": status,
        "artifactCount": fitted_count,
        "foldCount": total_requested,
        "syntheticOnly": bool(effective_synthetic_only),
        "notRealOof": bool(effective_synthetic_only),
        "notRealEvidence": bool(
            effective_synthetic_only or not (
                fitted_count and all(entry.get("authoritative")
                                     for entry in artifacts))),
        "diagnosticOnly": bool(not (
            fitted_count and all(entry.get("authoritative")
                                 for entry in artifacts))),
        "authoritative": bool(
            fitted_count and all(entry.get("authoritative")
                                 for entry in artifacts)),
        "evidenceKind": (
            SYNTHETIC_EVIDENCE_KIND if effective_synthetic_only else
            (AUTHORITATIVE_EVIDENCE_KIND
             if fitted_count and all(entry.get("authoritative")
                                     for entry in artifacts)
             else "diagnostic_or_partial_non_authoritative")),
        "evidenceDisposition": _json_clean(bundle_disposition),
        "countCaseBindingVersion": C19B_BINDING_VERSION,
        "folds": fold_entries,
        "artifacts": artifacts,
        "blockers": blockers,
        "expectedInputsForAuthoritativeRun": list(
            AUTHORITATIVE_INPUT_REQUIREMENTS),
        "metadata": _json_clean(metadata or {}),
        "sourceVersions": {
            "moduleVersion": MODULE_VERSION,
            "candidateVersion": CANDIDATE_VERSION,
            "foldArtifactVersion": FOLD_ARTIFACT_VERSION,
            "bundleVersion": BUNDLE_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "featureContractVersion": mf.CORRECTED_FEATURE_CONTRACT_VERSION,
            "dispersionProtocolVersion": DISPERSION_PROTOCOL_VERSION,
            "tuningVersion": TUNING_VERSION,
        },
        "note": (
            "synthetic fixture artifact bundle only; not real OOF evidence"
            if effective_synthetic_only else
            "fold-specific count-head OOF bundle"),
    })
    bundle_manifest["manifestSha256"] = canonical_sha256(bundle_manifest)
    manifest_path = output_dir / "bundle_manifest.json"
    manifest_path.write_text(
        json.dumps(bundle_manifest, ensure_ascii=False, allow_nan=False,
                   sort_keys=True, indent=2) + "\n", encoding="utf-8")
    listed = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        if path == manifest_path:
            rel = "bundle_manifest.json"
        else:
            rel = path.relative_to(output_dir).as_posix()
        listed.append((rel, _raw_file_sha256(path), path.stat().st_size))
    sha_path = output_dir / "SHA256SUMS"
    sha_path.write_text(
        "".join(f"{digest}  {rel}\n" for rel, digest, _ in sorted(listed)),
        encoding="utf-8")
    return {
        "bundleDir": str(output_dir),
        "manifestPath": str(manifest_path),
        "manifestFileSha256": _raw_file_sha256(manifest_path),
        "sha256sumsPath": str(sha_path),
        "sha256sumsFileSha256": _raw_file_sha256(sha_path),
        "status": status,
        "artifactCount": fitted_count,
        "foldCount": total_requested,
        "bundle": bundle_manifest,
    }


def _compact_fold_payload(summary):
    if not isinstance(summary, dict):
        return {}
    # Drop bulk nested training metadata from compact bundle entries while
    # keeping fold identity, modes, dispersion, opportunity and calibration.
    compact = {key: copy.deepcopy(value) for key, value in summary.items()
               if key not in ("trainingMetadata",)}
    training = summary.get("trainingMetadata") or {}
    compact["foldMembership"] = {
        key: copy.deepcopy(value) for key, value in (
            training.get("foldMembership") or {}).items()
        if key not in ("includedOutcomeIds", "includedCaseIds")
    }
    compact["trainingOpportunity"] = copy.deepcopy(
        training.get("opportunity") or {})
    compact["earlierOofObservationCounts"] = copy.deepcopy(
        training.get("earlierOofObservationCounts") or {})
    return _json_clean(compact)


def verify_fold_bundle(path, *, require_authoritative=False,
                       load_models=True):
    path = Path(path)
    bundle_dir = path.parent if path.is_file() else path
    manifest_path = (path if path.is_file() else
                     bundle_dir / "bundle_manifest.json")
    if not manifest_path.exists():
        raise ValueError(f"bundle manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("bundleVersion") != BUNDLE_VERSION:
        raise ValueError(
            f"unsupported bundle version {manifest.get('bundleVersion')!r}; "
            f"expected {BUNDLE_VERSION!r}")
    if manifest.get("bundleKind") != BUNDLE_KIND:
        raise ValueError("artifact is not an A09c fold count bundle")
    recorded = manifest.get("manifestSha256")
    unsigned = {key: value for key, value in manifest.items()
                if key != "manifestSha256"}
    if recorded != canonical_sha256(unsigned):
        raise ValueError("bundle manifest hash mismatch")
    if manifest.get("moduleVersion") != MODULE_VERSION:
        raise ValueError(
            f"unsupported bundle module version {manifest.get('moduleVersion')!r}")
    if manifest.get("featureVersion") != mf.FEATURE_VERSION:
        raise ValueError("bundle featureVersion does not match current schema")
    if str(manifest.get("featureContractVersion") or "") != \
            mf.CORRECTED_FEATURE_CONTRACT_VERSION:
        raise ValueError("bundle featureContractVersion is stale/incompatible")
    sha_path = bundle_dir / "SHA256SUMS"
    if sha_path.exists():
        for line in sha_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                raise ValueError("malformed SHA256SUMS line in bundle")
            digest, rel = parts[0].strip(), parts[1].strip()
            if rel.startswith("*"):
                rel = rel[1:]
            target = bundle_dir / _safe_relative_dir(rel)
            if not target.exists():
                raise ValueError(f"bundle SHA256SUMS file missing: {rel}")
            if _raw_file_sha256(target) != digest:
                raise ValueError(f"bundle SHA256SUMS mismatch: {rel}")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("bundle manifest artifacts must be a list")
    folds = manifest.get("folds")
    if not isinstance(folds, list):
        raise ValueError("bundle manifest folds must be a list")
    if manifest.get("artifactCount") != len(artifacts):
        raise ValueError("bundle artifactCount disagrees with artifacts list")
    if manifest.get("status") == "blocked":
        if artifacts:
            raise ValueError("blocked bundle must not list fitted artifacts")
        if not (manifest.get("blockers") or []):
            raise ValueError("blocked bundle must record explicit blockers")
    elif not artifacts:
        raise ValueError("non-blocked bundle must contain at least one artifact")
    models = {}
    artifact_manifests = {}
    verification_entries = []
    seen_folds = set()
    scoring_versions = set()
    feature_hashes = set()
    for entry in artifacts:
        fold = entry.get("fold")
        if fold in seen_folds:
            raise ValueError(f"duplicate fold {fold} in bundle artifacts")
        seen_folds.add(fold)
        rel = _safe_relative_dir(entry.get("artifactDir"))
        artifact_dir = bundle_dir / rel
        if not artifact_dir.exists():
            raise ValueError(f"bundle artifact directory missing: {rel}")
        manifest_file = artifact_dir / "artifact_manifest.json"
        if not manifest_file.exists():
            raise ValueError(f"bundle artifact manifest missing: {rel}")
        actual_manifest_file_sha = _raw_file_sha256(manifest_file)
        if entry.get("artifactManifestFileSha256") not in (None, "") and \
                actual_manifest_file_sha != entry["artifactManifestFileSha256"]:
            raise ValueError(
                f"bundle artifact manifest file hash mismatch for fold {fold}")
        model, artifact_manifest = load_fold_artifact(
            artifact_dir, require_authoritative=require_authoritative)
        if entry.get("artifactManifestSha256") not in (None, "") and \
                artifact_manifest.get("manifestSha256") != \
                entry["artifactManifestSha256"]:
            raise ValueError(
                f"bundle artifact manifestSha256 mismatch for fold {fold}")
        if entry.get("fitManifestSha256") not in (None, "") and \
                canonical_sha256(model.fit_manifest) != \
                entry["fitManifestSha256"]:
            raise ValueError(
                f"bundle artifact fitManifestSha256 mismatch for fold {fold}")
        if entry.get("countHeadTrainingBindingSha256") not in (None, "") and \
                (model.fit_manifest or {}).get(
                    "countHeadTrainingBindingSha256") != \
                entry["countHeadTrainingBindingSha256"]:
            raise ValueError(
                f"bundle artifact countHeadTrainingBindingSha256 mismatch "
                f"for fold {fold}")
        if model.fold != fold:
            raise ValueError(
                f"artifact fold {model.fold!r} disagrees with bundle entry {fold!r}")
        if manifest.get("syntheticOnly") and not model.synthetic_only:
            raise ValueError(
                "bundle claims syntheticOnly but artifact does not")
        scoring_versions.add(model_module.scoring_version(model.scoring_weights))
        feature_hashes.add(mf.feature_columns_sha256(model.feature_columns))
        for file_name, file_meta in (entry.get("files") or {}).items():
            if Path(file_name).name != file_name:
                raise ValueError("bundle artifact file names must be basenames")
            target = artifact_dir / file_name
            if not target.exists():
                raise ValueError(
                    f"bundle artifact file missing: {rel}/{file_name}")
            if file_meta.get("sha256") not in (None, "") and \
                    _raw_file_sha256(target) != file_meta["sha256"]:
                raise ValueError(
                    f"bundle artifact file hash mismatch: {rel}/{file_name}")
        models[int(fold) if isinstance(fold, int) or str(fold).isdigit()
               else fold] = model if load_models else None
        artifact_manifests[fold] = artifact_manifest
        verification_entries.append({
            "fold": fold,
            "artifactDir": rel,
            "manifestSha256": artifact_manifest.get("manifestSha256"),
            "fitManifestSha256": canonical_sha256(model.fit_manifest),
            "syntheticOnly": bool(model.synthetic_only),
            "authoritative": bool(model.artifact_authoritative),
            "modes": dict(model.modes),
        })
    if len(scoring_versions) > 1:
        raise ValueError("bundle artifacts mix scoring versions")
    if len(feature_hashes) > 1:
        raise ValueError("bundle artifacts mix feature column identities")
    if manifest.get("scoringVersion") not in (None, "") and scoring_versions:
        if next(iter(scoring_versions)) != manifest["scoringVersion"]:
            raise ValueError("bundle scoringVersion disagrees with artifacts")
    if manifest.get("featureColumnsSha256") not in (None, "") and feature_hashes:
        if next(iter(feature_hashes)) != manifest["featureColumnsSha256"]:
            raise ValueError("bundle featureColumnsSha256 disagrees with artifacts")
    bundle_disposition = _c19b_inspect_evidence(
        {"bundleManifest": manifest},
        requested_evidence_kind=None,
        context="A09c fold count bundle evidence")
    bundle_markers = list(bundle_disposition.get("markerNames") or [])
    if bundle_markers and (
            require_authoritative or bool(manifest.get("authoritative"))
            or not bool(manifest.get("syntheticOnly"))):
        raise mr.ConsumerEvidenceError(
            "synthetic_real_evidence_conflict",
            "fold count bundle carries fixture/diagnostic markers while "
            f"claiming real/authority: {bundle_markers[:5]}")
    if bool(manifest.get("authoritative")) and not all(
            item.get("authoritative") for item in artifacts):
        raise mr.ConsumerEvidenceError(
            "invalid_fit_manifest",
            "bundle manifest claims authority but artifacts are "
            "non-authoritative")
    if require_authoritative and (
            manifest.get("syntheticOnly")
            or not all(item.get("authoritative") for item in artifacts)):
        raise mr.ConsumerEvidenceError(
            "non_authoritative_fit",
            "bundle is synthetic/diagnostic or non-authoritative and cannot "
            "satisfy an authoritative point-in-time gate")
    return {
        "valid": True,
        "bundleDir": str(bundle_dir),
        "manifestPath": str(manifest_path),
        "manifestFileSha256": _raw_file_sha256(manifest_path),
        "bundleVersion": BUNDLE_VERSION,
        "bundleKind": BUNDLE_KIND,
        "status": manifest.get("status"),
        "syntheticOnly": bool(manifest.get("syntheticOnly")),
        "notRealOof": bool(manifest.get("notRealOof")),
        "notRealEvidence": bool(manifest.get("notRealEvidence")),
        "diagnosticOnly": bool(manifest.get("diagnosticOnly")),
        "authoritative": bool(manifest.get("authoritative")),
        "evidenceKind": manifest.get("evidenceKind"),
        "evidenceDisposition": copy.deepcopy(
            manifest.get("evidenceDisposition") or bundle_disposition),
        "markerNames": bundle_markers,
        "artifactCount": len(artifacts),
        "foldCount": len(folds),
        "scoringVersion": (
            next(iter(scoring_versions)) if scoring_versions else None),
        "featureColumnsSha256": (
            next(iter(feature_hashes)) if feature_hashes else None),
        "artifacts": verification_entries,
        "blockers": copy.deepcopy(manifest.get("blockers") or []),
        "bundle": manifest,
        "models": models,
        "artifactManifests": artifact_manifests,
    }


def load_fold_bundle(path, *, require_authoritative=False):
    return verify_fold_bundle(
        path, require_authoritative=require_authoritative, load_models=True)


def select_fold_for_case(models_by_fold, case):
    """Select the fold artifact whose validation window covers the case."""
    target_day = str(case.get("targetDate", ""))[:10]
    matching = []
    for fold, model in sorted(models_by_fold.items()):
        window = model.validation_window or {}
        start = window.get("validationStart")
        end = window.get("validationEnd")
        if start and end and str(start)[:10] <= target_day <= str(end)[:10]:
            if not replay.cutoff_precedes_origin(
                    model.training_cutoff, case.get("origin")):
                raise mr.ConsumerEvidenceError(
                    "fit_cutoff_not_before_origin",
                    f"fold {fold} cutoff {model.training_cutoff} is not strictly "
                    f"before case origin {case.get('origin')}")
            matching.append((fold, model))
    if not matching:
        raise ValueError(
            f"no fold artifact validation window covers targetDate {target_day}")
    if len(matching) > 1:
        raise ValueError(
            f"multiple fold artifacts cover targetDate {target_day}: "
            f"{[fold for fold, _ in matching]}")
    return matching[0]


def fit_fold_count_oof_bundle(
        cases, outcomes, *, output_dir, revision_store=None,
        folds=None, exposure_fixtures=None, scoring_weights=None,
        feature_columns=None, feature_level=DEFAULT_FEATURE_LEVEL,
        seed=mc.MODEL_SEED, hgb_params=None, hgb_grid=None,
        tune_hgb=True, shape_grid=mc.SHAPE_GRID,
        earlier_oof_folds=DEFAULT_EARLIER_OOF_FOLDS,
        exposure_samples=DEFAULT_EXPOSURE_SAMPLES,
        exposure_fallback="generated_pregame",
        require_authoritative=True, require_input_provenance=True,
        include_provisional_diagnostic=False,
        opportunity_min_rows=DEFAULT_OPPORTUNITY_MIN_ROWS,
        opportunity_evidence=None,
        opportunity_source_verifier=None,
        synthetic_only=False, execution_timestamp=None,
        generated_at_utc=None, overwrite=False,
        evaluate_validation=True, progress=None,
        validation_mode="production", source_verifier=None):
    """Fit all requested rolling folds and write a portable fold artifact bundle."""
    scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    if validation_mode not in EVIDENCE_VALIDATION_MODES:
        raise ValueError(
            f"unsupported evidence validation mode {validation_mode!r}; "
            f"expected one of {list(EVIDENCE_VALIDATION_MODES)}")
    plan = build_fold_plan(
        cases, outcomes, revision_store=revision_store, folds=folds,
        scoring_weights=scoring_weights,
        require_authoritative=require_authoritative,
        execution_timestamp=execution_timestamp,
        model_version=CANDIDATE_VERSION,
        calibration_version=DISPERSION_PROTOCOL_VERSION,
        preprocessing_version=DEFAULT_PREPROCESSING_VERSION)
    fold_reports = []
    fitted_models = []
    fixtures = normalize_exposure_fixtures(exposure_fixtures)
    outcomes_map = _outcome_map(outcomes)
    for fold_block in plan.get("folds") or []:
        fold_id = fold_block.get("fold")
        if progress:
            progress(f"fitting fold {fold_id}")
        fold_report = {
            "fold": fold_id,
            "status": "blocked",
            "staticFitCutoff": fold_block.get("staticFitCutoff"),
            "validationWindow": {
                "validationStart": fold_block.get("validationStart"),
                "validationEnd": fold_block.get("validationEnd"),
                "trainEnd": fold_block.get("trainEnd"),
                "staticFitCutoff": fold_block.get("staticFitCutoff"),
                "earliestValidationOrigin": fold_block.get(
                    "earliestValidationOrigin"),
            },
            "foldPlanSummary": copy.deepcopy(fold_block),
        }
        try:
            model = fit_fold_count_head(
                fold_spec=fold_block, cases=cases, outcomes=outcomes,
                revision_store=revision_store,
                exposure_fixtures=fixtures,
                feature_columns=feature_columns,
                feature_level=feature_level,
                scoring_weights=scoring_weights, seed=seed,
                hgb_params=hgb_params, hgb_grid=hgb_grid,
                tune_hgb=tune_hgb, shape_grid=shape_grid,
                earlier_oof_folds=earlier_oof_folds,
                exposure_samples=exposure_samples,
                exposure_fallback=exposure_fallback,
                require_authoritative=require_authoritative,
                require_input_provenance=require_input_provenance,
                include_provisional_diagnostic=include_provisional_diagnostic,
                opportunity_min_rows=opportunity_min_rows,
                opportunity_evidence=opportunity_evidence,
                opportunity_source_verifier=opportunity_source_verifier,
                synthetic_only=synthetic_only,
                execution_timestamp=execution_timestamp,
                progress=progress,
                validation_mode=validation_mode,
                source_verifier=source_verifier)
        except CountOOFBlockerError as error:
            fold_report["status"] = "blocked"
            fold_report["blocker"] = error.to_dict()
            fold_report["blockers"] = [error.to_dict()]
            fold_reports.append(fold_report)
            continue
        except ValueError as error:
            blocker = {
                "code": "a09c_fold_fit_error",
                "message": f"{type(error).__name__}: {error}",
                "details": {"fold": fold_id},
            }
            fold_report["status"] = "blocked"
            fold_report["blocker"] = blocker
            fold_report["blockers"] = [blocker]
            fold_reports.append(fold_report)
            continue
        training = model.training_metadata or {}
        membership = training.get("foldMembership") or {}
        fold_report.update({
            "status": "fitted",
            "staticFitCutoff": model.static_fit_cutoff,
            "trainingCutoff": model.training_cutoff,
            "validationWindow": copy.deepcopy(model.validation_window),
            "trainedRows": model.trained_rows,
            "trainingOutcomeCount": membership.get("includedOutcomeCount"),
            "trainingCaseCount": membership.get("includedCaseCount"),
            "trainingOutcomeIdsSha256": membership.get(
                "includedOutcomeIdsSha256"),
            "trainingCaseIdsSha256": membership.get("includedCaseIdsSha256"),
            "includedAuthoritativeOutcomeCount": membership.get(
                "includedAuthoritativeOutcomeCount"),
            "includedDiagnosticOutcomeCount": membership.get(
                "includedDiagnosticOutcomeCount"),
            "provisionalDisciplineExcludedCount": membership.get(
                "provisionalDisciplineExcludedCount"),
            "outcomeExclusionReasons": membership.get(
                "outcomeExclusionReasons"),
            "caseExclusionReasons": membership.get("caseExclusionReasons"),
            "allOutcomeWeightSumsOne": membership.get(
                "allOutcomeWeightSumsOne"),
            "modes": dict(model.modes),
            "dispersionSummary": {
                stat: {
                    "pooledShape": (model.dispersion.get("stats", {}).get(
                        stat) or {}).get("pooledShape"),
                    "groupShapeCount": len((model.dispersion.get("stats", {}).get(
                        stat) or {}).get("groupShapes") or {}),
                    "selectionMethod": (model.dispersion.get("stats", {}).get(
                        stat) or {}).get("selectionMethod"),
                } for stat in STATS},
            "opportunityTableAvailable": bool(
                model.opportunity_table_available),
            "opportunity": _json_clean(model.opportunity_summary()),
            "artifactFlags": copy.deepcopy(model.artifact_flags),
            "evidenceKind": model.evidence_kind,
            "evidenceDisposition": copy.deepcopy(
                model.evidence_disposition),
            "authoritative": bool(model.artifact_authoritative),
            "diagnosticOnly": bool(not model.artifact_authoritative),
            "syntheticOnly": bool(model.synthetic_only),
            "countHeadTrainingBindingSha256": (
                (model.fit_manifest or {}).get(
                    "countHeadTrainingBindingSha256")),
        })
        if evaluate_validation:
            validation_cases = []
            start = (model.validation_window or {}).get("validationStart")
            end = (model.validation_window or {}).get("validationEnd")
            for case in cases:
                day = str(case.get("targetDate", ""))[:10]
                if start and end and str(start)[:10] <= day <= str(end)[:10]:
                    validation_cases.append(case)
            if validation_cases:
                try:
                    evaluation = evaluate_fold_model(
                        model, validation_cases, outcomes_map,
                        exposure_fixtures=fixtures,
                        scoring_weights=scoring_weights)
                    # Persist compact validation summary/hashes in the fold
                    # report; full per-case validation entries are never
                    # embedded in bundle manifests.
                    compact_evaluation = {
                        key: copy.deepcopy(value)
                        for key, value in evaluation.items()
                        if key != "cases"}
                    compact_evaluation["casesSha256"] = evaluation.get(
                        "casesSha256")
                    fold_report["validationEvaluation"] = compact_evaluation
                    fold_report["validationCoverage"] = evaluation["coverage"]
                except Exception as error:
                    fold_report["validationEvaluationError"] = (
                        f"{type(error).__name__}: {error}")
        fold_reports.append(fold_report)
        fitted_models.append((fold_id, model))
    metadata = {
        "foldPlan": plan,
        "requireAuthoritative": bool(require_authoritative),
        "requireInputProvenance": bool(require_input_provenance),
        "includeProvisionalDiagnostic": bool(include_provisional_diagnostic),
        "evaluateValidation": bool(evaluate_validation),
        "exposureFixturesProvided": len(fixtures),
        "scoringWeights": _json_clean(scoring_weights),
        "seed": int(seed),
        "earlierOofFolds": int(earlier_oof_folds),
        "exposureSamples": int(exposure_samples),
        "exposureFallback": exposure_fallback,
        "syntheticOnly": bool(synthetic_only),
        "validationMode": validation_mode,
        "evidenceDispositions": [
            copy.deepcopy(getattr(model, "evidence_disposition", None) or {})
            for _fold_id, model in fitted_models],
    }
    if output_dir is None:
        raise ValueError("output_dir is required to write fold artifacts")
    written = write_fold_bundle(
        output_dir, fitted_models, fold_reports,
        generated_at_utc=generated_at_utc,
        synthetic_only=synthetic_only, metadata=metadata,
        overwrite=overwrite)
    written["foldReports"] = _json_clean(fold_reports)
    return written


# ----------------------------------------------------------------synthetic fixtures
def _coherent_shooting_counts(pts):
    pts = int(pts or 0)
    ftm = min(3, max(0, pts % 3 if pts < 6 else (pts % 2)))
    remaining = pts - ftm
    fg3m = min(3, remaining // 3) if remaining >= 3 else 0
    if (remaining - fg3m) % 2:
        if fg3m > 0:
            fg3m -= 1
        elif ftm > 0:
            ftm -= 1
            remaining = pts - ftm
        else:
            fg3m = 1
            remaining = pts - ftm
    if (remaining - fg3m) % 2:
        fg3m = max(0, fg3m - 1)
        remaining = pts - ftm
    fgm = max(0, (remaining - fg3m) // 2)
    if 2 * fgm + fg3m + ftm != pts:
        # Deterministic safe fallback: all field goals, no threes.
        fg3m = 0
        ftm = min(pts, 2)
        remaining = pts - ftm
        fgm = max(0, remaining // 2)
        if 2 * fgm + ftm != pts:
            ftm = pts % 2
            fgm = (pts - ftm) // 2
    fga = fgm + 8
    fg3a = fg3m + 3
    fta = ftm + 2
    return fgm, fga, fg3m, fg3a, ftm, fta


def synthetic_feature_vector(base_minutes, *, role="starter",
                             opportunity=False, opp_values=None):
    values = [None] * len(mf.FEATURE_COLUMNS)
    base = {
        "hmm_predictive_p50": float(base_minutes),
        "hmm_predictive_p10": max(1.0, float(base_minutes) - 6.0),
        "hmm_predictive_p90": min(47.0, float(base_minutes) + 6.0),
        "ew_minutes_mean": float(base_minutes),
        "hist_minutes_mean_l8": float(base_minutes),
        "hist_minutes_mean_l20": float(base_minutes),
        "quarter_ot_game_rate": 0.05,
        "history_zero": 0.0,
        "opportunity_available": 1.0 if opportunity else 0.0,
    }
    if opportunity:
        base.update({
            "opp_live_ball_turnovers_committed_per100": float(
                (opp_values or {}).get(
                    "opp_live_ball_turnovers_committed_per100", 14.0)),
            "opp_near_rim_fga_per100": float(
                (opp_values or {}).get("opp_near_rim_fga_per100", 20.0)),
        })
    for name, value in base.items():
        if name in mf.FEATURE_INDEX and value is not None:
            values[mf.FEATURE_INDEX[name]] = float(value)
    return values


def build_synthetic_fold_fixture(*, players_per_date=2, draw_count=8,
                                 include_opportunity=False, zero_stat=None,
                                 seed=9090, primary_scoring=None):
    """Build deterministic SYNTHETIC rolling-fold inputs (never real evidence)."""
    if zero_stat not in (None, *STATS):
        raise ValueError(f"unknown zero_stat: {zero_stat!r}")
    scoring_weights = dict(primary_scoring or mr.PRIMARY_WEIGHTS)
    scoring_version = model_module.scoring_version(scoring_weights)
    league = mr.PRIMARY_LEAGUE["leagueId"]
    target_dates = (
        "2025-10-27", "2025-11-05", "2025-11-14", "2025-11-24",
        "2025-12-03", "2025-12-11", "2025-12-18",
        "2026-01-01", "2026-01-12", "2026-01-22",
        "2026-01-29", "2026-02-09", "2026-02-19",
        "2026-02-26", "2026-03-09", "2026-03-19",
        "2026-03-26", "2026-04-06", "2026-04-20",
        "2026-05-04", "2026-06-01", "2026-07-06", "2026-08-03",
        "2026-09-01", "2026-09-14",
        "2026-10-01", "2026-10-12", "2026-10-22",
        "2026-10-29", "2026-11-09", "2026-11-19",
    )
    revision_rows = []
    cases = []
    outcomes = {}
    exposure_fixtures = {}
    for date_index, day in enumerate(target_dates):
        day_date = date.fromisoformat(day)
        known = (day_date + timedelta(days=1)).isoformat() + "T12:00:00+00:00"
        for player_index in range(int(players_per_date)):
            game = f"00226{date_index:03d}{player_index:02d}"
            player = f"9{date_index:03d}{player_index:02d}"
            role = "starter" if player_index == 0 else "bench"
            history = ("established_20_plus" if player_index == 0
                       else "developing_5_19")
            base_minutes = (32.0 + (date_index % 5) * 0.6
                            if role == "starter"
                            else 16.0 + (date_index % 4) * 0.7)
            minutes = round(
                min(46.0, base_minutes + ((date_index * 7 + player_index * 3) % 5) * 0.3),
                2)
            counts = {
                "oreb": int((date_index + player_index) % 3) + (
                    1 if role == "starter" and date_index % 4 == 0 else 0),
                "dreb": int(round(minutes * (
                    0.19 + 0.02 * ((date_index + player_index) % 3)))),
                "ast": int(round(minutes * (
                    0.12 + 0.025 * ((date_index * 2 + player_index) % 3)))) + (
                    1 if role == "starter" and date_index % 5 == 0 else 0),
                "stl": (2 if date_index % 13 == 0 and player_index == 0 else
                        (1 if (date_index + player_index) % 4 in (0, 1) else 0)),
                "blk": (2 if date_index % 17 == 0 and player_index == 0 else
                        (1 if (date_index * 2 + player_index) % 5 == 0 else 0)),
                "tov": int((date_index + player_index) % 4) + (
                    1 if role == "starter" else 0),
            }
            if zero_stat:
                counts[zero_stat] = 0
            pts = 8 + ((date_index * 5 + player_index * 7) % 25)
            fgm, fga, fg3m, fg3a, ftm, fta = _coherent_shooting_counts(pts)
            row = {
                "player": player, "game": game, "date": day,
                "team": "1610612738", "opponent": "1610612747",
                "status": "played", "min": float(minutes), "pts": int(pts),
                "fgm": int(fgm), "fga": int(fga), "fg3m": int(fg3m),
                "fg3a": int(fg3a), "ftm": int(ftm), "fta": int(fta),
                "oreb": int(counts["oreb"]), "dreb": int(counts["dreb"]),
                "ast": int(counts["ast"]), "stl": int(counts["stl"]),
                "blk": int(counts["blk"]), "tov": int(counts["tov"]),
                "pf": int((date_index + player_index) % 5),
                "tf": 0, "ff": 0, "starter": role == "starter",
                "disciplineVerified": True, "current": True,
                "known_from": known,
            }
            revision_rows.append(row)
            outcome = mf.build_outcome_record(
                row, league=league, season=mf.season_for_date(day))
            outcome["gradingFinal"] = {
                "version": mf.GRADING_FINAL_VERSION,
                "source": "synthetic_fixture_only_not_real_oof",
                "finalVerified": True,
            }
            outcome["revisionKnownFrom"] = known
            outcome["authoritative"] = True
            if include_opportunity:
                opp_values = {
                    "reboundChances": float(
                        counts["oreb"] + counts["dreb"] + 2 +
                        (date_index + player_index) % 4),
                    "potentialAssists": float(
                        counts["ast"] + 3 +
                        (date_index * 2 + player_index) % 5),
                    "opponentLiveBallTurnovers": float(
                        counts["stl"] + 2 +
                        (date_index + player_index) % 3),
                    "opponentNearRimFga": float(
                        counts["blk"] + 4 +
                        (date_index + player_index * 2) % 4),
                }
                opp_observed = ((day_date + timedelta(days=1)).isoformat()
                                + "T06:00:00+00:00")
                outcome["opportunityEvidence"] = od.build_opportunity_record(
                    opp_values,
                    source_id="synthetic_fixture_only_not_real_oof",
                    source_revision_id=(
                        f"synthetic-opportunity:{game}:{player}:rev1"),
                    observed_at=opp_observed,
                    game_id=game, player_id=player, target_date=day,
                    team_id=row["team"], opponent_team_id=row["opponent"],
                    units="game_count", evidence_kind="synthetic_fixture",
                    synthetic_only=True, not_real_evidence=True,
                    fixture_only=True, diagnostic_only=True,
                    source_fields={
                        "ast": "potentialAssists",
                        "oreb": "reboundChances",
                        "dreb": "reboundChances",
                        "stl": "opponentLiveBallTurnovers",
                        "blk": "opponentNearRimFga",
                    })
                outcome["opportunityVerified"] = True
                outcome["opportunityAvailableFrom"] = opp_observed
            outcomes[outcome["outcomeId"]] = outcome
            for offset in mf.ORIGIN_LEAD_OFFSETS_DAYS:
                origin_day = day_date - timedelta(days=offset)
                origin = origin_day.isoformat() + "T12:00:00+00:00"
                case_id = replay.case_id(origin, day, player, game)
                available = (replay.parse_timestamp(origin)
                             - timedelta(hours=6)).isoformat()
                feature_values = synthetic_feature_vector(
                    base_minutes, role=role, opportunity=include_opportunity)
                def _aggregate_ref(source, revision_id):
                    return {
                        "source": source, "revisionId": revision_id,
                        "availableAt": available,
                        "evidenceQuality": "recorded_observation",
                        "componentCount": 1,
                        "componentRevisionIdsSha256":
                            replay.canonical_sha256([revision_id]),
                    }
                entries = [
                    _aggregate_ref(
                        "appearances",
                        f"rev:appearances:{game}:{player}:{offset}"),
                    _aggregate_ref(
                        "hmm", f"rev:hmm:{origin}"),
                    _aggregate_ref(
                        "quarterEvidence",
                        f"rev:quarter:{game}:{player}:{offset}"),
                    {"source": "identityRoster",
                     "revisionId": f"rev:identity:{origin}",
                     "availableAt": available,
                     "evidenceQuality": "recorded_observation"},
                    {"source": "schedule",
                     "revisionId": f"rev:schedule:{origin}",
                     "availableAt": available,
                     "evidenceQuality": "verified_source_artifact"},
                    {"source": "scoring",
                     "revisionId": f"rev:scoring:{scoring_version}",
                     "availableAt": available,
                     "evidenceQuality": "recorded_observation"},
                ]
                if include_opportunity:
                    entries.append({
                        "source": "opportunityFeatures",
                        "revisionId": f"rev:opportunity:{game}:{player}:{offset}",
                        "availableAt": available,
                        "evidenceQuality": "recorded_observation",
                    })
                provenance_sources = {
                    "roleEvents": {
                        "status": "no_events_known_at_origin",
                        "explicitFallback": True, "eventCount": 0},
                }
                if not include_opportunity:
                    provenance_sources["opportunityFeatures"] = {
                        "status": "disabled_not_requested",
                        "explicitFallback": True}
                provenance = mf.make_case_input_provenance(
                    entries, origin=origin, player_id=player, game_id=game,
                    target_date=day, sources=provenance_sources,
                    features=feature_values,
                    case_universe=mf.make_origin_universe_record())
                case = {
                    "recordType": "preGameCase",
                    "caseContractVersion": mf.CONTRACT_VERSION,
                    "caseId": case_id,
                    "outcomeId": outcome["outcomeId"],
                    "league": league,
                    "season": mf.season_for_date(day),
                    "scoringVersion": scoring_version,
                    "featureVersion": mf.FEATURE_VERSION,
                    "featureColumnsVersion": mf.FEATURE_VERSION,
                    "featureColumnsSha256": mf.feature_columns_sha256(),
                    "origin": origin,
                    "informationCutoff": origin,
                    "knownDateBound": origin[:10],
                    "targetDate": day,
                    "forecastLeadHours": float(offset * 24),
                    "leadBucket": mf.lead_bucket(float(offset * 24)),
                    "originLeadOffsetDays": int(offset),
                    "gameId": game, "playerId": player,
                    "team": "1610612738", "opponent": "1610612747",
                    "homeAway": "home",
                    "caseWeight": 1.0 / float(len(mf.ORIGIN_LEAD_OFFSETS_DAYS)),
                    "outcomeWeight": 1.0,
                    "seed": int(mf.case_seed(
                        origin, day, game, player, scoring_version,
                        mf.FEATURE_VERSION)),
                    "split": mf.split_for_date(day),
                    "features": feature_values,
                    "featureVectorLength": len(mf.FEATURE_COLUMNS),
                    "coverage": {
                        "status": "usable", "reasons": [],
                        "usableForPlayedModeling": True,
                        "statusOverride": False,
                        "forecastBasisOnOverride": None,
                    },
                    "knownStatus": {
                        "reported": False, "raw": None, "category": None,
                        "override": False, "publishedAt": None,
                        "provenance": "synthetic_fixture_no_report",
                    },
                    "strata": {
                        "roleBucket": role, "historyBucket": history,
                        "leadBucket": mf.lead_bucket(float(offset * 24)),
                        "rookieBucket": (
                            "rookie_1_4_games" if history == "developing_5_19"
                            else "experienced_5_plus_games"),
                        "restBucket": "normal_rest_4_plus",
                        "tradeBucket": "no_known_recent_trade",
                        "identityBucket": "synthetic_fixture_only",
                    },
                    "targetScheduledTipoff": f"{day}T19:00:00Z",
                    "inputProvenance": provenance,
                    "revisionAware": True,
                    "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
                    "datasetContractVersion": mf.CORRECTED_DATASET_VERSION,
                    "sourceVersions": {
                        "featureVersion": mf.FEATURE_VERSION,
                        "caseContractVersion": mf.CONTRACT_VERSION,
                    },
                }
                universe = mf.make_origin_universe_record()
                case["caseUniverse"] = universe
                case["coverage"] = dict(
                    case.get("coverage") or {},
                    **mf.make_origin_universe_coverage(
                        universe, team=case["team"],
                        opponent=case["opponent"]))
                case["pointInTime"] = mf.validate_case_input_provenance(
                    provenance, origin=origin, require_authoritative=True,
                    allow_diagnostic=False, raise_on_leakage=True,
                    raise_on_non_authoritative=False, case=case)
                cases.append(case)
                exposure_fixtures[case_id] = build_a09c_synthetic_exposure(
                    case, draw_count=draw_count, seed=case["seed"])
    revision_store = mf._c25_engineering_sqlite_fixture_store(revision_rows)
    metadata = {
        "fixtureVersion": SYNTHETIC_FIXTURE_VERSION,
        "syntheticOnly": True,
        "notRealEvidence": True,
        "notRealOof": True,
        "evidenceKind": SYNTHETIC_EVIDENCE_KIND,
        "description": (
            "deterministic synthetic rolling-fold count-head fixture; "
            "never real player/game/OOF evidence"),
        "targetDates": list(target_dates),
        "playersPerDate": int(players_per_date),
        "drawCount": int(draw_count),
        "includeOpportunity": bool(include_opportunity),
        "zeroStat": zero_stat,
        "seed": int(seed),
        "caseCount": len(cases),
        "outcomeCount": len(outcomes),
        "revisionRowCount": len(revision_rows),
        "exposureFixtureCount": len(exposure_fixtures),
        "scoringWeights": _json_clean(scoring_weights),
        "scoringVersion": scoring_version,
        "featureVersion": mf.FEATURE_VERSION,
        "featureColumnsSha256": mf.feature_columns_sha256(),
        "caseSeedRule": (
            "mf.case_seed(origin,targetDate,gameId,playerId,scoringVersion,"
            "featureVersion)"),
    }
    return {
        "cases": cases,
        "outcomes": outcomes,
        "revisionRows": revision_rows,
        "revisionStore": revision_store,
        "exposureFixtures": exposure_fixtures,
        "metadata": metadata,
    }


def build_synthetic_fold_contract(fixture=None):
    """Compact synthetic contract fixture summary (deterministic)."""
    if fixture is None:
        fixture = build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8, include_opportunity=False,
            seed=9090)
    metadata = fixture["metadata"]
    first_case = fixture["cases"][0]
    example_exposure = fixture["exposureFixtures"][first_case["caseId"]]
    window_by_fold = {}
    for fold in mf.ROLLING_FOLDS:
        start = fold["validationStart"]
        end = fold["validationEnd"]
        dates = sorted({day for day in metadata["targetDates"]
                        if start <= day <= end})
        window_by_fold[str(fold["fold"])] = {
            "validationStart": start, "validationEnd": end,
            "trainEnd": fold["trainEnd"],
            "syntheticTargetDatesInWindow": dates,
        }
    cases = fixture["cases"]
    outcomes = fixture["outcomes"]
    revision_rows = fixture["revisionRows"]
    content_sha = canonical_sha256({
        "cases": cases,
        "outcomes": outcomes,
        "revisionRows": revision_rows,
    })
    exposure_content_sha = canonical_sha256(fixture["exposureFixtures"])
    return _json_clean({
        "schemaVersion": "a09c-synthetic-fold-contract-1",
        "fixtureVersion": SYNTHETIC_FIXTURE_VERSION,
        "syntheticOnly": True,
        "notRealEvidence": True,
        "notRealOof": True,
        "evidenceKind": SYNTHETIC_EVIDENCE_KIND,
        "warning": (
            "SYNTHETIC CONTRACT DATA ONLY - NOT REAL PLAYER/GAME/OOF "
            "EVIDENCE. Never import into real evidence/DB or count toward "
            "coverage or release gates."),
        "featureVersion": mf.FEATURE_VERSION,
        "featureContractVersion": mf.CORRECTED_FEATURE_CONTRACT_VERSION,
        "scoringVersion": metadata["scoringVersion"],
        "scoringWeights": metadata["scoringWeights"],
        "rollingFolds": [dict(fold) for fold in mf.ROLLING_FOLDS],
        "syntheticFoldWindows": window_by_fold,
        "targetDates": metadata["targetDates"],
        "counts": {
            "caseCount": metadata["caseCount"],
            "outcomeCount": metadata["outcomeCount"],
            "revisionRowCount": metadata["revisionRowCount"],
            "exposureFixtureCount": metadata["exposureFixtureCount"],
            "drawCount": metadata["drawCount"],
            "playersPerDate": metadata["playersPerDate"],
        },
        "builderContentSha256": content_sha,
        "exposureFixturesContentSha256": exposure_content_sha,
        "exampleSyntheticExposureFixture": example_exposure,
        "expectedFoldTrainingEligibility": {
            "cutoffRule": (
                "A01b static fold fit cutoff strictly before earliest "
                "validation case origin; labels known at cutoff only"),
            "reservedDiagnosticUsed": False,
            "validationOutcomesUsedForFit": False,
        },
        "authoritativeInputRequirements": list(
            AUTHORITATIVE_INPUT_REQUIREMENTS),
    })


# ---------------------------------------------------------------------------
# Input / output helpers and CLI
def _exposure_fixtures_sha256(fixtures):
    normalized = normalize_exposure_fixtures(fixtures)
    if not normalized:
        return None
    return canonical_sha256({
        case_id: fixture for case_id, fixture in sorted(normalized.items())})


def write_count_oof_input(path, fixture):
    payload = _json_clean({
        "inputVersion": "a09c-count-oof-input-1",
        "metadata": copy.deepcopy(fixture.get("metadata") or {}),
        "cases": fixture["cases"],
        "outcomes": [fixture["outcomes"][oid]
                     for oid in sorted(fixture["outcomes"])],
        "revisionRows": fixture.get("revisionRows") or [],
        "exposureFixtures": fixture.get("exposureFixtures") or {},
    })
    return _write_json(path, payload, compact=False)


def load_count_oof_input(path, *, db_path=None):
    path = Path(path)
    revision_rows = None
    exposure_fixtures = {}
    metadata = {}
    outcomes = {}
    if path.is_dir():
        dataset = mf.read_feature_dataset(path)
        cases = dataset["cases"]
        outcomes = _outcome_map(dataset["outcomes"])
        manifest = dataset.get("manifest") or {}
        metadata = {"datasetManifest": manifest}
        for name, target in (("revision_rows.json", "revisionRows"),
                             ("exposure_fixtures.json", "exposureFixtures")):
            sidecar = path / name
            if sidecar.exists():
                loaded = json.loads(sidecar.read_text(encoding="utf-8"))
                if target == "revisionRows":
                    revision_rows = loaded
                else:
                    exposure_fixtures = loaded
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "cases" not in payload:
            raise ValueError(
                "count OOF input JSON must be an object with cases/outcomes")
        cases = list(payload.get("cases") or [])
        outcomes = _outcome_map(payload.get("outcomes") or {})
        revision_rows = payload.get("revisionRows")
        exposure_fixtures = payload.get("exposureFixtures") or {}
        metadata = copy.deepcopy(payload.get("metadata") or {})
        metadata.setdefault("inputVersion", payload.get("inputVersion"))
    revision_store = None
    if revision_rows is not None:
        payload_store = {"rows": revision_rows}
        metadata_kind = str(metadata.get("evidenceKind") or "").casefold()
        if (metadata.get("syntheticOnly") or metadata.get("notRealEvidence")
                or metadata.get("notRealOof")
                or any(token in metadata_kind for token in
                       ("synthetic", "fixture", "diagnostic"))):
            payload_store.update({
                "syntheticOnly": True,
                "notRealEvidence": True,
                "evidenceKind": (
                    metadata.get("evidenceKind") or "synthetic_fixture"),
            })
        revision_store = mf.OutcomeRevisionStore(payload_store)
    if db_path not in (None, ""):
        db_path = Path(db_path)
        uri = "file:" + str(db_path.resolve()) + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            # D02: the store keeps the read-only connection open so external
            # verification can re-resolve retained rows on validation.
            revision_store = mf.OutcomeRevisionStore(conn)
        except Exception:
            conn.close()
            raise
    return {
        "cases": cases,
        "outcomes": outcomes,
        "revision_store": revision_store,
        "exposure_fixtures": normalize_exposure_fixtures(exposure_fixtures),
        "metadata": metadata,
        "sourcePath": str(path),
    }


def _parse_hgb_grid(text):
    if not text:
        return None
    grid = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            leaves, leaf = item.split(":", 1)
            grid.append({"max_leaf_nodes": int(leaves),
                         "min_samples_leaf": int(leaf)})
        else:
            grid.append({"max_leaf_nodes": int(item)})
    if not grid:
        raise ValueError("empty HGB tuning grid")
    return tuple(grid)


def _parse_shape_grid(text):
    if not text:
        return mc.SHAPE_GRID
    shapes = []
    for item in str(text).split(","):
        token = item.strip()
        if not token:
            continue
        shapes.append(math.inf if token.casefold() in ("inf", "infinity")
                      else float(token))
    if not shapes:
        raise ValueError("empty dispersion shape grid")
    return tuple(shapes)


def _parse_fold_ids(text):
    if text in (None, "", "all"):
        return None
    ids = []
    for item in str(text).split(","):
        token = item.strip()
        if token:
            ids.append(int(token))
    if not ids:
        return None
    specs = []
    by_id = {int(fold["fold"]): dict(fold) for fold in mf.ROLLING_FOLDS}
    for fold_id in ids:
        if fold_id not in by_id:
            raise ValueError(f"unknown rolling fold {fold_id}")
        specs.append(by_id[fold_id])
    return specs


def _cli_fit_counts_oof(options):
    loaded = load_count_oof_input(
        options.input, db_path=getattr(options, "ml_db", None))
    fixtures = normalize_exposure_fixtures(
        json.loads(Path(options.exposure).read_text(encoding="utf-8"))
        if getattr(options, "exposure", None) else
        loaded["exposure_fixtures"])
    scoring_weights, scoring_label = _scoring_weights_for_name(
        getattr(options, "scoring", "primary"))
    base_params = dict(mc.DEFAULT_HGB_PARAMS)
    if getattr(options, "max_iter", None) is not None:
        base_params["max_iter"] = int(options.max_iter)
    if getattr(options, "max_leaf_nodes", None) is not None:
        base_params["max_leaf_nodes"] = int(options.max_leaf_nodes)
    if getattr(options, "min_samples_leaf", None) is not None:
        base_params["min_samples_leaf"] = int(options.min_samples_leaf)
    grid = _parse_hgb_grid(getattr(options, "hgb_grid", None))
    synthetic_only = bool(
        getattr(options, "synthetic_fixture", False)
        or (loaded["metadata"].get("syntheticOnly") is True))
    execution_timestamp = getattr(
        options, "fixed_execution_timestamp", None)
    if execution_timestamp is None and synthetic_only:
        execution_timestamp = "2026-12-22T00:00:00+00:00"
    generated_at = getattr(options, "generated_at_utc", None)
    if generated_at is None and synthetic_only:
        generated_at = execution_timestamp
    folds = _parse_fold_ids(getattr(options, "folds", None))
    progress_enabled = bool(getattr(options, "progress", False))
    progress = (lambda message: print(f"[a09c] {message}", file=sys.stderr)) \
        if progress_enabled else None
    result = fit_fold_count_oof_bundle(
        loaded["cases"], loaded["outcomes"],
        output_dir=Path(options.output_dir),
        revision_store=loaded["revision_store"],
        folds=folds, exposure_fixtures=fixtures,
        scoring_weights=scoring_weights,
        feature_level=getattr(options, "feature_level", DEFAULT_FEATURE_LEVEL),
        seed=int(getattr(options, "seed", mc.MODEL_SEED)),
        hgb_params=base_params, hgb_grid=grid,
        tune_hgb=not bool(getattr(options, "no_tune_hgb", False)),
        shape_grid=_parse_shape_grid(getattr(options, "shape_grid", None)),
        earlier_oof_folds=int(getattr(options, "earlier_oof_folds",
                                      DEFAULT_EARLIER_OOF_FOLDS)),
        exposure_samples=int(getattr(options, "exposure_samples",
                                     DEFAULT_EXPOSURE_SAMPLES)),
        exposure_fallback=getattr(options, "exposure_fallback",
                                  "generated_pregame"),
        require_authoritative=not bool(
            getattr(options, "allow_non_authoritative", False)),
        include_provisional_diagnostic=bool(
            getattr(options, "include_provisional_diagnostic", False)),
        opportunity_min_rows=int(getattr(options, "opportunity_min_rows",
                                         DEFAULT_OPPORTUNITY_MIN_ROWS)),
        synthetic_only=synthetic_only,
        execution_timestamp=execution_timestamp,
        generated_at_utc=generated_at,
        overwrite=bool(getattr(options, "overwrite", False)),
        evaluate_validation=not bool(
            getattr(options, "skip_validation_evaluation", False)),
        progress=progress)
    result["scoringLabel"] = scoring_label
    result = _json_clean(result)
    if getattr(options, "output", None):
        result["outputFile"] = _write_json(options.output, result)
    if result.get("status") == "blocked" and not bool(
            getattr(options, "allow_blocked", False)):
        blockers = result.get("bundle", {}).get("blockers") or []
        raise CountOOFBlockerError(
            f"all {result.get('foldCount')} fold(s) blocked: "
            + "; ".join(
                f"fold {b.get('fold')}: "
                f"{(b.get('blocker') or {}).get('code', 'blocked')}"
                for b in blockers[:6]),
            code="a09c_fold_fit_blocked",
            details={"bundleDir": result.get("bundleDir"),
                     "blockers": blockers,
                     "expectedInputs": list(AUTHORITATIVE_INPUT_REQUIREMENTS)})
    return result


def _cli_verify_counts_oof(options):
    if getattr(options, "artifact", None):
        result = verify_fold_artifact(
            options.artifact,
            require_authoritative=bool(options.require_authoritative))
    else:
        verified = verify_fold_bundle(
            options.bundle,
            require_authoritative=bool(options.require_authoritative),
            load_models=False)
        verified.pop("models", None)
        verified.pop("artifactManifests", None)
        result = verified
    result = _json_clean(result)
    if getattr(options, "output", None):
        result["outputFile"] = _write_json(options.output, result)
    return result


def _cli_predict_counts_oof(options):
    scoring_weights, scoring_label = _scoring_weights_for_name(
        getattr(options, "scoring", "primary"))
    exposure_fixtures = normalize_exposure_fixtures(
        json.loads(Path(options.exposure).read_text(encoding="utf-8")))
    single_artifact = None
    if getattr(options, "artifact", None):
        single_artifact, _manifest = load_fold_artifact(options.artifact)
        models_by_fold = {
            int(single_artifact.fold)
            if single_artifact.fold is not None else 0: single_artifact}
    else:
        loaded_bundle = load_fold_bundle(options.bundle)
        models_by_fold = {int(fold): model
                          for fold, model in loaded_bundle["models"].items()}
    loaded = load_count_oof_input(options.input)
    cases = sorted(loaded["cases"], key=lambda c: (
        str(c.get("targetDate", ""))[:10], str(c.get("caseId", ""))))
    selected_fold = getattr(options, "fold", None)
    draw_count = getattr(options, "draw_count", None)
    outputs = []
    summaries = []
    validation_failures = []
    counters = Counter()
    for case in cases:
        fold_model = None
        if selected_fold is not None:
            fold_model = models_by_fold.get(int(selected_fold))
            if fold_model is None:
                continue
        elif single_artifact is not None:
            fold_model = single_artifact
        else:
            try:
                _fold, fold_model = select_fold_for_case(
                    models_by_fold, case)
            except ValueError:
                counters["casesOutsideFoldWindows"] += 1
                continue
        day = str(case.get("targetDate", ""))[:10]
        window = fold_model.validation_window or {}
        start, end = window.get("validationStart"), window.get("validationEnd")
        if start and end and not (str(start)[:10] <= day <= str(end)[:10]):
            counters["casesOutsideFoldWindows"] += 1
            continue
        counters["casesSelected"] += 1
        exposure = exposure_fixtures.get(str(case.get("caseId")))
        if exposure is None:
            counters["missingSharedExposureCases"] += 1
            continue
        validate_shared_exposure_for_case(
            case, exposure,
            require_authoritative=bool(fold_model.artifact_authoritative))
        n = int(exposure["drawCount"])
        if draw_count is not None and int(draw_count) != n:
            raise ValueError(
                f"requested draw_count {draw_count} disagrees with exposure "
                f"drawCount {n}")
        seed = mc.case_seed_for(case, scoring_weights)
        case_markers = _c19b_collect_markers({"case": case})
        try:
            case_classification = mr._classify_case_input(case)
            case_authority = case_classification.get("category")
        except Exception:
            case_authority = "invalid_input_provenance"
        result = fold_model.predict_counts(
            case, exposure, seed=seed, scoring_weights=scoring_weights)
        component = result.get("componentOutput")
        try:
            validation = mr.validate_candidate_output(
                component, case, draw_count=n,
                scoring_weights=scoring_weights, expected_seed=seed,
                allow_rescore=True)
        except Exception as error:
            validation_failures.append({
                "caseId": case.get("caseId"),
                "error": f"{type(error).__name__}: {error}",
            })
            validation = {"valid": False}
        if result.get("excluded"):
            counters["excludedCases"] += 1
        else:
            counters["scoredCases"] += 1
        outputs.append({
            "fold": fold_model.fold,
            "caseId": case.get("caseId"),
            "seed": seed,
            "componentOutput": component,
        })
        summaries.append({
            "fold": fold_model.fold,
            "caseId": case.get("caseId"),
            "outcomeId": case.get("outcomeId"),
            "seed": seed,
            "drawCount": n,
            "excluded": bool(result.get("excluded")),
            "excludedReason": result.get("reasonCode"),
            "componentValidationValid": bool(validation.get("valid")),
            "predictionStatus": validation.get("predictionStatus"),
            "caseEvidenceMarkers": case_markers,
            "caseAuthority": case_authority,
            "caseEvidenceKind": (
                "synthetic_fixture" if case_markers else
                ("real_authoritative"
                 if case_authority == "authoritative"
                 and fold_model.artifact_authoritative
                 else "diagnostic_non_authoritative")),
            "artifactAuthoritative": bool(fold_model.artifact_authoritative),
            "artifactEvidenceKind": fold_model.evidence_kind,
            "forecastBasis": (component or {}).get("forecastBasis")
            if isinstance(component, dict) else None,
            "counts": {
                stat: {
                    "mean": float(np.asarray(result["counts"][stat]).mean()),
                    "p1Plus": float((np.asarray(
                        result["counts"][stat]) >= 1).mean()),
                    "p2Plus": float((np.asarray(
                        result["counts"][stat]) >= 2).mean()),
                    "max": int(np.asarray(result["counts"][stat]).max()),
                } for stat in STATS
            } if not result.get("excluded") and isinstance(
                result.get("counts"), dict) and result["counts"].get("oreb")
            is not None else None,
            "componentOutputSha256": (
                canonical_sha256(_json_clean(component))
                if component is not None else None),
        })
    loaded_models = list(models_by_fold.values())
    all_models_authoritative = bool(
        loaded_models and all(model.artifact_authoritative
                              for model in loaded_models))
    any_model_synthetic = bool(any(
        model.synthetic_only for model in loaded_models))
    model_disposition = _c19b_merge_disposition_summaries(
        [getattr(model, "evidence_disposition", None)
         or (model.fit_manifest or {}).get("evidenceDisposition") or {}
         for model in loaded_models])
    payload = _json_clean({
        "predictionVersion": "goal-corrective-a09c-count-oof-prediction-1",
        "scoringVersion": model_module.scoring_version(scoring_weights),
        "scoringLabel": scoring_label,
        "authoritative": bool(all_models_authoritative),
        "syntheticOnly": bool(any_model_synthetic),
        "diagnosticOnly": bool(not all_models_authoritative),
        "evidenceKind": (
            SYNTHETIC_EVIDENCE_KIND if any_model_synthetic else
            (AUTHORITATIVE_EVIDENCE_KIND if all_models_authoritative
             else "diagnostic_non_authoritative_fold_oof")),
        "evidenceDisposition": model_disposition,
        "countCaseBindingVersion": C19B_BINDING_VERSION,
        "casesSelected": int(counters.get("casesSelected", 0)),
        "scoredCases": int(counters.get("scoredCases", 0)),
        "excludedCases": int(counters.get("excludedCases", 0)),
        "missingSharedExposureCases": int(counters.get(
            "missingSharedExposureCases", 0)),
        "casesOutsideFoldWindows": int(counters.get(
            "casesOutsideFoldWindows", 0)),
        "componentValidation": {
            "allValid": len(validation_failures) == 0,
            "failureCount": len(validation_failures),
            "failures": validation_failures,
        },
        "summaries": summaries,
        "outputs": outputs,
    })
    if getattr(options, "output", None):
        payload["outputFile"] = _write_json(options.output, payload)
    compact = {key: value for key, value in payload.items() if key != "outputs"}
    compact["outputCount"] = len(outputs)
    return compact


def cli_command(options):
    action = getattr(options, "ml_action", None)
    if action == "fit-counts-oof":
        return _cli_fit_counts_oof(options)
    if action == "verify-counts-oof":
        return _cli_verify_counts_oof(options)
    if action == "predict-counts-oof":
        return _cli_predict_counts_oof(options)
    raise ValueError(f"unknown count OOF ml subcommand: {action!r}")


# end of module

