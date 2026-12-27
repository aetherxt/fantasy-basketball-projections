"""Corrective assignment A08: honest forest OOF fitting, export and grading.

This module is additive to the experimental Part II task 3 forest candidate in
``ml_forest.py``.  It implements the corrective-goal slice for assignment A08:

* corrected split-manifest driven fold/development fitting (A01b/A01c),
  using as-of-cutoff training label snapshots and input provenance, with
  artifact/tree/donor cutoffs strictly before every forecast origin and the
  original chronological 80/20 growth/donor partition per validation block;
* earlier-fold-only re-evaluation of the existing tuning grid with settings
  frozen per validation fold (no dev tuning; fold 1 records an explicit
  no-earlier-folds blocker and uses a predeclared default configuration);
* complete coherent whole-box OOF exports over a compact unique complete-line
  table with per-case draw indexes, fallback provenance, canonical scorer
  results, alternate league rescoring support and stored-sample verification;
* matched grading against an A03 released comparator provider/export with FPTS
  CRPS/Brier/calibration plus marginal count and rare-stat diagnostics when
  complete lines are available;
* per-block package/component bundle construction for A10 preserving
  representation, fit manifest hashes and cutoff evidence, validated against
  the A10a contract when a complete baseline is supplied.

No production default, service, API, migration or scoring behavior is changed
and no candidate is activated.  Real final candidate exports require genuine
authoritative frozen data/comparator inputs; fixture/synthetic runs are always
labelled synthetic and non-authoritative.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import grading_evidence as grading_ev
from . import ml_features as mf
from . import ml_forest as ff
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import model
from . import replay_origin as replay
from . import scoring_line as sl

OOF_RUNNER_VERSION = "corrective-c21b-forest-oof-runner-2"
OOF_RUN_MANIFEST_VERSION = "corrective-c21b-forest-oof-run-manifest-2"
OOF_EXPORT_EXTENSION_VERSION = "corrective-c21b-forest-oof-export-extension-2"
OOF_TUNING_VERSION = "corrective-c21b-forest-tuning-2"
OOF_GRADING_VERSION = "corrective-a08-forest-grading-1"
FOREST_TUNING_EVIDENCE_VERSION = "c21b-forest-tuning-label-evidence-1"
FOREST_TUNING_PREDICTION_VERSION = "c21b-forest-tuning-prediction-cache-1"
FOREST_TUNING_LABEL_VERSION = "c21b-forest-tuning-label-cutoff-1"
# D18 additive forest OOF evidence contract: exact producing-fit manifest,
# training outcomes/latest input time, prediction/fit/distribution identity and
# independent verification records.  Older C21b artifacts stay readable as
# diagnostic-only evidence because they lack this contract marker.
FOREST_PREDICTION_FIT_EVIDENCE_VERSION = "d18-forest-prediction-fit-evidence-1"
FOREST_TUNING_VERIFICATION_VERSION = "d18-forest-tuning-verification-1"
FOREST_EVIDENCE_BINDING_VERSION = "d18-forest-evidence-binding-1"
FOREST_AUTHORITY_REASON_CODES = frozenset({
    "producing_fit_missing",
    "producing_fit_manifest_invalid",
    "producing_fit_not_authoritative",
    "producing_fit_source_unverified",
    "producing_fit_verification_failed",
    "producing_fit_availability_missing_or_malformed",
    "prediction_distribution_unverified",
    "prediction_distribution_verification_failed",
    "label_revision_unverified",
    "label_revision_verification_failed",
    "label_revision_not_authoritative",
    "label_availability_missing_or_malformed",
    "label_revision_identity_missing",
    "prediction_fit_manifest_missing",
    "prediction_fit_schema_invalid",
    "prediction_missing_raw_score_draws",
    "argument_boolean_authority_assertion_ignored",
})
FOREST_A10_COMPONENT_ID = "task3_forest_box"
FOREST_A10_PACKAGE_MANIFEST_VERSION = "corrective-a08-forest-a10-package-1"
FOREST_COMPONENT_PREPROCESSING_VERSION = "forest_corrected_median_flag_preprocessing_1"

# Starting-spec defaults declared before any tuning.  Used only when a
# validation fold has no eligible earlier folds/cases for re-evaluating the
# tuning grid (notably rolling fold 1); recorded as an explicit blocker.
PREDECLARED_DEFAULT_CONFIG = {
    "nEstimators": ff.DEFAULT_N_ESTIMATORS,
    "maxDepth": ff.DEFAULT_MAX_DEPTH,
    "minSamplesLeaf": ff.DEFAULT_MIN_SAMPLES_LEAF,
    "maxFeatures": ff.DEFAULT_MAX_FEATURES,
    "randomState": ff.FOREST_SEED,
    "nJobs": ff.DEFAULT_N_JOBS,
    "criterion": "squared_error",
    "bootstrap": True,
}

DEFAULT_OOF_TARGET_BLOCKS = (
    "fold_1", "fold_2", "fold_3", "fold_4", "split_development",
)
EARLIER_FIT_FOLD_NUMBERS = (1, 2, 3, 4)
RARE_STAT_THRESHOLDS = (
    ("pts", 10.0), ("pts", 20.0), ("pts", 30.0),
    ("reb", 5.0), ("reb", 10.0), ("ast", 5.0),
    ("stl", 1.0), ("stl", 2.0), ("blk", 1.0), ("blk", 2.0),
    ("fg3m", 2.0), ("minutes", 25.0), ("minutes", 30.0), ("tov", 3.0),
)


# ---------------------------------------------------------------------------
# Small helpers
def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


_json_safe = ff._json_safe


def _canonical_sha256(value):
    return mr.canonical_sha256(value)


def _manifest_membership_index(manifest):
    """Index frozen split/fold membership entries by caseId."""
    index = {}
    if not isinstance(manifest, dict):
        return index

    def add(entry, container, fold=None):
        if not isinstance(entry, dict):
            return
        case_id = str(entry.get("caseId") or "")
        if not case_id:
            return
        record = {
            key: copy.deepcopy(entry.get(key))
            for key in (
                "caseId", "outcomeId", "origin", "targetDate", "gameId",
                "playerId", "weight", "caseFeatureRowDigest",
                "caseFeatureRowContractVersion",
            )
            if key in entry
        }
        if record.get("caseFeatureRowDigest") in (None, "") \
                and entry.get("featureRowDigest") not in (None, ""):
            record["caseFeatureRowDigest"] = entry.get("featureRowDigest")
        record["membershipContainer"] = container
        if fold is not None:
            record["fold"] = fold
        existing = index.get(case_id)
        if existing is None:
            index[case_id] = record
            return
        for key in ("outcomeId", "origin", "targetDate", "gameId", "playerId"):
            if existing.get(key) not in (None, "") \
                    and record.get(key) not in (None, "") \
                    and str(existing.get(key)) != str(record.get(key)):
                existing["identityConflict"] = True
        if existing.get("caseFeatureRowDigest") in (None, "") \
                and record.get("caseFeatureRowDigest") not in (None, ""):
            existing["caseFeatureRowDigest"] = record.get(
                "caseFeatureRowDigest")
            existing["caseFeatureRowContractVersion"] = record.get(
                "caseFeatureRowContractVersion")

    for name, block in (manifest.get("splits") or {}).items():
        if not isinstance(block, dict):
            continue
        entries = block.get("membershipEntries")
        if not isinstance(entries, list):
            membership = block.get("membership")
            entries = (membership.get("entries")
                       if isinstance(membership, dict) else None)
        if isinstance(entries, list):
            for entry in entries:
                add(entry, f"split:{name}")
    for block in manifest.get("rollingFolds") or []:
        if not isinstance(block, dict):
            continue
        fold = block.get("fold")
        validation = block.get("validation")
        entries = validation.get("entries") if isinstance(validation, dict) \
            else None
        if isinstance(entries, list):
            for entry in entries:
                add(entry, f"fold:{fold}", fold=fold)
    for block in manifest.get("refitPeriods") or []:
        if not isinstance(block, dict):
            continue
        validation = block.get("validation")
        entries = validation.get("entries") if isinstance(validation, dict) \
            else None
        if isinstance(entries, list):
            for entry in entries:
                add(entry, f"refit:{block.get('blockId')}")
    return index


def _manifest_has_membership_entries(manifest):
    if not isinstance(manifest, dict):
        return False
    for block in (manifest.get("splits") or {}).values():
        if not isinstance(block, dict):
            continue
        if isinstance(block.get("membershipEntries"), list):
            return True
        membership = block.get("membership")
        if isinstance(membership, dict) and isinstance(
                membership.get("entries"), list):
            return True
    for block in manifest.get("rollingFolds") or []:
        if isinstance(block, dict):
            validation = block.get("validation")
            if isinstance(validation, dict) and isinstance(
                    validation.get("entries"), list):
                return True
    return False


def _fit_manifest_scope(fit_manifest):
    if not isinstance(fit_manifest, dict):
        return {}
    scope = fit_manifest.get("caseEligibilityScope")
    return scope if isinstance(scope, dict) else {}


def _append_classification_reason(classification, category, code, *,
                                  group=None, message=None):
    """Return a degraded copy of a canonical classification with one issue."""
    result = copy.deepcopy(classification)
    result["rejectionReasons"] = sorted(set(
        list(result.get("rejectionReasons") or [])
        + list(result.get("reasons") or []) + [code]))
    result["reasons"] = list(result["rejectionReasons"])
    if result.get("reason") in (None, ""):
        result["reason"] = code
    group_key = {
        "identity": "identityReasons",
        "universe": "universeReasons",
        "feature": "featureRowReasons",
        "source": "sourceReasons",
        "scope": "scopeReasons",
        "membership": "membershipReasons",
        "label": "labelReasons",
        "evidence": "evidenceReasons",
    }.get(group, "rejectionReasons")
    existing = list(result.get(group_key) or [])
    if code not in existing:
        existing.append(code)
    result[group_key] = existing
    if category:
        result["category"] = category
        if category != "authoritative":
            result["eligibleAuthoritative"] = False
            result["authoritativeEligible"] = False
            result["eligibleDiagnostic"] = False
            result["diagnosticOnly"] = True
            result["labelCategory"] = (
                "ineligible" if category == "label_evidence_invalid"
                else result.get("labelCategory", "not_evaluated"))
    if message:
        result["degradedMessage"] = str(message)
    return result


def _classify_forest_case(case, *, manifest=None, membership_index=None,
                          enforce_membership=False, snapshot_outcome=None,
                          cutoff=None, scoring_weights=None,
                          require_authoritative=False,
                          strict_evidence=False, evidence_kind=None,
                          bind_feature_sources=True, bind_label_proof=False,
                          source_verifier=None,
                          context="forest training/validation case"):
    """Apply shared canonical classification plus forest cutoff/label checks."""
    manifest = manifest if isinstance(manifest, dict) else None
    if scoring_weights is None:
        scoring_weights = dict(mr.PRIMARY_WEIGHTS)
    expected_scoring_version = None
    if manifest and manifest.get("scoringVersion") not in (None, ""):
        expected_scoring_version = manifest.get("scoringVersion")
    else:
        try:
            expected_scoring_version = mr.model_module.scoring_version(
                dict(scoring_weights))
        except Exception:
            expected_scoring_version = mr.PRIMARY_SCORING_VERSION
    expected_league = manifest.get("league") if manifest else None
    expected_season = manifest.get("season") if manifest else None
    expected_membership = None
    if isinstance(membership_index, dict):
        expected_membership = membership_index.get(str(case.get("caseId")))
    classification = mr.classify_case_eligibility(
        case, manifest=manifest,
        expected_scoring_version=expected_scoring_version,
        expected_league=expected_league,
        expected_season=expected_season,
        expected_membership=expected_membership,
        scoring_weights=dict(scoring_weights),
        require_authoritative=bool(require_authoritative),
        strict_evidence=bool(strict_evidence), evidence_kind=evidence_kind,
        bind_feature_sources=bool(bind_feature_sources),
        source_verifier=source_verifier, context=context)
    if enforce_membership and expected_membership is None:
        classification = _append_classification_reason(
            classification, "case_membership_invalid",
            "case_split_membership_missing", group="membership",
            message="case is absent from frozen split/fold membership")
    elif isinstance(expected_membership, dict) and \
            expected_membership.get("identityConflict"):
        classification = _append_classification_reason(
            classification, "case_membership_invalid",
            "case_membership_identity_conflict", group="membership",
            message="frozen membership declares conflicting case identities")
    # Cutoff/label-revision eligibility.  Snapshot construction owns the
    # source/revision-store binding (C25); C19a independently rejects labels
    # not known by the fit cutoff or explicitly non-authoritative.
    cutoff_dict = cutoff
    if not isinstance(cutoff_dict, dict):
        cutoff_dict = replay.resolve_cutoff(
            cutoff if cutoff not in (None, "") else "2026-01-01",
            label=f"{context} cutoff")
    allowed_input_dt = replay.parse_timestamp(
        cutoff_dict["latestAllowedInputAvailability"])
    latest_day = str(cutoff_dict.get("latestIncludedDate") or "")
    label_reasons = []
    outcome = snapshot_outcome
    if outcome is not None:
        if not isinstance(outcome, dict):
            if bind_label_proof or require_authoritative:
                label_reasons.append("label_record_invalid")
        else:
            if outcome.get("authoritative") is False or outcome.get(
                    "diagnosticOnly") is True:
                if require_authoritative or strict_evidence or bind_label_proof:
                    label_reasons.append("label_non_authoritative")
            known_candidates = [
                outcome.get("revisionKnownFrom"),
                outcome.get("revisionAvailableAt"),
            ]
            revision_prov = outcome.get("revisionProvenance")
            if isinstance(revision_prov, dict):
                known_candidates.extend([
                    revision_prov.get("knownFrom"),
                    revision_prov.get("availableAt"),
                ])
                if revision_prov.get("dateOnly") is True or str(
                        revision_prov.get("evidenceQuality") or "") in (
                            "date_level_approximation", "unknown"):
                    if require_authoritative or strict_evidence \
                            or bind_label_proof:
                        label_reasons.append(
                            "label_date_only_or_unverified_evidence")
            known_raw = next(
                (item for item in known_candidates if item not in (None, "")),
                None)
            if known_raw is not None:
                try:
                    known_dt = replay.parse_timestamp(replay.canonical_timestamp(
                        known_raw, label="label revision known time"))
                except ValueError:
                    label_reasons.append("label_revision_invalid_timestamp")
                else:
                    if known_dt > allowed_input_dt:
                        label_reasons.append(
                            "label_revision_after_fit_cutoff")
            elif bind_label_proof and require_authoritative:
                label_reasons.append("label_revision_missing_timestamp")
            if not outcome and bind_label_proof and require_authoritative:
                label_reasons.append("label_revision_unverified")
            target_day = str(outcome.get("targetDate") or "")[:10]
            if target_day and latest_day and target_day > latest_day:
                label_reasons.append("label_target_after_fit_cutoff")
    if label_reasons:
        classification = copy.deepcopy(classification)
        classification["labelReasons"] = sorted(set(label_reasons))
        classification["rejectionReasons"] = sorted(set(
            list(classification.get("rejectionReasons") or [])
            + list(classification.get("reasons") or [])
            + label_reasons))
        classification["reasons"] = list(classification["rejectionReasons"])
        classification["labelCategory"] = "ineligible"
        if classification.get("category") in (
                "authoritative", "diagnostic_non_authoritative"):
            classification["category"] = "label_evidence_invalid"
            classification["reason"] = label_reasons[0]
            classification["eligibleAuthoritative"] = False
            classification["authoritativeEligible"] = False
            classification["eligibleDiagnostic"] = False
            classification["diagnosticOnly"] = True
        elif classification.get("reason") in (None, ""):
            classification["reason"] = label_reasons[0]
    elif isinstance(outcome, dict) and outcome:
        classification["labelCategory"] = "eligible"
    return classification


def _now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ff._json_safe(value), indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")
    return path


def _parse_iso_day(value, label="date"):
    text = str(value or "")[:10]
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError as error:
        raise ValueError(f"{label} must be an ISO date: {value!r}") from error


def _canonical_rolling_fold(day):
    day = str(day)[:10]
    matches = []
    for item in mf.ROLLING_FOLDS:
        if (str(item["validationStart"])[:10] <= day
                <= str(item["validationEnd"])[:10]):
            matches.append({
                "fold": int(item["fold"]),
                "trainEnd": str(item["trainEnd"])[:10],
                "validationStart": str(item["validationStart"])[:10],
                "validationEnd": str(item["validationEnd"])[:10],
            })
    return matches[0] if len(matches) == 1 else None


def _resolve_config(config=None):
    base = dict(PREDECLARED_DEFAULT_CONFIG)
    if isinstance(config, dict):
        for key in base:
            if key in config and config[key] is not None:
                base[key] = config[key]
    base["nEstimators"] = int(base["nEstimators"])
    base["maxDepth"] = int(base["maxDepth"])
    base["minSamplesLeaf"] = int(base["minSamplesLeaf"])
    base["maxFeatures"] = float(base["maxFeatures"])
    base["randomState"] = int(base["randomState"])
    base["nJobs"] = max(1, min(ff.DEFAULT_N_JOBS, int(base["nJobs"])))
    base["criterion"] = "squared_error"
    base["bootstrap"] = True
    return base


def _config_key(config):
    return (int(config["maxDepth"]), int(config["minSamplesLeaf"]))


def _make_candidate(config, *, candidate_id=None, candidate_version=None):
    config = _resolve_config(config)
    return ff.ForestDonorCandidate(
        max_depth=config["maxDepth"],
        min_samples_leaf=config["minSamplesLeaf"],
        n_estimators=config["nEstimators"],
        max_features=config["maxFeatures"],
        random_state=config["randomState"],
        n_jobs=config["nJobs"],
        candidate_id=candidate_id,
        candidate_version=candidate_version,
    )


# ---------------------------------------------------------------------------
# C21b: evidence-kind disposition, cutoff and label-evidence helpers
_REAL_EVIDENCE_KINDS = frozenset({"real", "observed_real", "genuine_real"})
_FIXTURE_EVIDENCE_KINDS = frozenset({
    "contract_fixture", "synthetic_fixture", "diagnostic_fixture",
    "fixture", "synthetic", "fixture_stub",
})
_POSITIVE_EVIDENCE_MARKER_KEYS = frozenset({
    "syntheticonly", "synthetic", "syntheticfixture", "syntheticfixtureonly",
    "notrealevidence", "notrealevidenceonly", "nonrealevidence", "mockonly",
    "contractfixtureonly", "contractfixture", "contractfixturemarker",
    "contractfixturevalidation", "fixtureonly", "isfixture", "fixturemarked",
    "fixturemarker", "fixturestub", "fixtureversion", "diagnosticfixture",
    "diagnosticmode", "nonproduction", "stubnonproduction", "fixture",
    "fixturestubnonproduction",
})


def _normalized_marker_key(key):
    return "".join(ch for ch in str(key).lower() if ch.isalnum())


def _local_evidence_disposition(document, *, requested_evidence_kind=None):
    markers = []

    def scan_mapping(mapping, path="", depth=0):
        if not isinstance(mapping, dict) or depth > 4:
            return
        for key, value in mapping.items():
            norm = _normalized_marker_key(key)
            if norm in _POSITIVE_EVIDENCE_MARKER_KEYS:
                if value is True or (isinstance(value, str) and value.strip()
                                     and value.casefold() not in ("false", "0")):
                    markers.append(str(key))
                elif isinstance(value, dict) and value:
                    markers.append(str(key))
            if norm in {"evidencekind", "declaredevidencekind",
                        "requestedevidencekind"} and isinstance(value, str):
                kind = value.strip().casefold()
                if kind in _FIXTURE_EVIDENCE_KINDS:
                    markers.append(f"{key}={value}")
                if kind in ("real", "observed_real", "genuine_real") and \
                        norm != "declaredevidencekind" and \
                        norm != "requestedevidencekind":
                    pass
            if norm == "sourceversions" and isinstance(value, dict):
                for source_key, source_value in value.items():
                    sk = _normalized_marker_key(source_key)
                    text = str(source_value).casefold()
                    if any(token in sk or token in text
                           for token in ("synthetic", "fixture", "mock", "stub")):
                        if not any(neg in text for neg in (
                                "non_fixture", "fixture-free", "not_synthetic",
                                "not_fixture")):
                            markers.append(f"sourceVersions.{source_key}")
            if norm == "realevidence" and value is False:
                markers.append(str(key))
            if path in ("", "correctedManifest", "manifest", "outcomes",
                        "cases") and isinstance(value, dict):
                scan_mapping(value, f"{path}.{key}".strip("."), depth + 1)

    declared = requested_evidence_kind
    if declared in (None, ""):
        declared = document.get("evidenceKind") if isinstance(document, dict) else None
    declared_text = str(declared or "unspecified").strip()
    declared_norm = declared_text.casefold()
    scan_mapping(document)
    if declared_norm in _FIXTURE_EVIDENCE_KINDS:
        markers.append(f"evidenceKind={declared_text}")
    synthetic = bool(
        document.get("syntheticOnly") if isinstance(document, dict) else False)
    if declared_norm in _FIXTURE_EVIDENCE_KINDS:
        synthetic = True
    if synthetic and "syntheticOnly" not in markers:
        markers.append("syntheticOnly")
    real_requested = declared_norm in _REAL_EVIDENCE_KINDS
    conflict = bool(real_requested and markers)
    if conflict:
        kind = "unverified_real_claim"
    elif declared_norm in _REAL_EVIDENCE_KINDS:
        kind = "real"
    elif declared_norm in ("contract_fixture",):
        kind = "contract_fixture"
    elif declared_norm in ("synthetic", "synthetic_fixture", "fixture"):
        kind = "synthetic_fixture"
    elif declared_norm in ("diagnostic_fixture", "diagnostic"):
        kind = "diagnostic_fixture"
    elif markers:
        kind = "contract_fixture" if any(
            "contractfixture" in _normalized_marker_key(item)
            for item in markers) else "synthetic_fixture"
    else:
        kind = "unspecified"
    blockers = []
    if conflict:
        blockers.append("synthetic_real_evidence_conflict")
    elif markers:
        blockers.append("explicit_fixture_or_diagnostic_marker")
    if kind == "real":
        blockers.append("independently_verified_source_identity_required")
    elif not markers:
        blockers.append("missing_real_provenance_binding")
    return {
        "validatorVersion": "c21b-forest-evidence-disposition-1",
        "evidenceKind": kind,
        "declaredEvidenceKind": declared_text,
        "requestedEvidenceKind": declared_text,
        "syntheticOnly": bool(synthetic or kind in _FIXTURE_EVIDENCE_KINDS),
        "notRealEvidence": kind != "real",
        "fixtureOnly": bool(markers) or kind in _FIXTURE_EVIDENCE_KINDS,
        "contractFixtureOnly": kind == "contract_fixture",
        "diagnosticOnly": kind != "real",
        "structuralValidationOnly": kind == "contract_fixture",
        "authoritativeEligible": False,
        "realEvidenceBound": False,
        "sourceIdentityVerified": False,
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "realModeRequested": real_requested,
        "markerNames": sorted(set(markers)),
        "markerCount": len(set(markers)),
        "blockerCodes": blockers,
        "conflict": conflict,
        "conflictReason": (
            "synthetic/fixture markers conflict with a real evidence claim"
            if conflict else None),
    }


def _compact_evidence_disposition(disposition):
    if not isinstance(disposition, dict):
        disposition = {}
    keys = (
        "validatorVersion", "evidenceKind", "declaredEvidenceKind",
        "requestedEvidenceKind", "syntheticOnly", "notRealEvidence",
        "fixtureOnly", "contractFixtureOnly", "diagnosticOnly",
        "structuralValidationOnly", "authoritativeEligible",
        "realEvidenceBound", "sourceIdentityVerified", "activationAllowed",
        "defaultModelUnchanged", "realModeRequested", "markerNames",
        "markerCount", "blockerCodes", "conflict", "conflictReason",
        "sourceVerification", "ignoredCallerBooleanAssertions",
        "ignoredBooleanAuthorityAssertions",
    )
    return {key: copy.deepcopy(disposition.get(key)) for key in keys
            if key in disposition}


def _run_independent_verifier(verifier, binding, *, context):
    """Run a caller-supplied independent resolver/verifier callable.

    D18: a non-callable boolean assertion (e.g. ``source_verified=True``) is
    never proof.  Only a callable that resolves the exact binding can return a
    positive verification.  The result is bound to a canonical hash of the
    exact binding so a persisted verification record can be checked later.
    """
    binding_copy = copy.deepcopy(binding)
    binding_sha = _canonical_sha256(binding_copy)
    base = {
        "verificationVersion": FOREST_TUNING_VERIFICATION_VERSION,
        "context": str(context),
        "bindingVersion": FOREST_EVIDENCE_BINDING_VERSION,
        "bindingSha256": binding_sha,
        "binding": binding_copy,
        "verified": False,
        "verifier": None,
        "sourceId": None,
        "sourceManifestSha256": None,
        "errors": [],
        "reason": None,
        "independentVerifierCallable": bool(callable(verifier)),
    }
    if verifier is None:
        base.update({
            "errors": ["independent_verifier_not_supplied"],
            "reason": "no independently resolving source verifier configured",
        })
        return base
    if not callable(verifier):
        base.update({
            "errors": ["boolean_or_noncallable_authority_assertion_ignored"],
            "reason": (
                "caller-supplied boolean/non-callable value is an assertion, "
                "not an independently resolving verifier"),
        })
        return base
    try:
        try:
            result = verifier(copy.deepcopy(binding_copy), context=str(context))
        except TypeError:
            result = verifier(copy.deepcopy(binding_copy))
    except Exception as error:  # fail closed
        base.update({
            "verifier": getattr(verifier, "__name__", "callable"),
            "errors": [f"verifier_exception:{type(error).__name__}"],
            "reason": f"verifier raised {type(error).__name__}: {error}",
        })
        return base
    result_type = type(result).__name__
    if isinstance(result, bool):
        result = {"verified": result}
    if not isinstance(result, dict):
        base.update({
            "verifier": getattr(verifier, "__name__", "callable"),
            "errors": ["verifier_invalid_result"],
            "reason": "source verifier must return a mapping with verified",
        })
        return base
    errors = result.get("errors") or result.get("blockers") or []
    if isinstance(errors, str):
        errors = [errors]
    errors = [str(item) for item in errors]
    verified = result.get("verified") is True
    if not verified and not errors:
        errors = ["verifier_returned_not_verified"]
    base.update({
        "verified": bool(verified),
        "verifier": str(result.get("verifier")
                        or getattr(verifier, "__name__", "callable")),
        "sourceId": result.get("sourceId") or result.get("sourceIdentity"),
        "sourceManifestSha256": result.get("sourceManifestSha256"),
        "errors": errors,
        "reason": result.get("reason") or result.get("message"),
        "resultType": result_type,
        "details": {
            key: copy.deepcopy(value) for key, value in result.items()
            if key not in (
                "verified", "errors", "blockers", "reason", "message",
                "verifier", "sourceId", "sourceIdentity",
                "sourceManifestSha256", "verifiedAt")
            and isinstance(value, (str, int, float, bool, list, dict,
                                   type(None)))},
    })
    return base


def run_independent_evidence_verifier(verifier, binding, *,
                                      context="evidence"):
    """Public D18 verifier contract shared with other predictor owners (D19)."""
    return _run_independent_verifier(verifier, binding, context=context)


def evidence_binding_sha256(binding):
    """Canonical binding hash used to persist/recheck independent evidence."""
    return _canonical_sha256(binding)


def _compact_verification(verification):
    if not isinstance(verification, dict):
        return None
    keys = (
        "verificationVersion", "bindingVersion", "bindingSha256", "verified",
        "verifier", "sourceId", "sourceManifestSha256", "errors", "reason",
        "independentVerifierCallable", "resultType", "basis",
        "pathVerified", "sourceType", "independentSourceResolved",
    )
    return {key: copy.deepcopy(verification.get(key))
            for key in keys if key in verification}


def _resolve_evidence_verifier(kind, *, source_verifier=None,
                               fit_verifier=None, prediction_verifier=None,
                               label_verifier=None):
    specialized = {
        "producing_fit": fit_verifier,
        "cached_prediction_distribution": prediction_verifier,
        "tuning_label_revision": label_verifier,
    }.get(kind)
    if callable(specialized):
        return specialized
    if callable(source_verifier):
        return source_verifier
    return None


def _resolved_verification_or_recorded(meta, record_key, verifier, binding,
                                       *, context):
    """Re-verify with a live callable or validate a recorded verification."""
    current_binding_sha = _canonical_sha256(binding)
    if callable(verifier):
        return _run_independent_verifier(verifier, binding, context=context)
    recorded = meta.get(record_key) if isinstance(meta, dict) else None
    if isinstance(recorded, dict):
        independent_source = bool(
            recorded.get("independentSourceResolved") is True
            or recorded.get("sourceType") in (
                "frozen_revision_store", "persisted_prediction_cache_root",
                "retained_fit_source"))
        if (recorded.get("verified") is True
                and recorded.get("bindingSha256") == current_binding_sha
                and recorded.get("verificationVersion")
                == FOREST_TUNING_VERIFICATION_VERSION
                and recorded.get("independentVerifierCallable") is not False
                and (recorded.get("independentVerifierCallable") is True
                     or independent_source)):
            result = copy.deepcopy(recorded)
            result["basis"] = "recorded_independent_verification"
            return result
        result = copy.deepcopy(recorded)
        result["verified"] = False
        result["errors"] = list(dict.fromkeys(
            list(result.get("errors") or [])
            + ["recorded_verification_binding_or_version_mismatch"]))
        result["reason"] = (
            "recorded verification does not match exact current evidence "
            "binding or was a boolean assertion")
        return result
    return _run_independent_verifier(None, binding, context=context)


def _evidence_marker_projection(records, *, include_nested_provenance=True):
    """Project only explicit fixture-marker keys for disposition scanning."""
    focus_keys = (
        "syntheticOnly", "contractFixtureOnly", "fixtureOnly", "notRealEvidence",
        "diagnosticOnly", "evidenceKind", "source", "declaredEvidenceKind",
        "revisionSource", "providerKind",
    )
    nested_keys = (
        "syntheticOnly", "contractFixtureOnly", "fixtureOnly", "notRealEvidence",
        "diagnosticOnly", "evidenceKind",
    )
    projected = {}
    items = (records.items() if isinstance(records, dict)
             else enumerate(records or ()))
    for key, record in items:
        if not isinstance(record, dict):
            continue
        found = {}
        for field in focus_keys:
            if field in record:
                found[field] = record.get(field)
        if include_nested_provenance:
            for container in ("inputProvenance", "revisionProvenance",
                              "sourceProvenance", "provenance"):
                nested = record.get(container)
                if isinstance(nested, dict):
                    nested_found = {
                        field: nested.get(field) for field in nested_keys
                        if field in nested}
                    if nested_found:
                        found[container] = nested_found
        if found:
            projected[str(key)] = found
    return projected


def forest_evidence_disposition(corrected_manifest, outcomes, *, evidence_kind,
                                synthetic_only=False,
                                require_authoritative=False,
                                source_verified=False, cases=None,
                                source_verifier=None, source_verification=None):
    """Return a normalized evidence-kind disposition for tuning/manifests.

    When C02's canonical :mod:`ml_evidence_kind` module is present it is used;
    otherwise a conservative local classifier recognizes explicit fixture
    markers.  Fixture/diagnostic data can never qualify for real authority.

    D18: ``source_verified=True`` is a caller boolean assertion and never
    grants source identity verification or authority.  Pass an independently
    resolving ``source_verifier`` callable (or a verification record from one)
    instead.
    """
    requested = str(evidence_kind or "unspecified").strip()
    ignored_boolean_assertions = []
    if source_verified not in (None, False):
        ignored_boolean_assertions.append("source_verified")
    document = {
        "evidenceKind": requested,
        "syntheticOnly": bool(synthetic_only),
        "correctedManifest": corrected_manifest,
        "outcomes": _evidence_marker_projection(outcomes),
        "cases": _evidence_marker_projection(cases),
    }
    active_verifier = source_verifier if callable(source_verifier) else None
    if active_verifier is None and isinstance(source_verification, dict) \
            and source_verification.get("verified") is True:
        recorded_verification = copy.deepcopy(source_verification)

        def active_verifier(binding, context=None):
            del binding, context
            return recorded_verification
    disposition = None
    try:
        from . import ml_evidence_kind as mek
    except Exception:
        mek = None
    if mek is not None:
        requested_kind = (requested if requested.casefold() in (
            _REAL_EVIDENCE_KINDS | _FIXTURE_EVIDENCE_KINDS) else None)
        validation_mode = ("production"
                           if str(requested_kind).casefold() in _REAL_EVIDENCE_KINDS
                           else "contract_fixture")
        try:
            disposition = mek.inspect_evidence(
                document, requested_evidence_kind=requested_kind,
                context="forest tuning evidence",
                validation_mode=validation_mode,
                source_verifier=active_verifier)
        except Exception:
            disposition = None
    if not isinstance(disposition, dict):
        disposition = _local_evidence_disposition(
            document, requested_evidence_kind=requested)
    result = _compact_evidence_disposition(disposition)
    result.setdefault("evidenceKind", "unspecified")
    if isinstance(source_verification, dict):
        verification = copy.deepcopy(source_verification)
        verification.pop("binding", None)
        result["sourceVerification"] = _compact_verification(verification)
    elif isinstance(disposition.get("sourceVerification"), dict):
        result["sourceVerification"] = _compact_verification(
            disposition.get("sourceVerification"))
    elif active_verifier is not None:
        result["sourceVerification"] = _compact_verification(
            _run_independent_verifier(
                active_verifier,
                {"evidenceKind": requested,
                 "syntheticOnly": bool(synthetic_only),
                 "correctedManifestSha256": (
                     _canonical_sha256(corrected_manifest)
                     if corrected_manifest is not None else None),
                 "outcomes": _evidence_marker_projection(outcomes),
                 "cases": _evidence_marker_projection(cases)},
                context="forest tuning evidence source"))
    result["syntheticOnly"] = bool(
        result.get("syntheticOnly") or bool(synthetic_only)
        or result.get("evidenceKind") in _FIXTURE_EVIDENCE_KINDS)
    result["notRealEvidence"] = bool(
        result.get("notRealEvidence")
        or result.get("evidenceKind") != "real"
        or result["syntheticOnly"])
    result["fixtureOnly"] = bool(
        result.get("fixtureOnly")
        or result.get("evidenceKind") in _FIXTURE_EVIDENCE_KINDS)
    result["diagnosticOnly"] = bool(
        result.get("diagnosticOnly")
        or result.get("evidenceKind") != "real"
        or bool(result.get("markerNames")))
    result["structuralValidationOnly"] = bool(
        result.get("structuralValidationOnly")
        or result.get("evidenceKind") == "contract_fixture")
    result["conflict"] = bool(
        result.get("conflict")
        or (str(requested).casefold() in _REAL_EVIDENCE_KINDS
            and bool(result.get("markerNames"))))
    result["realModeRequested"] = bool(
        str(requested).casefold() in _REAL_EVIDENCE_KINDS)
    verification = result.get("sourceVerification") or {}
    verified = bool(verification.get("verified") is True
                    and active_verifier is not None
                    and not result.get("syntheticOnly")
                    and not result.get("conflict"))
    if (source_verification is None and active_verifier is None
            and isinstance(disposition.get("sourceVerification"), dict)):
        verified = bool(disposition["sourceVerification"].get("verified") is True)
    result["sourceIdentityVerified"] = verified
    result["ignoredCallerBooleanAssertions"] = ignored_boolean_assertions
    result["ignoredBooleanAuthorityAssertions"] = ignored_boolean_assertions
    result["authoritativeEligible"] = bool(
        result["evidenceKind"] == "real"
        and not result["syntheticOnly"]
        and not result["notRealEvidence"]
        and not result["fixtureOnly"]
        and not result["diagnosticOnly"]
        and not result["conflict"]
        and not result.get("markerNames")
        and bool(require_authoritative)
        and verified)
    result["realEvidenceBound"] = bool(result["authoritativeEligible"])
    result["activationAllowed"] = False
    result["defaultModelUnchanged"] = True
    if ignored_boolean_assertions:
        result["blockerCodes"] = list(dict.fromkeys([
            *(result.get("blockerCodes") or []),
            "argument_boolean_authority_assertion_ignored"]))
    if result["conflict"] and "synthetic_real_evidence_conflict" not in (
            result.get("blockerCodes") or []):
        result["blockerCodes"] = list(
            dict.fromkeys([*(result.get("blockerCodes") or []),
                           "synthetic_real_evidence_conflict"]))
    if result["authoritativeEligible"]:
        result["blockerCodes"] = [
            code for code in (result.get("blockerCodes") or [])
            if code != "independently_verified_source_identity_required"]
    return result


def resolve_block_tuning_cutoff(*, target_block_cutoff=None,
                                target_validation_origin=None,
                                target_block_id=None,
                                target_validation_start=None):
    """Resolve the exact selecting-block cutoff strictly before its origin."""
    if target_validation_origin in (None, ""):
        raise ValueError(
            "forest tuning selection requires explicit target validation origin "
            "(earliest evaluated origin); cutoff cannot be inferred from fold "
            "numbers or target dates alone")
    origin_iso = replay.canonical_origin(
        target_validation_origin,
        context=f"{target_block_id or 'target block'} tuning validation origin")
    derived = False
    if target_block_cutoff in (None, ""):
        origin_dt = replay.parse_timestamp(origin_iso)
        derived_dt = origin_dt - timedelta(microseconds=1)
        if target_validation_start not in (None, ""):
            # Respect the corrected-split date boundary when the derived
            # instant would fall on/after the validation block start date.
            validation_day = date.fromisoformat(
                str(target_validation_start)[:10])
            day_cap = datetime.combine(
                validation_day, datetime.min.time(), tzinfo=timezone.utc
            ) - timedelta(microseconds=1)
            if derived_dt > day_cap:
                derived_dt = day_cap
        cutoff_raw = derived_dt.isoformat()
        derived = True
    else:
        cutoff_raw = target_block_cutoff
    cutoff = replay.resolve_cutoff(
        cutoff_raw, label=f"{target_block_id or 'target block'} tuning cutoff")
    if replay.parse_timestamp(cutoff["boundary"]) >= replay.parse_timestamp(
            origin_iso):
        raise ValueError(
            "forest tuning cutoff boundary is not strictly before earliest "
            f"evaluated origin: cutoff={cutoff['value']} "
            f"boundary={cutoff['boundary']} origin={origin_iso}")
    if target_validation_start not in (None, ""):
        validation_start = str(target_validation_start)[:10]
        if cutoff["latestIncludedDate"] >= validation_start:
            raise ValueError(
                "forest tuning cutoff latest included date "
                f"{cutoff['latestIncludedDate']} is not strictly before target "
                f"validation start {validation_start}")
    return {
        **cutoff,
        "earliestEvaluatedOrigin": origin_iso,
        "cutoffStrictlyBeforeEarliestEvaluatedOrigin": True,
        "derivedFromEarliestEvaluatedOrigin": derived,
    }


# ---------------------------------------------------------------------------
# Corrected split manifest validation and block extraction
def validate_corrected_forest_manifest(manifest, *, cases=None, outcomes=None,
                                       expected_manifest_sha256=None):
    if not isinstance(manifest, dict):
        raise ValueError("corrected split manifest must be a mapping")
    version = manifest.get("splitManifestVersion")
    if version != mr.CORRECTED_SPLIT_MANIFEST_VERSION:
        raise ValueError(
            f"legacy/unsupported split manifest version {version!r}; corrected "
            f"forest OOF requires {mr.CORRECTED_SPLIT_MANIFEST_VERSION!r}; "
            "old corrected/legacy artifacts rejected (historical Oct 1-Nov 30 "
            "declaration preserved for old reports only)")
    mr.validate_corrected_split_manifest(
        manifest, cases=cases, outcomes=outcomes, require_membership=True,
        context="corrected forest OOF manifest")
    if str(manifest.get("featureVersion")) != str(mf.FEATURE_VERSION):
        raise ValueError(
            f"corrected manifest featureVersion {manifest.get('featureVersion')!r} "
            f"does not match current {mf.FEATURE_VERSION!r}")
    columns = manifest.get("featureColumns")
    if columns is not None and list(columns) != list(mf.FEATURE_COLUMNS):
        raise ValueError("corrected manifest featureColumns do not match schema")
    columns_sha = manifest.get("featureColumnsSha256")
    computed_columns_sha = _canonical_sha256(list(mf.FEATURE_COLUMNS))
    if columns_sha is not None and str(columns_sha) != computed_columns_sha:
        raise ValueError("corrected manifest featureColumnsSha256 mismatch")
    if str(manifest.get("scoringVersion")) != str(mr.PRIMARY_SCORING_VERSION):
        raise ValueError(
            "corrected forest OOF runner grades/fits against the canonical "
            f"primary scoring config {mr.PRIMARY_SCORING_VERSION!r}; manifest "
            f"has {manifest.get('scoringVersion')!r}")
    # Verify the self-hash recorded by A01b build_corrected_split_manifest.
    immutability = manifest.get("immutability") or {}
    recorded_generated = immutability.get("generatedManifestSha256")
    if recorded_generated is not None:
        body = copy.deepcopy(manifest)
        body.setdefault("immutability", {})["generatedManifestSha256"] = None
        if _canonical_sha256(body) != recorded_generated:
            raise ValueError(
                "corrected split manifest generatedManifestSha256 mismatch")
    full_canonical = _canonical_sha256(manifest)
    if expected_manifest_sha256 not in (None, ""):
        expected = str(expected_manifest_sha256).strip().lower()
        if expected not in (full_canonical.lower(),
                            _canonical_sha256(manifest).lower()):
            raise ValueError(
                "corrected split manifest does not match expected sha256 "
                f"{expected_manifest_sha256!r}")
    # Required earlier rolling folds 1-4 and corrected development split.
    rolling = {}
    for block in manifest.get("rollingFolds") or []:
        if isinstance(block, dict) and block.get("fold") is not None:
            rolling[int(block["fold"])] = block
    for fold in EARLIER_FIT_FOLD_NUMBERS:
        if fold not in rolling:
            raise ValueError(
                f"corrected split manifest missing earlier rolling fold {fold}")
    for fold, block in sorted(rolling.items()):
        _validate_block_cutoff(block, context=f"rolling fold {fold}")
        validation = block.get("validation") or {}
        entries = validation.get("entries")
        if isinstance(entries, list):
            _validate_block_validation_entries(
                block, entries, context=f"rolling fold {fold}")
    development = (manifest.get("splits") or {}).get("development")
    if not isinstance(development, dict):
        raise ValueError(
            "corrected split manifest missing development diagnostic split")
    _validate_block_cutoff(development, context="development split")
    definition = development.get("definition") or {}
    if not definition.get("diagnosticOnly") and not development.get(
            "diagnosticOnly"):
        raise ValueError(
            "development split must be labelled diagnosticOnly by the corrected "
            "manifest")
    # Splits must preserve disjoint outcome IDs when recorded.
    split_outcome_sets = {}
    for name, block in (manifest.get("splits") or {}).items():
        ids = block.get("outcomeIds")
        if isinstance(ids, list):
            split_outcome_sets[name] = set(str(item) for item in ids)
    names = list(split_outcome_sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = split_outcome_sets[names[i]] & split_outcome_sets[names[j]]
            if overlap:
                raise ValueError(
                    f"corrected manifest splits {names[i]}/{names[j]} share "
                    f"{len(overlap)} outcome ids")
    return {
        "valid": True,
        "splitManifestVersion": version,
        "manifestCanonicalSha256": full_canonical,
        "generatedManifestSha256": recorded_generated,
        "rollingFoldNumbers": sorted(rolling),
        "earlierFoldNumbers": list(EARLIER_FIT_FOLD_NUMBERS),
        "developmentSplitPresent": True,
        "featureVersion": manifest.get("featureVersion"),
        "featureColumnsSha256": computed_columns_sha,
        "scoringVersion": manifest.get("scoringVersion"),
    }


def _validate_block_cutoff(block, *, context):
    cutoff_raw = block.get("staticFitCutoff")
    if cutoff_raw in (None, ""):
        cutoff_raw = (block.get("fitManifest") or {}).get("fitInformationCutoff")
    if cutoff_raw in (None, ""):
        raise ValueError(f"{context}: missing staticFitCutoff/fitManifest cutoff")
    cutoff = replay.resolve_cutoff(cutoff_raw, label=f"{context} cutoff")
    earliest_raw = block.get("earliestValidationOrigin")
    if earliest_raw not in (None, ""):
        earliest = replay.canonical_origin(
            earliest_raw, context=f"{context} earliestValidationOrigin")
        if replay.parse_timestamp(cutoff["boundary"]) >= replay.parse_timestamp(earliest):
            raise ValueError(
                f"{context}: staticFitCutoff boundary {cutoff['boundary']} is not "
                f"strictly before earliest validation origin {earliest}")
    fit_manifest = block.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        raise ValueError(f"{context}: missing embedded fitManifest")
    if fit_manifest.get("fitManifestVersion") != replay.FIT_MANIFEST_VERSION:
        raise ValueError(f"{context}: stale/unsupported fitManifestVersion")
    if fit_manifest.get("fitInformationCutoff") != cutoff["value"]:
        raise ValueError(
            f"{context}: fitManifest cutoff disagrees with staticFitCutoff")
    max_input = fit_manifest.get("maxInputAvailability")
    if max_input in (None, ""):
        raise ValueError(f"{context}: fitManifest missing maxInputAvailability")
    if earliest_raw not in (None, "") and replay.parse_timestamp(max_input) >= \
            replay.parse_timestamp(earliest_raw):
        raise ValueError(
            f"{context}: fitManifest maxInputAvailability {max_input} is not "
            "strictly before earliest validation origin")
    if block.get("fitCutoffStrictlyBeforeEarliestValidationOrigin") is False:
        raise ValueError(f"{context}: manifest declares fit cutoff leakage")


def _validate_block_validation_entries(block, entries, *, context):
    fit_manifest = block.get("fitManifest") or {}
    training_ids = set(str(item) for item in
                       (fit_manifest.get("trainingOutcomeIds") or []))
    validation_outcome_ids = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if entry.get("outcomeId") is not None:
            validation_outcome_ids.add(str(entry["outcomeId"]))
        if entry.get("weight") is not None:
            weight = float(entry["weight"])
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"{context}: invalid validation entry weight")
    overlap = training_ids & validation_outcome_ids
    if overlap:
        raise ValueError(
            f"{context}: validation outcomes appear in fit training ids: "
            f"{sorted(overlap)[:3]}")
    weight_blocks = block.get("validation", {}).get("weightSumByOutcome") or {}
    if weight_blocks and not block.get("validation", {}).get(
            "allOutcomeWeightSumsOne", True):
        raise ValueError(f"{context}: validation outcome weights do not sum to 1")


def describe_target_block(manifest, block_id):
    """Return normalized descriptor for a corrected rolling fold or split."""
    block_id = str(block_id)
    if block_id.startswith("fold_"):
        fold = int(block_id.split("_", 1)[1])
        block = next((item for item in manifest.get("rollingFolds") or []
                      if int(item.get("fold", -1)) == fold), None)
        if block is None:
            raise ValueError(f"corrected manifest has no rolling fold {fold}")
        entries = ((block.get("validation") or {}).get("entries"))
        return {
            "blockId": f"fold_{fold}",
            "blockKind": ("earlier_rolling_fold"
                          if fold in EARLIER_FIT_FOLD_NUMBERS
                          else "rolling_fold"),
            "fitFold": int(fold),
            "isEarlierFitFold": bool(fold in EARLIER_FIT_FOLD_NUMBERS),
            "validationSplitName": f"fold_{fold}_validation",
            "validationStart": str(block["validationStart"])[:10],
            "validationEnd": str(block["validationEnd"])[:10],
            "trainEnd": str(block.get("trainEnd") or
                            block.get("historicalTrainEnd") or "")[:10],
            "fitCutoff": block.get("staticFitCutoff"),
            "earliestValidationOrigin": block.get("earliestValidationOrigin"),
            "fitManifest": copy.deepcopy(block.get("fitManifest")),
            "fitManifestSha256": block.get("fitManifestSha256"),
            "thresholds": list(block.get("thresholds") or []),
            "frozenThresholds": copy.deepcopy(block.get("frozenThresholds") or {}),
            "manifestBlock": copy.deepcopy(block),
            "entries": copy.deepcopy(entries) if isinstance(entries, list) else None,
            "rollFoldSpec": {
                "fold": int(fold),
                "trainEnd": str(block.get("trainEnd")
                                or block.get("historicalTrainEnd"))[:10],
                "validationStart": str(block["validationStart"])[:10],
                "validationEnd": str(block["validationEnd"])[:10],
            },
        }
    if block_id in ("development", "split_development"):
        block = (manifest.get("splits") or {}).get("development")
        if block is None:
            raise ValueError("corrected manifest has no development split")
        membership = block.get("membership") or {}
        entries = membership.get("entries")
        return {
            "blockId": "split_development",
            "blockKind": "corrected_development_split",
            "fitFold": 0,
            "isEarlierFitFold": False,
            "validationSplitName": "development",
            "validationStart": str(block["start"])[:10],
            "validationEnd": str(block["end"])[:10],
            "trainEnd": str(block.get("end") or "")[:10],
            "fitCutoff": block.get("staticFitCutoff"),
            "earliestValidationOrigin": block.get("earliestValidationOrigin"),
            "fitManifest": copy.deepcopy(block.get("fitManifest")),
            "fitManifestSha256": block.get("fitManifestSha256"),
            "thresholds": list(block.get("thresholds") or []),
            "frozenThresholds": copy.deepcopy(block.get("frozenThresholds") or {}),
            "manifestBlock": copy.deepcopy(block),
            "entries": copy.deepcopy(entries) if isinstance(entries, list) else None,
            "rollFoldSpec": None,
        }
    raise ValueError(f"unknown corrected target block: {block_id!r}")


# ---------------------------------------------------------------------------
# Training snapshot and case selection (A01b/A01c)
def _block_training_outcome_ids(descriptor):
    block = descriptor["manifestBlock"]
    training = block.get("training") or {}
    ids = training.get("outcomeIds")
    if isinstance(ids, list) and ids:
        return [str(item) for item in ids]
    fit = block.get("fitManifest") or {}
    return [str(item) for item in (fit.get("trainingOutcomeIds") or [])]


def _prepare_training_snapshot(descriptor, outcomes, *, revision_store=None,
                               require_authoritative=False,
                               include_diagnostic=False,
                               scoring_weights=None, source_verifier=None):
    cutoff = replay.resolve_cutoff(
        descriptor["fitCutoff"], label=f"{descriptor['blockId']} fitCutoff")
    training_ids = _block_training_outcome_ids(descriptor)
    if not training_ids:
        raise ValueError(
            f"{descriptor['blockId']}: corrected manifest training outcome ids "
            "are empty")
    wanted = set(training_ids)
    training_start = mf.SPLIT_TRAINING[0]
    date_range = (training_start, cutoff["latestIncludedDate"])
    if revision_store is not None:
        snapshot = mf.build_training_label_snapshot(
            store=revision_store, fit_cutoff=cutoff["value"],
            date_range=date_range, outcome_ids=sorted(wanted),
            include_diagnostic_cohort=bool(include_diagnostic),
            require_authoritative=bool(require_authoritative),
            scoring_weights=scoring_weights,
            source_verifier=source_verifier)
        snapshot["snapshotSource"] = "appearance_revisions_as_of_fit_cutoff"
    else:
        filtered = {oid: outcomes[oid] for oid in sorted(wanted)
                    if oid in outcomes}
        snapshot = mr._fallback_training_label_snapshot(
            filtered, fit_cutoff=cutoff["value"],
            training_start=date_range[0], training_end=date_range[1],
            require_authoritative=bool(require_authoritative),
            scoring_weights=scoring_weights)
        snapshot["snapshotSource"] = (
            "outcome_revisionKnownFrom_fallback_no_revision_store")
    snapshot["trainingDateBounds"] = {
        "from": date_range[0], "to": date_range[1]}
    snapshot_outcomes = {
        str(oid): outcome for oid, outcome in (snapshot.get("outcomes") or {}).items()
        if str(oid) in wanted}
    snapshot_basis = {
        "snapshotVersion": snapshot.get("snapshotVersion"),
        "snapshotSha256": snapshot.get("snapshotSha256"),
        "snapshotSource": snapshot.get("snapshotSource"),
        "fitInformationCutoff": snapshot.get("fitInformationCutoff"),
        "authoritative": bool(snapshot.get("authoritative")),
        "diagnosticOnly": bool(snapshot.get("diagnosticOnly")),
        "outcomeCount": len(snapshot_outcomes),
        "requestedTrainingOutcomeCount": len(wanted),
        "outcomeIdsSha256": _canonical_sha256(sorted(snapshot_outcomes)),
        "maxInputAvailability": snapshot.get("maxInputAvailability"),
        "maxInputAvailabilityEvidenceQuality": snapshot.get(
            "maxInputAvailabilityEvidenceQuality"),
        "counts": dict(snapshot.get("counts") or {}),
        "dateRange": copy.deepcopy(snapshot.get("dateRange") or {}),
        "inputs": copy.deepcopy(snapshot.get("inputs") or []),
        "excludedByCutoffOrRevision": sorted(
            wanted - set(snapshot_outcomes)),
    }
    return snapshot, snapshot_outcomes, snapshot_basis, cutoff


def _empty_eligibility_report(descriptor):
    return {
        "reportVersion": mr.CANONICAL_CASE_ELIGIBILITY_VERSION,
        "blockId": descriptor.get("blockId"),
        "rawCaseCount": 0,
        "eligibleCaseCount": 0,
        "eligibleOutcomeCount": 0,
        "excludedCaseCount": 0,
        "eligibleOriginsPerOutcome": {},
        "weightSumByOutcome": {},
        "allOutcomeWeightSumsOne": True,
        "inputCategories": {},
        "universeCategories": {},
        "identityCategories": {},
        "featureRowCategories": {},
        "sourceCategories": {},
        "scopeCategories": {},
        "membershipCategories": {},
        "labelCategories": {},
        "inputReasons": {},
        "universeReasons": {},
        "identityReasons": {},
        "featureRowReasons": {},
        "sourceReasons": {},
        "scopeReasons": {},
        "membershipReasons": {},
        "labelReasons": {},
        "evidenceReasons": {},
        "rejectionReasons": {},
        "categoryReasons": {},
    }


def _select_training_cases_detailed(
        descriptor, cases, snapshot_outcomes, cutoff, *,
        require_authoritative=False, include_diagnostic=False,
        manifest=None, membership_index=None,
        membership_index_available=False, scoring_weights=None,
        evidence_kind=None, strict_evidence=False, bind_label_proof=False,
        source_verifier=None):
    cutoff = cutoff if isinstance(cutoff, dict) else replay.resolve_cutoff(
        cutoff, label=f"{descriptor.get('blockId', 'forest')} cutoff")
    allowed_input_dt = replay.parse_timestamp(
        cutoff["latestAllowedInputAvailability"])
    cutoff_boundary_dt = replay.parse_timestamp(cutoff["boundary"])
    latest_day = cutoff["latestIncludedDate"]
    exclusions = Counter()
    report = _empty_eligibility_report(descriptor)
    if membership_index is None and manifest is not None:
        membership_index = _manifest_membership_index(manifest)
        membership_index_available = _manifest_has_membership_entries(manifest)
    enforce_membership = bool(
        membership_index_available and isinstance(membership_index, dict))
    selected_candidates = []
    seen_case_ids = {}
    seen_outcome_origins = {}
    for case in cases:
        report["rawCaseCount"] += 1
        case_id = str(case.get("caseId"))
        oid = str(case.get("outcomeId"))

        def record_exclusion(category, reason, classification=None):
            exclusions[category] += 1
            if reason:
                exclusions[reason] += 1
                exclusions[f"{category}:{reason}"] += 1
                report["categoryReasons"][f"{category}:{reason}"] = (
                    report["categoryReasons"].get(f"{category}:{reason}", 0)
                    + 1)
                report["rejectionReasons"][reason] = (
                    report["rejectionReasons"].get(reason, 0) + 1)
            if classification is not None:
                for code in classification.get("rejectionReasons") or ():
                    code_text = str(code)
                    if not code_text:
                        continue
                    exclusions[code_text] += 1
                    exclusions[f"{category}:{code_text}"] += 1
                    report["rejectionReasons"][code_text] = (
                        report["rejectionReasons"].get(code_text, 0) + 1)
            report["excludedCaseCount"] += 1
            if classification is not None:
                for key, report_key, values in (
                        ("inputCategory", "inputCategories", [
                            classification.get("inputCategory")]),
                        ("universeCategory", "universeCategories", [
                            classification.get("universeCategory")]),
                        ("identityCategory", "identityCategories", [
                            classification.get("identityCategory")]),
                        ("featureRowCategory", "featureRowCategories", [
                            classification.get("featureRowCategory")]),
                        ("sourceCategory", "sourceCategories", [
                            classification.get("sourceCategory")]),
                        ("scopeCategory", "scopeCategories", [
                            classification.get("scopeCategory")]),
                        ("membershipCategory", "membershipCategories", [
                            classification.get("membershipCategory")]),
                        ("labelCategory", "labelCategories", [
                            classification.get("labelCategory")]),
                ):
                    for value in values:
                        if value not in (None, ""):
                            report[report_key][str(value)] = (
                                report[report_key].get(str(value), 0) + 1)
                for field, report_key in (
                        ("inputReasons", "inputReasons"),
                        ("universeReasons", "universeReasons"),
                        ("identityReasons", "identityReasons"),
                        ("featureRowReasons", "featureRowReasons"),
                        ("sourceReasons", "sourceReasons"),
                        ("scopeReasons", "scopeReasons"),
                        ("membershipReasons", "membershipReasons"),
                        ("labelReasons", "labelReasons"),
                        ("evidenceReasons", "evidenceReasons"),
                        ("rejectionReasons", "rejectionReasons"),
                ):
                    for code in classification.get(field) or ():
                        report[report_key][str(code)] = (
                            report[report_key].get(str(code), 0) + 1)

        day = str(case.get("targetDate", ""))[:10]
        if day and day > latest_day:
            record_exclusion("case_target_after_fit_cutoff",
                             "case_target_after_fit_cutoff")
            continue
        origin_raw = case.get("origin")
        if origin_raw in (None, ""):
            record_exclusion("missing_case_origin", "missing_case_origin")
            report["identityCategories"]["invalid"] = (
                report["identityCategories"].get("invalid", 0) + 1)
            report["identityReasons"]["missing_case_origin"] = (
                report["identityReasons"].get("missing_case_origin", 0) + 1)
            continue
        try:
            origin = replay.canonical_origin(
                origin_raw, context=f"{descriptor.get('blockId', 'forest')} training case")
        except ValueError:
            record_exclusion("invalid_case_origin", "invalid_case_origin")
            report["identityCategories"]["invalid"] = (
                report["identityCategories"].get("invalid", 0) + 1)
            continue
        if replay.parse_timestamp(origin) >= cutoff_boundary_dt:
            record_exclusion("case_origin_not_before_fit_cutoff",
                             "case_origin_not_before_fit_cutoff")
            continue
        if case_id in seen_case_ids:
            record_exclusion("duplicate_case_identity", "duplicate_case_id")
            report["identityCategories"]["invalid"] = (
                report["identityCategories"].get("invalid", 0) + 1)
            report["identityReasons"]["duplicate_case_id"] = (
                report["identityReasons"].get("duplicate_case_id", 0) + 1)
            if require_authoritative:
                dup_prov = case.get("inputProvenance")
                try:
                    dup_validation = mf.validate_case_input_provenance(
                        dup_prov, origin=origin,
                        require_authoritative=True,
                        allow_diagnostic=False,
                        raise_on_leakage=False,
                        raise_on_non_authoritative=False,
                        case=case)
                except (TypeError, ValueError):
                    dup_validation = {"authoritative": False}
                if not isinstance(dup_validation, dict) or not                         dup_validation.get("authoritative"):
                    exclusions["non_authoritative_input"] += 1
            continue
        prov = case.get("inputProvenance")
        if not isinstance(prov, dict) or not prov.get("inputs"):
            exclusions["missing_input_provenance"] += 1
            continue
        try:
            validation = mf.validate_case_input_provenance(
                prov, origin=origin, require_authoritative=bool(require_authoritative),
                allow_diagnostic=bool(include_diagnostic),
                raise_on_leakage=False, raise_on_non_authoritative=False,
                case=case)
        except ValueError as error:
            exclusions["invalid_input_provenance"] += 1
            continue
        origin_key = (oid, origin)
        if origin_key in seen_outcome_origins:
            record_exclusion("duplicate_case_identity",
                             "duplicate_outcome_origin")
            report["identityCategories"]["invalid"] = (
                report["identityCategories"].get("invalid", 0) + 1)
            report["identityReasons"]["duplicate_outcome_origin"] = (
                report["identityReasons"].get("duplicate_outcome_origin", 0)
                + 1)
            continue
        seen_case_ids[case_id] = True
        seen_outcome_origins[origin_key] = True
        classification = _classify_forest_case(
            case, manifest=manifest, membership_index=membership_index,
            enforce_membership=enforce_membership,
            snapshot_outcome=(
                snapshot_outcomes.get(oid)
                if oid in snapshot_outcomes else None),
            cutoff=cutoff, scoring_weights=scoring_weights,
            require_authoritative=bool(require_authoritative),
            strict_evidence=bool(strict_evidence),
            evidence_kind=evidence_kind,
            bind_feature_sources=True,
            bind_label_proof=bool(bind_label_proof) and oid in snapshot_outcomes,
            source_verifier=source_verifier,
            context=(
                f"{descriptor.get('blockId', 'forest')} training case "
                f"{case_id}"))
        if oid not in snapshot_outcomes:
            record_exclusion(
                "label_outcome_not_in_snapshot",
                "label_outcome_not_in_fit_cutoff_snapshot", classification)
            report["labelCategories"]["unavailable"] = (
                report["labelCategories"].get("unavailable", 0) + 1)
            report["labelReasons"]["label_outcome_not_in_fit_cutoff_snapshot"] = (
                report["labelReasons"].get(
                    "label_outcome_not_in_fit_cutoff_snapshot", 0) + 1)
            continue
        # Fit-cutoff input availability (in addition to strict origin check).
        validation = classification.get("inputValidation") or {}
        max_input = validation.get("maxInputAvailability")
        if max_input in (None, ""):
            max_input = (case.get("inputProvenance") or {}).get(
                "maxInputAvailability") if isinstance(
                    case.get("inputProvenance"), dict) else None
        if max_input not in (None, ""):
            try:
                max_dt = replay.parse_timestamp(replay.canonical_timestamp(
                    max_input, label="training case input availability"))
            except ValueError:
                classification = _append_classification_reason(
                    classification, "input_provenance_invalid",
                    "invalid_input_availability", group="source")
            else:
                if max_dt > allowed_input_dt:
                    classification = _append_classification_reason(
                        classification, "case_input_available_after_fit_cutoff",
                        "case_input_available_after_fit_cutoff",
                        group="source")
        category = classification.get("category")
        reason = classification.get("reason")
        record_counts = False
        keep = False
        if category == "authoritative":
            keep = True
        elif category == "diagnostic_non_authoritative":
            if not require_authoritative and include_diagnostic \
                    and classification.get("eligibleDiagnostic"):
                keep = True
            else:
                keep = False
        elif (category == "input_provenance_invalid"
              and not require_authoritative and include_diagnostic):
            # Explicit diagnostic replay may inspect incomplete/inconsistent
            # provenance rows, but never promotes them to authority.
            input_validation = classification.get("inputValidation") or {}
            status = str(input_validation.get("status") or "")
            reasons = set(classification.get("rejectionReasons") or [])
            keep = bool(
                status in ("diagnostic_incomplete_sources",
                           "rejected_inconsistent_provenance")
                and "input_leakage" not in reasons
                and "malformed_provenance" not in reasons)
        else:
            keep = False
        if keep:
            selected_candidates.append((case, classification))
            report["eligibleCaseCount"] += 1
        else:
            record_reason = reason or category or "ineligible"
            if require_authoritative and category in (
                    "input_provenance_invalid", "case_universe_invalid",
                    "diagnostic_non_authoritative",
                    "synthetic_real_evidence_conflict",
                    "unverified_real_evidence"):
                exclusions["non_authoritative_input"] += 1
            record_exclusion(
                category or "ineligible", record_reason, classification)
            record_counts = True
        if not record_counts:
            # Record observed categories even for selected cases.
            for key, report_key in (
                    ("inputCategory", "inputCategories"),
                    ("universeCategory", "universeCategories"),
                    ("identityCategory", "identityCategories"),
                    ("featureRowCategory", "featureRowCategories"),
                    ("sourceCategory", "sourceCategories"),
                    ("scopeCategory", "scopeCategories"),
                    ("membershipCategory", "membershipCategories"),
                    ("labelCategory", "labelCategories")):
                value = classification.get(key)
                if value not in (None, ""):
                    report[report_key][str(value)] = (
                        report[report_key].get(str(value), 0) + 1)
            for field, report_key in (
                    ("inputReasons", "inputReasons"),
                    ("universeReasons", "universeReasons"),
                    ("identityReasons", "identityReasons"),
                    ("featureRowReasons", "featureRowReasons"),
                    ("sourceReasons", "sourceReasons"),
                    ("scopeReasons", "scopeReasons"),
                    ("membershipReasons", "membershipReasons"),
                    ("labelReasons", "labelReasons"),
                    ("evidenceReasons", "evidenceReasons"),
                    ("rejectionReasons", "rejectionReasons")):
                for code in classification.get(field) or ():
                    report[report_key][str(code)] = (
                        report[report_key].get(str(code), 0) + 1)
    # Weight only selected eligible repeated origins; one total weight/outcome.
    groups = defaultdict(list)
    classification_by_case = {}
    for case, classification in selected_candidates:
        groups[str(case.get("outcomeId"))].append(case)
        classification_by_case[str(case.get("caseId"))] = classification
    selected = []
    weight_sums = {}
    origins_per_outcome = {}
    for outcome_id in sorted(groups):
        items = sorted(groups[outcome_id], key=lambda item: (
            str(item.get("targetDate", ""))[:10],
            str(item.get("origin", "")),
            str(item.get("caseId", ""))))
        weight = 1.0 / float(len(items))
        weight_sums[outcome_id] = 0.0
        origins_per_outcome[outcome_id] = len(items)
        for case in items:
            copy_case = dict(case)
            copy_case["legacyCaseWeight"] = float(case.get("caseWeight", 1.0))
            copy_case["caseWeight"] = weight
            copy_case["outcomeWeight"] = 1.0
            copy_case["correctedCaseWeight"] = weight
            classification = classification_by_case.get(str(case.get("caseId")))
            if isinstance(classification, dict):
                copy_case["canonicalEligibility"] = {
                    "contractVersion": classification.get("contractVersion"),
                    "category": classification.get("category"),
                    "reason": classification.get("reason"),
                    "inputCategory": classification.get("inputCategory"),
                    "universeCategory": classification.get("universeCategory"),
                    "identityCategory": classification.get("identityCategory"),
                    "featureRowCategory": classification.get(
                        "featureRowCategory"),
                    "sourceCategory": classification.get("sourceCategory"),
                    "scopeCategory": classification.get("scopeCategory"),
                    "membershipCategory": classification.get(
                        "membershipCategory"),
                    "labelCategory": classification.get("labelCategory"),
                    "eligibleAuthoritative": bool(
                        classification.get("eligibleAuthoritative")),
                    "eligibleDiagnostic": bool(
                        classification.get("eligibleDiagnostic")),
                    "evidenceKind": classification.get("evidenceKind"),
                    "fixtureMarked": bool(classification.get("fixtureMarked")),
                    "featureRowDigest": (
                        classification.get("featureRow") or {}).get("digest"),
                    "rejectionReasons": list(
                        classification.get("rejectionReasons") or []),
                }
            selected.append(copy_case)
            weight_sums[outcome_id] += weight
    selected.sort(key=lambda item: (
        str(item.get("targetDate", ""))[:10],
        str(item.get("origin", "")),
        str(item.get("caseId", ""))))
    report["eligibleCaseCount"] = len(selected)
    report["eligibleOutcomeCount"] = len(groups)
    report["eligibleOriginsPerOutcome"] = {
        oid: origins_per_outcome[oid] for oid in sorted(origins_per_outcome)}
    report["weightSumByOutcome"] = {
        oid: round(weight_sums[oid], 12) for oid in sorted(weight_sums)}
    report["allOutcomeWeightSumsOne"] = bool(all(
        abs(total - 1.0) <= 1e-9 for total in weight_sums.values()))
    report["exclusionCounts"] = dict(sorted(exclusions.items()))
    return selected, dict(sorted(exclusions.items())), report


def _select_training_cases(descriptor, cases, snapshot_outcomes, cutoff, *,
                           require_authoritative=False,
                           include_diagnostic=False,
                           manifest=None, membership_index=None,
                           membership_index_available=False,
                           scoring_weights=None, evidence_kind=None,
                           strict_evidence=False, bind_label_proof=False,
                           source_verifier=None):
    selected, exclusions, _report = _select_training_cases_detailed(
        descriptor, cases, snapshot_outcomes, cutoff,
        require_authoritative=require_authoritative,
        include_diagnostic=include_diagnostic, manifest=manifest,
        membership_index=membership_index,
        membership_index_available=membership_index_available,
        scoring_weights=scoring_weights, evidence_kind=evidence_kind,
        strict_evidence=strict_evidence,
        bind_label_proof=bind_label_proof,
        source_verifier=source_verifier)
    return selected, exclusions


def _filter_training_snapshot(snapshot, used_outcome_ids, snapshot_outcomes):
    used = sorted(str(item) for item in used_outcome_ids)
    subset = copy.deepcopy(snapshot)
    outcomes = {oid: copy.deepcopy(snapshot_outcomes[oid]) for oid in used
                if oid in snapshot_outcomes}
    dates = sorted({str(item.get("targetDate", ""))[:10]
                    for item in outcomes.values()
                    if str(item.get("targetDate", ""))[:10]})
    subset["outcomes"] = outcomes
    subset["outcomeIds"] = sorted(outcomes)
    subset["trainingOutcomeIds"] = sorted(outcomes)
    subset["dateRange"] = {
        "from": dates[0] if dates else None,
        "to": dates[-1] if dates else None,
    }
    return subset


def _eligibility_report_for_cases(classifications, *, block_id=None,
                                  cutoff_value=None, evidence_kind=None):
    report = _empty_eligibility_report({"blockId": block_id})
    report["fitInformationCutoff"] = cutoff_value
    report["evidenceKind"] = evidence_kind
    report["caseCount"] = len(classifications)
    report["eligibleAuthoritativeCaseCount"] = sum(
        1 for item in classifications
        if item.get("category") == "authoritative"
        and item.get("eligibleAuthoritative"))
    report["eligibleDiagnosticCaseCount"] = sum(
        1 for item in classifications if item.get("eligibleDiagnostic"))
    report["fixtureMarkedCaseCount"] = sum(
        1 for item in classifications if item.get("fixtureMarked"))
    report["categoryCounts"] = {}
    report["evidenceKindCounts"] = {}
    case_summaries = []
    for classification in sorted(
            classifications, key=lambda item: str(
                (item.get("identity") or {}).get("caseId"))):
        identity = classification.get("identity") or {}
        category_value = classification.get("category")
        if category_value not in (None, ""):
            report["categoryCounts"][str(category_value)] = (
                report["categoryCounts"].get(str(category_value), 0) + 1)
        evidence_kind = classification.get("evidenceKind")
        if evidence_kind not in (None, ""):
            report["evidenceKindCounts"][str(evidence_kind)] = (
                report["evidenceKindCounts"].get(str(evidence_kind), 0) + 1)
        for key, report_key in (
                ("inputCategory", "inputCategories"),
                ("universeCategory", "universeCategories"),
                ("identityCategory", "identityCategories"),
                ("featureRowCategory", "featureRowCategories"),
                ("sourceCategory", "sourceCategories"),
                ("scopeCategory", "scopeCategories"),
                ("membershipCategory", "membershipCategories"),
                ("labelCategory", "labelCategories")):
            value = classification.get(key)
            if value not in (None, ""):
                report[report_key][str(value)] = (
                    report[report_key].get(str(value), 0) + 1)
        for field, report_key in (
                ("inputReasons", "inputReasons"),
                ("universeReasons", "universeReasons"),
                ("identityReasons", "identityReasons"),
                ("featureRowReasons", "featureRowReasons"),
                ("sourceReasons", "sourceReasons"),
                ("scopeReasons", "scopeReasons"),
                ("membershipReasons", "membershipReasons"),
                ("labelReasons", "labelReasons"),
                ("evidenceReasons", "evidenceReasons"),
                ("rejectionReasons", "rejectionReasons")):
            for code in classification.get(field) or ():
                report[report_key][str(code)] = (
                    report[report_key].get(str(code), 0) + 1)
        case_summaries.append({
            "caseId": identity.get("caseId"),
            "outcomeId": identity.get("outcomeId"),
            "category": category_value,
            "reason": classification.get("reason"),
            "inputCategory": classification.get("inputCategory"),
            "universeCategory": classification.get("universeCategory"),
            "identityCategory": classification.get("identityCategory"),
            "featureRowCategory": classification.get("featureRowCategory"),
            "sourceCategory": classification.get("sourceCategory"),
            "scopeCategory": classification.get("scopeCategory"),
            "membershipCategory": classification.get("membershipCategory"),
            "labelCategory": classification.get("labelCategory"),
            "eligibleAuthoritative": bool(
                classification.get("eligibleAuthoritative")),
            "eligibleDiagnostic": bool(
                classification.get("eligibleDiagnostic")),
            "evidenceKind": evidence_kind,
            "fixtureMarked": bool(classification.get("fixtureMarked")),
            "rejectionReasons": list(
                classification.get("rejectionReasons") or []),
        })
    report["categoryCounts"] = dict(sorted(report["categoryCounts"].items()))
    report["evidenceKindCounts"] = dict(sorted(
        report["evidenceKindCounts"].items()))
    report["allCasesAuthoritativeEligible"] = bool(all(
        item["eligibleAuthoritative"] for item in case_summaries)) and bool(
        case_summaries)
    report["casesSha256"] = _canonical_sha256(case_summaries)
    return report


def _training_case_membership(cases, *, snapshot_outcomes, cutoff,
                              evidence_kind=None):
    rows = []
    source_revision_rows = []
    source_names = set()
    outcome_ids = set()
    for case in sorted(cases, key=lambda item: str(item.get("caseId"))):
        oid = str(case.get("outcomeId"))
        outcome_ids.add(oid)
        prov = case.get("inputProvenance")
        prov = prov if isinstance(prov, dict) else {}
        feature_digest, feature_version = \
            mr.canonical_case_feature_row_digest_compat(case)
        prov_sha = _canonical_sha256(prov)
        universe = case.get("caseUniverse")
        label = snapshot_outcomes.get(oid)
        label = label if isinstance(label, dict) else {}
        revision_prov = label.get("revisionProvenance")
        revision_prov = revision_prov if isinstance(revision_prov, dict) else {}
        label_known = (label.get("revisionKnownFrom")
                       or revision_prov.get("knownFrom")
                       or revision_prov.get("availableAt")
                       or label.get("revisionAvailableAt"))
        row = {
            "caseId": str(case.get("caseId")),
            "outcomeId": oid,
            "origin": replay.canonical_origin(case.get("origin")),
            "targetDate": str(case.get("targetDate"))[:10],
            "gameId": str(case.get("gameId")),
            "playerId": str(case.get("playerId")),
            "caseWeight": float(case.get("caseWeight", 1.0)),
            "featureRowDigest": feature_digest,
            "featureRowContractVersion": feature_version,
            "inputProvenanceDigest": prov.get("revisionDigest"),
            "inputProvenanceSha256": prov_sha,
            "caseUniverseSha256": (
                _canonical_sha256(universe) if universe is not None else None),
            "labelRevisionId": label.get("revisionId"),
            "labelRevisionKnownFrom": label_known,
            "labelRevisionSource": label.get("revisionSource"),
            "labelRevisionProvenanceSha256": (
                _canonical_sha256(revision_prov) if revision_prov else None),
        }
        rows.append(row)
        for entry in prov.get("inputs") or ():
            if not isinstance(entry, dict):
                continue
            source = str(entry.get("source") or "")
            source_names.add(source)
            source_revision_rows.append([
                str(case.get("caseId")), oid, source,
                str(entry.get("revisionId") or ""),
                entry.get("availableAt"),
                entry.get("evidenceQuality"),
                bool(entry.get("authoritative")),
            ])
    rows.sort(key=lambda item: item["caseId"])
    source_revision_rows.sort()
    source_ledger = {
        "sourceLedgerVersion": "pit-ml-source-fit-ledger-1",
        "sourceNames": sorted(source_names),
        "sourceRevisionCount": len(source_revision_rows),
        "sourceRevisionBindingSha256":
            _canonical_sha256(source_revision_rows),
        "inputProvenanceBindingSha256": _canonical_sha256(sorted(
            [row["caseId"], row["outcomeId"],
             row["inputProvenanceSha256"],
             row["caseUniverseSha256"],
             row["featureRowDigest"]]
            for row in rows)),
        "featureRowBindingSha256": _canonical_sha256(sorted(
            [row["caseId"], row["outcomeId"],
             row["featureRowDigest"]] for row in rows)),
        "outcomeLabelRevisionBindingSha256": _canonical_sha256(sorted(
            [row["caseId"], row["outcomeId"],
             row["labelRevisionId"], row["labelRevisionKnownFrom"]]
            for row in rows)),
        "sources": sorted(source_names),
    }
    return {
        "membershipVersion": mr.CASE_TRAINING_MEMBERSHIP_VERSION,
        "canonicalEligibilityVersion":
            mr.CANONICAL_CASE_ELIGIBILITY_VERSION,
        "fitInformationCutoff": cutoff["value"],
        "fitInformationCutoffBoundary": cutoff["boundary"],
        "evidenceKind": evidence_kind,
        "caseCount": len(rows),
        "outcomeCount": len(outcome_ids),
        "caseIds": [row["caseId"] for row in rows],
        "caseIdsSha256": _canonical_sha256(
            [row["caseId"] for row in rows]),
        "outcomeIds": sorted(outcome_ids),
        "outcomeIdsSha256": _canonical_sha256(sorted(outcome_ids)),
        "membershipRowsSha256": _canonical_sha256(rows),
        "rows": rows,
        "sourceFitLedger": source_ledger,
    }


def _mark_fit_manifest_diagnostic(manifest, *, evidence_kind, synthetic_only,
                                  membership, report, scope):
    manifest = copy.deepcopy(manifest)
    effective_kind = str(evidence_kind or "unspecified").strip() or "unspecified"
    if effective_kind.casefold() == "real":
        effective_kind = "unverified_real_claim"
    existing_inputs = list(manifest.get("inputs") or [])
    input_times = [
        replay.canonical_timestamp(item.get("availableAt"),
                                   label="fit input availableAt")
        for item in existing_inputs
        if isinstance(item, dict) and item.get("availableAt") not in (None, "")]
    marker_time = (manifest.get("maxInputAvailability")
                   or (max(input_times, key=replay.parse_timestamp)
                       if input_times else None))
    allowed = replay.resolve_cutoff(
        manifest["fitInformationCutoff"],
        label="fit manifest diagnostic marker")["latestAllowedInputAvailability"]
    if marker_time in (None, "") or \
            replay.parse_timestamp(marker_time) > replay.parse_timestamp(allowed):
        marker_time = allowed
    marker = replay.normalize_input_provenance({
        "source": "evidence_disposition",
        "revisionId": f"evidence-disposition:{effective_kind}:non-authoritative",
        "availableAt": marker_time,
        "evidenceQuality": "unknown",
        "authoritative": False,
        "diagnosticOnly": True,
        "note": (
            "explicit diagnostic/synthetic evidence disposition; this fit "
            "manifest is non-authoritative and cannot qualify a real gate"),
    }, context="fit manifest evidence_disposition marker")
    manifest["inputs"] = existing_inputs + [marker]
    manifest["authoritative"] = False
    manifest["evidenceKind"] = effective_kind
    manifest["syntheticOnly"] = True
    manifest["notRealEvidence"] = True
    manifest["diagnosticOnly"] = True
    manifest["trainingCaseMembership"] = copy.deepcopy(membership)
    manifest["canonicalEligibilityReport"] = copy.deepcopy(report)
    manifest["caseEligibilityScope"] = copy.deepcopy(scope)
    manifest["evidenceDisposition"] = {
        "dispositionVersion": "ml-evidence-disposition-1",
        "evidenceKind": effective_kind,
        "requestedEvidenceKind": effective_kind,
        "validationMode": "production",
        "syntheticOnly": True,
        "notRealEvidence": True,
        "fixtureOnly": True,
        "contractFixtureOnly": effective_kind.casefold() in (
            "contract_fixture", "contract_fixture_only"),
        "diagnosticOnly": True,
        "authoritativeEligible": False,
        "realEvidenceBound": False,
        "activationAllowed": False,
        "sourceIdentityVerified": False,
        "blockerCodes": ["explicit_fixture_or_diagnostic_marker"],
        "markerNames": [f"fitManifest.evidenceKind:{effective_kind}"],
        "markerSet": sorted({
            "contract_fixture" if effective_kind.casefold().startswith(
                "contract") else
            ("diagnostic_fixture" if "diagnostic" in effective_kind.casefold()
             else "synthetic_fixture")
        }),
    }
    return manifest


def attach_tuning_selection_to_fit_manifest(fit_manifest, selection):
    """Attach the cutoff-bound tuning selection ledger to a fit manifest."""
    if not isinstance(fit_manifest, dict):
        raise ValueError("fit manifest must be a mapping")
    selection_copy = copy.deepcopy(selection)
    selection_hash = selection_copy.get("tuningEvidenceSha256") or (
        _selection_evidence_sha256(selection_copy))
    selection_copy["tuningEvidenceSha256"] = selection_hash
    fit_manifest["tuningSelectionEvidenceVersion"] = (
        FOREST_TUNING_EVIDENCE_VERSION)
    fit_manifest["tuningSelection"] = selection_copy
    fit_manifest["tuningSelectionSha256"] = selection_hash
    fit_manifest["tuningSelectionLabelCutoff"] = selection_copy.get(
        "targetBlockCutoff")
    fit_manifest["tuningSelectionValidationOrigin"] = selection_copy.get(
        "targetValidationOrigin")
    fit_manifest["tuningSelectionLabelEvidenceSha256"] = (
        (selection_copy.get("labelEvidence") or {}).get(
            "selectedLabelEvidenceSha256"))
    fit_manifest["tuningSelectionMaxLabelAvailability"] = (
        (selection_copy.get("labelEvidence") or {}).get(
            "maxLabelAvailability"))
    fit_manifest["tuningSelectionAuthoritativeEligible"] = bool(
        selection_copy.get("authoritativeEligible"))
    fit_manifest["tuningSelectionDiagnosticOnly"] = bool(
        selection_copy.get("diagnosticOnly"))
    fit_manifest["tuningSelectionEvidenceKind"] = selection_copy.get(
        "evidenceKind")
    fit_manifest["tuningSelectionEvidenceBlockers"] = list(
        selection_copy.get("evidenceBlockers") or [])
    fit_manifest["tuningSelectionId"] = selection_copy.get(
        "tuningSelectionId")
    fit_manifest["tuningInformationCutoff"] = selection_copy.get(
        "targetBlockCutoff")
    fit_manifest["tuningSourceThroughDate"] = selection_copy.get(
        "sourceThroughDate")
    fit_manifest["tuningMaxConsumedLabelAvailableAt"] = (
        (selection_copy.get("labelEvidence") or {}).get("maxLabelAvailability"))
    fit_manifest["tuningSourceLabelEvidenceSha256"] = (
        selection_copy.get("sourceLabelEvidenceSha256"))
    fit_manifest["tuningPredictionEvidenceSha256"] = selection_copy.get(
        "predictionEvidenceSha256")
    fit_manifest["maxConsumedLabelAvailableAt"] = (
        selection_copy.get("maxConsumedLabelAvailableAt"))
    fit_manifest["tuningSelectionAuthoritativeTuningEvidence"] = bool(
        selection_copy.get("authoritativeTuningEvidence"))
    fit_manifest["tuningSelectionIssuedHistoricalForecast"] = False
    return fit_manifest


def _make_fit_manifest_builder(descriptor, snapshot, snapshot_outcomes, cutoff, *,
                               scoring_weights, execution_timestamp,
                               require_authoritative=False, manifest=None,
                               membership_index=None,
                               membership_index_available=False,
                               evidence_kind=None, synthetic_only=False,
                               strict_evidence=None, source_verifier=None,
                               label_source=None, tuning_selection=None):
    if strict_evidence is None:
        strict_evidence = bool(
            evidence_kind not in (None, "")
            and str(evidence_kind).strip().casefold() == "real"
            and not synthetic_only)
    earliest = descriptor.get("earliestValidationOrigin")
    artifact_cutoffs = {
        role: cutoff["value"] for role in replay.FIT_ARTIFACT_ROLES}
    expected_cutoff = cutoff["value"]
    cutoff_boundary_dt = replay.parse_timestamp(cutoff["boundary"])
    allowed_input_dt = replay.parse_timestamp(
        cutoff["latestAllowedInputAvailability"])
    latest_day = cutoff["latestIncludedDate"]
    if membership_index is None and manifest is not None:
        membership_index = _manifest_membership_index(manifest)
        membership_index_available = _manifest_has_membership_entries(manifest)
    enforce_membership = bool(
        membership_index_available and isinstance(membership_index, dict))
    expected_league = manifest.get("league") if isinstance(manifest, dict) \
        else None
    expected_season = manifest.get("season") if isinstance(manifest, dict) \
        else None
    expected_scoring_version = None
    if isinstance(manifest, dict) and manifest.get("scoringVersion") not in (
            None, ""):
        expected_scoring_version = manifest.get("scoringVersion")
    else:
        try:
            expected_scoring_version = mr.model_module.scoring_version(
                dict(scoring_weights))
        except Exception:
            expected_scoring_version = mr.PRIMARY_SCORING_VERSION

    def builder(used_outcome_ids, used_cases=None):
        used = sorted(str(item) for item in used_outcome_ids)
        used_set = set(used)
        subset = _filter_training_snapshot(snapshot, used, snapshot_outcomes)
        case_list = list(used_cases or ())
        if not case_list:
            case_list = list(descriptor.get("trainingCasesForManifest") or [])
        case_list = [
            case for case in case_list
            if str(case.get("outcomeId")) in used_set]
        if not case_list:
            raise ValueError(
                f"{descriptor.get('blockId', 'forest')}: fit manifest builder "
                "received no training cases for the used outcome IDs")
        classifications = []
        for case in case_list:
            case_id = str(case.get("caseId"))
            oid = str(case.get("outcomeId"))
            classification = _classify_forest_case(
                case, manifest=manifest, membership_index=membership_index,
                enforce_membership=enforce_membership,
                snapshot_outcome=snapshot_outcomes.get(oid), cutoff=cutoff,
                scoring_weights=scoring_weights,
                require_authoritative=bool(require_authoritative),
                strict_evidence=bool(strict_evidence),
                evidence_kind=evidence_kind, bind_feature_sources=True,
                bind_label_proof=True, source_verifier=source_verifier,
                context=(
                    f"{descriptor.get('blockId', 'forest')} fit manifest "
                    f"training case {case_id}"))
            day = str(case.get("targetDate", ""))[:10]
            if day and day > latest_day:
                classification = _append_classification_reason(
                    classification, "label_evidence_invalid",
                    "case_target_after_fit_cutoff", group="label")
            origin_raw = case.get("origin")
            if origin_raw in (None, ""):
                classification = _append_classification_reason(
                    classification, "case_identity_invalid",
                    "missing_case_origin", group="identity")
            else:
                try:
                    origin = replay.canonical_origin(origin_raw)
                except ValueError:
                    origin = None
                if origin is not None and replay.parse_timestamp(
                        origin) >= cutoff_boundary_dt:
                    classification = _append_classification_reason(
                        classification, "label_evidence_invalid",
                        "case_origin_not_before_fit_cutoff", group="label")
            validation = classification.get("inputValidation") or {}
            max_input = validation.get("maxInputAvailability")
            if max_input in (None, ""):
                prov = case.get("inputProvenance")
                max_input = prov.get("maxInputAvailability") if isinstance(
                    prov, dict) else None
            if max_input not in (None, ""):
                try:
                    max_dt = replay.parse_timestamp(replay.canonical_timestamp(
                        max_input, label="training case input availability"))
                except ValueError:
                    max_dt = None
                    classification = _append_classification_reason(
                        classification, "input_provenance_invalid",
                        "invalid_input_availability", group="source")
                if max_dt is not None and max_dt > allowed_input_dt:
                    classification = _append_classification_reason(
                        classification,
                        "case_input_available_after_fit_cutoff",
                        "case_input_available_after_fit_cutoff",
                        group="source")
            classifications.append(classification)
        hard_invalid = {
            "missing_input_provenance", "input_leakage",
            "case_identity_invalid", "feature_row_invalid",
            "input_provenance_invalid", "case_universe_invalid",
            "case_scope_invalid", "case_membership_invalid",
            "synthetic_real_evidence_conflict", "unverified_real_evidence",
            "label_evidence_invalid", "case_input_available_after_fit_cutoff",
        }
        rejected = []
        for case, classification in zip(case_list, classifications):
            category = classification.get("category")
            if require_authoritative:
                if category != "authoritative" or not classification.get(
                        "eligibleAuthoritative"):
                    rejected.append((case, classification))
            else:
                if category in hard_invalid:
                    rejected.append((case, classification))
                elif strict_evidence and not classification.get(
                        "eligibleAuthoritative"):
                    rejected.append((case, classification))
        if rejected:
            details = "; ".join(
                f"{case.get('caseId')}: {cls.get('category')} "
                f"reason={cls.get('reason')} "
                f"reasons={','.join(cls.get('rejectionReasons') or [])}"
                for case, cls in rejected[:4])
            raise ValueError(
                f"{descriptor.get('blockId', 'forest')}: fit manifest builder "
                "independently rejected canonically ineligible training "
                f"case(s) ({len(rejected)}): {details}")
        manifest_out = mr.build_corrected_fit_manifest(
            fit_cutoff=expected_cutoff,
            training_label_snapshot=subset,
            training_cases=case_list,
            label_source=label_source,
            source_verifier=source_verifier,
            model_version=ff.FOREST_CANDIDATE_VERSION,
            calibration_version="none",
            preprocessing_version=FOREST_COMPONENT_PREPROCESSING_VERSION,
            fit_type="retrospective_reconstruction",
            retrospective=True,
            execution_timestamp=execution_timestamp,
            artifact_cutoffs=artifact_cutoffs,
            calibration_information_cutoff=expected_cutoff,
            feature_version=mf.FEATURE_VERSION,
            scoring_weights=scoring_weights)
        report = _eligibility_report_for_cases(
            classifications, block_id=descriptor.get("blockId"),
            cutoff_value=expected_cutoff, evidence_kind=evidence_kind)
        membership = _training_case_membership(
            case_list, snapshot_outcomes=snapshot_outcomes, cutoff=cutoff,
            evidence_kind=evidence_kind)
        scope = {
            "eligibilityContractVersion":
                mr.CANONICAL_CASE_ELIGIBILITY_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "league": expected_league,
            "season": expected_season,
            "scoringVersion": expected_scoring_version,
            "fitInformationCutoff": expected_cutoff,
        }
        real_mode = bool(
            strict_evidence or (
                evidence_kind not in (None, "")
                and str(evidence_kind).strip().casefold() == "real"))
        if not real_mode:
            manifest_out = _mark_fit_manifest_diagnostic(
                manifest_out, evidence_kind=evidence_kind,
                synthetic_only=synthetic_only, membership=membership,
                report=report, scope=scope)
        else:
            manifest_out = copy.deepcopy(manifest_out)
            manifest_out["trainingCaseMembership"] = membership
            manifest_out["canonicalEligibilityReport"] = report
            manifest_out["caseEligibilityScope"] = scope
        if tuning_selection is not None:
            attach_tuning_selection_to_fit_manifest(manifest_out, tuning_selection)
        manifest_out = replay.validate_fit_manifest(
            manifest_out, origin=earliest, evaluated_outcome_ids=[
                str(item.get("outcomeId"))
                for item in (descriptor.get("validationOutcomeEntries") or [])],
            require_authoritative=bool(
                require_authoritative and real_mode),
            context=f"{descriptor['blockId']} forest fit manifest")
        return manifest_out

    return builder


# ---------------------------------------------------------------------------
# Block preparation / fitting
def prepare_block_training_context(descriptor, cases, outcomes, *,
                                   revision_store=None,
                                   require_authoritative=False,
                                   include_diagnostic=False,
                                   scoring_weights=None, manifest=None,
                                   membership_index=None,
                                   membership_index_available=False,
                                   evidence_kind=None, synthetic_only=False,
                                   strict_evidence=None,
                                   source_verifier=None):
    scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    if strict_evidence is None:
        strict_evidence = bool(
            evidence_kind not in (None, "")
            and str(evidence_kind).strip().casefold() == "real"
            and not synthetic_only)
    if membership_index is None and manifest is not None:
        membership_index = _manifest_membership_index(manifest)
        membership_index_available = _manifest_has_membership_entries(manifest)
    snapshot, snapshot_outcomes, snapshot_basis, cutoff = \
        _prepare_training_snapshot(
            descriptor, outcomes, revision_store=revision_store,
            require_authoritative=require_authoritative,
            include_diagnostic=include_diagnostic,
            scoring_weights=scoring_weights,
            source_verifier=source_verifier)
    training_cases, exclusions, eligibility_report = \
        _select_training_cases_detailed(
            descriptor, cases, snapshot_outcomes, cutoff,
            require_authoritative=require_authoritative,
            include_diagnostic=include_diagnostic, manifest=manifest,
            membership_index=membership_index,
            membership_index_available=membership_index_available,
            scoring_weights=scoring_weights, evidence_kind=evidence_kind,
            strict_evidence=bool(strict_evidence), bind_label_proof=True,
            source_verifier=source_verifier)
    if not training_cases:
        raise ValueError(
            f"{descriptor['blockId']}: no eligible training cases before fit "
            f"cutoff {cutoff['value']} (exclusions={exclusions}, "
            f"snapshot={snapshot_basis['outcomeCount']})")
    training_outcomes = {
        str(case["outcomeId"]): snapshot_outcomes[str(case["outcomeId"])]
        for case in training_cases
        if str(case["outcomeId"]) in snapshot_outcomes}
    return {
        "descriptor": descriptor,
        "cases": cases,
        "outcomes": outcomes,
        "snapshot": snapshot,
        "snapshotOutcomes": snapshot_outcomes,
        "snapshotBasis": snapshot_basis,
        "cutoff": cutoff,
        "trainingCases": training_cases,
        "trainingOutcomes": training_outcomes,
        "trainingCaseExclusions": exclusions,
        "trainingCaseEligibilityReport": eligibility_report,
        "requireAuthoritative": bool(require_authoritative),
        "scoringWeights": scoring_weights,
        "manifest": manifest,
        "membershipIndex": membership_index,
        "membershipIndexAvailable": bool(membership_index_available),
        "evidenceKind": evidence_kind,
        "syntheticOnly": bool(synthetic_only),
        "strictEvidence": bool(strict_evidence),
        "sourceVerifier": source_verifier,
        "realEvidenceRequested": bool(
            str(evidence_kind or "").strip().casefold() == "real"
            and not synthetic_only),
        "revisionStore": revision_store,
    }


def fit_context_candidate(context, *, config, execution_timestamp=None,
                          require_authoritative=False,
                          tuning_selection=None):
    descriptor = context["descriptor"]
    scoring_weights = context["scoringWeights"]
    timestamp = execution_timestamp or _now_utc()
    builder_context = dict(descriptor)
    builder_context["trainingCasesForManifest"] = context["trainingCases"]
    builder_context["validationOutcomeEntries"] = list(
        descriptor.get("entries") or [])
    builder = _make_fit_manifest_builder(
        builder_context, context["snapshot"], context["snapshotOutcomes"],
        context["cutoff"], scoring_weights=scoring_weights,
        execution_timestamp=timestamp,
        require_authoritative=require_authoritative,
        manifest=context.get("manifest"),
        membership_index=context.get("membershipIndex"),
        membership_index_available=context.get(
            "membershipIndexAvailable", False),
        evidence_kind=context.get("evidenceKind"),
        synthetic_only=bool(context.get("syntheticOnly", False)),
        strict_evidence=bool(context.get("strictEvidence", False)),
        source_verifier=context.get("sourceVerifier"),
        label_source=context.get("revisionStore"),
        tuning_selection=tuning_selection)
    candidate = _make_candidate(config)
    candidate.fit(
        context["trainingCases"], context["trainingOutcomes"],
        scoring_weights=scoring_weights,
        training_cutoff=descriptor["fitCutoff"],
        fit_manifest_builder=builder,
        enforce_origin_before_cutoff=True)
    if context.get("realEvidenceRequested") \
            and not candidate.fit_manifest.get("authoritative"):
        raise ValueError(
            f"{descriptor['blockId']}: fit manifest is not authoritative and "
            "authoritative corrected OOF fitting was requested")
    candidate.partition["trainingCaseExclusions"] = dict(
        context["trainingCaseExclusions"])
    candidate.partition["trainingCaseEligibilityReport"] = copy.deepcopy(
        context.get("trainingCaseEligibilityReport") or {})
    candidate.partition["trainingSnapshot"] = {
        key: value for key, value in context["snapshotBasis"].items()
        if key not in ("inputs", "counts")}
    candidate.partition["trainingSnapshotCounts"] = dict(
        context["snapshotBasis"].get("counts") or {})
    return candidate


# ---------------------------------------------------------------------------
# Validation cohort / case enrichment
def _entry_to_case(case, entry, descriptor):
    oid = str(entry.get("outcomeId", case.get("outcomeId")))
    if str(case.get("outcomeId")) != oid:
        return None
    case_copy = dict(case)
    target_day = str(entry.get("targetDate") or case.get("targetDate"))[:10]
    case_copy["targetDate"] = target_day
    case_copy["origin"] = replay.canonical_origin(
        entry.get("origin") or case.get("origin"),
        context=f"{descriptor['blockId']} validation entry")
    case_copy["caseWeight"] = float(entry.get("weight", case.get("caseWeight", 1.0)))
    case_copy["outcomeWeight"] = 1.0
    case_copy["correctedCaseWeight"] = float(case_copy["caseWeight"])
    case_copy["correctedSplitName"] = descriptor["validationSplitName"]
    case_copy["legacySplit"] = case.get("split")
    case_copy["split"] = descriptor["validationSplitName"]
    canonical_fold = _canonical_rolling_fold(target_day)
    case_copy["canonicalFold"] = (
        canonical_fold["fold"] if canonical_fold is not None else None)
    if canonical_fold is not None:
        case_copy["foldInfo"] = canonical_fold
        case_copy["fold"] = canonical_fold["fold"]
    else:
        case_copy.pop("foldInfo", None)
        case_copy.pop("fold", None)
    case_copy["leadBucket"] = entry.get("leadBucket", case.get("leadBucket"))
    if entry.get("originLeadOffsetDays") is not None:
        case_copy["originLeadOffsetDays"] = entry["originLeadOffsetDays"]
    membership_entry = {
        key: copy.deepcopy(entry.get(key))
        for key in (
            "caseId", "outcomeId", "origin", "targetDate", "gameId",
            "playerId", "weight", "caseFeatureRowDigest",
            "caseFeatureRowContractVersion",
        )
        if key in entry
    }
    case_copy["_forestMembershipEntry"] = membership_entry
    return case_copy


def build_validation_cases(descriptor, cases, outcomes, *,
                           require_authoritative=False,
                           manifest=None, scoring_weights=None,
                           evidence_kind=None, strict_evidence=None,
                           source_verifier=None):
    if strict_evidence is None:
        strict_evidence = bool(
            evidence_kind not in (None, "")
            and str(evidence_kind).strip().casefold() == "real")
    entries = descriptor.get("entries")
    if entries is None:
        raise ValueError(
            f"{descriptor['blockId']}: corrected manifest must include "
            "membership entries for honest OOF validation membership "
            "(include_membership_entries=True)")
    cases_by_id = {str(case["caseId"]): case for case in cases}
    validation_cases = []
    missing = []
    seen_case_ids = set()
    classifications = []
    cutoff_res = replay.resolve_cutoff(
        descriptor.get("fitCutoff")
        or (descriptor.get("fitManifest") or {}).get("fitInformationCutoff")
        or "2026-01-01",
        label=f"{descriptor['blockId']} validation fit cutoff")
    cutoff_boundary_dt = replay.parse_timestamp(cutoff_res["boundary"])
    for entry in entries:
        case_id = str(entry.get("caseId"))
        if case_id in seen_case_ids:
            raise ValueError(
                f"{descriptor['blockId']}: duplicate validation caseId {case_id}")
        seen_case_ids.add(case_id)
        case = cases_by_id.get(case_id)
        if case is None:
            missing.append(case_id)
            continue
        enriched = _entry_to_case(case, entry, descriptor)
        if enriched is None:
            raise ValueError(
                f"{descriptor['blockId']}: manifest validation entry outcome "
                f"disagrees with case {case_id}")
        oid = str(enriched["outcomeId"])
        outcome = outcomes.get(oid)
        if outcome is None:
            raise ValueError(
                f"{descriptor['blockId']}: missing outcome {oid} for case {case_id}")
        played = bool(outcome.get("playedVerified"))
        if not played and not ff._is_status_override_case(enriched):
            # Corrected membership should only contain played outcomes.
            raise ValueError(
                f"{descriptor['blockId']}: validation case {case_id} outcome is "
                "not played/verified")
        classification = _classify_forest_case(
            enriched, manifest=manifest,
            membership_index={case_id: entry},
            enforce_membership=True, snapshot_outcome=None,
            cutoff=cutoff_res, scoring_weights=scoring_weights,
            require_authoritative=bool(require_authoritative),
            strict_evidence=bool(strict_evidence),
            evidence_kind=evidence_kind, bind_feature_sources=True,
            bind_label_proof=False, source_verifier=source_verifier,
            context=(
                f"{descriptor['blockId']} validation case {case_id}"))
        origin_dt = replay.parse_timestamp(
            replay.canonical_origin(enriched.get("origin")))
        if origin_dt <= cutoff_boundary_dt:
            classification = _append_classification_reason(
                classification, "label_evidence_invalid",
                "case_origin_not_before_fit_cutoff", group="label")
        category = classification.get("category")
        hard_invalid = {
            "missing_input_provenance", "input_leakage",
            "case_identity_invalid", "feature_row_invalid",
            "input_provenance_invalid", "case_universe_invalid",
            "case_scope_invalid", "case_membership_invalid",
            "synthetic_real_evidence_conflict", "unverified_real_evidence",
            "label_evidence_invalid",
        }
        if category in hard_invalid or (
                require_authoritative
                and not classification.get("eligibleAuthoritative")):
            raise ValueError(
                f"{descriptor['blockId']}: validation case {case_id} rejected "
                f"by canonical eligibility: category={category} "
                f"reason={classification.get('reason')} "
                f"reasons={','.join(classification.get('rejectionReasons') or [])}")
        enriched["canonicalEligibility"] = {
            "contractVersion": classification.get("contractVersion"),
            "category": category,
            "reason": classification.get("reason"),
            "inputCategory": classification.get("inputCategory"),
            "universeCategory": classification.get("universeCategory"),
            "identityCategory": classification.get("identityCategory"),
            "featureRowCategory": classification.get("featureRowCategory"),
            "sourceCategory": classification.get("sourceCategory"),
            "scopeCategory": classification.get("scopeCategory"),
            "membershipCategory": classification.get("membershipCategory"),
            "eligibleAuthoritative": bool(
                classification.get("eligibleAuthoritative")),
            "eligibleDiagnostic": bool(
                classification.get("eligibleDiagnostic")),
            "evidenceKind": classification.get("evidenceKind"),
            "fixtureMarked": bool(classification.get("fixtureMarked")),
            "featureRowDigest": (
                classification.get("featureRow") or {}).get("digest"),
            "rejectionReasons": list(
                classification.get("rejectionReasons") or []),
        }
        classifications.append(classification)
        validation_cases.append(enriched)
    validation_cases.sort(key=lambda item: (
        str(item.get("targetDate", ""))[:10],
        str(item.get("origin", "")),
        str(item.get("gameId", "")),
        str(item.get("playerId", "")),
        str(item.get("caseId", ""))))
    # Enforce per-outcome origin weights sum to one on the accepted cohort.
    weights_by_outcome = defaultdict(float)
    origins_by_outcome = defaultdict(int)
    for case in validation_cases:
        weights_by_outcome[str(case["outcomeId"])] += float(case["caseWeight"])
        origins_by_outcome[str(case["outcomeId"])] += 1
    bad_weights = {oid: round(total, 9)
                   for oid, total in weights_by_outcome.items()
                   if abs(total - 1.0) > 1e-6}
    if bad_weights:
        raise ValueError(
            f"{descriptor['blockId']}: validation origin weights do not sum to "
            f"one per outcome: {bad_weights}")
    report = _eligibility_report_for_cases(
        classifications, block_id=descriptor.get("blockId"),
        cutoff_value=cutoff_res["value"], evidence_kind=evidence_kind)
    return {
        "cases": validation_cases,
        "missingCaseIds": missing,
        "caseCount": len(validation_cases),
        "outcomeCount": len(weights_by_outcome),
        "weightSum": float(sum(weights_by_outcome.values())),
        "originCounts": dict(sorted(Counter(
            str(case["outcomeId"]) for case in validation_cases).items())),
        "canonicalEligibilityReport": report,
        "canonicalEligibilityReportSha256": _canonical_sha256(report),
        "inputCategories": report["inputCategories"],
        "universeCategories": report["universeCategories"],
        "identityReasons": report["identityReasons"],
        "featureRowReasons": report["featureRowReasons"],
        "sourceReasons": report["sourceReasons"],
        "labelReasons": report["labelReasons"],
    }


def validate_cases_with_fit(candidate, validation_cases, *, artifact_manifest=None,
                            require_authoritative=False,
                            require_case_input_provenance=True,
                            require_canonical_eligibility=None,
                            scoring_weights=None, evidence_kind=None):
    if isinstance(getattr(candidate, "fit_manifest", None), dict) and \
            "tuningSelection" in candidate.fit_manifest:
        validate_fit_manifest_tuning_evidence(
            candidate.fit_manifest,
            target_block_id=(
                (candidate.fit_manifest.get("tuningSelection") or {}).get(
                    "targetBlockId")),
            target_fit_fold=(
                (candidate.fit_manifest.get("tuningSelection") or {}).get(
                    "targetFitFold")),
            require_authoritative=False)
    validated = []
    evaluated_ids = sorted({str(case["outcomeId"]) for case in validation_cases})
    if require_canonical_eligibility is None:
        require_canonical_eligibility = bool(require_authoritative)
    fit_scope = _fit_manifest_scope(candidate.fit_manifest)
    for case in validation_cases:
        fold_spec = case.get("foldInfo")
        membership_entry = case.get("_forestMembershipEntry")
        expected_digest = None
        if isinstance(membership_entry, dict):
            expected_digest = membership_entry.get("caseFeatureRowDigest")
        assertion = mr.validate_corrected_case_artifacts(
            case=case, fit_manifest=candidate.fit_manifest,
            artifact_manifest=artifact_manifest,
            evaluated_outcome_ids=evaluated_ids,
            fold=fold_spec,
            require_authoritative=bool(require_authoritative),
            require_case_input_provenance=require_case_input_provenance,
            allow_diagnostic_inputs=not bool(require_authoritative),
            scoring_weights=scoring_weights,
            expected_membership=membership_entry,
            expected_feature_row_digest=expected_digest,
            expected_scoring_version=fit_scope.get("scoringVersion"),
            expected_league=fit_scope.get("league"),
            expected_season=fit_scope.get("season"),
            evidence_kind=(
                fit_scope.get("evidenceKind") or evidence_kind),
            bind_feature_sources=True,
            require_case_canonical_eligibility=bool(
                require_canonical_eligibility),
            context=f"forest OOF {candidate.candidateId} case {case.get('caseId')}")
        validated.append(assertion)
    return {
        "caseCount": len(validated),
        "allValid": True,
        "maxFitEvidenceAvailabilityStrictlyBeforeOrigin": True,
        "cases": validated,
        "casesSha256": _canonical_sha256(validated),
    }


# ---------------------------------------------------------------------------
# C21b: cutoff-bound label resolution (frozen revision store / C09-C10a hook)
def _normalize_completion_result(raw, *, as_of):
    if not isinstance(raw, dict):
        return {
            "checked": False, "supplied": raw is not None,
            "reason": "completion_check_returned_non_mapping",
            "blocksScoring": True, "eligibleForGrading": False,
            "blockKind": "unavailable", "completionState": "unavailable",
            "asOf": as_of,
        }
    keys = (
        "checked", "present", "verifiedFinal", "blocksScoring",
        "eligibleForGrading", "blockKind", "completionState", "reason",
        "legacy", "legacyAbsent", "legacyCoverage", "finalKnownFrom",
        "knownAtCutoff", "futureKnown", "finalSource", "finalRevision",
        "coverageStatus", "playerCoverage", "stateRevision",
        "availabilityFrom", "failedRefetchFallback", "surfaceRevision",
        "coverageRevision",
    )
    result = {key: copy.deepcopy(raw[key]) for key in keys if key in raw}
    result.setdefault("checked", True)
    result.setdefault("asOf", as_of)
    return result


def _completion_blocks(completion):
    if not isinstance(completion, dict):
        return False
    if completion.get("blocksScoring") is True:
        return True
    if completion.get("eligibleForGrading") is False:
        return True
    if str(completion.get("blockKind") or "").casefold() in (
            "pending", "unavailable"):
        return True
    state = str(completion.get("completionState") or "").casefold()
    if state.startswith(("pending", "stale", "incomplete", "failed",
                         "not_final", "unverified", "unavailable")):
        return True
    return False


def _outcome_recorded_revision_time(outcome):
    if not isinstance(outcome, dict):
        return None
    for key in ("revisionKnownFrom", "revisionAvailableAt"):
        raw = outcome.get(key)
        if raw not in (None, ""):
            try:
                return replay.canonical_timestamp(raw, label=key)
            except (TypeError, ValueError):
                return None
    prov = outcome.get("revisionProvenance")
    if isinstance(prov, dict):
        for key in ("availableAt", "knownFrom", "revisionKnownFrom"):
            raw = prov.get(key)
            if raw not in (None, ""):
                try:
                    return replay.canonical_timestamp(raw, label=key)
                except (TypeError, ValueError):
                    return None
    return None


def _score_label_outcome(outcome, scoring_weights, completion):
    """Classify a resolved outcome through shared A17b scorer semantics."""
    classification = grading_ev.ml_outcome_classification(
        outcome, scoring_weights)
    result_state = classification.get("resultState")
    grade = classification.get("grade") or {}
    scoring = classification.get("scoring") or {}
    evidence = grading_ev.evidence_summary(classification)
    base = {
        "resultState": result_state,
        "gradeAvailability": grade.get("availability"),
        "gradeStatus": grade.get("status"),
        "scoringEvidenceStatus": scoring.get("status"),
        "scoringEvidenceReason": scoring.get("reason"),
        "authoritativeFpts": scoring.get("authoritativeFpts"),
        "provisionalFpts": scoring.get("provisionalFpts"),
        "computedFpts": scoring.get("computedFpts"),
        "reasons": list(classification.get("reasons") or []),
        "verifiedPlayed": bool((classification.get("appearance") or {}).get(
            "verifiedPlayed")),
        "verifiedDnp": bool((classification.get("appearance") or {}).get(
            "verifiedDnp")),
        "disciplineRequired": bool(scoring.get("disciplineRequired")),
        "disciplineVerified": scoring.get("disciplineVerified"),
        "evidenceFingerprint": classification.get("evidenceFingerprint"),
        "evidenceSummary": evidence,
    }
    if completion is not None and _completion_blocks(completion):
        state = str(completion.get("completionState")
                    or completion.get("blockKind") or "pending").casefold()
        status = "pending" if (
            str(completion.get("blockKind")).casefold() == "pending"
            or state.startswith("pending")) else "unavailable"
        return {
            "labelStatus": status,
            "labelEligibility": (
                f"pending_{completion.get('reason') or 'completion_blocked'}"
                if status == "pending" else
                f"unavailable_{completion.get('reason') or 'completion_blocked'}"),
            "eligibilityReason": (
                "completion_blocked:"
                f"{completion.get('reason') or completion.get('completionState')}"),
            "labelValue": None,
            "labelAuthoritative": False,
            "labelDiagnosticOnly": True,
            "classification": base,
            "completionCheck": completion,
        }
    if grading_ev.is_authoritative_played(classification):
        actual = scoring.get("authoritativeFpts")
        if actual is None:
            try:
                actual = mf.score_outcome(outcome, scoring_weights)
            except Exception:
                actual = None
        try:
            actual_value = float(actual)
        except (TypeError, ValueError):
            actual_value = None
        if actual_value is not None and math.isfinite(actual_value):
            return {
                "labelStatus": "authoritative",
                "labelEligibility": "authoritative",
                "eligibilityReason": None,
                "labelValue": actual_value,
                "labelAuthoritative": True,
                "labelDiagnosticOnly": False,
                "classification": base,
                "completionCheck": completion,
            }
        return {
            "labelStatus": "unavailable",
            "labelEligibility": "unavailable_label_value",
            "eligibilityReason": "authoritative_label_value_unavailable",
            "labelValue": None,
            "labelAuthoritative": False,
            "labelDiagnosticOnly": True,
            "classification": base,
            "completionCheck": completion,
        }
    if grading_ev.is_provisional_played(classification):
        return {
            "labelStatus": "provisional",
            "labelEligibility": "provisional_diagnostic",
            "eligibilityReason": "provisional_unverified_scoring_evidence",
            "labelValue": None,
            "labelAuthoritative": False,
            "labelDiagnosticOnly": True,
            "classification": base,
            "completionCheck": completion,
        }
    if result_state == "verified_dnp":
        return {
            "labelStatus": "excluded_nonappearance",
            "labelEligibility": "excluded_nonappearance",
            "eligibilityReason": "verified_dnp_nonappearance",
            "labelValue": None,
            "labelAuthoritative": False,
            "labelDiagnosticOnly": True,
            "classification": base,
            "completionCheck": completion,
        }
    if result_state == "missing_final":
        return {
            "labelStatus": "pending",
            "labelEligibility": "pending_missing_final",
            "eligibilityReason": "missing_final",
            "labelValue": None,
            "labelAuthoritative": False,
            "labelDiagnosticOnly": True,
            "classification": base,
            "completionCheck": completion,
        }
    if result_state == "unknown_incomplete":
        return {
            "labelStatus": "pending",
            "labelEligibility": "pending_unknown_incomplete",
            "eligibilityReason": "unknown_incomplete_label_evidence",
            "labelValue": None,
            "labelAuthoritative": False,
            "labelDiagnosticOnly": True,
            "classification": base,
            "completionCheck": completion,
        }
    if result_state == "corrupt_contradictory":
        return {
            "labelStatus": "unavailable",
            "labelEligibility": "unavailable_corrupt",
            "eligibilityReason": "corrupt_contradictory_label_evidence",
            "labelValue": None,
            "labelAuthoritative": False,
            "labelDiagnosticOnly": True,
            "classification": base,
            "completionCheck": completion,
        }
    return {
        "labelStatus": "unavailable",
        "labelEligibility": "unavailable_scoring_evidence",
        "eligibilityReason": (
            f"unavailable_label_or_scoring_evidence:"
            f"{scoring.get('reason') or result_state or 'unknown'}"),
        "labelValue": None,
        "labelAuthoritative": False,
        "labelDiagnosticOnly": True,
        "classification": base,
        "completionCheck": completion,
    }


def _normalize_injected_label_response(raw, *, row, cutoff, scoring_weights):
    if not isinstance(raw, dict):
        raw = {}
    status = str(raw.get("labelStatus") or raw.get("status") or "unavailable")
    eligibility = str(raw.get("labelEligibility") or (
        "authoritative" if status == "authoritative" else status))
    value = raw.get("labelValue")
    if value is None and status == "authoritative":
        value = raw.get("authoritativeFpts")
    try:
        value = float(value) if value is not None else None
    except (TypeError, ValueError):
        value = None
    if value is not None and not math.isfinite(value):
        value = None
    eligible = bool(raw.get("eligibleForTuning", status == "authoritative"))
    if status == "authoritative" and value is None:
        eligible = False
    reason = raw.get("eligibilityReason")
    if not eligible and reason is None:
        reason = raw.get("reason") or f"label_status_{status}"
    available_raw = (raw.get("labelAvailableAt") or raw.get("availableAt")
                     or raw.get("knownFrom"))
    availability_missing_or_malformed = False
    available = available_raw
    if available not in (None, ""):
        try:
            available = replay.canonical_timestamp(available, label="labelAvailableAt")
        except (TypeError, ValueError):
            available = None
            availability_missing_or_malformed = True
    else:
        availability_missing_or_malformed = True
    revision_id = raw.get("labelRevisionId") or raw.get("revisionId")
    revision_hash = (raw.get("labelRevisionHash")
                     or raw.get("revisionHash")
                     or raw.get("bodySha256"))
    revision_identity_missing = bool(
        revision_id in (None, "") or revision_hash in (None, ""))
    raw_label_authoritative = bool(raw.get("labelAuthoritative",
                                           raw.get("authoritative", False)))
    return {
        "caseId": str(row.get("caseId")),
        "outcomeId": str(row.get("outcomeId")),
        "caseOrigin": row.get("origin"),
        "targetDate": str(row.get("targetDate", ""))[:10],
        "gameId": str(row.get("gameId", "")),
        "playerId": str(row.get("playerId", "")),
        "fitInformationCutoff": cutoff["value"],
        "fitInformationCutoffBoundary": cutoff["boundary"],
        "fitInformationCutoffSemantics": cutoff["semantics"],
        "labelStatus": status,
        "labelEligibility": eligibility,
        "eligibilityReason": reason,
        "eligibleForTuning": eligible,
        "labelValue": value if eligible else None,
        "labelRevisionId": str(revision_id) if revision_id not in (None, "") else None,
        "labelRevisionHash": (
            str(revision_hash) if revision_hash not in (None, "") else None),
        "labelRevisionSource": raw.get("labelRevisionSource") or raw.get("source"),
        "labelAvailableAt": available,
        "labelKnownFrom": available,
        "labelKnownUntil": raw.get("labelKnownUntil") or raw.get("knownUntil"),
        "labelAuthoritative": False,
        "labelResolverClaimsAuthoritative": raw_label_authoritative,
        "labelAvailabilityMissingOrMalformed":
            bool(availability_missing_or_malformed),
        "labelRevisionIdentityMissing": bool(revision_identity_missing),
        "labelDiagnosticOnly": bool(raw.get("labelDiagnosticOnly",
                                            raw.get("diagnosticOnly",
                                                    not eligible))),
        "labelSelectionBasis": raw.get("selectionBasis") or "injected_label_resolver",
        "labelResolutionStatus": raw.get("resolutionStatus") or "injected",
        "labelRevisionCandidates": int(raw.get("candidateRevisionCount") or 0),
        "labelEligibleRevisionIds": list(raw.get("eligibleRevisionIds") or []),
        "labelFutureRevisionIds": list(raw.get("excludedFutureRevisionIds") or []),
        "labelSupersededRevisionIds": list(
            raw.get("excludedSupersededRevisionIds") or []),
        "labelNonAuthoritativeRevisionIds": list(
            raw.get("excludedNonAuthoritativeRevisionIds") or []),
        "laterCorrectionExcluded": bool(raw.get("laterCorrectionExcluded")),
        "preservesEarlierRevision": bool(
            raw.get("preservesEarlierRevision")
            or (available is not None and bool(raw.get("laterCorrectionExcluded")))),
        "completionCheck": copy.deepcopy(raw.get("completionCheck")) or {
            "checked": False, "reason": "completion_check_not_reported",
            "asOf": cutoff["value"]},
        "classification": copy.deepcopy(raw.get("classification")) or {},
        "evidenceBasis": "injected_label_resolver",
        "labelAuthorityBasis": "injected_label_resolver_unverified",
        "authorityBlockerCodes": [],
        "scoringWeightsSha256": _canonical_sha256(scoring_weights),
    }


def forest_label_resolution_evidence_sha(resolution):
    """Canonical digest of a complete forest label-resolution ledger."""
    if not isinstance(resolution, dict):
        return None
    payload = {
        "version": FOREST_TUNING_LABEL_VERSION,
        "verificationVersion": FOREST_TUNING_VERIFICATION_VERSION,
        "cutoff": copy.deepcopy(resolution.get("cutoff")),
        "scoringVersion": mr.PRIMARY_SCORING_VERSION,
        "scoringWeightsSha256": resolution.get("scoringWeightsSha256"),
        "evidenceMode": resolution.get("evidenceMode"),
        "labelsByCase": {
            case_id: {
                key: record.get(key) for key in (
                    "caseId", "outcomeId", "caseOrigin", "targetDate",
                    "gameId", "playerId", "fitInformationCutoff",
                    "fitInformationCutoffBoundary", "labelStatus",
                    "labelEligibility", "eligibilityReason",
                    "eligibleForTuning", "labelValue", "labelRevisionId",
                    "labelRevisionHash", "labelRevisionSource",
                    "labelAvailableAt", "labelKnownFrom", "labelKnownUntil",
                    "labelSelectionBasis", "labelResolutionStatus",
                    "laterCorrectionExcluded", "preservesEarlierRevision",
                    "labelFutureRevisionIds", "labelSupersededRevisionIds",
                    "labelNonAuthoritativeRevisionIds", "evidenceBasis",
                    "evidenceKind", "authoritativeEligible",
                    "labelAuthoritative", "labelAuthorityBasis",
                    "labelVerification", "labelVerificationBindingSha256",
                    "authorityBlockerCodes",
                    "labelAvailabilityMissingOrMalformed",
                    "labelRevisionIdentityMissing",
                )
            }
            for case_id, record in sorted(
                (resolution.get("labelsByCase") or {}).items())
        },
    }
    return _canonical_sha256(payload)


def resolve_forest_tuning_labels_for_cases(
        rows_or_cases, *, cutoff, revision_store=None, outcomes=None,
        scoring_weights=None, require_authoritative=False,
        evidence_disposition=None, target_validation_origin=None,
        label_resolver=None, completion_check=None,
        allow_unbound_outcome_diagnostic=False,
        label_verifier=None, source_verifier=None):
    """Resolve earlier tuning labels as-of the selecting block cutoff.

    Production/corrected paths resolve each outcome through a frozen
    ``OutcomeRevisionStore`` (or an injected shared C09/C10a adapter) and
    retain only explicitly recorded authoritative revision evidence.  A late
    correction after the cutoff is excluded, selecting the retained earlier
    revision when available or marking the label future/unavailable otherwise.

    D18: an injected label resolver's ``labelAuthoritative``/``eligible``
    booleans are not independent proof.  Authoritative labels from an
    injected resolver additionally require an independently resolving
    ``label_verifier`` (or shared ``source_verifier``) callable; the frozen
    revision store remains an independently resolving source.  Diagnostic
    grading still uses timed injected labels without authority.
    """
    scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    active_label_verifier = (
        label_verifier if callable(label_verifier)
        else (source_verifier if callable(source_verifier) else None))
    ignored_boolean_assertions = []
    if source_verifier is not None and not callable(source_verifier):
        ignored_boolean_assertions.append("source_verifier")
    if label_verifier is not None and not callable(label_verifier):
        ignored_boolean_assertions.append("label_verifier")
    if isinstance(cutoff, dict) and "boundary" in cutoff and "value" in cutoff:
        cutoff_info = copy.deepcopy(cutoff)
    else:
        cutoff_info = replay.resolve_cutoff(cutoff, label="forest tuning cutoff")
    origin_iso = (cutoff_info.get("earliestEvaluatedOrigin")
                  or (replay.canonical_origin(
                      target_validation_origin,
                      context="forest tuning label validation origin")
                      if target_validation_origin not in (None, "") else None))
    if origin_iso is not None:
        if replay.parse_timestamp(cutoff_info["boundary"]) >= \
                replay.parse_timestamp(origin_iso):
            raise ValueError(
                "forest tuning label cutoff boundary is not strictly before "
                f"earliest evaluated origin: cutoff={cutoff_info['value']} "
                f"origin={origin_iso}")
        cutoff_info["earliestEvaluatedOrigin"] = origin_iso
        cutoff_info["cutoffStrictlyBeforeEarliestEvaluatedOrigin"] = True
        cutoff_info.setdefault("latestAllowedInputAvailability",
                               cutoff_info["boundary"])
    disposition = (evidence_disposition if isinstance(evidence_disposition, dict)
                   else forest_evidence_disposition(
                       None, outcomes, evidence_kind="unspecified"))
    if not disposition.get("authoritativeEligible"):
        evidence_authoritative = False
    else:
        evidence_authoritative = True
    store = revision_store
    if store is not None and not hasattr(store, "resolve_as_of"):
        try:
            store = mf.OutcomeRevisionStore(store)
        except Exception:
            store = None
    if store is not None:
        evidence_mode = ("injected_label_resolver_and_frozen_revision_store"
                         if label_resolver is not None else
                         "frozen_revision_store_as_of_cutoff")
    elif label_resolver is not None:
        evidence_mode = "injected_label_resolver"
    else:
        evidence_mode = "frozen_revision_store_unavailable"
    allowed_dt = replay.parse_timestamp(
        cutoff_info.get("latestAllowedInputAvailability")
        or cutoff_info["boundary"])
    labels_by_case = {}
    seen = set()
    status_counts = Counter()
    eligibility_counts = Counter()
    reason_counts = Counter()
    authority_blocker_counts = Counter()
    invalid_label_reason_counts = Counter()
    for row in rows_or_cases:
        case_id = str(row.get("caseId"))
        if case_id in seen:
            continue
        seen.add(case_id)
        outcome_id = str(row.get("outcomeId"))
        target_date = str(row.get("targetDate", ""))[:10]
        game_id = str(row.get("gameId", ""))
        player_id = str(row.get("playerId", ""))
        base = {
            "caseId": case_id,
            "outcomeId": outcome_id,
            "caseOrigin": row.get("origin"),
            "targetDate": target_date,
            "gameId": game_id,
            "playerId": player_id,
            "fitInformationCutoff": cutoff_info["value"],
            "fitInformationCutoffBoundary": cutoff_info["boundary"],
            "fitInformationCutoffSemantics": cutoff_info["semantics"],
            "fitInformationCutoffDateOnly": bool(cutoff_info.get("dateOnly")),
            "fitInformationCutoffLatestIncludedDate": cutoff_info.get(
                "latestIncludedDate"),
            "scoringWeightsSha256": _canonical_sha256(scoring_weights),
        }
        if label_resolver is not None:
            try:
                raw = label_resolver(
                    dict(row), cutoff_info, revision_store=store,
                    scoring_weights=scoring_weights)
                record = _normalize_injected_label_response(
                    raw, row=row, cutoff=cutoff_info,
                    scoring_weights=scoring_weights)
            except Exception as error:
                record = {
                    **base,
                    "labelStatus": "unavailable",
                    "labelEligibility": "unavailable_label_resolver_error",
                    "eligibilityReason": (
                        f"label_resolver_error:{type(error).__name__}"),
                    "eligibleForTuning": False,
                    "labelValue": None,
                    "labelRevisionId": None,
                    "labelRevisionHash": None,
                    "labelRevisionSource": None,
                    "labelAvailableAt": None,
                    "labelKnownFrom": None,
                    "labelKnownUntil": None,
                    "labelAuthoritative": False,
                    "labelDiagnosticOnly": True,
                    "labelSelectionBasis": "injected_label_resolver_error",
                    "labelResolutionStatus": "resolver_error",
                    "labelRevisionCandidates": 0,
                    "labelEligibleRevisionIds": [],
                    "labelFutureRevisionIds": [],
                    "labelSupersededRevisionIds": [],
                    "labelNonAuthoritativeRevisionIds": [],
                    "laterCorrectionExcluded": False,
                    "preservesEarlierRevision": False,
                    "labelAvailabilityMissingOrMalformed": True,
                    "labelRevisionIdentityMissing": True,
                    "completionCheck": {
                        "checked": False, "reason": "label_resolver_error",
                        "asOf": cutoff_info["value"]},
                    "classification": {},
                    "evidenceBasis": "injected_label_resolver",
                    "labelAuthorityBasis": "injected_label_resolver_error",
                    "authorityBlockerCodes": ["label_revision_unverified"],
                }
            record["evidenceKind"] = disposition.get("evidenceKind")
            blockers = []
            if record.get("eligibleForTuning"):
                if record.get("labelAvailabilityMissingOrMalformed"):
                    blockers.append("label_availability_missing_or_malformed")
                if record.get("labelRevisionIdentityMissing"):
                    blockers.append("label_revision_identity_missing")
                binding = _label_revision_binding(
                    cutoff_info, scoring_weights, record)
                verification = _resolved_verification_or_recorded(
                    record, "labelVerification",
                    active_label_verifier if not blockers else None,
                    binding,
                    context=f"forest tuning label {case_id}")
                record["labelVerification"] = verification
                record["labelVerificationBindingSha256"] = (
                    verification.get("bindingSha256"))
                if (verification.get("verified") is True
                        and not blockers):
                    record["labelAuthorityBasis"] = (
                        "independent_label_verifier")
                    record["labelAuthoritative"] = True
                    record["authoritativeEligible"] = bool(
                        evidence_authoritative
                        and record.get("eligibleForTuning"))
                else:
                    if verification.get("verified") is not True:
                        blockers.append(
                            "label_revision_unverified"
                            if active_label_verifier is None else
                            "label_revision_verification_failed")
                    record["labelAuthoritative"] = False
                    record["authoritativeEligible"] = False
                    if require_authoritative:
                        record.update({
                            "eligibleForTuning": False,
                            "labelValue": None,
                            "labelStatus": "unavailable",
                            "labelEligibility": (
                                "unavailable_unverified_label_evidence"),
                            "eligibilityReason": blockers[0],
                            "labelDiagnosticOnly": True,
                        })
                    else:
                        record["labelDiagnosticOnly"] = True
            else:
                record["authoritativeEligible"] = False
                if record.get("labelStatus") not in ("unavailable",):
                    record["labelAuthoritative"] = False
            record["authorityBlockerCodes"] = sorted(set(
                list(record.get("authorityBlockerCodes") or [])
                + blockers))
            record["ignoredCallerBooleanAssertions"] = list(
                ignored_boolean_assertions)
            for code in record["authorityBlockerCodes"]:
                authority_blocker_counts[code] += 1
                invalid_label_reason_counts[code] += 1
            labels_by_case[case_id] = record
            status_counts[record["labelStatus"]] += 1
            eligibility_counts[record["labelEligibility"]] += 1
            if record.get("eligibilityReason"):
                reason_counts[record["eligibilityReason"]] += 1
            continue
        if store is None:
            # No frozen revision store: outcome-map labels are never
            # authoritative (C25); optionally allow explicitly timed
            # diagnostic labels for non-authoritative experiments only.
            outcome = (outcomes or {}).get(outcome_id)
            record = {
                **base,
                "eligibleForTuning": False,
                "labelValue": None,
                "labelRevisionId": None,
                "labelRevisionHash": None,
                "labelRevisionSource": None,
                "labelAvailableAt": None,
                "labelKnownFrom": None,
                "labelKnownUntil": None,
                "labelAuthoritative": False,
                "labelDiagnosticOnly": True,
                "labelRevisionCandidates": 0,
                "labelEligibleRevisionIds": [],
                "labelFutureRevisionIds": [],
                "labelSupersededRevisionIds": [],
                "labelNonAuthoritativeRevisionIds": [],
                "laterCorrectionExcluded": False,
                "preservesEarlierRevision": False,
                "completionCheck": {
                    "checked": False, "reason": "revision_store_unavailable",
                    "asOf": cutoff_info["value"]},
                "classification": {},
                "evidenceBasis": "no_revision_store",
                "labelSelectionBasis": "none",
                "labelResolutionStatus": "store_unavailable",
                "labelAuthorityBasis": "no_revision_store",
                "authorityBlockerCodes": ["label_revision_unverified"],
                "labelAvailabilityMissingOrMalformed": False,
                "labelRevisionIdentityMissing": True,
            }
            available_text = _outcome_recorded_revision_time(outcome)
            if available_text is not None:
                record["labelAvailableAt"] = available_text
                record["labelKnownFrom"] = available_text
            if (allow_unbound_outcome_diagnostic and outcome is not None
                    and not require_authoritative):
                if available_text is None:
                    record.update({
                        "labelStatus": "legacy_diagnostic",
                        "labelEligibility": "legacy_diagnostic",
                        "eligibilityReason": "missing_label_timestamp",
                    })
                elif replay.parse_timestamp(available_text) > allowed_dt:
                    record.update({
                        "labelStatus": "unavailable",
                        "labelEligibility": "future_after_fit_cutoff",
                        "eligibilityReason": "label_revision_not_known_at_cutoff",
                        "laterCorrectionExcluded": True,
                    })
                else:
                    completion = None
                    if completion_check is not None:
                        try:
                            completion = _normalize_completion_result(
                                completion_check(game_id, player_id,
                                                 cutoff_info["value"]),
                                as_of=cutoff_info["value"])
                        except Exception as error:
                            completion = {
                                "checked": False, "blocksScoring": True,
                                "eligibleForGrading": False,
                                "blockKind": "unavailable",
                                "reason": f"completion_check_error:{type(error).__name__}",
                                "asOf": cutoff_info["value"]}
                    scored = _score_label_outcome(
                        outcome, scoring_weights, completion)
                    record.update({
                        "labelStatus": (
                            "diagnostic_unbound_recorded_timestamp"
                            if scored["labelStatus"] == "authoritative"
                            else scored["labelStatus"]),
                        "labelEligibility": scored["labelEligibility"],
                        "eligibilityReason": scored.get("eligibilityReason"),
                        "eligibleForTuning": bool(
                            scored["labelStatus"] == "authoritative"
                            and scored.get("labelValue") is not None),
                        "labelValue": scored.get("labelValue"),
                        "labelAuthoritative": False,
                        "labelDiagnosticOnly": True,
                        "completionCheck": scored.get("completionCheck"),
                        "classification": scored.get("classification") or {},
                        "labelSelectionBasis": "unbound_outcome_recorded_timestamp",
                        "labelResolutionStatus": "resolved_unbound_diagnostic",
                    })
            else:
                record.update({
                    "labelStatus": "unavailable",
                    "labelEligibility": "frozen_revision_store_unavailable",
                    "eligibilityReason": (
                        "frozen_revision_store_unavailable_for_label_resolution"),
                })
            record["labelRevisionId"] = (
                str(outcome.get("revisionId"))
                if isinstance(outcome, dict) and outcome.get("revisionId")
                not in (None, "") else None)
            record["evidenceKind"] = disposition.get("evidenceKind")
            record["authoritativeEligible"] = False
            if available_text is None:
                record["labelAvailabilityMissingOrMalformed"] = True
            else:
                record["labelAvailabilityMissingOrMalformed"] = False
            for code in record.get("authorityBlockerCodes") or []:
                authority_blocker_counts[code] += 1
                invalid_label_reason_counts[code] += 1
            labels_by_case[case_id] = record
            status_counts[record["labelStatus"]] += 1
            eligibility_counts[record["labelEligibility"]] += 1
            if record.get("eligibilityReason"):
                reason_counts[record["eligibilityReason"]] += 1
            continue
        league = row.get("league")
        season = row.get("season")
        try:
            resolution = store.resolve_as_of(
                game_id, player_id, target_date, cutoff_info["value"],
                league=league, season=season, require_authoritative=False,
                include_diagnostic=True)
        except Exception as error:
            resolution = {
                "status": "resolution_error",
                "outcome": None,
                "selectedRevision": None,
                "selectionBasis": "none",
                "diagnosticOnly": True,
                "authoritative": False,
                "candidateCount": 0,
                "eligibleRevisionIds": [],
                "excludedFutureRevisionIds": [],
                "excludedSupersededRevisionIds": [],
                "excludedNonAuthoritativeRevisionIds": [],
                "laterCorrectionExcluded": False,
                "preservesEarlierRevision": False,
                "error": f"{type(error).__name__}",
            }
        selected = resolution.get("selectedRevision") or {}
        outcome = resolution.get("outcome")
        revision_id = (selected.get("revisionId")
                       or (outcome.get("revisionId") if isinstance(outcome, dict)
                           else None))
        revision_hash = selected.get("bodySha256")
        if revision_hash is None and isinstance(outcome, dict):
            rev_prov = outcome.get("revisionProvenance") or {}
            if isinstance(rev_prov, dict):
                revision_hash = rev_prov.get("bodySha256")
        available_at = (
            selected.get("availableAt") or selected.get("knownFrom")
            or (outcome.get("revisionAvailableAt")
                if isinstance(outcome, dict) else None))
        availability_missing_or_malformed = False
        normalized_available = None
        if available_at in (None, ""):
            availability_missing_or_malformed = True
        else:
            try:
                normalized_available = replay.canonical_timestamp(
                    available_at, label="label revision availableAt")
            except (TypeError, ValueError):
                availability_missing_or_malformed = True
        revision_identity_missing = bool(
            revision_id in (None, "") or revision_hash in (None, ""))
        record = {
            **base,
            "labelRevisionId": (
                str(revision_id) if revision_id not in (None, "") else None),
            "labelRevisionHash": (
                str(revision_hash) if revision_hash not in (None, "") else None),
            "labelRevisionSource": (
                selected.get("source")
                or (outcome.get("revisionSource")
                    if isinstance(outcome, dict) else None)),
            "labelAvailableAt": normalized_available or available_at,
            "labelKnownFrom": normalized_available or available_at,
            "labelKnownUntil": selected.get("knownUntil"),
            "labelRevisionCandidates": int(resolution.get("candidateCount") or 0),
            "labelEligibleRevisionIds": list(
                resolution.get("eligibleRevisionIds") or []),
            "labelFutureRevisionIds": list(
                resolution.get("excludedFutureRevisionIds") or []),
            "labelSupersededRevisionIds": list(
                resolution.get("excludedSupersededRevisionIds") or []),
            "labelNonAuthoritativeRevisionIds": list(
                resolution.get("excludedNonAuthoritativeRevisionIds") or []),
            "laterCorrectionExcluded": bool(
                resolution.get("laterCorrectionExcluded")),
            "preservesEarlierRevision": bool(
                resolution.get("preservesEarlierRevision")
                or (resolution.get("status") == "resolved"
                    and resolution.get("laterCorrectionExcluded")
                    and selected.get("authoritative"))),
            "labelSelectionBasis": resolution.get("selectionBasis"),
            "labelResolutionStatus": resolution.get("status"),
            "labelResolutionDiagnosticOnly": bool(
                resolution.get("diagnosticOnly")),
            "labelResolutionAuthoritative": bool(
                resolution.get("authoritative")),
            "labelRevisionError": resolution.get("error"),
            "evidenceBasis": "frozen_revision_store_as_of_cutoff",
            "revisionStoreDigest": (
                store.digest if hasattr(store, "digest") else None),
            "labelAvailabilityMissingOrMalformed":
                availability_missing_or_malformed,
            "labelRevisionIdentityMissing": revision_identity_missing,
            "labelAuthorityBasis": "frozen_revision_store_unresolved",
            "authorityBlockerCodes": [],
        }
        if resolution.get("status") != "resolved" or outcome is None:
            future_ids = record["labelFutureRevisionIds"]
            if not record["labelRevisionCandidates"]:
                eligibility = "unavailable_no_label_revision"
                reason = "no_label_revision_recorded_for_outcome"
            elif record["laterCorrectionExcluded"] and future_ids:
                eligibility = "future_after_fit_cutoff"
                reason = "label_revision_not_known_at_cutoff"
            else:
                eligibility = "unavailable_no_revision_known_at_cutoff"
                reason = "no_label_revision_known_at_cutoff"
            record.update({
                "labelStatus": "unavailable",
                "labelEligibility": eligibility,
                "eligibilityReason": reason,
                "eligibleForTuning": False,
                "labelValue": None,
                "labelAuthoritative": False,
                "labelDiagnosticOnly": True,
                "completionCheck": {
                    "checked": False, "reason": "label_revision_unavailable",
                    "asOf": cutoff_info["value"]},
                "classification": {},
                "evidenceKind": disposition.get("evidenceKind"),
                "authoritativeEligible": False,
                "authorityBlockerCodes": ["label_revision_unverified"],
            })
            authority_blocker_counts["label_revision_unverified"] += 1
            invalid_label_reason_counts["label_revision_unverified"] += 1
            labels_by_case[case_id] = record
            status_counts[record["labelStatus"]] += 1
            eligibility_counts[record["labelEligibility"]] += 1
            reason_counts[record["eligibilityReason"]] += 1
            continue
        completion = None
        if completion_check is not None:
            try:
                completion = _normalize_completion_result(
                    completion_check(game_id, player_id, cutoff_info["value"]),
                    as_of=cutoff_info["value"])
            except Exception as error:
                completion = {
                    "checked": False, "blocksScoring": True,
                    "eligibleForGrading": False, "blockKind": "unavailable",
                    "reason": f"completion_check_error:{type(error).__name__}",
                    "asOf": cutoff_info["value"]}
        else:
            completion = {
                "checked": False, "reason": "completion_check_not_supplied",
                "legacyAbsent": True, "blockKind": "none",
                "blocksScoring": False, "eligibleForGrading": None,
                "asOf": cutoff_info["value"],
            }
        scored = _score_label_outcome(outcome, scoring_weights, completion)
        revision_authoritative = bool(
            resolution.get("authoritative")
            and selected.get("evidenceQuality") == "recorded_observation"
            and not resolution.get("diagnosticOnly")
            and not availability_missing_or_malformed
            and not revision_identity_missing
            and normalized_available is not None
            and replay.parse_timestamp(normalized_available) <= allowed_dt)
        if scored["labelStatus"] == "authoritative" and revision_authoritative:
            label = {
                **record,
                **scored,
                "eligibleForTuning": True,
                "labelEligibility": "authoritative",
                "eligibilityReason": None,
                "labelStatus": "authoritative",
                "labelAuthoritative": True,
                "labelDiagnosticOnly": False,
            }
        elif scored["labelStatus"] == "authoritative":
            # Revision lacks recorded timestamp/authority: never authoritative.
            label = {
                **record,
                **scored,
                "labelStatus": "legacy_diagnostic",
                "labelEligibility": "legacy_diagnostic",
                "eligibilityReason": (
                    "non_authoritative_label_revision_missing_recorded_timestamp"
                    if not revision_authoritative else
                    scored.get("eligibilityReason")),
                "eligibleForTuning": False,
                "labelValue": None,
                "labelAuthoritative": False,
                "labelDiagnosticOnly": True,
                "completionCheck": completion,
            }
        else:
            label = {
                **record,
                **scored,
                "eligibleForTuning": False,
                "labelValue": None,
                "labelAuthoritative": False,
                "labelDiagnosticOnly": True,
                "completionCheck": completion,
            }
        if completion is not None and _completion_blocks(completion) and (
                scored["labelStatus"] == "authoritative"):
            label.update({
                "labelStatus": "pending"
                if str(completion.get("blockKind")).casefold() == "pending"
                or str(completion.get("completionState") or "").casefold().startswith(
                    "pending") else "unavailable",
                "labelEligibility": (
                    f"pending_{completion.get('reason') or 'completion_blocked'}"
                    if str(completion.get("blockKind")).casefold() == "pending"
                    or str(completion.get("completionState") or "").casefold().startswith(
                        "pending") else
                    f"unavailable_{completion.get('reason') or 'completion_blocked'}"),
                "eligibilityReason": (
                    "completion_blocked:"
                    f"{completion.get('reason') or completion.get('completionState')}"),
                "eligibleForTuning": False,
                "labelValue": None,
            })
        label_blockers = []
        if label.get("labelStatus") == "authoritative" and revision_authoritative:
            label["labelAuthorityBasis"] = "frozen_revision_store"
            binding = _label_revision_binding(
                cutoff_info, scoring_weights, label)
            label["labelVerification"] = {
                "verificationVersion": FOREST_TUNING_VERIFICATION_VERSION,
                "bindingVersion": FOREST_EVIDENCE_BINDING_VERSION,
                "bindingSha256": _canonical_sha256(binding),
                "verified": True,
                "verifier": "frozen_outcome_revision_store",
                "sourceId": (
                    f"{label.get('labelRevisionId')}:"
                    f"{label.get('labelRevisionHash')}"),
                "sourceType": "frozen_revision_store",
                "errors": [],
                "reason": None,
                "independentVerifierCallable": None,
                "basis": "frozen_revision_store_as_of_cutoff",
                "independentSourceResolved": True,
            }
            label["labelVerificationBindingSha256"] = label[
                "labelVerification"]["bindingSha256"]
        else:
            label["labelAuthorityBasis"] = (
                "frozen_revision_store_non_authoritative")
            if availability_missing_or_malformed:
                label_blockers.append(
                    "label_availability_missing_or_malformed")
            if revision_identity_missing:
                label_blockers.append("label_revision_identity_missing")
            if scored["labelStatus"] == "authoritative" and not \
                    revision_authoritative:
                label_blockers.append("label_revision_not_authoritative")
            if scored["labelStatus"] == "authoritative":
                # Only an independently authoritative revision may qualify.
                if availability_missing_or_malformed or \
                        revision_identity_missing:
                    label["eligibleForTuning"] = False
                    label["labelValue"] = None
        label["evidenceKind"] = disposition.get("evidenceKind")
        label["authoritativeEligible"] = bool(
            label.get("eligibleForTuning") and evidence_authoritative
            and label.get("labelAuthoritative")
            and (label.get("labelVerification") or {}).get("verified") is True)
        label["completionCheckSupplied"] = completion_check is not None
        label["authorityBlockerCodes"] = sorted(set(
            list(label.get("authorityBlockerCodes") or []) + label_blockers))
        for code in label["authorityBlockerCodes"]:
            authority_blocker_counts[code] += 1
            invalid_label_reason_counts[code] += 1
        labels_by_case[case_id] = label
        status_counts[label["labelStatus"]] += 1
        eligibility_counts[label["labelEligibility"]] += 1
        if label.get("eligibilityReason"):
            reason_counts[label["eligibilityReason"]] += 1
    selected_records = [record for record in labels_by_case.values()
                        if record.get("eligibleForTuning")]
    eligible_available = [
        record["labelAvailableAt"] for record in selected_records
        if record.get("labelAvailableAt") not in (None, "")]
    resolved_available = [
        record["labelAvailableAt"] for record in labels_by_case.values()
        if record.get("labelAvailableAt") not in (None, "")]
    max_label_available = (
        max(eligible_available, key=lambda value: replay.parse_timestamp(value))
        if eligible_available else None)
    max_resolved_available = (
        max(resolved_available, key=lambda value: replay.parse_timestamp(value))
        if resolved_available else None)
    if max_label_available is not None and replay.parse_timestamp(
            max_label_available) > allowed_dt:
        raise ValueError(
            "resolved forest tuning label availability exceeds cutoff: "
            f"max={max_label_available} cutoff={cutoff_info['value']}")
    hashes = sorted({record["labelRevisionHash"] for record in selected_records
                     if record.get("labelRevisionHash")})
    revision_ids = sorted({record["labelRevisionId"] for record in selected_records
                           if record.get("labelRevisionId")})
    evidence_sha = forest_label_resolution_evidence_sha({
        "cutoff": cutoff_info,
        "scoringWeightsSha256": _canonical_sha256(scoring_weights),
        "evidenceMode": evidence_mode,
        "labelsByCase": labels_by_case,
    })
    all_authoritative = bool(
        selected_records
        and all(record.get("authoritativeEligible") is True
                and record.get("labelAuthoritative") is True
                and (record.get("labelVerification") or {}).get("verified") is True
                for record in selected_records))
    return {
        "version": FOREST_TUNING_LABEL_VERSION,
        "verificationVersion": FOREST_TUNING_VERIFICATION_VERSION,
        "cutoff": copy.deepcopy(cutoff_info),
        "evidenceMode": evidence_mode,
        "evidenceDisposition": _compact_evidence_disposition(disposition),
        "scoringVersion": mr.PRIMARY_SCORING_VERSION,
        "scoringWeightsSha256": _canonical_sha256(scoring_weights),
        "revisionStoreDigest": (store.digest if hasattr(store, "digest") else None),
        "labelVerifierSupplied": active_label_verifier is not None,
        "ignoredCallerBooleanAssertions": list(ignored_boolean_assertions),
        "labelsByCase": labels_by_case,
        "selectedCaseIds": sorted(record["caseId"] for record in selected_records),
        "selectedOutcomeIds": sorted(
            {record["outcomeId"] for record in selected_records}),
        "revisionIds": revision_ids,
        "revisionHashes": hashes,
        "maxLabelAvailability": max_label_available,
        "maxResolvedLabelAvailability": max_resolved_available,
        "maxLabelAvailabilitySource": (
            "max_selected_eligible_label_revision_available_at"
            if max_label_available is not None else None),
        "maxLabelAvailabilityEvidenceQuality": (
            "recorded_observation" if max_label_available is not None else None),
        "labelEvidenceSha256": evidence_sha,
        "authorityBlockers": sorted(authority_blocker_counts),
        "invalidLabelReasons": dict(sorted(invalid_label_reason_counts.items())),
        "allSelectedLabelsAuthoritative": all_authoritative,
        "counts": {
            "labelStatusCounts": dict(sorted(status_counts.items())),
            "labelEligibilityCounts": dict(sorted(eligibility_counts.items())),
            "eligibilityReasonCounts": dict(sorted(reason_counts.items())),
            "authorityBlockerCounts": dict(sorted(authority_blocker_counts.items())),
            "invalidLabelReasonCounts": dict(sorted(
                invalid_label_reason_counts.items())),
            "selectedCaseCount": len(selected_records),
            "selectedOutcomeCount": len(
                {record["outcomeId"] for record in selected_records}),
        },
        "revisionResolutionCounts": {
            status: sum(1 for record in labels_by_case.values()
                        if record.get("labelResolutionStatus") == status)
            for status in sorted({
                str(record.get("labelResolutionStatus"))
                for record in labels_by_case.values()})
        },
    }


# ---------------------------------------------------------------------------
# Earlier-fold tuning with per-validation-fold frozen selection
def _tuning_grid_configs(grid, base_config):
    base = _resolve_config(base_config)
    configs = []
    for depth, leaf in grid:
        config = dict(base)
        config["maxDepth"] = int(depth)
        config["minSamplesLeaf"] = int(leaf)
        configs.append(config)
    return configs


def _fit_manifest_training_ids(fit_manifest):
    ids = set()
    if isinstance(fit_manifest, dict):
        raw = fit_manifest.get("trainingOutcomeIds")
        if isinstance(raw, list):
            ids.update(str(item) for item in raw if item not in (None, ""))
        membership = fit_manifest.get("trainingCaseMembership")
        if isinstance(membership, dict):
            entries = membership.get("outcomeIds")
            if isinstance(entries, list):
                ids.update(str(item) for item in entries
                           if item not in (None, ""))
    return sorted(ids)


def _fit_manifest_training_case_ids(fit_manifest):
    ids = []
    if isinstance(fit_manifest, dict):
        membership = fit_manifest.get("trainingCaseMembership")
        if isinstance(membership, dict):
            entries = membership.get("caseIds")
            if isinstance(entries, list):
                ids = [str(item) for item in entries
                       if item not in (None, "")]
    return sorted(ids)


def _parse_fit_max_input(value):
    """Normalize fit maxInputAvailability like replay.validate_fit_manifest."""
    if value in (None, ""):
        return None, "missing"
    raw = str(value)
    try:
        if _is_date_only_cutoff_value(raw):
            return replay.resolve_cutoff(
                raw, label="fit maxInputAvailability")[
                    "latestAllowedInputAvailability"], "date_only"
        return replay.canonical_timestamp(
            raw, label="fit maxInputAvailability"), "timestamp"
    except Exception:
        return None, "malformed"


def _is_date_only_cutoff_value(value):
    text = str(value or "").strip()
    if len(text) != 10:
        return False
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return True


def _fit_evidence_binding(*, meta=None, fit_manifest=None, fold=None,
                          block_id=None, config_key=None):
    meta = meta if isinstance(meta, dict) else {}
    if fit_manifest is None and isinstance(meta.get("fitManifest"), dict):
        fit_manifest = meta.get("fitManifest")
    fit_manifest = fit_manifest if isinstance(fit_manifest, dict) else None
    training_ids = _fit_manifest_training_ids(fit_manifest)
    fit_sha = (_canonical_sha256(fit_manifest)
               if fit_manifest is not None else None)
    return {
        "bindingVersion": FOREST_EVIDENCE_BINDING_VERSION,
        "evidenceType": "producing_fit",
        "fold": int(fold if fold is not None else meta.get("fold", 0) or 0),
        "blockId": (block_id if block_id is not None
                    else meta.get("blockId")),
        "configKey": list(config_key if config_key is not None
                          else meta.get("configKey") or []),
        "fitId": meta.get("fitId"),
        "fitManifestSha256": fit_sha,
        "fitManifestRecordedSha256": meta.get("fitManifestSha256"),
        "fitManifest": copy.deepcopy(fit_manifest),
        "fitManifestAuthoritative": bool(
            fit_manifest.get("authoritative")
            if isinstance(fit_manifest, dict) else False),
        "trainingOutcomeIds": training_ids,
        "trainingOutcomeIdsSha256": _canonical_sha256(training_ids),
        "trainingCaseIds": _fit_manifest_training_case_ids(fit_manifest),
        "fitInformationCutoff": (
            fit_manifest.get("fitInformationCutoff")
            if isinstance(fit_manifest, dict) else meta.get("trainingCutoff")),
        "maxInputAvailability": (
            fit_manifest.get("maxInputAvailability")
            if isinstance(fit_manifest, dict)
            else meta.get("fitMaxInputAvailability")),
        "executionTimestamp": (
            fit_manifest.get("executionTimestamp")
            if isinstance(fit_manifest, dict)
            else meta.get("fitExecutionTimestamp")),
        "modelVersion": (
            fit_manifest.get("modelVersion")
            if isinstance(fit_manifest, dict) else None),
        "trainingCutoff": meta.get("trainingCutoff"),
        "featureVersion": meta.get("featureVersion"),
        "scoringVersion": meta.get("scoringVersion"),
        "scoringWeightsSha256": meta.get("scoringWeightsSha256"),
    }


def _prediction_distribution_binding(meta, rows=None):
    del rows
    payload = {
        "bindingVersion": FOREST_EVIDENCE_BINDING_VERSION,
        "evidenceType": "cached_prediction_distribution",
        "predictionContractVersion": meta.get("predictionContractVersion"),
        "predictionEvidenceVersion": meta.get("predictionEvidenceVersion"),
        "predictionArtifactId": meta.get("predictionArtifactId"),
        "predictionDigest": meta.get("predictionDigest"),
        "config": copy.deepcopy(meta.get("config") or {}),
        "configKey": list(meta.get("configKey") or []),
        "fold": int(meta.get("fold", 0) or 0),
        "blockId": meta.get("blockId"),
        "fitId": meta.get("fitId"),
        "fitManifestSha256": meta.get("fitManifestSha256"),
        "fitMaxInputAvailability": meta.get("fitMaxInputAvailability"),
        "featureVersion": meta.get("featureVersion"),
        "scoringVersion": meta.get("scoringVersion"),
        "scoringWeightsSha256": meta.get("scoringWeightsSha256"),
        "drawCount": int(meta.get("drawCount", 0) or 0),
        "caseCount": meta.get("caseCount"),
        "caseIdsSha256": meta.get("caseIdsSha256"),
        "outcomeIdsSha256": meta.get("outcomeIdsSha256"),
        "scoreDrawsDigest": meta.get("scoreDrawsDigest"),
    }
    return payload


def _label_revision_binding(cutoff_info, scoring_weights, record):
    cutoff = copy.deepcopy(cutoff_info) if isinstance(cutoff_info, dict) \
        else {}
    compact_cutoff = {
        key: cutoff.get(key) for key in (
            "value", "boundary", "semantics", "dateOnly",
            "latestIncludedDate", "latestAllowedInputAvailability",
            "earliestEvaluatedOrigin")
        if key in cutoff
    }
    return {
        "bindingVersion": FOREST_EVIDENCE_BINDING_VERSION,
        "evidenceType": "tuning_label_revision",
        "cutoff": compact_cutoff,
        "scoringVersion": mr.PRIMARY_SCORING_VERSION,
        "scoringWeightsSha256": _canonical_sha256(scoring_weights),
        "caseId": record.get("caseId"),
        "outcomeId": record.get("outcomeId"),
        "caseOrigin": record.get("caseOrigin"),
        "targetDate": record.get("targetDate"),
        "gameId": record.get("gameId"),
        "playerId": record.get("playerId"),
        "labelStatus": record.get("labelStatus"),
        "labelEligibility": record.get("labelEligibility"),
        "labelValue": record.get("labelValue"),
        "labelRevisionId": record.get("labelRevisionId"),
        "labelRevisionHash": record.get("labelRevisionHash"),
        "labelRevisionSource": record.get("labelRevisionSource"),
        "labelAvailableAt": record.get("labelAvailableAt"),
        "labelKnownFrom": record.get("labelKnownFrom"),
        "labelKnownUntil": record.get("labelKnownUntil"),
        "evidenceKind": record.get("evidenceKind"),
        "labelResolutionStatus": record.get("labelResolutionStatus"),
        "labelSelectionBasis": record.get("labelSelectionBasis"),
    }


def _prediction_digest_payload(meta, rows):
    case_entries = []
    for row in sorted(rows, key=lambda item: str(item.get("caseId"))):
        case_entries.append({
            "caseId": str(row.get("caseId")),
            "outcomeId": str(row.get("outcomeId")),
            "origin": row.get("origin"),
            "targetDate": str(row.get("targetDate", ""))[:10],
            "gameId": str(row.get("gameId", "")),
            "playerId": str(row.get("playerId", "")),
            "caseWeight": float(row.get("caseWeight", 1.0)),
            "seed": int(row.get("seed", 0)),
            "featureDigest": row.get("featureDigest"),
            "status": row.get("status"),
            "captureStatus": row.get("captureStatus"),
            "overrideApplied": bool(row.get("overrideApplied")),
            "usableForScoring": bool(row.get("usableForScoring")),
            "scoreDrawsDigest": row.get("scoreDrawsDigest"),
        })
    payload = {
        "predictionContractVersion": FOREST_TUNING_PREDICTION_VERSION,
        "config": dict(meta.get("config") or {}),
        "configKey": list(meta.get("configKey") or []),
        "fold": int(meta.get("fold", 0)),
        "blockId": meta.get("blockId"),
        "fitId": meta.get("fitId"),
        "fitManifestSha256": meta.get("fitManifestSha256"),
        "trainingCutoff": meta.get("trainingCutoff"),
        "featureVersion": meta.get("featureVersion"),
        "scoringVersion": meta.get("scoringVersion"),
        "scoringWeightsSha256": meta.get("scoringWeightsSha256"),
        "drawCount": int(meta.get("drawCount", 0)),
        "cases": case_entries,
    }
    if meta.get("predictionEvidenceVersion") == (
            FOREST_PREDICTION_FIT_EVIDENCE_VERSION):
        payload.update({
            "predictionEvidenceVersion": FOREST_PREDICTION_FIT_EVIDENCE_VERSION,
            "fitManifestAuthoritative": meta.get("fitManifestAuthoritative"),
            "fitInformationCutoff": meta.get("fitInformationCutoff"),
            "fitMaxInputAvailability": meta.get("fitMaxInputAvailability"),
            "fitExecutionTimestamp": meta.get("fitExecutionTimestamp"),
            "fitTrainingOutcomeIds": list(
                meta.get("fitTrainingOutcomeIds") or []),
            "fitTrainingOutcomeIdsSha256":
                meta.get("fitTrainingOutcomeIdsSha256"),
            "fitTrainingCaseIds": list(
                meta.get("fitTrainingCaseIds") or []),
        })
    return payload


def _prediction_artifact_metadata(candidate, rows, *, config, fold,
                                  block_id, draw_count, scoring_version,
                                  scoring_weights):
    cfg_key = _config_key(config)
    raw_fit_manifest = getattr(candidate, "fit_manifest", None)
    fit_manifest = (ff._json_safe(copy.deepcopy(raw_fit_manifest))
                    if isinstance(raw_fit_manifest, dict) else None)
    fit_sha = (_canonical_sha256(fit_manifest)
               if fit_manifest is not None else None)
    training_ids = _fit_manifest_training_ids(fit_manifest)
    training_case_ids = _fit_manifest_training_case_ids(fit_manifest)
    base = {
        "predictionContractVersion": FOREST_TUNING_PREDICTION_VERSION,
        "predictionEvidenceVersion": FOREST_PREDICTION_FIT_EVIDENCE_VERSION,
        "config": dict(config),
        "configKey": list(cfg_key),
        "fold": int(fold),
        "blockId": block_id,
        "fitId": candidate.fit_id,
        "fitManifest": copy.deepcopy(fit_manifest),
        "fitManifestSha256": fit_sha,
        "fitManifestAuthoritative": bool(
            (fit_manifest or {}).get("authoritative")),
        "fitInformationCutoff": (
            (fit_manifest or {}).get("fitInformationCutoff")),
        "fitMaxInputAvailability": (
            (fit_manifest or {}).get("maxInputAvailability")),
        "fitExecutionTimestamp": (
            (fit_manifest or {}).get("executionTimestamp")),
        "fitTrainingOutcomeIds": training_ids,
        "fitTrainingOutcomeIdsSha256": _canonical_sha256(training_ids),
        "fitTrainingCaseIds": training_case_ids,
        "trainingCutoff": candidate.training_cutoff,
        "featureVersion": mf.FEATURE_VERSION,
        "scoringVersion": scoring_version,
        "scoringWeightsSha256": _canonical_sha256(scoring_weights),
        "drawCount": int(draw_count),
        "caseCount": len(rows),
        "usableCaseCount": sum(1 for row in rows
                               if row.get("usableForScoring")),
        "statusCounts": dict(sorted(Counter(
            str(row.get("status")) for row in rows).items())),
        "captureStatusCounts": dict(sorted(Counter(
            str(row.get("captureStatus")) for row in rows).items())),
        "caseIdsSha256": _canonical_sha256(
            sorted(str(row.get("caseId")) for row in rows)),
        "outcomeIdsSha256": _canonical_sha256(
            sorted({str(row.get("outcomeId")) for row in rows})),
        "scoreDrawsDigest": _canonical_sha256(sorted(
            (str(row.get("caseId")), row.get("scoreDrawsDigest"))
            for row in rows)),
    }
    digest = _canonical_sha256(_prediction_digest_payload(base, rows))
    base["predictionDigest"] = digest
    base["predictionArtifactId"] = (
        f"{FOREST_TUNING_PREDICTION_VERSION}:{digest[:32]}")
    return base


def _persist_prediction_cache_entry(meta, rows, cache_root):
    if cache_root in (None, ""):
        return dict(meta)
    cache_root = Path(cache_root)
    cfg_key = meta.get("configKey") or [0, 0]
    relative = (Path("tuning_predictions")
                / f"fold_{int(meta['fold'])}"
                / f"depth{int(cfg_key[0])}_leaf{int(cfg_key[1])}")
    target = cache_root / relative
    target.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda item: str(item.get("caseId")))
    metadata_doc = {
        **copy.deepcopy(meta),
        "rows": [
            {
                **{key: copy.deepcopy(value) for key, value in row.items()
                   if key != "scoreDraws"},
            }
            for row in ordered
        ],
        "scoreDrawsOrder": [str(row.get("caseId")) for row in ordered],
        "scoreDrawsShape": [len(ordered), int(meta.get("drawCount") or 0)],
    }
    metadata_path = target / "metadata.json"
    metadata_path.write_text(
        json.dumps(ff._json_safe(metadata_doc), indent=2, sort_keys=True,
                   allow_nan=False) + "\n", encoding="utf-8")
    matrix = np.zeros((len(ordered), int(meta.get("drawCount") or 0)),
                      dtype=np.float64)
    for index, row in enumerate(ordered):
        draws = row.get("scoreDraws")
        if draws is not None:
            array = np.asarray(draws, dtype=np.float64)
            if array.shape == (matrix.shape[1],):
                matrix[index, :] = array
    array_path = target / "scoreDraws.npy"
    with open(array_path, "wb") as handle:
        np.save(handle, matrix, allow_pickle=False)
    files = {}
    for name, path in (("metadata.json", metadata_path),
                       ("scoreDraws.npy", array_path)):
        files[name] = {
            "bytes": int(path.stat().st_size),
            "sha256": _sha256_file(path),
        }
    result = dict(meta)
    result["path"] = relative.as_posix()
    result["files"] = files
    return result


def _validate_fit_manifest_embedded(meta, *, context="forest tuning prediction"):
    """Validate exact fit-manifest identity frozen in prediction metadata."""
    fit_manifest = meta.get("fitManifest")
    hard_errors = []
    authority_reasons = []
    schema_errors = []
    if fit_manifest is not None and not isinstance(fit_manifest, dict):
        hard_errors.append("prediction fitManifest must be a mapping")
        fit_manifest = None
    fit_present = isinstance(fit_manifest, dict)
    fit_sha = None
    if fit_present:
        fit_sha = _canonical_sha256(fit_manifest)
        recorded_sha = meta.get("fitManifestSha256")
        if recorded_sha in (None, ""):
            hard_errors.append(
                "prediction fit manifest hash missing")
        elif str(recorded_sha) != str(fit_sha):
            hard_errors.append(
                "prediction fit manifest hash mismatch "
                "(metadata fitManifestSha256 disagrees with exact fitManifest)")
        recorded_authoritative = meta.get("fitManifestAuthoritative")
        if recorded_authoritative is not None and bool(
                recorded_authoritative) != bool(
                    fit_manifest.get("authoritative")):
            hard_errors.append(
                "prediction fit authority flag mismatch "
                "(metadata fitManifestAuthoritative disagrees with fitManifest)")
        manifest_cutoff = fit_manifest.get("fitInformationCutoff")
        meta_cutoff = meta.get("trainingCutoff")
        if manifest_cutoff not in (None, "") and meta_cutoff not in (None, ""):
            try:
                left = replay.resolve_cutoff(
                    manifest_cutoff, label="fitManifest cutoff")["value"]
                right = replay.resolve_cutoff(
                    meta_cutoff, label="prediction trainingCutoff")["value"]
            except Exception as error:
                hard_errors.append(
                    f"prediction fit cutoff identity invalid: {error}")
            else:
                if str(left) != str(right):
                    hard_errors.append(
                        "prediction fit identity mismatch: trainingCutoff "
                        "disagrees with exact fitManifest fitInformationCutoff")
        if "fitMaxInputAvailability" in meta:
            manifest_max = fit_manifest.get("maxInputAvailability")
            meta_max = meta.get("fitMaxInputAvailability")
            manifest_norm = None
            meta_norm = None
            if manifest_max not in (None, ""):
                manifest_norm, _ = _parse_fit_max_input(manifest_max)
            if meta_max not in (None, ""):
                meta_norm, _ = _parse_fit_max_input(meta_max)
            if (manifest_max not in (None, "")
                    and meta_max in (None, "")) or (
                        manifest_max in (None, "")
                        and meta_max not in (None, "")) or (
                            manifest_norm is not None and meta_norm is not None
                            and replay.parse_timestamp(manifest_norm)
                            != replay.parse_timestamp(meta_norm)) or (
                                manifest_norm is None and meta_norm is None
                                and str(manifest_max) != str(meta_max)):
                hard_errors.append(
                    "prediction fit identity mismatch: fitMaxInputAvailability "
                    "disagrees with exact fitManifest maxInputAvailability")
        manifest_exec = fit_manifest.get("executionTimestamp")
        meta_exec = meta.get("fitExecutionTimestamp")
        if manifest_exec not in (None, "") and meta_exec not in (None, ""):
            try:
                if replay.parse_timestamp(replay.canonical_timestamp(
                        manifest_exec, label="fit executionTimestamp")) != \
                        replay.parse_timestamp(replay.canonical_timestamp(
                            meta_exec, label="prediction executionTimestamp")):
                    hard_errors.append(
                        "prediction fit identity mismatch: "
                        "fitExecutionTimestamp disagrees with fitManifest")
            except Exception as error:
                hard_errors.append(
                    f"prediction fit execution identity invalid: {error}")
        derived_ids = _fit_manifest_training_ids(fit_manifest)
        if "fitTrainingOutcomeIds" in meta and sorted(
                str(item) for item in (meta.get("fitTrainingOutcomeIds") or [])) \
                != derived_ids:
            hard_errors.append(
                "prediction fit identity mismatch: fitTrainingOutcomeIds "
                "disagrees with exact fitManifest trainingOutcomeIds")
        if "fitTrainingOutcomeIdsSha256" in meta and str(
                meta.get("fitTrainingOutcomeIdsSha256")) != _canonical_sha256(
                    derived_ids):
            hard_errors.append(
                "prediction fit identity mismatch: "
                "fitTrainingOutcomeIdsSha256 disagrees with fitManifest")
        try:
            replay.validate_fit_manifest(
                copy.deepcopy(fit_manifest),
                context=f"{context} embedded fitManifest")
        except Exception as error:
            schema_errors.append(str(error))
            authority_reasons.append("prediction_fit_schema_invalid")
        if fit_manifest.get("authoritative") is not True:
            authority_reasons.append("producing_fit_not_authoritative")
        max_raw = fit_manifest.get("maxInputAvailability")
        parsed_max, max_status = _parse_fit_max_input(max_raw)
        if parsed_max is None:
            authority_reasons.append(
                "producing_fit_availability_missing_or_malformed")
        if fit_manifest.get("trainingOutcomeIds") is None:
            authority_reasons.append("prediction_fit_schema_invalid")
        fit_info = {
            "fitManifestPresent": True,
            "fitManifest": copy.deepcopy(fit_manifest),
            "fitManifestSha256": fit_sha,
            "fitManifestAuthoritative": bool(
                fit_manifest.get("authoritative")),
            "fitId": meta.get("fitId"),
            "fitInformationCutoff": fit_manifest.get("fitInformationCutoff"),
            "trainingCutoff": meta.get("trainingCutoff"),
            "fitMaxInputAvailabilityRaw": max_raw,
            "fitMaxInputAvailabilityNormalized": parsed_max,
            "fitMaxInputAvailabilityStatus": max_status,
            "fitExecutionTimestamp": fit_manifest.get("executionTimestamp"),
            "trainingOutcomeIds": derived_ids,
            "trainingOutcomeIdsSha256": _canonical_sha256(derived_ids),
            "trainingCaseIds": _fit_manifest_training_case_ids(fit_manifest),
            "fitSchemaValid": not schema_errors,
            "fitSchemaErrors": schema_errors,
        }
    else:
        if meta.get("predictionEvidenceVersion") == (
                FOREST_PREDICTION_FIT_EVIDENCE_VERSION):
            authority_reasons.append("prediction_fit_manifest_missing")
        else:
            # Legacy C21b metadata has fit id/hash but no exact fit manifest.
            authority_reasons.extend([
                "prediction_fit_manifest_missing",
                "producing_fit_not_authoritative",
            ])
        if "fitTrainingOutcomeIds" not in meta:
            authority_reasons.append("prediction_fit_schema_invalid")
        parsed_max, max_status = _parse_fit_max_input(
            meta.get("fitMaxInputAvailability"))
        if parsed_max is None:
            authority_reasons.append(
                "producing_fit_availability_missing_or_malformed")
        fit_info = {
            "fitManifestPresent": False,
            "fitManifest": None,
            "fitManifestSha256": meta.get("fitManifestSha256"),
            "fitManifestAuthoritative": False,
            "fitId": meta.get("fitId"),
            "fitInformationCutoff": meta.get("fitInformationCutoff"),
            "trainingCutoff": meta.get("trainingCutoff"),
            "fitMaxInputAvailabilityRaw": meta.get("fitMaxInputAvailability"),
            "fitMaxInputAvailabilityNormalized": parsed_max,
            "fitMaxInputAvailabilityStatus": max_status,
            "fitExecutionTimestamp": meta.get("fitExecutionTimestamp"),
            "trainingOutcomeIds": [],
            "trainingOutcomeIdsSha256": _canonical_sha256([]),
            "trainingCaseIds": [],
            "fitSchemaValid": False,
            "fitSchemaErrors": ["fitManifest missing"],
        }
    return {
        "fitInfo": fit_info,
        "hardErrors": hard_errors,
        "authorityReasons": sorted(set(authority_reasons)),
    }


def _validate_prediction_rows_evidence(meta, rows, fit_info, *,
                                       cutoff_info=None,
                                       target_day_bound=None,
                                       target_outcome_set=None,
                                       context="forest tuning prediction"):
    hard_errors = []
    authority_reasons = []
    invalid_reasons = Counter()
    row_validation = {}
    fit_cutoff_raw = (fit_info.get("fitInformationCutoff")
                      or fit_info.get("trainingCutoff"))
    fit_cutoff_res = None
    fit_cutoff_error = None
    if fit_cutoff_raw not in (None, ""):
        try:
            fit_cutoff_res = replay.resolve_cutoff(
                fit_cutoff_raw, label=f"{context} producing fit cutoff")
        except Exception as error:
            fit_cutoff_error = str(error)
            authority_reasons.append("prediction_fit_schema_invalid")
    else:
        fit_cutoff_error = "fitInformationCutoff missing"
        authority_reasons.append("producing_fit_availability_missing_or_malformed")
    fit_cutoff_dt = None
    if fit_cutoff_res is not None:
        fit_cutoff_dt = replay.parse_timestamp(fit_cutoff_res["boundary"])
    fit_max_dt = None
    if fit_info.get("fitMaxInputAvailabilityNormalized") not in (None, ""):
        fit_max_dt = replay.parse_timestamp(
            fit_info["fitMaxInputAvailabilityNormalized"])
    select_cutoff_dt = None
    select_allowed_dt = None
    if isinstance(cutoff_info, dict):
        try:
            select_cutoff_dt = replay.parse_timestamp(cutoff_info["boundary"])
            select_allowed_dt = replay.parse_timestamp(
                cutoff_info.get("latestAllowedInputAvailability")
                or cutoff_info["boundary"])
        except Exception:
            select_cutoff_dt = None
            select_allowed_dt = None
    if fit_cutoff_dt is not None and select_cutoff_dt is not None and \
            fit_cutoff_dt > select_cutoff_dt:
        hard_errors.append(
            "producing fit cutoff is after the selecting block cutoff")
    if fit_max_dt is not None and select_allowed_dt is not None and \
            fit_max_dt > select_allowed_dt:
        hard_errors.append(
            "producing fit maxInputAvailability is after the selecting block "
            "cutoff")
    fit_training_ids = set(str(item) for item in (
        fit_info.get("trainingOutcomeIds") or []))
    seen_case_ids = set()
    for row in rows:
        case_id = str(row.get("caseId") or "")
        row_exclusion = []
        row_authority = []
        if not case_id:
            row_exclusion.append("prediction_case_identity_missing")
        if case_id in seen_case_ids:
            hard_errors.append(
                f"duplicate prediction caseId {case_id!r} in cached distribution")
        seen_case_ids.add(case_id)
        outcome_id = str(row.get("outcomeId") or "")
        if not outcome_id:
            row_exclusion.append("prediction_case_identity_missing")
        origin_raw = row.get("origin")
        origin_iso = None
        if origin_raw in (None, ""):
            row_exclusion.append("prediction_origin_missing_or_malformed")
        else:
            try:
                origin_iso = replay.canonical_origin(
                    origin_raw, context=f"{context} row origin")
            except Exception:
                row_exclusion.append("prediction_origin_missing_or_malformed")
        target_day = str(row.get("targetDate") or "")[:10]
        try:
            target_day_iso = date.fromisoformat(target_day).isoformat()
        except ValueError:
            target_day_iso = None
            row_exclusion.append("prediction_target_date_malformed")
        draws = row.get("scoreDraws")
        digest = row.get("scoreDrawsDigest")
        if not row.get("usableForScoring"):
            row_exclusion.append(str(
                row.get("captureStatus") or "prediction_unusable"))
        elif draws is None or digest in (None, ""):
            row_exclusion.append("prediction_missing_raw_score_draws")
        if origin_iso is not None and fit_cutoff_dt is not None:
            if fit_cutoff_dt >= replay.parse_timestamp(origin_iso):
                hard_errors.append(
                    "producing fit cutoff is not strictly before evaluated "
                    f"pregame origin for case {case_id}: "
                    f"fit={fit_cutoff_res['boundary']} origin={origin_iso}")
            if fit_cutoff_res is not None and target_day_iso is not None and \
                    fit_cutoff_res["latestIncludedDate"] >= target_day_iso:
                hard_errors.append(
                    "producing fit cutoff is not before evaluated target date "
                    f"for case {case_id}")
        if origin_iso is not None and fit_max_dt is not None:
            if fit_max_dt >= replay.parse_timestamp(origin_iso):
                hard_errors.append(
                    "producing fit maxInputAvailability is not strictly before "
                    f"evaluated pregame origin for case {case_id}: "
                    f"maxInput={fit_info['fitMaxInputAvailabilityNormalized']} "
                    f"origin={origin_iso}")
        if outcome_id and outcome_id in fit_training_ids:
            hard_errors.append(
                "held-out evaluated outcome appears in producing fit "
                f"trainingOutcomeIds: {outcome_id}")
        if target_day_bound not in (None, "") and target_day_iso is not None \
                and target_day_iso >= str(target_day_bound)[:10]:
            hard_errors.append(
                "earlier tuning target date overlaps target validation block: "
                f"case={case_id} targetDate={target_day_iso} "
                f"targetValidationStart={target_day_bound}")
        if target_outcome_set and outcome_id in target_outcome_set:
            hard_errors.append(
                "earlier tuning evaluated outcome overlaps target block "
                f"evaluated outcomes: {outcome_id}")
        if fit_info.get("fitMaxInputAvailabilityNormalized") is None:
            row_authority.append(
                "producing_fit_availability_missing_or_malformed")
        if row_authority:
            authority_reasons.extend(row_authority)
        for reason in row_exclusion:
            invalid_reasons[reason] += 1
        row_validation[case_id] = {
            "caseId": case_id,
            "outcomeId": outcome_id,
            "origin": origin_iso,
            "targetDate": target_day_iso,
            "exclusionReasons": sorted(set(row_exclusion)),
            "authorityReasons": sorted(set(row_authority)),
            "usableForScoring": bool(row.get("usableForScoring")),
            "excludedFromCohort": bool(row_exclusion),
        }
    if fit_cutoff_error is not None and fit_cutoff_dt is None:
        for row in rows:
            case_id = str(row.get("caseId") or "")
            row_validation.setdefault(case_id, {}).setdefault(
                "authorityReasons", []).append(
                    "producing_fit_availability_missing_or_malformed")
    if fit_info.get("fitMaxInputAvailabilityNormalized") is None:
        authority_reasons.append(
            "producing_fit_availability_missing_or_malformed")
    return {
        "hardErrors": hard_errors,
        "authorityReasons": sorted(set(authority_reasons)),
        "invalidPredictionReasons": dict(sorted(invalid_reasons.items())),
        "rowValidation": row_validation,
        "fitCutoffResolved": fit_cutoff_res,
        "fitCutoffError": fit_cutoff_error,
        "fitMaxInputResolved": fit_info.get(
            "fitMaxInputAvailabilityNormalized"),
        "checks": {
            "producingFitCutoffBeforeEveryEvaluatedOrigin": not any(
                "not strictly before evaluated pregame origin" in item
                for item in hard_errors),
            "producingFitMaxInputBeforeEveryEvaluatedOrigin": not any(
                "maxInputAvailability is not strictly before" in item
                for item in hard_errors),
            "producingFitCutoffNotAfterSelectingCutoff": not any(
                "fit cutoff is after the selecting block cutoff" in item
                for item in hard_errors),
            "producingFitMaxInputNotAfterSelectingCutoff": not any(
                "maxInputAvailability is after the selecting block cutoff"
                in item for item in hard_errors),
            "heldOutOutcomesDisjointFromProducingFit": not any(
                "held-out evaluated outcome" in item for item in hard_errors),
        },
    }


def _validate_prediction_artifact_metadata(
        meta, *, rows=None, root=None, context="forest tuning prediction",
        require_authoritative=False, cutoff_info=None, target_day_bound=None,
        target_outcome_set=None):
    if not isinstance(meta, dict):
        raise ValueError(f"{context}: prediction artifact metadata must be a mapping")
    for required in ("predictionContractVersion", "predictionDigest",
                     "predictionArtifactId", "fitId", "fitManifestSha256",
                     "configKey", "fold", "scoringVersion", "drawCount"):
        if meta.get(required) in (None, ""):
            raise ValueError(f"{context}: missing required field {required}")
    if meta["predictionContractVersion"] != FOREST_TUNING_PREDICTION_VERSION:
        raise ValueError(
            f"{context}: unsupported prediction contract version "
            f"{meta['predictionContractVersion']!r}")
    evidence_version = meta.get("predictionEvidenceVersion")
    if evidence_version not in (None, FOREST_PREDICTION_FIT_EVIDENCE_VERSION):
        raise ValueError(
            f"{context}: unsupported prediction evidence contract version "
            f"{evidence_version!r}")
    embedded = _validate_fit_manifest_embedded(meta, context=context)
    if embedded["hardErrors"]:
        raise ValueError(
            f"{context}: invalid forest tuning prediction evidence: "
            + "; ".join(dict.fromkeys(embedded["hardErrors"])))
    expected_id = (
        f"{FOREST_TUNING_PREDICTION_VERSION}:"
        f"{str(meta['predictionDigest'])[:32]}")
    if str(meta["predictionArtifactId"]) != expected_id:
        raise ValueError(
            f"{context}: predictionArtifactId disagrees with predictionDigest")
    if rows is not None:
        for row in rows:
            draws = row.get("scoreDraws")
            if draws is None:
                continue
            live_digest = ff._array_sha256(draws, np.float64)
            if str(live_digest) != str(row.get("scoreDrawsDigest")):
                raise ValueError(
                    f"{context}: cached prediction score draws digest differs "
                    "from prediction row (identity/digest validation failed)")
        digest = _canonical_sha256(_prediction_digest_payload(meta, rows))
        if str(digest) != str(meta["predictionDigest"]):
            raise ValueError(
                f"{context}: cached prediction digest disagrees with live rows "
                "(identity/path/digest validation failed)")
    path_raw = meta.get("path")
    path_verified = False
    if path_raw not in (None, ""):
        path = Path(str(path_raw))
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(
                f"{context}: prediction cache path must be relative: {path_raw!r}")
        files = meta.get("files")
        if not isinstance(files, dict) or not files:
            raise ValueError(
                f"{context}: persisted prediction artifact missing file digests")
        if root not in (None, ""):
            root = Path(root)
            for name, expected in files.items():
                target = root / path / name
                if not target.exists():
                    raise FileNotFoundError(target)
                if int(target.stat().st_size) != int(expected.get("bytes", -1)):
                    raise ValueError(
                        f"{context}: prediction cache file size mismatch: {name}")
                if _sha256_file(target) != str(expected.get("sha256")):
                    raise ValueError(
                        f"{context}: prediction cache file hash mismatch: {name}")
            path_verified = True
    hard_errors = []
    authority_reasons = list(embedded["authorityReasons"])
    row_validation = {}
    invalid_prediction_reasons = {}
    checks = {}
    if rows is not None:
        row_result = _validate_prediction_rows_evidence(
            meta, rows, embedded["fitInfo"], cutoff_info=cutoff_info,
            target_day_bound=target_day_bound,
            target_outcome_set=target_outcome_set, context=context)
        hard_errors.extend(row_result["hardErrors"])
        authority_reasons.extend(row_result["authorityReasons"])
        row_validation = row_result["rowValidation"]
        invalid_prediction_reasons = row_result["invalidPredictionReasons"]
        checks = row_result["checks"]
        if row_result["fitCutoffResolved"] is not None:
            embedded["fitInfo"]["fitInformationCutoffResolved"] = (
                row_result["fitCutoffResolved"])
    authority_reasons = sorted(set(authority_reasons))
    if hard_errors:
        unique = list(dict.fromkeys(hard_errors))
        raise ValueError(
            f"{context}: invalid forest tuning prediction evidence: "
            + "; ".join(unique))
    if require_authoritative and authority_reasons:
        raise ValueError(
            f"{context}: authoritative forest tuning prediction rejected: "
            + ", ".join(authority_reasons))
    return {
        "valid": True,
        "predictionContractVersion": meta["predictionContractVersion"],
        "predictionEvidenceVersion": evidence_version,
        "predictionArtifactId": meta["predictionArtifactId"],
        "predictionDigest": meta["predictionDigest"],
        "path": path_raw,
        "pathVerified": path_verified,
        "files": copy.deepcopy(meta.get("files")),
        "fitInfo": copy.deepcopy(embedded["fitInfo"]),
        "fitSchemaValid": bool(embedded["fitInfo"].get("fitSchemaValid")),
        "fitSchemaErrors": list(embedded["fitInfo"].get("fitSchemaErrors") or []),
        "fitManifestAuthoritative": bool(
            embedded["fitInfo"].get("fitManifestAuthoritative")),
        "fitMaxInputAvailability": embedded["fitInfo"].get(
            "fitMaxInputAvailabilityNormalized"),
        "fitCutoffResolved": embedded["fitInfo"].get(
            "fitInformationCutoffResolved"),
        "trainingOutcomeIds": list(
            embedded["fitInfo"].get("trainingOutcomeIds") or []),
        "trainingOutcomeIdsSha256": embedded["fitInfo"].get(
            "trainingOutcomeIdsSha256"),
        "authorityReasons": authority_reasons,
        "invalidPredictionReasons": invalid_prediction_reasons,
        "rowValidation": row_validation,
        "checks": checks,
        "legacyEvidenceContract": evidence_version is None,
    }


def _compact_prediction_artifact(meta):
    keys = (
        "predictionContractVersion", "predictionEvidenceVersion",
        "predictionDigest",
        "predictionArtifactId", "config", "configKey", "fold", "blockId",
        "fitId", "fitManifest", "fitManifestSha256",
        "fitManifestAuthoritative", "fitInformationCutoff",
        "fitTrainingOutcomeIds", "fitTrainingOutcomeIdsSha256",
        "fitTrainingCaseIds", "fitMaxInputAvailability",
        "fitExecutionTimestamp", "trainingCutoff", "featureVersion",
        "scoringVersion", "scoringWeightsSha256", "drawCount", "caseCount",
        "usableCaseCount", "statusCounts", "captureStatusCounts",
        "caseIdsSha256", "outcomeIdsSha256", "scoreDrawsDigest", "path",
        "files", "fitSourceVerification", "predictionSourceVerification",
    )
    return {key: copy.deepcopy(meta.get(key)) for key in keys if key in meta}


def _compact_selected_label_record(label, *, fold, case_weight,
                                   normalized_weight):
    keys = (
        "caseId", "outcomeId", "caseOrigin", "targetDate", "gameId",
        "playerId", "fitInformationCutoff", "fitInformationCutoffBoundary",
        "fitInformationCutoffSemantics", "labelStatus", "labelEligibility",
        "eligibilityReason", "labelValue", "labelRevisionId",
        "labelRevisionHash", "labelRevisionSource", "labelAvailableAt",
        "labelKnownFrom", "labelKnownUntil", "labelSelectionBasis",
        "labelResolutionStatus", "labelAuthoritative", "labelDiagnosticOnly",
        "laterCorrectionExcluded", "preservesEarlierRevision",
        "evidenceBasis", "evidenceKind", "authoritativeEligible",
        "completionCheckSupplied", "labelAuthorityBasis",
        "labelVerification", "labelVerificationBindingSha256",
        "authorityBlockerCodes", "labelAvailabilityMissingOrMalformed",
        "labelRevisionIdentityMissing", "labelResolutionAuthoritative",
    )
    record = {key: copy.deepcopy(label.get(key)) for key in keys
              if key in label}
    if isinstance(record.get("labelVerification"), dict):
        record["labelVerification"] = _compact_verification(
            record["labelVerification"])
    record.update({
        "fold": int(fold),
        "caseWeight": float(case_weight),
        "normalizedWeight": float(normalized_weight),
        "labelFutureRevisionCount": len(label.get("labelFutureRevisionIds") or []),
        "labelSupersededRevisionCount": len(
            label.get("labelSupersededRevisionIds") or []),
        "labelNonAuthoritativeRevisionCount": len(
            label.get("labelNonAuthoritativeRevisionIds") or []),
        "excludedFutureRevisionIds": [],
        "classificationSummary": {
            key: copy.deepcopy((label.get("classification") or {}).get(key))
            for key in ("resultState", "gradeAvailability", "gradeStatus",
                        "scoringEvidenceStatus", "scoringEvidenceReason",
                        "authoritativeFpts", "provisionalFpts", "reasons")
            if key in (label.get("classification") or {})
        },
    })
    return record


def _selected_label_evidence_digest(cutoff_info, fold_cohorts,
                                    scoring_weights, evidence_disposition,
                                    scoring_version):
    payload = {
        "version": FOREST_TUNING_LABEL_VERSION,
        "verificationVersion": FOREST_TUNING_VERIFICATION_VERSION,
        "cutoff": copy.deepcopy(cutoff_info),
        "scoringVersion": scoring_version,
        "scoringWeightsSha256": _canonical_sha256(scoring_weights),
        "evidenceDisposition": _compact_evidence_disposition(
            evidence_disposition),
        "folds": {
            str(fold): {
                "selectedLabelRecords": cohort["selectedLabelRecords"],
                "normalizedWeights": cohort["normalizedWeights"],
                "matchedCaseIds": cohort["matchedCaseIds"],
                "matchedOutcomeIds": cohort["matchedOutcomeIds"],
                "fitEvidence": cohort.get("fitEvidence") or [],
                "predictionValidation": cohort.get("predictionValidation") or {},
            }
            for fold, cohort in sorted(fold_cohorts.items())
        },
    }
    return _canonical_sha256(payload)


def tune_forest_on_earlier_folds(
        fold_contexts, *, grid=ff.TUNING_GRID, base_config=None,
        draw_count=160, scoring_weights=None, execution_timestamp=None,
        revision_store=None, label_resolver=None, completion_check=None,
        evidence_disposition=None, require_authoritative=False,
        prediction_cache_root=None, source_verifier=None,
        fit_verifier=None, prediction_verifier=None, label_verifier=None):
    """Fit the tuning grid once per earlier fold and cache predictions only.

    Corrective C21b: no aggregate metric is computed here against current
    outcomes.  Each config/fold prediction distribution is cached with its
    canonical artifact/feature/case identity; per-block selection later regrades
    those cached draws against label revisions known at the selecting block's
    cutoff via :func:`select_frozen_config_for_block`.

    D18: each cached distribution also freezes the producing fit's exact
    manifest, training outcomes, latest input time, and any independent
    fit/prediction verification record supplied through the verifier callables.
    """
    scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    ignored_boolean_assertions = []
    for name, value in (("source_verifier", source_verifier),
                        ("fit_verifier", fit_verifier),
                        ("prediction_verifier", prediction_verifier),
                        ("label_verifier", label_verifier)):
        if value is not None and not callable(value):
            ignored_boolean_assertions.append(name)
    disposition = (evidence_disposition if isinstance(evidence_disposition, dict)
                   else forest_evidence_disposition(
                       None, {}, evidence_kind="unspecified",
                       require_authoritative=require_authoritative,
                       source_verifier=source_verifier))
    base = _resolve_config(base_config)
    configs = _tuning_grid_configs(grid, base)
    results = []
    by_config_fold = {}
    predictions_by_cfg_fold = {}
    fold_inputs = {}
    started = time.perf_counter()
    for config in configs:
        cfg_key = _config_key(config)
        for fold_number in sorted(fold_contexts):
            context = fold_contexts[fold_number]
            descriptor = context["descriptor"]
            fit_start = time.perf_counter()
            candidate = fit_context_candidate(
                context, config=config,
                execution_timestamp=execution_timestamp,
                require_authoritative=context.get("requireAuthoritative",
                                                  require_authoritative))
            fit_seconds = time.perf_counter() - fit_start
            captured = ff.collect_tuning_predictions(
                candidate, context["validationCases"],
                draw_count=int(draw_count),
                scoring_version=mr.PRIMARY_SCORING_VERSION,
                scoring_weights=scoring_weights)
            meta = _prediction_artifact_metadata(
                candidate, captured["rows"], config=config,
                fold=fold_number, block_id=descriptor["blockId"],
                draw_count=int(draw_count),
                scoring_version=mr.PRIMARY_SCORING_VERSION,
                scoring_weights=scoring_weights)
            active_fit_verifier = _resolve_evidence_verifier(
                "producing_fit", source_verifier=source_verifier,
                fit_verifier=fit_verifier)
            if active_fit_verifier is not None:
                fit_binding = _fit_evidence_binding(meta=meta)
                meta["fitSourceVerification"] = _run_independent_verifier(
                    active_fit_verifier, fit_binding,
                    context=(
                        f"forest tuning producing fit fold {fold_number} "
                        f"config {cfg_key}"))
            active_prediction_verifier = _resolve_evidence_verifier(
                "cached_prediction_distribution",
                source_verifier=source_verifier,
                prediction_verifier=prediction_verifier)
            if active_prediction_verifier is not None:
                prediction_binding = _prediction_distribution_binding(
                    meta, captured["rows"])
                meta["predictionSourceVerification"] = (
                    _run_independent_verifier(
                        active_prediction_verifier, prediction_binding,
                        context=(
                            f"forest tuning cached distribution fold "
                            f"{fold_number} config {cfg_key}")))
            meta = _persist_prediction_cache_entry(
                meta, captured["rows"], prediction_cache_root)
            _validate_prediction_artifact_metadata(
                meta, rows=captured["rows"],
                root=prediction_cache_root,
                context=f"forest tuning prediction fold {fold_number}")
            predictions_by_cfg_fold[(cfg_key, int(fold_number))] = {
                "metadata": meta,
                "rows": captured["rows"],
            }
            entry = {
                "config": dict(config),
                "configKey": list(cfg_key),
                "fold": int(fold_number),
                "blockId": descriptor["blockId"],
                "fitId": candidate.fit_id,
                "trainingCutoff": candidate.training_cutoff,
                "fitManifestSha256": _canonical_sha256(candidate.fit_manifest),
                "fitSeconds": float(fit_seconds),
                "validationCaseCount": len(context["validationCases"]),
                "validationOutcomeCount": len({
                    str(case["outcomeId"])
                    for case in context["validationCases"]}),
                "thresholds": list(descriptor.get("thresholds") or []),
                "predictionArtifact": _compact_prediction_artifact(meta),
                "predictionCacheKey": meta["predictionArtifactId"],
                "evaluation": None,
                "evaluationBoundToCutoff": False,
                "partition": {
                    key: value for key, value in candidate.partition.items()
                    if key not in ("growthDates", "donorDates")},
            }
            results.append(entry)
            by_config_fold[(cfg_key, int(fold_number))] = entry
            fold_inputs.setdefault(int(fold_number), {
                "descriptor": descriptor,
                "validationCases": list(context["validationCases"]),
                "outcomes": context.get("outcomes"),
                "revisionStore": context.get(
                    "revisionStore", revision_store),
                "labelResolver": context.get(
                    "labelResolver", label_resolver),
                "labelVerifier": context.get(
                    "labelVerifier", label_verifier),
                "completionCheck": context.get(
                    "completionCheck", completion_check),
                "evidenceDisposition": context.get(
                    "evidenceDisposition", disposition),
                "requireAuthoritative": bool(context.get(
                    "requireAuthoritative", require_authoritative)),
                "scoringWeights": dict(context.get(
                    "scoringWeights", scoring_weights)),
                "earliestValidationOrigin": descriptor.get(
                    "earliestValidationOrigin"),
                "validationStart": descriptor.get("validationStart"),
                "validationEnd": descriptor.get("validationEnd"),
                "thresholds": list(descriptor.get("thresholds") or []),
            })
            del candidate
    return {
        "tuningVersion": OOF_TUNING_VERSION,
        "tuningEvidenceVersion": FOREST_TUNING_EVIDENCE_VERSION,
        "verificationVersion": FOREST_TUNING_VERIFICATION_VERSION,
        "predictionFitEvidenceVersion":
            FOREST_PREDICTION_FIT_EVIDENCE_VERSION,
        "labelCutoffVersion": FOREST_TUNING_LABEL_VERSION,
        "predictionCacheVersion": FOREST_TUNING_PREDICTION_VERSION,
        "ignoredCallerBooleanAssertions": sorted(
            set(ignored_boolean_assertions)),
        "cutoffBoundLedger": True,
        "evidenceDisposition": _compact_evidence_disposition(disposition),
        "grid": [[int(depth), int(leaf)] for depth, leaf in grid],
        "fixed": {
            "nEstimators": int(base["nEstimators"]),
            "maxFeatures": float(base["maxFeatures"]),
            "randomState": int(base["randomState"]),
            "nJobs": int(base["nJobs"]),
            "criterion": "squared_error",
            "bootstrap": True,
        },
        "drawCount": int(draw_count),
        "scoringVersion": mr.PRIMARY_SCORING_VERSION,
        "scoringWeights": scoring_weights,
        "selectionRule": (
            "lowest pooled normalized case-weight weighted primary CRPS across "
            "strictly earlier eligible rolling folds using only outcome revisions "
            "known at the selecting block cutoff; strict-beat Brier then "
            "deterministic grid order tie-break; predeclared default config with "
            "explicit blocker when no earlier eligible matched labels exist"),
        "elapsedSeconds": float(time.perf_counter() - started),
        "results": results,
        "_byConfigFold": by_config_fold,
        "_predictionsByConfigFold": predictions_by_cfg_fold,
        "_foldContexts": fold_inputs,
        "_gradeCache": {},
        "_selectionCache": {},
        "_cacheStats": {
            "predictionArtifactCount": len(predictions_by_cfg_fold),
            "predictionCaseCount": sum(
                len(pack["rows"])
                for pack in predictions_by_cfg_fold.values()),
            "gradeCacheHits": 0,
            "gradeCacheMisses": 0,
            "regradesWithoutRefitCount": 0,
        },
        "_configs": configs,
    }


def _selection_evidence_core(selection):
    core = dict(selection)
    core.pop("tuningEvidenceSha256", None)
    core.pop("tuningSelectionId", None)
    return core


def _selection_evidence_sha256(selection):
    return _canonical_sha256(_selection_evidence_core(selection))


def _derive_target_outcome_ids(target_evaluated_outcome_ids=None,
                               target_block_entries=None):
    ids = set()
    if target_evaluated_outcome_ids is not None:
        ids.update(str(item) for item in target_evaluated_outcome_ids)
    if target_block_entries is not None:
        for entry in target_block_entries or ():
            if isinstance(entry, dict) and entry.get("outcomeId") is not None:
                ids.add(str(entry["outcomeId"]))
    return sorted(ids)


def select_frozen_config_for_block(
        tuning, *, earlier_fold_numbers, target_block_id, target_fit_fold,
        target_block_cutoff=None, target_validation_origin=None,
        target_evaluated_outcome_ids=None, target_block_entries=None,
        target_validation_start=None, target_validation_end=None,
        require_authoritative=False, revision_store=None, outcomes=None,
        label_resolver=None, completion_check=None,
        prediction_artifact_root=None, evidence_disposition=None,
        source_verifier=None, fit_verifier=None, prediction_verifier=None,
        label_verifier=None):
    """Select a frozen forest config using cutoff-bound earlier predictions.

    Aggregate ``_byConfigFold`` metrics are never accepted: the tuning object
    must carry the cutoff-bound prediction/label evidence ledger, the selecting
    block's exact cutoff must be strictly before its earliest evaluated origin,
    labels are resolved as-of that cutoff, configs are graded on an identical
    matched case cohort with repeated-origin weights normalized within the
    eligible outcome cohort, and real authority requires verified real evidence.

    D18: each producing fit's exact manifest/training outcomes/latest input
    time is frozen with the cached distribution and validated against every
    evaluated pregame origin and this selecting cutoff; held-out outcomes must
    be disjoint from the producing fit.  Authoritative selection additionally
    requires independently resolved/verified producing fits, cached
    distributions and label revisions (a boolean assertion or partial label
    mapping cannot qualify).
    """
    if not isinstance(tuning, dict) or not tuning.get("cutoffBoundLedger") \
            or tuning.get("tuningEvidenceVersion") != FOREST_TUNING_EVIDENCE_VERSION:
        raise ValueError(
            "select_frozen_config_for_block requires a cutoff-bound prediction/"
            "label evidence ledger; aggregate earlier metrics are not accepted")
    for required in ("_predictionsByConfigFold", "_foldContexts", "_configs"):
        if required not in tuning:
            raise ValueError(
                "select_frozen_config_for_block requires the complete C21b "
                "cutoff-bound ledger; aggregate earlier metrics are not accepted")
    earlier = sorted({int(item) for item in earlier_fold_numbers})
    target_fit_fold = int(target_fit_fold)
    if target_fit_fold > 0 and any(
            fold >= target_fit_fold for fold in earlier):
        raise ValueError(
            "frozen configuration selection received non-earlier fold metrics")
    cutoff_info = resolve_block_tuning_cutoff(
        target_block_cutoff=target_block_cutoff,
        target_validation_origin=target_validation_origin,
        target_block_id=target_block_id,
        target_validation_start=target_validation_start)
    origin_iso = cutoff_info["earliestEvaluatedOrigin"]
    ignored_boolean_assertions = []
    for name, value in (("source_verifier", source_verifier),
                        ("fit_verifier", fit_verifier),
                        ("prediction_verifier", prediction_verifier),
                        ("label_verifier", label_verifier)):
        if value is not None and not callable(value):
            ignored_boolean_assertions.append(name)
    active_fit_verifier = _resolve_evidence_verifier(
        "producing_fit", source_verifier=source_verifier,
        fit_verifier=fit_verifier)
    active_prediction_verifier = _resolve_evidence_verifier(
        "cached_prediction_distribution", source_verifier=source_verifier,
        prediction_verifier=prediction_verifier)
    active_label_verifier = _resolve_evidence_verifier(
        "tuning_label_revision", source_verifier=source_verifier,
        label_verifier=label_verifier)
    explicit_disposition = isinstance(evidence_disposition, dict)
    disposition = (evidence_disposition if isinstance(evidence_disposition, dict)
                   else tuning.get("evidenceDisposition"))
    if not isinstance(disposition, dict):
        disposition = forest_evidence_disposition(
            None, {}, evidence_kind="unspecified")
    if require_authoritative and not disposition.get("authoritativeEligible"):
        raise ValueError(
            "authoritative forest tuning selection requires independently "
            "verified real evidence; fixture/diagnostic/unverified labels "
            "cannot qualify "
            f"(blockers={disposition.get('blockerCodes')}, "
            f"evidenceKind={disposition.get('evidenceKind')})")
    configs = tuning["_configs"]
    predictions = tuning["_predictionsByConfigFold"]
    fold_contexts = tuning["_foldContexts"]
    grade_cache = tuning.setdefault("_gradeCache", {})
    cache_stats = tuning.setdefault("_cacheStats", {
        "gradeCacheHits": 0, "gradeCacheMisses": 0,
        "regradesWithoutRefitCount": 0})
    fit_evidence_all = []
    local_authority_blockers = Counter()
    all_prediction_invalid_reasons = Counter()
    all_label_invalid_reasons = Counter()
    all_fit_verified = []
    all_predictions_verified = []
    all_labels_authoritative = []
    target_outcome_ids = _derive_target_outcome_ids(
        target_evaluated_outcome_ids, target_block_entries)
    target_outcome_set = set(target_outcome_ids)
    target_day_bound = (
        str(target_validation_start)[:10]
        if target_validation_start not in (None, "")
        else str(origin_iso)[:10])
    fold_cohorts = {}
    fold_label_resolutions = {}
    max_input_availability = None
    prediction_artifacts = []
    for fold in earlier:
        if fold not in fold_contexts:
            raise ValueError(
                f"missing cutoff-bound tuning context for earlier fold {fold}")
        context = fold_contexts[fold]
        descriptor = context.get("descriptor") or {}
        all_rows = []
        rows_by_config = {}
        fold_fit_evidence = []
        fold_prediction_validations = {}
        row_excluded_by_config = {}
        for config in configs:
            cfg_key = _config_key(config)
            pack = predictions.get((cfg_key, fold))
            if not isinstance(pack, dict) or "rows" not in pack:
                raise ValueError(
                    f"missing cutoff-bound predictions for config {cfg_key} "
                    f"fold {fold}")
            meta = pack["metadata"]
            rows = pack["rows"]
            prediction_validation = _validate_prediction_artifact_metadata(
                meta, rows=rows, root=prediction_artifact_root,
                context=f"forest tuning selection fold {fold} config {cfg_key}",
                require_authoritative=False,
                cutoff_info=cutoff_info,
                target_day_bound=target_day_bound,
                target_outcome_set=target_outcome_set)
            if int(meta.get("fold", -1)) != int(fold):
                raise ValueError(
                    f"prediction artifact fold mismatch for fold {fold}")
            if list(meta.get("configKey") or []) != list(cfg_key):
                raise ValueError(
                    f"prediction artifact config identity mismatch for {cfg_key}")
            if str(meta.get("scoringVersion")) != str(
                    mr.PRIMARY_SCORING_VERSION):
                raise ValueError(
                    "prediction artifact scoring identity/version mismatch")
            if str(meta.get("scoringWeightsSha256")) != _canonical_sha256(
                    tuning.get("scoringWeights") or mr.PRIMARY_WEIGHTS):
                raise ValueError(
                    "prediction artifact scoring weights identity mismatch")
            if str(meta.get("featureVersion")) != str(mf.FEATURE_VERSION):
                raise ValueError(
                    "prediction artifact feature identity/version mismatch")
            fit_info = prediction_validation["fitInfo"]
            fit_binding = _fit_evidence_binding(
                meta=meta, fold=fold,
                block_id=descriptor.get("blockId", f"fold_{fold}"),
                config_key=cfg_key)
            fit_verification = _resolved_verification_or_recorded(
                meta, "fitSourceVerification", active_fit_verifier,
                fit_binding,
                context=(
                    f"forest tuning producing fit fold {fold} "
                    f"config {cfg_key}"))
            fit_verified = fit_verification.get("verified") is True
            prediction_binding = _prediction_distribution_binding(meta, rows)
            if active_prediction_verifier is not None or isinstance(
                    meta.get("predictionSourceVerification"), dict):
                prediction_verification = _resolved_verification_or_recorded(
                    meta, "predictionSourceVerification",
                    active_prediction_verifier, prediction_binding,
                    context=(
                        f"forest tuning cached distribution fold {fold} "
                        f"config {cfg_key}"))
            elif (meta.get("path") not in (None, "")
                  and prediction_artifact_root not in (None, "")
                  and prediction_validation.get("pathVerified")):
                prediction_verification = {
                    "verificationVersion": FOREST_TUNING_VERIFICATION_VERSION,
                    "bindingVersion": FOREST_EVIDENCE_BINDING_VERSION,
                    "bindingSha256": _canonical_sha256(prediction_binding),
                    "verified": True,
                    "verifier": "persisted_prediction_cache_root",
                    "sourceId": str(meta.get("path")),
                    "sourceType": "persisted_prediction_cache_root",
                    "independentSourceResolved": True,
                    "independentVerifierCallable": None,
                    "pathVerified": True,
                    "errors": [],
                    "reason": None,
                    "basis": "persisted_cache_files_verified_against_root",
                }
            else:
                prediction_verification = _run_independent_verifier(
                    None, prediction_binding,
                    context=(
                        f"forest tuning cached distribution fold {fold} "
                        f"config {cfg_key}"))
            prediction_verified = (
                prediction_verification.get("verified") is True)
            config_authority_reasons = list(
                prediction_validation.get("authorityReasons") or [])
            if fit_info.get("fitManifestPresent"):
                if not fit_info.get("fitManifestAuthoritative"):
                    config_authority_reasons.append(
                        "producing_fit_not_authoritative")
                if not fit_info.get("fitSchemaValid"):
                    config_authority_reasons.append(
                        "prediction_fit_schema_invalid")
                if fit_info.get("fitMaxInputAvailabilityNormalized") is None:
                    config_authority_reasons.append(
                        "producing_fit_availability_missing_or_malformed")
            else:
                config_authority_reasons.append(
                    "prediction_fit_manifest_missing")
            if not fit_verified:
                errors = fit_verification.get("errors") or []
                if active_fit_verifier is None and not meta.get(
                        "fitSourceVerification"):
                    config_authority_reasons.append(
                        "producing_fit_source_unverified")
                else:
                    config_authority_reasons.append(
                        "producing_fit_verification_failed")
                if any("boolean" in str(item)
                       for item in errors):
                    config_authority_reasons.append(
                        "argument_boolean_authority_assertion_ignored")
            if not prediction_verified:
                if active_prediction_verifier is None and not meta.get(
                        "predictionSourceVerification") and not meta.get("path"):
                    config_authority_reasons.append(
                        "prediction_distribution_unverified")
                else:
                    config_authority_reasons.append(
                        "prediction_distribution_verification_failed")
            config_authority_reasons = sorted(set(config_authority_reasons))
            for code in config_authority_reasons:
                local_authority_blockers[code] += 1
            for code, count in (
                    prediction_validation.get(
                        "invalidPredictionReasons") or {}).items():
                all_prediction_invalid_reasons[code] += int(count)
            all_fit_verified.append(bool(fit_verified))
            all_predictions_verified.append(bool(prediction_verified))
            compact_meta = _compact_prediction_artifact(meta)
            compact_meta["fitVerification"] = _compact_verification(
                fit_verification)
            compact_meta["predictionVerification"] = _compact_verification(
                prediction_verification)
            compact_meta["authorityReasons"] = config_authority_reasons
            compact_meta["fitValidationChecks"] = copy.deepcopy(
                prediction_validation.get("checks") or {})
            compact_meta["invalidPredictionReasons"] = copy.deepcopy(
                prediction_validation.get("invalidPredictionReasons") or {})
            compact_meta["pathValidation"] = (
                "verified_against_root"
                if (meta.get("path") and prediction_artifact_root not in (None, ""))
                else ("relative_path_not_checked_no_root"
                      if meta.get("path") else "in_memory_no_file"))
            prediction_artifacts.append(compact_meta)
            fit_evidence_all.append({
                "fold": int(fold),
                "blockId": descriptor.get("blockId", f"fold_{fold}"),
                "configKey": list(cfg_key),
                "fitId": meta.get("fitId"),
                "fitManifestPresent": bool(
                    fit_info.get("fitManifestPresent")),
                "fitManifestSha256": fit_info.get("fitManifestSha256"),
                "fitManifestAuthoritative": bool(
                    fit_info.get("fitManifestAuthoritative")),
                "fitSchemaValid": bool(fit_info.get("fitSchemaValid")),
                "fitSchemaErrors": list(
                    fit_info.get("fitSchemaErrors") or []),
                "fitInformationCutoff": fit_info.get(
                    "fitInformationCutoff"),
                "trainingCutoff": fit_info.get("trainingCutoff"),
                "fitMaxInputAvailability":
                    fit_info.get("fitMaxInputAvailabilityNormalized"),
                "fitMaxInputAvailabilityRaw":
                    fit_info.get("fitMaxInputAvailabilityRaw"),
                "fitMaxInputAvailabilityStatus":
                    fit_info.get("fitMaxInputAvailabilityStatus"),
                "fitExecutionTimestamp": fit_info.get(
                    "fitExecutionTimestamp"),
                "trainingOutcomeIds": list(
                    fit_info.get("trainingOutcomeIds") or []),
                "trainingOutcomeIdsSha256": fit_info.get(
                    "trainingOutcomeIdsSha256"),
                "trainingCaseIds": list(
                    fit_info.get("trainingCaseIds") or []),
                "fitVerification": _compact_verification(fit_verification),
                "predictionVerification": _compact_verification(
                    prediction_verification),
                "chronologyChecks": copy.deepcopy(
                    prediction_validation.get("checks") or {}),
                "authorityReasons": config_authority_reasons,
                "invalidPredictionReasons": copy.deepcopy(
                    prediction_validation.get(
                        "invalidPredictionReasons") or {}),
            })
            fold_fit_evidence.append(fit_evidence_all[-1])
            fold_prediction_validations[cfg_key] = prediction_validation
            row_excluded_by_config[cfg_key] = {
                cid for cid, row_info in (
                    prediction_validation.get("rowValidation") or {}).items()
                if row_info.get("excludedFromCohort")}
            raw_max = meta.get("fitMaxInputAvailability")
            if raw_max not in (None, ""):
                try:
                    current = replay.parse_timestamp(
                        _parse_fit_max_input(raw_max)[0] or raw_max)
                except Exception:
                    current = None
                existing_max_dt = None
                if max_input_availability is not None:
                    try:
                        existing_max_dt = replay.parse_timestamp(
                            _parse_fit_max_input(
                                max_input_availability)[0]
                            or max_input_availability)
                    except Exception:
                        existing_max_dt = None
                if current is not None and (
                        existing_max_dt is None
                        or current > existing_max_dt):
                    max_input_availability = raw_max
            rows_by_config[cfg_key] = rows
            for row in rows:
                target_day = str(row.get("targetDate", ""))[:10]
                if target_day >= target_day_bound:
                    raise ValueError(
                        "earlier tuning target date overlaps target validation "
                        f"block: fold={fold} targetDate={target_day} "
                        f"targetValidationStart={target_day_bound}")
                if target_validation_end not in (None, "") and \
                        target_day <= str(target_validation_end)[:10] and \
                        target_day >= target_day_bound:
                    raise ValueError(
                        "earlier tuning target date falls inside target block")
                if target_outcome_set and str(row.get("outcomeId")) in target_outcome_set:
                    raise ValueError(
                        "earlier tuning evaluated outcome overlaps target "
                        f"block evaluated outcomes: {row.get('outcomeId')}")
                all_rows.append(row)
        store = (revision_store if revision_store is not None
                 else context.get("revisionStore"))
        fold_outcomes = (outcomes if outcomes is not None
                         else context.get("outcomes"))
        fold_disposition = (disposition if explicit_disposition
                            else (context.get("evidenceDisposition")
                                  or disposition))
        fold_resolver = (label_resolver if label_resolver is not None
                         else context.get("labelResolver"))
        fold_completion = (completion_check if completion_check is not None
                           else context.get("completionCheck"))
        resolution = resolve_forest_tuning_labels_for_cases(
            all_rows, cutoff=cutoff_info, revision_store=store,
            outcomes=fold_outcomes,
            scoring_weights=context.get(
                "scoringWeights", tuning.get("scoringWeights")),
            require_authoritative=bool(require_authoritative),
            evidence_disposition=fold_disposition,
            target_validation_origin=origin_iso,
            label_resolver=fold_resolver,
            completion_check=fold_completion,
            label_verifier=active_label_verifier)
        labels = resolution["labelsByCase"]
        fold_label_resolutions[fold] = resolution
        for code in resolution.get("authorityBlockers") or []:
            local_authority_blockers[str(code)] += 1
        for code, count in (
                resolution.get("invalidLabelReasons") or {}).items():
            all_label_invalid_reasons[str(code)] += int(count)
        usable_by_config = {}
        for config in configs:
            cfg_key = _config_key(config)
            rows = rows_by_config[cfg_key]
            excluded_rows = row_excluded_by_config.get(cfg_key, set())
            usable_by_config[cfg_key] = {
                str(row.get("caseId"))
                for row in rows
                if str(row.get("caseId")) not in excluded_rows
                and row.get("usableForScoring")
                and labels.get(str(row.get("caseId")), {}).get(
                    "eligibleForTuning")}
        if usable_by_config:
            common_ids = set.intersection(*usable_by_config.values())
        else:
            common_ids = set()
        matched_case_ids = sorted(common_ids)
        first_cfg = _config_key(configs[0])
        first_rows_by_id = {
            str(row.get("caseId")): row
            for row in rows_by_config[first_cfg]}
        matched_rows = [first_rows_by_id[cid] for cid in matched_case_ids
                        if cid in first_rows_by_id]
        normalized_weights = ff.normalize_tuning_case_weights(matched_rows)
        selected_label_records = [
            _compact_selected_label_record(
                labels[cid], fold=fold,
                case_weight=float(first_rows_by_id[cid].get("caseWeight", 1.0)),
                normalized_weight=float(normalized_weights.get(cid, 0.0)))
            for cid in matched_case_ids
        ]
        matched_outcome_ids = sorted({
            str(first_rows_by_id[cid].get("outcomeId"))
            for cid in matched_case_ids})
        excluded_reasons = Counter()
        for row in all_rows:
            cid = str(row.get("caseId"))
            label = labels.get(cid) or {}
            row_reasons_any = sorted({
                reason
                for cfg_key, validation in fold_prediction_validations.items()
                for reason in (
                    (validation.get("rowValidation") or {}).get(cid, {})
                    .get("exclusionReasons") or [])})
            if not label.get("eligibleForTuning"):
                excluded_reasons[
                    str(label.get("eligibilityReason")
                        or label.get("labelEligibility")
                        or "label_not_eligible")] += 1
            elif row_reasons_any:
                for reason in row_reasons_any:
                    excluded_reasons[reason] += 1
            elif not row.get("usableForScoring"):
                excluded_reasons[
                    str(row.get("captureStatus") or "prediction_unusable")] += 1
            elif cid not in common_ids:
                excluded_reasons["missing_prediction_in_one_or_more_configs"] += 1
        eligible_available = [
            record["labelAvailableAt"] for record in selected_label_records
            if record.get("labelAvailableAt") not in (None, "")]
        max_fold_label_available = (
            max(eligible_available,
                key=lambda value: replay.parse_timestamp(value))
            if eligible_available else None)
        all_fold_outcome_ids = sorted({
            str(row.get("outcomeId")) for row in all_rows})
        fold_config_authority = sorted({
            reason for entry in fold_fit_evidence
            for reason in (entry.get("authorityReasons") or [])})
        fold_invalid_prediction = Counter()
        for entry in fold_fit_evidence:
            for reason, count in (
                    entry.get("invalidPredictionReasons") or {}).items():
                fold_invalid_prediction[str(reason)] += int(count)
        fold_row_validation_summary = {}
        for cfg_key, validation in fold_prediction_validations.items():
            fold_row_validation_summary[
                f"{int(cfg_key[0])}-{int(cfg_key[1])}"] = {
                cid: {
                    "exclusionReasons": list(info.get("exclusionReasons") or []),
                    "authorityReasons": list(info.get("authorityReasons") or []),
                }
                for cid, info in sorted(
                    (validation.get("rowValidation") or {}).items())
                if info.get("exclusionReasons")
                or info.get("authorityReasons")}
        fold_all_fits_authoritative = bool(fold_fit_evidence) and all(
            entry.get("fitManifestAuthoritative") is True
            for entry in fold_fit_evidence)
        fold_all_fit_sources_verified = bool(fold_fit_evidence) and all(
            (entry.get("fitVerification") or {}).get("verified") is True
            for entry in fold_fit_evidence)
        fold_all_distributions_verified = bool(fold_fit_evidence) and all(
            (entry.get("predictionVerification") or {}).get("verified") is True
            for entry in fold_fit_evidence)
        fold_labels_authoritative = bool(
            selected_label_records and all(
                record.get("authoritativeEligible") is True
                and record.get("labelAuthoritative") is True
                and (record.get("labelVerification") or {}).get(
                    "verified") is True
                for record in selected_label_records))
        all_labels_authoritative.append(bool(fold_labels_authoritative))
        fold_max_candidates = []
        for key, pack in predictions.items():
            if key[1] != fold:
                continue
            raw_value = pack["metadata"].get("fitMaxInputAvailability")
            if raw_value in (None, ""):
                continue
            try:
                parsed_value = _parse_fit_max_input(raw_value)[0] or raw_value
                parsed_dt = replay.parse_timestamp(parsed_value)
            except Exception:
                continue
            fold_max_candidates.append((parsed_dt, raw_value))
        fold_max_input_availability = (
            max(fold_max_candidates, key=lambda item: item[0])[1]
            if fold_max_candidates else None)
        fold_cohorts[fold] = {
            "fold": int(fold),
            "blockId": descriptor.get("blockId", f"fold_{fold}"),
            "validationStart": descriptor.get("validationStart"),
            "validationEnd": descriptor.get("validationEnd"),
            "matchedCaseIds": matched_case_ids,
            "matchedOutcomeIds": matched_outcome_ids,
            "caseCount": len(matched_case_ids),
            "outcomeCount": len(matched_outcome_ids),
            "weightSum": float(sum(normalized_weights.values())),
            "normalizedWeights": {
                cid: float(normalized_weights.get(cid, 0.0))
                for cid in matched_case_ids},
            "selectedLabelRecords": selected_label_records,
            "excludedReasonCounts": dict(sorted(excluded_reasons.items())),
            "labelStatusCounts": dict(sorted(Counter(
                str(label.get("labelStatus")) for label in labels.values()
            ).items())),
            "labelEligibilityCounts": dict(sorted(Counter(
                str(label.get("labelEligibility")) for label in labels.values()
            ).items())),
            "eligibleOutcomeCount": len({
                str(label.get("outcomeId")) for label in labels.values()
                if label.get("eligibleForTuning")}),
            "allEarlierFoldOutcomeIds": all_fold_outcome_ids,
            "maxLabelAvailability": max_fold_label_available,
            "labelEvidenceMode": resolution["evidenceMode"],
            "labelResolutionCounts": copy.deepcopy(
                resolution.get("revisionResolutionCounts") or {}),
            "invalidLabelReasons": copy.deepcopy(
                resolution.get("invalidLabelReasons") or {}),
            "labelAuthorityBlockers": list(
                resolution.get("authorityBlockers") or []),
            "allSelectedLabelsAuthoritative": bool(fold_labels_authoritative),
            "fitEvidence": copy.deepcopy(fold_fit_evidence),
            "predictionValidation": {
                "verificationVersion": FOREST_TUNING_VERIFICATION_VERSION,
                "fitManifestEvidenceVersion":
                    FOREST_PREDICTION_FIT_EVIDENCE_VERSION,
                "allProducingFitsAuthoritative":
                    bool(fold_all_fits_authoritative),
                "allProducingFitSourcesVerified":
                    bool(fold_all_fit_sources_verified),
                "allProductionFitsSchemaValid": bool(fold_fit_evidence) and all(
                    entry.get("fitSchemaValid") is True
                    for entry in fold_fit_evidence),
                "allCachedDistributionsVerified":
                    bool(fold_all_distributions_verified),
                "allSelectedLabelsAuthoritative":
                    bool(fold_labels_authoritative),
                "authorityReasons": fold_config_authority,
                "invalidPredictionReasons": dict(
                    sorted(fold_invalid_prediction.items())),
                "rowValidation": fold_row_validation_summary,
                "fitManifests": [{
                    "configKey": list(entry["configKey"]),
                    "fitId": entry.get("fitId"),
                    "fitManifestSha256": entry.get("fitManifestSha256"),
                    "fitManifestAuthoritative":
                        entry.get("fitManifestAuthoritative"),
                    "fitInformationCutoff":
                        entry.get("fitInformationCutoff"),
                    "fitMaxInputAvailability":
                        entry.get("fitMaxInputAvailability"),
                    "trainingOutcomeIds": list(
                        entry.get("trainingOutcomeIds") or []),
                    "trainingOutcomeIdsSha256":
                        entry.get("trainingOutcomeIdsSha256"),
                    "fitVerification": entry.get("fitVerification"),
                    "predictionVerification":
                        entry.get("predictionVerification"),
                    "chronologyChecks": entry.get("chronologyChecks"),
                } for entry in fold_fit_evidence],
            },
            "maxInputAvailability": fold_max_input_availability,
            "rawCaseCount": len(all_rows),
        }
        fold_cohorts[fold]["selectedLabelEvidenceSha256"] = _canonical_sha256({
            "fold": int(fold),
            "cutoff": cutoff_info,
            "selectedLabelRecords": selected_label_records,
            "normalizedWeights": fold_cohorts[fold]["normalizedWeights"],
            "matchedCaseIds": matched_case_ids,
            "matchedOutcomeIds": matched_outcome_ids,
            "fitEvidence": fold_cohorts[fold]["fitEvidence"],
            "predictionValidation": fold_cohorts[fold]["predictionValidation"],
        })
    selected_label_evidence_sha = _selected_label_evidence_digest(
        cutoff_info, fold_cohorts, scoring_weights=dict(
            tuning.get("scoringWeights") or mr.PRIMARY_WEIGHTS),
        evidence_disposition=disposition,
        scoring_version=mr.PRIMARY_SCORING_VERSION)
    selected_entries = []
    per_config = []
    for grid_index, config in enumerate(configs):
        cfg_key = _config_key(config)
        fold_evaluations = {}
        selected_case_ids_by_fold = {}
        selected_outcome_ids_by_fold = {}
        weight_sum = 0.0
        crps_numerator = 0.0
        brier_numerator = 0.0
        brier_denominator = 0.0
        fold_metrics = {}
        earlier_evaluated = []
        for fold in earlier:
            cohort = fold_cohorts[fold]
            matched_case_ids = cohort["matchedCaseIds"]
            normalized_weights = cohort["normalizedWeights"]
            if not matched_case_ids:
                fold_metrics[str(fold)] = {
                    "crps": None, "strictBeatBrier": None,
                    "medianMae": None, "coverage80": None,
                    "width80": None, "pinballMedian": None}
                fold_evaluations[str(fold)] = {
                    "fold": fold, "weightSum": 0.0, "scoredCases": 0,
                    "distinctScoredOutcomes": 0, "metrics": dict(
                        fold_metrics[str(fold)]),
                    "selectedCaseIds": [], "selectedOutcomeIds": [],
                    "labelEvidenceSha256": cohort[
                        "selectedLabelEvidenceSha256"],
                    "predictionArtifact": _compact_prediction_artifact(
                        predictions[(cfg_key, fold)]["metadata"]),
                }
                selected_case_ids_by_fold[str(fold)] = []
                selected_outcome_ids_by_fold[str(fold)] = []
                continue
            pack = predictions[(cfg_key, fold)]
            meta = pack["metadata"]
            rows_by_id = {str(row.get("caseId")): row
                          for row in pack["rows"]}
            rows_for_grade = [rows_by_id[cid] for cid in matched_case_ids
                              if cid in rows_by_id]
            thresholds = list(
                fold_contexts[fold].get("thresholds")
                or (fold_contexts[fold].get("descriptor") or {}).get(
                    "thresholds") or [])
            labels_for_grade = {}
            labels = fold_label_resolutions[fold]["labelsByCase"]
            for cid in matched_case_ids:
                label = labels[cid]
                labels_for_grade[cid] = {
                    **label,
                    "eligible": bool(label.get("eligibleForTuning")),
                }
            grade_cache_key = _canonical_sha256({
                "version": FOREST_TUNING_EVIDENCE_VERSION,
                "predictionArtifactId": meta["predictionArtifactId"],
                "predictionDigest": meta["predictionDigest"],
                "configKey": list(cfg_key),
                "fold": int(fold),
                "cutoff": cutoff_info,
                "selectedLabelEvidenceSha256": cohort[
                    "selectedLabelEvidenceSha256"],
                "matchedCaseIds": matched_case_ids,
                "normalizedWeights": normalized_weights,
                "thresholds": thresholds,
                "scoringVersion": mr.PRIMARY_SCORING_VERSION,
                "scoringWeightsSha256": _canonical_sha256(
                    tuning.get("scoringWeights") or mr.PRIMARY_WEIGHTS),
            })
            if grade_cache_key in grade_cache:
                evaluation = copy.deepcopy(grade_cache[grade_cache_key])
                cache_stats["gradeCacheHits"] = int(
                    cache_stats.get("gradeCacheHits", 0)) + 1
            else:
                evaluation = ff.grade_tuning_predictions(
                    rows_for_grade, labels_for_grade, thresholds=thresholds,
                    case_weights=normalized_weights)
                cache_stats["gradeCacheMisses"] = int(
                    cache_stats.get("gradeCacheMisses", 0)) + 1
                cache_stats["regradesWithoutRefitCount"] = int(
                    cache_stats.get("regradesWithoutRefitCount", 0)) + 1
                grade_cache[grade_cache_key] = copy.deepcopy(evaluation)
            evaluation.update({
                "fold": int(fold),
                "blockId": cohort.get("blockId"),
                "thresholds": thresholds,
                "labelEvidenceSha256": cohort[
                    "selectedLabelEvidenceSha256"],
                "predictionArtifact": _compact_prediction_artifact(meta),
                "gradeCacheKey": grade_cache_key,
                "matchedCohort": {
                    "caseCount": cohort["caseCount"],
                    "outcomeCount": cohort["outcomeCount"],
                    "weightSum": cohort["weightSum"],
                    "caseIdsSha256": _canonical_sha256(matched_case_ids),
                    "outcomeIdsSha256": _canonical_sha256(
                        cohort["matchedOutcomeIds"]),
                },
            })
            fold_evaluations[str(fold)] = evaluation
            fold_metrics[str(fold)] = evaluation.get("metrics")
            selected_case_ids_by_fold[str(fold)] = list(
                evaluation.get("selectedCaseIds") or [])
            selected_outcome_ids_by_fold[str(fold)] = list(
                evaluation.get("selectedOutcomeIds") or [])
            fold_weight = float(evaluation.get("weightSum") or 0.0)
            if fold_weight > 0:
                earlier_evaluated.append(int(fold))
                weight_sum += fold_weight
                if evaluation["metrics"].get("crps") is not None:
                    crps_numerator += fold_weight * float(
                        evaluation["metrics"]["crps"])
                if evaluation["metrics"].get("strictBeatBrier") is not None:
                    brier_numerator += fold_weight * float(
                        evaluation["metrics"]["strictBeatBrier"])
                    brier_denominator += fold_weight
                else:
                    brier_denominator += fold_weight
        crps = (crps_numerator / weight_sum) if weight_sum > 0 else None
        brier = (brier_numerator / brier_denominator
                 if weight_sum > 0 and brier_denominator > 0 else None)
        selected_case_ids = sorted({
            cid for ids in selected_case_ids_by_fold.values() for cid in ids})
        selected_outcome_ids = sorted({
            oid for ids in selected_outcome_ids_by_fold.values()
            for oid in ids})
        summary = {
            "config": dict(config),
            "gridIndex": grid_index,
            "earlierFoldsEvaluated": earlier_evaluated,
            "weightSum": float(weight_sum),
            "weightedCrps": crps,
            "weightedStrictBeatBrier": brier,
            "foldMetrics": fold_metrics,
            "foldEvaluations": fold_evaluations,
            "selectedCaseIds": selected_case_ids,
            "selectedOutcomeIds": selected_outcome_ids,
            "selectedCaseIdsByFold": selected_case_ids_by_fold,
            "selectedOutcomeIdsByFold": selected_outcome_ids_by_fold,
            "matchedCohortByFold": {
                str(fold): {
                    "caseCount": fold_cohorts[fold]["caseCount"],
                    "outcomeCount": fold_cohorts[fold]["outcomeCount"],
                    "weightSum": fold_cohorts[fold]["weightSum"],
                    "caseIdsSha256": _canonical_sha256(
                        fold_cohorts[fold]["matchedCaseIds"]),
                    "outcomeIdsSha256": _canonical_sha256(
                        fold_cohorts[fold]["matchedOutcomeIds"]),
                    "selectedLabelEvidenceSha256": fold_cohorts[fold][
                        "selectedLabelEvidenceSha256"],
                }
                for fold in earlier
            },
        }
        per_config.append(summary)
        if crps is not None and math.isfinite(crps):
            selected_entries.append((
                float(crps),
                float(brier if brier is not None else float("inf")),
                grid_index, config, summary))
    # Aggregate selected label evidence across folds.
    selected_records_all = []
    for fold in earlier:
        selected_records_all.extend(
            fold_cohorts[fold]["selectedLabelRecords"])
    max_label_availability = None
    for record in selected_records_all:
        available = record.get("labelAvailableAt")
        if available not in (None, ""):
            if max_label_availability is None or replay.parse_timestamp(
                    available) > replay.parse_timestamp(max_label_availability):
                max_label_availability = available
    allowed_dt = replay.parse_timestamp(
        cutoff_info.get("latestAllowedInputAvailability")
        or cutoff_info["boundary"])
    if max_label_availability is not None and replay.parse_timestamp(
            max_label_availability) > allowed_dt:
        raise ValueError(
            "selected forest tuning label availability exceeds cutoff: "
            f"max={max_label_availability} cutoff={cutoff_info['value']}")
    revision_pairs = sorted({
        (record.get("labelRevisionId"), record.get("labelRevisionHash"))
        for record in selected_records_all
        if record.get("labelRevisionId") is not None})
    earlier_outcome_ids = sorted({
        oid for fold in earlier
        for oid in fold_cohorts[fold]["allEarlierFoldOutcomeIds"]})
    all_selected_case_ids = sorted({
        cid for summary in per_config for cid in summary["selectedCaseIds"]})
    all_selected_outcome_ids = sorted({
        oid for summary in per_config for oid in summary["selectedOutcomeIds"]})
    prediction_artifacts_sorted = sorted(
        prediction_artifacts,
        key=lambda item: (int(item.get("fold", 0)),
                          list(item.get("configKey") or [])))
    all_fit_verified = bool(earlier) and bool(all_fit_verified) and all(
        all_fit_verified)
    all_predictions_verified = bool(earlier) and bool(
        all_predictions_verified) and all(all_predictions_verified)
    all_labels_verified = bool(earlier) and bool(
        all_labels_authoritative) and all(all_labels_authoritative)
    all_fits_authoritative = bool(earlier) and bool(fit_evidence_all) and all(
        entry.get("fitManifestAuthoritative") is True
        for entry in fit_evidence_all)
    all_fits_schema_valid = bool(earlier) and bool(fit_evidence_all) and all(
        entry.get("fitSchemaValid") is True for entry in fit_evidence_all)
    local_blockers_list = sorted(local_authority_blockers)
    ignored_assertions = sorted(set(
        ignored_boolean_assertions
        + list(disposition.get("ignoredCallerBooleanAssertions") or [])
        + list(disposition.get("ignoredBooleanAuthorityAssertions") or [])))
    if ignored_assertions and "argument_boolean_authority_assertion_ignored" \
            not in local_blockers_list:
        local_blockers_list = sorted(set(
            local_blockers_list
            + ["argument_boolean_authority_assertion_ignored"]))
    outer_authoritative = bool(disposition.get("authoritativeEligible"))
    authoritative_selection = bool(
        outer_authoritative
        and earlier
        and selected_entries
        and not local_blockers_list
        and all_fit_verified
        and all_predictions_verified
        and all_labels_verified
        and all_fits_authoritative
        and all_fits_schema_valid)
    if require_authoritative and earlier and not authoritative_selection:
        raise ValueError(
            "authoritative forest tuning selection rejected: producing fits/"
            "cached distributions/label revisions are not all independently "
            "verified authoritative evidence; blockers="
            f"{local_blockers_list}")
    raw_evidence_kind = disposition.get("evidenceKind")
    effective_kind = raw_evidence_kind
    if str(raw_evidence_kind or "").casefold() == "real" \
            and not authoritative_selection:
        effective_kind = "unverified_real_claim"
    synthetic_only_effective = bool(
        disposition.get("syntheticOnly")
        or effective_kind in _FIXTURE_EVIDENCE_KINDS)
    fixture_only_effective = bool(
        disposition.get("fixtureOnly")
        or effective_kind in _FIXTURE_EVIDENCE_KINDS)
    diagnostic_only_effective = not authoritative_selection
    not_real_effective = not authoritative_selection
    evidence_blockers = sorted(dict.fromkeys(
        list(disposition.get("blockerCodes") or [])
        + local_blockers_list))
    prediction_validation_summary = {
        "verificationVersion": FOREST_TUNING_VERIFICATION_VERSION,
        "fitManifestEvidenceVersion": FOREST_PREDICTION_FIT_EVIDENCE_VERSION,
        "allProducingFitsAuthoritative": bool(all_fits_authoritative),
        "allProducingFitSourcesVerified": bool(all_fit_verified),
        "allProductionFitsSchemaValid": bool(all_fits_schema_valid),
        "allCachedDistributionsVerified": bool(all_predictions_verified),
        "allSelectedLabelsAuthoritative": bool(all_labels_verified),
        "authorityReasons": list(local_blockers_list),
        "invalidPredictionReasons": dict(sorted(
            all_prediction_invalid_reasons.items())),
        "invalidLabelReasons": dict(sorted(all_label_invalid_reasons.items())),
        "fitEvidence": copy.deepcopy(fit_evidence_all),
        "fitManifests": [{
            "fold": entry.get("fold"),
            "blockId": entry.get("blockId"),
            "configKey": list(entry.get("configKey") or []),
            "fitId": entry.get("fitId"),
            "fitManifestSha256": entry.get("fitManifestSha256"),
            "fitManifestAuthoritative": entry.get("fitManifestAuthoritative"),
            "fitInformationCutoff": entry.get("fitInformationCutoff"),
            "trainingCutoff": entry.get("trainingCutoff"),
            "fitMaxInputAvailability": entry.get("fitMaxInputAvailability"),
            "trainingOutcomeIds": list(entry.get("trainingOutcomeIds") or []),
            "trainingOutcomeIdsSha256":
                entry.get("trainingOutcomeIdsSha256"),
            "fitVerification": entry.get("fitVerification"),
            "predictionVerification": entry.get("predictionVerification"),
            "chronologyChecks": entry.get("chronologyChecks"),
        } for entry in fit_evidence_all],
    }
    label_evidence = {
        "version": FOREST_TUNING_LABEL_VERSION,
        "verificationVersion": FOREST_TUNING_VERIFICATION_VERSION,
        "predictionFitEvidenceVersion":
            FOREST_PREDICTION_FIT_EVIDENCE_VERSION,
        "cutoff": copy.deepcopy(cutoff_info),
        "earliestEvaluatedOrigin": origin_iso,
        "targetBlockId": target_block_id,
        "targetFitFold": target_fit_fold,
        "evidenceKind": effective_kind,
        "syntheticOnly": synthetic_only_effective,
        "notRealEvidence": not_real_effective,
        "diagnosticOnly": diagnostic_only_effective,
        "authoritativeEligible": bool(authoritative_selection),
        "realEvidenceBound": bool(authoritative_selection),
        "maxLabelAvailability": max_label_availability,
        "maxLabelAvailabilitySource": (
            "max_selected_eligible_label_revision_available_at"
            if max_label_availability is not None else None),
        "maxLabelAvailabilityEvidenceQuality": (
            "recorded_observation" if max_label_availability is not None else None),
        "maxInputAvailability": max_input_availability,
        "maxInputAvailabilitySource": (
            "max_earlier_fold_fit_manifest_max_input_availability"
            if max_input_availability is not None else None),
        "selectedLabelEvidenceSha256": selected_label_evidence_sha,
        "selectedCaseIds": all_selected_case_ids,
        "selectedOutcomeIds": all_selected_outcome_ids,
        "revisionIds": [pair[0] for pair in revision_pairs],
        "revisionHashes": [pair[1] for pair in revision_pairs],
        "revisionIdentities": [
            {"revisionId": pair[0], "revisionHash": pair[1]}
            for pair in revision_pairs],
        "byFold": {
            str(fold): copy.deepcopy(fold_cohorts[fold])
            for fold in earlier},
        "fitEvidence": copy.deepcopy(fit_evidence_all),
        "predictionValidation": copy.deepcopy(prediction_validation_summary),
        "predictionArtifacts": prediction_artifacts_sorted,
        "earlierFoldOutcomeIds": earlier_outcome_ids,
        "authorityReasons": list(local_blockers_list),
        "invalidPredictionReasons": dict(sorted(
            all_prediction_invalid_reasons.items())),
        "invalidLabelReasons": dict(sorted(all_label_invalid_reasons.items())),
        "ignoredCallerBooleanAssertions": ignored_assertions,
        "predictionCacheRootSupplied": bool(
            prediction_artifact_root not in (None, "")),
        "pathValidationPolicy": (
            "relative prediction cache paths verified against supplied root; "
            "fit artifact paths/digests verified at load/export consumers"),
    }
    if selected_entries:
        selected_entries.sort(key=lambda item: (item[0], item[1], item[2]))
        best = selected_entries[0]
        selection = {
            "tuningEvidenceVersion": FOREST_TUNING_EVIDENCE_VERSION,
            "labelCutoffVersion": FOREST_TUNING_LABEL_VERSION,
            "predictionCacheVersion": FOREST_TUNING_PREDICTION_VERSION,
            "cutoffBoundLedger": True,
            "targetBlockId": target_block_id,
            "targetFitFold": target_fit_fold,
            "eligibleEarlierFoldNumbers": earlier,
            "targetBlockCutoff": cutoff_info["value"],
            "targetBlockCutoffBoundary": cutoff_info["boundary"],
            "targetBlockCutoffSemantics": cutoff_info["semantics"],
            "targetBlockCutoffDateOnly": bool(cutoff_info.get("dateOnly")),
            "targetBlockCutoffLatestIncludedDate": cutoff_info.get(
                "latestIncludedDate"),
            "targetValidationOrigin": origin_iso,
            "targetValidationStart": (
                str(target_validation_start)[:10]
                if target_validation_start not in (None, "") else None),
            "targetValidationEnd": (
                str(target_validation_end)[:10]
                if target_validation_end not in (None, "") else None),
            "cutoffStrictlyBeforeEarliestEvaluatedOrigin": True,
            "evidenceKind": disposition.get("evidenceKind"),
            "syntheticOnly": bool(disposition.get("syntheticOnly")),
            "notRealEvidence": bool(disposition.get("notRealEvidence")),
            "fixtureOnly": bool(disposition.get("fixtureOnly")),
            "diagnosticOnly": bool(disposition.get("diagnosticOnly")),
            "authoritativeEligible": bool(
                disposition.get("authoritativeEligible")),
            "realEvidenceBound": bool(
                disposition.get("realEvidenceBound")),
            "activationAllowed": False,
            "defaultModelUnchanged": True,
            "evidenceBlockers": list(disposition.get("blockerCodes") or []),
            "evidenceDisposition": _compact_evidence_disposition(disposition),
            "selectionSource": "grid_selected_on_earlier_folds",
            "selectedConfig": dict(best[3]),
            "selectedWeightedCrps": best[0],
            "selectedWeightedStrictBeatBrier": best[1],
            "selectedGridIndex": best[2],
            "earlierFoldsUsed": best[4]["earlierFoldsEvaluated"],
            "perConfigEarlierMetrics": per_config,
            "labelEvidence": label_evidence,
            "selectedCaseIds": best[4]["selectedCaseIds"],
            "selectedOutcomeIds": best[4]["selectedOutcomeIds"],
            "blocker": None,
        }
    else:
        if not earlier:
            blocker = "no_earlier_eligible_validation_folds_for_tuning"
        else:
            reasons = Counter()
            for fold in earlier:
                reasons.update(
                    fold_cohorts[fold].get("excludedReasonCounts") or {})
                for label in fold_label_resolutions[fold][
                        "labelsByCase"].values():
                    if not label.get("eligibleForTuning"):
                        reasons[str(label.get("eligibilityReason")
                                    or label.get("labelEligibility")
                                    or "label_not_eligible")] += 1
            if reasons and all(
                    "frozen_revision_store_unavailable" in key
                    for key in reasons):
                blocker = (
                    "frozen_revision_store_unavailable_for_cutoff_bound_label_evidence")
            elif any("future_after_fit_cutoff" in key
                     or "label_revision_not_known_at_cutoff" in key
                     for key in reasons):
                blocker = "no_earlier_retained_labels_known_at_cutoff"
            elif any("missing_label_timestamp" in key
                     or "non_authoritative_label_revision" in key
                     for key in reasons):
                blocker = "no_earlier_authoritative_timestamped_labels_at_cutoff"
            else:
                blocker = (
                    "earlier_folds_have_no_eligible_matched_labels_known_at_cutoff")
        selection = {
            "tuningEvidenceVersion": FOREST_TUNING_EVIDENCE_VERSION,
            "labelCutoffVersion": FOREST_TUNING_LABEL_VERSION,
            "predictionCacheVersion": FOREST_TUNING_PREDICTION_VERSION,
            "cutoffBoundLedger": True,
            "targetBlockId": target_block_id,
            "targetFitFold": target_fit_fold,
            "eligibleEarlierFoldNumbers": earlier,
            "targetBlockCutoff": cutoff_info["value"],
            "targetBlockCutoffBoundary": cutoff_info["boundary"],
            "targetBlockCutoffSemantics": cutoff_info["semantics"],
            "targetBlockCutoffDateOnly": bool(cutoff_info.get("dateOnly")),
            "targetBlockCutoffLatestIncludedDate": cutoff_info.get(
                "latestIncludedDate"),
            "targetValidationOrigin": origin_iso,
            "targetValidationStart": (
                str(target_validation_start)[:10]
                if target_validation_start not in (None, "") else None),
            "targetValidationEnd": (
                str(target_validation_end)[:10]
                if target_validation_end not in (None, "") else None),
            "cutoffStrictlyBeforeEarliestEvaluatedOrigin": True,
            "evidenceKind": disposition.get("evidenceKind"),
            "syntheticOnly": bool(disposition.get("syntheticOnly")),
            "notRealEvidence": bool(disposition.get("notRealEvidence")),
            "fixtureOnly": bool(disposition.get("fixtureOnly")),
            "diagnosticOnly": bool(disposition.get("diagnosticOnly")),
            "authoritativeEligible": bool(
                disposition.get("authoritativeEligible")),
            "realEvidenceBound": bool(
                disposition.get("realEvidenceBound")),
            "activationAllowed": False,
            "defaultModelUnchanged": True,
            "evidenceBlockers": list(disposition.get("blockerCodes") or []),
            "evidenceDisposition": _compact_evidence_disposition(disposition),
            "selectionSource": "predeclared_default_no_earlier_evidence",
            "selectedConfig": dict(PREDECLARED_DEFAULT_CONFIG),
            "selectedWeightedCrps": None,
            "selectedWeightedStrictBeatBrier": None,
            "selectedGridIndex": None,
            "earlierFoldsUsed": [],
            "perConfigEarlierMetrics": per_config,
            "labelEvidence": label_evidence,
            "selectedCaseIds": [],
            "selectedOutcomeIds": [],
            "blocker": blocker,
        }
    prediction_evidence_sha = _canonical_sha256(prediction_artifacts_sorted)
    revision_hashes_by_outcome = defaultdict(set)
    for record in selected_records_all:
        if record.get("outcomeId") and record.get("labelRevisionHash"):
            revision_hashes_by_outcome[str(record["outcomeId"])].add(
                str(record["labelRevisionHash"]))
    validation_start_raw = selection.get("targetValidationStart")
    if validation_start_raw not in (None, ""):
        source_through_date = (
            date.fromisoformat(str(validation_start_raw)[:10])
            - timedelta(days=1)).isoformat()
    else:
        source_through_date = cutoff_info.get("latestIncludedDate")
    effective_disposition = copy.deepcopy(disposition)
    effective_disposition.update({
        "evidenceKind": effective_kind,
        "syntheticOnly": synthetic_only_effective,
        "notRealEvidence": not_real_effective,
        "fixtureOnly": fixture_only_effective,
        "diagnosticOnly": diagnostic_only_effective,
        "authoritativeEligible": bool(authoritative_selection),
        "realEvidenceBound": bool(authoritative_selection),
        "blockerCodes": list(evidence_blockers),
        "ignoredCallerBooleanAssertions": ignored_assertions,
        "ignoredBooleanAuthorityAssertions": ignored_assertions,
    })
    selection.update({
        "evidenceVersion": FOREST_TUNING_EVIDENCE_VERSION,
        "verificationVersion": FOREST_TUNING_VERIFICATION_VERSION,
        "predictionFitEvidenceVersion":
            FOREST_PREDICTION_FIT_EVIDENCE_VERSION,
        "evidenceKind": effective_kind,
        "syntheticOnly": synthetic_only_effective,
        "notRealEvidence": not_real_effective,
        "fixtureOnly": fixture_only_effective,
        "diagnosticOnly": diagnostic_only_effective,
        "authoritativeEligible": bool(authoritative_selection),
        "realEvidenceBound": bool(authoritative_selection),
        "evidenceBlockers": list(evidence_blockers),
        "evidenceDisposition": _compact_evidence_disposition(
            effective_disposition),
        "sourceThroughDate": source_through_date,
        "sourceInformationCutoff": cutoff_info["value"],
        "sourceInformationCutoffBoundary": cutoff_info["boundary"],
        "sourceInformationCutoffSemantics": cutoff_info["semantics"],
        "sourceInformationCutoffDateOnly": bool(
            cutoff_info.get("dateOnly")),
        "sourceInformationCutoffSource": (
            "derived_before_earliest_evaluated_origin"
            if cutoff_info.get("derivedFromEarliestEvaluatedOrigin")
            else "explicit_target_block_fit_cutoff"),
        "sourceFolds": earlier,
        "sourceCaseIdsExact": list(selection.get("selectedCaseIds") or []),
        "sourceOutcomeIdsExact": list(
            selection.get("selectedOutcomeIds") or []),
        "sourceCaseCount": len(selection.get("selectedCaseIds") or []),
        "sourceOutcomeCount": len(
            selection.get("selectedOutcomeIds") or []),
        "sourceLabelEvidenceSha256": selected_label_evidence_sha,
        "sourceLabelRevisionIds": [pair[0] for pair in revision_pairs],
        "sourceLabelRevisionHashesByOutcome": {
            oid: sorted(hashes)
            for oid, hashes in sorted(revision_hashes_by_outcome.items())},
        "maxConsumedLabelAvailableAt": max_label_availability,
        "maxConsumedLabelAvailableAtSource": (
            "max_selected_eligible_label_revision_available_at"
            if max_label_availability is not None else None),
        "weightNormalization": {
            "rule": ("normalize repeated-origin case weights to sum to one "
                     "per selected outcome after label/prediction filtering"),
            "normalizedPerOutcome": True,
        },
        "authoritativeTuningEvidence": bool(authoritative_selection),
        "authorityBlockers": list(local_blockers_list),
        "invalidPredictionReasons": dict(sorted(
            all_prediction_invalid_reasons.items())),
        "invalidLabelReasons": dict(sorted(all_label_invalid_reasons.items())),
        "ignoredCallerBooleanAssertions": ignored_assertions,
        "fitEvidence": copy.deepcopy(fit_evidence_all),
        "predictionValidation": copy.deepcopy(prediction_validation_summary),
        "allProducingFitsValidated": bool(
            all_fits_authoritative and all_fit_verified
            and all_fits_schema_valid),
        "allCachedDistributionsVerified": bool(all_predictions_verified),
        "allLabelsAuthoritative": bool(all_labels_verified),
        "predictionEvidence": {
            "version": FOREST_TUNING_PREDICTION_VERSION,
            "predictionFitEvidenceVersion":
                FOREST_PREDICTION_FIT_EVIDENCE_VERSION,
            "verificationVersion": FOREST_TUNING_VERIFICATION_VERSION,
            "predictionArtifacts": prediction_artifacts_sorted,
            "predictionEvidenceSha256": prediction_evidence_sha,
            "predictionBasis": (
                "retrospective_earlier_fold_oof_reconstruction_not_issued_"
                "historical_forecast"),
            "issuedHistoricalForecast": False,
        },
        "predictionEvidenceSha256": prediction_evidence_sha,
        "predictionBasis": (
            "retrospective_earlier_fold_oof_reconstruction_not_issued_"
            "historical_forecast"),
        "issuedHistoricalForecast": False,
    })
    selection["tuningEvidenceSha256"] = _selection_evidence_sha256(selection)
    selection["tuningSelectionId"] = (
        f"forest-tuning-selection:{selection['tuningEvidenceSha256'][:16]}")
    validate_forest_tuning_evidence(
        selection, target_block_id=target_block_id,
        target_fit_fold=target_fit_fold,
        target_validation_origin=origin_iso,
        expected_target_block_cutoff=cutoff_info["value"],
        target_evaluated_outcome_ids=target_outcome_ids,
        require_authoritative=bool(require_authoritative),
        prediction_artifact_root=prediction_artifact_root,
        source_verifier=source_verifier, fit_verifier=fit_verifier,
        prediction_verifier=prediction_verifier,
        label_verifier=label_verifier)
    tuning.setdefault("_selectionCache", {})[
        (target_block_id, int(target_fit_fold), cutoff_info["value"])] = \
        copy.deepcopy(selection)
    return selection


def validate_forest_tuning_evidence(
        selection, *, target_block_id=None, target_fit_fold=None,
        target_validation_origin=None, expected_target_block_cutoff=None,
        target_evaluated_outcome_ids=None, require_authoritative=False,
        prediction_artifact_root=None, expected_sha256=None,
        source_verifier=None, fit_verifier=None, prediction_verifier=None,
        label_verifier=None):
    """Validate a cutoff-bound forest tuning selection at a consumer."""
    if not isinstance(selection, dict):
        raise ValueError("forest tuning evidence must be a mapping")
    if selection.get("tuningEvidenceVersion") != FOREST_TUNING_EVIDENCE_VERSION:
        raise ValueError(
            "unsupported/stale forest tuning evidence version; cutoff-bound "
            "ledger required")
    if selection.get("cutoffBoundLedger") is not True:
        raise ValueError(
            "forest tuning evidence missing cutoff-bound prediction/label ledger")
    recorded_hash = selection.get("tuningEvidenceSha256")
    computed_hash = _selection_evidence_sha256(selection)
    if recorded_hash != computed_hash:
        raise ValueError(
            "forest tuning evidence digest mismatch (tampered selection ledger)")
    selection_id = selection.get("tuningSelectionId")
    if selection_id is not None and str(selection_id) != (
            f"forest-tuning-selection:{str(computed_hash)[:16]}"):
        raise ValueError("forest tuning selectionId disagrees with evidence hash")
    if expected_sha256 not in (None, "") and str(expected_sha256) != str(
            recorded_hash):
        raise ValueError("forest tuning evidence does not match expected sha256")
    if selection.get("evidenceVersion") != FOREST_TUNING_EVIDENCE_VERSION:
        raise ValueError("forest tuning evidenceVersion mismatch")
    if selection.get("sourceInformationCutoff") != selection.get(
            "targetBlockCutoff"):
        raise ValueError("forest tuning sourceInformationCutoff mismatch")
    if selection.get("sourceFolds") != selection.get(
            "eligibleEarlierFoldNumbers"):
        raise ValueError("forest tuning sourceFolds mismatch")
    if selection.get("sourceLabelEvidenceSha256") != (
            selection.get("labelEvidence") or {}).get(
                "selectedLabelEvidenceSha256"):
        raise ValueError("forest tuning sourceLabelEvidenceSha256 mismatch")
    if selection.get("maxConsumedLabelAvailableAt") != (
            selection.get("labelEvidence") or {}).get("maxLabelAvailability"):
        raise ValueError("forest tuning maxConsumedLabelAvailableAt mismatch")
    prediction_evidence = selection.get("predictionEvidence") or {}
    if selection.get("predictionEvidenceSha256") != (
            prediction_evidence.get("predictionEvidenceSha256")
            or _canonical_sha256(
                (selection.get("labelEvidence") or {}).get(
                    "predictionArtifacts") or [])):
        raise ValueError("forest tuning predictionEvidenceSha256 mismatch")
    if selection.get("issuedHistoricalForecast") is not False:
        raise ValueError(
            "forest tuning evidence must declare issuedHistoricalForecast=false")
    if target_block_id is not None and str(selection.get("targetBlockId")) != str(
            target_block_id):
        raise ValueError("forest tuning evidence targetBlockId mismatch")
    if target_fit_fold is not None and int(selection.get("targetFitFold", -1)) != int(
            target_fit_fold):
        raise ValueError("forest tuning evidence targetFitFold mismatch")
    origin_raw = selection.get("targetValidationOrigin")
    if origin_raw in (None, ""):
        raise ValueError("forest tuning evidence missing targetValidationOrigin")
    origin_iso = replay.canonical_origin(
        origin_raw, context="forest tuning evidence validation origin")
    if target_validation_origin not in (None, ""):
        expected_origin = replay.canonical_origin(
            target_validation_origin,
            context="expected forest tuning validation origin")
        if replay.parse_timestamp(origin_iso) != replay.parse_timestamp(
                expected_origin):
            raise ValueError(
                "forest tuning evidence targetValidationOrigin mismatch")
    cutoff_res = replay.resolve_cutoff(
        selection.get("targetBlockCutoff"),
        label="forest tuning evidence cutoff")
    if replay.parse_timestamp(cutoff_res["boundary"]) >= replay.parse_timestamp(
            origin_iso):
        raise ValueError(
            "forest tuning evidence cutoff is not strictly before earliest "
            "evaluated origin")
    if str(cutoff_res["value"]) != str(selection.get("targetBlockCutoff")):
        raise ValueError("forest tuning evidence cutoff normalization mismatch")
    if expected_target_block_cutoff not in (None, ""):
        expected_cut = replay.resolve_cutoff(
            expected_target_block_cutoff,
            label="expected forest tuning cutoff")
        if replay.parse_timestamp(expected_cut["boundary"]) != replay.parse_timestamp(
                cutoff_res["boundary"]):
            raise ValueError("forest tuning evidence cutoff mismatch")
    if selection.get("cutoffStrictlyBeforeEarliestEvaluatedOrigin") is not True:
        raise ValueError("forest tuning evidence does not assert strict cutoff")
    target_fold = int(selection.get("targetFitFold", -1))
    earlier = sorted(int(item) for item in selection.get(
        "eligibleEarlierFoldNumbers") or [])
    if target_fold > 0 and any(fold >= target_fold for fold in earlier):
        raise ValueError(
            "forest tuning evidence includes non-earlier fold metrics")
    label_evidence = selection.get("labelEvidence")
    if not isinstance(label_evidence, dict):
        raise ValueError("forest tuning evidence missing labelEvidence ledger")
    if label_evidence.get("version") != FOREST_TUNING_LABEL_VERSION:
        raise ValueError("unsupported forest tuning label evidence version")
    if label_evidence.get("selectedLabelEvidenceSha256") in (None, ""):
        raise ValueError(
            "forest tuning labelEvidence missing selectedLabelEvidenceSha256")
    max_label = label_evidence.get("maxLabelAvailability")
    if max_label not in (None, ""):
        allowed_dt = replay.parse_timestamp(
            cutoff_res.get("latestAllowedInputAvailability")
            or cutoff_res["boundary"])
        if replay.parse_timestamp(max_label) > allowed_dt:
            raise ValueError(
                "forest tuning label availability exceeds selecting cutoff")
        if replay.parse_timestamp(max_label) >= replay.parse_timestamp(origin_iso):
            raise ValueError(
                "forest tuning label availability not strictly before target origin")
    by_fold = label_evidence.get("byFold")
    if not isinstance(by_fold, dict):
        raise ValueError("forest tuning labelEvidence missing byFold")
    selected_outcome_ids = set(str(item) for item in (
        label_evidence.get("selectedOutcomeIds") or []))
    earlier_outcome_ids = set(str(item) for item in (
        label_evidence.get("earlierFoldOutcomeIds") or []))
    active_fit_verifier = _resolve_evidence_verifier(
        "producing_fit", source_verifier=source_verifier,
        fit_verifier=fit_verifier)
    active_prediction_verifier = _resolve_evidence_verifier(
        "cached_prediction_distribution", source_verifier=source_verifier,
        prediction_verifier=prediction_verifier)
    active_label_verifier = _resolve_evidence_verifier(
        "tuning_label_revision", source_verifier=source_verifier,
        label_verifier=label_verifier)
    claims_authority = bool(
        require_authoritative or selection.get("authoritativeEligible")
        or selection.get("authoritativeTuningEvidence")
        or selection.get("realEvidenceBound"))
    for fold_key, cohort in by_fold.items():
        if int(fold_key) not in earlier:
            raise ValueError(
                "forest tuning label ledger includes unexpected fold "
                f"{fold_key}")
        for record in cohort.get("selectedLabelRecords") or []:
            required_fields = ["caseId", "outcomeId", "labelValue",
                               "normalizedWeight"]
            if claims_authority or record.get("labelAuthoritative"):
                required_fields.extend([
                    "labelRevisionId", "labelRevisionHash",
                    "labelAvailableAt"])
            for field in required_fields:
                if record.get(field) in (None, ""):
                    raise ValueError(
                        "selected tuning label record missing "
                        f"{field} for fold {fold_key}")
            if str(record.get("outcomeId")) not in selected_outcome_ids:
                raise ValueError(
                    "selected label record outcome not in selectedOutcomeIds")
        for record in cohort.get("selectedLabelRecords") or []:
            if record.get("labelAvailableAt") not in (None, "") and \
                    replay.parse_timestamp(record["labelAvailableAt"]) > \
                    replay.parse_timestamp(cutoff_res["boundary"]):
                # Date-only cutoffs use latestAllowedInputAvailability.
                allowed_dt = replay.parse_timestamp(
                    cutoff_res.get("latestAllowedInputAvailability")
                    or cutoff_res["boundary"])
                if replay.parse_timestamp(record["labelAvailableAt"]) > allowed_dt:
                    raise ValueError(
                        "selected tuning label record availability exceeds cutoff")
        total_weight = sum(float(record.get("normalizedWeight") or 0.0)
                           for record in cohort.get("selectedLabelRecords") or [])
        if total_weight > 0 and abs(total_weight - float(
                cohort.get("outcomeCount") or 0)) > 1e-4:
            raise ValueError(
                "normalized tuning weights do not sum to one per matched outcome")
    if target_evaluated_outcome_ids is not None:
        evaluated = {str(item) for item in target_evaluated_outcome_ids}
        overlap = sorted((selected_outcome_ids | earlier_outcome_ids) & evaluated)
        if overlap:
            raise ValueError(
                "forest tuning earlier evaluated outcomes overlap target block "
                f"evaluated outcomes: {overlap[:3]}")
    target_dates = []
    for cohort in by_fold.values():
        for record in cohort.get("selectedLabelRecords") or []:
            if record.get("targetDate"):
                target_dates.append(str(record["targetDate"])[:10])
    target_start = selection.get("targetValidationStart")
    if target_start not in (None, ""):
        overlapping = [day for day in target_dates if day >= str(target_start)[:10]]
        if overlapping:
            raise ValueError(
                "forest tuning earlier target dates overlap target block "
                f"validation window: {sorted(set(overlapping))[:3]}")
    artifacts = label_evidence.get("predictionArtifacts")
    if not isinstance(artifacts, list) or (earlier and not artifacts):
        raise ValueError(
            "forest tuning evidence missing prediction artifact identities")
    authority_blockers = []
    fit_manifest_count = 0
    fit_verified_count = 0
    prediction_verified_count = 0
    cutoff_boundary_dt = replay.parse_timestamp(cutoff_res["boundary"])
    allowed_input_dt = replay.parse_timestamp(
        cutoff_res.get("latestAllowedInputAvailability")
        or cutoff_res["boundary"])
    for artifact in artifacts:
        validation = _validate_prediction_artifact_metadata(
            artifact, root=prediction_artifact_root,
            context="forest tuning consumer prediction artifact",
            require_authoritative=False, cutoff_info=cutoff_res)
        fold_value = int(artifact.get("fold", -1))
        if fold_value not in earlier:
            raise ValueError(
                "forest tuning prediction artifact outside earlier folds")
        fit_info = validation.get("fitInfo") or {}
        if fit_info.get("fitManifestPresent"):
            fit_manifest_count += 1
        fit_cutoff_res = validation.get("fitCutoffResolved")
        fit_max = validation.get("fitMaxInputAvailability")
        if fit_cutoff_res is not None and replay.parse_timestamp(
                fit_cutoff_res["boundary"]) > cutoff_boundary_dt:
            raise ValueError(
                "forest tuning producing fit cutoff is after selecting block "
                f"cutoff for fold {fold_value}")
        if fit_max not in (None, "") and replay.parse_timestamp(
                fit_max) > allowed_input_dt:
            raise ValueError(
                "forest tuning producing fit maxInputAvailability is after "
                f"selecting block cutoff for fold {fold_value}")
        fold_cohort = by_fold.get(str(fold_value)) or {}
        fold_outcome_ids = set(str(item) for item in (
            fold_cohort.get("allEarlierFoldOutcomeIds") or [])) | set(
                str(item) for item in (
                    fold_cohort.get("matchedOutcomeIds") or [])) | set(
                        str(item) for item in (
                            fold_cohort.get("selectedOutcomeIds") or []))
        fit_training_ids = set(str(item) for item in (
            fit_info.get("trainingOutcomeIds") or []))
        overlap = sorted(fit_training_ids & fold_outcome_ids)
        if overlap:
            raise ValueError(
                "forest tuning held-out evaluated outcome appears in producing "
                f"fit trainingOutcomeIds: {overlap[:3]}")
        fit_binding = _fit_evidence_binding(
            meta=artifact, fit_manifest=artifact.get("fitManifest"),
            fold=fold_value, block_id=artifact.get("blockId"),
            config_key=artifact.get("configKey"))
        recorded_fit = {
            "fitVerification": (
                artifact.get("fitVerification")
                if isinstance(artifact.get("fitVerification"), dict)
                else artifact.get("fitSourceVerification"))}
        fit_verification = None
        if claims_authority or active_fit_verifier is not None:
            fit_verification = _resolved_verification_or_recorded(
                recorded_fit, "fitVerification", active_fit_verifier,
                fit_binding,
                context=f"forest tuning consumer producing fit fold {fold_value}")
            if fit_verification.get("verified") is True:
                fit_verified_count += 1
        prediction_binding = _prediction_distribution_binding(artifact)
        recorded_prediction = {
            "predictionVerification": (
                artifact.get("predictionVerification")
                if isinstance(artifact.get("predictionVerification"), dict)
                else artifact.get("predictionSourceVerification"))}
        prediction_verification = None
        if active_prediction_verifier is not None or isinstance(
                artifact.get("predictionVerification"), dict) or (
                    isinstance(artifact.get("predictionSourceVerification"), dict)):
            prediction_verification = _resolved_verification_or_recorded(
                recorded_prediction, "predictionVerification",
                active_prediction_verifier, prediction_binding,
                context=(
                    f"forest tuning consumer cached distribution fold "
                    f"{fold_value}"))
        elif (artifact.get("path") not in (None, "")
              and prediction_artifact_root not in (None, "")
              and validation.get("pathVerified")):
            prediction_verification = {
                "verificationVersion": FOREST_TUNING_VERIFICATION_VERSION,
                "bindingVersion": FOREST_EVIDENCE_BINDING_VERSION,
                "bindingSha256": _canonical_sha256(prediction_binding),
                "verified": True,
                "verifier": "persisted_prediction_cache_root",
                "sourceId": str(artifact.get("path")),
                "sourceType": "persisted_prediction_cache_root",
                "independentSourceResolved": True,
                "independentVerifierCallable": None,
                "pathVerified": True,
                "errors": [],
                "reason": None,
                "basis": "persisted_cache_files_verified_against_root",
            }
        elif claims_authority:
            prediction_verification = _run_independent_verifier(
                None, prediction_binding,
                context=(
                    f"forest tuning consumer cached distribution fold "
                    f"{fold_value}"))
        if prediction_verification is not None and prediction_verification.get(
                "verified") is True:
            prediction_verified_count += 1
        if claims_authority:
            if not fit_info.get("fitManifestPresent"):
                authority_blockers.append(
                    f"prediction_fit_manifest_missing:fold_{fold_value}")
            else:
                if not fit_info.get("fitSchemaValid"):
                    authority_blockers.append(
                        f"prediction_fit_schema_invalid:fold_{fold_value}")
                if not fit_info.get("fitManifestAuthoritative"):
                    authority_blockers.append(
                        f"producing_fit_not_authoritative:fold_{fold_value}")
            if fit_verification is None or fit_verification.get(
                    "verified") is not True:
                authority_blockers.append(
                    f"producing_fit_source_unverified:fold_{fold_value}")
            if prediction_verification is None or prediction_verification.get(
                    "verified") is not True:
                authority_blockers.append(
                    f"prediction_distribution_unverified:fold_{fold_value}")
    if claims_authority:
        label_cutoff_info = label_evidence.get("cutoff")
        if not isinstance(label_cutoff_info, dict):
            label_cutoff_info = copy.deepcopy(cutoff_res)
        primary_weights = dict(mr.PRIMARY_WEIGHTS)
        for fold_key, cohort in by_fold.items():
            for record in cohort.get("selectedLabelRecords") or []:
                if record.get("authoritativeEligible") is not True \
                        or record.get("labelAuthoritative") is not True:
                    authority_blockers.append(
                        f"label_revision_not_authoritative:fold_{fold_key}")
                    continue
                binding = _label_revision_binding(
                    label_cutoff_info, primary_weights, record)
                holder = {"labelVerification": record.get("labelVerification")}
                verification = _resolved_verification_or_recorded(
                    holder, "labelVerification", active_label_verifier,
                    binding,
                    context=(
                        f"forest tuning consumer label fold {fold_key} "
                        f"case {record.get('caseId')}"))
                if verification.get("verified") is not True:
                    authority_blockers.append(
                        f"label_revision_verification_failed:fold_{fold_key}")
    if require_authoritative:
        blockers = list(authority_blockers)
        if selection.get("evidenceKind") != "real":
            blockers.append(f"evidenceKind={selection.get('evidenceKind')!r}")
        if selection.get("syntheticOnly"):
            blockers.append("syntheticOnly")
        if selection.get("notRealEvidence"):
            blockers.append("notRealEvidence")
        if selection.get("fixtureOnly"):
            blockers.append("fixtureOnly")
        if selection.get("diagnosticOnly"):
            blockers.append("diagnosticOnly")
        if selection.get("conflict"):
            blockers.append("conflict")
        if not selection.get("authoritativeEligible"):
            blockers.append("authoritativeEligible=false")
        if not selection.get("realEvidenceBound"):
            blockers.append("realEvidenceBound=false")
        if selection.get("authoritativeTuningEvidence") is not True:
            blockers.append("authoritativeTuningEvidence=false")
        if selection.get("allProducingFitsValidated") is not True:
            blockers.append("allProducingFitsValidated=false")
        if selection.get("allCachedDistributionsVerified") is not True:
            blockers.append("allCachedDistributionsVerified=false")
        if selection.get("allLabelsAuthoritative") is not True:
            blockers.append("allLabelsAuthoritative=false")
        if blockers:
            raise ValueError(
                "forest tuning evidence is not authoritative real evidence: "
                + ", ".join(blockers))
    return {
        "valid": True,
        "tuningEvidenceVersion": selection.get("tuningEvidenceVersion"),
        "verificationVersion": FOREST_TUNING_VERIFICATION_VERSION,
        "tuningEvidenceSha256": computed_hash,
        "tuningSelectionId": selection.get("tuningSelectionId"),
        "targetBlockId": selection.get("targetBlockId"),
        "targetFitFold": selection.get("targetFitFold"),
        "eligibleEarlierFoldNumbers": earlier,
        "targetBlockCutoff": cutoff_res["value"],
        "targetValidationOrigin": origin_iso,
        "cutoffStrictlyBeforeEarliestEvaluatedOrigin": True,
        "selectedOutcomeCount": len(selected_outcome_ids),
        "selectedCaseCount": len(label_evidence.get("selectedCaseIds") or []),
        "revisionIdentityCount": len(label_evidence.get("revisionIdentities") or []),
        "maxLabelAvailability": max_label,
        "maxInputAvailability": label_evidence.get("maxInputAvailability"),
        "predictionArtifactCount": len(artifacts),
        "fitManifestCount": fit_manifest_count,
        "fitVerifiedCount": fit_verified_count,
        "predictionVerifiedCount": prediction_verified_count,
        "producingFitsVerified": bool(
            artifacts and fit_verified_count == len(artifacts)),
        "cachedDistributionsVerified": bool(
            artifacts and prediction_verified_count == len(artifacts)),
        "authorityBlockers": sorted(set(authority_blockers)),
        "authoritativeEligible": bool(selection.get("authoritativeEligible")),
        "diagnosticOnly": bool(selection.get("diagnosticOnly")),
        "evidenceKind": selection.get("evidenceKind"),
    }


def validate_fit_manifest_tuning_evidence(
        fit_manifest, *, selection=None, prediction_artifact_root=None,
        target_block_id=None, target_fit_fold=None,
        target_validation_origin=None, target_evaluated_outcome_ids=None,
        require_authoritative=False, source_verifier=None, fit_verifier=None,
        prediction_verifier=None, label_verifier=None):
    """Validate tuning evidence embedded in a fit artifact manifest."""
    if not isinstance(fit_manifest, dict):
        raise ValueError("fit manifest must be a mapping")
    embedded = fit_manifest.get("tuningSelection")
    if not isinstance(embedded, dict):
        raise ValueError(
            "fit manifest missing cutoff-bound tuningSelection evidence ledger")
    selected = selection if isinstance(selection, dict) else embedded
    if _canonical_sha256(embedded) != _canonical_sha256(selected):
        raise ValueError(
            "fit manifest tuningSelection does not match selected evidence")
    validation = validate_forest_tuning_evidence(
        selected, target_block_id=target_block_id,
        target_fit_fold=target_fit_fold,
        target_validation_origin=target_validation_origin,
        target_evaluated_outcome_ids=target_evaluated_outcome_ids,
        require_authoritative=require_authoritative,
        prediction_artifact_root=prediction_artifact_root,
        source_verifier=source_verifier, fit_verifier=fit_verifier,
        prediction_verifier=prediction_verifier,
        label_verifier=label_verifier)
    selection_hash = validation["tuningEvidenceSha256"]
    checks = {
        "tuningSelectionSha256": selection_hash,
        "tuningSelectionEvidenceVersion": FOREST_TUNING_EVIDENCE_VERSION,
        "tuningSelectionId": selected.get("tuningSelectionId"),
        "tuningInformationCutoff": selected.get("targetBlockCutoff"),
        "tuningSourceThroughDate": selected.get("sourceThroughDate"),
        "tuningMaxConsumedLabelAvailableAt": (
            selected.get("labelEvidence") or {}).get("maxLabelAvailability"),
        "tuningSourceLabelEvidenceSha256": selected.get(
            "sourceLabelEvidenceSha256"),
        "tuningPredictionEvidenceSha256": selected.get(
            "predictionEvidenceSha256"),
        "maxConsumedLabelAvailableAt": selected.get(
            "maxConsumedLabelAvailableAt"),
        "tuningSelectionLabelCutoff": selected.get("targetBlockCutoff"),
        "tuningSelectionValidationOrigin": selected.get(
            "targetValidationOrigin"),
        "tuningSelectionLabelEvidenceSha256": (
            selected.get("labelEvidence") or {}).get(
                "selectedLabelEvidenceSha256"),
        "tuningSelectionMaxLabelAvailability": (
            selected.get("labelEvidence") or {}).get("maxLabelAvailability"),
        "tuningSelectionAuthoritativeEligible": bool(
            selected.get("authoritativeEligible")),
        "tuningSelectionDiagnosticOnly": bool(
            selected.get("diagnosticOnly")),
        "tuningSelectionEvidenceKind": selected.get("evidenceKind"),
    }
    for field, expected in checks.items():
        if fit_manifest.get(field) != expected:
            raise ValueError(
                f"fit manifest {field} disagrees with tuning selection evidence")
    if list(fit_manifest.get("tuningSelectionEvidenceBlockers") or []) != list(
            selected.get("evidenceBlockers") or []):
        raise ValueError(
            "fit manifest tuningSelectionEvidenceBlockers mismatch")
    if fit_manifest.get("tuningSelectionIssuedHistoricalForecast") is not False:
        raise ValueError(
            "fit manifest must declare tuningSelectionIssuedHistoricalForecast=false")
    return validation


# ---------------------------------------------------------------------------
# Corrected OOF complete-line export (compact unique sampled line table)
def _compact_coverage(coverage):
    if not isinstance(coverage, dict):
        return {}
    keys = (
        "status", "reason", "reasonCode", "ess", "donorCount",
        "nonEmptyTreeFraction", "nonemptyTrees", "totalTrees",
        "thinEssThreshold", "forestShare", "requestedForestShare",
        "forestDrawCount", "rawDrawCount", "rawSimulatorAvailable",
        "rawSimulatorUsed", "supportBucket", "supportReason",
        "fallbackReason", "disciplineStatus", "overrideApplied",
        "normalizedStatus", "officialStatusZero",
    )
    return {key: copy.deepcopy(coverage[key]) for key in keys
            if key in coverage}


def _compact_provenance(provenance):
    if not isinstance(provenance, dict):
        return {}
    keys = (
        "source", "version", "candidateId", "candidateVersion", "fitId",
        "mode", "boxLineSource", "boxLinePolicy",
        "scoringAppliedAfterSampling", "scoringIdentity",
        "statColumnsRecombined", "drawCount", "usableDrawCount",
        "drawSources", "support", "disciplinePolicy", "reasonCodes",
        "supportStatus", "supportReason", "thinEssThreshold",
        "requestedForestShare", "effectiveForestShare", "forestDrawCount",
        "rawDrawCount", "samplingOrder", "rawSamplingRows",
        "sampledUnverifiedDisciplineLines", "disciplineScoringRelevant",
        "rawSimulator", "recommendedReplayStatus", "comparatorNote",
        "unavailableReason", "fallbackReason",
    )
    result = {key: copy.deepcopy(provenance[key]) for key in keys
              if key in provenance}
    fallback = provenance.get("fallbackMetadata") or provenance.get("fallback")
    if isinstance(fallback, dict):
        result["fallbackMetadata"] = copy.deepcopy(fallback)
    return result


def _compact_outcome_out_reference(outcome):
    if not isinstance(outcome, dict):
        return None
    return {
        "outcomeId": outcome.get("outcomeId"),
        "targetDate": outcome.get("targetDate"),
        "gameId": outcome.get("gameId"),
        "playerId": outcome.get("playerId"),
        "status": outcome.get("status"),
        "playedVerified": bool(outcome.get("playedVerified")),
        "revisionKnownFrom": outcome.get("revisionKnownFrom"),
        "revisionId": outcome.get("revisionId"),
    }


def export_corrected_forest_oof(blocks, outcomes, *, output_dir,
                                draw_count=320, created_at_utc=None,
                                artifact_info=None, evidence_kind="unspecified",
                                synthetic_only=False, authoritative=False,
                                manifest_metadata=None, verify_samples=True,
                                sample_limit_per_block=20,
                                evidence_disposition=None):
    """Export corrected-fold complete box draws with a shared unique line table."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    n_draws = int(draw_count)
    if n_draws <= 0:
        raise ValueError("draw_count must be positive")
    artifact_info = dict(artifact_info or {})
    if not isinstance(evidence_disposition, dict):
        evidence_disposition = forest_evidence_disposition(
            None, outcomes, evidence_kind=evidence_kind,
            synthetic_only=synthetic_only,
            require_authoritative=bool(
                authoritative and str(evidence_kind).casefold() == "real"))
    primary = dict(mr.PRIMARY_WEIGHTS)
    alternate = dict(mr.ALTERNATE_WEIGHTS)
    minute = dict(mr.MINUTE_WEIGHTS)
    blocks = list(blocks)
    if not blocks:
        raise ValueError("at least one OOF block is required")
    evidence_kind_text = str(evidence_kind or "unspecified").strip() \
        or "unspecified"
    if evidence_kind_text.casefold() == "real" and synthetic_only:
        raise ValueError(
            "synthetic_real_evidence_conflict: evidence_kind='real' conflicts "
            "with synthetic_only=True")
    strict_real = bool(
        evidence_kind_text.casefold() == "real" and not synthetic_only)
    effective_synthetic_only = bool(synthetic_only or not strict_real)
    export_authoritative = bool(
        authoritative and strict_real
        and evidence_disposition.get("authoritativeEligible", False))
    if strict_real and not authoritative:
        raise ValueError(
            "independently_verified_source_identity_required: real "
            "authoritative forest export requires authoritative genuine-source "
            "evidence; refusing non-authoritative real claim")
    line_keys = {}
    line_rows = []
    line_minutes = []
    line_discipline = []
    zero_override_index = [None]

    def intern_line(line_tuple, minutes, discipline):
        key = (tuple(int(value) for value in line_tuple), float(minutes),
               int(discipline))
        index = line_keys.get(key)
        if index is None:
            index = len(line_rows)
            line_keys[key] = index
            line_rows.append(key[0])
            line_minutes.append(key[1])
            line_discipline.append(key[2])
        return index

    def get_zero_line_index():
        if zero_override_index[0] is None:
            zero_override_index[0] = intern_line(
                (0,) * len(model.COUNTS), 0.0, 1)
        return zero_override_index[0]

    draw_rows = []
    row_fold = []
    row_case_weight = []
    row_played = []
    row_override = []
    row_seed = []
    row_block_index = []
    row_canonical_fold = []
    case_metadata = []
    cohort_metadata = []
    block_exports = []
    exported_records = []
    for block_index, block in enumerate(blocks):
        descriptor = block["descriptor"]
        candidate = block["candidate"]
        fit_manifest = block.get("fitManifest") or candidate.fit_manifest
        if not isinstance(fit_manifest, dict):
            raise ValueError("forest export block missing fit manifest")
        fit_manifest = replay.validate_fit_manifest(
            copy.deepcopy(fit_manifest),
            require_authoritative=bool(strict_real),
            context=(
                f"{descriptor.get('blockId', 'forest')} forest export fit "
                "manifest"))
        fit_manifest_sha = _canonical_sha256(fit_manifest)
        if block.get("fitManifestSha256") not in (None, "") \
                and str(block.get("fitManifestSha256")) != fit_manifest_sha:
            raise ValueError(
                f"{descriptor.get('blockId', 'forest')}: export block "
                "fitManifestSha256 disagrees with fit manifest")
        membership = fit_manifest.get("trainingCaseMembership")
        if isinstance(membership, dict):
            rows = membership.get("rows")
            if not isinstance(rows, list) or \
                    membership.get("membershipRowsSha256") != \
                    _canonical_sha256(rows):
                raise ValueError(
                    f"{descriptor.get('blockId', 'forest')}: fit manifest "
                    "trainingCaseMembership hash mismatch")
            if membership.get("caseIds") != [
                    row.get("caseId") for row in rows]:
                raise ValueError(
                    f"{descriptor.get('blockId', 'forest')}: training case "
                    "membership caseIds mismatch")
            if membership.get("outcomeIds") != sorted({
                    str(row.get("outcomeId")) for row in rows}):
                raise ValueError(
                    f"{descriptor.get('blockId', 'forest')}: training case "
                    "membership outcomeIds mismatch")
            if set(str(item) for item in
                   fit_manifest.get("trainingOutcomeIds") or []) != set(
                    str(item) for item in membership.get("outcomeIds") or []):
                raise ValueError(
                    f"{descriptor.get('blockId', 'forest')}: fit manifest "
                    "trainingOutcomeIds disagree with trainingCaseMembership")
        elif strict_real:
            raise ValueError(
                f"{descriptor.get('blockId', 'forest')}: real export requires "
                "exact trainingCaseMembership in fit manifest")
        else:
            membership = {}
        fit_scope = _fit_manifest_scope(fit_manifest)
        artifact_sha = block.get("artifactManifestSha256")
        fit_max_input_availability = fit_manifest.get("maxInputAvailability")
        fit_training_outcome_ids = _fit_manifest_training_ids(fit_manifest)
        fit_training_outcome_ids_sha = _canonical_sha256(
            fit_training_outcome_ids)
        validation_cases = list(block.get("validationCases") or [])
        cases_by_id = {str(case["caseId"]): case for case in validation_cases}
        validation_membership_index = {}
        for entry in descriptor.get("entries") or []:
            if isinstance(entry, dict) and entry.get("caseId"):
                validation_membership_index[str(entry["caseId"])] = entry
        # Legacy/direct export blocks may omit descriptor entries; only enforce
        # membership when the corrected manifest supplied it.
        validation_membership_index = validation_membership_index or None
        block_rows_available = 0
        block_status_counts = Counter()
        block_fallback_reasons = Counter()
        block_support_buckets = Counter()
        block_excluded = []
        block_classifications = []
        block_cutoff = replay.resolve_cutoff(
            fit_manifest.get("fitInformationCutoff")
            or descriptor.get("fitCutoff") or "2026-01-01",
            label=f"{descriptor.get('blockId', 'forest')} export cutoff")
        for case in validation_cases:
            case_id = str(case["caseId"])
            oid = str(case["outcomeId"])
            outcome = outcomes.get(oid)
            seed = ff._case_seed(case, mr.PRIMARY_SCORING_VERSION)
            case_weight = float(case.get("caseWeight", 1.0))
            played = ff._outcome_is_played_scorable(outcome)
            canonical_fold = _canonical_rolling_fold(case["targetDate"])
            case_classification = _classify_forest_case(
                case, manifest=fit_scope or None,
                membership_index=validation_membership_index,
                enforce_membership=bool(validation_membership_index),
                snapshot_outcome=None, cutoff=block_cutoff,
                scoring_weights=primary,
                require_authoritative=bool(strict_real),
                strict_evidence=bool(strict_real),
                evidence_kind=evidence_kind_text,
                bind_feature_sources=True, bind_label_proof=False,
                context=(
                    f"{descriptor.get('blockId', 'forest')} exported case "
                    f"{case_id}"))
            if not (case_classification.get("identity") or {}).get(
                    "valid", True):
                case_classification = _append_classification_reason(
                    case_classification, "case_identity_invalid",
                    (case_classification.get("identityReasons") or [
                        "case_identity_invalid"])[0], group="identity")
            if strict_real and (
                    case_classification.get("category") != "authoritative"
                    or not case_classification.get(
                        "eligibleAuthoritative")):
                reason = case_classification.get("reason") or "ineligible"
                if case_classification.get("fixtureMarked") \
                        or case_classification.get("realEvidenceConflict"):
                    raise ValueError(
                        "synthetic_real_evidence_conflict: real forest export "
                        f"case {case_id} rejected: {reason} reasons="
                        f"{','.join(case_classification.get('rejectionReasons') or [])}")
                raise ValueError(
                    "independently_verified_source_identity_required: real "
                    f"forest export case {case_id} rejected by canonical "
                    f"eligibility: category="
                    f"{case_classification.get('category')} reason={reason} "
                    f"reasons={','.join(case_classification.get('rejectionReasons') or [])}")
            eligibility_summary = {
                "contractVersion": case_classification.get("contractVersion"),
                "category": case_classification.get("category"),
                "reason": case_classification.get("reason"),
                "eligibleAuthoritative": bool(
                    case_classification.get("eligibleAuthoritative")),
                "eligibleDiagnostic": bool(
                    case_classification.get("eligibleDiagnostic")),
                "structuralEligible": bool(
                    case_classification.get("structuralEligible")),
                "inputCategory": case_classification.get("inputCategory"),
                "universeCategory": case_classification.get("universeCategory"),
                "identityCategory": case_classification.get(
                    "identityCategory"),
                "featureRowCategory": case_classification.get(
                    "featureRowCategory"),
                "sourceCategory": case_classification.get("sourceCategory"),
                "scopeCategory": case_classification.get("scopeCategory"),
                "membershipCategory": case_classification.get(
                    "membershipCategory"),
                "rejectionReasons": list(
                    case_classification.get("rejectionReasons") or []),
                "evidenceKind": case_classification.get("evidenceKind"),
                "fixtureMarked": bool(case_classification.get("fixtureMarked")),
                "featureRowDigest": (
                    case_classification.get("featureRow") or {}).get("digest"),
            }
            block_classifications.append(case_classification)
            sim = candidate.simulate_case(
                case, draw_count=n_draws, seed=seed,
                scoring_weights=primary)
            status = str(sim.get("status") or "unknown")
            reason = sim.get("reason") or ((sim.get("output") or {}).get(
                "coverage") or {}).get("reason")
            if sim.get("unavailable") or status == "excluded":
                if reason in ("fit_cutoff_not_before_origin", "fit_outcome_overlap"):
                    raise ValueError(
                        f"case {case_id} rejected by fit-origin cutoff validation: "
                        f"{reason}")
                block_status_counts["excluded"] += 1
                block_excluded.append({
                    "caseId": case_id, "outcomeId": oid,
                    "reason": reason or "candidate_unavailable",
                })
                cohort_metadata.append({
                    "rowIndex": None,
                    "blockId": descriptor["blockId"],
                    "blockKind": descriptor["blockKind"],
                    "fitFold": int(descriptor["fitFold"]),
                    "fold": int(descriptor["fitFold"]),
                    "isEarlierFitFold": bool(descriptor["isEarlierFitFold"]),
                    "canonicalFold": (canonical_fold["fold"]
                                      if canonical_fold else None),
                    "caseId": case_id, "outcomeId": oid,
                    "playerId": case.get("playerId"),
                    "gameId": case.get("gameId"),
                    "targetDate": str(case["targetDate"])[:10],
                    "origin": case["origin"],
                    "split": descriptor["validationSplitName"],
                    "legacySplit": case.get("legacySplit"),
                    "caseWeight": case_weight,
                    "seed": int(seed),
                    "playedVerified": bool(played),
                    "available": False,
                    "status": "excluded",
                    "reason": reason or "candidate_unavailable",
                    "fitId": candidate.fit_id,
                    "trainingCutoff": candidate.training_cutoff,
                    "fitManifestSha256": fit_manifest_sha,
                })
                cohort_metadata[-1].update({
                    "canonicalEligibility": eligibility_summary,
                    "evidenceKind": evidence_kind_text,
                    "authoritativeEligible": bool(
                        eligibility_summary["eligibleAuthoritative"]
                        and export_authoritative),
                })
                continue
            output = sim.get("output") or {}
            coverage = output.get("coverage") if isinstance(
                output.get("coverage"), dict) else {}
            override = bool(
                ff._is_status_override_case(case)
                or output.get("overrideApplied")
                or status == "official_status_zero"
                or output.get("forecastBasis") == "official_status_zero"
                or coverage.get("overrideApplied"))
            if override:
                status = "official_status_zero"
                zero_index = get_zero_line_index()
                union_indices = np.full(
                    (n_draws,), int(zero_index), dtype=np.int64)
            else:
                if status not in ("usable", "fallback"):
                    raise ValueError(
                        f"case {case_id}: unsupported available status {status!r}")
                sampled_pool = np.asarray(sim["sampledPoolIndices"], dtype=np.int64)
                if len(sampled_pool) != n_draws:
                    raise RuntimeError("candidate sampled draw length mismatch")
                lines = candidate._pool_lines[sampled_pool]
                minutes = candidate._pool_minutes[sampled_pool]
                discipline = candidate._pool_discipline_verified[sampled_pool]
                union_indices = np.asarray([
                    intern_line(
                        tuple(int(value) for value in lines[index]),
                        float(minutes[index]), int(discipline[index]))
                    for index in range(n_draws)], dtype=np.int64)
            if len(union_indices) != n_draws:
                raise RuntimeError("export draw length mismatch")
            row_index = len(draw_rows)
            draw_rows.append(union_indices)
            row_fold.append(int(descriptor["fitFold"]))
            row_case_weight.append(case_weight)
            row_played.append(1 if played else 0)
            row_override.append(1 if override else 0)
            row_seed.append(int(seed))
            row_block_index.append(block_index)
            row_canonical_fold.append(
                int(canonical_fold["fold"]) if canonical_fold else -1)
            block_rows_available += 1
            block_status_counts[status] += 1
            if status == "fallback":
                block_fallback_reasons[str(
                    reason or coverage.get("fallbackReason")
                    or "fallback")] += 1
            support = sim.get("support") or {}
            block_support_buckets[str(
                support.get("supportBucket") or
                coverage.get("supportBucket") or "unknown")] += 1
            fallback_meta = (output.get("fallbackMetadata")
                             or coverage.get("fallback")
                             or (output.get("provenance") or {}).get(
                                 "fallbackMetadata"))
            meta = {
                "rowIndex": row_index,
                "blockId": descriptor["blockId"],
                "blockKind": descriptor["blockKind"],
                "fitFold": int(descriptor["fitFold"]),
                "fold": int(descriptor["fitFold"]),
                "isEarlierFitFold": bool(descriptor["isEarlierFitFold"]),
                "canonicalFold": (canonical_fold["fold"]
                                  if canonical_fold else None),
                "foldInfo": copy.deepcopy(canonical_fold),
                "caseId": case_id,
                "outcomeId": oid,
                "playerId": case.get("playerId"),
                "gameId": case.get("gameId"),
                "targetDate": str(case["targetDate"])[:10],
                "origin": case["origin"],
                "team": case.get("team"),
                "league": case.get("league") or "unknown",
                "season": case.get("season"),
                "split": descriptor["validationSplitName"],
                "legacySplit": case.get("legacySplit"),
                "leadBucket": case.get("leadBucket"),
                "historyBucket": (case.get("strata") or {}).get("historyBucket"),
                "roleBucket": (case.get("strata") or {}).get("roleBucket"),
                "caseWeight": case_weight,
                "seed": int(seed),
                "playedVerified": bool(played),
                "overrideApplied": bool(override),
                "status": status,
                "reason": reason,
                "forecastBasis": output.get("forecastBasis"),
                "featureVersion": case.get("featureVersion", mf.FEATURE_VERSION),
                "scoringVersion": mr.PRIMARY_SCORING_VERSION,
                "trainingCutoff": fit_manifest.get("fitInformationCutoff"),
                "fitId": candidate.fit_id,
                "fitCandidateId": candidate.candidateId,
                "fitCandidateVersion": candidate.candidateVersion,
                "fitManifestSha256": fit_manifest_sha,
                "fitManifestAuthoritative": bool(
                    fit_manifest.get("authoritative")),
                "fitMaxInputAvailability": fit_max_input_availability,
                "fitTrainingOutcomeIdsSha256": fit_training_outcome_ids_sha,
                "artifactManifestSha256": artifact_sha,
                "coverage": _compact_coverage(coverage),
                "support": ff._json_safe({
                    key: value for key, value in support.items()
                    if not str(key).startswith("_")}),
                "fallbackMetadata": copy.deepcopy(fallback_meta),
                "predictionOutcome": copy.deepcopy(output.get("predictionOutcome")),
                "provenanceSummary": _compact_provenance(
                    output.get("provenance") or {}),
                "scenarioIdRule": f"{case_id}::draw::NNNN",
                "scenarioIdCount": n_draws,
                "drawCount": n_draws,
                "canonicalEligibility": eligibility_summary,
                "evidenceKind": evidence_kind_text,
                "authoritativeEligible": bool(
                    eligibility_summary["eligibleAuthoritative"]
                    and export_authoritative),
                "diagnosticOnly": not export_authoritative,
            }
            case_metadata.append(meta)
            cohort_metadata.append({
                **{key: meta[key] for key in (
                    "blockId", "blockKind", "fitFold", "fold",
                    "isEarlierFitFold", "canonicalFold", "caseId",
                    "outcomeId", "playerId", "gameId", "targetDate", "origin",
                    "split", "legacySplit", "caseWeight", "seed",
                    "playedVerified", "fitId", "trainingCutoff",
                    "fitManifestSha256", "fitManifestAuthoritative",
                    "fitMaxInputAvailability",
                    "fitTrainingOutcomeIdsSha256",
                    "artifactManifestSha256")},
                "rowIndex": row_index,
                "available": True,
                "status": status,
                "reason": reason,
                "canonicalEligibility": eligibility_summary,
                "evidenceKind": evidence_kind_text,
                "authoritativeEligible": bool(
                    eligibility_summary["eligibleAuthoritative"]
                    and export_authoritative),
                "diagnosticOnly": not export_authoritative,
            })
            exported_records.append({
                "blockIndex": block_index,
                "case": case,
                "candidate": candidate,
                "rowIndex": row_index,
                "seed": int(seed),
                "override": bool(override),
            })
        # Manifest / full cohort counts from descriptor.
        manifest_block = descriptor.get("manifestBlock") or {}
        raw_counts = manifest_block.get("rawCounts") or {}
        eligible_counts = manifest_block.get("eligibleCounts") or {}
        if descriptor["blockKind"] == "corrected_development_split":
            raw_case_count = manifest_block.get("rawCaseCount",
                                                raw_counts.get("validationCaseCount"))
            eligible_case_count = manifest_block.get(
                "eligibleCaseCount", eligible_counts.get("caseCount"))
            eligible_outcome_count = manifest_block.get(
                "eligibleOutcomeCount", eligible_counts.get("outcomeCount"))
        else:
            raw_case_count = raw_counts.get("validationCaseCount")
            eligible_case_count = eligible_counts.get("caseCount")
            eligible_outcome_count = eligible_counts.get("outcomeCount")
        block_report = _eligibility_report_for_cases(
            block_classifications, block_id=descriptor["blockId"],
            cutoff_value=fit_manifest.get("fitInformationCutoff"),
            evidence_kind=evidence_kind_text)
        block_exports.append({
            "blockIndex": block_index,
            "blockId": descriptor["blockId"],
            "blockKind": descriptor["blockKind"],
            "fitFold": int(descriptor["fitFold"]),
            "isEarlierFitFold": bool(descriptor["isEarlierFitFold"]),
            "validationSplitName": descriptor["validationSplitName"],
            "validationStart": descriptor["validationStart"],
            "validationEnd": descriptor["validationEnd"],
            "trainEnd": descriptor.get("trainEnd"),
            "fitCutoff": (fit_manifest.get("fitInformationCutoff")
                          if isinstance(fit_manifest, dict)
                          else descriptor.get("fitCutoff")),
            "fitManifest": copy.deepcopy(fit_manifest),
            "fitManifestSha256": fit_manifest_sha,
            "fitManifestAuthoritative": bool(
                fit_manifest.get("authoritative") if isinstance(fit_manifest, dict)
                else False),
            "fitMaxInputAvailability": fit_max_input_availability,
            "fitTrainingOutcomeIds": fit_training_outcome_ids,
            "fitTrainingOutcomeIdsSha256": fit_training_outcome_ids_sha,
            "fitManifestEvidenceKind": fit_manifest.get("evidenceKind"),
            "fitManifestSyntheticOnly": bool(
                fit_manifest.get("syntheticOnly")),
            "fitManifestNotRealEvidence": bool(
                fit_manifest.get("notRealEvidence")),
            "fitManifestEvidenceDisposition": copy.deepcopy(
                fit_manifest.get("evidenceDisposition")),
            "trainingCaseMembership": copy.deepcopy(membership),
            "trainingCaseMembershipSha256": _canonical_sha256(membership),
            "trainingCaseMembershipVersion": membership.get(
                "membershipVersion"),
            "sourceFitLedger": copy.deepcopy(
                membership.get("sourceFitLedger") or {}),
            "canonicalEligibilityReport": block_report,
            "canonicalEligibilityReportSha256": _canonical_sha256(
                block_report),
            "artifactCutoffs": copy.deepcopy(
                fit_manifest.get("artifactCutoffs")
                if isinstance(fit_manifest, dict) else None),
            "candidateId": candidate.candidateId,
            "candidateVersion": candidate.candidateVersion,
            "fitId": candidate.fit_id,
            "artifactManifestSha256": artifact_sha,
            "artifactInfo": copy.deepcopy(block.get("artifactInfo") or {}),
            "artifactPath": (block.get("artifactInfo") or {}).get("path"),
            "artifactFiles": (block.get("artifactInfo") or {}).get("files"),
            "config": dict(candidate.config),
            "trainingPartition": {
                key: value for key, value in candidate.partition.items()
                if key not in ("growthDates", "donorDates")},
            "growthDates": list(candidate.partition.get("growthDates") or []),
            "donorDates": list(candidate.partition.get("donorDates") or []),
            "tuningSelection": copy.deepcopy(block.get("tuningSelection")),
            "thresholds": list(descriptor.get("thresholds") or []),
            "frozenThresholds": copy.deepcopy(
                descriptor.get("frozenThresholds") or {}),
            "manifestRawCaseCount": raw_case_count,
            "manifestEligibleCaseCount": eligible_case_count,
            "manifestEligibleOutcomeCount": eligible_outcome_count,
            "validationCohortCaseCount": len(validation_cases),
            "validationCohortOutcomeCount": len({
                str(case["outcomeId"]) for case in validation_cases}),
            "exportedAvailableCaseCount": block_rows_available,
            "statusCounts": dict(sorted(block_status_counts.items())),
            "fallbackReasons": dict(sorted(block_fallback_reasons.items())),
            "supportBuckets": dict(sorted(block_support_buckets.items())),
            "excludedCases": block_excluded,
            "fullCohortCaseCount": raw_case_count,
            "commonCohortCaseCount": len(validation_cases),
        })
    if not draw_rows:
        raise ValueError(
            "corrected forest OOF export produced no available case draws; "
            "refusing to write an empty predictive export")
    draw_line_index = np.stack(draw_rows).astype(np.int64)
    line_count = len(line_rows)
    if line_count > 65535:
        index_dtype = np.uint32
    else:
        index_dtype = np.uint16
    draw_line_index = draw_line_index.astype(index_dtype)
    line_table = np.asarray(line_rows, dtype=np.int64)
    if line_table.size and int(line_table.max()) <= 32767:
        line_table = line_table.astype(np.int16)
    elif line_table.size and int(line_table.max()) <= 2147483647:
        line_table = line_table.astype(np.int32)
    if line_table.ndim != 2 or line_table.shape[1] != len(model.COUNTS):
        raise RuntimeError("export lineTable shape mismatch")
    line_minutes_array = np.asarray(line_minutes, dtype=np.float64)
    line_discipline_array = np.asarray(line_discipline, dtype=np.int8)
    line_box_arrays = {
        field: line_table[:, column]
        for column, field in enumerate(model.COUNTS)
    }
    sl.resolve_box_arrays(line_box_arrays, context="forest OOF export lineTable")
    sl.validate_minutes_array(
        line_minutes_array, label="forest OOF export lineMinutes",
        length=line_table.shape[0], allow_zero=True)
    zero_index = zero_override_index[0]
    zero_minute_rows = np.flatnonzero(line_minutes_array == 0.0)
    for row in zero_minute_rows:
        if (zero_index is None or int(row) != int(zero_index)
                or np.any(line_table[int(row)] != 0)):
            raise ValueError("forest OOF export nonpositive donor line minutes")
    line_scores_primary = sl.score_box_arrays(
        line_box_arrays, primary, minutes=line_minutes_array,
        context="forest OOF export primary lines")
    line_scores_alternate = sl.score_box_arrays(
        line_box_arrays, alternate, minutes=line_minutes_array,
        context="forest OOF export alternate lines")
    line_scores_minute = sl.score_box_arrays(
        line_box_arrays, minute, minutes=line_minutes_array,
        context="forest OOF export minute lines")
    # ------------------------------------------------------------------
    # Stored-sample verification against the fitted candidates.
    stored_validation = {
        "verificationVersion": "corrective-a08-stored-sample-validation-1",
        "performed": bool(verify_samples),
        "sampleLimitPerBlock": (None if sample_limit_per_block is None
                                else int(sample_limit_per_block)),
        "byBlock": {},
        "totalChecked": 0,
        "allValid": True,
    }
    if verify_samples:
        rows_by_block = defaultdict(list)
        for record in exported_records:
            rows_by_block[record["blockIndex"]].append(record)
        for block_index, records in sorted(rows_by_block.items()):
            records = sorted(records, key=lambda item: str(item["case"]["caseId"]))
            limit = sample_limit_per_block
            if limit is None or int(limit) <= 0 or int(limit) >= len(records):
                chosen = records
            else:
                step = max(1, len(records) // int(limit))
                chosen = records[::step][:int(limit)]
            max_score_diff = 0.0
            checked_ids = []
            for record in chosen:
                row_index = record["rowIndex"]
                case = record["case"]
                candidate = record["candidate"]
                sim = candidate.simulate_case(
                    case, draw_count=n_draws, seed=record["seed"],
                    scoring_weights=primary)
                if sim.get("unavailable"):
                    raise ValueError(
                        f"stored sample verification: candidate became "
                        f"unavailable for {case['caseId']}")
                if record["override"]:
                    expected_lines = np.zeros((n_draws, len(model.COUNTS)),
                                              dtype=np.int64)
                    expected_minutes = np.zeros((n_draws,), dtype=np.float64)
                else:
                    sampled = np.asarray(sim["sampledPoolIndices"], dtype=np.int64)
                    expected_lines = candidate._pool_lines[sampled].astype(np.int64)
                    expected_minutes = candidate._pool_minutes[sampled]
                stored_idx = np.asarray(draw_line_index[row_index], dtype=np.int64)
                stored_lines = line_table[stored_idx].astype(np.int64)
                stored_minutes = line_minutes_array[stored_idx]
                if not np.array_equal(stored_lines, expected_lines):
                    raise ValueError(
                        f"stored sample line mismatch for case {case['caseId']}")
                if not np.allclose(stored_minutes, expected_minutes,
                                   rtol=0.0, atol=0.0):
                    raise ValueError(
                        f"stored sample minute mismatch for case {case['caseId']}")
                draw_boxes = {
                    field: stored_lines[:, column]
                    for column, field in enumerate(model.COUNTS)}
                rescored = sl.score_box_arrays(
                    draw_boxes, primary, minutes=stored_minutes,
                    context="forest OOF stored sample rescore")
                diff = float(np.max(np.abs(
                    rescored - line_scores_primary[stored_idx]))) if n_draws else 0.0
                max_score_diff = max(max_score_diff, diff)
                if diff > 1e-9:
                    raise ValueError(
                        f"stored sample score mismatch for case {case['caseId']}")
                checked_ids.append(str(case["caseId"]))
            stored_validation["byBlock"][block_exports[block_index]["blockId"]] = {
                "checkedCases": len(checked_ids),
                "exportedAvailableCases": len(records),
                "allSamplesMatchFittedCandidateDraws": True,
                "maxPrimaryLineScoreDiff": max_score_diff,
                "checkedCaseIdsSha256": _canonical_sha256(sorted(checked_ids)),
            }
            stored_validation["totalChecked"] += len(checked_ids)
    # ------------------------------------------------------------------
    arrays_path = output_dir / "development_lines.npz"
    np.savez_compressed(
        arrays_path,
        drawLineIndex=draw_line_index,
        lineTable=line_table,
        lineMinutes=line_minutes_array,
        lineDisciplineVerified=line_discipline_array,
        lineScoresPrimary=line_scores_primary,
        lineScoresAlternate=line_scores_alternate,
        lineScoresMinute=line_scores_minute,
        rowFold=np.asarray(row_fold, dtype=np.uint8),
        rowCaseWeight=np.asarray(row_case_weight, dtype=np.float64),
        rowPlayedVerified=np.asarray(row_played, dtype=np.uint8),
        rowOverrideApplied=np.asarray(row_override, dtype=np.uint8),
        rowSeed=np.asarray(row_seed, dtype=np.uint64),
        rowBlockIndex=np.asarray(row_block_index, dtype=np.uint16),
        rowCanonicalFold=np.asarray(row_canonical_fold, dtype=np.int16),
    )
    cases_path = output_dir / "cases.jsonl.gz"
    cases_payload = "".join(
        json.dumps(ff._json_safe(item), ensure_ascii=False, sort_keys=True,
                   allow_nan=False) + "\n"
        for item in case_metadata).encode("utf-8")
    cases_path.write_bytes(gzip.compress(cases_payload, mtime=0))
    cohort_path = output_dir / "cohort.jsonl.gz"
    cohort_payload = "".join(
        json.dumps(ff._json_safe(item), ensure_ascii=False, sort_keys=True,
                   allow_nan=False) + "\n"
        for item in cohort_metadata).encode("utf-8")
    cohort_path.write_bytes(gzip.compress(cohort_payload, mtime=0))
    files = {}
    for child in sorted(output_dir.iterdir()):
        if child.is_file() and child.name not in ("manifest.json",):
            files[child.name] = {
                "bytes": int(child.stat().st_size),
                "sha256": _sha256_file(child),
            }
    fold_identities = []
    for block in block_exports:
        info = artifact_info.get(block["blockId"]) or {}
        block_info = block.get("artifactInfo") or {}
        fold_identities.append({
            "blockId": block["blockId"],
            "blockKind": block["blockKind"],
            "fold": int(block["fitFold"]),
            "fitFold": int(block["fitFold"]),
            "isEarlierFitFold": bool(block["isEarlierFitFold"]),
            "trainCutoff": block["trainEnd"],
            "fitCutoff": block["fitCutoff"],
            "validationStart": block["validationStart"],
            "validationEnd": block["validationEnd"],
            "fitId": block["fitId"],
            "candidateId": block["candidateId"],
            "candidateVersion": block["candidateVersion"],
            "fitManifest": block["fitManifest"],
            "fitManifestSha256": block["fitManifestSha256"],
            "fitManifestAuthoritative": block["fitManifestAuthoritative"],
            "fitMaxInputAvailability": block["fitMaxInputAvailability"],
            "fitTrainingOutcomeIds": block["fitTrainingOutcomeIds"],
            "fitTrainingOutcomeIdsSha256":
                block["fitTrainingOutcomeIdsSha256"],
            "artifactCutoffs": block["artifactCutoffs"],
            "artifactManifestSha256": (block.get("artifactManifestSha256")
                                       or info.get("manifestSha256")),
            "artifactPath": (block_info.get("path")
                             or block.get("artifactPath")
                             or info.get("path")),
            "artifactFiles": (block_info.get("files")
                              or info.get("files") or block.get("artifactFiles")),
            "config": block["config"],
            "trainingPartition": block["trainingPartition"],
            "growthDates": block["growthDates"],
            "donorDates": block["donorDates"],
            "tuningSelection": block["tuningSelection"],
            "thresholds": block["thresholds"],
            "frozenThresholds": block["frozenThresholds"],
            "trainingCaseMembership": block["trainingCaseMembership"],
            "trainingCaseMembershipSha256":
                block["trainingCaseMembershipSha256"],
            "trainingCaseMembershipVersion":
                block["trainingCaseMembershipVersion"],
            "sourceFitLedger": block["sourceFitLedger"],
            "canonicalEligibilityReport": block["canonicalEligibilityReport"],
            "canonicalEligibilityReportSha256":
                block["canonicalEligibilityReportSha256"],
            "fitManifestEvidenceKind": block["fitManifestEvidenceKind"],
            "fitManifestSyntheticOnly": block["fitManifestSyntheticOnly"],
            "fitManifestNotRealEvidence":
                block["fitManifestNotRealEvidence"],
            "cohortCounts": {
                "manifestRawCaseCount": block["manifestRawCaseCount"],
                "manifestEligibleCaseCount": block["manifestEligibleCaseCount"],
                "manifestEligibleOutcomeCount":
                    block["manifestEligibleOutcomeCount"],
                "validationCohortCaseCount": block["validationCohortCaseCount"],
                "validationCohortOutcomeCount":
                    block["validationCohortOutcomeCount"],
                "exportedAvailableCaseCount":
                    block["exportedAvailableCaseCount"],
                "fullCohortCaseCount": block["fullCohortCaseCount"],
                "commonCohortCaseCount": block["commonCohortCaseCount"],
                "statusCounts": block["statusCounts"],
                "fallbackReasons": block["fallbackReasons"],
                "supportBuckets": block["supportBuckets"],
                "excludedCases": block["excludedCases"],
            },
        })
    cohort_coverage = {
        "perBlock": {
            block["blockId"]: fold_identities[index]["cohortCounts"]
            for index, block in enumerate(block_exports)
        },
        "totals": {
            "manifestRawCaseCount": sum(
                int(item["manifestRawCaseCount"] or 0) for item in block_exports),
            "manifestEligibleCaseCount": sum(
                int(item["manifestEligibleCaseCount"] or 0) for item in block_exports),
            "manifestEligibleOutcomeCount": sum(
                int(item["manifestEligibleOutcomeCount"] or 0)
                for item in block_exports),
            "validationCohortCaseCount": sum(
                int(item["validationCohortCaseCount"]) for item in block_exports),
            "validationCohortOutcomeCount": sum(
                int(item["validationCohortOutcomeCount"]) for item in block_exports),
            "exportedAvailableCaseCount": int(len(case_metadata)),
            "excludedCohortCaseCount": sum(
                len(item["excludedCases"]) for item in block_exports),
            "fullCohortCaseCount": sum(
                int(item["fullCohortCaseCount"] or 0) for item in block_exports),
            "commonCohortCaseCount": sum(
                int(item["commonCohortCaseCount"]) for item in block_exports),
        },
        "rule": (
            "fullCohortCaseCount is the corrected manifest raw validation "
            "window count; commonCohortCaseCount is the manifest eligible "
            "authoritative/played validation cohort exported here; excluded "
            "cases remain explicit without fabricated draws"),
    }
    aggregate_eligibility = {
        "contractVersion": mr.CANONICAL_CASE_ELIGIBILITY_VERSION,
        "exportedRowCount": len(case_metadata),
        "excludedRowCount": sum(
            len(item["excludedCases"]) for item in block_exports),
        "byBlock": {
            item["blockId"]: {
                "reportSha256": item["canonicalEligibilityReportSha256"],
                "eligibilityReport": item["canonicalEligibilityReport"],
            } for item in block_exports},
        "trainingCaseMembershipSha256": {
            item["blockId"]: item["trainingCaseMembershipSha256"]
            for item in block_exports},
        "allExportedRowsCanonicallyEligible": bool(all(
            (meta.get("canonicalEligibility") or {}).get("category") ==
            "authoritative" for meta in case_metadata)),
        "allExportedRowsAuthoritativeEligible": bool(all(
            (meta.get("canonicalEligibility") or {}).get(
                "eligibleAuthoritative") for meta in case_metadata)),
        "evidenceKinds": dict(sorted(Counter(
            str((meta.get("canonicalEligibility") or {}).get("evidenceKind"))
            for meta in case_metadata).items())),
        "categoryCounts": dict(sorted(Counter(
            str((meta.get("canonicalEligibility") or {}).get("category"))
            for meta in case_metadata).items())),
        "inputCategoryCounts": dict(sorted(Counter(
            str((meta.get("canonicalEligibility") or {}).get("inputCategory"))
            for meta in case_metadata).items())),
        "universeCategoryCounts": dict(sorted(Counter(
            str((meta.get("canonicalEligibility") or {}).get(
                "universeCategory")) for meta in case_metadata).items())),
        "identityCategoryCounts": dict(sorted(Counter(
            str((meta.get("canonicalEligibility") or {}).get(
                "identityCategory")) for meta in case_metadata).items())),
        "featureRowCategoryCounts": dict(sorted(Counter(
            str((meta.get("canonicalEligibility") or {}).get(
                "featureRowCategory")) for meta in case_metadata).items())),
        "sourceCategoryCounts": dict(sorted(Counter(
            str((meta.get("canonicalEligibility") or {}).get(
                "sourceCategory")) for meta in case_metadata).items())),
        "rejectionReasonCounts": dict(sorted(Counter(
            reason for meta in case_metadata
            for reason in ((meta.get("canonicalEligibility") or {}).get(
                "rejectionReasons") or ())).items())),
        "rule": (
            "Every exported row records its canonical input/universe/identity/"
            "feature-row/source/scope/membership/label classification; real "
            "authority is never inferred from unmarked data or caller flags."),
    }
    manifest = {
        "exportVersion": ff.FOREST_EXPORT_VERSION,
        "oofRunnerVersion": OOF_RUNNER_VERSION,
        "oofExportExtensionVersion": OOF_EXPORT_EXTENSION_VERSION,
        "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "candidateId": ff.FOREST_CANDIDATE_ID,
        "candidateVersion": ff.FOREST_CANDIDATE_VERSION,
        "createdAtUtc": created_at_utc or _now_utc(),
        "evidenceKind": evidence_kind_text,
        "syntheticOnly": bool(effective_synthetic_only),
        "notRealEvidence": bool(
            effective_synthetic_only or not export_authoritative),
        "evidenceDisposition": _compact_evidence_disposition(
            evidence_disposition),
        "realEvidenceBound": bool(
            evidence_disposition.get("realEvidenceBound")),
        "authoritativePointInTime": bool(export_authoritative),
        "tuningEvidenceVersion": FOREST_TUNING_EVIDENCE_VERSION,
        "canonicalEligibility": aggregate_eligibility,
        "canonicalEligibilityReport": {
            "blockId": "all",
            "contractVersion": mr.CANONICAL_CASE_ELIGIBILITY_VERSION,
            "exportedRows": len(case_metadata),
            "excludedRows": aggregate_eligibility["excludedRowCount"],
            "categoryCounts": aggregate_eligibility["categoryCounts"],
            "inputCategoryCounts":
                aggregate_eligibility["inputCategoryCounts"],
            "universeCategoryCounts":
                aggregate_eligibility["universeCategoryCounts"],
            "identityCategoryCounts":
                aggregate_eligibility["identityCategoryCounts"],
            "featureRowCategoryCounts":
                aggregate_eligibility["featureRowCategoryCounts"],
            "sourceCategoryCounts":
                aggregate_eligibility["sourceCategoryCounts"],
            "rejectionReasonCounts":
                aggregate_eligibility["rejectionReasonCounts"],
            "allExportedRowsCanonicallyEligible":
                aggregate_eligibility["allExportedRowsCanonicallyEligible"],
            "allExportedRowsAuthoritativeEligible":
                aggregate_eligibility[
                    "allExportedRowsAuthoritativeEligible"],
        },
        "trainingCaseMembershipPolicy": {
            "version": mr.CASE_TRAINING_MEMBERSHIP_VERSION,
            "membershipPerBlock": True,
            "hashProtected": True,
            "sourceFitLedgerPerBlock": True,
            "storedIn": "folds[].fitManifest.trainingCaseMembership",
        },
        "drawCount": n_draws,
        "caseCount": int(draw_line_index.shape[0]),
        "lineCount": int(line_table.shape[0]),
        "folds": fold_identities,
        "cohortCoverage": cohort_coverage,
        "scoringConfigs": {
            "primary": {
                "scoringVersion": mr.PRIMARY_SCORING_VERSION,
                "weights": primary,
            },
            "alternate": {
                "scoringVersion": mr.ALTERNATE_SCORING_VERSION,
                "weights": alternate,
            },
            "minute": {
                "scoringVersion": mr.MINUTE_SCORING_VERSION,
                "weights": minute,
                "requiresAlignedMinutes": True,
            },
        },
        "scoringSupport": {
            "canonicalConfigs": ["primary", "alternate", "minute"],
            "arbitraryRescoreFromCompleteLines": True,
            "requiresAlignedMinutesForMinuteRules": True,
            "scoringAppliedAfterSampling": True,
            "statColumnsRecombined": False,
        },
        "seedRule": ("deterministic per-case seed = case.seed when present else "
                     "shared mf.case_seed; forest draw stream keyed by paired_seed"),
        "identityRule": ("canonical caseId/outcomeId/origin/targetDate; "
                         "scenarioIds follow caseId::draw::NNNN"),
        "lineTablePolicy": (
            "unique complete sampled donor/official-override lines deduplicated "
            "globally across all exported blocks/cases; per-case drawLineIndex "
            "references rows; never one line table per case"),
        "lineTableSchema": {
            "order": list(model.COUNTS),
            "fields": [
                {"name": "lineTable", "dtype": str(line_table.dtype),
                 "shape": list(line_table.shape),
                 "description": "unique complete observed donor box lines (16 scorer fields)"},
                {"name": "lineMinutes", "dtype": str(line_minutes_array.dtype),
                 "shape": list(line_minutes_array.shape),
                 "description": "exact fractional donor minutes paired per line row (float64)"},
                {"name": "lineDisciplineVerified",
                 "dtype": str(line_discipline_array.dtype),
                 "shape": list(line_discipline_array.shape),
                 "description": "1 verified, 0 unverified numeric discipline fields retained"},
                {"name": "drawLineIndex", "dtype": str(draw_line_index.dtype),
                 "shape": list(draw_line_index.shape),
                 "description": "row-aligned case draw indices into lineTable"},
                {"name": "lineScoresPrimary", "dtype": str(line_scores_primary.dtype),
                 "shape": list(line_scores_primary.shape),
                 "description": "exact canonical central score under primary weights"},
                {"name": "lineScoresAlternate", "dtype": str(line_scores_alternate.dtype),
                 "shape": list(line_scores_alternate.shape),
                 "description": "exact canonical central score under alternate weights"},
                {"name": "lineScoresMinute", "dtype": str(line_scores_minute.dtype),
                 "shape": list(line_scores_minute.shape),
                 "description": ("exact canonical central score under minute-weighted "
                                 "weights pairing each line row with lineMinutes")},
                {"name": "rowFold", "dtype": "uint8",
                 "shape": [int(draw_line_index.shape[0])],
                 "description": "fit block fold label (0 for corrected development split)"},
                {"name": "rowCaseWeight", "dtype": "float64",
                 "shape": [int(draw_line_index.shape[0])]},
                {"name": "rowPlayedVerified", "dtype": "uint8",
                 "shape": [int(draw_line_index.shape[0])]},
                {"name": "rowOverrideApplied", "dtype": "uint8",
                 "shape": [int(draw_line_index.shape[0])]},
                {"name": "rowSeed", "dtype": "uint64",
                 "shape": [int(draw_line_index.shape[0])]},
                {"name": "rowBlockIndex", "dtype": "uint16",
                 "shape": [int(draw_line_index.shape[0])]},
                {"name": "rowCanonicalFold", "dtype": "int16",
                 "shape": [int(draw_line_index.shape[0])],
                 "description": "canonical rolling fold for targetDate or -1"},
            ],
        },
        "overrideHandling": {
            "zeroOverrideLineIndex": (int(zero_index)
                                      if zero_index is not None else None),
            "rule": ("rows with overrideApplied=1 use the all-zero official-status "
                     "line and score 0 under shared Doubtful/Out zero policy; "
                     "shared replay applies this rule independently of donors"),
        },
        "storedSampleValidation": stored_validation,
        "integrationNotes": [
            "All draws are whole observed donor lines; stat columns are never recombined.",
            "Rescore exported draws under any league configuration via central scoring_line.score_box_arrays(box draws, weights, minutes=lineMinutes[idx]) or stored canonical line scores.",
            "Minute-weighted rules require the aligned lineMinutes value for every exported draw; never average or round minutes.",
            "Apply rowOverrideApplied=1 official zero rule before scoring if replaying status overrides.",
            "Candidate is experimental/inactive; default model/service/API/migrations unchanged.",
            "Corrected OOF rows are fit-block-specific: fold 1-4 rows never use a later forest/donor pool; cutoff and fit manifest hashes are recorded per block and row.",
        ],
        "files": files,
    }
    if manifest_metadata:
        for key, value in manifest_metadata.items():
            if key in manifest:
                continue
            manifest[key] = copy.deepcopy(value)
    manifest["manifestSha256"] = mr.canonical_sha256(manifest)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    return {
        "directory": str(output_dir),
        "caseCount": int(draw_line_index.shape[0]),
        "lineCount": int(line_table.shape[0]),
        "drawCount": n_draws,
        "overrideAppliedRows": int(np.asarray(row_override, dtype=np.int64).sum()),
        "files": manifest["files"],
        "manifestSha256": manifest["manifestSha256"],
        "manifestFileSha256": _sha256_file(manifest_path),
        "totalBytes": sum(int(item["bytes"]) for item in manifest["files"].values())
                       + int(manifest_path.stat().st_size),
        "folds": fold_identities,
        "zeroOverrideLineIndex": (int(zero_index)
                                  if zero_index is not None else None),
        "cohortCoverage": cohort_coverage,
        "storedSampleValidation": stored_validation,
    }


def verify_oof_export_extensions(output_dir):
    """Additional verification for corrected A08 OOF export metadata."""
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("oofRunnerVersion"):
        return {"applicable": False}
    if manifest.get("oofExportExtensionVersion") != OOF_EXPORT_EXTENSION_VERSION:
        raise ValueError("unsupported corrected OOF export extension version")
    with np.load(output_dir / "development_lines.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    draw_indices = arrays["drawLineIndex"]
    line_table = arrays["lineTable"]
    line_minutes = arrays["lineMinutes"]
    row_fold = arrays["rowFold"]
    row_weight = arrays["rowCaseWeight"]
    row_override = arrays["rowOverrideApplied"]
    row_seed = arrays["rowSeed"]
    row_block = arrays["rowBlockIndex"]
    row_canonical = arrays["rowCanonicalFold"]
    metadata = []
    with gzip.open(output_dir / "cases.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                metadata.append(json.loads(line))
    cohort = []
    cohort_path = output_dir / "cohort.jsonl.gz"
    if cohort_path.exists():
        with gzip.open(cohort_path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    cohort.append(json.loads(line))
    folds = {str(item["blockId"]): item for item in manifest["folds"]}
    fold_by_number = {int(item["fold"]): item for item in manifest["folds"]}
    block_order = {str(item["blockId"]): index
                   for index, item in enumerate(manifest["folds"])}
    zero_index = (manifest.get("overrideHandling") or {}).get(
        "zeroOverrideLineIndex")
    n_draws = int(manifest["drawCount"])
    if draw_indices.shape != (len(metadata), n_draws):
        raise ValueError("corrected OOF draw index shape mismatch")
    if len(row_fold) != len(metadata):
        raise ValueError("corrected OOF row array length mismatch")
    row_index_seen = {}
    max_score_rescore_diff = 0.0
    for row_index, item in enumerate(metadata):
        block_id = str(item.get("blockId"))
        fold_entry = folds.get(block_id)
        if fold_entry is None:
            raise ValueError(f"corrected OOF metadata references unknown block {block_id!r}")
        if int(item.get("fitFold")) != int(fold_entry["fitFold"]):
            raise ValueError("corrected OOF fitFold mismatch")
        if int(row_fold[row_index]) != int(item.get("fitFold")):
            raise ValueError("corrected OOF rowFold mismatch")
        if int(row_block[row_index]) != block_order[block_id]:
            raise ValueError("corrected OOF rowBlockIndex mismatch")
        canonical_fold = _canonical_rolling_fold(item["targetDate"])
        expected_canonical = canonical_fold["fold"] if canonical_fold else -1
        if int(row_canonical[row_index]) != int(expected_canonical):
            raise ValueError("corrected OOF rowCanonicalFold mismatch")
        if item.get("canonicalFold") != (canonical_fold["fold"]
                                         if canonical_fold else None):
            raise ValueError("corrected OOF canonicalFold metadata mismatch")
        if str(item.get("fitId")) != str(fold_entry["fitId"]):
            raise ValueError("corrected OOF row fitId disagrees with block fit")
        if str(item.get("fitManifestSha256")) != str(
                fold_entry["fitManifestSha256"]):
            raise ValueError("corrected OOF row fitManifestSha256 mismatch")
        if "fitManifestAuthoritative" in item and bool(
                item.get("fitManifestAuthoritative")) != bool(
                    fold_entry.get("fitManifestAuthoritative")):
            raise ValueError(
                "corrected OOF row fitManifestAuthoritative mismatch")
        if "fitMaxInputAvailability" in item and str(
                item.get("fitMaxInputAvailability")) != str(
                    (fold_entry.get("fitManifest") or {}).get(
                        "maxInputAvailability")):
            raise ValueError(
                "corrected OOF row fitMaxInputAvailability mismatch")
        if "fitTrainingOutcomeIdsSha256" in item:
            expected_training_sha = _canonical_sha256(
                _fit_manifest_training_ids(fold_entry.get("fitManifest")))
            if str(item.get("fitTrainingOutcomeIdsSha256")) != expected_training_sha:
                raise ValueError(
                    "corrected OOF row fitTrainingOutcomeIdsSha256 mismatch")
        if item.get("isEarlierFitFold") and int(fold_entry["fitFold"]) not in (
                EARLIER_FIT_FOLD_NUMBERS):
            raise ValueError("earlier fold flag disagrees with fit fold")
        fit_manifest = fold_entry.get("fitManifest")
        if not isinstance(fit_manifest, dict):
            raise ValueError("corrected OOF fold missing fitManifest")
        if _canonical_sha256(fit_manifest) != str(fold_entry["fitManifestSha256"]):
            raise ValueError("corrected OOF fold fitManifest hash mismatch")
        # Validate fit cutoff / input availability strictly before case origin.
        origin = replay.canonical_origin(item["origin"])
        cutoff_res = replay.resolve_cutoff(
            fit_manifest["fitInformationCutoff"], label="OOF row fit cutoff")
        if replay.parse_timestamp(cutoff_res["boundary"]) >= replay.parse_timestamp(origin):
            raise ValueError(
                f"corrected OOF row {item['caseId']} fit cutoff is not strictly "
                "before forecast origin")
        fit_max = fit_manifest.get("maxInputAvailability")
        if fit_max in (None, "") or replay.parse_timestamp(fit_max) >= \
                replay.parse_timestamp(origin):
            raise ValueError(
                f"corrected OOF row {item['caseId']} fit maxInputAvailability "
                "is not strictly before forecast origin")
        if str(item["outcomeId"]) in set(
                str(x) for x in fit_manifest.get("trainingOutcomeIds") or []):
            raise ValueError(
                f"corrected OOF row {item['caseId']} evaluated outcome appears in "
                "fit trainingOutcomeIds")
        if cutoff_res["latestIncludedDate"] >= str(item["targetDate"])[:10]:
            raise ValueError(
                f"corrected OOF row {item['caseId']} fit cutoff is not before targetDate")
        if item.get("isEarlierFitFold"):
            if canonical_fold is None or int(canonical_fold["fold"]) != int(
                    fold_entry["fitFold"]):
                raise ValueError(
                    f"earlier fold row {item['caseId']} is outside its fold window")
            try:
                replay.validate_information_cutoff(
                    fit_manifest["fitInformationCutoff"], origin=origin,
                    target_date=item["targetDate"], fold=canonical_fold,
                    context="corrected OOF earlier fold row")
            except ValueError as error:
                raise ValueError(
                    f"corrected OOF earlier fold row rejected: {error}") from error
        if str(item.get("trainingCutoff")) != str(fit_manifest["fitInformationCutoff"]):
            raise ValueError("corrected OOF row trainingCutoff mismatch")
        if abs(float(row_weight[row_index]) - float(item["caseWeight"])) > 1e-9:
            raise ValueError("corrected OOF rowCaseWeight mismatch")
        if bool(row_override[row_index]) != bool(item["overrideApplied"]):
            raise ValueError("corrected OOF overrideApplied mismatch")
        if int(row_seed[row_index]) != int(item["seed"]):
            raise ValueError("corrected OOF rowSeed mismatch")
        status = str(item.get("status"))
        if status not in ("usable", "fallback", "official_status_zero"):
            raise ValueError(f"corrected OOF metadata unexpected status {status!r}")
        if status == "fallback":
            fallback = item.get("fallbackMetadata")
            if not isinstance(fallback, dict):
                raise ValueError("corrected OOF fallback row missing fallbackMetadata")
            for key in ("source", "version", "reason", "usableDrawCount",
                        "scoringVersion", "scoringIdentity"):
                if fallback.get(key) in (None, ""):
                    raise ValueError(
                        f"corrected OOF fallback metadata missing {key}")
            if int(fallback.get("usableDrawCount")) != n_draws:
                raise ValueError("corrected OOF fallback usableDrawCount mismatch")
        elif status == "usable" and item.get("fallbackMetadata") is not None:
            raise ValueError("corrected OOF usable row carries fallback metadata")
        draw_idx = np.asarray(draw_indices[row_index], dtype=np.int64)
        if np.any(draw_idx < 0) or int(draw_idx.max()) >= int(line_table.shape[0]):
            raise ValueError("corrected OOF draw index out of bounds")
        if bool(row_override[row_index]):
            if zero_index is None or np.any(draw_idx != int(zero_index)):
                raise ValueError(
                    "corrected OOF override row does not map to zero override line")
        row_index_seen[item["caseId"]] = row_index
        boxes = {field: line_table[draw_idx, column]
                 for column, field in enumerate(model.COUNTS)}
        rescored = sl.score_box_arrays(
            boxes, mr.PRIMARY_WEIGHTS, minutes=line_minutes[draw_idx],
            context="corrected OOF verify primary draw scores")
        diff = float(np.max(np.abs(
            rescored - arrays["lineScoresPrimary"][draw_idx]))) if n_draws else 0.0
        max_score_rescore_diff = max(max_score_rescore_diff, diff)
        if diff > 1e-9:
            raise ValueError("corrected OOF stored primary scores disagree with lines")
    cohort_available = 0
    cohort_excluded = 0
    for entry in cohort:
        if entry.get("available"):
            cohort_available += 1
            if entry.get("rowIndex") not in row_index_seen.values():
                raise ValueError("corrected OOF cohort available row missing from cases")
            if str(entry["caseId"]) not in row_index_seen:
                raise ValueError("corrected OOF cohort available caseId missing")
        else:
            cohort_excluded += 1
            if entry.get("rowIndex") is not None:
                raise ValueError("corrected OOF excluded cohort entry has rowIndex")
            if not entry.get("reason"):
                raise ValueError("corrected OOF excluded cohort entry missing reason")
    if cohort and cohort_available != len(metadata):
        raise ValueError("corrected OOF cohort available count mismatch")
    coverage = manifest.get("cohortCoverage") or {}
    totals = coverage.get("totals") or {}
    if totals and int(totals.get("exportedAvailableCaseCount", len(metadata))) != len(metadata):
        raise ValueError("corrected OOF cohortCoverage exported count mismatch")
    if totals and cohort and int(totals.get("excludedCohortCaseCount", cohort_excluded)) != cohort_excluded:
        raise ValueError("corrected OOF cohortCoverage excluded count mismatch")
    stored = manifest.get("storedSampleValidation") or {}
    if stored.get("performed") and not stored.get("allValid", False):
        raise ValueError("corrected OOF stored sample validation reported failure")
    # Canonical eligibility / evidence-kind verification for exported rows.
    manifest_evidence_kind = str(manifest.get("evidenceKind") or "")
    claimed_real = bool(
        manifest_evidence_kind.strip().casefold() == "real"
        and not manifest.get("syntheticOnly")
        and manifest.get("authoritativePointInTime") is True)
    if claimed_real:
        if manifest.get("notRealEvidence") or manifest.get("syntheticOnly"):
            raise ValueError(
                "synthetic_real_evidence_conflict: real export manifest "
                "retains fixture/non-real flags")
        disposition = manifest.get("evidenceDisposition") or {}
        if disposition and (
                disposition.get("syntheticOnly")
                or disposition.get("fixtureOnly")
                or disposition.get("diagnosticOnly")
                or str(disposition.get("evidenceKind") or "").casefold()
                != "real"):
            raise ValueError(
                "synthetic_real_evidence_conflict: real export disposition "
                "contradicts claimed real evidence")
    else:
        if manifest.get("authoritativePointInTime") is True:
            raise ValueError(
                "non-real forest export cannot claim authoritativePointInTime")
        if manifest.get("evidenceKind") and str(
                manifest.get("evidenceKind")).casefold() == "real":
            raise ValueError(
                "synthetic_real_evidence_conflict: evidenceKind=real export "
                "cannot be non-authoritative")
        if manifest.get("evidenceDisposition"):
            disposition = manifest.get("evidenceDisposition") or {}
            if disposition.get("authoritativeEligible") is True \
                    or disposition.get("realEvidenceBound") is True:
                raise ValueError(
                    "non-real forest export disposition cannot claim real "
                    "authority")
    for fold_id, fold_entry in folds.items():
        fit_manifest = fold_entry.get("fitManifest") or {}
        membership = fit_manifest.get("trainingCaseMembership")
        if isinstance(membership, dict):
            rows = membership.get("rows")
            if not isinstance(rows, list) or \
                    membership.get("membershipRowsSha256") != \
                    _canonical_sha256(rows):
                raise ValueError(
                    f"corrected OOF fold {fold_id} training membership hash "
                    "mismatch")
            if membership.get("outcomeIds") != sorted({
                    str(row.get("outcomeId")) for row in rows}):
                raise ValueError(
                    f"corrected OOF fold {fold_id} training membership "
                    "outcomeIds mismatch")
            if set(str(item) for item in
                   fit_manifest.get("trainingOutcomeIds") or []) != set(
                    str(item) for item in membership.get("outcomeIds") or []):
                raise ValueError(
                    f"corrected OOF fold {fold_id} training outcome ids "
                    "disagree with membership")
        elif claimed_real:
            raise ValueError(
                f"corrected OOF fold {fold_id} real export missing exact "
                "trainingCaseMembership")
        if claimed_real:
            if not fit_manifest.get("authoritative") or \
                    str(fit_manifest.get("evidenceKind") or "").casefold() \
                    in ("synthetic_fixture", "contract_fixture",
                        "diagnostic_fixture"):
                raise ValueError(
                    f"synthetic_real_evidence_conflict: fold {fold_id} fit "
                    "manifest is not authoritative real evidence")
        elif fit_manifest.get("evidenceKind") and str(
                fit_manifest.get("evidenceKind")).casefold() in (
                "synthetic_fixture", "contract_fixture", "diagnostic_fixture",
                "unverified_real_claim"):
            if fit_manifest.get("authoritative") is True:
                raise ValueError(
                    f"synthetic_real_evidence_conflict: fold {fold_id} "
                    "diagnostic fit manifest claims authoritative=true")
    for row_index, item in enumerate(metadata):
        origin = replay.canonical_origin(item.get("origin"))
        target_day = str(item.get("targetDate") or "")[:10]
        expected_case_id = replay.case_id(
            origin, target_day, str(item.get("playerId")),
            str(item.get("gameId")))
        expected_outcome_id = mf.outcome_id(
            target_day, str(item.get("gameId")), str(item.get("playerId")))
        if str(item.get("caseId")) != expected_case_id:
            raise ValueError(
                f"corrected OOF row {item.get('caseId')} caseId disagrees "
                "with canonical identity")
        if str(item.get("outcomeId")) != expected_outcome_id:
            raise ValueError(
                f"corrected OOF row {item.get('caseId')} outcomeId disagrees "
                "with canonical identity")
        eligibility = item.get("canonicalEligibility")
        if not isinstance(eligibility, dict):
            raise ValueError(
                f"corrected OOF row {item.get('caseId')} missing canonical "
                "eligibility classification")
        if claimed_real:
            if eligibility.get("category") != "authoritative" or not \
                    eligibility.get("eligibleAuthoritative") \
                    or eligibility.get("fixtureMarked"):
                raise ValueError(
                    f"synthetic_real_evidence_conflict: real export row "
                    f"{item.get('caseId')} is not canonically authoritative "
                    f"eligible: {eligibility.get('category')} "
                    f"{eligibility.get('reason')}")
            if item.get("authoritativeEligible") is not True:
                raise ValueError(
                    f"real export row {item.get('caseId')} missing "
                    "authoritativeEligible=true")
        else:
            if item.get("authoritativeEligible") is True:
                raise ValueError(
                    f"non-real export row {item.get('caseId')} cannot claim "
                    "authoritativeEligible=true")
    # C21b: every exported fold carries a cutoff-bound tuning selection ledger
    # exactly matching the embedded fit manifest, with earlier outcomes disjoint
    # from that fold's evaluated outcomes.
    block_outcome_ids = {}
    block_target_dates = {}
    for item in metadata:
        block_id = str(item.get("blockId"))
        block_outcome_ids.setdefault(block_id, set()).add(str(item["outcomeId"]))
        block_target_dates.setdefault(block_id, set()).add(
            str(item["targetDate"])[:10])
    tuning_validation = {}
    for block_id, fold_entry in folds.items():
        fit_manifest = fold_entry.get("fitManifest")
        selection = fold_entry.get("tuningSelection")
        if not isinstance(selection, dict):
            raise ValueError(
                f"corrected OOF fold {block_id} missing cutoff-bound tuningSelection")
        validation = validate_forest_tuning_evidence(
            selection, target_block_id=block_id,
            target_fit_fold=int(fold_entry["fitFold"]),
            expected_target_block_cutoff=fold_entry.get("fitCutoff"),
            target_evaluated_outcome_ids=sorted(
                block_outcome_ids.get(block_id, set())),
            require_authoritative=bool(
                manifest.get("authoritativePointInTime")
                and fold_entry.get("fitManifestAuthoritative")),
            prediction_artifact_root=None)
        validate_fit_manifest_tuning_evidence(
            fit_manifest, selection=selection,
            target_block_id=block_id,
            target_fit_fold=int(fold_entry["fitFold"]),
            target_evaluated_outcome_ids=sorted(
                block_outcome_ids.get(block_id, set())),
            require_authoritative=bool(
                manifest.get("authoritativePointInTime")
                and fold_entry.get("fitManifestAuthoritative")))
        tuning_validation[block_id] = validation
    return {
        "applicable": True,
        "extensionVersion": manifest.get("oofExportExtensionVersion"),
        "tuningEvidenceVersion": FOREST_TUNING_EVIDENCE_VERSION,
        "tuningEvidenceValidated": True,
        "tuningEvidenceByBlock": tuning_validation,
        "blockCount": len(folds),
        "cohortRows": len(cohort),
        "cohortAvailableRows": cohort_available,
        "cohortExcludedRows": cohort_excluded,
        "storedSampleValidation": stored,
        "maxPrimaryDrawScoreDiff": max_score_rescore_diff,
        "allRowCutoffsBeforeOrigins": True,
        "allRowFitManifestsDisjointFromEvaluatedOutcomes": True,
        "noEarlierFoldLaterPoolRows": True,
        "allRowsCanonicalIdentityValid": True,
        "canonicalEligibilityVerified": True,
        "evidenceKind": manifest.get("evidenceKind"),
        "syntheticOnly": bool(manifest.get("syntheticOnly")),
        "notRealEvidence": bool(manifest.get("notRealEvidence")),
        "authoritativePointInTime": bool(
            manifest.get("authoritativePointInTime")),
    }


# ---------------------------------------------------------------------------
# Corrected forest OOF runner
def _compact_partition(partition):
    return {key: copy.deepcopy(value) for key, value in (partition or {}).items()
            if key not in ("growthDates", "donorDates")}


def run_corrected_forest_oof(
        cases, outcomes, *, corrected_manifest,
        revision_store=None,
        target_blocks=DEFAULT_OOF_TARGET_BLOCKS,
        grid=ff.TUNING_GRID,
        base_config=None,
        tuning_draw_count=160,
        export_draw_count=320,
        artifact_dir=None,
        export_dir=None,
        run_manifest_path=None,
        evidence_kind="unspecified",
        synthetic_only=False,
        require_authoritative=False,
        include_diagnostic=False,
        execution_timestamp=None,
        created_at_utc=None,
        scoring_weights=None,
        expected_manifest_sha256=None,
        dataset_manifest_sha256=None,
        verify_samples=True,
        sample_limit_per_block=20,
        verify_runner_tuning=True,
        manifest_metadata=None,
        released_comparator_export=None,
        released_provider=None,
        source_verifier=None,
        completion_check=None,
        label_resolver=None,
        source_identity_verified=False,
        fit_verifier=None,
        prediction_verifier=None,
        label_verifier=None,
        learning_objective="full"):
    """Fit corrected per-block forests, export coherent OOF lines and manifest."""
    del learning_objective
    started = time.perf_counter()
    scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    if mr.canonical_sha256(scoring_weights) != mr.canonical_sha256(mr.PRIMARY_WEIGHTS):
        raise ValueError(
            "corrected forest OOF fitting/export is evaluated under the "
            "canonical primary scoring config; alternate rules are supported "
            "for identical-draw rescoring/verification")
    manifest_check = validate_corrected_forest_manifest(
        corrected_manifest, cases=cases, outcomes=outcomes,
        expected_manifest_sha256=expected_manifest_sha256)
    evidence_kind_text = str(evidence_kind or "unspecified").strip() \
        or "unspecified"
    real_evidence_requested = bool(
        evidence_kind_text.casefold() == "real" and not synthetic_only)
    if evidence_kind_text.casefold() == "real" and synthetic_only:
        raise ValueError(
            "synthetic_real_evidence_conflict: evidence_kind='real' conflicts "
            "with synthetic_only=True")
    ignored_boolean_assertions = []
    if source_identity_verified not in (None, False):
        # D18: caller boolean assertions never replace an independent verifier.
        ignored_boolean_assertions.append("source_identity_verified")
    disposition = forest_evidence_disposition(
        corrected_manifest, outcomes,
        evidence_kind=evidence_kind_text,
        synthetic_only=bool(synthetic_only or not real_evidence_requested),
        require_authoritative=bool(require_authoritative),
        source_verifier=source_verifier if callable(source_verifier) else None,
        cases=cases)
    disposition["ignoredCallerBooleanAssertions"] = sorted(set(
        list(disposition.get("ignoredCallerBooleanAssertions") or [])
        + ignored_boolean_assertions))
    if ignored_boolean_assertions:
        disposition["blockerCodes"] = list(dict.fromkeys(
            list(disposition.get("blockerCodes") or [])
            + ["argument_boolean_authority_assertion_ignored"]))
    if real_evidence_requested:
        if disposition.get("conflict"):
            raise ValueError(
                "synthetic_real_evidence_conflict: real authoritative forest "
                "fit refused because fixture/diagnostic evidence conflicts "
                "with real mode")
        if not disposition.get("authoritativeEligible") or not \
                disposition.get("sourceIdentityVerified"):
            codes = list(disposition.get("blockerCodes") or [])
            code = codes[0] if codes else \
                "independently_verified_source_identity_required"
            raise ValueError(
                f"{code}: real authoritative forest fit unavailable without "
                "genuine independently verified frozen source identity, "
                "complete canonical case eligibility and source provenance; "
                "refusing non-authoritative data")
    strict_evidence = bool(real_evidence_requested)
    if artifact_dir is None:
        raise ValueError("artifact_dir is required for corrected forest OOF fits")
    if export_dir is None:
        raise ValueError("export_dir is required for corrected forest OOF export")
    artifact_dir = Path(artifact_dir)
    export_dir = Path(export_dir)
    timestamp = execution_timestamp or _now_utc()
    created_at = created_at_utc or timestamp
    target_blocks = tuple(str(item) for item in target_blocks)
    if not target_blocks:
        raise ValueError("at least one target block is required")
    descriptors = {
        block_id: describe_target_block(corrected_manifest, block_id)
        for block_id in target_blocks
    }
    membership_index = _manifest_membership_index(corrected_manifest)
    membership_index_available = _manifest_has_membership_entries(
        corrected_manifest)
    effective_synthetic_only = bool(
        synthetic_only or not real_evidence_requested)
    # Determine which rolling folds are needed for earlier-only tuning.
    required_tuning_folds = set()
    for block_id, descriptor in descriptors.items():
        if descriptor["isEarlierFitFold"]:
            required_tuning_folds.update(
                fold for fold in EARLIER_FIT_FOLD_NUMBERS
                if fold < descriptor["fitFold"])
        elif descriptor["fitFold"] in (5, 6):
            required_tuning_folds.update(
                fold for fold in EARLIER_FIT_FOLD_NUMBERS
                if fold < descriptor["fitFold"])
        else:
            # Corrected development split: tune settings only on genuine
            # earlier folds 1-4.
            required_tuning_folds.update(EARLIER_FIT_FOLD_NUMBERS)
    tuning_contexts = {}
    for fold_number in sorted(required_tuning_folds):
        descriptor = describe_target_block(corrected_manifest, f"fold_{fold_number}")
        context = prepare_block_training_context(
            descriptor, cases, outcomes, revision_store=revision_store,
            require_authoritative=require_authoritative,
            include_diagnostic=include_diagnostic,
            scoring_weights=scoring_weights,
            manifest=corrected_manifest,
            membership_index=membership_index,
            membership_index_available=membership_index_available,
            evidence_kind=evidence_kind_text,
            synthetic_only=effective_synthetic_only,
            strict_evidence=strict_evidence,
            source_verifier=source_verifier)
        validation = build_validation_cases(
            descriptor, cases, outcomes,
            require_authoritative=require_authoritative,
            manifest=corrected_manifest, scoring_weights=scoring_weights,
            evidence_kind=evidence_kind_text,
            strict_evidence=strict_evidence,
            source_verifier=source_verifier)
        context["validationCases"] = validation["cases"]
        context["validationInfo"] = validation
        context["revisionStore"] = revision_store
        context["labelResolver"] = label_resolver
        context["completionCheck"] = completion_check
        context["evidenceDisposition"] = disposition
        tuning_contexts[fold_number] = context
    tuning = tune_forest_on_earlier_folds(
        tuning_contexts, grid=grid, base_config=base_config,
        draw_count=int(tuning_draw_count), scoring_weights=scoring_weights,
        execution_timestamp=timestamp, revision_store=revision_store,
        label_resolver=label_resolver, completion_check=completion_check,
        evidence_disposition=disposition,
        require_authoritative=require_authoritative,
        prediction_cache_root=artifact_dir,
        fit_verifier=fit_verifier,
        prediction_verifier=prediction_verifier,
        label_verifier=label_verifier)
    # Fit target blocks using only frozen earlier-fold settings.
    fitted_blocks = []
    block_summaries = []
    artifact_records = {}
    for descriptor in descriptors.values():
        block_id = descriptor["blockId"]
        fit_fold = int(descriptor["fitFold"])
        if descriptor["isEarlierFitFold"] or fit_fold in (5, 6):
            earlier = [fold for fold in sorted(tuning_contexts)
                       if fold < fit_fold]
        else:
            earlier = [fold for fold in EARLIER_FIT_FOLD_NUMBERS
                       if fold in tuning_contexts]
        target_evaluated_ids = _derive_target_outcome_ids(
            target_block_entries=descriptor.get("entries") or [])
        selection = select_frozen_config_for_block(
            tuning, earlier_fold_numbers=earlier, target_block_id=block_id,
            target_fit_fold=fit_fold,
            target_block_cutoff=descriptor.get("fitCutoff"),
            target_validation_origin=descriptor.get(
                "earliestValidationOrigin"),
            target_evaluated_outcome_ids=target_evaluated_ids,
            target_block_entries=descriptor.get("entries") or [],
            target_validation_start=descriptor.get("validationStart"),
            target_validation_end=descriptor.get("validationEnd"),
            require_authoritative=bool(
                require_authoritative
                and disposition.get("authoritativeEligible")),
            prediction_artifact_root=artifact_dir,
            fit_verifier=fit_verifier,
            prediction_verifier=prediction_verifier,
            label_verifier=label_verifier)
        if descriptor["isEarlierFitFold"]:
            context = tuning_contexts.get(fit_fold)
            if context is None:
                context = prepare_block_training_context(
                    descriptor, cases, outcomes,
                    revision_store=revision_store,
                    require_authoritative=require_authoritative,
                    include_diagnostic=include_diagnostic,
                    scoring_weights=scoring_weights,
                    manifest=corrected_manifest,
                    membership_index=membership_index,
                    membership_index_available=membership_index_available,
                    evidence_kind=evidence_kind_text,
                    synthetic_only=effective_synthetic_only,
                    strict_evidence=strict_evidence,
                    source_verifier=source_verifier)
                validation = build_validation_cases(
                    descriptor, cases, outcomes,
                    require_authoritative=require_authoritative,
                    manifest=corrected_manifest,
                    scoring_weights=scoring_weights,
                    evidence_kind=evidence_kind_text,
                    strict_evidence=strict_evidence,
                    source_verifier=source_verifier)
                context["validationCases"] = validation["cases"]
                context["validationInfo"] = validation
        else:
            context = prepare_block_training_context(
                descriptor, cases, outcomes,
                revision_store=revision_store,
                require_authoritative=require_authoritative,
                include_diagnostic=include_diagnostic,
                scoring_weights=scoring_weights,
                manifest=corrected_manifest,
                membership_index=membership_index,
                membership_index_available=membership_index_available,
                evidence_kind=evidence_kind_text,
                synthetic_only=effective_synthetic_only,
                strict_evidence=strict_evidence,
                source_verifier=source_verifier)
            validation = build_validation_cases(
                descriptor, cases, outcomes,
                require_authoritative=require_authoritative,
                manifest=corrected_manifest, scoring_weights=scoring_weights,
                evidence_kind=evidence_kind_text,
                strict_evidence=strict_evidence,
                source_verifier=source_verifier)
            context["validationCases"] = validation["cases"]
            context["validationInfo"] = validation
        context["revisionStore"] = revision_store
        context["labelResolver"] = label_resolver
        context["completionCheck"] = completion_check
        context["evidenceDisposition"] = disposition
        candidate = fit_context_candidate(
            context, config=selection["selectedConfig"],
            execution_timestamp=timestamp,
            require_authoritative=require_authoritative,
            tuning_selection=selection)
        block_artifact_path = artifact_dir / block_id
        candidate.save(block_artifact_path)
        artifact_info = ff._artifact_info(block_artifact_path)
        artifact_records[block_id] = artifact_info
        export_artifact_info = {
            **artifact_info,
            "path": f"artifacts/{block_id}",
        }
        validation_cases = context["validationCases"]
        case_validation = validate_cases_with_fit(
            candidate, validation_cases,
            artifact_manifest=candidate.artifact_manifest,
            require_authoritative=bool(real_evidence_requested),
            require_case_input_provenance=True,
            require_canonical_eligibility=bool(require_authoritative),
            scoring_weights=scoring_weights,
            evidence_kind=evidence_kind_text)
        fitted_blocks.append({
            "descriptor": descriptor,
            "candidate": candidate,
            "validationCases": validation_cases,
            "validationInfo": context["validationInfo"],
            "fitManifest": copy.deepcopy(candidate.fit_manifest),
            "fitManifestSha256": _canonical_sha256(candidate.fit_manifest),
            "artifactManifestSha256": artifact_info["manifestSha256"],
            "artifactInfo": export_artifact_info,
            "tuningSelection": selection,
        })
        block_summaries.append({
            "blockId": block_id,
            "blockKind": descriptor["blockKind"],
            "fitFold": fit_fold,
            "isEarlierFitFold": bool(descriptor["isEarlierFitFold"]),
            "validationStart": descriptor["validationStart"],
            "validationEnd": descriptor["validationEnd"],
            "fitCutoff": candidate.training_cutoff,
            "fitId": candidate.fit_id,
            "candidateId": candidate.candidateId,
            "candidateVersion": candidate.candidateVersion,
            "config": dict(candidate.config),
            "tuningSelection": copy.deepcopy(selection),
            "fitManifestSha256": _canonical_sha256(candidate.fit_manifest),
            "fitManifestAuthoritative": bool(
                candidate.fit_manifest.get("authoritative")),
            "artifactManifestSha256": artifact_info["manifestSha256"],
            "artifactPath": str(block_artifact_path),
            "artifactFiles": artifact_info.get("files"),
            "trainingPartition": _compact_partition(candidate.partition),
            "growthDates": list(candidate.partition.get("growthDates") or []),
            "donorDates": list(candidate.partition.get("donorDates") or []),
            "trainingSnapshot": {
                key: value for key, value in context["snapshotBasis"].items()
                if key not in ("inputs", "counts")},
            "trainingSnapshotCounts": dict(
                context["snapshotBasis"].get("counts") or {}),
            "trainingCaseExclusions": dict(context["trainingCaseExclusions"]),
            "trainingCaseEligibilityReport": copy.deepcopy(
                context.get("trainingCaseEligibilityReport") or {}),
            "trainingCaseMembership": copy.deepcopy(
                candidate.fit_manifest.get("trainingCaseMembership") or {}),
            "trainingCaseMembershipSha256": _canonical_sha256(
                candidate.fit_manifest.get("trainingCaseMembership") or {}),
            "sourceFitLedger": copy.deepcopy(
                (candidate.fit_manifest.get("trainingCaseMembership") or {})
                .get("sourceFitLedger") or {}),
            "fitManifestEvidenceDisposition": copy.deepcopy(
                candidate.fit_manifest.get("evidenceDisposition")),
            "fitManifestEvidenceKind": candidate.fit_manifest.get(
                "evidenceKind"),
            "fitManifestSyntheticOnly": bool(
                candidate.fit_manifest.get("syntheticOnly")),
            "fitManifestNotRealEvidence": bool(
                candidate.fit_manifest.get("notRealEvidence")),
            "validationCohortCaseCount": context["validationInfo"]["caseCount"],
            "validationCohortOutcomeCount": context["validationInfo"]["outcomeCount"],
            "validationWeightSum": context["validationInfo"]["weightSum"],
            "validationEligibilityReport": copy.deepcopy(
                context["validationInfo"].get("canonicalEligibilityReport")
                or {}),
            "missingValidationCaseIds": list(
                context["validationInfo"]["missingCaseIds"]),
            "caseValidation": {
                "caseCount": case_validation["caseCount"],
                "allValid": case_validation["allValid"],
                "casesSha256": case_validation["casesSha256"],
            },
            "thresholds": list(descriptor.get("thresholds") or []),
        })
    export_summary = export_corrected_forest_oof(
        fitted_blocks, outcomes, output_dir=export_dir,
        draw_count=int(export_draw_count), created_at_utc=created_at,
        artifact_info=artifact_records, evidence_kind=evidence_kind_text,
        synthetic_only=effective_synthetic_only,
        authoritative=bool(
            require_authoritative and real_evidence_requested
            and disposition.get("authoritativeEligible")),
        manifest_metadata=manifest_metadata,
        verify_samples=verify_samples,
        sample_limit_per_block=sample_limit_per_block,
        evidence_disposition=disposition)
    tuning_public = {
        key: value for key, value in tuning.items()
        if not key.startswith("_")}
    tuning_public["cutoffBoundSelections"] = {
        summary["blockId"]: summary["tuningSelection"]
        for summary in block_summaries}
    tuning_public["cacheStats"] = copy.deepcopy(
        tuning.get("_cacheStats") or {})
    tuning_public["evidenceDisposition"] = _compact_evidence_disposition(
        disposition)
    grading_summary = None
    grading_blocker = None
    if released_comparator_export is not None or released_provider is not None:
        from . import ml_forest_oof as _self
        grading_summary = _self.grade_forest_oof_export(
            export_dir, cases=cases, outcomes=outcomes,
            released_export=released_comparator_export,
            released_provider=released_provider,
            scoring_weights=scoring_weights,
            evidence_kind=evidence_kind)
    else:
        grading_blocker = "released_comparator_provider_or_export_not_supplied"
    run_manifest = {
        "runManifestVersion": OOF_RUN_MANIFEST_VERSION,
        "oofRunnerVersion": OOF_RUNNER_VERSION,
        "oofExportExtensionVersion": OOF_EXPORT_EXTENSION_VERSION,
        "generatedAtUtc": _now_utc(),
        "elapsedSeconds": float(time.perf_counter() - started),
        "evidenceKind": evidence_kind_text,
        "syntheticOnly": bool(effective_synthetic_only),
        "notRealEvidence": bool(
            effective_synthetic_only or
            evidence_kind_text.casefold() != "real"),
        "evidenceDisposition": _compact_evidence_disposition(disposition),
        "realEvidenceBound": bool(disposition.get("realEvidenceBound")),
        "authoritativePointInTime": bool(
            require_authoritative and real_evidence_requested
            and disposition.get("authoritativeEligible")),
        "realEvidenceRequested": bool(real_evidence_requested),
        "canonicalEligibility": {
            "contractVersion": mr.CANONICAL_CASE_ELIGIBILITY_VERSION,
            "reportPerBlock": {
                summary["blockId"]: {
                    "training": summary.get("trainingCaseEligibilityReport"),
                    "validation": summary.get("validationEligibilityReport"),
                } for summary in block_summaries
            },
            "trainingCaseMembershipSha256": {
                summary["blockId"]: summary.get(
                    "trainingCaseMembershipSha256")
                for summary in block_summaries
            },
            "allTrainingCasesCanonicallyEligible": True,
        },
        "authorization": {
            "candidateActivated": False,
            "experimentalInactive": True,
            "defaultModelChanged": False,
            "finalFittingRequiresAuthoritativeFrozenInputs": True,
        },
        "codeVersions": {
            "featureVersion": mf.FEATURE_VERSION,
            "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
            "datasetVersion": mf.DATASET_VERSION,
            "contractVersion": mf.CONTRACT_VERSION,
            "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
            "splitManifestVersion": mr.CORRECTED_SPLIT_MANIFEST_VERSION,
            "candidateId": ff.FOREST_CANDIDATE_ID,
            "candidateVersion": ff.FOREST_CANDIDATE_VERSION,
            "forestArtifactVersion": ff.FOREST_ARTIFACT_VERSION,
            "forestExportVersion": ff.FOREST_EXPORT_VERSION,
            "replayVersion": mr.REPLAY_VERSION,
            "outputContractVersion": mr.OUTPUT_CONTRACT_VERSION,
        },
        "scoring": {
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "scoringWeights": scoring_weights,
            "canonicalScoringConfigs": {
                "primary": mr.PRIMARY_SCORING_VERSION,
                "alternate": mr.ALTERNATE_SCORING_VERSION,
                "minute": mr.MINUTE_SCORING_VERSION,
            },
            "strictBeatRule": "FPTS > threshold (ties do not beat)",
        },
        "correctedSplitManifest": {
            **manifest_check,
            "datasetManifestSha256": dataset_manifest_sha256,
        },
        "targetBlocks": list(target_blocks),
        "tuning": tuning_public,
        "frozenSelections": {
            summary["blockId"]: summary["tuningSelection"]
            for summary in block_summaries
        },
        "blocks": block_summaries,
        "artifacts": artifact_records,
        "export": {
            "directory": export_summary["directory"],
            "manifestSha256": export_summary["manifestSha256"],
            "manifestFileSha256": export_summary["manifestFileSha256"],
            "caseCount": export_summary["caseCount"],
            "lineCount": export_summary["lineCount"],
            "drawCount": export_summary["drawCount"],
            "totalBytes": export_summary["totalBytes"],
            "files": export_summary["files"],
            "cohortCoverage": export_summary["cohortCoverage"],
            "storedSampleValidation": export_summary["storedSampleValidation"],
            "zeroOverrideLineIndex": export_summary["zeroOverrideLineIndex"],
        },
        "grading": grading_summary,
        "gradingBlocker": grading_blocker,
    }
    if verify_runner_tuning:
        # Independent invariants asserted on the produced run manifest.
        blocks_by_id = {
            item["descriptor"]["blockId"]: item for item in fitted_blocks}
        for summary in block_summaries:
            selection = summary["tuningSelection"]
            fold = int(summary["fitFold"])
            descriptor = describe_target_block(corrected_manifest,
                                               summary["blockId"])
            evaluated_ids = _derive_target_outcome_ids(
                target_block_entries=descriptor.get("entries") or [])
            validation = validate_forest_tuning_evidence(
                selection, target_block_id=summary["blockId"],
                target_fit_fold=fold,
                target_validation_origin=descriptor.get(
                    "earliestValidationOrigin"),
                expected_target_block_cutoff=descriptor.get("fitCutoff"),
                target_evaluated_outcome_ids=evaluated_ids,
                require_authoritative=bool(
                    selection.get("authoritativeEligible")),
                prediction_artifact_root=artifact_dir,
                fit_verifier=fit_verifier,
                prediction_verifier=prediction_verifier,
                label_verifier=label_verifier)
            if selection["selectionSource"] == "grid_selected_on_earlier_folds":
                if fold in EARLIER_FIT_FOLD_NUMBERS + (5, 6) and any(
                        int(item) >= fold for item in
                        selection["eligibleEarlierFoldNumbers"]):
                    raise RuntimeError(
                        "frozen selection used same/later fold tuning metrics")
                if not selection["earlierFoldsUsed"]:
                    raise RuntimeError("selected config without earlier evidence")
            elif not selection.get("blocker"):
                raise RuntimeError("fallback frozen config missing blocker")
            fitted = blocks_by_id[summary["blockId"]]
            fit_manifest = fitted["fitManifest"]
            try:
                validate_fit_manifest_tuning_evidence(
                    fit_manifest, selection=selection,
                    prediction_artifact_root=artifact_dir,
                    target_block_id=summary["blockId"],
                    target_fit_fold=fold,
                    target_validation_origin=descriptor.get(
                        "earliestValidationOrigin"),
                    target_evaluated_outcome_ids=evaluated_ids,
                    require_authoritative=bool(
                        selection.get("authoritativeEligible")),
                    fit_verifier=fit_verifier,
                    prediction_verifier=prediction_verifier,
                    label_verifier=label_verifier)
            except ValueError as error:
                raise RuntimeError(
                    "fit artifact manifest tuning evidence invalid: "
                    f"{error}") from error
    run_manifest["runManifestSha256"] = _canonical_sha256(run_manifest)
    if run_manifest_path:
        _write_json(run_manifest_path, run_manifest)
    return {
        "runManifest": run_manifest,
        "export": export_summary,
        "blocks": block_summaries,
        "tuning": tuning_public,
        "artifacts": artifact_records,
        "grading": grading_summary,
        "gradingBlocker": grading_blocker,
    }


# ---------------------------------------------------------------------------
# Grading against released comparator on the same cases
_STAT_FIELDS = (
    ("minutes", None), ("pts", "pts"), ("reb", "reb"), ("ast", "ast"),
    ("stl", "stl"), ("blk", "blk"), ("tov", "tov"), ("fg3m", "fg3m"),
    ("fgm", "fgm"), ("fga", "fga"), ("ftm", "ftm"), ("fta", "fta"),
)
_METRIC_KEYS = (
    "crps", "strictBeatBrier", "medianMae", "coverage50", "width50",
    "coverage80", "width80", "pinballMedian", "p10Error", "p90Error",
)
_RARE_FIELDS = (
    ("pts", "pts"), ("reb", "reb"), ("ast", "ast"), ("stl", "stl"),
    ("blk", "blk"), ("fg3m", "fg3m"), ("tov", "tov"),
    ("minutes", None),
)


def _week_block(day):
    parsed = date.fromisoformat(str(day)[:10])
    iso = parsed.isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"


def _actual_stat_vector(outcome):
    try:
        line = mf.outcome_line_for_scoring(outcome)
    except sl.ScoringLineError:
        return None
    if line is None:
        return None
    minutes = ff._finite_float(outcome.get("minutes"))
    if minutes is None or minutes <= 0:
        return None
    values = []
    for name, field in _STAT_FIELDS:
        if name == "minutes":
            values.append(float(minutes))
        elif field == "reb":
            values.append(float(int(line["oreb"]) + int(line["dreb"])))
        else:
            values.append(float(int(line[field])))
    return np.asarray(values, dtype=np.float64)


def _stat_matrix_from_boxes(box_fields, minutes):
    if box_fields is None or minutes is None:
        return None
    n = len(minutes)
    columns = []
    for name, field in _STAT_FIELDS:
        if name == "minutes":
            columns.append(np.asarray(minutes, dtype=np.float64))
        elif field == "reb":
            columns.append(
                np.asarray(box_fields["oreb"], dtype=np.float64)
                + np.asarray(box_fields["dreb"], dtype=np.float64))
        else:
            columns.append(np.asarray(box_fields[field], dtype=np.float64))
    if any(len(column) != n for column in columns):
        return None
    return np.stack(columns, axis=1)


def _load_released_export_for_grading(*, released_export=None,
                                      released_provider=None, cases=None,
                                      export_metadata=None, primary_weights,
                                      draw_count):
    if released_export is not None and released_provider is not None:
        raise ValueError("provide released_export or released_provider, not both")
    if released_provider is not None:
        metadata_by_id = {str(item["caseId"]): item for item in export_metadata}
        case_by_id = {str(case["caseId"]): case for case in (cases or [])}
        needed = []
        for case_id in sorted(metadata_by_id):
            if case_id not in case_by_id:
                raise ValueError(
                    f"grading requires case record {case_id} for released provider")
            needed.append(case_by_id[case_id])
        if not needed:
            raise ValueError("no cases available for released comparator grading")
        export = replay.build_comparator_export(
            needed, released_provider, scoring_weights=dict(primary_weights),
            draw_count=int(draw_count),
            alternate_scoring_weights=dict(mr.ALTERNATE_WEIGHTS))
        replay.validate_comparator_export(export)
        return export, {"source": "provider_export_built"}
    if released_export is None:
        raise ValueError("released_export or released_provider is required")
    if isinstance(released_export, (str, Path)):
        export = replay.load_comparator_export(released_export)
        source = {"source": "export_path", "path": str(released_export)}
    elif isinstance(released_export, dict):
        export = copy.deepcopy(released_export)
        source = {"source": "export_mapping"}
    else:
        raise ValueError("released_export must be a path or mapping")
    replay.validate_comparator_export(export)
    if str(export.get("scoringVersion")) != str(
            model.scoring_version(dict(primary_weights))):
        export = replay.rescore_comparator_export(
            export, dict(primary_weights))
        source["rescoredToPrimary"] = True
    return export, source


def grade_forest_oof_export(
        export_dir, *, cases, outcomes, released_export=None,
        released_provider=None, scoring_weights=None, draw_count=None,
        thresholds_by_block=None, bootstrap_replicates=200,
        bootstrap_seed=mr.BOOTSTRAP_SEED, evidence_kind=None):
    """Grade corrected forest OOF draws against the released comparator.

    Metrics are matched on the exact same canonical case IDs and scored played
    outcomes.  FPTS CRPS/Brier/interval calibration are always reported; marginal
    count/rare-stat diagnostics are reported whenever complete released box
    lines are available (score-only releases explicitly record unavailability).
    """
    export_dir = Path(export_dir)
    primary = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    if model.scoring_version(primary) != mr.PRIMARY_SCORING_VERSION:
        raise ValueError("grading is defined for the canonical primary scoring config")
    export_report = ff.verify_development_export(export_dir)
    manifest = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
    with np.load(export_dir / "development_lines.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    metadata = []
    with gzip.open(export_dir / "cases.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                metadata.append(json.loads(line))
    n_draws = int(manifest["drawCount"])
    if draw_count is None:
        draw_count = n_draws
    released, released_source = _load_released_export_for_grading(
        released_export=released_export, released_provider=released_provider,
        cases=cases, export_metadata=metadata, primary_weights=primary,
        draw_count=int(draw_count))
    entries = released.get("entries") or {}
    fold_thresholds = {
        str(item["blockId"]): list(item.get("thresholds") or [])
        for item in manifest.get("folds") or []}
    if thresholds_by_block:
        fold_thresholds.update({
            str(key): list(value) for key, value in thresholds_by_block.items()})
    provider_kind = str(released.get("providerKind") or released.get(
        "provider", {}).get("providerKind") or "unknown")
    fixture_stub = provider_kind == "fixture_stub" or str(
        released.get("provider", {}).get("productionEquivalent")).casefold() == "false"
    if provider_kind == "fixture_stub":
        fixture_stub = True
    production_comparator = bool(
        provider_kind not in ("fixture_stub", "unknown")
        and not fixture_stub
        and released.get("authoritative") is not False
        and released.get("productionEquivalent") is not False)

    def baseline_draws(entry):
        if not isinstance(entry, dict):
            return None, None, None, "missing_entry"
        status = str(entry.get("coverageStatus")
                     or (entry.get("coverage") or {}).get("status") or "").casefold()
        override = bool(entry.get("externalZeroOverride")
                        or entry.get("overrideApplied"))
        if status in ("unavailable", "excluded") and not override:
            return None, None, None, str(
                (entry.get("coverage") or {}).get("reason")
                or entry.get("reason") or "unavailable")
        scores = entry.get("scoreDraws")
        boxes = entry.get("boxScoreDraws")
        minutes = entry.get("minutesDraws")
        if override:
            zeros = np.zeros(int(entry.get("drawCount") or n_draws), dtype=np.float64)
            zero_boxes = {field: np.zeros(len(zeros), dtype=np.float64)
                          for field in model.COUNTS}
            return zeros, zero_boxes, np.zeros(len(zeros), dtype=np.float64), None
        if scores is None and boxes is not None and minutes is not None:
            box_map = {field: np.asarray(boxes[field], dtype=np.float64)
                       for field in model.COUNTS}
            scores_arr = sl.score_box_arrays(
                box_map, primary,
                minutes=np.asarray(minutes, dtype=np.float64),
                context="grading released box lines")
        elif scores is not None:
            scores_arr = np.asarray(scores, dtype=np.float64)
        else:
            return None, None, None, "missing_scores"
        box_map = None
        minute_arr = None
        if boxes is not None and minutes is not None:
            box_map = {field: np.asarray(boxes[field], dtype=np.float64)
                       for field in model.COUNTS}
            minute_arr = np.asarray(minutes, dtype=np.float64)
        if not np.all(np.isfinite(scores_arr)):
            return None, None, None, "nonfinite_scores"
        return scores_arr, box_map, minute_arr, None

    forest_acc = _grading_accumulator_init()
    released_acc = _grading_accumulator_init()
    by_block = {}
    pair_diffs = []
    coverage_counts = Counter()
    excluded_reasons = Counter()
    baseline_status_counts = Counter()
    for row_index, meta in enumerate(metadata):
        case_id = str(meta["caseId"])
        outcome = outcomes.get(str(meta["outcomeId"]))
        actual = ff._safe_score_outcome(outcome, primary) if outcome else None
        actual_stat = _actual_stat_vector(outcome) if outcome else None
        if actual is None or not outcome.get("playedVerified"):
            coverage_counts["non_played_or_unscorable_forest_rows"] += 1
            continue
        coverage_counts["forest_available_played_rows"] += 1
        entry = entries.get(case_id)
        if entry is None:
            coverage_counts["missing_released_entry"] += 1
            excluded_reasons["missing_released_entry"] += 1
            continue
        baseline_status_counts[str(
            entry.get("coverageStatus")
            or (entry.get("coverage") or {}).get("status") or "unknown")] += 1
        base_scores, base_boxes, base_minutes, base_reason = baseline_draws(entry)
        if base_scores is None:
            coverage_counts["released_unavailable_or_excluded"] += 1
            excluded_reasons[str(base_reason)] += 1
            continue
        forest_idx = np.asarray(arrays["drawLineIndex"][row_index], dtype=np.int64)
        forest_scores = np.asarray(
            arrays["lineScoresPrimary"][forest_idx], dtype=np.float64)
        forest_boxes = {
            field: arrays["lineTable"][forest_idx, column].astype(np.float64)
            for column, field in enumerate(model.COUNTS)}
        forest_minutes = arrays["lineMinutes"][forest_idx].astype(np.float64)
        block_id = str(meta["blockId"])
        thresholds = fold_thresholds.get(block_id, [])
        block_entry = by_block.setdefault(block_id, {
            "blockId": block_id, "fitFold": int(meta.get("fitFold", 0)),
            "isEarlierFitFold": bool(meta.get("isEarlierFitFold")),
            "forest": _grading_accumulator_init(),
            "released": _grading_accumulator_init(),
            "pair_diffs": [],
            "commonCases": 0,
            "fullCases": 0,
            "distinctOutcomes": set(),
        })
        block_entry["fullCases"] += 1
        block_entry["commonCases"] += 1
        block_entry["distinctOutcomes"].add(str(meta["outcomeId"]))
        coverage_counts["commonScoredCases"] += 1
        coverage_counts["distinctScoredOutcomes"] += 0
        weight = float(meta.get("caseWeight", 1.0))
        week = _week_block(meta["targetDate"])
        forest_metrics = mr.case_score_metrics(
            forest_scores, actual, thresholds)
        released_metrics = mr.case_score_metrics(
            base_scores, actual, thresholds)
        forest_stats = _stat_matrix_from_boxes(forest_boxes, forest_minutes)
        released_stats = _stat_matrix_from_boxes(base_boxes, base_minutes)
        _grading_accumulate(
            forest_acc, forest_metrics, actual, actual_stat, forest_stats,
            weight, str(meta["outcomeId"]), week)
        _grading_accumulate(
            released_acc, released_metrics, actual, actual_stat, released_stats,
            weight, str(meta["outcomeId"]), week)
        _grading_accumulate(
            block_entry["forest"], forest_metrics, actual, actual_stat,
            forest_stats, weight, str(meta["outcomeId"]), week)
        _grading_accumulate(
            block_entry["released"], released_metrics, actual, actual_stat,
            released_stats, weight, str(meta["outcomeId"]), week)
        diffs = {
            key: (forest_metrics.get(key) - released_metrics.get(key))
            if forest_metrics.get(key) is not None
            and released_metrics.get(key) is not None else None
            for key in ("crps", "strictBeatBrier", "medianMae", "coverage80",
                        "width80", "pinballMedian")}
        pair_item = {
            "caseId": case_id, "outcomeId": str(meta["outcomeId"]),
            "date": str(meta["targetDate"])[:10], "weekBlock": week,
            "weight": weight, "diffs": diffs,
        }
        pair_diffs.append(pair_item)
        block_entry["pair_diffs"].append(pair_item)
    scored_outcomes = set()
    for item in pair_diffs:
        scored_outcomes.add(item["outcomeId"])
    coverage_counts["distinctScoredOutcomes"] = len(scored_outcomes)
    if not pair_diffs:
        raise ValueError(
            "no common scored cases available for released comparator grading; "
            f"reasons={dict(excluded_reasons)}")
    forest_summary = _grading_accumulator_summary(forest_acc)
    released_summary = _grading_accumulator_summary(released_acc)
    block_summaries = {}
    for block_id, block_entry in sorted(by_block.items()):
        block_summaries[block_id] = {
            "blockId": block_id,
            "fitFold": block_entry["fitFold"],
            "isEarlierFitFold": block_entry["isEarlierFitFold"],
            "commonScoredCases": block_entry["commonCases"],
            "fullCases": block_entry["fullCases"],
            "distinctScoredOutcomes": len(block_entry["distinctOutcomes"]),
            "forest": _grading_accumulator_summary(block_entry["forest"]),
            "released": _grading_accumulator_summary(block_entry["released"]),
            "pairedComparison": _summarize_grading_pair(
                block_entry["pair_diffs"], replicates=int(bootstrap_replicates),
                seed=int(bootstrap_seed)),
        }
    paired = _summarize_grading_pair(
        pair_diffs, replicates=int(bootstrap_replicates),
        seed=int(bootstrap_seed))
    report_kind = str(evidence_kind or manifest.get("evidenceKind")
                      or "unspecified")
    report = {
        "gradingVersion": OOF_GRADING_VERSION,
        "evidenceKind": report_kind,
        "syntheticOnly": bool(manifest.get("syntheticOnly")),
        "notRealEvidence": bool(manifest.get("notRealEvidence")),
        "diagnosticOnly": bool(
            manifest.get("notRealEvidence")
            or report_kind.casefold() != "real"),
        "fixtureOnly": bool(
            manifest.get("syntheticOnly")
            or report_kind.casefold() in _FIXTURE_EVIDENCE_KINDS),
        "authoritativeEligible": bool(
            manifest.get("authoritativePointInTime")
            and manifest.get("realEvidenceBound")),
        "evidenceDisposition": copy.deepcopy(
            manifest.get("evidenceDisposition")),
        "productionComparator": production_comparator,
        "fixtureStubComparator": bool(fixture_stub),
        "comparatorClassification": (
            "fixture_stub_non_production" if fixture_stub else
            ("production_equivalent" if production_comparator else "unspecified")),
        "releasedComparator": {
            "providerId": released.get("providerId"),
            "providerVersion": released.get("providerVersion"),
            "providerKind": provider_kind,
            "sourceFitManifestSha256": released.get("sourceFitManifestSha256"),
            "exportChecksum": released.get("checksum"),
            "scoringVersion": released.get("scoringVersion"),
            "drawCount": int(released.get("drawCount") or 0),
            **released_source,
        },
        "forestExport": {
            "directory": str(export_dir),
            "manifestSha256": manifest.get("manifestSha256"),
            "manifestFileSha256": _sha256_file(export_dir / "manifest.json"),
            "drawCount": n_draws,
        },
        "scoring": {
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "scoringWeights": primary,
            "strictBeatRule": "FPTS > threshold (ties do not beat)",
            "thresholdsByBlock": fold_thresholds,
        },
        "cohort": {
            **dict(coverage_counts),
            "baselineStatusCounts": dict(sorted(baseline_status_counts.items())),
            "excludedReasons": dict(sorted(excluded_reasons.items())),
            "fullExportedCases": len(metadata),
            "commonScoredCases": len(pair_diffs),
            "distinctScoredOutcomes": len(scored_outcomes),
        },
        "metrics": {
            "forest": forest_summary,
            "released": released_summary,
        },
        "pairedComparisons": {
            "forest_minus_released": paired,
        },
        "byBlock": block_summaries,
        "statMarginalDiagnostics": {
            "forest": _grading_stat_diagnostics(forest_acc),
            "released": _grading_stat_diagnostics(released_acc),
        },
        "notes": [
            "Matched on exact canonical case IDs and scored played outcomes.",
            "Count/rare-stat diagnostics require complete released box lines; "
            "score-only releases explicitly record unavailable count diagnostics.",
            "A fixture-stub comparator is non-production diagnostic evidence only.",
        ],
    }
    return report


def _grading_accumulator_init():
    return {
        "weight": 0.0, "cases": 0, "outcomes": set(),
        "sums": defaultdict(float), "threshold_brier": defaultdict(lambda: [0.0, 0.0]),
        "stats": {
            name: {
                "weight": 0.0, "actualSum": 0.0, "predSum": 0.0,
                "absErrSum": 0.0, "crpsSum": 0.0, "cov80Sum": 0.0,
                "width80Sum": 0.0, "cov50Sum": 0.0, "width50Sum": 0.0,
                "cases": 0, "rare": {
                    f"{field}>={threshold:g}": {
                        "predSum": 0.0, "actualSum": 0.0,
                        "brierSum": 0.0, "weight": 0.0}
                    for field, threshold in RARE_STAT_THRESHOLDS
                    if (field == "minutes" and name == "minutes")
                    or (field == name and name != "minutes")},
            } for name, _ in _STAT_FIELDS},
        "raw_counts": 0,
    }


def _grading_accumulate(acc, metrics, actual, actual_stat, stat_matrix, weight,
                        outcome_id, week_block):
    acc["weight"] += weight
    acc["cases"] += 1
    acc["outcomes"].add(outcome_id)
    for key in _METRIC_KEYS:
        value = metrics.get(key)
        if value is not None:
            acc["sums"][key] += weight * float(value)
    for threshold, probability in (metrics.get("strictBeatProbabilities") or {}).items():
        outcome = 1.0 if float(actual) > float(threshold) else 0.0
        entry = acc["threshold_brier"][float(threshold)]
        entry[0] += weight * float((float(probability) - outcome) ** 2)
        entry[1] += weight
    if actual_stat is None:
        return
    if stat_matrix is None:
        acc["raw_counts"] += 1
        return
    means = stat_matrix.mean(axis=0)
    q10 = np.quantile(stat_matrix, 0.10, axis=0)
    q25 = np.quantile(stat_matrix, 0.25, axis=0)
    q75 = np.quantile(stat_matrix, 0.75, axis=0)
    q90 = np.quantile(stat_matrix, 0.90, axis=0)
    crps_values = ff._crps_vectorized(stat_matrix, actual_stat)
    for column, (name, _) in enumerate(_STAT_FIELDS):
        stat_acc = acc["stats"][name]
        stat_acc["weight"] += weight
        stat_acc["cases"] += 1
        stat_acc["actualSum"] += weight * float(actual_stat[column])
        stat_acc["predSum"] += weight * float(means[column])
        stat_acc["absErrSum"] += weight * float(abs(means[column] - actual_stat[column]))
        stat_acc["crpsSum"] += weight * float(crps_values[column])
        stat_acc["cov80Sum"] += weight * float(
            1.0 if q10[column] <= actual_stat[column] <= q90[column] else 0.0)
        stat_acc["width80Sum"] += weight * float(q90[column] - q10[column])
        stat_acc["cov50Sum"] += weight * float(
            1.0 if q25[column] <= actual_stat[column] <= q75[column] else 0.0)
        stat_acc["width50Sum"] += weight * float(q75[column] - q25[column])
        discrete_columns = [name] if name != "reb" else ["reb"]
        for field, threshold in RARE_STAT_THRESHOLDS:
            if field == "minutes" and name != "minutes":
                continue
            if field == "minutes" and name == "minutes":
                column_values = stat_matrix[:, column]
            elif field == name and name != "minutes":
                column_values = stat_matrix[:, column]
            else:
                continue
            key = f"{field}>={threshold:g}"
            if key not in stat_acc["rare"]:
                continue
            predicted = float(np.mean(column_values >= threshold))
            actual_flag = 1.0 if float(actual_stat[column]) >= threshold else 0.0
            rare_acc = stat_acc["rare"][key]
            rare_acc["predSum"] += weight * predicted
            rare_acc["actualSum"] += weight * actual_flag
            rare_acc["brierSum"] += weight * ((predicted - actual_flag) ** 2)
            rare_acc["weight"] += weight


def _grading_accumulator_summary(acc):
    weight = float(acc["weight"])
    metrics = {}
    if weight > 0:
        for key in _METRIC_KEYS:
            if acc["sums"].get(key) is not None:
                metrics[key] = float(acc["sums"][key] / weight)
    return {
        "cases": acc["cases"],
        "distinctOutcomes": len(acc["outcomes"]),
        "weightSum": weight,
        "metrics": metrics if weight > 0 else None,
        "strictBeatBrierByThreshold": {
            str(threshold): (value / total if total > 0 else None)
            for threshold, (value, total) in sorted(acc["threshold_brier"].items())},
        "countDiagnosticsAvailable": bool(acc["cases"] > 0 and acc["raw_counts"] == 0),
        "countDiagnosticsUnavailableCases": acc["raw_counts"],
    }


def _summarize_grading_pair(diffs, *, replicates, seed):
    if not diffs:
        return {"commonCases": 0, "metrics": {}, "bootstrap": None}
    weight_sum = sum(float(item["weight"]) for item in diffs)
    sums = defaultdict(float)
    for item in diffs:
        for key, value in item["diffs"].items():
            if value is not None:
                sums[key] += float(item["weight"]) * float(value)
    wins = sum(1 for item in diffs
               if item["diffs"].get("crps") is not None
               and item["diffs"]["crps"] < -1e-12)
    losses = sum(1 for item in diffs
                 if item["diffs"].get("crps") is not None
                 and item["diffs"]["crps"] > 1e-12)
    ties = sum(1 for item in diffs
               if item["diffs"].get("crps") is not None
               and abs(item["diffs"]["crps"]) <= 1e-12)
    bootstrap = mr.paired_block_bootstrap(
        diffs, replicates=int(replicates), seed=int(seed))
    return {
        "commonCases": len(diffs),
        "weightSum": float(weight_sum),
        "weightedMetricDifferences": {
            key: (value / weight_sum if weight_sum > 0 else None)
            for key, value in sorted(sums.items())},
        "crpsWinTieLoss": {"wins": wins, "ties": ties, "losses": losses,
                           "rule": "win when forest CRPS < released CRPS"},
        "pairedBlockBootstrap": bootstrap,
    }


def _grading_stat_diagnostics(acc):
    diagnostics = {}
    for name, _ in _STAT_FIELDS:
        stat = acc["stats"][name]
        weight = float(stat["weight"])
        if weight <= 0:
            diagnostics[name] = {"cases": stat["cases"], "available": False}
            continue
        rare = {}
        for key, rare_acc in sorted(stat["rare"].items()):
            rare_weight = float(rare_acc["weight"])
            rare[key] = {
                "predictedProbability": (rare_acc["predSum"] / rare_weight
                                         if rare_weight > 0 else None),
                "actualFrequency": (rare_acc["actualSum"] / rare_weight
                                    if rare_weight > 0 else None),
                "brier": (rare_acc["brierSum"] / rare_weight
                          if rare_weight > 0 else None),
                "weight": rare_weight,
            }
        diagnostics[name] = {
            "cases": stat["cases"],
            "weight": weight,
            "actualMean": stat["actualSum"] / weight,
            "predictedMean": stat["predSum"] / weight,
            "bias": (stat["predSum"] - stat["actualSum"]) / weight,
            "meanAbsError": stat["absErrSum"] / weight,
            "drawCrps": stat["crpsSum"] / weight,
            "coverage80": stat["cov80Sum"] / weight,
            "width80": stat["width80Sum"] / weight,
            "coverage50": stat["cov50Sum"] / weight,
            "width50": stat["width50Sum"] / weight,
            "rare": rare,
        }
    return diagnostics


# ---------------------------------------------------------------------------
# A10 per-block component package / manifest handoff
def _synthetic_fixture_fit_manifest(*, fit_cutoff, component_id, fold_label,
                                    execution_timestamp):
    cutoff = replay.resolve_cutoff(fit_cutoff, label="fit cutoff")
    available_dt = replay.parse_timestamp(cutoff["boundary"]) - timedelta(hours=1)
    inputs = [{
        "source": "synthetic_fixture_input",
        "revisionId": f"a08-synthetic-{component_id}-{fold_label}",
        "availableAt": available_dt.isoformat(),
        "evidenceQuality": "recorded_observation",
    }]
    cutoffs = {role: cutoff["value"] for role in replay.FIT_ARTIFACT_ROLES}
    return replay.make_fit_manifest(
        fit_information_cutoff=cutoff["value"],
        max_input_availability=available_dt.isoformat(),
        max_input_availability_quality="recorded_observation",
        max_input_availability_source="supplied",
        training_outcome_ids=[f"synthetic_training_outcome|{fold_label}"],
        training_outcome_date_range={
            "from": mf.SPLIT_TRAINING[0],
            "to": cutoff["latestIncludedDate"]},
        model_version=f"synthetic-baseline-{component_id}-1",
        calibration_version="synthetic-calibration-1",
        preprocessing_version="synthetic-preprocessing-1",
        feature_version=mf.FEATURE_VERSION,
        fit_type="retrospective_reconstruction",
        retrospective=True,
        execution_timestamp=execution_timestamp,
        inputs=inputs,
        artifact_cutoffs=cutoffs,
        calibration_information_cutoff=cutoff["value"])


def _load_outcome_map(outcomes):
    if isinstance(outcomes, dict):
        return {str(key): value for key, value in outcomes.items()}
    result = {}
    for item in outcomes or ():
        if isinstance(item, dict) and item.get("outcomeId") is not None:
            result[str(item["outcomeId"])] = item
    return result


def _baseline_prediction_from_entry(entry, *, component_id, component_version,
                                    primary_weights, draw_count):
    if not isinstance(entry, dict):
        return {
            "candidateId": component_id,
            "candidateVersion": component_version,
            "outputKind": "rescoreable_box",
            "status": "excluded",
            "reason": "missing_released_entry",
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "origin": None, "gameId": None, "playerId": None,
            "seed": 0,
            "coverage": {"status": "excluded",
                         "reason": "missing_released_entry"},
            "excluded": True, "available": False,
        }
    coverage = entry.get("coverage") if isinstance(entry.get("coverage"), dict) else {}
    status = str(entry.get("coverageStatus")
                 or coverage.get("status") or "unknown").casefold()
    override = bool(entry.get("externalZeroOverride")
                    or entry.get("overrideApplied"))
    reason = str(coverage.get("reason") or entry.get("reason") or status)
    if override:
        status = "official_status_zero"
        reason = "official_status_override"
    base = {
        "candidateId": component_id,
        "candidateVersion": str(component_version),
        "outputKind": "rescoreable_box",
        "status": status,
        "reason": reason,
        "scoringVersion": mr.PRIMARY_SCORING_VERSION,
        "featureVersion": entry.get("featureVersion", mf.FEATURE_VERSION),
        "origin": entry.get("origin"),
        "gameId": str(entry.get("gameId")) if entry.get("gameId") is not None else None,
        "playerId": str(entry.get("playerId")) if entry.get("playerId") is not None else None,
        "seed": int(entry.get("seed") or 0),
        "caseId": entry.get("caseId"),
        "trainingCutoff": entry.get("trainingCutoff"),
        "provenance": {
            "source": component_id,
            "candidateId": component_id,
            "providerId": entry.get("providerId"),
            "providerVersion": entry.get("providerVersion"),
            "providerKind": entry.get("providerKind"),
        },
    }
    if status in ("unavailable", "excluded", "unknown"):
        base.update({
            "status": "excluded", "reason": reason or "unavailable",
            "coverage": {"status": "excluded", "reason": reason or "unavailable"},
            "excluded": True, "available": False,
        })
        return base
    boxes = entry.get("boxScoreDraws")
    minutes = entry.get("minutesDraws")
    if status == "official_status_zero" or override:
        n = int(entry.get("drawCount") or draw_count)
        base.update({
            "forecastBasis": "official_status_zero",
            "overrideApplied": True,
            "coverage": {"status": "official_status_zero",
                         "reason": "official_status_override",
                         "overrideApplied": True},
            "drawCount": n,
            "boxScoreDraws": {field: [0] * n for field in model.COUNTS},
            "minutesDraws": [0.0] * n,
            "scoreDraws": [0.0] * n,
            "scenarioIds": [f"{entry.get('caseId')}::override::{i:04d}"
                            for i in range(n)],
        })
        return base
    if not isinstance(boxes, dict) or minutes is None:
        base.update({
            "status": "excluded",
            "reason": "released_score_only_without_complete_lines",
            "coverage": {"status": "excluded",
                         "reason": "released_score_only_without_complete_lines"},
            "excluded": True, "available": False,
        })
        return base
    box_map = {field: np.asarray(boxes[field], dtype=np.float64)
               for field in model.COUNTS}
    minute_arr = np.asarray(minutes, dtype=np.float64)
    sl.resolve_box_arrays(box_map, context="A10 baseline box lines",
                          require_complete=True)
    sl.validate_minutes_array(
        minute_arr, label="A10 baseline minutes",
        length=len(minute_arr), allow_zero=True)
    scores = sl.score_box_arrays(
        box_map, primary_weights, minutes=minute_arr,
        context="A10 baseline primary score")
    n = int(len(scores))
    box_lists = {
        field: [int(v) for v in box_map[field].tolist()]
        for field in model.COUNTS
    }
    base.update({
        "coverage": {
            "status": status,
            "reason": reason,
            **({"fallbackReason": reason} if status == "fallback" else {}),
        },
        "drawCount": n,
        "boxScoreDraws": box_lists,
        "minutesDraws": [float(v) for v in minute_arr.tolist()],
        "scoreDraws": [float(v) for v in scores.tolist()],
        "scenarioIds": [f"{entry.get('caseId')}::draw::{i:04d}"
                        for i in range(n)],
        "forecastBasis": entry.get("forecastBasis") or "released_comparator",
    })
    if status == "fallback":
        meta = mpc.build_fallback_metadata(
            source=str(entry.get("providerId") or component_id),
            version=str(entry.get("providerVersion") or component_version),
            reason=reason,
            usable_draw_count=n,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            scoring_weights=primary_weights,
            delegated_to_released=True,
            extra={"providerKind": entry.get("providerKind")})
        if str(entry.get("providerKind") or "").casefold() == "fixture_stub":
            meta["providerKind"] = "fixture_stub"
        base["fallbackMetadata"] = copy.deepcopy(meta)
        base["fallback"] = True
        base["coverage"]["fallback"] = copy.deepcopy(meta)
    return base


def build_forest_a10_package(
        export_dir, *, output_dir, cases, outcomes, released_export=None,
        baseline_component_id="released_baseline",
        baseline_component_version=None,
        baseline_fit_manifests=None,
        evidence_kind=None, synthetic_only=None,
        component_id=FOREST_A10_COMPONENT_ID,
        execution_timestamp=None, validate=True,
        write_complete_package=True):
    """Build forest component + optional complete A10a input package.

    Always writes the forest component bundle and A10 handoff manifest with
    representation, per-block fit manifest hashes, artifact hashes and cutoffs.
    When a released comparator export and baseline fit manifests are available
    (or explicitly generated for a synthetic fixture run), a complete
    ``a10-input-package.json`` is written and validated with
    ``ml_ensemble_evidence.validate_ensemble_package``.
    """
    export_dir = Path(export_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    export_report = ff.verify_development_export(export_dir)
    manifest = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
    with np.load(export_dir / "development_lines.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    metadata = []
    with gzip.open(export_dir / "cases.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                metadata.append(json.loads(line))
    cohort = []
    with gzip.open(export_dir / "cohort.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                cohort.append(json.loads(line))
    outcome_map = _load_outcome_map(outcomes)
    primary = dict(mr.PRIMARY_WEIGHTS)
    folds = {str(item["blockId"]): item for item in manifest["folds"]}
    metadata_by_id = {str(item["caseId"]): item for item in metadata}
    timestamp = execution_timestamp or manifest.get("createdAtUtc") or _now_utc()
    # Resolve evidence label honestly.
    if evidence_kind is None:
        evidence_kind = manifest.get("evidenceKind") or "unspecified"
    evidence_kind = str(evidence_kind or "unspecified").strip() or "unspecified"
    synthetic = (bool(manifest.get("syntheticOnly"))
                 if synthetic_only is None else bool(synthetic_only))
    if evidence_kind.casefold() != "real":
        synthetic = True
    manifest_authoritative = bool(
        evidence_kind.casefold() == "real"
        and manifest.get("authoritativePointInTime") is True
        and manifest.get("notRealEvidence") is False
        and not manifest.get("syntheticOnly")
        and not synthetic)
    if evidence_kind.casefold() == "real" and not manifest_authoritative:
        raise ValueError(
            "independently_verified_source_identity_required: real forest A10 "
            "package requires an authoritative export manifest; refusing "
            "non-authoritative real claim")
    export_disposition = copy.deepcopy(
        manifest.get("evidenceDisposition") or {})
    export_canonical_eligibility = copy.deepcopy(
        manifest.get("canonicalEligibility") or {})
    # Build fitManifests mapping for bundle-level lookups.
    bundle_fit_manifests = {}
    for block_id, fold in folds.items():
        fold_manifest = copy.deepcopy(fold["fitManifest"])
        fit_fold = int(fold["fitFold"])
        for key in {str(fit_fold), f"fold_{fit_fold}", block_id}:
            bundle_fit_manifests[key] = fold_manifest
        if fold["blockKind"] == "corrected_development_split":
            for key in ("5", "6", "development", "split_development"):
                bundle_fit_manifests[key] = fold_manifest

    component_version = manifest["candidateVersion"]
    forest_records = []
    for cohort_entry in sorted(
            cohort, key=lambda item: (
                str(item.get("targetDate", "")), str(item.get("origin", "")),
                str(item.get("gameId", "")), str(item.get("playerId", "")),
                str(item.get("caseId", "")))):
        case_id = str(cohort_entry["caseId"])
        meta = metadata_by_id.get(case_id)
        block_id = str(cohort_entry["blockId"])
        fold = folds.get(block_id)
        if fold is None:
            raise ValueError(f"A10 package case references unknown block {block_id}")
        target_day = str(cohort_entry["targetDate"])[:10]
        canonical_fold = _canonical_rolling_fold(target_day)
        outcome = outcome_map.get(str(cohort_entry["outcomeId"]))
        if outcome is None:
            raise ValueError(
                f"A10 package missing outcome for cohort case {case_id}")
        fit_manifest = copy.deepcopy(fold["fitManifest"])
        fit_manifest_sha = fold["fitManifestSha256"]
        record = {
            "caseId": case_id,
            "outcomeId": str(cohort_entry["outcomeId"]),
            "origin": cohort_entry["origin"],
            "targetDate": target_day,
            "gameId": str(cohort_entry["gameId"]),
            "playerId": str(cohort_entry["playerId"]),
            "featureVersion": mf.FEATURE_VERSION,
            "originVersion": replay.ORIGIN_VERSION,
            "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "caseWeight": float(cohort_entry["caseWeight"]),
            "blockId": block_id,
            "fitBlockFold": int(fold["fitFold"]),
            "isEarlierFitFold": bool(fold["isEarlierFitFold"]),
            "split": str(cohort_entry.get("split") or
                         ("development" if block_id == "split_development"
                          else block_id + "_validation")),
            "leadBucket": (meta or cohort_entry).get("leadBucket"),
            "historyBucket": (meta or cohort_entry).get("historyBucket"),
            "roleBucket": (meta or cohort_entry).get("roleBucket"),
            "trainingCutoff": fit_manifest["fitInformationCutoff"],
            "fitManifest": fit_manifest,
            "fitManifestSha256": fit_manifest_sha,
            "artifactCutoffs": copy.deepcopy(fit_manifest.get("artifactCutoffs")),
            "artifactManifestSha256": fold.get("artifactManifestSha256"),
            "outcome": copy.deepcopy(outcome),
            "canonicalEligibility": copy.deepcopy(
                (meta or cohort_entry).get("canonicalEligibility")),
            "evidenceKind": evidence_kind,
            "authoritativeEligible": bool(
                (meta or cohort_entry).get("authoritativeEligible")
                and manifest_authoritative),
        }
        if canonical_fold is not None:
            record["fold"] = int(canonical_fold["fold"])
            record["foldInfo"] = copy.deepcopy(canonical_fold)
        if meta is None or not cohort_entry.get("available"):
            reason = str(cohort_entry.get("reason") or "candidate_unavailable")
            prediction = {
                "candidateId": component_id,
                "candidateVersion": component_version,
                "outputKind": "rescoreable_box",
                "status": "excluded",
                "reason": reason,
                "coverage": {"status": "excluded", "reason": reason},
                "scoringVersion": mr.PRIMARY_SCORING_VERSION,
                "featureVersion": mf.FEATURE_VERSION,
                "origin": cohort_entry["origin"],
                "gameId": str(cohort_entry["gameId"]),
                "playerId": str(cohort_entry["playerId"]),
                "seed": int(cohort_entry.get("seed") or 0),
                "trainingCutoff": fit_manifest["fitInformationCutoff"],
                "excluded": True,
                "available": False,
                "evidenceError": {"reasonCode": reason},
            }
            record["prediction"] = prediction
        else:
            row_index = int(meta["rowIndex"])
            draw_idx = np.asarray(
                arrays["drawLineIndex"][row_index], dtype=np.int64)
            boxes = {
                field: [int(v) for v in
                        arrays["lineTable"][draw_idx, column].tolist()]
                for column, field in enumerate(model.COUNTS)
            }
            minutes = [float(v) for v in arrays["lineMinutes"][draw_idx].tolist()]
            scores = [float(v) for v in arrays["lineScoresPrimary"][draw_idx].tolist()]
            status = str(meta.get("status"))
            prediction = {
                "candidateId": component_id,
                "candidateVersion": component_version,
                "outputKind": "rescoreable_box",
                "status": status,
                "reason": meta.get("reason"),
                "forecastBasis": meta.get("forecastBasis"),
                "coverage": copy.deepcopy(meta.get("coverage") or
                                          {"status": status}),
                "scoringVersion": mr.PRIMARY_SCORING_VERSION,
                "featureVersion": mf.FEATURE_VERSION,
                "origin": meta["origin"],
                "gameId": str(meta["gameId"]),
                "playerId": str(meta["playerId"]),
                "seed": int(meta["seed"]),
                "drawCount": int(manifest["drawCount"]),
                "scenarioIds": [f"{case_id}::draw::{index:04d}"
                                for index in range(int(manifest["drawCount"]))],
                "boxScoreDraws": boxes,
                "minutesDraws": minutes,
                "scoreDraws": scores,
                "trainingCutoff": fit_manifest["fitInformationCutoff"],
                "provenance": copy.deepcopy(meta.get("provenanceSummary") or {}),
            }
            if meta.get("overrideApplied"):
                prediction["overrideApplied"] = True
                prediction["forecastBasis"] = "official_status_zero"
            if status == "fallback":
                prediction["fallback"] = True
                prediction["fallbackMetadata"] = copy.deepcopy(
                    meta.get("fallbackMetadata"))
            if meta.get("predictionOutcome"):
                prediction["predictionOutcome"] = copy.deepcopy(
                    meta["predictionOutcome"])
            record["prediction"] = prediction
        forest_records.append(record)
    forest_bundle = {
        "bundleVersion": "part2-task8-component-bundle-2",
        "componentId": component_id,
        "componentVersion": component_version,
        "componentRole": "task3_forest_box",
        "outputKind": "rescoreable_box",
        "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
        "scoringVersion": mr.PRIMARY_SCORING_VERSION,
        "scoringWeights": primary,
        "featureVersion": mf.FEATURE_VERSION,
        "originVersion": replay.ORIGIN_VERSION,
        "replayVersion": mr.REPLAY_VERSION,
        "outputContractVersion": mr.OUTPUT_CONTRACT_VERSION,
        "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
        "outOfFold": True,
        "trainingCutoff": None,
        "sourceVersions": {
            "candidateId": ff.FOREST_CANDIDATE_ID,
            "candidateVersion": ff.FOREST_CANDIDATE_VERSION,
            "forestArtifactVersion": ff.FOREST_ARTIFACT_VERSION,
            "forestExportVersion": ff.FOREST_EXPORT_VERSION,
            "oofRunnerVersion": OOF_RUNNER_VERSION,
        },
        "provenance": {
            "source": "corrective_a08_forest_oof_export",
            "evidenceKind": evidence_kind,
            "syntheticOnly": bool(synthetic),
            "notRealEvidence": bool(
                synthetic or evidence_kind.casefold() != "real"
                or not manifest_authoritative),
            "fixtureOnly": bool(synthetic),
            "diagnosticOnly": bool(not manifest_authoritative),
            "authoritativeEligible": bool(manifest_authoritative),
            "realEvidenceBound": bool(manifest_authoritative),
            "activationAllowed": False,
            "candidateActive": False,
            "exportManifestSha256": manifest.get("manifestSha256"),
            "evidenceDisposition": export_disposition,
            "canonicalEligibility": export_canonical_eligibility,
            "canonicalEligibilityContractVersion":
                mr.CANONICAL_CASE_ELIGIBILITY_VERSION,
        },
        "canonicalEligibility": export_canonical_eligibility,
        "evidenceDisposition": export_disposition,
        "fitManifests": bundle_fit_manifests,
        "cases": forest_records,
    }
    forest_bundle_path = output_dir / "forest-component-bundle.json"
    _write_json(forest_bundle_path, forest_bundle)
    # Baseline / complete package construction.
    blocker = None
    package_validation = None
    package_path = None
    baseline_bundle = None
    released = None
    released_source = None
    if released_export is not None:
        try:
            released, released_source = _load_released_export_for_grading(
                released_export=released_export, cases=cases,
                export_metadata=metadata, primary_weights=primary,
                draw_count=int(manifest["drawCount"]))
        except Exception as error:
            blocker = f"released_comparator_export_invalid: {error}"
            released = None
    else:
        blocker = "released_comparator_export_not_supplied"
    if released is not None:
        provider_kind = str(released.get("providerKind") or
                            (released.get("provider") or {}).get("providerKind")
                            or "unknown")
        release_fixture = provider_kind == "fixture_stub"
        baseline_version = str(
            baseline_component_version or released.get("providerVersion")
            or "released-comparator-1")
        # Resolve baseline fit manifests: supplied for real/fixture, or
        # explicitly synthetic in a synthetic fixture run.
        fit_map = baseline_fit_manifests
        if fit_map is None and (release_fixture or synthetic):
            fit_map = {}
            for block_id, fold in folds.items():
                fit_map[block_id] = _synthetic_fixture_fit_manifest(
                    fit_cutoff=fold["fitCutoff"],
                    component_id=baseline_component_id,
                    fold_label=block_id,
                    execution_timestamp=timestamp)
        if not isinstance(fit_map, dict) or not fit_map:
            blocker = (
                "baseline_fit_manifests_unavailable: real released baseline "
                "requires genuine per-block A01a fit manifests from A03b")
        else:
            baseline_records = []
            for cohort_entry in sorted(
                    cohort, key=lambda item: (
                        str(item.get("targetDate", "")),
                        str(item.get("origin", "")),
                        str(item.get("caseId", "")))):
                case_id = str(cohort_entry["caseId"])
                target_day = str(cohort_entry["targetDate"])[:10]
                canonical_fold = _canonical_rolling_fold(target_day)
                block_id = str(cohort_entry["blockId"])
                fold = folds[block_id]
                fit_manifest = fit_map.get(block_id) or fit_map.get(
                    str(fold["fitFold"])) or fit_map.get(
                    int(fold["fitFold"]))
                if fit_manifest is None:
                    raise ValueError(
                        f"baseline fit manifest missing for block {block_id}")
                fit_manifest = copy.deepcopy(fit_manifest)
                outcome = outcome_map.get(str(cohort_entry["outcomeId"]))
                entry = (released.get("entries") or {}).get(case_id)
                prediction = _baseline_prediction_from_entry(
                    entry, component_id=baseline_component_id,
                    component_version=baseline_version,
                    primary_weights=primary,
                    draw_count=int(manifest["drawCount"]))
                prediction.setdefault("origin", cohort_entry["origin"])
                prediction.setdefault("gameId", str(cohort_entry["gameId"]))
                prediction.setdefault("playerId", str(cohort_entry["playerId"]))
                prediction["trainingCutoff"] = fit_manifest["fitInformationCutoff"]
                if prediction.get("candidateId") != baseline_component_id:
                    prediction["candidateId"] = baseline_component_id
                record = {
                    "caseId": case_id,
                    "outcomeId": str(cohort_entry["outcomeId"]),
                    "origin": cohort_entry["origin"],
                    "targetDate": target_day,
                    "gameId": str(cohort_entry["gameId"]),
                    "playerId": str(cohort_entry["playerId"]),
                    "featureVersion": mf.FEATURE_VERSION,
                    "originVersion": replay.ORIGIN_VERSION,
                    "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
                    "scoringVersion": mr.PRIMARY_SCORING_VERSION,
                    "caseWeight": float(cohort_entry["caseWeight"]),
                    "blockId": block_id,
                    "split": str(cohort_entry.get("split") or
                                 ("development" if block_id == "split_development"
                                  else block_id + "_validation")),
                    "trainingCutoff": fit_manifest["fitInformationCutoff"],
                    "fitManifest": fit_manifest,
                    "artifactCutoffs": copy.deepcopy(
                        fit_manifest.get("artifactCutoffs")),
                    "outcome": copy.deepcopy(outcome),
                    "prediction": prediction,
                }
                if canonical_fold is not None:
                    record["fold"] = int(canonical_fold["fold"])
                    record["foldInfo"] = copy.deepcopy(canonical_fold)
                if entry is not None:
                    record["leadBucket"] = (metadata_by_id.get(case_id) or
                                            cohort_entry).get("leadBucket")
                    record["historyBucket"] = (
                        metadata_by_id.get(case_id) or cohort_entry).get(
                            "historyBucket")
                    record["roleBucket"] = (
                        metadata_by_id.get(case_id) or cohort_entry).get(
                            "roleBucket")
                baseline_records.append(record)
            baseline_bundle = {
                "bundleVersion": "part2-task8-component-bundle-2",
                "componentId": baseline_component_id,
                "componentVersion": baseline_version,
                "componentRole": "released_baseline",
                "outputKind": "rescoreable_box",
                "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
                "scoringVersion": mr.PRIMARY_SCORING_VERSION,
                "scoringWeights": primary,
                "featureVersion": mf.FEATURE_VERSION,
                "originVersion": replay.ORIGIN_VERSION,
                "replayVersion": mr.REPLAY_VERSION,
                "outputContractVersion": mr.OUTPUT_CONTRACT_VERSION,
                "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
                "outOfFold": True,
                "trainingCutoff": None,
                "sourceVersions": {
                    "providerId": released.get("providerId"),
                    "providerVersion": released.get("providerVersion"),
                    "providerKind": provider_kind,
                    "exportChecksum": released.get("checksum"),
                },
                "provenance": {
                    "source": "released_comparator_export",
                    "evidenceKind": evidence_kind,
                    "releasedComparatorExportChecksum": released.get("checksum"),
                    "fixtureStub": bool(release_fixture or synthetic),
                    "syntheticOnly": bool(synthetic or release_fixture),
                    "notRealEvidence": bool(
                        synthetic or release_fixture
                        or evidence_kind.casefold() != "real"
                        or not manifest_authoritative),
                    "fixtureOnly": bool(release_fixture or synthetic),
                    "diagnosticOnly": bool(not manifest_authoritative),
                    "authoritativeEligible": bool(
                        manifest_authoritative and not release_fixture),
                    "realEvidenceBound": bool(
                        manifest_authoritative and not release_fixture),
                    "activationAllowed": False,
                },
                "fitManifests": {
                    str(block_id): copy.deepcopy(fit_map.get(block_id)
                                                 or fit_map.get(
                                                     str(folds[block_id]["fitFold"]))
                                                 or fit_map.get(
                                                     int(folds[block_id]["fitFold"])))
                    for block_id in folds
                },
                "cases": baseline_records,
            }
            # Also expose canonical fold-keyed fit manifests for baseline.
            for block_id, fold in folds.items():
                manifest_entry = baseline_bundle["fitManifests"].get(block_id)
                for key in {str(fold["fitFold"]), f"fold_{fold['fitFold']}"}:
                    baseline_bundle["fitManifests"][key] = copy.deepcopy(
                        manifest_entry)
            baseline_bundle_path = output_dir / "released-baseline-component-bundle.json"
            _write_json(baseline_bundle_path, baseline_bundle)
            package = {
                "packageVersion": "part2-task8-ensemble-input-2",
                "evidenceKind": evidence_kind,
                "syntheticOnly": bool(synthetic),
                "notRealEvidence": bool(
                    synthetic or evidence_kind.casefold() != "real"
                    or not manifest_authoritative),
                "fixtureOnly": bool(synthetic or release_fixture),
                "diagnosticOnly": bool(not manifest_authoritative),
                "authoritativeEligible": bool(
                    manifest_authoritative and not release_fixture),
                "realEvidenceBound": bool(
                    manifest_authoritative and not release_fixture),
                "activationAllowed": False,
                "canonicalEligibility": export_canonical_eligibility,
                "evidenceDisposition": export_disposition,
                "ensembleKind": "rescoreable_box",
                "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
                "scoringVersion": mr.PRIMARY_SCORING_VERSION,
                "scoringWeights": primary,
                "featureVersion": mf.FEATURE_VERSION,
                "originVersion": replay.ORIGIN_VERSION,
                "baselineComponentId": baseline_component_id,
                "componentIds": [baseline_component_id, component_id],
                "fallbackPolicy": "renormalize",
                "earlierFoldNumbers": list(EARLIER_FIT_FOLD_NUMBERS),
                "components": {
                    baseline_component_id: baseline_bundle,
                    component_id: forest_bundle,
                },
                "activationStatus": "experimental_not_activated",
                "provenance": {
                    "source": "corrective_a08_forest_a10_package_builder",
                    "forestExportManifestSha256": manifest.get("manifestSha256"),
                    "releasedComparatorExportChecksum": released.get("checksum"),
                    "evidenceKind": evidence_kind,
                    "syntheticOnly": bool(synthetic),
                    "notRealEvidence": bool(
                        synthetic or evidence_kind.casefold() != "real"
                        or not manifest_authoritative),
                    "fixtureOnly": bool(synthetic or release_fixture),
                    "diagnosticOnly": bool(not manifest_authoritative),
                    "authoritativeEligible": bool(
                        manifest_authoritative and not release_fixture),
                    "realEvidenceBound": bool(
                        manifest_authoritative and not release_fixture),
                    "activationAllowed": False,
                    "evidenceDisposition": export_disposition,
                    "canonicalEligibility": export_canonical_eligibility,
                },
            }
            if write_complete_package:
                package_path = output_dir / "a10-input-package.json"
                _write_json(package_path, package)
            if validate:
                from . import ml_ensemble_evidence as mee
                validated = mee.validate_ensemble_package(
                    package, ensemble_kind="rescoreable_box",
                    evidence_kind=str(evidence_kind),
                    require_authoritative=bool(
                        str(evidence_kind).casefold() == "real"),
                    require_weight_fit_evidence=False,
                    require_calibration_fit_evidence=False)
                summary = mee.compact_evidence_summary(validated)
                package_validation = {
                    "valid": True,
                    "validatorVersion": mee.EVIDENCE_VALIDATOR_VERSION,
                    "contractVersion": mee.EVIDENCE_CONTRACT_VERSION,
                    "summary": summary,
                    "identity": mee.package_identity(validated),
                }
    handoff_manifest = {
        "packageManifestVersion": FOREST_A10_PACKAGE_MANIFEST_VERSION,
        "componentId": component_id,
        "componentVersion": component_version,
        "componentRole": "task3_forest_box",
        "outputKind": "rescoreable_box",
        "outOfFold": True,
        "evidenceKind": evidence_kind,
        "syntheticOnly": bool(synthetic),
        "notRealEvidence": bool(
            synthetic or evidence_kind.casefold() != "real"
            or not manifest_authoritative),
        "fixtureOnly": bool(synthetic),
        "diagnosticOnly": bool(not manifest_authoritative),
        "authoritativeEligible": bool(manifest_authoritative),
        "realEvidenceBound": bool(manifest_authoritative),
        "authoritativePointInTime": bool(
            evidence_kind.casefold() == "real" and not synthetic
            and manifest_authoritative),
        "canonicalEligibility": export_canonical_eligibility,
        "canonicalEligibilityReportSha256":
            _canonical_sha256(export_canonical_eligibility),
        "evidenceDisposition": export_disposition,
        "trainingCaseMembershipSha256": {
            fold["blockId"]: fold.get("trainingCaseMembershipSha256")
            for fold in manifest.get("folds") or []},
        "forestExport": {
            "directory": str(export_dir),
            "manifestSha256": manifest.get("manifestSha256"),
            "manifestFileSha256": _sha256_file(export_dir / "manifest.json"),
            "caseCount": manifest.get("caseCount"),
            "lineCount": manifest.get("lineCount"),
            "drawCount": manifest.get("drawCount"),
            "cohortCoverage": manifest.get("cohortCoverage"),
            "storedSampleValidation": manifest.get("storedSampleValidation"),
        },
        "blocks": [{
            "blockId": fold["blockId"],
            "blockKind": fold["blockKind"],
            "fitFold": fold["fitFold"],
            "fitCutoff": fold["fitCutoff"],
            "trainCutoff": fold["trainCutoff"],
            "fitId": fold["fitId"],
            "fitManifestSha256": fold["fitManifestSha256"],
            "artifactManifestSha256": fold.get("artifactManifestSha256"),
            "artifactCutoffs": fold.get("artifactCutoffs"),
            "config": fold.get("config"),
            "tuningSelection": fold.get("tuningSelection"),
            "cohortCounts": fold.get("cohortCounts"),
            "fitManifests": {
                "record": fold.get("fitManifestSha256"),
            },
        } for fold in manifest["folds"]],
        "releasedBaseline": {
            "present": baseline_bundle is not None,
            "componentId": baseline_component_id,
            "releasedComparator": released_source,
            "fixtureStub": bool(
                released is not None and str(released.get("providerKind") or
                                             "").casefold() == "fixture_stub"),
        },
        "blocker": blocker,
        "files": {
            "forestComponentBundle": {
                "path": str(forest_bundle_path),
                "bytes": int(forest_bundle_path.stat().st_size),
                "sha256": _sha256_file(forest_bundle_path),
            },
            **({"a10InputPackage": {
                "path": str(package_path),
                "bytes": int(package_path.stat().st_size),
                "sha256": _sha256_file(package_path),
            }} if package_path is not None else {}),
        },
        "packageValidation": package_validation,
        "activationStatus": "experimental_not_activated",
        "notes": [
            "Forest component preserves complete coherent box lines + aligned minutes; fitManifest hashes and cutoffs are per block.",
            "Complete A10 input package requires a released comparator export and baseline fit manifests; otherwise blocker is explicit.",
            "Fixture-stub released comparator builds are synthetic/non-production evidence only.",
        ],
    }
    handoff_manifest_path = output_dir / "forest-a10-package-manifest.json"
    _write_json(handoff_manifest_path, handoff_manifest)
    return {
        "outputDir": str(output_dir),
        "forestComponentBundle": str(forest_bundle_path),
        "forestA10PackageManifest": str(handoff_manifest_path),
        "a10InputPackage": (str(package_path) if package_path else None),
        "releasedBaselineComponentBundle": (
            str(output_dir / "released-baseline-component-bundle.json")
            if baseline_bundle is not None else None),
        "blocker": blocker,
        "packageValidation": package_validation,
        "forestExportVerification": export_report,
        "files": {
            "forestA10PackageManifest": {
                "sha256": _sha256_file(handoff_manifest_path),
                "bytes": int(handoff_manifest_path.stat().st_size)},
            "forestComponentBundle": {
                "sha256": _sha256_file(forest_bundle_path),
                "bytes": int(forest_bundle_path.stat().st_size)},
            **({"a10InputPackage": {
                "sha256": _sha256_file(package_path),
                "bytes": int(package_path.stat().st_size)}}
               if package_path is not None else {}),
        },
    }


# ---------------------------------------------------------------------------
# CLI entry points (experimental additive `ml forest-oof`)
def _parse_grid(value):
    if value in (None, ""):
        return tuple(ff.TUNING_GRID)
    if isinstance(value, (list, tuple)):
        return tuple((int(item[0]), int(item[1])) for item in value)
    grid = []
    for part in str(value).split(","):
        text = part.strip()
        if not text:
            continue
        if ":" in text:
            depth, leaf = text.split(":", 1)
        elif "/" in text:
            depth, leaf = text.split("/", 1)
        else:
            raise ValueError("grid entries must be depth:leaf pairs")
        grid.append((int(depth), int(leaf)))
    if not grid:
        raise ValueError("grid must contain at least one depth:leaf pair")
    return tuple(grid)


def _load_revision_store_rows(path):
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(raw)
        if isinstance(payload, dict):
            rows = payload.get("rows") or payload.get("appearances") or []
        elif isinstance(payload, list):
            rows = payload
        else:
            raise ValueError("revision store rows JSON must be list or mapping")
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    return mf.OutcomeRevisionStore({"rows": list(rows)})


def _load_revision_store_db(path):
    import sqlite3
    db_path = Path(path).resolve()
    if not db_path.exists():
        raise FileNotFoundError(db_path)
    conn = sqlite3.connect("file:" + str(db_path) + "?mode=ro", uri=True)
    try:
        # D02: the store keeps the read-only connection open so external
        # verification can re-resolve retained rows on validation.
        return mf.OutcomeRevisionStore(conn)
    except Exception:
        conn.close()
        raise


def cli_command(options):
    action = getattr(options, "ml_action", None)
    if action not in ("forest-oof", "forest-oof-grade", "forest-oof-package"):
        raise ValueError(f"unknown corrected forest OOF action: {action!r}")
    if action in ("forest-oof", "forest-oof-grade"):
        dataset = ff.load_compact_dataset(options.input, include_features=True)
        corrected_manifest = json.loads(
            Path(options.corrected_manifest).read_text(encoding="utf-8"))
        dataset_manifest_sha = None
        manifest_path = Path(options.input) / "manifest.json"
        if manifest_path.exists():
            dataset_manifest_sha = _sha256_file(manifest_path)
        release_export = getattr(options, "released_export", None)
        grading_output = getattr(options, "grade_output", None)
        a10_output_dir = getattr(options, "a10_output_dir", None)
        if action == "forest-oof-grade":
            if not release_export:
                raise ValueError("forest-oof-grade requires --released-export")
            report = grade_forest_oof_export(
                options.export_dir, cases=dataset["cases"],
                outcomes=dataset["outcomes"],
                released_export=release_export,
                evidence_kind=getattr(options, "evidence_kind", None))
            if grading_output:
                _write_json(grading_output, report)
            return _json_safe({
                "gradingVersion": report["gradingVersion"],
                "commonScoredCases": report["cohort"]["commonScoredCases"],
                "metrics": report["metrics"],
                "paired": report["pairedComparisons"],
                "outputPath": str(grading_output) if grading_output else None,
            })
        revision_store = None
        if getattr(options, "revision_store_rows", None):
            revision_store = _load_revision_store_rows(
                options.revision_store_rows)
        elif getattr(options, "revision_db", None):
            revision_store = _load_revision_store_db(options.revision_db)
        target_blocks = []
        for fold_text in [part.strip() for part in
                          str(getattr(options, "folds", "1,2,3,4")).split(",")
                          if part.strip()]:
            if fold_text.startswith("fold_"):
                target_blocks.append(fold_text)
            else:
                target_blocks.append(f"fold_{int(fold_text)}")
        splits_text = str(getattr(options, "splits", "development") or "")
        for split_name in [part.strip() for part in splits_text.split(",")
                           if part.strip()]:
            if split_name in ("development", "split_development"):
                target_blocks.append("split_development")
            elif split_name.startswith("fold_"):
                target_blocks.append(split_name)
            elif split_name.isdigit():
                target_blocks.append(f"fold_{int(split_name)}")
            else:
                raise ValueError(f"unsupported corrected target split {split_name!r}")
        target_blocks = list(dict.fromkeys(target_blocks))
        grid = _parse_grid(getattr(options, "grid", None))
        base_config = {
            "nEstimators": int(getattr(options, "n_estimators", 200)),
            "maxDepth": int(getattr(options, "max_depth", 10)),
            "minSamplesLeaf": int(getattr(options, "min_samples_leaf", 40)),
            "maxFeatures": float(getattr(options, "max_features", 0.75)),
            "randomState": int(getattr(options, "seed", 20261220)),
            "nJobs": int(getattr(options, "n_jobs", 2)),
        }
        result = run_corrected_forest_oof(
            dataset["cases"], dataset["outcomes"],
            corrected_manifest=corrected_manifest,
            revision_store=revision_store,
            target_blocks=target_blocks, grid=grid,
            base_config=base_config,
            tuning_draw_count=int(getattr(options, "tuning_draw_count", 160)),
            export_draw_count=int(getattr(options, "draw_count", 320)),
            artifact_dir=options.artifact_dir,
            export_dir=options.output_dir,
            run_manifest_path=getattr(options, "run_manifest", None),
            evidence_kind=getattr(options, "evidence_kind", "unspecified"),
            synthetic_only=bool(getattr(options, "synthetic_only", False)),
            require_authoritative=bool(
                getattr(options, "require_authoritative", False)),
            include_diagnostic=bool(
                getattr(options, "include_diagnostic", False)),
            execution_timestamp=getattr(options, "execution_timestamp", None),
            created_at_utc=getattr(options, "created_at_utc", None),
            expected_manifest_sha256=getattr(
                options, "expected_manifest_sha256", None),
            dataset_manifest_sha256=dataset_manifest_sha,
            verify_samples=not bool(getattr(options, "no_verify_samples", False)),
            sample_limit_per_block=int(
                getattr(options, "sample_limit_per_block", 20)),
            released_comparator_export=release_export,
        )
        if grading_output and result.get("grading"):
            _write_json(grading_output, result["grading"])
        package_result = None
        if a10_output_dir:
            package_result = build_forest_a10_package(
                options.output_dir, output_dir=a10_output_dir,
                cases=dataset["cases"], outcomes=dataset["outcomes"],
                released_export=release_export,
                evidence_kind=getattr(options, "evidence_kind", "unspecified"),
                synthetic_only=bool(getattr(options, "synthetic_only", False)),
                execution_timestamp=getattr(options, "execution_timestamp", None))
        summary = {
            "oofRunnerVersion": OOF_RUNNER_VERSION,
            "runManifestSha256": result["runManifest"]["runManifestSha256"],
            "exportManifestSha256": result["export"]["manifestSha256"],
            "exportManifestFileSha256": result["export"]["manifestFileSha256"],
            "caseCount": result["export"]["caseCount"],
            "lineCount": result["export"]["lineCount"],
            "drawCount": result["export"]["drawCount"],
            "blocks": [{
                "blockId": block["blockId"],
                "fitFold": block["fitFold"],
                "fitId": block["fitId"],
                "fitManifestSha256": block["fitManifestSha256"],
                "selectionSource": block["tuningSelection"]["selectionSource"],
                "selectedConfig": block["tuningSelection"]["selectedConfig"],
                "validationCohortCaseCount":
                    block["validationCohortCaseCount"],
                "config": block["config"],
            } for block in result["blocks"]],
            "cohortCoverage": result["export"]["cohortCoverage"],
            "storedSampleValidation":
                result["export"]["storedSampleValidation"],
            "grading": (
                {"commonScoredCases": result["grading"]["cohort"]["commonScoredCases"],
                 "productionComparator": result["grading"]["productionComparator"],
                 "metrics": result["grading"]["metrics"]}
                if result.get("grading") else None),
            "gradingBlocker": result.get("gradingBlocker"),
            "a10Package": package_result,
            "outputPath": str(options.output) if getattr(options, "output", None) else None,
        }
        if getattr(options, "output", None):
            _write_json(options.output, result["runManifest"])
        return _json_safe(summary)
    # forest-oof-package
    dataset = ff.load_compact_dataset(options.input, include_features=True)
    result = build_forest_a10_package(
        options.export_dir, output_dir=options.output_dir,
        cases=dataset["cases"], outcomes=dataset["outcomes"],
        released_export=getattr(options, "released_export", None),
        evidence_kind=getattr(options, "evidence_kind", None),
        synthetic_only=(True if getattr(options, "synthetic_only", False)
                        else None),
        validate=not bool(getattr(options, "no_validate", False)))
    if getattr(options, "output", None):
        _write_json(options.output, {
            key: value for key, value in result.items()
            if key != "forestExportVerification"})
    return _json_safe({
        "outputDir": result["outputDir"],
        "forestComponentBundle": result["forestComponentBundle"],
        "forestA10PackageManifest": result["forestA10PackageManifest"],
        "a10InputPackage": result["a10InputPackage"],
        "releasedBaselineComponentBundle":
            result["releasedBaselineComponentBundle"],
        "blocker": result["blocker"],
        "packageValidation": (
            {"valid": result["packageValidation"]["valid"],
             "validatorVersion": result["packageValidation"]["validatorVersion"],
             "identity": result["packageValidation"]["identity"]}
            if result.get("packageValidation") else None),
        "files": result["files"],
    })
