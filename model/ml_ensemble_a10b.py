"""Corrective A10b ensemble optimizer, chronological pipeline and gate.

This module owns the A10b slice described in
``plan/corrective-audit/distribution-ensemble.md``:

* validated-package consumption via A10a ``ml_ensemble_evidence``
  (``validate_ensemble_package`` / ``load_ensemble_package``) before any fit
  or evaluation; invalid, leaking, duplicated or mismatched packages are
  rejected with the A10a typed error and never silently repaired,
* exact earlier-fold 1-4 lambda selection and global simplex weight fitting
  using mean CRPS + ``lambda * ||w - w_equal||^2`` on outcomes available
  before the earliest evaluated origin; evaluation outcomes are never used to
  fit weights or calibration artifacts,
* exact same-case comparisons for learned mixture, equal-weight mixture,
  best earlier-fold-selected single component, released baseline and a
  separately reported simple/recent-score reference when supplied,
* coherent mixture sampling checks (whole box lines + aligned minutes +
  scoring identity; score-only isolation),
* predeclared activation gate implementation including worst claim-eligible
  subgroup checks, paired week-block bootstrap and saved weekly Lock-In
  strict-beat event grading (never historical threshold proxies),
* compact metadata / weight / calibration / sampler / gate report serialization
  and a reproducible package/manifest runner.

All synthetic helpers in this module remain synthetic-only; no candidate is
ever activated and the default model is never changed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from . import ml_ensemble as me
from . import ml_candidate_identity as mci
from . import ml_evidence_kind as mek
from . import ml_ensemble_fit_ledger as mfl
from . import ml_features as mf
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay

A10B_PIPELINE_VERSION = "part2-task8-ensemble-a10b-pipeline-2"
A10B_MANIFEST_VERSION = "a10b-ensemble-run-manifest-2"
CALIBRATION_FIT_MODE = "predeclared_fixed_thresholds_identity_distribution"
WEEKLY_LOCKIN_INDEPENDENT_PATH_VERSIONS = (
    "weekly-lockin-independent-2",
    "weekly-lockin-independent-1",
)
WEEKLY_LOCKIN_DEPENDENCE_PATH_VERSIONS = (
    "weekly-lockin-shared-role-1",
)
DEFAULT_EARLIER_FOLDS = (1, 2, 3, 4)
SIMPLE_REFERENCE_TOKENS = (
    "recent_score", "recent-score", "recent_empirical", "recent-empirical",
    "empirical_recent", "simple_reference", "simple-reference",
    "simple reference", "recent empirical",
)
FIXTURE_STUB_TOKENS = (
    "fixture_stub", "fixture-stub", "stub_non_production",
    "synthetic_fixture_builder",
)


# ---------------------------------------------------------------------------
# Small helpers
def _canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def _sha256_json(value):
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _is_real_evidence(kind):
    return str(kind or "").casefold() in me.REAL_EVIDENCE_KINDS


def _now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_day(value, label="date"):
    text = str(value or "").strip()
    if len(text) < 10:
        raise ValueError(f"{label} must be an ISO date YYYY-MM-DD")
    try:
        return date.fromisoformat(text[:10])
    except ValueError as error:
        raise ValueError(f"{label} must be an ISO date YYYY-MM-DD: {value!r}") from error


def _json_safe(value):
    return me.to_json_safe(value)


def _bool_to_token(value):
    return bool(value)


def _synthetic_provenance_present(package):
    """Return True when package/provenance carries canonical fixture markers."""
    if not isinstance(package, (dict, list)):
        return False
    return bool(mek.collect_evidence_markers(package, root_label="package"))


def _require_real_package_provenance(
        package, *, evidence_kind, context, validation_mode="production",
        source_verifier=None):
    if validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE:
        return
    disposition = mek.inspect_evidence(
        package, requested_evidence_kind=evidence_kind, context=context,
        root_label="package", validation_mode=validation_mode,
        source_verifier=source_verifier)
    if not disposition["realModeRequested"]:
        return
    conflict_reason = mek.real_mode_conflict_reason(disposition)
    if conflict_reason is not None:
        from . import ml_ensemble_evidence as _mee
        raise _mee.EnsembleEvidenceError(
            "synthetic_real_evidence_conflict",
            f"{context}: {conflict_reason}",
            markers=disposition["markers"][:8])


def _require_saved_weekly_lockin_not_disabled(package, *, context):
    if isinstance(package, dict) and "requireSavedWeeklyLockIn" in package:
        if package.get("requireSavedWeeklyLockIn") is not True:
            raise ValueError(
                f"{context}: frozen release gate requires saved weekly Lock-In "
                "evidence; requireSavedWeeklyLockIn=False cannot bypass the "
                "gate")
    if isinstance(package, dict) and "weeklyLockInRequired" in package:
        if package.get("weeklyLockInRequired") is not True:
            raise ValueError(
                f"{context}: frozen release gate requires saved weekly Lock-In "
                "evidence; weeklyLockInRequired=False cannot bypass the gate")


# ---------------------------------------------------------------------------
# Package / manifest input loading
MANIFEST_OPTION_KEYS = (
    "ensembleKind", "evidenceKind", "baselineComponentId", "fallbackPolicy",
    "earlierFoldNumbers", "minDrawCount", "splits", "blockThresholds",
    "thresholdsByBlock", "thresholdProvenanceByBlock", "weeklyLockInEvents",
    "weeklyLockInReferences", "savedLockInDecisions", "scoring",
    "scoringWeights", "scoringVersion",
    "leagueId", "splitManifest", "requireSavedWeeklyLockIn",
    "weeklyLockInRequired", "ensembleFitInputs", "calibrationFitInputs",
)


def is_manifest_mapping(value):
    return isinstance(value, dict) and any(
        key in value for key in
        ("packagePath", "packages", "package", "manifestVersion",
         "packageManifest", "packageSha256"))


def _read_json_bytes(path, label):
    path = Path(path)
    raw = path.read_bytes()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is not valid JSON: {error}") from error
    return payload, raw, _sha256_bytes(raw)


def _resolve_manifest_package(manifest, *, manifest_path=None, base_dir=None,
                              ensemble_kind=None):
    """Resolve an A10b/A10a package from a run/package manifest mapping."""
    if not isinstance(manifest, dict):
        raise ValueError("ensemble package manifest must be a mapping")
    source = {"manifestType": str(manifest.get("manifestVersion")
                                  or manifest.get("packageManifest")
                                  or A10B_MANIFEST_VERSION)}
    if manifest_path is not None:
        source["manifestPath"] = str(Path(manifest_path).resolve())
        try:
            source["manifestSha256"] = _sha256_bytes(Path(manifest_path).read_bytes())
        except OSError:
            pass
    if manifest.get("manifestSha256") not in (None, ""):
        source["recordedManifestSha256"] = manifest.get("manifestSha256")
    root = Path(base_dir).resolve() if base_dir not in (None, "") else (
        Path(manifest_path).resolve().parent if manifest_path is not None else Path.cwd())
    raw_package_bytes = None
    package_path = None
    if isinstance(manifest.get("package"), dict):
        package = copy.deepcopy(manifest["package"])
        source["packageSource"] = "inline_manifest_package"
        expected = manifest.get("packageSha256")
        if expected not in (None, ""):
            actual = _sha256_json(package)
            if str(expected) != actual:
                raise ValueError(
                    "ensemble manifest inline packageSha256 disagrees with package")
            source["packageSha256"] = actual
    else:
        candidate = manifest.get("packagePath")
        if candidate in (None, "") and isinstance(manifest.get("packages"), dict):
            packages = manifest["packages"]
            for key in (ensemble_kind, "package", "main", "input"):
                if key and key in packages:
                    candidate = packages[key]
                    break
            if candidate is None and len(packages) == 1:
                candidate = next(iter(packages.values()))
            if isinstance(candidate, dict) and candidate.get("packagePath"):
                candidate = candidate["packagePath"]
        if candidate in (None, ""):
            raise ValueError(
                "ensemble manifest requires packagePath or inline package mapping")
        package_path = Path(candidate)
        if not package_path.is_absolute():
            package_path = root / package_path
        package_path = package_path.resolve()
        package, raw_package_bytes, actual_sha = _read_json_bytes(
            package_path, "ensemble package")
        expected = (manifest.get("packageSha256")
                    or manifest.get("sha256")
                    or manifest.get("packageFileSha256"))
        if expected not in (None, "") and str(expected) != actual_sha:
            raise ValueError(
                "ensemble manifest packageSha256 disagrees with package file: "
                f"{expected} != {actual_sha}")
        source.update({
            "packagePath": str(package_path),
            "packageSha256": actual_sha,
            "packageSource": "manifest_packagePath",
        })
    if not isinstance(package, dict):
        raise ValueError("ensemble package must be a JSON mapping")
    # Manifest-level pipeline options may supply predeclared fields without
    # overriding explicit package contents.
    for key in MANIFEST_OPTION_KEYS:
        if key in manifest and key not in package:
            package[key] = copy.deepcopy(manifest[key])
    source["optionsApplied"] = [key for key in MANIFEST_OPTION_KEYS
                                if key in manifest and key in package]
    return package, source


def extract_package_input(package_or_path, *, base_dir=None, ensemble_kind=None,
                          source_path=None):
    """Return ``(package_dict, source_info)`` for path, manifest or package."""
    if isinstance(package_or_path, (str, Path)):
        path = Path(package_or_path)
        payload, raw, sha = _read_json_bytes(path, "ensemble input")
        if is_manifest_mapping(payload):
            package, source = _resolve_manifest_package(
                payload, manifest_path=path, base_dir=base_dir,
                ensemble_kind=ensemble_kind)
            source.setdefault("inputPath", str(path.resolve()))
            source.setdefault("inputSha256", sha)
            return package, source
        return payload, {
            "packageSource": "direct_file",
            "inputPath": str(path.resolve()),
            "packagePath": str(path.resolve()),
            "packageSha256": sha,
        }
    if isinstance(package_or_path, dict):
        if is_manifest_mapping(package_or_path):
            manifest = package_or_path
            manifest_path = manifest.get("_manifestSourcePath") or source_path
            if manifest_path in (None, "") and manifest.get("_inputPath"):
                manifest_path = manifest.get("_inputPath")
            resolved_base = base_dir or manifest.get("_manifestBaseDir")
            package, source = _resolve_manifest_package(
                manifest, manifest_path=manifest_path, base_dir=resolved_base,
                ensemble_kind=ensemble_kind)
            if manifest_path not in (None, ""):
                try:
                    source.setdefault("inputPath", str(Path(manifest_path).resolve()))
                    source.setdefault(
                        "inputSha256",
                        _sha256_bytes(Path(manifest_path).read_bytes()))
                except OSError:
                    pass
            return package, source
        # Normal package mapping; the pipeline never mutates the caller's
        # mapping, so return it without duplicating potentially large draw
        # payloads in memory.
        return package_or_path, {"packageSource": "mapping"}
    raise ValueError("ensemble input must be a mapping, JSON path or manifest")


def should_handle_package(package, *, ensemble_kind=None, evidence_kind=None):
    """True when the corrected A10b/A10a validated pipeline owns the input.

    Legacy synthetic unit-test packages without A10a package/fit-manifest
    markers keep using the pre-existing legacy code path for backwards
    compatibility; real evidence and A10a-format packages always use the
    strict validated path.
    """
    if isinstance(package, (str, Path)):
        return True
    if not isinstance(package, dict):
        return False
    if is_manifest_mapping(package):
        return True
    real_kinds = {str(item).casefold() for item in me.REAL_EVIDENCE_KINDS}
    if str(evidence_kind or "").casefold() in real_kinds:
        return True
    if str(package.get("packageVersion") or "") not in ("",):
        return True
    if any(key in package for key in (
            "weights", "ensembleWeights", "calibration", "splitManifest",
            "caseManifest", "canonicalCaseManifest", "correctedCaseManifest",
            "syntheticOnly", "notRealEvidence", "fitManifests",
            "ensembleOutputs", "configuredWeights")):
        return True
    components = package.get("components")
    if components is None:
        components = package.get("bundles")
    if isinstance(components, dict):
        components = list(components.values())
    if isinstance(components, list):
        for bundle in components:
            if not isinstance(bundle, dict):
                continue
            if any(key in bundle for key in (
                    "fitManifests", "fitArtifacts", "packageVersion")):
                return True
            if isinstance(bundle.get("fitManifest"), dict):
                return True
    return False


# ---------------------------------------------------------------------------
# Component metadata / baseline integrity helpers
def _raw_components_by_id(package):
    components = package.get("components")
    if components is None:
        components = package.get("bundles")
    result = {}
    if isinstance(components, dict):
        for key, bundle in components.items():
            if isinstance(bundle, dict):
                cid = str(bundle.get("componentId") or key)
                result[cid] = bundle
    elif isinstance(components, list):
        for index, bundle in enumerate(components):
            if isinstance(bundle, dict):
                cid = str(bundle.get("componentId") or f"component_{index}")
                result[cid] = bundle
    return result


def _component_metadata_text(bundle, component_id):
    if not isinstance(bundle, dict):
        return f"{component_id}".casefold()
    parts = [
        str(component_id or ""),
        str(bundle.get("componentId") or ""),
        str(bundle.get("componentRole") or ""),
        str(bundle.get("componentVersion") or ""),
        str(bundle.get("outputKind") or ""),
    ]
    for key in ("provenance", "sourceVersions", "metadata", "comparator"):
        value = bundle.get(key)
        if isinstance(value, dict):
            parts.extend(str(item) for item in value.values() if isinstance(item, (str, int, float)))
        elif isinstance(value, str):
            parts.append(value)
    return " ".join(parts).casefold()


def _looks_like_simple_reference(bundle, component_id):
    text = _component_metadata_text(bundle, component_id)
    return any(token in text for token in SIMPLE_REFERENCE_TOKENS)


def _looks_like_fixture_stub(bundle, component_id):
    text = _component_metadata_text(bundle, component_id)
    if any(token in text for token in FIXTURE_STUB_TOKENS):
        return True
    provenance = bundle.get("provenance") if isinstance(bundle, dict) else {}
    if isinstance(provenance, dict):
        if provenance.get("realEvidence") is False and (
                provenance.get("syntheticOnly") is True
                or "synthetic" in str(provenance.get("source") or "").casefold()):
            return True
    return False


def _validate_baseline_and_reference_components(package, validated, *,
                                                baseline_id, evidence_kind):
    raw_components = _raw_components_by_id(package)
    baseline_bundle = raw_components.get(baseline_id, {})
    baseline_meta = (validated.get("components") or {}).get(baseline_id, {})
    if _looks_like_simple_reference(baseline_bundle, baseline_id) or \
            _looks_like_simple_reference(baseline_meta, baseline_id):
        raise ValueError(
            "mislabeled baseline: baseline component "
            f"{baseline_id!r} appears to be a recent-score/simple reference, "
            "not the actual released model comparator")
    if _is_real_evidence(evidence_kind) and _looks_like_fixture_stub(
            baseline_bundle, baseline_id):
        raise ValueError(
            "baseline component "
            f"{baseline_id!r} is a synthetic/fixture stub; real evidence "
            "requires the actual released comparator representation")
    # Detect provider metadata that claims a fixture stub as released baseline.
    for key in ("comparator", "baselineReference", "baselineProvider",
                "releasedProvider", "provider"):
        provider = package.get(key)
        if isinstance(provider, dict) and _is_real_evidence(evidence_kind):
            kind = str(provider.get("providerKind") or "").casefold()
            if kind == "fixture_stub" or provider.get("productionEquivalent") is False:
                raise ValueError(
                    f"package {key} is a non-production fixture stub; real "
                    "evidence requires the actual released comparator")
    simple_reference_ids = []
    for cid, bundle in sorted(raw_components.items()):
        if cid == baseline_id:
            continue
        meta = (validated.get("components") or {}).get(cid, {})
        if _looks_like_simple_reference(bundle, cid) or \
                _looks_like_simple_reference(meta, cid):
            simple_reference_ids.append(cid)
    return simple_reference_ids


# ---------------------------------------------------------------------------
# Fit manifest construction for output weight/calibration artifacts
def _package_synthetic_markers(package, evidence_kind):
    """Canonical fixture/diagnostic marker scan for the fitter guard."""
    markers = []
    if mek.is_fixture_evidence_kind(evidence_kind):
        markers.append(f"evidenceKind={evidence_kind}")
    if isinstance(package, (dict, list)):
        markers.extend(mek.collect_evidence_markers(package, root_label="package"))
    return sorted(set(markers))


def _make_fit_manifest(*, role, cutoff, training_outcome_ids, target_date_min,
                       target_date_max, model_version, preprocessing_version,
                       calibration_version, created_utc, inputs=None,
                       calibration_information_cutoff=None, ledger=None,
                       diagnostic_only=False, synthetic_only=False,
                       not_real_evidence=False):
    if not hasattr(replay, "make_fit_manifest"):
        raise ValueError(
            "A10a/A01a replay.make_fit_manifest is required to build output "
            "weight/calibration fit manifests")
    if not hasattr(replay, "resolve_cutoff"):
        raise ValueError("A10a/A01a replay.cutoff primitives are required")
    cutoff_res = replay.resolve_cutoff(cutoff, label=f"{role} fit cutoff")
    latest_date = cutoff_res.get("latestIncludedDate") or str(cutoff)[:10]
    target_to = _parse_day(target_date_max, "targetDateMax").isoformat()
    if target_to > str(latest_date):
        # The fit cutoff must include all consumed outcomes; use an inclusive
        # date-only cutoff at the latest consumed target date for diagnostic
        # artifacts only.  Authoritative ledgers have already established an
        # actual availability cutoff that includes every consumed label.
        cutoff = target_to
        cutoff_res = replay.resolve_cutoff(cutoff, label=f"{role} fit cutoff")
        latest_date = cutoff_res.get("latestIncludedDate") or cutoff
    manifest_inputs = list(inputs or [])
    max_input_availability = None
    max_input_quality = None
    max_input_source = None
    if ledger is not None:
        ledger = mfl.json_safe(copy.deepcopy(ledger))
        if ledger.get("maxInputAvailability") is not None:
            manifest_inputs = mfl.manifest_inputs_from_ledger(
                ledger,
                include_synthetic_marker=bool(ledger.get("syntheticOnly")),
                include_non_authoritative_marker=bool(
                    not ledger.get("authoritative")))
            max_input_availability = ledger.get("maxInputAvailability")
            max_input_quality = ledger.get("maxInputAvailabilityEvidenceQuality")
            if max_input_quality not in replay.INPUT_EVIDENCE_QUALITIES:
                max_input_quality = "unknown"
            max_input_source = "consumed_input_ledger"
        else:
            # Incomplete diagnostic ledgers must never turn a derived bound
            # into claimed exact input availability.
            manifest_inputs = []
            max_input_availability = None
            max_input_quality = "unknown"
            max_input_source = None
        diagnostic_only = bool(diagnostic_only or ledger.get("diagnosticOnly"))
        synthetic_only = bool(synthetic_only or ledger.get("syntheticOnly"))
        not_real_evidence = bool(
            not_real_evidence or ledger.get("notRealEvidence"))
    extra = {}
    if ledger is not None:
        extra.update(mfl.manifest_extra_fields(ledger))
        extra.update({
            "fitLedgerDiagnosticOnly": bool(
                diagnostic_only or not ledger.get("authoritative")),
            "fitLedgerSyntheticOnly": bool(synthetic_only),
            "fitLedgerNotRealEvidence": bool(not_real_evidence),
            "fitLedgerConsumedCaseCount": ledger.get("consumedCaseCount"),
            "fitLedgerConsumedOutcomeCount": ledger.get("consumedOutcomeCount"),
            "fitLedgerMaxInputAvailabilitySource": ledger.get(
                "maxInputAvailabilitySource"),
            "fitLedgerHistoricalRecomputationDistinctFromAvailability": True,
        })
    manifest = replay.make_fit_manifest(
        fit_information_cutoff=cutoff,
        training_outcome_ids=list(sorted(set(str(item) for item in training_outcome_ids))),
        training_outcome_date_range={
            "from": _parse_day(target_date_min, "targetDateMin").isoformat(),
            "to": target_to,
        },
        model_version=str(model_version),
        preprocessing_version=str(preprocessing_version),
        calibration_version=calibration_version,
        feature_version=mf.FEATURE_VERSION,
        fit_type="retrospective_reconstruction",
        execution_timestamp=created_utc,
        inputs=manifest_inputs,
        artifact_cutoffs={str(role): cutoff},
        calibration_information_cutoff=calibration_information_cutoff,
        max_input_availability=max_input_availability,
        max_input_availability_quality=max_input_quality,
        max_input_availability_source=max_input_source,
        extra=extra,
    )
    return manifest


def _validate_artifact_manifest_against_eval(manifest, *, earliest_eval_origin,
                                             earliest_eval_target,
                                             evaluated_outcome_ids,
                                             context,
                                             require_authoritative=False,
                                             validation_mode="production"):
    structural_mode = (
        validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE)
    validated = replay.validate_fit_manifest(
        manifest, origin=earliest_eval_origin, target_date=earliest_eval_target,
        evaluated_outcome_ids=evaluated_outcome_ids,
        require_authoritative=bool(
            require_authoritative and not structural_mode),
        context=context)
    training_range = validated.get("trainingOutcomeDateRange") or {}
    training_to = training_range.get("to")
    if training_to is not None and earliest_eval_target is not None:
        if str(training_to)[:10] >= str(earliest_eval_target)[:10]:
            raise ValueError(
                f"{context}: same-block fit: training target date max "
                f"{training_to} is not strictly before earliest evaluation "
                f"target {earliest_eval_target}")
    if not replay.cutoff_precedes_origin(
            validated["fitInformationCutoff"], earliest_eval_origin,
            label=f"{context} fitInformationCutoff"):
        raise ValueError(
            f"{context}: fit artifact cutoff does not strictly precede "
            f"earliest evaluation origin {earliest_eval_origin}")
    max_availability = validated.get("maxInputAvailability")
    if max_availability is None or not replay.cutoff_precedes_origin(
            max_availability, earliest_eval_origin,
            label=f"{context} maxInputAvailability"):
        if require_authoritative or validated.get("authoritative"):
            raise ValueError(
                f"{context}: actual maximum input availability "
                f"{max_availability!r} does not strictly precede earliest "
                f"evaluation origin {earliest_eval_origin}")
    return validated


# ---------------------------------------------------------------------------
# Pre-fit cohort reporting
def _compact_coverage_summary(validated):
    coverage = validated.get("coverage") or {}
    return {
        "contractVersion": coverage.get("contractVersion"),
        "denominators": copy.deepcopy(coverage.get("denominators")),
        "counts": copy.deepcopy(coverage.get("counts")),
        "commonUsable": copy.deepcopy(coverage.get("commonUsable")),
        "allEligible": copy.deepcopy(coverage.get("allEligible")),
        "strata": {
            dimension: {
                key: {
                    "evaluationCases": value.get("evaluationCases"),
                    "eligiblePlayedCases": value.get("eligiblePlayedCases"),
                    "statusCounts": copy.deepcopy(value.get("statusCounts")),
                }
                for key, value in groups.items()
            }
            for dimension, groups in (coverage.get("strata") or {}).items()
        },
    }


def build_prefit_report(validated, *, package, fit_component_ids,
                        baseline_id, simple_reference_ids):
    summary = validated.get("summary") or {}
    accounting = validated.get("caseAccounting") or {}
    folds = validated.get("folds") or {}
    folds_before = {
        str(fold): copy.deepcopy(item.get("beforeFitting") or {})
        for fold, item in sorted(folds.items(), key=lambda pair: int(pair[0]))
    }
    return {
        "evidenceValidatorVersion": validated.get("validatorVersion"),
        "identity": copy.deepcopy(validated.get("identity")),
        "evidenceKind": validated.get("evidenceKind"),
        "syntheticOnly": bool(validated.get("syntheticOnly")),
        "notRealEvidence": bool(validated.get("notRealEvidence")),
        "fixtureOnly": bool(validated.get("fixtureOnly")),
        "contractFixtureOnly": bool(validated.get("contractFixtureOnly")),
        "diagnosticOnly": bool(validated.get("diagnosticOnly")),
        "structuralValidationOnly": bool(
            validated.get("structuralValidationOnly")),
        "validationMode": validated.get("validationMode"),
        "realModeRequested": bool(validated.get("realModeRequested")),
        "sourceIdentityVerified": bool(
            validated.get("sourceIdentityVerified")),
        "evidenceDisposition": copy.deepcopy(
            validated.get("evidenceDisposition")),
        "blockerCodes": list(validated.get("blockerCodes") or []),
        "markers": list(validated.get("markers") or []),
        "diagnosticFixturePath": bool(validated.get("diagnosticFixturePath")),
        "realEvidenceBound": bool(validated.get("realEvidenceBound")),
        "realEvidenceBindingRequired": bool(
            validated.get("realEvidenceBindingRequired")),
        "authoritativeEligible": bool(validated.get("authoritativeEligible")),
        "caseManifest": copy.deepcopy(summary.get("caseManifest")),
        "splitManifest": copy.deepcopy(summary.get("splitManifest")),
        "ensembleKind": validated.get("ensembleKind"),
        "scoringVersion": validated.get("scoringVersion"),
        "componentIds": list(validated.get("componentIds") or []),
        "fitComponentIds": list(fit_component_ids),
        "baselineComponentId": baseline_id,
        "simpleReferenceComponentIds": list(simple_reference_ids),
        "commonUsableScoredCases": accounting.get("commonUsableScoredCases"),
        "commonUsableAllConfiguredComponentCases": accounting.get(
            "commonUsableAllConfiguredComponentCases"),
        "fallbackScoredCases": accounting.get("fallbackScoredCases"),
        "allEligibleScoredCases": accounting.get("allEligibleScoredCases"),
        "eligiblePlayedCases": accounting.get("eligiblePlayedCases"),
        "usableStrictScoredCases": accounting.get("usableStrictScoredCases"),
        "officialStatusZeroScoredCases": accounting.get(
            "officialStatusZeroScoredCases"),
        "excludedEligibleCases": accounting.get("excludedEligibleCases"),
        "nonPlayedOutcomes": accounting.get("nonPlayedOutcomes"),
        "distinctEligibleOutcomes": accounting.get("distinctEligibleOutcomes"),
        "distinctEligibleGames": accounting.get("distinctEligibleGames"),
        "distinctEligibleWeeks": accounting.get("distinctEligibleWeeks"),
        "eligibleWeeks": list(accounting.get("eligibleWeeks") or []),
        "foldBeforeFitting": folds_before,
        "folds": {
            str(fold): {
                "isEarlierFitFold": item.get("isEarlierFitFold"),
                "trainEnd": item.get("trainEnd"),
                "validationStart": item.get("validationStart"),
                "validationEnd": item.get("validationEnd"),
                "caseCount": item.get("caseCount"),
                "distinctOutcomes": item.get("distinctOutcomes"),
                "distinctGames": item.get("distinctGames"),
                "distinctWeeks": item.get("distinctWeeks"),
                "eligibleCases": item.get("eligibleCases"),
                "commonUsableCases": item.get("commonUsableCases"),
                "usableCases": item.get("usableCases"),
                "fallbackCases": item.get("fallbackCases"),
                "officialStatusZeroCases": item.get("officialStatusZeroCases"),
                "excludedCases": item.get("excludedCases"),
                "fitCutoffBeforeEarliestOrigin": item.get(
                    "fitCutoffBeforeEarliestOrigin"),
                "fitInformationCutoffMax": item.get("fitInformationCutoffMax"),
                "beforeFitting": copy.deepcopy(item.get("beforeFitting")),
            }
            for fold, item in sorted(folds.items(),
                                     key=lambda pair: int(pair[0]))
        },
        "missing": copy.deepcopy(validated.get("missing")),
        "componentAccounting": copy.deepcopy(validated.get("componentAccounting")),
        "fallbackAccounting": {
            key: copy.deepcopy((validated.get("fallbackAccounting") or {}).get(key))
            for key in (
                "policy", "configuredWeights", "fallbackScoredCases",
                "fallbackComponentCases", "fallbackReasons",
                "fallbackDecisionReasons", "fallbackSources",
                "fallbackVersions", "renormalizedCases",
                "baselineFallbackCases", "delegatedReleasedCasesByComponent",
                "delegatedReleasedComponentIds", "fallbackComponentIds",
                "nonIndependentComponentIds")
        },
        "coverage": _compact_coverage_summary(validated),
        "representation": copy.deepcopy(validated.get("representation")),
        "weeklyCoverage": {
            key: copy.deepcopy((validated.get("weeklyCoverage") or {}).get(key))
            for key in (
                "distinctWeeks", "weeks", "playerWeeks",
                "oneGamePlayerWeeks", "multiGamePlayerWeeks",
                "maxGamesPerPlayerWeek")
        },
        "outcomeEvidenceCounts": copy.deepcopy(
            (validated.get("outcomeEvidence") or {}).get("counts")),
        "weightsArtifactSummary": copy.deepcopy(validated.get("weightsArtifact")),
        "calibrationSummary": copy.deepcopy(validated.get("calibration")),
        "packageConfiguredWeights": copy.deepcopy(
            (validated.get("effectiveWeights") or {}).get("configuredWeights")),
        "effectiveWeightsSummary": {
            key: copy.deepcopy((validated.get("effectiveWeights") or {}).get(key))
            for key in (
                "weightsSource", "policy", "baselineComponentId",
                "allEffectiveWeightSumsValid", "independentComponentIds",
                "nonIndependentComponentIds", "fallbackComponentIds",
                "delegatedReleasedComponentIds", "casesWithEffectiveWeights",
                "casesWithFallback", "renormalizedCases", "reportedMismatches")
        },
        "componentOutputKinds": copy.deepcopy(
            (validated.get("representation") or {}).get("componentOutputKinds")),
        "declaredComponentIds": list(summary.get("componentIds") or []),
    }


# ---------------------------------------------------------------------------
# Earlier-fold global weight fitting
def _baseline_lambda_scale_stats(fold_terms, labels, component_ids,
                                 baseline_component_id):
    """Case-weighted released-baseline CRPS scale over the given fit folds."""
    weight_sum = 0.0
    crps_sum = 0.0
    case_ids = set()
    outcome_ids = set()
    weeks = set()
    dates = []
    for label in labels:
        terms = fold_terms[str(label)]
        for case in terms.get("_cases") or []:
            if not case.get("playedEligible"):
                continue
            if case.get("officialZeroOverride"):
                baseline_metrics = mr.case_score_metrics(
                    np.zeros(1, dtype=float), 0.0, me.DEVELOPMENT_THRESHOLDS)
            else:
                component = case["components"].get(baseline_component_id) or {}
                if (not component.get("available")
                        or component.get("status") != "usable"
                        or component.get("explicitFallback")
                        or component.get("scoreDraws") is None):
                    continue
                baseline_metrics = mr.case_score_metrics(
                    component["scoreDraws"], float(case["actual"]),
                    me.DEVELOPMENT_THRESHOLDS)
            weight = float(case["caseWeight"])
            weight_sum += weight
            crps_sum += weight * float(baseline_metrics["crps"])
            case_ids.add(str(case["caseId"]))
            outcome_ids.add(str(case["outcomeId"]))
            weeks.add(str(case["weekBlock"]))
            dates.append(str(case["targetDate"]))
    if weight_sum <= 0:
        raise ValueError(
            "earlier fold fit cohort has no usable baseline cases for lambda scale")
    scale = float(crps_sum / weight_sum)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(
            "earlier-fold baseline CRPS lambda scale must be positive and finite")
    return {
        "lambdaScale": scale,
        "weightSum": float(weight_sum),
        "caseIds": sorted(case_ids),
        "outcomeIds": sorted(outcome_ids),
        "weeks": sorted(weeks),
        "targetDateMin": min(dates) if dates else None,
        "targetDateMax": max(dates) if dates else None,
    }


def fit_weights_on_earlier_folds(
    earlier_folds, *, component_ids, baseline_component_id,
    development_cases_for_boundary, earliest_evaluated_origin,
    earliest_evaluated_target, scoring_weights, scoring_version, league_id,
    ensemble_kind, evidence_kind, package, created_utc,
    lambda_multipliers=me.LAMBDA_MULTIPLIERS, optimizer_method="slsqp",
    evaluated_outcome_ids=None, require_authoritative=None,
    validation_mode="production", source_verifier=None,
):
    """Fit global simplex weights on genuine earlier folds 1-4 only.

    B04: every consumed earlier-fold case is bound into a deterministic
    consumed-input ledger (B03 validated input provenance/universe, actual
    observed verified outcome revision timestamp, component predictive
    artifact versions/hashes and fit/input cutoffs).  The per-validation-fold
    expanding lambda scale is derived only from that fold's earlier training
    inputs; no validation-fold targets participate in fold tuning inputs.
    Real evidence requires an authoritative complete ledger; missing identity
    or exact availability raises an explicit blocker.  Synthetic fixture runs
    remain labelled synthetic/diagnostic even if a caller requests real mode.
    """
    component_ids = [str(cid) for cid in component_ids]
    if not component_ids or len(set(component_ids)) != len(component_ids):
        raise ValueError("component_ids must be unique and nonempty")
    baseline_component_id = str(baseline_component_id)
    if baseline_component_id not in component_ids:
        raise ValueError("baseline_component_id must be one of component_ids")
    fold_labels = [str(label) for label in earlier_folds]
    if sorted(fold_labels, key=lambda text: int(text)) != ["1", "2", "3", "4"]:
        raise ValueError(
            "earlier-fold global fit requires genuine folds 1-4 exactly; "
            f"got {sorted(fold_labels)}")
    dev_cases = list(development_cases_for_boundary or [])
    if not dev_cases:
        raise ValueError(
            "development cases are required for the evaluation boundary")
    if validation_mode not in mek.VALIDATION_MODES:
        raise ValueError(
            f"unsupported validation_mode {validation_mode!r}")
    structural_mode = (
        validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE)
    real_evidence = _is_real_evidence(evidence_kind)
    if require_authoritative is None:
        require_authoritative = bool(real_evidence and not structural_mode)
    all_earlier_input_cases = [
        case for label in earlier_folds
        for case in (earlier_folds.get(label) or [])]
    initial_disposition = mek.inspect_evidence(
        {"package": package if isinstance(package, dict) else {},
         "cases": [*all_earlier_input_cases, *dev_cases]},
        requested_evidence_kind=evidence_kind, context="ensemble weights fit",
        root_label="fitInput", validation_mode=validation_mode,
        source_verifier=source_verifier)
    synthetic_markers = _package_synthetic_markers(package, evidence_kind)
    if real_evidence and not structural_mode:
        conflict_reason = mek.real_mode_conflict_reason(initial_disposition)
        if conflict_reason is not None or synthetic_markers:
            detail = conflict_reason or (
                "explicit fixture/diagnostic markers cannot be promoted to "
                f"real evidence (markers={synthetic_markers[:6]})")
            raise mfl.FitLedgerError(
                "synthetic_real_evidence_conflict",
                f"ensemble weights fit: {detail}",
                markers=(initial_disposition["markers"]
                         or synthetic_markers)[:8])
        if not initial_disposition["authoritativeEligible"]:
            codes = list(initial_disposition.get("blockerCodes") or [
                mek.UNVERIFIED_SOURCE_IDENTITY_CODE])
            raise mfl.FitLedgerError(
                codes[0],
                "real evidence fitting requires independently verified frozen "
                "source identity and compatible source/manifest provenance "
                f"(blockers={codes})",
                evidenceKind=str(evidence_kind))
    if not real_evidence and str(evidence_kind).casefold() not in (
            "synthetic_fixture", "unspecified"):
        evidence_kind = str(evidence_kind or "unspecified")
    fold_terms = {}
    fold_info = {}
    fold_before_fitting = {}
    for label in sorted(fold_labels, key=int):
        cases = list(earlier_folds.get(label) or earlier_folds.get(int(label)) or [])
        if not cases:
            raise ValueError(f"earlier fit fold {label} has no cases")
        # Evaluation splits can never be substituted into fit folds.
        for case in cases:
            split = str(case.get("split") or "")
            if split in ("development", "confirmation", "untouched_holdout",
                         "reserved_diagnostic"):
                raise ValueError(
                    "same-block fit or pseudo-fold substitution: earlier fit "
                    f"fold {label} contains evaluation split {split!r}")
            if int(case.get("fold", -1)) not in (1, 2, 3, 4):
                raise ValueError(
                    f"earlier fit fold {label} contains non-earlier fold "
                    f"{case.get('fold')}")
            if case.get("scoringVersion") != str(scoring_version):
                raise ValueError(
                    f"earlier fit fold {label} has a different scoringVersion")
        info = me._validate_fold_cohort(label, cases)
        if int(info.get("fold") or 0) != int(label):
            raise ValueError(
                f"earlier fit fold label {label} disagrees with case fold "
                f"{info.get('fold')}")
        if info.get("targetDateMax") and str(info["targetDateMax"]) >= str(
                min(case["targetDate"] for case in dev_cases)):
            raise ValueError(
                "fit cutoff leakage: earlier fold cases must end strictly "
                "before evaluation cases")
        terms = me.fit_case_terms(
            cases, component_ids, require_common=True,
            label=f"earlier fit fold {label}")
        terms["fold"] = int(info.get("fold") or label)
        terms["validationStart"] = info.get("validationStart")
        terms["validationEnd"] = info.get("validationEnd")
        terms["targetDateMin"] = info.get("targetDateMin")
        terms["targetDateMax"] = info.get("targetDateMax")
        terms["trainEnd"] = info.get("trainEnd")
        used_cases = terms.get("_cases") or []
        fold_before_fitting[str(label)] = {
            "distinctGames": len({case["gameId"] for case in cases}),
            "distinctWeeks": len({case["weekBlock"] for case in cases}),
            "distinctOutcomes": len({case["outcomeId"] for case in cases}),
            "eligibleCases": sum(1 for case in cases if case.get("playedEligible")),
            "commonUsableCases": len(used_cases),
            "fitCases": len(used_cases),
            "weeks": sorted({case["weekBlock"] for case in cases}),
            "games": sorted({case["gameId"] for case in cases}),
            "targetDateMin": info.get("targetDateMin"),
            "targetDateMax": info.get("targetDateMax"),
            "skippedCounts": copy.deepcopy(terms.get("skippedCounts") or {}),
        }
        fold_info[str(label)] = info
        fold_terms[str(label)] = terms
    # Strict chronology across folds 1-4 and against evaluation boundary.
    for previous, current in zip(("1", "2", "3"), ("2", "3", "4")):
        if str(fold_terms[previous]["targetDateMax"]) >= str(
                fold_terms[current]["targetDateMin"]):
            raise ValueError(
                "earlier fit folds are not strictly chronological: "
                f"fold {previous} ends {fold_terms[previous]['targetDateMax']} "
                f">= fold {current} starts {fold_terms[current]['targetDateMin']}")
    all_earlier_cases = [case for label in sorted(fold_labels, key=int)
                         for case in earlier_folds.get(label, [])]
    earlier_max_target = max(case["targetDate"] for case in all_earlier_cases)
    dev_min_target = min(case["targetDate"] for case in dev_cases)
    if str(earlier_max_target) >= str(dev_min_target):
        raise ValueError(
            "fit cutoff leakage: earlier fold cases must end strictly before "
            f"evaluation cases ({earlier_max_target} >= {dev_min_target})")
    me.validate_fit_cohort_split(
        all_earlier_cases, before_date=dev_min_target,
        label="earlier fold weight fit")
    if earliest_evaluated_origin is None:
        earliest_evaluated_origin = min(
            (case.get("origin") for case in dev_cases if case.get("origin")),
            key=replay.parse_timestamp)
    earliest_evaluated_origin = replay.canonical_origin(
        earliest_evaluated_origin, context="earliest evaluation origin")
    if earliest_evaluated_target is None:
        earliest_evaluated_target = dev_min_target
    earliest_evaluated_target = _parse_day(
        earliest_evaluated_target, "earliest evaluation target").isoformat()
    initial_fit_cutoff = _parse_day(
        earlier_max_target, "earlier fit max target").isoformat()
    if not replay.cutoff_precedes_origin(
            initial_fit_cutoff, earliest_evaluated_origin,
            label="earlier fold fit cutoff"):
        raise ValueError(
            "fit cutoff leakage: earlier fold fit cutoff does not strictly "
            f"precede earliest evaluation origin {earliest_evaluated_origin}")
    if initial_fit_cutoff >= earliest_evaluated_target:
        raise ValueError(
            "same-block fit: earlier fold fit cutoff "
            f"{initial_fit_cutoff} >= earliest evaluation target {earliest_evaluated_target}")
    used_cases = [case for label in sorted(fold_terms, key=int)
                  for case in fold_terms[label].get("_cases") or []]
    used_outcome_ids = sorted({str(case["outcomeId"]) for case in used_cases})
    used_case_ids = sorted({str(case["caseId"]) for case in used_cases})
    if len(used_case_ids) != len(used_cases):
        raise ValueError("earlier fit cases contain duplicate caseId values")
    if evaluated_outcome_ids is not None:
        overlap = sorted(set(used_outcome_ids) & set(map(str, evaluated_outcome_ids)))
        if overlap:
            raise ValueError(
                "same-block fit: earlier fit outcomes overlap evaluated "
                f"outcomes {overlap[:3]}")
    fit_target_min = min(case["targetDate"] for case in used_cases)
    fit_target_max = max(case["targetDate"] for case in used_cases)

    # Lambda scale from earlier-fold baseline outcomes only.  The scale used
    # to tune lambda for validation fold k is computed only from folds < k;
    # the final global fit scale is computed from all folds 1-4 training
    # inputs (which are exactly the final fit's training inputs).
    ordered_fold_labels = sorted(fold_labels, key=int)
    full_scale_info = _baseline_lambda_scale_stats(
        fold_terms, ordered_fold_labels, component_ids,
        baseline_component_id)
    lambda_scale = float(full_scale_info["lambdaScale"])
    per_fold_scale_info = {}
    for validation_label in ("2", "3", "4"):
        training_labels = ordered_fold_labels[:ordered_fold_labels.index(validation_label)]
        per_fold_scale_info[validation_label] = _baseline_lambda_scale_stats(
            fold_terms, training_labels, component_ids,
            baseline_component_id)

    case_fold_labels = {}
    ledger_cases = []
    full_scale_case_ids = set(full_scale_info["caseIds"])
    for label in ordered_fold_labels:
        for case in fold_terms[label].get("_cases") or []:
            case_id = str(case["caseId"])
            if case_id in case_fold_labels:
                raise ValueError(
                    f"earlier fit cases contain duplicate caseId {case_id!r}")
            case_fold_labels[case_id] = label
            view = dict(case)
            view["_ledgerRoles"] = mfl.case_ledger_roles_from_folds(
                case_fold_labels, label)
            view["_baselineScaleEligible"] = bool(
                case_id in full_scale_case_ids)
            ledger_cases.append(view)

    case_manifest_bindings = {}
    for key in ("splitManifest", "datasetManifest", "caseManifest",
                "canonicalCaseManifest"):
        value = package.get(key) if isinstance(package, dict) else None
        if isinstance(value, dict):
            case_manifest_bindings[key] = mfl.sha256_json(value)
    case_manifest = None
    case_manifest_key = None
    for key in ("splitManifest", "datasetManifest", "caseManifest",
                "canonicalCaseManifest"):
        value = package.get(key) if isinstance(package, dict) else None
        if isinstance(value, dict):
            case_manifest = value
            case_manifest_key = key
            break
    if real_evidence and case_manifest is None:
        raise mfl.FitLedgerError(
            "missing_corrected_case_manifest",
            "real evidence fitting requires the B03 corrected dataset/split "
            "or canonical case manifest binding exact case/fold membership",
            evidenceKind=str(evidence_kind))
    case_manifest_sha = (
        case_manifest_bindings.get(case_manifest_key)
        if case_manifest_key else None)
    synthetic_flag = bool(
        synthetic_markers or structural_mode
        or initial_disposition["fixtureOnly"]
        or str(evidence_kind).casefold() == "synthetic_fixture")
    ledger = mfl.build_fit_consumed_input_ledger(
        role="ensemble_weights", cases=ledger_cases,
        component_ids=component_ids, evidence_kind=evidence_kind,
        execution_timestamp=created_utc,
        earliest_evaluated_origin=earliest_evaluated_origin,
        earliest_evaluated_target=earliest_evaluated_target,
        evaluated_outcome_ids=evaluated_outcome_ids or [],
        target_date_min=fit_target_min, target_date_max=fit_target_max,
        synthetic_only=synthetic_flag,
        not_real_evidence=bool(synthetic_markers or not real_evidence
                               or synthetic_flag or structural_mode),
        package=package,
        role_metadata={
            "fitForm": "mean_crps + lambda * ||w - w_equal||^2",
            "lambdaMultipliers": [float(value) for value in lambda_multipliers],
            "caseManifestKey": case_manifest_key,
            "caseManifestSha256": case_manifest_sha,
            "caseManifestBindings": case_manifest_bindings,
        },
        context="ensemble weights fit",
        validation_mode=validation_mode,
        source_verifier=source_verifier)
    if real_evidence or require_authoritative or structural_mode:
        if not ledger.get("availabilityComplete"):
            missing_availability = ledger.get("missingInputAvailability") or []
            missing_identity = ledger.get("missingInputIdentity") or []
            code = ("missing_input_availability" if missing_availability
                    else ("missing_fit_input_identity" if missing_identity
                          else "missing_actual_input_availability"))
            raise mfl.FitLedgerError(
                code,
                "real evidence fitting blocked: consumed earlier-fold inputs "
                "lack exact observed identity/availability (target date alone "
                "cannot establish when final/discipline corrections were known)",
                missingAvailability=missing_availability[:5],
                missingIdentity=missing_identity[:5],
                nonAuthoritativeInputs=(
                    ledger.get("nonAuthoritativeInputs") or [])[:5],
                evidenceKind=str(evidence_kind))
        if structural_mode:
            if ledger.get("authoritative") or not ledger.get(
                    "structuralValidationOnly"):
                raise mfl.FitLedgerError(
                    "synthetic_real_evidence_conflict",
                    "contract_fixture structural fit must remain "
                    "non-authoritative and diagnostic-only",
                    evidenceKind=str(evidence_kind))
        elif not ledger.get("authoritative"):
            raise mfl.FitLedgerError(
                "non_authoritative_fit_ledger",
                "real evidence fitting blocked: consumed-input ledger is not "
                "authoritative (B03 provenance/universe/outcome/component fit "
                "evidence incomplete or synthetic)",
                missingAvailability=(ledger.get("missingInputAvailability") or [])[:5],
                missingIdentity=(ledger.get("missingInputIdentity") or [])[:5],
                nonAuthoritativeInputs=(
                    ledger.get("nonAuthoritativeInputs") or [])[:5],
                evidenceKind=str(evidence_kind))
    fit_cutoff = ledger["fitInformationCutoff"]
    if not replay.cutoff_precedes_origin(
            fit_cutoff, earliest_evaluated_origin,
            label="earlier fold fit cutoff"):
        raise mfl.FitLedgerError(
            "fit_cutoff_not_before_evaluation_origin",
            f"fit cutoff {fit_cutoff} does not strictly precede earliest "
            f"evaluation origin {earliest_evaluated_origin}")
    if fit_cutoff >= earliest_evaluated_target:
        raise mfl.FitLedgerError(
            "same_block_fit",
            f"fit cutoff {fit_cutoff} >= earliest evaluation target "
            f"{earliest_evaluated_target}")

    lambda_scale_by_fold = {
        label: float(info["lambdaScale"])
        for label, info in per_fold_scale_info.items()}
    selection = me._select_lambda_by_earlier_folds(
        fold_terms, lambda_scale, component_ids=component_ids,
        lambda_multipliers=lambda_multipliers,
        optimizer_method=optimizer_method,
        lambda_scale_by_fold=lambda_scale_by_fold)
    chosen_lambda = float(selection["selectedLambda"])
    A_train, B_train, train_weight = me._combine_weighted_A_B(
        [fold_terms[label] for label in sorted(fold_terms, key=int)])
    final_solution = me.optimize_from_ab(
        A_train, B_train, chosen_lambda, method=optimizer_method)
    vector = np.asarray(final_solution["weights"], dtype=float)
    vector = np.clip(vector, 0.0, 1.0)
    vector[np.abs(vector) < 1e-15] = 0.0
    if vector.sum() <= 0:
        raise ValueError("optimizer returned an all-zero weight vector")
    vector = vector / vector.sum()
    weight_map = {cid: float(vector[i]) for i, cid in enumerate(component_ids)}
    equal_map = {cid: 1.0 / len(component_ids) for cid in component_ids}
    training_component_crps = {
        cid: float(A_train[i] - 0.5 * B_train[i, i])
        for i, cid in enumerate(component_ids)
    }
    best_single_training = min(
        component_ids, key=lambda cid: (training_component_crps[cid], cid))
    mean_crps_learned = float(me.mean_crps_objective(vector, A_train, B_train))
    mean_crps_equal = float(me.mean_crps_objective(
        np.asarray([equal_map[cid] for cid in component_ids]), A_train, B_train))

    # Per-fold lambda tuning dependency ledger: scale inputs are restricted to
    # that validation fold's earlier training folds only.
    fold_tuning_dependencies = {}
    for validation_label in ("2", "3", "4"):
        scale_info = per_fold_scale_info[validation_label]
        training_folds = ordered_fold_labels[
            :ordered_fold_labels.index(validation_label)]
        validation_cases = fold_terms[validation_label].get("_cases") or []
        scale_outcome_ids = sorted(scale_info["outcomeIds"])
        validation_outcome_ids = sorted({
            str(case["outcomeId"]) for case in validation_cases})
        scale_case_ids = sorted(scale_info["caseIds"])
        validation_case_ids = sorted({
            str(case["caseId"]) for case in validation_cases})
        overlap_outcomes = sorted(
            set(scale_outcome_ids) & set(validation_outcome_ids))
        overlap_cases = sorted(
            set(scale_case_ids) & set(validation_case_ids))
        fold_tuning_dependencies[validation_label] = {
            "validationFold": validation_label,
            "trainingFolds": [str(item) for item in training_folds],
            "scaleTrainingFolds": [str(item) for item in training_folds],
            "scaleComputedFromTrainingFoldsOnly": True,
            "scaleSourceCaseIds": scale_case_ids,
            "scaleSourceCaseIdsSha256": mfl.sha256_json(scale_case_ids),
            "scaleSourceOutcomeIds": scale_outcome_ids,
            "scaleSourceOutcomeIdsSha256": mfl.sha256_json(scale_outcome_ids),
            "scaleOutcomeIdsSha256": mfl.sha256_json(scale_outcome_ids),
            "scaleCaseIdsSha256": mfl.sha256_json(scale_case_ids),
            "scaleWeightSum": float(scale_info["weightSum"]),
            "scaleTargetDateMin": scale_info["targetDateMin"],
            "scaleTargetDateMax": scale_info["targetDateMax"],
            "lambdaScale": float(scale_info["lambdaScale"]),
            "validationTargetCaseIds": validation_case_ids,
            "validationTargetOutcomeIds": validation_outcome_ids,
            "validationTargetOutcomeIdsSha256": mfl.sha256_json(
                validation_outcome_ids),
            "noValidationFoldTargetsInScaleInputs": not overlap_outcomes,
            "noValidationFoldCasesInScaleInputs": not overlap_cases,
        }
    tuning_dependencies = {
        "lambdaSelection": {
            "foldSchedule": "expanding chronological folds 1-4",
            "trainingSchedule": (
                "for validation fold k in 2..4 fit candidate weights on folds "
                "< k; data-dependent lambda scale derived only from folds < k"),
            "validationFolds": ["2", "3", "4"],
            "lambdaMultipliers": [float(value) for value in lambda_multipliers],
            "folds": fold_tuning_dependencies,
            "finalFitLambdaScale": float(lambda_scale),
            "finalFitScaleSourceCaseIds": sorted(full_scale_info["caseIds"]),
            "finalFitScaleSourceCaseIdsSha256": mfl.sha256_json(
                sorted(full_scale_info["caseIds"])),
            "finalFitScaleSourceOutcomeIds": sorted(
                full_scale_info["outcomeIds"]),
            "finalFitScaleSourceOutcomeIdsSha256": mfl.sha256_json(
                sorted(full_scale_info["outcomeIds"])),
            "finalFitScaleWeightSum": float(full_scale_info["weightSum"]),
            "scaleRule": (
                "per validation fold baseline CRPS scale from that fold's "
                "earlier training inputs only; no validation-fold targets in "
                "fold tuning inputs; final fit scale from all folds 1-4 "
                "training inputs"),
            "selectionSha256": mfl.sha256_json(selection),
            "selectedMultiplier": float(selection["selectedMultiplier"]),
            "selectedLambda": float(selection["selectedLambda"]),
            "noValidationFoldTargetsInFoldTuningInputs": True,
            "noFutureFoldTargetsInTrainingInputs": True,
        },
        "predeclaredHyperparameters": {
            "lambdaMultipliers": [float(value) for value in lambda_multipliers],
            "optimizerMethod": str(optimizer_method),
            "penaltyForm": "mean_crps + lambda * ||w - w_equal||^2",
            "earlierFoldNumbers": [1, 2, 3, 4],
        },
    }
    ledger = mfl.attach_fit_ledger_dependencies(
        ledger, tuning_dependencies=tuning_dependencies,
        role_metadata={
            "fitForm": "mean_crps + lambda * ||w - w_equal||^2",
            "lambdaMultipliers": [float(value) for value in lambda_multipliers],
            "optimizerMethod": str(optimizer_method),
            "earlierFoldNumbers": [1, 2, 3, 4],
            "caseManifestKey": case_manifest_key,
            "caseManifestSha256": case_manifest_sha,
            "caseManifestBindings": case_manifest_bindings,
            "selectedMultiplier": float(selection["selectedMultiplier"]),
            "selectedLambda": float(selection["selectedLambda"]),
            "lambdaScale": float(lambda_scale),
        })
    fit_identity_payload = {
        "componentIds": component_ids,
        "baselineComponentId": baseline_component_id,
        "scoringVersion": str(scoring_version),
        "scoringWeights": {str(k): float(v) for k, v in dict(scoring_weights).items()},
        "leagueId": str(league_id),
        "ensembleKind": ensemble_kind,
        "fitOutcomeIds": used_outcome_ids,
        "fitCaseIds": used_case_ids,
        "fitTargetDateMin": fit_target_min,
        "fitTargetDateMax": fit_target_max,
        "fitCutoff": fit_cutoff,
        "lambdaMultipliers": [float(value) for value in lambda_multipliers],
        "fitLedgerInputDigest": ledger["consumedInputDigest"],
        "fitLedgerCaseMembershipSha256": ledger["caseMembershipSha256"],
    }
    fit_identity_sha = mfl.sha256_json(fit_identity_payload)
    outcome_ids_sha = mfl.sha256_json(used_outcome_ids)
    lambda_scale_source = {
        "baselineComponentId": baseline_component_id,
        "scaleCohort": "earlier_fit_folds_only_before_earliest_evaluated_origin",
        "outcomesUsedForScale": "earlier_fit_folds_only",
        "evaluationOutcomesUsedForScale": False,
        "earlierFoldBaselineCrps": lambda_scale,
        "earlierFoldCases": len(used_cases),
        "earlierFoldDistinctOutcomes": len(full_scale_info["outcomeIds"]),
        "earlierFoldWeeks": len(full_scale_info["weeks"]),
        "earlierFoldTargetDateMin": full_scale_info["targetDateMin"],
        "earlierFoldTargetDateMax": full_scale_info["targetDateMax"],
        "fitOutcomeIdsSha256": outcome_ids_sha,
        "fitIdentitySha256": fit_identity_sha,
        "perValidationFoldScale": {
            label: {
                "validationFold": label,
                "trainingFolds": [
                    str(item) for item in ordered_fold_labels[
                        :ordered_fold_labels.index(label)]],
                "lambdaScale": float(info["lambdaScale"]),
                "scaleCaseIdsSha256": mfl.sha256_json(sorted(info["caseIds"])),
                "scaleOutcomeIdsSha256": mfl.sha256_json(
                    sorted(info["outcomeIds"])),
                "scaleWeightSum": float(info["weightSum"]),
                "scaleTargetDateMax": info["targetDateMax"],
                "scaleSource": "that_fold_earlier_training_inputs_only",
            }
            for label, info in per_fold_scale_info.items()
        },
        # Compatibility key used by historical diagnostics: this is the
        # evaluation boundary date only, never an outcome used for scaling.
        "developmentTargetDateMin": earliest_evaluated_target,
        "developmentOutcomesUsedForScale": False,
        "note": ("lambda scale uses only earlier-fold baseline outcomes; "
                 "per-validation-fold tuning scale uses only folds earlier "
                 "than that fold; evaluation block outcomes are never read "
                 "for weight/lambda fit"),
    }
    fold_summary = {}
    for label in sorted(fold_terms, key=int):
        terms = fold_terms[label]
        fold_summary[str(label)] = {
            "fold": terms["fold"],
            "trainEnd": terms.get("trainEnd"),
            "validationStart": terms.get("validationStart"),
            "validationEnd": terms.get("validationEnd"),
            "targetDateMin": terms["targetDateMin"],
            "targetDateMax": terms["targetDateMax"],
            "trainingCases": terms["caseCount"],
            "distinctOutcomes": terms["distinctOutcomes"],
            "weeks": terms["weeks"],
            "distinctWeeks": len(terms.get("weekBlocks") or []),
            "distinctGames": fold_before_fitting[label]["distinctGames"],
            "weightSum": terms["weightSum"],
            "skippedCounts": copy.deepcopy(terms.get("skippedCounts") or {}),
            "beforeFitting": copy.deepcopy(fold_before_fitting[label]),
        }
    artifact_stub = {
        "componentIds": component_ids,
        "baselineComponentId": baseline_component_id,
        "weights": weight_map,
        "weightsVector": [float(value) for value in vector],
        "fitInformationCutoff": fit_cutoff,
        "targetDateMax": fit_target_max,
        "penalty": {
            "form": "mean_crps + lambda * ||w - w_equal||^2",
            "lambdaScale": lambda_scale,
            "lambdaScaleSource": lambda_scale_source,
            "selection": selection,
        },
        "finalFit": {
            "lambda": chosen_lambda,
            "selectedLambdaMultiplier": selection["selectedMultiplier"],
        },
    }
    ledger = mfl.attach_artifact_binding(
        ledger, "ensemble_weights", artifact_stub)
    fit_cutoff = ledger["fitInformationCutoff"]
    weight_manifest = _make_fit_manifest(
        role="ensemble_weights", cutoff=fit_cutoff,
        training_outcome_ids=used_outcome_ids,
        target_date_min=fit_target_min, target_date_max=fit_target_max,
        model_version=me.WEIGHT_METADATA_VERSION,
        preprocessing_version="ensemble_weight_fit_preprocessing_1",
        calibration_version="none", created_utc=created_utc,
        ledger=ledger,
        diagnostic_only=bool(ledger["diagnosticOnly"]),
        synthetic_only=bool(ledger["syntheticOnly"]),
        not_real_evidence=bool(ledger["notRealEvidence"]))
    weight_manifest = _validate_artifact_manifest_against_eval(
        weight_manifest, earliest_eval_origin=earliest_evaluated_origin,
        earliest_eval_target=earliest_evaluated_target,
        evaluated_outcome_ids=evaluated_outcome_ids or [],
        context="ensemble weight artifact",
        require_authoritative=bool(require_authoritative),
        validation_mode=validation_mode)
    fit_cutoff = weight_manifest["fitInformationCutoff"]
    fit_identity_payload["fitLedgerSha256"] = ledger["ledgerSha256"]
    fit_identity_sha = mfl.sha256_json(fit_identity_payload)
    outcome_ids_sha = mfl.sha256_json(used_outcome_ids)
    emitted_disposition = copy.deepcopy(ledger.get("evidenceDisposition") or {})
    emitted_disposition.update({
        "evidenceKind": ledger["evidenceKind"],
        "syntheticOnly": bool(ledger["syntheticOnly"]),
        "notRealEvidence": bool(ledger["notRealEvidence"]),
        "diagnosticOnly": bool(ledger["diagnosticOnly"]),
        "fixtureOnly": bool(ledger["syntheticOnly"]),
        "contractFixtureOnly": bool(ledger.get("contractFixtureOnly")),
        "structuralValidationOnly": bool(
            ledger.get("structuralValidationOnly")),
        "authoritativeEligible": bool(ledger["authoritative"]),
        "realEvidenceBound": bool(ledger["authoritative"]),
        "activationAllowed": False,
    })
    return {
        "weightMetadataVersion": me.WEIGHT_METADATA_VERSION,
        "ensembleVersion": me.ENSEMBLE_VERSION,
        "pipelineVersion": A10B_PIPELINE_VERSION,
        "createdUtc": created_utc,
        "evidenceKind": ledger["evidenceKind"],
        "declaredEvidenceKind": str(evidence_kind),
        "validationMode": validation_mode,
        "activationStatus": "experimental_not_activated",
        "defaultModelUnchanged": True,
        "authoritative": bool(ledger["authoritative"]),
        "authoritativeEligible": bool(ledger["authoritative"]),
        "realEvidenceBound": bool(ledger["authoritative"]),
        "activationAllowed": False,
        "diagnosticOnly": bool(ledger["diagnosticOnly"]),
        "syntheticOnly": bool(ledger["syntheticOnly"]),
        "notRealEvidence": bool(ledger["notRealEvidence"]),
        "fixtureOnly": bool(ledger["syntheticOnly"]),
        "contractFixtureOnly": bool(ledger.get("contractFixtureOnly")),
        "structuralValidationOnly": bool(
            ledger.get("structuralValidationOnly")),
        "evidenceDisposition": copy.deepcopy(emitted_disposition),
        "provenance": copy.deepcopy(ledger.get("provenance") or {}),
        "sourceVersions": copy.deepcopy(ledger.get("sourceVersions") or {}),
        "backingManifest": copy.deepcopy(ledger.get("backingManifest") or {}),
        "blockerCodes": list(ledger.get("blockerCodes") or []),
        "markers": list(ledger.get("markers") or []),
        "evidenceClass": ledger["evidenceClass"],
        "scoringVersion": str(scoring_version),
        "scoringWeights": {str(k): float(v) for k, v in dict(scoring_weights).items()},
        "leagueId": str(league_id),
        "ensembleKind": ensemble_kind,
        "baselineComponentId": baseline_component_id,
        "componentIds": component_ids,
        "weights": weight_map,
        "weightsVector": [float(value) for value in vector],
        "equalWeights": equal_map,
        "trainingCutoff": fit_cutoff,
        "fitInformationCutoff": fit_cutoff,
        "fitManifest": weight_manifest,
        "artifactCutoffs": copy.deepcopy(weight_manifest.get("artifactCutoffs") or {}),
        "trainingOutcomeIds": used_outcome_ids,
        "targetDateMax": fit_target_max,
        "fitLedger": ledger,
        "fitLedgerVersion": ledger["ledgerVersion"],
        "fitLedgerSha256": ledger["ledgerSha256"],
        "fitLedgerInputDigest": ledger["consumedInputDigest"],
        "fitLedgerRole": "ensemble_weights",
        "fitLedgerCaseMembershipSha256": ledger["caseMembershipSha256"],
        "fitLedgerOutcomeIdsSha256": ledger["caseFoldMembership"]["outcomeIdsSha256"],
        "fitLedgerAuthoritative": bool(ledger["authoritative"]),
        "fitLedgerDiagnosticOnly": bool(ledger["diagnosticOnly"]),
        "fitLedgerSyntheticOnly": bool(ledger["syntheticOnly"]),
        "selectedCaseCount": ledger["consumedCaseCount"],
        "selectedOutcomeCount": ledger["consumedOutcomeCount"],
        "missingInputIdentityCount": ledger["missingInputIdentityCount"],
        "missingInputAvailabilityCount": ledger["missingInputAvailabilityCount"],
        "fitWindow": {
            "targetDateMin": fit_target_min,
            "targetDateMax": fit_target_max,
            "earliestEvaluatedTargetDate": earliest_evaluated_target,
            "earliestEvaluatedOrigin": earliest_evaluated_origin,
            "fitInformationCutoff": fit_cutoff,
            "fitInformationCutoffSource": ledger.get(
                "fitInformationCutoffSource"),
            "maxInputAvailability": ledger.get("maxInputAvailability"),
            "maxInputAvailabilitySource": ledger.get(
                "maxInputAvailabilitySource"),
            "strictlyBeforeEarliestEvaluatedOrigin": bool(
                replay.cutoff_precedes_origin(
                    fit_cutoff, earliest_evaluated_origin,
                    label="fitInformationCutoff")
                and (ledger.get("maxInputAvailability") is None or
                     replay.cutoff_precedes_origin(
                         ledger["maxInputAvailability"],
                         earliest_evaluated_origin,
                         label="maxInputAvailability"))),
            "strictlyBeforeEarliestEvaluatedTarget": True,
            "fitCaseCount": len(used_cases),
            "fitOutcomeCount": len(used_outcome_ids),
            "caseMembershipSha256": ledger["caseMembershipSha256"],
        },
        "fitIdentity": {
            "fitIdentitySha256": fit_identity_sha,
            "fitOutcomeIdsSha256": outcome_ids_sha,
            "fitTargetDateMin": fit_target_min,
            "fitTargetDateMax": fit_target_max,
            "fitInformationCutoff": fit_cutoff,
            "executionTimestamp": weight_manifest.get("executionTimestamp"),
            "historicalRecomputationUtc": ledger.get(
                "historicalRecomputationUtc"),
            "authoritative": weight_manifest.get("authoritative"),
            "fitType": weight_manifest.get("fitType"),
            "fitLedgerSha256": ledger.get("ledgerSha256"),
            "fitLedgerInputDigest": ledger.get("consumedInputDigest"),
            "caseMembershipSha256": ledger.get("caseMembershipSha256"),
        },
        "fitAvailability": {
            "maxInputAvailability": weight_manifest.get("maxInputAvailability"),
            "maxInputAvailabilitySource": weight_manifest.get(
                "maxInputAvailabilitySource"),
            "maxInputAvailabilityEvidenceQuality": weight_manifest.get(
                "maxInputAvailabilityEvidenceQuality"),
            "ledgerMaxInputAvailability": ledger.get("maxInputAvailability"),
            "ledgerAvailabilityComplete": bool(ledger.get("availabilityComplete")),
            "authoritative": weight_manifest.get("authoritative"),
            "diagnosticOnly": bool(ledger.get("diagnosticOnly")),
            "syntheticOnly": bool(ledger.get("syntheticOnly")),
            "fitType": weight_manifest.get("fitType"),
            "executionTimestamp": weight_manifest.get("executionTimestamp"),
            "historicalRecomputationUtc": ledger.get(
                "historicalRecomputationUtc"),
        },
        "fitDates": {
            "fitTargetDateMin": fit_target_min,
            "fitTargetDateMax": fit_target_max,
            "fitInformationCutoff": fit_cutoff,
            "fitInformationCutoffSource": ledger.get(
                "fitInformationCutoffSource"),
            "maxInputAvailability": ledger.get("maxInputAvailability"),
            "earliestEvaluatedOrigin": earliest_evaluated_origin,
            "earliestEvaluatedTargetDate": earliest_evaluated_target,
            "createdUtc": created_utc,
            "historicalRecomputationUtc": ledger.get(
                "historicalRecomputationUtc"),
        },
        "penalty": {
            "form": "mean_crps + lambda * ||w - w_equal||^2",
            "lambdaScale": lambda_scale,
            "lambdaScaleSource": lambda_scale_source,
            "selection": selection,
        },
        "finalFit": {
            "lambda": chosen_lambda,
            "selectedLambdaMultiplier": selection["selectedMultiplier"],
            "objective": float(me.penalized_objective(
                vector, A_train, B_train, chosen_lambda)),
            "meanCrpsAtWeights": mean_crps_learned,
            "meanCrpsEqualWeights": mean_crps_equal,
            "optimizerMethod": final_solution["method"],
            "optimizerSuccess": bool(final_solution["success"]),
            "optimizerIterations": int(final_solution["iterations"]),
            "optimizerMessage": final_solution["message"],
            "gradientNorm": float(final_solution["gradientNorm"]),
            "A": [float(value) for value in A_train],
            "B": [[float(value) for value in row] for row in B_train],
            "trainingCases": int(sum(terms["caseCount"]
                                     for terms in fold_terms.values())),
            "weightSum": float(train_weight),
            "trainingComponentCrps": training_component_crps,
            "bestSingleComponentOnTraining": best_single_training,
            "bestSingleOnTrainingCrps": float(
                training_component_crps[best_single_training]),
            "learnedVsEqualTrainingCrpsDifference": float(
                mean_crps_learned - mean_crps_equal),
            "foldSummary": fold_summary,
            "fitTargetDateMin": fit_target_min,
            "fitTargetDateMax": fit_target_max,
            "fitTrainingCutoffMax": max(
                str(terms.get("trainingCutoffMax") or "")
                for terms in fold_terms.values()),
            "fitInformationCutoff": fit_cutoff,
            "fitOutOfFoldOnly": True,
            "fitOutcomeIds": used_outcome_ids,
            "fitOutcomeIdsSha256": outcome_ids_sha,
            "fitIdentitySha256": fit_identity_sha,
            "fitLedgerSha256": ledger["ledgerSha256"],
            "fitLedgerInputDigest": ledger["consumedInputDigest"],
            "caseMembershipSha256": ledger["caseMembershipSha256"],
            "selectedCaseCount": ledger["consumedCaseCount"],
            "selectedOutcomeCount": ledger["consumedOutcomeCount"],
            "earliestEvaluatedOrigin": earliest_evaluated_origin,
            "earliestEvaluatedTargetDate": earliest_evaluated_target,
            "strictlyBeforeEarliestEvaluatedOrigin": True,
        },
    }


# ---------------------------------------------------------------------------
# Calibration artifact / predeclared thresholds
def _validate_threshold_provenance(provenance, *, block_name, block_start,
                                   context):
    if not isinstance(provenance, dict):
        raise ValueError(
            f"{context}: {block_name} threshold provenance must be a mapping")
    source_through = provenance.get("sourceThrough")
    if source_through in (None, ""):
        raise ValueError(
            f"{context}: {block_name} threshold provenance requires sourceThrough")
    source_day = _parse_day(source_through, f"{context} sourceThrough")
    start_day = _parse_day(block_start, f"{context} block start")
    if source_day >= start_day:
        raise ValueError(
            f"{context}: {block_name} thresholds must be frozen strictly "
            f"before block start ({source_day} >= {start_day})")
    if provenance.get("neverUseEvaluationOutcomes") is False:
        raise ValueError(
            f"{context}: {block_name} threshold provenance may not use "
            "evaluation outcomes")
    return source_day.isoformat()


def _block_threshold_provenance(block_name, *, supplied_by_block,
                                default_provenance, context):
    supplied = supplied_by_block or {}
    if not isinstance(supplied, dict):
        raise ValueError(f"{context}: thresholdProvenanceByBlock must be a mapping")
    if block_name in supplied:
        return copy.deepcopy(supplied[block_name])
    if block_name == "development":
        return copy.deepcopy(default_provenance)
    return None


def build_calibration_artifact(
    *, thresholds, thresholds_by_block, provenance, provenance_by_block,
    block_starts, earlier_outcome_ids, fit_cutoff, target_date_min,
    target_date_max, earliest_eval_origin, earliest_eval_target,
    evaluated_outcome_ids, component_ids, baseline_component_id, scoring_version,
    scoring_weights, league_id, ensemble_kind, evidence_kind, package,
    created_utc, activation_status, activation_allowed,
    consumed_cases=None, weight_fit_ledger=None,
    validation_mode="production", source_verifier=None,
):
    grid = me._normalize_threshold_grid(thresholds, "thresholds")
    if list(grid) != list(map(float, me.DEVELOPMENT_THRESHOLDS)):
        # Predeclared development grid is frozen; other grids must still be
        # predeclared and avoid evaluation outcomes, but the development grid
        # provenance below applies only to the frozen grid.
        pass
    if not isinstance(provenance, dict):
        raise ValueError("calibration threshold provenance must be a mapping")
    _validate_threshold_provenance(
        provenance, block_name="development",
        block_start=me.PREDECLARED_BLOCKS["development"]["start"],
        context="calibration artifact")
    provenance_by_block = provenance_by_block or {}
    validated_provenance_by_block = {}
    for block_name in ("development", "confirmation", "untouchedHoldout"):
        block_prov = _block_threshold_provenance(
            block_name, supplied_by_block=provenance_by_block,
            default_provenance=provenance, context="calibration artifact")
        if block_prov is None:
            validated_provenance_by_block[block_name] = {
                "source": "not_declared_no_block_evaluated",
                "note": ("no block-specific frozen provenance supplied; "
                         "provenance is required before evaluating this block"),
            }
            continue
        _validate_threshold_provenance(
            block_prov, block_name=block_name,
            block_start=block_starts[block_name],
            context="calibration artifact")
        validated_provenance_by_block[block_name] = copy.deepcopy(block_prov)
    if validation_mode not in mek.VALIDATION_MODES:
        raise ValueError(
            f"unsupported validation_mode {validation_mode!r}")
    structural_mode = (
        validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE)
    real_evidence = _is_real_evidence(evidence_kind)
    consumed_list = list(consumed_cases or [])
    initial_disposition = mek.inspect_evidence(
        {"package": package if isinstance(package, dict) else {},
         "cases": consumed_list,
         "weightFitLedger": weight_fit_ledger
         if isinstance(weight_fit_ledger, dict) else {}},
        requested_evidence_kind=evidence_kind,
        context="ensemble calibration artifact", root_label="fitInput",
        validation_mode=validation_mode, source_verifier=source_verifier)
    synthetic_markers = _package_synthetic_markers(package, evidence_kind)
    if real_evidence and not structural_mode:
        conflict_reason = mek.real_mode_conflict_reason(initial_disposition)
        if conflict_reason is not None or synthetic_markers:
            detail = conflict_reason or (
                "explicit fixture/diagnostic markers cannot be promoted to "
                f"real evidence (markers={synthetic_markers[:6]})")
            raise mfl.FitLedgerError(
                "synthetic_real_evidence_conflict",
                f"ensemble calibration artifact: {detail}",
                markers=(initial_disposition["markers"]
                         or synthetic_markers)[:8])
        if not initial_disposition["authoritativeEligible"]:
            codes = list(initial_disposition.get("blockerCodes") or [
                mek.UNVERIFIED_SOURCE_IDENTITY_CODE])
            raise mfl.FitLedgerError(
                codes[0],
                "real evidence calibration requires independently verified "
                "frozen source identity and compatible source/manifest "
                f"provenance (blockers={codes})",
                evidenceKind=str(evidence_kind))
    if consumed_cases is None or not consumed_list:
        raise mfl.FitLedgerError(
            "missing_fit_input_cases",
            "calibration artifact requires the consumed earlier-fold cases "
            "bound into its fit ledger")
    component_ids = [str(cid) for cid in component_ids]
    earlier_outcome_ids = sorted(set(str(item) for item in earlier_outcome_ids))
    case_views = []
    for case in consumed_cases:
        view = dict(case)
        view["_ledgerRoles"] = [
            "calibration_consumed_outcome",
            "calibration_identity_distribution_support",
        ]
        case_views.append(view)
    case_manifest_bindings = {}
    for key in ("splitManifest", "datasetManifest", "caseManifest",
                "canonicalCaseManifest"):
        value = package.get(key) if isinstance(package, dict) else None
        if isinstance(value, dict):
            case_manifest_bindings[key] = mfl.sha256_json(value)
    case_manifest = None
    case_manifest_key = None
    for key in ("splitManifest", "datasetManifest", "caseManifest",
                "canonicalCaseManifest"):
        value = package.get(key) if isinstance(package, dict) else None
        if isinstance(value, dict):
            case_manifest = value
            case_manifest_key = key
            break
    if real_evidence and case_manifest is None:
        raise mfl.FitLedgerError(
            "missing_corrected_case_manifest",
            "real evidence calibration requires the B03 corrected "
            "dataset/split or canonical case manifest",
            evidenceKind=str(evidence_kind))
    case_manifest_sha = (
        case_manifest_bindings.get(case_manifest_key)
        if case_manifest_key else None)
    block_grids = {
        block: list(map(float, thresholds_by_block.get(block, grid)))
        for block in ("development", "confirmation", "untouchedHoldout")
    }
    synthetic_flag = bool(
        synthetic_markers or structural_mode
        or initial_disposition["fixtureOnly"]
        or str(evidence_kind).casefold() == "synthetic_fixture")
    ledger = mfl.build_fit_consumed_input_ledger(
        role="threshold_grid", cases=case_views,
        component_ids=component_ids, evidence_kind=evidence_kind,
        execution_timestamp=created_utc,
        earliest_evaluated_origin=earliest_eval_origin,
        earliest_evaluated_target=earliest_eval_target,
        evaluated_outcome_ids=evaluated_outcome_ids or [],
        target_date_min=target_date_min, target_date_max=target_date_max,
        synthetic_only=synthetic_flag,
        not_real_evidence=bool(synthetic_markers or not real_evidence
                               or synthetic_flag or structural_mode),
        package=package,
        role_metadata={
            "calibrationMode": CALIBRATION_FIT_MODE,
            "thresholds": list(grid),
            "caseManifestKey": case_manifest_key,
            "caseManifestSha256": case_manifest_sha,
            "caseManifestBindings": case_manifest_bindings,
        },
        context="ensemble calibration artifact",
        validation_mode=validation_mode,
        source_verifier=source_verifier)
    if earlier_outcome_ids != list(ledger["caseFoldMembership"]["allOutcomeIds"]):
        raise mfl.FitLedgerError(
            "calibration_outcome_membership_mismatch",
            "calibration earlier_outcome_ids disagree with the consumed ledger "
            "outcome membership")
    if real_evidence or structural_mode:
        if not ledger.get("availabilityComplete"):
            missing_availability = ledger.get("missingInputAvailability") or []
            missing_identity = ledger.get("missingInputIdentity") or []
            code = ("missing_input_availability" if missing_availability
                    else ("missing_fit_input_identity" if missing_identity
                          else "missing_actual_input_availability"))
            raise mfl.FitLedgerError(
                code,
                "real evidence calibration blocked: consumed earlier-fold "
                "inputs lack exact observed identity/availability",
                missingAvailability=missing_availability[:5],
                missingIdentity=missing_identity[:5],
                nonAuthoritativeInputs=(
                    ledger.get("nonAuthoritativeInputs") or [])[:5],
                evidenceKind=str(evidence_kind))
        if structural_mode:
            if ledger.get("authoritative") or not ledger.get(
                    "structuralValidationOnly"):
                raise mfl.FitLedgerError(
                    "synthetic_real_evidence_conflict",
                    "contract_fixture structural calibration must remain "
                    "non-authoritative and diagnostic-only",
                    evidenceKind=str(evidence_kind))
        elif not ledger.get("authoritative"):
            raise mfl.FitLedgerError(
                "non_authoritative_fit_ledger",
                "real evidence calibration blocked: consumed-input ledger is "
                "not authoritative",
                missingAvailability=(ledger.get("missingInputAvailability") or [])[:5],
                missingIdentity=(ledger.get("missingInputIdentity") or [])[:5],
                nonAuthoritativeInputs=(
                    ledger.get("nonAuthoritativeInputs") or [])[:5],
                evidenceKind=str(evidence_kind))
    fit_cutoff = ledger["fitInformationCutoff"]
    thresholds_block = {
        "grid": list(grid),
        "byBlock": block_grids,
        "strictRule": "FPTS > threshold (ties do not beat)",
        "provenance": copy.deepcopy(provenance),
        "provenanceByBlock": validated_provenance_by_block,
    }
    threshold_source_outcome_ids_by_block = {}
    for block_name, block_prov in validated_provenance_by_block.items():
        if not isinstance(block_prov, dict):
            continue
        ids = []
        for key in ("sourceOutcomeIds", "evaluationOutcomeIds",
                    "tuningOutcomeIds"):
            values = block_prov.get(key)
            if isinstance(values, (list, tuple, set)):
                ids.extend(str(item) for item in values)
        if ids:
            threshold_source_outcome_ids_by_block[block_name] = sorted(set(ids))
    weight_fit_ledger = weight_fit_ledger if isinstance(
        weight_fit_ledger, dict) else None
    calibration_dependencies = {
        "calibrationMode": CALIBRATION_FIT_MODE,
        "distributionTransform": None,
        "thresholds": thresholds_block,
        "thresholdGrid": list(grid),
        "thresholdProvenance": copy.deepcopy(provenance),
        "thresholdProvenanceSha256": mfl.sha256_json(provenance),
        "thresholdProvenanceByBlock": validated_provenance_by_block,
        "thresholdProvenanceByBlockSha256": mfl.sha256_json(
            validated_provenance_by_block),
        "blockStarts": dict(block_starts),
        "thresholdSourceOutcomeIdsByBlock": threshold_source_outcome_ids_by_block,
        "trainedOnEarlierFoldOutcomeIds": earlier_outcome_ids,
        "trainedOnEarlierFoldOutcomeIdsSha256": mfl.sha256_json(
            earlier_outcome_ids),
        "weightFitLedgerSha256": (
            weight_fit_ledger.get("ledgerSha256")
            if weight_fit_ledger is not None else None),
        "weightFitLedgerInputDigest": (
            weight_fit_ledger.get("consumedInputDigest")
            if weight_fit_ledger is not None else None),
        "evaluationOutcomesUsedForThresholds": False,
        "thresholdsPredeclaredFixed": True,
        "sameRestrictionsAsWeightFit": True,
    }
    ledger = mfl.attach_fit_ledger_dependencies(
        ledger, calibration_dependencies=calibration_dependencies,
        role_metadata={
            "calibrationMode": CALIBRATION_FIT_MODE,
            "thresholds": list(grid),
            "caseManifestKey": case_manifest_key,
            "caseManifestSha256": case_manifest_sha,
            "caseManifestBindings": case_manifest_bindings,
            "weightFitLedgerSha256": (
                weight_fit_ledger.get("ledgerSha256")
                if weight_fit_ledger is not None else None),
        })
    # Validate dependency constraints before binding/producing the artifact.
    mfl.validate_fit_consumed_input_ledger(
        ledger, expected_role="threshold_grid",
        expected_component_ids=component_ids,
        earliest_eval_origin=earliest_eval_origin,
        earliest_eval_target=earliest_eval_target,
        evaluated_outcome_ids=evaluated_outcome_ids or [],
        require_authoritative=bool(real_evidence and not structural_mode),
        validation_mode=validation_mode,
        source_verifier=source_verifier,
        context="ensemble calibration artifact")
    identity_payload = {
        "componentIds": list(component_ids),
        "baselineComponentId": baseline_component_id,
        "scoringVersion": str(scoring_version),
        "scoringWeights": {str(k): float(v) for k, v in dict(scoring_weights).items()},
        "leagueId": str(league_id),
        "ensembleKind": ensemble_kind,
        "thresholdsByBlock": block_grids,
        "thresholdProvenanceByBlock": validated_provenance_by_block,
        "trainingOutcomeIds": earlier_outcome_ids,
        "fitCutoff": fit_cutoff,
        "calibrationMode": CALIBRATION_FIT_MODE,
        "fitLedgerInputDigest": ledger["consumedInputDigest"],
        "fitLedgerCaseMembershipSha256": ledger["caseMembershipSha256"],
        "weightFitLedgerSha256": (
            weight_fit_ledger.get("ledgerSha256")
            if weight_fit_ledger is not None else None),
        "releaseGatePolicyVersion": me.GATE_POLICY_VERSION,
        "releaseGateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
    }
    artifact_stub = {
        "componentIds": list(component_ids),
        "baselineComponentId": baseline_component_id,
        "calibrationMode": CALIBRATION_FIT_MODE,
        "distributionTransform": None,
        "thresholdGrid": list(grid),
        "thresholds": thresholds_block,
        "trainingOutcomeIds": earlier_outcome_ids,
        "fitInformationCutoff": fit_cutoff,
        "targetDateMax": target_date_max,
    }
    ledger = mfl.attach_artifact_binding(
        ledger, "threshold_grid", artifact_stub)
    fit_cutoff = ledger["fitInformationCutoff"]
    cal_manifest = _make_fit_manifest(
        role="threshold_grid", cutoff=fit_cutoff,
        training_outcome_ids=earlier_outcome_ids,
        target_date_min=target_date_min, target_date_max=target_date_max,
        model_version=f"{me.CALIBRATION_METADATA_VERSION}-identity",
        preprocessing_version="calibration_identity_preprocessing_1",
        calibration_version=me.CALIBRATION_METADATA_VERSION,
        created_utc=created_utc, ledger=ledger,
        calibration_information_cutoff=fit_cutoff,
        diagnostic_only=bool(ledger["diagnosticOnly"]),
        synthetic_only=bool(ledger["syntheticOnly"]),
        not_real_evidence=bool(ledger["notRealEvidence"]))
    cal_manifest = _validate_artifact_manifest_against_eval(
        cal_manifest, earliest_eval_origin=earliest_eval_origin,
        earliest_eval_target=earliest_eval_target,
        evaluated_outcome_ids=evaluated_outcome_ids or [],
        context="ensemble calibration artifact",
        require_authoritative=bool(real_evidence and not structural_mode),
        validation_mode=validation_mode)
    fit_cutoff = cal_manifest["fitInformationCutoff"]
    identity_payload["fitLedgerSha256"] = ledger["ledgerSha256"]
    emitted_disposition = copy.deepcopy(ledger.get("evidenceDisposition") or {})
    emitted_disposition.update({
        "evidenceKind": ledger["evidenceKind"],
        "syntheticOnly": bool(ledger["syntheticOnly"]),
        "notRealEvidence": bool(ledger["notRealEvidence"]),
        "diagnosticOnly": bool(ledger["diagnosticOnly"]),
        "fixtureOnly": bool(ledger["syntheticOnly"]),
        "contractFixtureOnly": bool(ledger.get("contractFixtureOnly")),
        "structuralValidationOnly": bool(
            ledger.get("structuralValidationOnly")),
        "authoritativeEligible": bool(ledger["authoritative"]),
        "realEvidenceBound": bool(ledger["authoritative"]),
        "activationAllowed": False,
    })
    return {
        "calibrationMetadataVersion": me.CALIBRATION_METADATA_VERSION,
        "ensembleVersion": me.ENSEMBLE_VERSION,
        "pipelineVersion": A10B_PIPELINE_VERSION,
        "gatePolicyVersion": me.GATE_POLICY_VERSION,
        "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
        "gateCriteria": me.frozen_gate_criteria(),
        "correctedSplitManifestVersion": mr.CORRECTED_SPLIT_MANIFEST_VERSION,
        "correctedPredeclarationVersion": mr.CORRECTED_PREDECLARATION_VERSION,
        "createdUtc": created_utc,
        "evidenceKind": ledger["evidenceKind"],
        "declaredEvidenceKind": str(evidence_kind),
        "validationMode": validation_mode,
        "authoritative": bool(ledger["authoritative"]),
        "diagnosticOnly": bool(ledger["diagnosticOnly"]),
        "syntheticOnly": bool(ledger["syntheticOnly"]),
        "notRealEvidence": bool(ledger["notRealEvidence"]),
        "fixtureOnly": bool(ledger["syntheticOnly"]),
        "contractFixtureOnly": bool(ledger.get("contractFixtureOnly")),
        "structuralValidationOnly": bool(
            ledger.get("structuralValidationOnly")),
        "authoritativeEligible": bool(ledger["authoritative"]),
        "realEvidenceBound": bool(ledger["authoritative"]),
        "evidenceDisposition": copy.deepcopy(emitted_disposition),
        "provenance": copy.deepcopy(ledger.get("provenance") or {}),
        "sourceVersions": copy.deepcopy(ledger.get("sourceVersions") or {}),
        "backingManifest": copy.deepcopy(ledger.get("backingManifest") or {}),
        "blockerCodes": list(ledger.get("blockerCodes") or []),
        "markers": list(ledger.get("markers") or []),
        "evidenceClass": ledger["evidenceClass"],
        "activationStatus": activation_status,
        "activationAllowed": bool(
            activation_allowed and ledger["authoritative"]
            and not structural_mode),
        "defaultModelUnchanged": True,
        "scoringVersion": str(scoring_version),
        "scoringWeights": {str(k): float(v) for k, v in dict(scoring_weights).items()},
        "leagueId": str(league_id),
        "componentIds": list(component_ids),
        "baselineComponentId": baseline_component_id,
        "ensembleKind": ensemble_kind,
        "calibrationMode": CALIBRATION_FIT_MODE,
        "distributionTransform": None,
        "fitManifest": cal_manifest,
        "fitLedger": ledger,
        "fitLedgerVersion": ledger["ledgerVersion"],
        "fitLedgerSha256": ledger["ledgerSha256"],
        "fitLedgerInputDigest": ledger["consumedInputDigest"],
        "fitLedgerRole": "threshold_grid",
        "fitLedgerCaseMembershipSha256": ledger["caseMembershipSha256"],
        "fitLedgerOutcomeIdsSha256": ledger["caseFoldMembership"]["outcomeIdsSha256"],
        "fitLedgerAuthoritative": bool(ledger["authoritative"]),
        "fitLedgerDiagnosticOnly": bool(ledger["diagnosticOnly"]),
        "fitLedgerSyntheticOnly": bool(ledger["syntheticOnly"]),
        "selectedCaseCount": ledger["consumedCaseCount"],
        "selectedOutcomeCount": ledger["consumedOutcomeCount"],
        "trainingCutoff": fit_cutoff,
        "fitInformationCutoff": fit_cutoff,
        "artifactCutoffs": copy.deepcopy(cal_manifest.get("artifactCutoffs") or {}),
        "trainingOutcomeIds": earlier_outcome_ids,
        "targetDateMax": target_date_max,
        "thresholdGrid": list(grid),
        "thresholds": thresholds_block,
        "calibrationDependencies": calibration_dependencies,
        "fitIdentity": {
            "calibrationIdentitySha256": mfl.sha256_json(identity_payload),
            "fitTargetDateMin": target_date_min,
            "fitTargetDateMax": target_date_max,
            "fitInformationCutoff": fit_cutoff,
            "executionTimestamp": cal_manifest.get("executionTimestamp"),
            "historicalRecomputationUtc": ledger.get(
                "historicalRecomputationUtc"),
            "authoritative": cal_manifest.get("authoritative"),
            "fitType": cal_manifest.get("fitType"),
            "fitLedgerSha256": ledger.get("ledgerSha256"),
            "fitLedgerInputDigest": ledger.get("consumedInputDigest"),
            "caseMembershipSha256": ledger.get("caseMembershipSha256"),
            "weightFitLedgerSha256": (
                weight_fit_ledger.get("ledgerSha256")
                if weight_fit_ledger is not None else None),
            "earliestEvaluatedOrigin": earliest_eval_origin,
            "earliestEvaluatedTargetDate": earliest_eval_target,
            "strictlyBeforeEarliestEvaluatedOrigin": True,
        },
        "fitAvailability": {
            "maxInputAvailability": cal_manifest.get("maxInputAvailability"),
            "maxInputAvailabilitySource": cal_manifest.get(
                "maxInputAvailabilitySource"),
            "maxInputAvailabilityEvidenceQuality": cal_manifest.get(
                "maxInputAvailabilityEvidenceQuality"),
            "ledgerMaxInputAvailability": ledger.get("maxInputAvailability"),
            "ledgerAvailabilityComplete": bool(ledger.get("availabilityComplete")),
            "authoritative": cal_manifest.get("authoritative"),
            "diagnosticOnly": bool(ledger.get("diagnosticOnly")),
            "syntheticOnly": bool(ledger.get("syntheticOnly")),
            "fitType": cal_manifest.get("fitType"),
            "executionTimestamp": cal_manifest.get("executionTimestamp"),
            "historicalRecomputationUtc": ledger.get(
                "historicalRecomputationUtc"),
        },
        "fitDates": {
            "fitTargetDateMin": target_date_min,
            "fitTargetDateMax": target_date_max,
            "fitInformationCutoff": fit_cutoff,
            "fitInformationCutoffSource": ledger.get(
                "fitInformationCutoffSource"),
            "maxInputAvailability": ledger.get("maxInputAvailability"),
            "earliestEvaluatedOrigin": earliest_eval_origin,
            "earliestEvaluatedTargetDate": earliest_eval_target,
            "createdUtc": created_utc,
            "historicalRecomputationUtc": ledger.get(
                "historicalRecomputationUtc"),
        },
        "rawPredictiveDrawsRetained": False,
    }


# ---------------------------------------------------------------------------
# Saved weekly Lock-In strict-beat event grading
def _extract_event_field(event, *paths, default=None):
    for path in paths:
        current = event
        found = True
        for part in path.split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                found = False
                break
        if found and current is not None:
            return current
    return default


def _extract_event_game_ids(event, *paths):
    value = _extract_event_field(event, *paths)
    if value is None:
        return None
    if isinstance(value, str):
        value = [item.strip() for item in value.split(",") if item.strip()]
    if not isinstance(value, (list, tuple)):
        return None
    return [str(item) for item in value]


def _parse_event_timestamp(value):
    if value in (None, ""):
        return None
    try:
        return replay.parse_timestamp(str(value))
    except Exception:
        return None


def _suspicious_evidence_text(value):
    text = str(value or "").casefold()
    return any(token in text for token in (
        "synthetic", "fixture", "unverified", "manual", "claim",
        "assertion", "self-reported", "self_reported", "placeholder",
        "stub", "demo", "fake"))


def _event_verification_contract(event, index):
    """Evaluate B06/B07/B02 evidence/completion contract for a saved event.

    Accepts both normalized B05 event fields and B06 prospective-sample /
    evidence-verification-disposition payloads (root or nested) plus B07
    result identity/revision/cutoff fields.  A self-asserted source label or
    hash of a declaration never satisfies this contract.
    """
    prospective_sample = _extract_event_field(
        event, "prospectiveSample", "prospective_sample", "preOutcome",
        default=None)
    sample = prospective_sample if isinstance(prospective_sample, dict) else {}
    disposition = _extract_event_field(
        event, "evidenceVerificationDisposition",
        "decisionEvidenceVerificationDisposition", "verificationDisposition",
        "evidenceVerification", default=None)
    disposition = disposition if isinstance(disposition, dict) else {}
    status = _extract_event_field(
        event, "verificationStatus", "verification.verificationStatus",
        "evidenceVerification.verificationStatus",
        "classification.verificationStatus",
        "decisionEvidence.verificationStatus",
        "evidenceVerificationDisposition.verificationStatus",
        "prospectiveSample.verificationStatus", default="")
    evidence_class = _extract_event_field(
        event, "evidenceClass", "prospectiveCategory",
        "classification.evidenceClass", "verification.evidenceClass",
        "evidenceVerification.evidenceClass",
        "evidenceVerificationDisposition.evidenceClass",
        "prospectiveSample.prospectiveCategory", default="")
    authoritative_verified = _extract_event_field(
        event, "authoritativeVerified", "verification.authoritativeVerified",
        "evidenceVerification.authoritativeVerified",
        "evidenceVerificationDisposition.authoritativeVerified",
        "prospectiveSample.authoritativeVerified", default=False)
    prospective_eligible = _extract_event_field(
        event, "prospectiveEligible", "prospectiveEligibility.eligible",
        "evidenceVerification.prospectiveEligible",
        "evidenceVerificationDisposition.prospectiveEligible",
        "prospectiveSample.prospectiveEligible", default=False)
    authoritative_prospective = _extract_event_field(
        event, "authoritativeProspectiveEligible",
        "authoritativePreOutcomeEligible",
        "prospectiveEligibility.authoritativeEligible",
        "evidenceVerification.authoritativeProspectiveEligible",
        "evidenceVerificationDisposition.authoritativeProspectiveEligible",
        "prospectiveSample.authoritativePreOutcomeEligible",
        "prospectiveSample.authoritativeProspectiveEligible", default=False)
    blocker_values = []
    for paths in (
            ("prospectiveBlockers",), ("blockers",),
            ("prospectiveEligibility.blockers",),
            ("evidenceVerificationBlockers",), ("verificationBlockers",),
            ("prospectiveBlockerCodes",), ("blockingReasons",),
            ("evidenceVerificationDisposition.verificationBlockers",),
            ("evidenceVerificationDisposition.prospectiveBlockers",),
            ("prospectiveSample.evidenceVerificationBlockers",),
            ("prospectiveSample.verificationBlockers",),
            ("prospectiveSample.prospectiveBlockerCodes",),
            ("prospectiveSample.blockingReasons",)):
        value = _extract_event_field(event, *paths, default=None)
        if value is None:
            continue
        if isinstance(value, str):
            if value:
                blocker_values.append(value)
        elif isinstance(value, (list, tuple, set)):
            blocker_values.extend(str(item) for item in value if item)
        elif value:
            blocker_values.append(str(value))
    blockers = sorted(set(blocker_values))
    excluded = _extract_event_field(
        event, "excludedFromEvidence", "classification.excludedFromEvidence",
        "prospectiveSample.excludedFromEvidence", default=False)
    source_raw = _extract_event_field(
        event, "source", "verification.source", "evidence.source",
        "evidenceSourceIdentity.source", "sourceIdentity.source",
        "evidenceVerificationDisposition.sourceIdentity.source",
        "evidenceVerificationDisposition.source", default="")
    if isinstance(source_raw, dict):
        source_raw = source_raw.get("source") or ""
    source_id = _extract_event_field(
        event, "sourceEvidenceId", "verification.sourceEvidenceId",
        "provenance.sourceEvidenceId", "evidence.sourceEvidenceId",
        "evidenceSourceIdentity.sourceRecordId",
        "sourceIdentity.sourceRecordId",
        "evidenceVerificationDisposition.sourceIdentity.sourceRecordId",
        "evidenceVerificationDisposition.sourceEvidenceId", default="")
    if isinstance(source_id, dict):
        source_id = source_id.get("sourceRecordId") or ""
    content_hash = _extract_event_field(
        event, "payloadHash", "contentSha256", "evidenceSha256",
        "artifactDigest", "evidenceArtifactDigest",
        "verification.contentSha256", "evidence.contentSha256",
        "evidenceVerificationDisposition.artifactDigest", default="")
    verification_method = _extract_event_field(
        event, "verificationMethod", "evidenceVerificationMethod",
        "verification.method", "evidence.verificationMethod",
        "evidenceVerificationDisposition.verificationMethod", default="")
    decision_at = _extract_event_field(
        event, "decisionAt", "decision.decisionAt", "recordedAt",
        "evidence.decisionAt", "prospectiveSample.decisionAt", default=None)
    observed_at = _extract_event_field(
        event, "observedAt", "verifiedSourcePublishedAt", "importedAt",
        "verification.observedAt", "evidence.observedAt",
        "prospectiveSample.verifiedSourcePublishedAt",
        "prospectiveSample.observedAt", default=None)
    deadline = _extract_event_field(
        event, "deadline", "tipoff", "relevantCutoff", "finalizationCutoff",
        "evidenceCutoff", "evaluatedCutoff",
        "gameSetCoverage.grading.cutoff", "prospectiveSample.deadline",
        default=None)
    synthetic_flag = bool(
        event.get("syntheticOnly") is True
        or event.get("notRealEvidence") is True
        or event.get("synthetic") is True
        or sample.get("syntheticOrExcluded") is True
        or disposition.get("synthetic") is True
        or _extract_event_field(
            event, "syntheticOnly", "provenance.syntheticOnly",
            "evidence.syntheticOnly", default=False) is True)
    evidence_kind = str(_extract_event_field(
        event, "evidenceKind", "provenance.evidenceKind", default="")).strip()
    evidence_type = str(_extract_event_field(
        event, "evidenceType", "evidenceTypeName", default="")).strip()
    reasons = []
    if synthetic_flag or _suspicious_evidence_text(evidence_kind) or \
            _suspicious_evidence_text(evidence_type):
        reasons.append("synthetic_or_fixture_evidence")
    if str(status).casefold() not in (
            "independently_verified", "verified_authoritative",
            "verified_independent"):
        reasons.append("verification_status_not_independently_verified")
    if str(evidence_class).casefold() not in (
            "independently_verified_contemporaneous",
            "independently_verified"):
        reasons.append("evidence_class_not_independently_verified_contemporaneous")
    if authoritative_verified is not True:
        reasons.append("authoritative_verified_not_true")
    if prospective_eligible is not True:
        reasons.append("prospective_eligible_not_true")
    if authoritative_prospective is not True:
        reasons.append("authoritative_prospective_eligible_not_true")
    if blockers:
        reasons.append("prospective_or_verification_blockers_present")
    if excluded is True:
        reasons.append("excluded_from_evidence")
    # B06 linked back-artifact verification must identify verified record(s).
    record_verification = None
    for candidate in (
            _extract_event_field(event, "evidenceRecordVerification",
                                 default=None),
            sample.get("evidenceRecordVerification"),
            disposition.get("evidenceRecordVerification")):
        if isinstance(candidate, dict):
            record_verification = candidate
            break
    if record_verification is not None:
        verified_ids = record_verification.get("verifiedRecordIds")
        record_ids = record_verification.get("recordIds")
        all_verified = record_verification.get("allVerified")
        if verified_ids is not None:
            if not isinstance(verified_ids, (list, tuple)) or not verified_ids:
                reasons.append("no_independently_verified_record_ids")
        elif not (all_verified is True
                  and isinstance(record_ids, (list, tuple)) and record_ids):
            reasons.append("no_independently_verified_record_ids")
    if not str(source_raw).strip() or _suspicious_evidence_text(source_raw):
        reasons.append("missing_or_unverified_durable_source")
    if not str(source_id).strip() or _suspicious_evidence_text(source_id):
        reasons.append("missing_or_unverified_source_evidence_id")
    hash_text = str(content_hash or "").strip().lower()
    if not (len(hash_text) == 64 and all(ch in "0123456789abcdef" for ch in hash_text)):
        reasons.append("missing_or_invalid_durable_evidence_content_hash")
    method_text = str(verification_method or "").strip().casefold()
    if not method_text or _suspicious_evidence_text(verification_method) or \
            method_text in ("none", "self_asserted", "self-reported",
                            "declared", "claim_only_declaration",
                            "legacy_declaration_only_v1",
                            "unverified_timestamp_method",
                            "unsupported_evidence_channel"):
        reasons.append("missing_or_self_asserted_verification_method")
    decision_dt = _parse_event_timestamp(decision_at)
    observed_dt = _parse_event_timestamp(observed_at)
    deadline_dt = _parse_event_timestamp(deadline)
    if decision_dt is None:
        reasons.append("missing_or_invalid_decision_timestamp")
    if observed_dt is None:
        reasons.append("missing_or_invalid_observation_timestamp")
    if deadline_dt is not None:
        if decision_dt is not None and decision_dt >= deadline_dt:
            reasons.append("decision_at_or_after_relevant_cutoff")
        if observed_dt is not None and observed_dt >= deadline_dt:
            reasons.append("observed_at_or_after_relevant_cutoff")
    # B02/B07 completion contract: verified final/completion as-of with
    # canonical grade/result/evidence revision; duplicate/ambiguous grades
    # rejected.
    verified_final = _extract_event_field(
        event, "verifiedFinal", "finalVerified", "weekly.graded",
        "weeklyVerified", "gradingEvidence.finalVerified", default=None)
    grade_status = _extract_event_field(
        event, "gradeStatus", "weekly.gradeStatus",
        "gradingEvidence.gradeStatus", default=None)
    grading = _extract_event_field(
        event, "gradingEvidence", "completionResolution", "finalResolution",
        "grading", "resultEvidence", "completion", default=None)
    grading_dict = grading if isinstance(grading, dict) else {}
    completion_verified = bool(
        grading_dict.get("finalVerified") is True
        or grading_dict.get("verifiedFinal") is True
        or grading_dict.get("completionVerified") is True
        or grading_dict.get("finalCompletionVerified") is True
        or event.get("completionVerified") is True
        or event.get("finalCompletionVerified") is True
        or event.get("finalCompletionVerified") is True)
    revision_id = _extract_event_field(
        event, "resultRevisionId", "gradeRevision", "finalRevisionId",
        "resultRevision", "resultIdentity", "evidenceRevision",
        "gradingEvidence.resultRevisionId",
        "gradingEvidence.revisionId", "gradingEvidence.resultIdentity",
        "completionResolution.revisionId",
        "completionResolution.resultRevisionId",
        "result.resultIdentity", default=None)
    if not completion_verified:
        reasons.append("b02_b07_completion_not_verified")
    if str(grade_status or "").casefold() != "graded":
        reasons.append("grade_status_not_graded")
    if verified_final is False:
        reasons.append("final_not_verified")
    if not str(revision_id or "").strip():
        reasons.append("missing_canonical_grade_result_revision")
    return {
        "verified": not reasons,
        "reasons": reasons,
        "verificationStatus": str(status) if status not in (None, "") else None,
        "evidenceClass": str(evidence_class) if evidence_class not in (None, "") else None,
        "source": source_raw or None,
        "sourceEvidenceId": source_id or None,
        "contentSha256": hash_text or None,
        "verificationMethod": verification_method or None,
        "decisionAt": str(decision_at) if decision_at not in (None, "") else None,
        "observedAt": str(observed_at) if observed_at not in (None, "") else None,
        "deadline": str(deadline) if deadline not in (None, "") else None,
        "completionVerified": bool(completion_verified),
        "gradeRevision": revision_id or None,
        "index": index,
    }


def _evaluate_weekly_lock_in_events_legacy(
    events, *, evidence_kind="unspecified",
    max_brier_deterioration=None, max_calibration_deterioration=None,
    max_mean_brier=None, max_mean_calibration_error=None,
    require_verified_prospective=None, validation_mode="production",
    source_verifier=None,
):
    """Grade saved weekly Lock-In strict-beat events.

    For real evidence, only saved independently verified contemporaneous
    prospective Lock-In decisions satisfying the B06 verification, B02/B07
    completion/grade revision and strict score outcome-coverage contracts are
    counted.  Partial/unverified evidence is reported explicitly with
    ``partial=True`` and can never allow activation until full required evidence
    passes.  The original frozen secondary checks (saved Lock-In odds strict
    Brier deterioration <= 0.001 and mean calibration error deterioration <=
    0.01) are preserved.  Historical threshold proxies are rejected.
    """
    if validation_mode not in mek.VALIDATION_MODES:
        raise ValueError(
            f"unsupported validation_mode {validation_mode!r}")
    structural_mode = (
        validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE)
    real_evidence = _is_real_evidence(evidence_kind)
    events_disposition = mek.inspect_evidence(
        {"events": events if isinstance(events, list) else ([] if events is None else [events])},
        requested_evidence_kind=evidence_kind,
        context="weekly Lock-In gate", root_label="weeklyEvents",
        validation_mode=validation_mode, source_verifier=source_verifier)
    if real_evidence and not structural_mode:
        conflict_reason = mek.real_mode_conflict_reason(events_disposition)
        if conflict_reason is not None:
            from . import ml_ensemble_evidence as _mee
            raise _mee.EnsembleEvidenceError(
                "synthetic_real_evidence_conflict",
                f"weekly Lock-In gate: {conflict_reason}",
                markers=events_disposition["markers"][:8])
    if structural_mode and real_evidence:
        # Structural fixture validation never grants real weekly gate authority.
        real_evidence = False
    if require_verified_prospective is None:
        require_verified_prospective = real_evidence
    if real_evidence and not require_verified_prospective:
        raise ValueError(
            "real evidence requires independently verified prospective saved "
            "weekly Lock-In events; verification cannot be disabled")
    criteria = mr.frozen_release_gate_criteria()
    frozen_tolerances = criteria["secondaryTolerances"]
    if real_evidence:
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
    max_brier_deterioration = (
        frozen_tolerances["maxLockInOddsBrierDeterioration"]
        if max_brier_deterioration is None
        else float(max_brier_deterioration))
    max_calibration_deterioration = (
        frozen_tolerances["maxLockInOddsMeanCalibrationErrorDeterioration"]
        if max_calibration_deterioration is None
        else float(max_calibration_deterioration))
    min_verified = int(criteria.get("weeklyLockInMinimumVerifiedEvents", 1))
    events_disposition_summary = mek.disposition_summary(events_disposition)
    base_pending = {
        "evaluationVersion": A10B_PIPELINE_VERSION,
        "evidenceKind": str(evidence_kind),
        "gatePolicyVersion": me.GATE_POLICY_VERSION,
        "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
        "diagnosticOnly": not real_evidence,
        "syntheticOnly": bool(events_disposition_summary["syntheticOnly"]),
        "fixtureOnly": bool(events_disposition_summary["fixtureOnly"]),
        "contractFixtureOnly": bool(
            events_disposition_summary["contractFixtureOnly"]),
        "structuralValidationOnly": bool(
            events_disposition_summary["structuralValidationOnly"]),
        "evidenceDisposition": copy.deepcopy(events_disposition_summary),
        "blockerCodes": list(events_disposition_summary["blockerCodes"]),
        "markers": list(events_disposition_summary["markers"]),
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "verificationRequired": bool(require_verified_prospective),
        "partial": True,
        "fullEvidencePass": False,
        "verifiedProspectiveEvidence": False,
        "passed": None,
        "evaluated": False,
        "pending": True,
        "rawPredictiveDrawsRetained": False,
        "independenceDefault": True,
        "strictRule": "actualWeeklyBest > scoreToBeat (ties do not beat)",
        "savedProbabilitySource": "saved_decision_odds",
    }
    if events is None:
        return {
            **base_pending,
            "status": "pending_no_saved_weekly_lock_in_decisions",
            "reason": ("no saved weekly Lock-In decision records supplied; "
                       "historical threshold proxies are never substituted"),
            "partialGateStatus": {
                "partial": True, "status": "pending_no_events",
                "usableEvents": 0, "rejectedEvents": 0, "pendingEvents": 0,
                "fullRequiredEvidencePass": False,
            },
        }
    if not isinstance(events, (list, tuple)):
        raise ValueError("weekly Lock-In events must be a list")
    if not events:
        return {
            **base_pending,
            "status": "pending_no_saved_weekly_lock_in_decisions",
            "reason": "saved weekly Lock-In event list is empty",
            "partialGateStatus": {
                "partial": True, "status": "pending_no_events",
                "usableEvents": 0, "rejectedEvents": 0, "pendingEvents": 0,
                "fullRequiredEvidencePass": False,
            },
        }
    events_list = [dict(event) for event in events if isinstance(event, dict)]
    if len(events_list) != len(events):
        raise ValueError("every saved weekly Lock-In event must be a mapping")
    # Explicitly reject proxy records and dependence-as-default claims.
    for index, event in enumerate(events_list):
        proxy_flag = bool(
            _extract_event_field(event, "historicalThresholdProxy",
                                 "proxy", "thresholdProxy", default=False))
        evidence_type = str(_extract_event_field(
            event, "evidenceType", "evidenceTypeName", default="")).casefold()
        if proxy_flag or evidence_type in (
                "historical_threshold_proxy", "threshold_proxy",
                "historical_threshold", "proxy"):
            raise ValueError(
                "historical threshold proxy cannot be counted as a saved "
                f"Lock-In decision (event #{index})")
        if _extract_event_field(event, "proxyOnly", default=False):
            raise ValueError(
                "historical threshold proxy cannot be counted as a saved "
                f"Lock-In decision (event #{index})")
    records = []
    rejected = []
    pending = []
    dependence = []
    verified_records = 0
    seen_decision_ids = set()
    seen_group_keys = set()
    for index, event in enumerate(events_list):
        decision_id = _extract_event_field(
            event, "decisionId", "decision_id", "id", "savedDecisionId")
        if decision_id in (None, ""):
            rejected.append({"index": index, "reason": "missing_saved_decision_id"})
            continue
        decision_id = str(decision_id)
        if decision_id in seen_decision_ids:
            raise ValueError(
                f"duplicate saved weekly Lock-In decisionId {decision_id!r}")
        seen_decision_ids.add(decision_id)
        group_key = _extract_event_field(
            event, "groupKey", "playerWeekKey", "canonicalIdentity.playerWeekKey")
        if group_key not in (None, ""):
            group_key = str(group_key)
            if group_key in seen_group_keys:
                raise ValueError(
                    "duplicate saved weekly Lock-In decision groupKey "
                    f"{group_key!r} cannot inflate sample size")
            seen_group_keys.add(group_key)
        verification_contract = _event_verification_contract(event, index)
        if require_verified_prospective and not verification_contract["verified"]:
            rejected.append({
                "index": index, "decisionId": decision_id,
                "reason": "unverified_or_incomplete_prospective_evidence",
                "verificationReasons": list(verification_contract["reasons"]),
                "verificationContract": verification_contract,
            })
            continue
        path_version = str(_extract_event_field(
            event, "pathModelVersion", "odds.pathModelVersion",
            "weekly.pathModelVersion",
            "provenance.savedProbabilityPathVersion",
            "weekly.provenance.savedProbabilityPathVersion",
            "pathVersion", default="")).strip()
        dependence_name = str(_extract_event_field(
            event, "dependence", "odds.dependence", "pathModel",
            "componentPersistence", default="")).strip()
        if path_version in WEEKLY_LOCKIN_DEPENDENCE_PATH_VERSIONS or (
                dependence_name and dependence_name.casefold() not in (
                    "independent", "false", "0", "independent_played_game",
                    "independent_played_game_component_draws")):
            separately_passed = bool(_extract_event_field(
                event, "separatelyPredeclaredDependenceGatePassed", default=False))
            dependence.append({
                "decisionId": decision_id,
                "pathModelVersion": path_version or None,
                "dependence": dependence_name or None,
                "separatelyPredeclaredDependenceGatePassed": separately_passed,
            })
            if not separately_passed:
                raise ValueError(
                    "weekly Lock-In dependence variant requires a separately "
                    "predeclared dependence gate; independent played-game "
                    "paths remain the default")
            continue
        if path_version and path_version not in WEEKLY_LOCKIN_INDEPENDENT_PATH_VERSIONS:
            raise ValueError(
                f"saved weekly Lock-In decision {decision_id!r} has unsupported "
                f"independent path version {path_version!r}")
        explicit_period = _extract_event_field(
            event, "periodVerified", "verifiedPeriod",
            "period.verified", "gameSetCoverage.periodVerified",
            "weekly.periodVerified")
        if explicit_period is not None:
            period_verified = bool(explicit_period)
        elif "weekAssignmentVerified" in event:
            period_verified = bool(event.get("weekAssignmentVerified"))
        elif _extract_event_field(event, "provenance.gameResolutions") is not None:
            resolutions = _extract_event_field(
                event, "provenance.gameResolutions") or []
            period_verified = bool(
                resolutions
                and all(isinstance(item, dict)
                        and item.get("weekAssignmentVerified") is True
                        and item.get("identityVerified") is not False
                        and item.get("movedOutsideDecisionWeek") is not True
                        and item.get("disputedMove") is not True
                        for item in resolutions)
                and not bool(_extract_event_field(
                    event, "scheduleVerification.pendingVerification",
                    default=False)))
        else:
            period_verified = False
        week = _extract_event_field(
            event, "week", "matchupWeek", "period.week", "odds.week",
            "canonicalIdentity.matchupWeek")
        season = _extract_event_field(
            event, "season", "period.season", "canonicalIdentity.season")
        if season in (None, ""):
            season = "unspecified"
        if not period_verified or week in (None, ""):
            pending.append({
                "index": index, "decisionId": decision_id,
                "reason": "period_not_verified_or_missing",
            })
            continue
        saved_set = _extract_event_game_ids(
            event, "savedEligibleGameIds", "eligibleGameIds",
            "gameSetCoverage.grading.eligibleGameIds",
            "gameSetCoverage.eligibleGameIds",
            "odds.selectedGameIds", "selectedGameIds",
            "weekly.selectedGameIds", "gameIds", "odds.usableGameIds")
        if not saved_set:
            rejected.append({
                "index": index, "decisionId": decision_id,
                "reason": "missing_saved_eligible_game_set",
            })
            continue
        if len(set(saved_set)) != len(saved_set):
            rejected.append({
                "index": index, "decisionId": decision_id,
                "reason": "duplicate_saved_eligible_game_id",
            })
            continue
        unresolved = _extract_event_field(
            event, "unresolvedGameIds", "missingGameIds",
            "gameSetCoverage.grading.missingGameIds", default=None)
        if isinstance(unresolved, str):
            unresolved = [item for item in unresolved.split(",") if item.strip()]
        if unresolved:
            rejected.append({
                "index": index, "decisionId": decision_id,
                "reason": "incomplete_outcome_game_coverage",
                "unresolvedGameIds": sorted(str(item) for item in unresolved),
            })
            continue
        partial_coverage = _extract_event_field(
            event, "partialCoverage",
            "gameSetCoverage.grading.partialCoverage", default=False)
        if partial_coverage is True:
            rejected.append({
                "index": index, "decisionId": decision_id,
                "reason": "partial_outcome_game_coverage_rejected",
            })
            continue
        final_set = _extract_event_game_ids(
            event, "gradedGameIds", "finalGameIds", "verifiedFinalGameIds",
            "resultPlayedGameIds", "playedGameIds",
            "gameSetCoverage.grading.resultPlayedGameIds",
            "gameSetCoverage.grading.resultGameIds",
            "weeklyGradedGameIds", "gameSetCoverage.gradedGameIds")
        if final_set is None:
            rejected.append({
                "index": index, "decisionId": decision_id,
                "reason": "missing_verified_graded_game_set",
            })
            continue
        if sorted(saved_set) != sorted(final_set):
            rejected.append({
                "index": index, "decisionId": decision_id,
                "reason": "saved_eligible_game_set_mismatch",
                "savedEligibleGameIds": sorted(saved_set),
                "gradedGameIds": sorted(final_set),
            })
            continue
        game_set_verified = _extract_event_field(
            event, "gameSetVerified", "sameGameSetVerified",
            "gameSetCoverage.verified", default=None)
        if game_set_verified is False or (
                real_evidence and game_set_verified is not True):
            rejected.append({
                "index": index, "decisionId": decision_id,
                "reason": "game_set_not_verified",
            })
            continue
        score_to_beat = _extract_event_field(
            event, "scoreToBeat", "odds.scoreToBeat", "score_to_beat")
        try:
            score_to_beat = float(score_to_beat)
        except (TypeError, ValueError):
            rejected.append({
                "index": index, "decisionId": decision_id,
                "reason": "missing_score_to_beat"})
            continue
        if not math.isfinite(score_to_beat):
            rejected.append({
                "index": index, "decisionId": decision_id,
                "reason": "invalid_score_to_beat"})
            continue
        probability_raw = _extract_event_field(
            event, "pBeatsScoreIfPlaysSelectedGames", "savedProbability",
            "pBeats", "odds.pBeatsScoreIfPlaysSelectedGames",
            "weekly.pBeatsScoreIfPlaysSelectedGames",
            "gameSetCoverage.grading.savedProbability")
        try:
            probability = float(probability_raw)
        except (TypeError, ValueError):
            rejected.append({
                "index": index, "decisionId": decision_id,
                "reason": "missing_saved_probability"})
            continue
        if not math.isfinite(probability) or not (0.0 <= probability <= 1.0):
            rejected.append({
                "index": index, "decisionId": decision_id,
                "reason": "invalid_saved_probability"})
            continue
        baseline_probability_raw = _extract_event_field(
            event, "baselinePBeatsScoreIfPlaysSelectedGames",
            "releasedPBeatsScoreIfPlaysSelectedGames",
            "baselineProbability", "odds.baselinePBeatsScoreIfPlaysSelectedGames")
        baseline_probability = None
        if baseline_probability_raw is not None:
            try:
                baseline_probability = float(baseline_probability_raw)
            except (TypeError, ValueError):
                baseline_probability = None
            if baseline_probability is not None and (
                    not math.isfinite(baseline_probability)
                    or not (0.0 <= baseline_probability <= 1.0)):
                rejected.append({
                    "index": index, "decisionId": decision_id,
                    "reason": "invalid_baseline_saved_probability",
                })
                continue
        if real_evidence and baseline_probability is None:
            rejected.append({
                "index": index, "decisionId": decision_id,
                "reason": "missing_baseline_saved_probability_for_secondary_gate",
            })
            continue
        verified_final = _extract_event_field(
            event, "verifiedFinal", "finalVerified", "weekly.graded",
            "weeklyVerified")
        grade_status = _extract_event_field(
            event, "gradeStatus", "weekly.gradeStatus")
        if verified_final is None and grade_status is not None:
            verified_final = str(grade_status).casefold() == "graded"
        if verified_final is None:
            verified_final = bool(_extract_event_field(
                event, "weekly.graded", default=False)) or bool(
                    grade_status and str(grade_status).casefold() == "graded")
        if verified_final is False or (
                grade_status not in (None, "") and
                str(grade_status).casefold() != "graded"):
            pending.append({
                "index": index, "decisionId": decision_id,
                "reason": "final_not_verified"})
            continue
        actual_best = _extract_event_field(
            event, "actualWeeklyBest", "realizedBestFpts", "weeklyBestActual",
            "weekly.realizedBestFpts")
        if actual_best is None:
            scores_by_game = _extract_event_field(
                event, "actualScoresByGame", "verifiedGameScores",
                "finalScoresByGame")
            if isinstance(scores_by_game, dict) and \
                    sorted(str(key) for key in scores_by_game) == sorted(saved_set):
                try:
                    actual_best = max(float(scores_by_game[game])
                                      for game in saved_set)
                except (TypeError, ValueError):
                    actual_best = None
        try:
            actual_best = float(actual_best)
        except (TypeError, ValueError):
            pending.append({
                "index": index, "decisionId": decision_id,
                "reason": "actual_missing_or_pending"})
            continue
        if not math.isfinite(actual_best):
            pending.append({
                "index": index, "decisionId": decision_id,
                "reason": "actual_invalid"})
            continue
        beaten = 1.0 if actual_best > score_to_beat else 0.0
        brier = (probability - beaten) ** 2
        baseline_brier = None
        if baseline_probability is not None:
            baseline_brier = (baseline_probability - beaten) ** 2
        if verification_contract["verified"]:
            verified_records += 1
        records.append({
            "decisionId": decision_id,
            "week": int(week) if str(week).lstrip("-").isdigit() else str(week),
            "season": str(season),
            "savedEligibleGameIds": sorted(saved_set),
            "gradedGameIds": sorted(final_set),
            "scoreToBeat": score_to_beat,
            "savedProbability": probability,
            "baselineSavedProbability": baseline_probability,
            "actualWeeklyBest": actual_best,
            "beaten": beaten,
            "brier": brier,
            "baselineBrier": baseline_brier,
            "pathModelVersion": path_version or "independent_default",
            "periodVerified": True,
            "finalVerified": True,
            "verificationContract": verification_contract,
            "verifiedProspectiveEvidence": bool(
                verification_contract["verified"] and real_evidence),
        })
    partial = bool(
        rejected or pending or dependence
        or len(records) < len(events_list))
    if not records:
        return {
            **base_pending,
            "status": "pending_no_usable_saved_weekly_lock_in_events",
            "eventsProvided": len(events_list),
            "rejected": rejected,
            "pendingReasons": pending,
            "partial": True,
            "fullEvidencePass": False,
            "verifiedProspectiveEvidence": False,
            "dependenceVariant": {
                "events": dependence,
                "reopenWeeklyGate": bool(dependence),
                "independentDefaultPreserved": True,
            },
            "partialGateStatus": {
                "partial": True,
                "status": "no_usable_verified_events",
                "usableEvents": 0,
                "rejectedEvents": len(rejected),
                "pendingEvents": len(pending),
                "fullRequiredEvidencePass": False,
            },
            "reason": ("no saved weekly Lock-In event had a verified period, "
                       "matching saved/graded game set, verified final and "
                       "required independent verification"),
            "rawPredictiveDrawsRetained": False,
            "independenceDefault": True,
        }
    mean_brier = float(np.mean([item["brier"] for item in records]))
    mean_probability = float(np.mean([item["savedProbability"] for item in records]))
    observed_rate = float(np.mean([item["beaten"] for item in records]))
    calibration_error = abs(mean_probability - observed_rate)
    baseline_records = [item for item in records
                        if item["baselineBrier"] is not None]
    baseline_mean_brier = None
    baseline_calibration_error = None
    brier_deterioration = None
    calibration_deterioration = None
    if baseline_records:
        baseline_mean_brier = float(np.mean(
            [item["baselineBrier"] for item in baseline_records]))
        baseline_calibration_error = abs(
            float(np.mean([item["baselineSavedProbability"]
                           for item in baseline_records]))
            - float(np.mean([item["beaten"] for item in baseline_records])))
        brier_deterioration = mean_brier - baseline_mean_brier
        calibration_deterioration = (calibration_error
                                     - baseline_calibration_error)
    weeks = sorted({(item["season"], str(item["week"])) for item in records})
    checks = {
        "savedWeeklyLockInBrierDeterioration": {
            "pass": (len(baseline_records) == len(records)
                     and brier_deterioration is not None
                     and brier_deterioration <= max_brier_deterioration),
            "observedDeterioration": brier_deterioration,
            "maxDeterioration": max_brier_deterioration,
            "baselineAvailable": len(baseline_records) == len(records),
        },
        "savedWeeklyLockInMeanCalibrationErrorDeterioration": {
            "pass": (len(baseline_records) == len(records)
                     and calibration_deterioration is not None
                     and calibration_deterioration <= max_calibration_deterioration),
            "observedDeterioration": calibration_deterioration,
            "maxDeterioration": max_calibration_deterioration,
            "baselineAvailable": len(baseline_records) == len(records),
        },
    }
    checks_pass = all(check["pass"] for check in checks.values())
    verified_full = bool(
        real_evidence and not partial and len(records) >= min_verified
        and verified_records == len(records) and checks_pass)
    passed = bool(checks_pass and not partial)
    if real_evidence:
        # A real gate may only report full evidence pass when every supplied
        # event is independently verified/contemporaneous and checks pass.
        passed = verified_full
    status = (
        "evaluated_passed" if passed and not partial else
        ("partial_insufficient_or_unverified_events" if partial else
         "evaluated_failed"))
    partial_status = {
        "partial": partial,
        "status": status,
        "usableEvents": len(records),
        "verifiedProspectiveEvents": verified_records,
        "requiredMinimumVerifiedEvents": min_verified,
        "rejectedEvents": len(rejected),
        "pendingEvents": len(pending),
        "dependenceEvents": len(dependence),
        "partialChecksPass": bool(checks_pass),
        "fullRequiredEvidencePass": bool(verified_full),
        "activationAllowedWhilePartial": False,
    }
    return {
        "evaluationVersion": A10B_PIPELINE_VERSION,
        "evidenceKind": str(evidence_kind),
        "gatePolicyVersion": me.GATE_POLICY_VERSION,
        "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
        "diagnosticOnly": not real_evidence,
        "syntheticOnly": bool(events_disposition_summary["syntheticOnly"]),
        "fixtureOnly": bool(events_disposition_summary["fixtureOnly"]),
        "contractFixtureOnly": bool(
            events_disposition_summary["contractFixtureOnly"]),
        "structuralValidationOnly": bool(
            events_disposition_summary["structuralValidationOnly"]),
        "evidenceDisposition": copy.deepcopy(events_disposition_summary),
        "blockerCodes": list(events_disposition_summary["blockerCodes"]),
        "markers": list(events_disposition_summary["markers"]),
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "verificationRequired": bool(require_verified_prospective),
        "status": status,
        "evaluated": True,
        "pending": False,
        "partial": partial,
        "passed": bool(passed),
        "fullEvidencePass": bool(verified_full),
        "verifiedProspectiveEvidence": bool(
            real_evidence and verified_records == len(records)
            and len(records) > 0),
        "eventsProvided": len(events_list),
        "usableSavedEvents": len(records),
        "verifiedProspectiveEvents": verified_records,
        "rejected": rejected,
        "pendingReasons": pending,
        "distinctPeriods": len(weeks),
        "periods": [{"season": season, "week": week} for season, week in weeks],
        "strictRule": "actualWeeklyBest > scoreToBeat (ties do not beat)",
        "savedProbabilitySource": "saved_decision_odds",
        "pathModelVersion": "independent_default",
        "independenceDefault": True,
        "dependenceVariant": {
            "events": dependence,
            "reopenWeeklyGate": bool(dependence),
            "independentDefaultPreserved": True,
        },
        "partialGateStatus": partial_status,
        "metrics": {
            "meanSavedProbability": mean_probability,
            "observedStrictBeatRate": observed_rate,
            "meanBrier": mean_brier,
            "meanCalibrationError": calibration_error,
            "baselineMeanBrier": baseline_mean_brier,
            "baselineMeanCalibrationError": baseline_calibration_error,
            "brierDeterioration": brier_deterioration,
            "calibrationErrorDeterioration": calibration_deterioration,
        },
        "checks": checks,
        "gatePass": bool(passed),
        "rawPredictiveDrawsRetained": False,
        "note": ("Only saved weekly Lock-In decisions with the exact same "
                 "saved eligible game set, verified final/outcome coverage, "
                 "independently verified contemporaneous provenance and "
                 "B02/B07 completion/grade revision are counted for real "
                 "evidence; partial evidence reports its partial status and "
                 "never permits activation; historical threshold proxies are "
                 "never counted."),
    }


def _annotate_weekly_candidate_identity(
        result, *, expected_candidate_identity=None, evidence_kind=None,
        base_dir=None, summary_validation=None):
    """Attach fresh weekly-to-game-level candidate identity binding."""
    if not isinstance(result, dict):
        return result
    binding = mci.evaluate_weekly_candidate_binding(
        result, expected_candidate_identity=expected_candidate_identity,
        evidence_kind=evidence_kind, base_dir=base_dir,
        summary_validation=summary_validation)
    result["candidateIdentityBinding"] = copy.deepcopy(binding)
    result["candidateIdentityEligibleForRelease"] = bool(
        binding.get("identityEligibleForRelease"))
    result["candidateIdentityStatus"] = binding.get("identityStatus")
    result["candidateIdentityMatched"] = binding.get("candidateIdentityMatched")
    result["candidateIdentityMismatchFields"] = list(
        binding.get("mismatchFields") or [])
    result["candidateIdentityBlockers"] = list(binding.get("blockers") or [])
    result["candidateIdentityFitRelation"] = binding.get("fitRelation")
    result["candidateIdentityPriorFrozenFit"] = bool(
        binding.get("priorFrozenFit"))
    result["releaseEligible"] = bool(
        binding.get("identityEligibleForRelease")
        and _is_real_evidence(result.get("evidenceKind") or evidence_kind)
        and result.get("fullEvidencePass") is True)
    if expected_candidate_identity is not None and not binding.get(
            "identityEligibleForRelease"):
        if _is_real_evidence(result.get("evidenceKind") or evidence_kind):
            # Weekly evidence resolved for a prior fit, alternate arm or
            # different scoring/version is ineligible for this release: never
            # let it report a real full evidence pass.
            result["fullEvidencePass"] = False
            result["verifiedProspectiveEvidence"] = False
            result["activationAllowed"] = False
            result["candidateIdentityReleaseBlocked"] = True
    return result


def evaluate_weekly_lock_in_events(
    events, *, evidence_kind="unspecified",
    max_brier_deterioration=None, max_calibration_deterioration=None,
    max_mean_brier=None, max_mean_calibration_error=None,
    require_verified_prospective=None, validation_mode="production",
    source_verifier=None, base_dir=None, expected_candidate_identity=None,
):
    """Grade saved weekly Lock-In strict-beat events (canonical C04 boundary).

    Canonical reference manifests (``weekly-lockin-evaluation-manifest-1``)
    are resolved read-only against an actual retained decision/evidence/
    snapshot/grade source store and an immutable candidate forecast export.
    Raw package event mappings/lists never authenticate real evidence: in real
    mode they are rejected explicitly with ``weekly_reference_manifest_required``.
    Older bare lists remain diagnostic arithmetic only in non-real modes and
    never report full evidence pass or activation.
    """
    from . import weekly_gate as wg
    if validation_mode not in ("production", "contract_fixture"):
        raise ValueError(f"unsupported validation_mode {validation_mode!r}")
    structural_mode = validation_mode == "contract_fixture"
    real_evidence = _is_real_evidence(evidence_kind)
    if real_evidence and not structural_mode:
        if require_verified_prospective is False:
            raise ValueError(
                "real evidence requires independently verified prospective "
                "saved weekly Lock-In events; verification cannot be disabled")
        criteria_early = mr.frozen_release_gate_criteria()
        frozen_early = criteria_early["secondaryTolerances"]
        if max_brier_deterioration is not None and float(
                max_brier_deterioration) != float(
                    frozen_early["maxLockInOddsBrierDeterioration"]):
            raise ValueError(
                "real weekly Lock-In gate requires frozen Brier deterioration "
                f"tolerance {frozen_early['maxLockInOddsBrierDeterioration']} "
                "(cannot weaken via caller params)")
        if max_calibration_deterioration is not None and float(
                max_calibration_deterioration) != float(
                    frozen_early[
                        "maxLockInOddsMeanCalibrationErrorDeterioration"]):
            raise ValueError(
                "real weekly Lock-In gate requires frozen calibration error "
                "tolerance "
                f"{frozen_early['maxLockInOddsMeanCalibrationErrorDeterioration']} "
                "(cannot weaken via caller params)")
        if isinstance(events, (list, tuple)):
            for index, event in enumerate(events):
                if not isinstance(event, dict):
                    continue
                proxy_flag = bool(
                    _extract_event_field(event, "historicalThresholdProxy",
                                         "proxy", "thresholdProxy",
                                         default=False))
                evidence_type = str(_extract_event_field(
                    event, "evidenceType", "evidenceTypeName",
                    default="")).casefold()
                if proxy_flag or evidence_type in (
                        "historical_threshold_proxy", "threshold_proxy",
                        "historical_threshold", "proxy") or                         _extract_event_field(event, "proxyOnly", default=False):
                    raise ValueError(
                        "historical threshold proxy cannot be counted as a "
                        f"saved Lock-In decision (event #{index})")
    is_reference_manifest = bool(
        isinstance(events, dict) and (
            events.get("manifestVersion") == wg.WEEKLY_REFERENCE_MANIFEST_VERSION
            or (events.get("manifestVersion") not in (None, "")
                and isinstance(events.get("events"), list)
                and "savedWeeklyLockInEvents" not in events)))
    if is_reference_manifest:
        effective_kind = ("contract_fixture"
                          if structural_mode and real_evidence else evidence_kind)
        weekly_result = wg.evaluate_reference_manifest(
            events, evidence_kind=effective_kind, base_dir=base_dir,
            validation_mode=validation_mode, source_verifier=source_verifier,
            max_brier_deterioration=max_brier_deterioration,
            max_calibration_deterioration=max_calibration_deterioration,
            require_verified_prospective=require_verified_prospective)
        return _annotate_weekly_candidate_identity(
            weekly_result,
            expected_candidate_identity=expected_candidate_identity,
            evidence_kind=effective_kind, base_dir=base_dir)
    inspected = ({"events": events} if isinstance(events, (list, tuple))
                 else {"events": [] if events is None else [events]})
    disposition = wg.inspect_evidence(
        inspected, requested_evidence_kind=evidence_kind,
        context="weekly Lock-In gate", validation_mode=validation_mode,
        source_verifier=source_verifier)
    conflict = wg.real_mode_conflict_reason(disposition)
    if real_evidence and not structural_mode and conflict is not None:
        wg.raise_real_conflict(disposition, context="weekly Lock-In gate")
    if structural_mode and real_evidence:
        evidence_kind = "contract_fixture"
        real_evidence = False
    disposition_summary = wg.disposition_summary(disposition)
    base_pending = {
        "evaluationVersion": A10B_PIPELINE_VERSION,
        "weeklyGateEvaluationVersion": wg.WEEKLY_EVALUATION_VERSION,
        "contractVersion": wg.WEEKLY_GATE_CONTRACT_VERSION,
        "evidenceKind": str(evidence_kind),
        "gatePolicyVersion": me.GATE_POLICY_VERSION,
        "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
        "diagnosticOnly": not real_evidence,
        "syntheticOnly": bool(disposition_summary.get("syntheticOnly")),
        "fixtureOnly": bool(disposition_summary.get("fixtureOnly")),
        "contractFixtureOnly": bool(
            disposition_summary.get("contractFixtureOnly")),
        "structuralValidationOnly": bool(
            disposition_summary.get("structuralValidationOnly")),
        "evidenceDisposition": copy.deepcopy(disposition_summary),
        "blockerCodes": list(disposition_summary.get("blockerCodes") or []),
        "markers": list(disposition_summary.get("markers") or []),
        "authoritativeEligible": False,
        "realEvidenceBound": False,
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "verificationRequired": bool(
            real_evidence if require_verified_prospective is None
            else require_verified_prospective),
        "partial": True,
        "fullEvidencePass": False,
        "verifiedProspectiveEvidence": False,
        "passed": None,
        "evaluated": False,
        "pending": True,
        "rawPredictiveDrawsRetained": False,
        "independenceDefault": True,
        "strictRule": "actualWeeklyBest > scoreToBeat (ties do not beat)",
        "savedProbabilitySource": "saved_decision_odds",
    }
    if real_evidence and (isinstance(events, (list, tuple))
                          or isinstance(events, dict)):
        provided = events if isinstance(events, (list, tuple)) else [events]
        rejected = []
        for index, event in enumerate(provided):
            decision_id = (str(event.get("decisionId"))
                           if isinstance(event, dict)
                           and event.get("decisionId") is not None else None)
            rejected.append({
                "index": index,
                "decisionId": decision_id,
                "reason": "raw_package_event_mapping_not_accepted_as_verified_evidence",
                "canonicalReferenceResolverRequired": True,
            })
        raw_result = {
            **base_pending,
            "status": "pending_unverifiable_saved_weekly_lock_in_events",
            "reason": (
                "raw package weekly Lock-In event mappings are not proof of "
                "independently verified decisions/forecasts/grades; supply a "
                f"versioned {wg.WEEKLY_REFERENCE_MANIFEST_VERSION} reference "
                "manifest bound to a frozen read-only source store and an "
                "immutable candidate forecast export"),
            "realEvidenceBlocker": "weekly_reference_manifest_required",
            "eventsProvided": len(provided),
            "usableSavedEvents": 0,
            "verifiedProspectiveEvents": 0,
            "rejected": rejected,
            "pendingReasons": [],
            "partialGateStatus": {
                "partial": True,
                "status": "rejected_raw_unverified_events",
                "usableEvents": 0,
                "verifiedProspectiveEvents": 0,
                "rejectedEvents": len(rejected),
                "pendingEvents": 0,
                "fullRequiredEvidencePass": False,
                "activationAllowedWhilePartial": False,
            },
        }
        return _annotate_weekly_candidate_identity(
            raw_result,
            expected_candidate_identity=expected_candidate_identity,
            evidence_kind=evidence_kind, base_dir=base_dir)
    result = _evaluate_weekly_lock_in_events_legacy(
        events, evidence_kind=evidence_kind,
        max_brier_deterioration=max_brier_deterioration,
        max_calibration_deterioration=max_calibration_deterioration,
        max_mean_brier=max_mean_brier,
        max_mean_calibration_error=max_mean_calibration_error,
        require_verified_prospective=require_verified_prospective)
    result.update({
        "weeklyGateEvaluationVersion": wg.WEEKLY_EVALUATION_VERSION,
        "contractVersion": wg.WEEKLY_GATE_CONTRACT_VERSION,
        "syntheticOnly": bool(disposition_summary.get("syntheticOnly")),
        "fixtureOnly": bool(disposition_summary.get("fixtureOnly")),
        "contractFixtureOnly": bool(
            disposition_summary.get("contractFixtureOnly")),
        "structuralValidationOnly": bool(
            disposition_summary.get("structuralValidationOnly")),
        "evidenceDisposition": copy.deepcopy(disposition_summary),
        "blockerCodes": list(disposition_summary.get("blockerCodes") or []),
        "markers": list(disposition_summary.get("markers") or []),
        "authoritativeEligible": False,
        "realEvidenceBound": False,
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "verificationMode": validation_mode,
        "fullEvidencePass": False,
        "verifiedProspectiveEvidence": False,
    })
    if real_evidence:
        # The legacy raw-event path can never provide real verified evidence.
        result["partial"] = True
        result["passed"] = False
        result["status"] = "pending_unverifiable_saved_weekly_lock_in_events"
        result["realEvidenceBlocker"] = "weekly_reference_manifest_required"
    return _annotate_weekly_candidate_identity(
        result, expected_candidate_identity=expected_candidate_identity,
        evidence_kind=evidence_kind, base_dir=base_dir)


# ---------------------------------------------------------------------------
# Corrected block evaluation (exact same-case comparisons + checks)
def _component_prediction_from_case(case, component_id, cohort):
    component = case["components"].get(component_id) or {}
    if not component.get("available") or component.get("scoreDraws") is None:
        return None
    scoring_version = case.get("scoringVersion") or component.get(
        "outputScoringVersion") or cohort.get("scoringVersion")
    prediction = {
        "outputKind": component.get("outputKind") or "score_only",
        "status": component.get("status") or "usable",
        "scoringVersion": scoring_version,
        "scoreDraws": np.asarray(component["scoreDraws"], dtype=float),
        "seed": component.get("seed"),
        "trainingCutoff": component.get("trainingCutoff"),
    }
    if component.get("boxFields") is not None:
        prediction["boxScoreDraws"] = {
            field: np.asarray(values)
            for field, values in component["boxFields"].items()
        }
    if component.get("minutesDraws") is not None:
        prediction["minutesDraws"] = np.asarray(
            component["minutesDraws"], dtype=float)
    if component.get("reason") is not None:
        prediction["reason"] = component["reason"]
    return prediction


def _aligned_comparison_cases(cases, component_ids, baseline_id,
                              best_single_id, weights, fallback_policy):
    aligned = []
    for case in cases:
        if not case.get("playedEligible"):
            continue
        if case.get("officialZeroOverride"):
            aligned.append(case)
            continue
        ok = True
        for cid in component_ids:
            component = case["components"].get(cid) or {}
            if (not component.get("available")
                    or component.get("status") != "usable"
                    or component.get("explicitFallback")):
                ok = False
                break
        if not ok:
            continue
        base_component = case["components"].get(baseline_id) or {}
        if (not base_component.get("available")
                or base_component.get("status") != "usable"
                or base_component.get("explicitFallback")):
            continue
        if best_single_id:
            best_component = case["components"].get(best_single_id) or {}
            if (not best_component.get("available")
                    or best_component.get("status") != "usable"
                    or best_component.get("explicitFallback")):
                continue
        aligned.append(case)
    return aligned


def _case_metrics_for_weights(case, weights, *, thresholds, fallback_policy,
                              baseline_id):
    decision = me.case_decision(
        case, weights, fallback_policy=fallback_policy,
        baseline_component_id=baseline_id)
    if not decision.get("available"):
        return None
    evaluation = me.mixture_case_metrics(
        case, decision.get("effectiveWeights", {}), thresholds=thresholds)
    if not evaluation.get("scored"):
        return None
    return evaluation["metrics"]


def evaluate_block_a10b(
    cases, weights, *, component_ids=None,
    baseline_component_id=me.DEFAULT_BASELINE_COMPONENT,
    thresholds=me.DEVELOPMENT_THRESHOLDS, fallback_policy="renormalize",
    cohort_kind="common_matched", bootstrap_replicates=me.BOOTSTRAP_REPLICATES,
    bootstrap_seed=me.BOOTSTRAP_SEED, min_distinct_outcomes=0, min_weeks=0,
    subgroup_min_outcomes=50, subgroup_min_weeks=4,
    best_single_fit_component=None, block_name="evaluation",
    gate_tolerances=None, recent_reference_component_id=None,
    weekly_lock_in_result=None, evidence_kind="unspecified",
    validation_mode="production", source_verifier=None,
):
    """Evaluate a block with exact same-case learned/equal/best/baseline.

    The existing ``ml_ensemble.evaluate_block`` result is retained for
    fallback/cohort accounting; comparisons, gate checks and subgroup
    reporting are recomputed on the exact same aligned case set where the
    learned mixture, equal mixture, best earlier-selected single component and
    released baseline are all usable/scorable.  Fallback and all-eligible
    accounting remain reported separately.
    """
    weights = me._as_weights_dict(weights)
    component_ids = list(component_ids or sorted(weights))
    if set(component_ids) != set(weights):
        raise ValueError("weights keys must match component_ids")
    if baseline_component_id not in component_ids:
        raise ValueError(
            f"baseline component {baseline_component_id!r} must be configured")
    if best_single_fit_component is not None and \
            best_single_fit_component not in component_ids:
        raise ValueError("best_single_fit_component must be one of component_ids")
    if validation_mode not in mek.VALIDATION_MODES:
        raise ValueError(f"unsupported validation_mode {validation_mode!r}")
    structural_mode = (
        validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE)
    block_disposition = mek.inspect_evidence(
        {"cases": cases}, requested_evidence_kind=evidence_kind,
        context=f"A10b evaluate_block {block_name}", root_label="blockInput",
        validation_mode=validation_mode, source_verifier=source_verifier)
    real_eval = me._is_real_evidence_kind(evidence_kind)
    if real_eval:
        criteria = me.validate_real_gate_parameters(
            evidence_kind=evidence_kind,
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed,
            grids={"evaluation": thresholds}, thresholds=thresholds,
            subgroup_min_outcomes=subgroup_min_outcomes,
            subgroup_min_weeks=subgroup_min_weeks,
            gate_tolerances=gate_tolerances,
            context=f"A10b evaluate_block {block_name}")
        tolerances = copy.deepcopy(criteria["secondaryTolerances"])
        if not structural_mode:
            conflict_reason = mek.real_mode_conflict_reason(block_disposition)
            if conflict_reason is not None:
                from . import ml_ensemble_evidence as _mee
                raise _mee.EnsembleEvidenceError(
                    "synthetic_real_evidence_conflict",
                    f"A10b block {block_name}: {conflict_reason}",
                    markers=block_disposition["markers"][:8])
    else:
        criteria = copy.deepcopy(me.PREDECLARED_GATE)
        tolerances = {**criteria["secondaryTolerances"],
                      **(gate_tolerances or {})}
    if structural_mode and real_eval:
        # Structural fixture validation never reports real gate authority.
        evidence_kind = str(block_disposition["evidenceKind"])
        real_eval = False
    base = me.evaluate_block(
        cases, weights, component_ids=component_ids,
        baseline_component_id=baseline_component_id,
        thresholds=thresholds, fallback_policy=fallback_policy,
        cohort_kind=cohort_kind, bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed, min_distinct_outcomes=min_distinct_outcomes,
        min_weeks=min_weeks, subgroup_min_outcomes=subgroup_min_outcomes,
        subgroup_min_weeks=subgroup_min_weeks,
        best_single_fit_component=best_single_fit_component,
        block_name=block_name, gate_tolerances=gate_tolerances,
        evidence_kind=evidence_kind)
    equal_map = {cid: 1.0 / len(component_ids) for cid in component_ids}
    selected = me._cohort_filter(cases, cohort_kind, weights)
    aligned_cases = _aligned_comparison_cases(
        selected, component_ids, baseline_component_id,
        best_single_fit_component, weights, fallback_policy)
    learned_records = []
    equal_records = []
    best_records = []
    baseline_records = []
    recent_records = []
    paired_cases = []
    for case in aligned_cases:
        learned_metrics = _case_metrics_for_weights(
            case, weights, thresholds=thresholds,
            fallback_policy=fallback_policy,
            baseline_id=baseline_component_id)
        equal_metrics = _case_metrics_for_weights(
            case, equal_map, thresholds=thresholds,
            fallback_policy=fallback_policy,
            baseline_id=baseline_component_id)
        if case.get("officialZeroOverride"):
            baseline_metrics = _case_metrics_for_weights(
                case, {baseline_component_id: 1.0}, thresholds=thresholds,
                fallback_policy=fallback_policy,
                baseline_id=baseline_component_id)
            best_metrics = (baseline_metrics
                            if best_single_fit_component == baseline_component_id
                            else learned_metrics)
        else:
            baseline_metrics = me._component_case_metrics(
                case, baseline_component_id, thresholds)
            best_metrics = (me._component_case_metrics(
                case, best_single_fit_component, thresholds)
                if best_single_fit_component else None)
        if learned_metrics is None or equal_metrics is None or \
                baseline_metrics is None:
            continue
        if best_single_fit_component is not None and best_metrics is None:
            continue
        learned_records.append(me._record_from_case(case, learned_metrics))
        equal_records.append(me._record_from_case(case, equal_metrics))
        baseline_records.append(me._record_from_case(case, baseline_metrics))
        if best_metrics is not None:
            best_records.append(me._record_from_case(case, best_metrics))
        if recent_reference_component_id:
            recent_metrics = me._component_case_metrics(
                case, recent_reference_component_id, thresholds)
            if recent_metrics is not None:
                recent_records.append(me._record_from_case(case, recent_metrics))
        paired_cases.append(case)
    learned_summary = me._records_summary(learned_records)
    equal_summary = me._records_summary(equal_records)
    best_summary = me._records_summary(best_records) if best_records else me._records_summary([])
    baseline_summary = me._records_summary(baseline_records)
    recent_summary = (me._records_summary(recent_records)
                      if recent_reference_component_id else None)
    learned_metrics = learned_summary.get("metrics") or {}
    baseline_metrics = baseline_summary.get("metrics") or {}
    equal_metrics = equal_summary.get("metrics") or {}
    best_metrics_summary = best_summary.get("metrics") or {}
    # Component summaries on the same aligned cases.
    component_summaries = {}
    for cid in component_ids:
        comp_records = []
        for case in paired_cases:
            metrics = me._component_case_metrics(case, cid, thresholds)
            if metrics is not None:
                comp_records.append(me._record_from_case(case, metrics))
        comp_summary = me._records_summary(comp_records)
        component_summaries[cid] = {
            "cases": comp_summary["cases"],
            "distinctOutcomes": comp_summary["distinctOutcomes"],
            "metrics": comp_summary["metrics"],
            "componentMetrics": comp_summary.get("componentMetrics"),
            "lockInOdds": me._lock_in_summary(comp_records, thresholds)
            if comp_records else None,
        }
    paired_crps_diff, _ = me._metric_diff(
        learned_records, baseline_records, "crps")
    crps_improvement_relative = (
        float(-paired_crps_diff) / float(baseline_metrics["crps"])
        if paired_crps_diff is not None and baseline_metrics.get("crps")
        else None)
    brier_diff = None
    if (learned_metrics.get("strictBeatBrier") is not None
            and baseline_metrics.get("strictBeatBrier") is not None):
        brier_diff = (float(learned_metrics["strictBeatBrier"])
                      - float(baseline_metrics["strictBeatBrier"]))
    coverage_errors = {}
    for interval, nominal in (("50", 0.50), ("80", 0.80)):
        ens_cov = learned_metrics.get(f"coverage{interval}")
        base_cov = baseline_metrics.get(f"coverage{interval}")
        ens_error = me._coverage_error(ens_cov, nominal)
        base_error = me._coverage_error(base_cov, nominal)
        coverage_errors[interval] = {
            "nominal": nominal,
            "ensembleCoverage": ens_cov,
            "baselineCoverage": base_cov,
            "ensembleAbsError": ens_error,
            "baselineAbsError": base_error,
            "errorDeterioration": (float(ens_error) - float(base_error)
                                   if ens_error is not None
                                   and base_error is not None else None),
            "widthEnsemble": learned_metrics.get(f"width{interval}"),
            "widthBaseline": baseline_metrics.get(f"width{interval}"),
        }
    per_threshold_diff = {}
    ens_thresholds = learned_summary.get("strictBeatBrierByThreshold") or {}
    base_thresholds = baseline_summary.get("strictBeatBrierByThreshold") or {}
    for threshold in sorted(set(ens_thresholds) & set(base_thresholds)):
        per_threshold_diff[str(threshold)] = (
            float(ens_thresholds[threshold]) - float(base_thresholds[threshold]))
    ensemble_pinball = float(np.mean([
        learned_metrics.get(key) for key in (
            "pinballLower10", "pinballUpper90", "pinballMedian")
        if learned_metrics.get(key) is not None])) if learned_metrics else None
    baseline_pinball = float(np.mean([
        baseline_metrics.get(key) for key in (
            "pinballLower10", "pinballUpper90", "pinballMedian")
        if baseline_metrics.get(key) is not None])) if baseline_metrics else None
    pinball_rel_deterioration = (
        float(ensemble_pinball - baseline_pinball) / float(baseline_pinball)
        if ensemble_pinball is not None and baseline_pinball else None)
    median_mae_deterioration = (
        float(learned_metrics["medianMae"] - baseline_metrics["medianMae"])
        if learned_metrics.get("medianMae") is not None
        and baseline_metrics.get("medianMae") is not None else None)
    learned_lock_in = (me._lock_in_summary(learned_records, thresholds)
                       if learned_records else None)
    baseline_lock_in = (me._lock_in_summary(baseline_records, thresholds)
                        if baseline_records else None)
    lock_in_brier_deterioration = None
    lock_in_calibration_deterioration = None
    if learned_lock_in and baseline_lock_in:
        e_b = learned_lock_in.get("meanStrictBeatBrier")
        b_b = baseline_lock_in.get("meanStrictBeatBrier")
        if e_b is not None and b_b is not None:
            lock_in_brier_deterioration = float(e_b) - float(b_b)
        e_c = learned_lock_in.get("meanCalibrationError")
        b_c = baseline_lock_in.get("meanCalibrationError")
        if e_c is not None and b_c is not None:
            lock_in_calibration_deterioration = float(e_c) - float(b_c)
    # Paired week-block bootstrap on exact aligned cases.
    learned_by_id = {record["caseId"]: record for record in learned_records}
    baseline_by_id = {record["caseId"]: record for record in baseline_records}
    case_diffs = []
    for case in paired_cases:
        ens = learned_by_id[case["caseId"]]
        base_record = baseline_by_id[case["caseId"]]
        diffs = {}
        for key in ("crps", "strictBeatBrier", "medianMae", "pinballLower10",
                    "pinballUpper90", "pinballMedian", "coverage50", "width50",
                    "coverage80", "width80"):
            left = ens["metrics"].get(key)
            right = base_record["metrics"].get(key)
            if left is not None and right is not None:
                diffs[key] = float(left) - float(right)
        case_diffs.append({
            "caseId": case["caseId"], "date": case["targetDate"],
            "weekBlock": case["weekBlock"], "weight": float(case["caseWeight"]),
            "diffs": diffs,
        })
    bootstrap = mr.paired_block_bootstrap(
        case_diffs, replicates=int(bootstrap_replicates),
        seed=int(bootstrap_seed))
    week_boot = bootstrap.get("weekBlockBootstrap", {"blocks": 0, "metrics": {}})
    boot_crps = week_boot.get("metrics", {}).get("crps", {})
    bootstrap_crps_upper = boot_crps.get("ciUpper95")
    distinct_outcomes = len({case["outcomeId"] for case in paired_cases})
    weeks = len({case["weekBlock"] for case in paired_cases})
    checks = {
        "minDistinctOutcomes": {
            "pass": distinct_outcomes >= int(min_distinct_outcomes),
            "observed": distinct_outcomes, "required": int(min_distinct_outcomes)},
        "minWeeks": {
            "pass": weeks >= int(min_weeks),
            "observed": weeks, "required": int(min_weeks)},
        "crpsImprovementAtLeast1pct": {
            "pass": (crps_improvement_relative is not None
                     and crps_improvement_relative
                     >= float(criteria["minCrpsImprovementRelative"])),
            "observedRelativeImprovement": crps_improvement_relative,
            "requiredRelativeImprovement": criteria[
                "minCrpsImprovementRelative"]},
        "strictBrierDeteriorationAtMost0.001": {
            "pass": (brier_diff is not None and brier_diff
                     <= float(criteria["maxMeanStrictBrierDeterioration"])),
            "observedDeterioration": brier_diff,
            "maxDeterioration": criteria["maxMeanStrictBrierDeterioration"]},
        "coverage50ErrorDeteriorationAtMost0.02": {
            "pass": (coverage_errors["50"]["errorDeterioration"] is not None
                     and coverage_errors["50"]["errorDeterioration"]
                     <= float(criteria["maxCoverageErrorWorseThanBaseline"])),
            "observedDeterioration": coverage_errors["50"]["errorDeterioration"],
            "maxDeterioration": criteria["maxCoverageErrorWorseThanBaseline"]},
        "coverage80ErrorDeteriorationAtMost0.02": {
            "pass": (coverage_errors["80"]["errorDeterioration"] is not None
                     and coverage_errors["80"]["errorDeterioration"]
                     <= float(criteria["maxCoverageErrorWorseThanBaseline"])),
            "observedDeterioration": coverage_errors["80"]["errorDeterioration"],
            "maxDeterioration": criteria["maxCoverageErrorWorseThanBaseline"]},
        "bootstrapWeekBlockCrpsUpper95BelowZero": {
            "pass": (bootstrap_crps_upper is not None
                     and float(bootstrap_crps_upper) < float(
                         criteria["bootstrapCrpsCiUpperMaxExclusive"])),
            "observedUpper95": bootstrap_crps_upper,
            "required": "< 0",
            "blocks": week_boot.get("blocks", 0),
            "replicates": int(week_boot.get("replicates", int(bootstrap_replicates)))},
    }
    primary_pass = all(check["pass"] for check in checks.values())
    subgroups = me._subgroup_report(
        paired_cases, learned_records, baseline_records, [],
        thresholds=thresholds, min_outcomes=subgroup_min_outcomes,
        min_weeks=subgroup_min_weeks)
    worst_claim = subgroups.get("worstClaimEligibleSubgroup")
    worst_subgroup_check = {
        "pass": (worst_claim is None
                 or (worst_claim.get("crpsDifference") is not None
                     and float(worst_claim["crpsDifference"]) <= 0.0)),
        "observedWorstClaimEligibleCrpsDifference": (
            worst_claim.get("crpsDifference") if worst_claim else None),
        "maxDeterioration": 0.0,
        "worstClaimEligibleSubgroup": copy.deepcopy(worst_claim),
        "note": ("claim-eligible subgroups require >=%d outcomes over >=%d "
                 "weeks; smaller subgroups are descriptive only; worst "
                 "claim-eligible subgroup CRPS must not deteriorate"
                 % (int(subgroup_min_outcomes), int(subgroup_min_weeks))),
    }
    secondary_checks = {
        "medianMaeDeteriorationAtMostTolerance": {
            "pass": (median_mae_deterioration is not None
                     and median_mae_deterioration
                     <= float(tolerances["maxMedianMaeDeterioration"])),
            "observedDeterioration": median_mae_deterioration,
            "maxDeterioration": tolerances["maxMedianMaeDeterioration"]},
        "pinballRelativeDeteriorationAtMostTolerance": {
            "pass": (pinball_rel_deterioration is not None
                     and pinball_rel_deterioration
                     <= float(tolerances["maxPinballRelativeDeterioration"])),
            "observedRelativeDeterioration": pinball_rel_deterioration,
            "maxRelativeDeterioration": tolerances[
                "maxPinballRelativeDeterioration"]},
        "perThresholdStrictBrierDeterioration": {
            "pass": (bool(per_threshold_diff)
                     and max(per_threshold_diff.values())
                     <= float(tolerances[
                         "maxPerThresholdStrictBrierDeterioration"])),
            "observedMaxDeterioration": (
                max(per_threshold_diff.values()) if per_threshold_diff else None),
            "maxDeterioration": tolerances[
                "maxPerThresholdStrictBrierDeterioration"],
            "byThreshold": per_threshold_diff},
        "lockInOddsBrierDeterioration": {
            "pass": (lock_in_brier_deterioration is not None
                     and lock_in_brier_deterioration
                     <= float(tolerances.get(
                         "maxLockInOddsBrierDeterioration", 0.001))),
            "observedDeterioration": lock_in_brier_deterioration,
            "maxDeterioration": tolerances.get(
                "maxLockInOddsBrierDeterioration", 0.001)},
        "lockInOddsMeanCalibrationErrorDeterioration": {
            "pass": (lock_in_calibration_deterioration is not None
                     and lock_in_calibration_deterioration
                     <= float(tolerances.get(
                         "maxLockInOddsMeanCalibrationErrorDeterioration", 0.01))),
            "observedDeterioration": lock_in_calibration_deterioration,
            "maxDeterioration": tolerances.get(
                "maxLockInOddsMeanCalibrationErrorDeterioration", 0.01)},
        "worstClaimEligibleSubgroupNonDeterioration": worst_subgroup_check,
    }
    weekly_checks = {}
    if weekly_lock_in_result is not None and \
            weekly_lock_in_result.get("evaluated"):
        weekly_checks = {
            f"weeklyLockIn:{key}": copy.deepcopy(value)
            for key, value in (weekly_lock_in_result.get("checks") or {}).items()
        }
    secondary_pass = all(check["pass"] for check in secondary_checks.values())
    launch_pass = primary_pass and secondary_pass
    best_single_selected = (
        component_summaries.get(best_single_fit_component)
        if best_single_fit_component else None)
    best_single_crps_deterioration = None
    if best_single_selected and best_single_selected.get("metrics") and \
            baseline_metrics.get("crps") is not None:
        best_single_crps_deterioration = (
            float(best_single_selected["metrics"]["crps"])
            - float(baseline_metrics["crps"]))
    equal_crps_diff_vs_baseline = None
    if equal_metrics.get("crps") is not None and \
            baseline_metrics.get("crps") is not None:
        equal_crps_diff_vs_baseline = (
            float(equal_metrics["crps"]) - float(baseline_metrics["crps"]))
    best_obs_crps = {
        cid: entry["metrics"]["crps"]
        for cid, entry in component_summaries.items()
        if entry.get("metrics") and entry["metrics"].get("crps") is not None}
    best_observed = (min(best_obs_crps, key=lambda cid: (best_obs_crps[cid], cid))
                     if best_obs_crps else None)
    # Preserve base accounting but replace comparisons/gates with exact
    # same-case results.
    result = dict(base)
    result["ensemble"] = {
        **dict(base.get("ensemble") or {}),
        "summary": learned_summary,
        "lockInOdds": learned_lock_in,
        "baseCohortSummary": (base.get("ensemble") or {}).get("summary"),
        "baseCohortLockInOdds": (base.get("ensemble") or {}).get("lockInOdds"),
    }
    result["baseline"] = {
        "componentId": baseline_component_id,
        "summary": baseline_summary,
        "lockInOdds": baseline_lock_in,
        "baseCohortSummary": (base.get("baseline") or {}).get("summary"),
    }
    result["equalWeights"] = {"summary": equal_summary}
    result["bestSingleFitSelected"] = {
        "componentId": best_single_fit_component,
        "selection": "selected on earlier folds 1-4 common usable training CRPS",
        "summary": best_summary,
    }
    result["recentScoreOrSimpleReference"] = {
        "componentId": recent_reference_component_id,
        "status": ("reported_separately" if recent_reference_component_id
                   else "not_supplied"),
        "summary": recent_summary,
        "note": ("simple/recent-score reference is reported separately and "
                 "never substituted for the released baseline or fitted into "
                 "the ensemble weights"),
    }
    result["components"] = component_summaries
    result["cohort"] = {
        **dict(base.get("cohort") or {}),
        "selectedCohortCases": len(selected),
        "alignedComparisonCases": len(paired_cases),
        "pairedScoredCases": len(paired_cases),
        "pairedDistinctOutcomes": distinct_outcomes,
        "pairedDistinctWeeks": weeks,
        "pairedOutcomeIds": sorted({case["outcomeId"] for case in paired_cases})[:200],
        "pairedOutcomeIdsTruncated": len(
            {case["outcomeId"] for case in paired_cases}) > 200,
        "weeks": sorted({case["weekBlock"] for case in paired_cases}),
        "baseCohortPairedScoredCases": (base.get("cohort") or {}).get(
            "pairedScoredCases"),
    }
    result["comparisons"] = {
        "bestSingleObservedComponent": best_observed,
        "bestSingleObservedSelection": (
            "lowest observed aligned-cohort CRPS comparator (in-sample "
            "descriptive; not used for activation gate)"),
        "bestSingleSelectedOnFitComponent": best_single_fit_component,
        "bestSingleSelectedOnFit": best_single_selected,
        "bestSingleSelectedOnFitCrpsDeteriorationVsBaseline":
            best_single_crps_deterioration,
        "bestSingleSelectedOnFitSummary": best_summary,
        "learnedVsBestObservedCrpsDifference": (
            float(learned_metrics["crps"]) - float(best_obs_crps[best_observed])
            if best_observed and learned_metrics.get("crps") is not None else None),
        "learnedVsBestSingleFitCrpsDifference": (
            float(learned_metrics["crps"])
            - float((best_single_selected or {}).get("metrics", {}).get("crps"))
            if best_single_selected
            and (best_single_selected.get("metrics") or {}).get("crps") is not None
            and learned_metrics.get("crps") is not None else None),
        "learnedVsEqualCrpsDifference": (
            float(learned_metrics["crps"]) - float(equal_metrics["crps"])
            if learned_metrics.get("crps") is not None
            and equal_metrics.get("crps") is not None else None),
        "equalVsBaselineCrpsDifference": equal_crps_diff_vs_baseline,
        "crpsDifferenceEnsembleMinusBaseline": paired_crps_diff,
        "crpsImprovementRelative": crps_improvement_relative,
        "strictBeatBrierDeterioration": brier_diff,
        "medianMaeDeterioration": median_mae_deterioration,
        "pinballRelativeDeterioration": pinball_rel_deterioration,
        "coverage": coverage_errors,
        "perThresholdStrictBrierDeterioration": per_threshold_diff,
        "lockInOddsBrierDeterioration": lock_in_brier_deterioration,
        "lockInOddsMeanCalibrationErrorDeterioration":
            lock_in_calibration_deterioration,
        "recentScoreOrSimpleReference": result["recentScoreOrSimpleReference"],
        "alignedComparisonCases": len(paired_cases),
        "exactSameCaseComparison": True,
    }
    result["bootstrap"] = bootstrap
    result["bootstrapWeekBlockCrps"] = boot_crps
    result["subgroups"] = subgroups
    result["checks"] = checks
    result["secondaryChecks"] = secondary_checks
    result["weeklyLockInChecks"] = copy.deepcopy(weekly_checks)
    result["primaryGatePass"] = bool(primary_pass)
    result["secondaryGatePass"] = bool(secondary_pass)
    result["launchGatePass"] = bool(launch_pass)
    result["gatePass"] = bool(launch_pass)
    result["alignedComparison"] = {
        "exactSameCaseComparison": True,
        "cases": len(paired_cases),
        "distinctOutcomes": distinct_outcomes,
        "distinctWeeks": weeks,
        "caseIdsSha256": _sha256_json(sorted(case["caseId"] for case in paired_cases)),
        "learned": learned_summary,
        "equalWeights": equal_summary,
        "bestSingleSelectedOnFit": best_summary,
        "baseline": baseline_summary,
        "recentScoreOrSimpleReference": recent_summary,
        "pairedCrpsDifference": paired_crps_diff,
        "crpsImprovementRelative": crps_improvement_relative,
        "bootstrapWeekBlockCrps": boot_crps,
        "thresholds": list(thresholds),
    }
    result["blockRequirements"] = {
        "minDistinctOutcomes": int(min_distinct_outcomes),
        "minWeeks": int(min_weeks),
    }
    result["gatePolicyVersion"] = me.GATE_POLICY_VERSION
    result["gateCriteriaSha256"] = me.FROZEN_GATE_CRITERIA_SHA256
    result["evidenceKind"] = str(evidence_kind)
    result["diagnosticMode"] = not real_eval
    return result


# ---------------------------------------------------------------------------
# Activation candidate orchestration
def evaluate_candidate_a10b(
    development_cases, confirmation_cases, weights, *,
    component_ids=None, baseline_component_id=me.DEFAULT_BASELINE_COMPONENT,
    thresholds=me.DEVELOPMENT_THRESHOLDS, block_thresholds=None,
    fallback_policy="renormalize", evidence_kind="unspecified",
    untouched_holdout_cases=None, best_single_fit_component=None,
    bootstrap_replicates=me.BOOTSTRAP_REPLICATES,
    bootstrap_seed=me.BOOTSTRAP_SEED,
    threshold_provenance_by_block=None,
    recent_reference_component_id=None,
    weekly_lock_in_result=None,
    confirmation_evidence_status=None,
    holdout_evidence_status=None,
    split_manifest=None,
    diagnostic_options=None,
    validation_mode="production", source_verifier=None,
    expected_candidate_identity=None,
):
    weights = me._as_weights_dict(weights)
    component_ids = list(component_ids or sorted(weights))
    if set(component_ids) != set(weights):
        raise ValueError("weights keys must match component_ids")
    if validation_mode not in mek.VALIDATION_MODES:
        raise ValueError(f"unsupported validation_mode {validation_mode!r}")
    structural_mode = (
        validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE)
    evidence_is_real = _is_real_evidence(evidence_kind)
    if evidence_is_real and diagnostic_options:
        raise ValueError(
            "diagnostic parameters cannot be used for real evidence; frozen "
            "predeclaration parameters are required")
    grids = me._normalize_block_thresholds(thresholds, block_thresholds)
    me.validate_real_gate_parameters(
        evidence_kind=evidence_kind,
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed,
        grids=grids, thresholds=thresholds,
        subgroup_min_outcomes=me.PREDECLARED_GATE["subgroupMinDistinctOutcomes"],
        subgroup_min_weeks=me.PREDECLARED_GATE["subgroupMinWeeks"],
        diagnostic_options=diagnostic_options,
        context="A10b activation gate")
    gate_disposition_inputs = {
        "developmentCases": development_cases or [],
        "confirmationCases": confirmation_cases or [],
        "untouchedHoldoutCases": untouched_holdout_cases or [],
        # Weekly Lock-In summaries carry their own C04 canonical binding and
        # diagnostic/synthetic disposition.  A diagnostic weekly result never
        # satisfies a real candidate (handled below as partial/pending), so it
        # is validated by weekly_gate rather than treated as fixture-stub gate
        # input marker conflict here.
        "splitManifest": split_manifest or {},
    }
    gate_disposition = mek.inspect_evidence(
        gate_disposition_inputs, requested_evidence_kind=evidence_kind,
        context="A10b activation gate", root_label="gateInput",
        validation_mode=validation_mode, source_verifier=source_verifier)
    if evidence_is_real and not structural_mode:
        conflict_reason = mek.real_mode_conflict_reason(gate_disposition)
        if conflict_reason is not None:
            from . import ml_ensemble_evidence as _mee
            raise _mee.EnsembleEvidenceError(
                "synthetic_real_evidence_conflict",
                f"A10b activation gate: {conflict_reason}",
                markers=gate_disposition["markers"][:8])
    if structural_mode and evidence_is_real:
        evidence_is_real = False
        evidence_kind = gate_disposition["evidenceKind"]
    if not evidence_is_real and gate_disposition["fixtureOnly"]:
        evidence_kind = gate_disposition["evidenceKind"]
    criteria = (me.frozen_gate_criteria() if evidence_is_real
                else copy.deepcopy(me.PREDECLARED_GATE))
    diagnostic_minima = {}
    if isinstance(diagnostic_options, dict):
        for block_name, pair in (diagnostic_options.get("minima") or {}).items():
            diagnostic_minima[block_name] = (int(pair[0]), int(pair[1]))
    dev_cases = list(development_cases or [])
    conf_cases = list(confirmation_cases or [])
    hold_cases = list(untouched_holdout_cases or [])
    if evidence_is_real:
        if split_manifest is None:
            raise ValueError(
                "A10b real activation gate requires a validated corrected "
                "split/predeclaration manifest (pit-ml-split-manifest-3 / "
                "pit-ml-predeclaration-3)")
        split_manifest_validation = me.validate_split_predeclaration_binding(
            split_manifest, require_membership=True,
            context="A10b activation gate")
        if (gate_disposition["realModeRequested"] and not structural_mode
                and not gate_disposition["authoritativeEligible"]):
            codes = list(gate_disposition.get("blockerCodes") or [
                mek.UNVERIFIED_SOURCE_IDENTITY_CODE])
            from . import ml_ensemble_evidence as _mee
            raise _mee.EnsembleEvidenceError(
                codes[0],
                "A10b real activation gate requires independently verified "
                "frozen source identity and compatible source/manifest "
                f"provenance (blockers={codes})",
                disposition=mek.disposition_summary(gate_disposition))
    else:
        split_manifest_validation = None
        if split_manifest is not None:
            split_manifest_validation = me.validate_split_predeclaration_binding(
                split_manifest,
                require_membership=bool(
                    split_manifest.get("membershipDeclaration") is not None),
                context="A10b diagnostic activation gate")
    block_inputs = [("development", dev_cases), ("confirmation", conf_cases)]
    if untouched_holdout_cases is not None or hold_cases:
        block_inputs.append(("untouchedHoldout", hold_cases))
    membership_summaries = {}
    global_case_ids = set()
    global_outcome_ids = set()
    for block_name, cases in block_inputs:
        summary = me.validate_block_membership(
            block_name, cases, split_manifest=split_manifest,
            require_split_manifest_membership=evidence_is_real,
            context="A10b activation gate")
        membership_summaries[block_name] = summary
        overlap_cases = global_case_ids & set(summary["caseIds"])
        if overlap_cases:
            raise ValueError(
                f"A10b activation gate: duplicate caseId across blocks: "
                f"{sorted(overlap_cases)[:3]}")
        global_case_ids.update(summary["caseIds"])
        overlap_outcomes = global_outcome_ids & set(summary["outcomeIds"])
        if overlap_outcomes:
            raise ValueError(
                "A10b activation gate: outcome IDs duplicated across "
                f"chronological blocks (double counting rejected): "
                f"{sorted(overlap_outcomes)[:3]}")
        global_outcome_ids.update(summary["outcomeIds"])
        weights_by_outcome = defaultdict(list)
        for case in cases:
            weights_by_outcome[str(case["outcomeId"])].append(
                float(case.get("caseWeight", 1.0)))
        for outcome_id, values in weights_by_outcome.items():
            if len(values) > 1 and abs(sum(values) - 1.0) > 1e-6:
                raise ValueError(
                    f"A10b activation gate: outcome {outcome_id!r} repeated "
                    f"across origins with weights summing to {sum(values)} "
                    "(must equal 1; duplicate outcome membership rejected)")
    default_provenance = {
        "source": me.DEVELOPMENT_THRESHOLD_SOURCE["source"],
        "split": "development",
        "sourceSplitNames": me.DEVELOPMENT_THRESHOLD_SOURCE["sourceSplitNames"],
        "sourceThrough": me.DEVELOPMENT_THRESHOLD_SOURCE["sourceThrough"],
        "sourceOutcomeCount": me.DEVELOPMENT_THRESHOLD_SOURCE["sourceOutcomeCount"],
        "quantiles": me.DEVELOPMENT_THRESHOLD_SOURCE["quantiles"],
        "strictRule": me.DEVELOPMENT_THRESHOLD_SOURCE["strictRule"],
        "neverUseEvaluationOutcomes": True,
        "predeclaredThresholds": list(map(float, grids["development"])),
    }
    block_starts = {
        block: me.PREDECLARED_BLOCKS[block]["start"]
        for block in ("development", "confirmation", "untouchedHoldout")
    }
    block_case_counts = {
        "development": len(dev_cases),
        "confirmation": len(conf_cases),
        "untouchedHoldout": len(hold_cases),
    }
    provenance_by_block = threshold_provenance_by_block or {}
    if not isinstance(provenance_by_block, dict):
        raise ValueError("threshold_provenance_by_block must be a mapping")
    validated_provenance_by_block = {}
    for block_name in ("development", "confirmation", "untouchedHoldout"):
        prov = _block_threshold_provenance(
            block_name, supplied_by_block=provenance_by_block,
            default_provenance=default_provenance,
            context="activation gate")
        if prov is None:
            if block_case_counts[block_name] > 0 and evidence_is_real:
                raise ValueError(
                    f"{block_name} block requires predeclared threshold grid "
                    "and provenance frozen strictly before block start")
            validated_provenance_by_block[block_name] = {
                "source": "not_declared_no_block_evaluated",
                "note": "no block-specific frozen provenance supplied",
            }
            continue
        _validate_threshold_provenance(
            prov, block_name=block_name,
            block_start=block_starts[block_name],
            context="activation gate")
        if evidence_is_real and block_case_counts[block_name] > 0:
            prepared = prov.get("predeclaredThresholds")
            if prepared is not None and list(map(float, prepared)) != list(
                    map(float, grids[block_name])):
                raise ValueError(
                    f"{block_name} threshold provenance predeclared grid "
                    "disagrees with block threshold grid")
            if prepared is None:
                raise ValueError(
                    f"{block_name} threshold provenance must include "
                    "predeclaredThresholds bound to the frozen grid")
            if prov.get("releaseGatePolicyVersion") not in (
                    None, me.GATE_POLICY_VERSION):
                raise ValueError(
                    f"{block_name} threshold provenance releaseGatePolicyVersion "
                    "disagrees with frozen gate policy")
        validated_provenance_by_block[block_name] = copy.deepcopy(prov)
    if evidence_is_real:
        all_eval_cases = [
            *dev_cases, *conf_cases, *hold_cases]
        me.validate_real_draw_counts(
            all_eval_cases,
            minimum=criteria["realEvidenceMinDrawsPerComponent"],
            context="A10b activation gate")
    weekly = copy.deepcopy(weekly_lock_in_result) if weekly_lock_in_result else None
    from . import weekly_gate as _weekly_gate
    weekly_summary_validation = _weekly_gate.validate_weekly_gate_summary(
        weekly, evidence_kind=evidence_kind)
    weekly_candidate_binding = mci.evaluate_weekly_candidate_binding(
        weekly, expected_candidate_identity=expected_candidate_identity,
        evidence_kind=evidence_kind, summary_validation=weekly_summary_validation)
    weekly_identity_ok = bool(
        weekly_candidate_binding.get("identityEligibleForRelease"))
    weekly_evaluated = bool(weekly and weekly.get("evaluated"))
    weekly_passed = bool(weekly and weekly.get("passed"))
    weekly_real_summary = bool(
        weekly and weekly.get("diagnosticOnly") is not True
        and weekly.get("realEvidenceBound") is True
        and _is_real_evidence(weekly.get("evidenceKind") or evidence_kind))
    if evidence_is_real and weekly is not None and not weekly_real_summary:
        # A diagnostic/fixture weekly summary can never satisfy or fail the
        # real weekly gate; it remains explicit partial/pending evidence.
        weekly_evaluated = False
        weekly_passed = False
    weekly_full_pre = bool(
        weekly and weekly_evaluated and weekly_passed
        and weekly.get("verifiedProspectiveEvidence") is True
        and weekly.get("fullEvidencePass") is True
        and weekly.get("partial") is not True
        and weekly.get("verificationRequired") is True
        and weekly.get("gatePolicyVersion") == me.GATE_POLICY_VERSION
        and weekly.get("gateCriteriaSha256") == me.FROZEN_GATE_CRITERIA_SHA256
        and weekly_summary_validation.get("realFullPass") is True
        and weekly_summary_validation.get("valid") is True)
    weekly_full = bool(weekly_full_pre and weekly_identity_ok)
    weekly_partial = bool(
        (weekly and weekly.get("partial"))
        or (evidence_is_real and weekly is not None
            and not weekly_real_summary))
    weekly_verified = bool(
        weekly and weekly.get("verifiedProspectiveEvidence") is True)
    common = {
        "component_ids": component_ids,
        "baseline_component_id": baseline_component_id,
        "fallback_policy": fallback_policy,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": bootstrap_seed,
        "best_single_fit_component": best_single_fit_component,
        "recent_reference_component_id": recent_reference_component_id,
        "weekly_lock_in_result": weekly,
        "evidence_kind": evidence_kind,
    }
    blocks = {}
    evaluated_blocks = []
    block_specs = [
        ("development", dev_cases,
         criteria["developmentMinDistinctOutcomes"],
         criteria["developmentMinWeeks"]),
        ("confirmation", conf_cases,
         criteria["confirmationMinDistinctOutcomes"],
         criteria["confirmationMinWeeks"]),
    ]
    if untouched_holdout_cases is not None or hold_cases:
        block_specs.append((
            "untouchedHoldout", hold_cases,
            criteria["untouchedHoldoutMinDistinctOutcomes"],
            criteria["untouchedHoldoutMinWeeks"]))
    for block_name, cases, min_outcomes, min_weeks in block_specs:
        if not evidence_is_real and block_name in diagnostic_minima:
            min_outcomes, min_weeks = diagnostic_minima[block_name]
        blocks[block_name] = {}
        evaluated_blocks.append(block_name)
        for cohort_kind in ("common_matched", "all_eligible"):
            blocks[block_name][cohort_kind] = evaluate_block_a10b(
                cases, weights, cohort_kind=cohort_kind,
                thresholds=tuple(grids[block_name]),
                min_distinct_outcomes=min_outcomes, min_weeks=min_weeks,
                block_name=block_name, **common)
    development_pass = all(
        item["launchGatePass"] for item in blocks["development"].values())
    confirmation_pass = all(
        item["launchGatePass"] for item in blocks["confirmation"].values())
    holdout_pass = (all(item["launchGatePass"]
                        for item in blocks["untouchedHoldout"].values())
                    if "untouchedHoldout" in blocks else None)
    confirmation_missing = bool(
        len(conf_cases) == 0
        or (confirmation_evidence_status in (
            "pending_missing_cases", "pending_unobserved_future_block")))
    holdout_missing = bool(
        len(hold_cases) == 0
        or (holdout_evidence_status in (
            "pending_missing_cases", "pending_unobserved_future_block")))
    activation_allowed = bool(
        evidence_is_real and development_pass and confirmation_pass
        and holdout_pass is True and weekly_full)
    if not evidence_is_real:
        activation_allowed = False
        status = "experimental_blocked_non_real_evidence"
        reason = ("synthetic/fixture/development-only evidence can never "
                  "activate; genuine matched out-of-fold component "
                  "distributions, untouched confirmation/holdout blocks and "
                  "full independently verified prospective weekly Lock-In "
                  "evidence are required")
    elif not development_pass:
        activation_allowed = False
        status = ("experimental_development_gate_failed_prospective_pending"
                  if confirmation_missing or holdout_missing
                  else "experimental_failed_development_gate")
        reason = "development gate did not pass on exact aligned comparison cases"
    elif confirmation_missing:
        activation_allowed = False
        status = "experimental_pending_confirmation_and_holdout"
        reason = ("real development gate passed, but the predeclared "
                  "confirmation/untouched holdout evidence is unavailable; "
                  "prospective validation remains pending")
    elif not confirmation_pass:
        activation_allowed = False
        status = "experimental_failed_confirmation_gate"
        reason = "untouched confirmation gate did not pass"
    elif holdout_missing:
        activation_allowed = False
        status = "experimental_pending_untouched_holdout"
        reason = ("real development and confirmation gates passed; the "
                  "predeclared untouched holdout block must still be "
                  "evaluated and pass before activation")
    elif holdout_pass is False:
        activation_allowed = False
        status = "experimental_failed_untouched_holdout_gate"
        reason = "final untouched holdout gate did not pass"
    elif not weekly_evaluated:
        activation_allowed = False
        if weekly_partial or (weekly and weekly.get("eventsProvided")):
            status = (
                "experimental_partial_or_unverified_saved_weekly_lockin_evidence")
            reason = ("saved weekly Lock-In events were supplied but none "
                      "satisfied the full independent verification/completion "
                      "contract; partial gate status reported and activation "
                      "stays false")
        else:
            status = "experimental_pending_saved_weekly_lockin_evidence"
            reason = ("saved independently verified prospective weekly Lock-In "
                      "evidence is required for activation; omitting the field "
                      "or supplying requireSavedWeeklyLockIn=False cannot "
                      "bypass the gate; historical threshold proxies are never "
                      "substituted")
    elif weekly_partial or not weekly_full:
        activation_allowed = False
        if weekly_full_pre and not weekly_identity_ok:
            status = "experimental_ineligible_weekly_candidate_identity"
            reason = (
                "saved weekly Lock-In evidence is for a different candidate "
                "identity/fit and cannot qualify this release "
                f"({weekly_candidate_binding.get('fitRelation')}; "
                f"status={weekly_candidate_binding.get('identityStatus')}; "
                "mismatchFields="
                f"{weekly_candidate_binding.get('mismatchFields')}; "
                "blockers="
                f"{weekly_candidate_binding.get('blockers')})")
        elif weekly_evaluated and not weekly_passed and not weekly_partial:
            status = "experimental_failed_saved_weekly_lockin_gate"
            reason = ("saved weekly Lock-In strict-beat events failed the "
                      "original frozen secondary Brier/calibration gate checks")
        else:
            status = (
                "experimental_partial_or_unverified_saved_weekly_lockin_evidence")
            reason = ("saved weekly Lock-In evidence is partial/unverified or "
                      "incomplete; partial gate status is reported explicitly "
                      "and activation stays false until full required evidence "
                      "passes")
    else:
        status = "passed_real_confirmation_and_holdout_gate_candidate_only"
        reason = ("real development, untouched confirmation and predeclared "
                  "untouched holdout gates and full verified prospective "
                  "weekly Lock-In evidence passed on exact same cases; "
                  "activation remains an explicit release decision and the "
                  "released default model is unchanged by this module")
    gate_disposition_summary = mek.disposition_summary(gate_disposition)
    return {
        "evaluationVersion": A10B_PIPELINE_VERSION,
        "gatePolicyVersion": me.GATE_POLICY_VERSION,
        "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
        "evidenceKind": str(evidence_kind),
        "diagnosticMode": bool(not evidence_is_real or structural_mode),
        "syntheticOnly": bool(
            gate_disposition_summary["syntheticOnly"]
            or not evidence_is_real),
        "notRealEvidence": bool(
            gate_disposition_summary["notRealEvidence"]
            or not evidence_is_real),
        "fixtureOnly": bool(gate_disposition_summary["fixtureOnly"]),
        "contractFixtureOnly": bool(
            gate_disposition_summary["contractFixtureOnly"]),
        "diagnosticOnly": bool(
            not evidence_is_real or gate_disposition_summary["diagnosticOnly"]),
        "structuralValidationOnly": bool(
            structural_mode or gate_disposition_summary[
                "structuralValidationOnly"]),
        "authoritativeEligible": bool(
            evidence_is_real and not structural_mode
            and gate_disposition_summary["authoritativeEligible"]),
        "realEvidenceBound": bool(
            evidence_is_real and not structural_mode
            and gate_disposition_summary["realEvidenceBound"]),
        "evidenceDisposition": copy.deepcopy(gate_disposition_summary),
        "blockerCodes": list(gate_disposition_summary["blockerCodes"]),
        "markers": list(gate_disposition_summary["markers"]),
        "diagnosticOptionsUsed": diagnostic_options if not evidence_is_real else None,
        "weights": weights,
        "componentIds": component_ids,
        "thresholds": list(grids["development"]),
        "thresholdsByBlock": {block: list(grids[block])
                              for block in evaluated_blocks},
        "thresholdProvenanceByBlock": validated_provenance_by_block,
        "bootstrapReplicates": int(bootstrap_replicates),
        "bootstrapSeed": int(bootstrap_seed),
        "splitManifest": split_manifest_validation,
        "blockMembership": membership_summaries,
        "blocks": blocks,
        "blockGateSummary": {
            block: {
                cohort: {
                    "launchGatePass": result["launchGatePass"],
                    "primaryGatePass": result["primaryGatePass"],
                    "secondaryGatePass": result["secondaryGatePass"],
                    "pairedScoredCases": result["cohort"]["pairedScoredCases"],
                    "pairedDistinctOutcomes": result["cohort"]["pairedDistinctOutcomes"],
                    "pairedDistinctWeeks": result["cohort"]["pairedDistinctWeeks"],
                    "fallbackCases": result["fallbackAccounting"]["fallbackCases"],
                    "excludedCases": result["cohort"]["excludedCases"],
                    "worstClaimEligibleSubgroup": (
                        result.get("subgroups") or {}).get(
                            "worstClaimEligibleSubgroup"),
                }
                for cohort, result in cohorts.items()
            }
            for block, cohorts in blocks.items()
        },
        "developmentGatePass": bool(development_pass),
        "confirmationGatePass": bool(confirmation_pass),
        "untouchedHoldoutGatePass": holdout_pass,
        "confirmationEvidenceStatus": confirmation_evidence_status or (
            "evaluated" if not confirmation_missing else "pending_missing_cases"),
        "untouchedHoldoutEvidenceStatus": holdout_evidence_status or (
            "evaluated" if not holdout_missing else "pending_missing_cases"),
        "weeklyLockInRequired": True,
        "weeklyLockIn": weekly or {
            "status": "pending_no_saved_weekly_lock_in_decisions",
            "evaluated": False,
            "pending": True,
            "passed": None,
            "fullEvidencePass": False,
            "verifiedProspectiveEvidence": False,
            "partial": True,
            "independenceDefault": True,
        },
        "savedWeeklyLockInGatePass": bool(weekly_full),
        "weeklyLockInVerifiedProspective": weekly_verified,
        "weeklyLockInPartial": weekly_partial,
        "weeklyLockInFullEvidencePass": bool(weekly_full),
        "weeklyGateSummaryValidation": copy.deepcopy(
            weekly_summary_validation),
        "candidateIdentity": copy.deepcopy(
            weekly_candidate_binding.get("expectedCandidateIdentity")),
        "candidateIdentitySha256": weekly_candidate_binding.get(
            "expectedCandidateIdentitySha256"),
        **mci.compact_binding_fields(weekly_candidate_binding),
        "activationAllowed": bool(activation_allowed),
        "activationStatus": status,
        "activationReason": reason,
        "defaultModelUnchanged": True,
        "realConfirmationPending": bool(not evidence_is_real or confirmation_missing),
        "untouchedHoldoutPending": bool(holdout_pass is None or holdout_missing),
        "prospectiveValidationPending": bool(
            not evidence_is_real or confirmation_missing or holdout_missing
            or not weekly_full),
    }


# ---------------------------------------------------------------------------
# Coherent sampler metadata / self-check
def _score_box_arrays_compatible(box_fields, scoring_weights, minutes=None):
    try:
        if minutes is not None:
            try:
                return me.score_box_fields(box_fields, scoring_weights,
                                           minutes=minutes)
            except TypeError:
                pass
        return me.score_box_fields(box_fields, scoring_weights)
    except TypeError:
        return me.score_box_fields(box_fields, scoring_weights)


def build_sampler_report(validated, weights_artifact, *, component_ids,
                         baseline_component_id, created_utc=None):
    weights = (weights_artifact.get("weights")
               if isinstance(weights_artifact, dict)
               and isinstance(weights_artifact.get("weights"), dict)
               else weights_artifact)
    if not isinstance(weights, dict):
        raise ValueError("sampler report requires a weight mapping")
    weight_fit_cutoff = (weights_artifact.get("fitInformationCutoff")
                         if isinstance(weights_artifact, dict) else None)
    cohort = validated.get("cohort") or {}
    scoring_weights = dict(cohort.get("scoringWeights") or mr.PRIMARY_WEIGHTS)
    scoring_version = str(cohort.get("scoringVersion")
                          or model_module.scoring_version(scoring_weights))
    ensemble_kind = str(cohort.get("ensembleKind") or validated.get("ensembleKind")
                        or "score_only")
    scoring_identity = None
    try:
        from . import ml_prediction_contract as mpc
        scoring_identity = mpc.scoring_identity(scoring_version, scoring_weights)
    except Exception:  # pragma: no cover - dependency-incomplete track
        scoring_identity = {"scoringVersion": scoring_version}
    report = {
        "samplerVersion": me.ENSEMBLE_VERSION,
        "pipelineVersion": A10B_PIPELINE_VERSION,
        "createdUtc": created_utc or _now_utc(),
        "ensembleKind": ensemble_kind,
        "scoringVersion": scoring_version,
        "scoringIdentity": scoring_identity,
        "componentSampling": (
            "sample component per draw by fixed/effective weights then one "
            "complete empirical component draw; rescoreable_box samples whole "
            "coherent box lines with aligned minutes and rescores under active "
            "scoring weights; score_only never exposes box lines or minutes"),
        "fallbackPolicy": me.PREDECLARED_GATE["fallbackPolicy"],
        "weeklyPolicy": copy.deepcopy(me.PREDECLARED_GATE["weeklyPolicy"]),
        "deterministicSeeding": {
            "seedVersion": me.ENSEMBLE_VERSION,
            "componentChoiceStream": "case seed + ensemble version + caseId + ensembleKind + componentIds",
            "withinComponentStream": "case seed + componentId",
            "ordering": "sorted componentIds and deterministic case order",
        },
        "coherenceChecks": {
            "wholeLinesPreserved": True,
            "alignedMinutesPreserved": True,
            "scoringIdentityPreserved": True,
            "scoreOnlyIsolation": True,
            "weeklyIndependentDefault": True,
        },
        "selfCheck": {
            "status": "skipped_no_usable_case",
            "deterministic": None,
            "scoreOnlyNoBoxesAndMinutes": None,
            "coherentBoxLines": None,
            "alignedMinutes": None,
            "scoringIdentity": None,
            "sampleScoreDrawsSha256": None,
        },
        "rawPredictiveDrawsRetained": False,
    }
    sample_case = None
    candidates = list(cohort.get("cases") or [])
    # Prefer evaluation-split cases whose origin is strictly after the fitted
    # weight/calibration cutoff; earlier-fold cases precede the ensemble fit
    # cutoff and are correctly rejected by consumer-time fit cutoff checks.
    candidates.sort(key=lambda case: (
        0 if str(case.get("split") or "") in (
            "development", "confirmation", "untouched_holdout") else 1,
        str(case.get("origin") or ""), str(case.get("caseId") or "")))
    for case in candidates:
        if not case.get("playedEligible") or case.get("officialZeroOverride"):
            continue
        if weight_fit_cutoff not in (None, "") and case.get("origin") not in (None, ""):
            try:
                if not replay.cutoff_precedes_origin(
                        weight_fit_cutoff, case["origin"],
                        label="sampler weight fit cutoff"):
                    continue
            except Exception:
                pass
        if all(
                (case["components"].get(cid) or {}).get("available")
                and (case["components"].get(cid) or {}).get("scoreDraws") is not None
                for cid in component_ids):
            sample_case = case
            break
    if sample_case is None:
        return report
    predictions = {}
    for cid in component_ids:
        prediction = _component_prediction_from_case(sample_case, cid, cohort)
        if prediction is None:
            return report
        predictions[cid] = prediction
    sample_draws = 32
    seed = 20261220
    case_for_sampler = {
        "caseId": sample_case["caseId"],
        "origin": sample_case["origin"],
        "targetDate": sample_case["targetDate"],
        "gameId": sample_case["gameId"],
        "playerId": sample_case["playerId"],
        "league": sample_case.get("leagueId"),
        "featureVersion": sample_case.get("featureVersion"),
        "officialZeroOverride": bool(sample_case.get("officialZeroOverride")),
    }
    try:
        first = me.sample_ensemble_case(
            case_for_sampler, predictions, weights,
            ensemble_kind=ensemble_kind, scoring_weights=scoring_weights,
            scoring_version=scoring_version, draw_count=sample_draws,
            seed=seed, training_cutoff=weight_fit_cutoff or "unspecified")
        second = me.sample_ensemble_case(
            case_for_sampler, predictions, weights,
            ensemble_kind=ensemble_kind, scoring_weights=scoring_weights,
            scoring_version=scoring_version, draw_count=sample_draws,
            seed=seed, training_cutoff=weight_fit_cutoff or "unspecified")
        if not first.get("available", True):
            report["selfCheck"] = {
                "status": "skipped_sample_unavailable",
                "deterministic": None,
                "scoreOnlyNoBoxesAndMinutes": None,
                "coherentBoxLines": None,
                "alignedMinutes": None,
                "scoringIdentity": None,
                "sampleScoreDrawsSha256": None,
            }
            return report
        first_scores = np.asarray(first["scoreDraws"], dtype=float)
        second_scores = np.asarray(second["scoreDraws"], dtype=float)
        deterministic = bool(np.array_equal(first_scores, second_scores))
        if ensemble_kind == "rescoreable_box":
            first_box = first.get("boxScoreDraws")
            second_box = second.get("boxScoreDraws")
            deterministic = deterministic and first_box is not None and \
                second_box is not None and all(
                    np.array_equal(np.asarray(first_box[field]),
                                   np.asarray(second_box[field]))
                    for field in first_box)
        elif ensemble_kind == "score_only":
            deterministic = deterministic and "boxScoreDraws" not in first and \
                "minutesDraws" not in first
        report["selfCheck"]["deterministic"] = deterministic
        report["selfCheck"]["status"] = "checked"
        if ensemble_kind == "score_only":
            report["selfCheck"]["scoreOnlyNoBoxesAndMinutes"] = (
                "boxScoreDraws" not in first and "minutesDraws" not in first)
        else:
            report["selfCheck"]["scoreOnlyNoBoxesAndMinutes"] = True
        if ensemble_kind == "rescoreable_box":
            box_fields = first.get("boxScoreDraws")
            component_line_match = True
            if isinstance(box_fields, dict) and box_fields:
                n_draws = len(first_scores)
                rows = []
                for i in range(n_draws):
                    rows.append(tuple(int(box_fields[field][i])
                                      for field in sorted(box_fields)))
                allowed = set()
                for cid in component_ids:
                    fields = predictions[cid].get("boxScoreDraws")
                    if isinstance(fields, dict):
                        for i in range(len(fields[sorted(fields)[0]])):
                            allowed.add(tuple(int(fields[field][i])
                                              for field in sorted(fields)))
                component_line_match = all(row in allowed for row in rows)
                minutes = first.get("minutesDraws")
                if minutes is not None:
                    report["selfCheck"]["alignedMinutes"] = bool(
                        len(minutes) == n_draws
                        and np.all(np.isfinite(minutes))
                        and np.all(np.asarray(minutes, dtype=float) >= 0.0))
                else:
                    report["selfCheck"]["alignedMinutes"] = True
                rescored = _score_box_arrays_compatible(
                    box_fields, scoring_weights,
                    minutes=minutes if minutes is not None else None)
                report["selfCheck"]["coherentBoxLines"] = bool(
                    component_line_match
                    and np.max(np.abs(np.asarray(rescored, dtype=float)
                                      - first_scores)) <= 1e-8)
            else:
                report["selfCheck"]["coherentBoxLines"] = False
            report["selfCheck"]["scoringIdentity"] = bool(
                str(first.get("scoringVersion")) == scoring_version)
        else:
            report["selfCheck"]["coherentBoxLines"] = True
            report["selfCheck"]["alignedMinutes"] = True
            report["selfCheck"]["scoringIdentity"] = bool(
                str(first.get("scoringVersion")) == scoring_version
                and all(str(predictions[cid].get("scoringVersion")) == scoring_version
                        for cid in component_ids))
        report["selfCheck"]["sampleScoreDrawsSha256"] = _sha256_json(
            [round(float(value), 12) for value in first_scores.tolist()])
        report["selfCheck"]["allPassed"] = bool(
            deterministic
            and report["selfCheck"]["scoreOnlyNoBoxesAndMinutes"]
            and report["selfCheck"]["coherentBoxLines"]
            and report["selfCheck"]["alignedMinutes"]
            and report["selfCheck"]["scoringIdentity"])
    except Exception as error:
        report["selfCheck"] = {
            "status": "error",
            "errorType": type(error).__name__,
            "errorMessage": str(error),
            "allPassed": False,
        }
    return report


# ---------------------------------------------------------------------------
# Variant package building
def build_variant_package(package, ensemble_kind, *,
                          baseline_component_id=None):
    """Build a score-only or rescoreable-box package variant copy.

    For ``rescoreable_box``, direct/score-only arms are excluded from the
    rescoreable box ensemble; the baseline is never substituted with a
    different component (if the baseline representation is score-only the
    variant remains invalid and validation rejects it with a clear error).
    """
    if not isinstance(package, dict):
        raise ValueError("package must be a mapping")
    if ensemble_kind not in me.ENSEMBLE_KINDS:
        raise ValueError(f"unsupported ensemble kind: {ensemble_kind!r}")
    variant = copy.deepcopy(package)
    raw_components = variant.get("components")
    if raw_components is None:
        raw_components = variant.get("bundles")
    entries = []
    if isinstance(raw_components, dict):
        for key, bundle in raw_components.items():
            entries.append((str(key), bundle))
    elif isinstance(raw_components, list):
        for index, bundle in enumerate(raw_components):
            entries.append((str(bundle.get("componentId") or f"component_{index}"),
                            bundle))
    else:
        raise ValueError("package requires components/bundles")
    baseline_id = str(
        baseline_component_id or variant.get("baselineComponentId")
        or me.DEFAULT_BASELINE_COMPONENT)
    kept = []
    excluded = []
    for key, bundle in entries:
        if not isinstance(bundle, dict):
            kept.append((key, bundle))
            continue
        cid = str(bundle.get("componentId") or key)
        role_text = _component_metadata_text(bundle, cid)
        declared_kind = str(bundle.get("outputKind") or "")
        record_kinds = {
            str(((record or {}).get("prediction") or {}).get("outputKind")
                or (record or {}).get("outputKind") or "")
            for record in (bundle.get("cases") or [])
            if isinstance(record, dict)
        }
        direct_like = (
            declared_kind == "score_only"
            or "score_only" in record_kinds
            or "direct" in str(bundle.get("componentRole") or "").casefold()
            or "direct" in cid.casefold()
            or _looks_like_simple_reference(bundle, cid)
        )
        if ensemble_kind == "rescoreable_box" and direct_like and cid != baseline_id:
            excluded.append(cid)
            continue
        if ensemble_kind == "rescoreable_box" and cid == baseline_id and direct_like:
            # Keep baseline so strict validation reports its invalid score-only
            # representation instead of silently substituting another model.
            kept.append((key, bundle))
            continue
        kept.append((key, bundle))
    if isinstance(raw_components, dict):
        variant["components"] = {key: bundle for key, bundle in kept}
    else:
        variant["components"] = [bundle for _, bundle in kept]
    variant.pop("bundles", None)
    kept_ids = [str((bundle or {}).get("componentId") or key)
                for key, bundle in kept if isinstance(bundle, dict)]
    variant["componentIds"] = kept_ids
    variant["ensembleKind"] = ensemble_kind
    variant["baselineComponentId"] = baseline_id
    for key in ("weights", "ensembleWeights", "configuredWeights",
                "ensembleOutputs"):
        variant.pop(key, None)
    # Keep calibration artifact (thresholds are component-independent) only if
    # the original package's calibration is present; validation re-checks it.
    heads = variant.get("heads")
    if isinstance(heads, dict):
        variant["heads"] = {key: value for key, value in heads.items()
                            if str(key) in set(kept_ids)}
    elif isinstance(heads, list):
        variant["heads"] = [item for item in heads
                            if not isinstance(item, dict)
                            or str(item.get("componentId") or item.get("id")) in set(kept_ids)]
    variant["_a10bVariant"] = {
        "sourceEnsembleKind": package.get("ensembleKind"),
        "variantEnsembleKind": ensemble_kind,
        "excludedComponentIds": sorted(excluded),
        "baselineComponentId": baseline_id,
    }
    return variant


# ---------------------------------------------------------------------------
# Main validated pipeline
def _compact_validation_for_metadata(validated):
    summary = validated.get("summary") or {}
    keep = (
        "validatorVersion", "contractVersion", "packageVersion", "evidenceKind",
        "syntheticOnly", "notRealEvidence", "activationStatus",
        "defaultModelUnchanged", "ensembleKind", "leagueId", "scoringVersion",
        "scoringWeights", "featureVersion", "originVersion",
        "baselineComponentId", "componentIds", "fallbackPolicy",
        "earlierFoldNumbers", "representation", "identity", "components",
        "componentAccounting", "caseAccounting", "coverage",
        "fallbackAccounting", "missing", "weightsArtifact", "calibration",
        "foldsBeforeFitting", "weeklyCoverage", "splitManifest",
        "caseManifest", "diagnosticFixturePath", "realEvidenceBound",
        "realEvidenceBindingRequired", "authoritativeEligible",
    )
    compact = {key: copy.deepcopy(summary.get(key)) for key in keep
               if key in summary}
    compact["effectiveWeightsSummary"] = {
        key: copy.deepcopy((validated.get("effectiveWeights") or {}).get(key))
        for key in (
            "weightsSource", "policy", "baselineComponentId",
            "allEffectiveWeightSumsValid", "independentComponentIds",
            "nonIndependentComponentIds", "fallbackComponentIds",
            "delegatedReleasedComponentIds", "casesWithEffectiveWeights",
            "casesWithFallback", "renormalizedCases", "reportedMismatches")
    }
    compact["outcomeEvidenceCounts"] = copy.deepcopy(
        (validated.get("outcomeEvidence") or {}).get("counts"))
    compact["rawPredictiveDrawsRetained"] = False
    return compact


def _package_resolution_base_dir(package_dict, input_source, base_dir=None):
    if base_dir not in (None, ""):
        return str(Path(base_dir).resolve())
    if isinstance(package_dict, dict):
        for key in ("_weeklyLockInBaseDir", "_manifestBaseDir", "_baseDir"):
            if package_dict.get(key) not in (None, ""):
                return str(Path(str(package_dict[key])).resolve())
    if isinstance(input_source, dict):
        for key in ("inputPath", "manifestPath", "packagePath"):
            value = input_source.get(key)
            if value not in (None, ""):
                try:
                    return str(Path(str(value)).resolve().parent)
                except OSError:
                    pass
    return None


def run_package_pipeline(
    package, *, ensemble_kind=None, scoring_weights=None, scoring_version=None,
    league_id=None, baseline_component_id=None, fallback_policy=None,
    earlier_fold_numbers=None, development_split=None,
    confirmation_split=None, holdout_split=None, evidence_kind=None,
    optimizer_method="slsqp", bootstrap_replicates=me.BOOTSTRAP_REPLICATES,
    bootstrap_seed=me.BOOTSTRAP_SEED, metadata_output=None,
    thresholds=me.DEVELOPMENT_THRESHOLDS, block_thresholds=None,
    threshold_provenance_by_block=None,
    lambda_multipliers=me.LAMBDA_MULTIPLIERS, created_utc=None,
    weekly_lock_in_events=None, base_dir=None, _preloaded_source=None,
    validation_mode="production", source_verifier=None,
    candidate_id=None, candidate_version=None, expected_candidate_identity=None,
):
    """Run the corrected A10a-validated ensemble fit and gate pipeline.

    Accepts an A10a ensemble package mapping, a JSON package path, or an
    A10b/A10a run manifest mapping/path.  Strict A10a validation always runs
    before any fit or evaluation.  Legacy non-A10a synthetic unit-test
    packages are handled by the existing legacy ``ml_ensemble`` path; real
    evidence and A10a-format packages never bypass validation.
    """
    from . import ml_ensemble_evidence as mee
    if validation_mode not in mek.VALIDATION_MODES:
        raise ValueError(f"unsupported validation_mode {validation_mode!r}")
    structural_mode = (
        validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE)
    created = created_utc or _now_utc()
    if _preloaded_source is not None:
        package_dict, input_source = package, copy.deepcopy(_preloaded_source)
    else:
        package_dict, input_source = extract_package_input(
            package, base_dir=base_dir, ensemble_kind=ensemble_kind)
    kind = ensemble_kind or package_dict.get("ensembleKind") or "score_only"
    if kind not in me.ENSEMBLE_KINDS:
        raise ValueError(f"unsupported ensembleKind: {kind!r}")
    if scoring_weights is None:
        scoring_weights = package_dict.get("scoringWeights")
    if scoring_weights is None and package_dict.get("scoring") is not None:
        scoring_name = str(package_dict["scoring"]).casefold()
        if scoring_name == "primary":
            scoring_weights = dict(mr.PRIMARY_WEIGHTS)
        elif scoring_name == "alternate":
            scoring_weights = dict(mr.ALTERNATE_WEIGHTS)
        elif hasattr(mr, "canonical_league_for_scoring_label") and scoring_name in (
                "minute", "minute_weighted"):
            scoring_weights = dict(mr.canonical_league_for_scoring_label(
                scoring_name)["weights"])
        else:
            raise ValueError(f"unknown scoring selection {package_dict['scoring']!r}")
    if scoring_version is None:
        scoring_version = package_dict.get("scoringVersion")
    if league_id is None:
        league_id = package_dict.get("leagueId")
    baseline_id = str(
        baseline_component_id or package_dict.get("baselineComponentId")
        or me.DEFAULT_BASELINE_COMPONENT)
    fallback = (fallback_policy or package_dict.get("fallbackPolicy")
                or me.PREDECLARED_GATE["fallbackPolicy"]["default"])
    evidence = (evidence_kind or package_dict.get("evidenceKind")
                or "unspecified")
    evidence_is_real = _is_real_evidence(evidence)
    _require_saved_weekly_lockin_not_disabled(
        package_dict, context="A10b pipeline")
    fold_numbers = earlier_fold_numbers
    if fold_numbers is None:
        fold_numbers = package_dict.get("earlierFoldNumbers",
                                        list(DEFAULT_EARLIER_FOLDS))
    fold_numbers = sorted({int(item) for item in fold_numbers})
    if fold_numbers != [1, 2, 3, 4]:
        # Let A10a issue its typed folds_5_6_fit_leakage / coverage error.
        pass
    real_min_draws = int(me.frozen_gate_criteria()[
        "realEvidenceMinDrawsPerComponent"])
    package_min_draws = package_dict.get("minDrawCount")
    if package_min_draws not in (None, ""):
        if evidence_is_real and int(package_min_draws) < real_min_draws:
            raise ValueError(
                "A10b real release gate requires at least "
                f"{real_min_draws} draws per relevant forecast/representation "
                f"(got minDrawCount={package_min_draws}); cannot weaken via "
                "package/CLI parameters")
        min_draw_count_value = int(package_min_draws)
    else:
        min_draw_count_value = real_min_draws if evidence_is_real else 1
    early_resolved_block_thresholds = (
        block_thresholds if block_thresholds is not None
        else package_dict.get("blockThresholds",
                              package_dict.get("thresholdsByBlock")))
    early_grids = me._normalize_block_thresholds(
        thresholds, early_resolved_block_thresholds)
    me.validate_real_gate_parameters(
        evidence_kind=evidence,
        bootstrap_replicates=int(bootstrap_replicates),
        bootstrap_seed=int(bootstrap_seed), grids=early_grids,
        thresholds=thresholds, min_draw_count=min_draw_count_value,
        subgroup_min_outcomes=me.PREDECLARED_GATE["subgroupMinDistinctOutcomes"],
        subgroup_min_weeks=me.PREDECLARED_GATE["subgroupMinWeeks"],
        context="A10b pipeline")
    if evidence_is_real and [float(item) for item in lambda_multipliers] != [
            float(item) for item in me.LAMBDA_MULTIPLIERS]:
        raise ValueError(
            "A10b real release gate requires frozen lambdaMultipliers "
            f"{list(me.LAMBDA_MULTIPLIERS)} (got {list(lambda_multipliers)})")
    # Reject explicitly fixture/diagnostic-marked input in real mode before
    # package intake validation, fit or gate (after pre-gate parameter checks).
    _require_real_package_provenance(
        package_dict, evidence_kind=evidence, context="A10b pipeline",
        validation_mode=validation_mode, source_verifier=source_verifier)
    validation_kwargs = {
        "ensemble_kind": kind,
        "scoring_weights": scoring_weights,
        "scoring_version": scoring_version,
        "league_id": league_id,
        "baseline_component_id": baseline_id,
        "fallback_policy": fallback,
        "earlier_fold_numbers": fold_numbers,
        "evidence_kind": evidence,
        "validation_mode": validation_mode,
        "source_verifier": source_verifier,
        "context": "A10b pipeline ensemble package",
    }
    if package_dict.get("minDrawCount") not in (None, ""):
        validation_kwargs["min_draw_count"] = int(package_dict["minDrawCount"])
    validated = mee.validate_ensemble_package(package_dict, **validation_kwargs)
    validated = dict(validated)
    if input_source:
        validated["source"] = input_source
    validated_disposition = copy.deepcopy(
        validated.get("evidenceDisposition") or {})
    structural_pipeline = bool(
        structural_mode or validated.get("structuralValidationOnly"))
    effective_evidence = str(
        validated.get("evidenceKind") or evidence)
    evidence_is_real = bool(
        _is_real_evidence(evidence)
        and validated.get("validationMode", validation_mode)
        == mek.PRODUCTION_VALIDATION_MODE
        and validated.get("authoritativeEligible") is True
        and not structural_pipeline)
    component_ids = [str(cid) for cid in validated.get("componentIds") or []]
    if baseline_id not in component_ids:
        raise ValueError(
            f"baseline component {baseline_id!r} is not present in the package")
    simple_reference_ids = _validate_baseline_and_reference_components(
        package_dict, validated, baseline_id=baseline_id,
        evidence_kind=validated.get("evidenceKind") or evidence)
    fit_component_ids = [cid for cid in component_ids
                         if cid not in simple_reference_ids]
    if baseline_id not in fit_component_ids:
        raise ValueError("baseline component cannot be a simple reference")
    recent_reference_id = (simple_reference_ids[0]
                           if len(simple_reference_ids) == 1 else None)
    if len(simple_reference_ids) > 1 and recent_reference_id is not None:
        # Prefer the most explicitly named reference component for separate
        # reporting; all reference components are excluded from fitting.
        recent_reference_id = sorted(simple_reference_ids)[0]
    cohort = validated.get("cohort") or {}
    if not cohort.get("cases"):
        raise ValueError("validated cohort has no cases")
    scoring_weights = dict(cohort.get("scoringWeights") or scoring_weights or {})
    scoring_version = str(cohort.get("scoringVersion") or scoring_version)
    league_id = str(cohort.get("leagueId") or league_id or "")
    baseline_id = str(cohort.get("baselineComponentId") or baseline_id)
    prefit_report = build_prefit_report(
        validated, package=package_dict, fit_component_ids=fit_component_ids,
        baseline_id=baseline_id, simple_reference_ids=simple_reference_ids)
    # Evaluation blocks from validated cohort splits.
    split_config = (package_dict.get("splits")
                    if isinstance(package_dict.get("splits"), dict) else {})
    dev_split = development_split or split_config.get("development") or \
        package_dict.get("developmentSplit") or "development"
    conf_split = confirmation_split or split_config.get("confirmation") or \
        package_dict.get("confirmationSplit") or "confirmation"
    hold_split = holdout_split or split_config.get("untouchedHoldout") or \
        package_dict.get("holdoutSplit") or "untouched_holdout"
    cohort_cases = list(cohort.get("cases") or [])
    development_cases = [case for case in cohort_cases
                         if case.get("split") == dev_split]
    if not development_cases:
        raise ValueError(
            f"package has no development-split cases ({dev_split!r}) for "
            "evaluation")
    confirmation_cases = [case for case in cohort_cases
                          if case.get("split") == conf_split]
    holdout_cases = [case for case in cohort_cases
                     if case.get("split") == hold_split]
    if len({dev_split, conf_split, hold_split}) != 3:
        raise ValueError(
            "development/confirmation/holdout split labels must be distinct")
    evaluation_cases = [*development_cases, *confirmation_cases, *holdout_cases]
    split_manifest_validation = None
    if evidence_is_real or structural_pipeline:
        if evidence_is_real:
            me.validate_real_draw_counts(
                cohort_cases, minimum=min_draw_count_value, ensemble_kind=kind,
                context="A10b pipeline")
        split_manifest = package_dict.get("splitManifest")
        if split_manifest is None:
            raise ValueError(
                "A10b real evidence requires a validated corrected split/"
                "predeclaration manifest (pit-ml-split-manifest-3 / "
                "pit-ml-predeclaration-3) with immutable case/fold membership")
        split_manifest_validation = me.validate_split_predeclaration_binding(
            split_manifest, require_membership=True,
            context="A10b pipeline split manifest")
        if evidence_is_real:
            for artifact_key, label in (("weights", "weight"),
                                        ("calibration", "calibration")):
                artifact = package_dict.get(artifact_key)
                if artifact is None:
                    continue
                fit_manifest = artifact.get("fitManifest") if isinstance(
                    artifact, dict) else None
                if not isinstance(fit_manifest, dict):
                    raise ValueError(
                        f"A10b real evidence requires B04 authoritative {label} "
                        "fit artifact with embedded fitManifest")
                replay.validate_fit_manifest(
                    fit_manifest, require_authoritative=True,
                    context=f"A10b supplied {label} artifact")
    evaluation_outcome_ids = sorted({case["outcomeId"] for case in evaluation_cases})
    earliest_eval_origin = min(
        (case["origin"] for case in evaluation_cases), key=replay.parse_timestamp)
    earliest_eval_target = min(case["targetDate"] for case in evaluation_cases)
    # Earlier folds cases grouped exactly from validated cohort.
    earlier_folds = {}
    for fold_number in fold_numbers:
        fold_cases = [case for case in cohort_cases
                      if case.get("fold") is not None
                      and int(case["fold"]) == int(fold_number)]
        if not fold_cases:
            raise ValueError(
                f"package has no cases for earlier fit fold {fold_number}")
        # Ensure validation's pre-fit counts are reported and agree.
        validated_fold = (validated.get("folds") or {}).get(str(fold_number))
        if not validated_fold:
            raise ValueError(f"validated package missing fold {fold_number}")
        earlier_folds[str(fold_number)] = fold_cases
    # Fit weights and calibration on earlier folds only.
    real_evidence = bool(evidence_is_real)
    cohort_case_map = {str(case["caseId"]): case for case in cohort_cases}
    try:
        weights_artifact = fit_weights_on_earlier_folds(
            earlier_folds, component_ids=fit_component_ids,
            baseline_component_id=baseline_id,
            development_cases_for_boundary=development_cases,
            earliest_evaluated_origin=earliest_eval_origin,
            earliest_evaluated_target=earliest_eval_target,
            scoring_weights=scoring_weights, scoring_version=scoring_version,
            league_id=league_id, ensemble_kind=kind,
            evidence_kind=effective_evidence,
            package=package_dict, created_utc=created,
            lambda_multipliers=lambda_multipliers,
            optimizer_method=optimizer_method,
            evaluated_outcome_ids=evaluation_outcome_ids,
            require_authoritative=real_evidence,
            validation_mode=validation_mode,
            source_verifier=source_verifier)
    except mfl.FitLedgerError as error:
        mee._fail(error.code, error.message, **error.details)
    try:
        mfl.validate_fit_consumed_input_ledger(
            weights_artifact["fitLedger"], expected_role="ensemble_weights",
            expected_component_ids=fit_component_ids,
            earliest_eval_origin=earliest_eval_origin,
            earliest_eval_target=earliest_eval_target,
            evaluated_outcome_ids=evaluation_outcome_ids,
            require_authoritative=real_evidence,
            validation_mode=validation_mode,
            source_verifier=source_verifier,
            cases_or_cohort=cohort_case_map, package=package_dict,
            check_cohort_membership=True,
            context="A10b weights artifact ledger")
    except mfl.FitLedgerError as error:
        mee._fail(error.code, error.message, **error.details)
    # Self-validate the produced weight artifact against evaluation cases.
    weight_validation = mee.validate_ensemble_weight_artifact(
        weights_artifact, evaluation_cases,
        component_ids=fit_component_ids,
        scoring_version=scoring_version, scoring_weights=scoring_weights,
        baseline_component_id=baseline_id,
        require_fit_evidence=True,
        require_authoritative=real_evidence,
        validation_mode=validation_mode,
        source_verifier=source_verifier,
        context="A10b output ensemble weight artifact")
    weights_artifact["artifactValidation"] = weight_validation
    used_outcome_ids = weights_artifact.get("trainingOutcomeIds") or []
    fit_cutoff = weights_artifact.get("fitInformationCutoff")
    fit_target_min = weights_artifact["fitWindow"]["targetDateMin"]
    fit_target_max = weights_artifact["fitWindow"]["targetDateMax"]
    resolved_block_thresholds = (
        block_thresholds if block_thresholds is not None
        else package_dict.get("blockThresholds",
                              package_dict.get("thresholdsByBlock")))
    resolved_provenance_by_block = (
        threshold_provenance_by_block if threshold_provenance_by_block is not None
        else package_dict.get("thresholdProvenanceByBlock"))
    # Predeclared thresholds: validate development provenance before fit/gate.
    default_provenance = {
        "source": me.DEVELOPMENT_THRESHOLD_SOURCE["source"],
        "split": "development",
        "sourceSplitNames": me.DEVELOPMENT_THRESHOLD_SOURCE["sourceSplitNames"],
        "sourceThrough": me.DEVELOPMENT_THRESHOLD_SOURCE["sourceThrough"],
        "sourceOutcomeCount": me.DEVELOPMENT_THRESHOLD_SOURCE["sourceOutcomeCount"],
        "quantiles": me.DEVELOPMENT_THRESHOLD_SOURCE["quantiles"],
        "strictRule": me.DEVELOPMENT_THRESHOLD_SOURCE["strictRule"],
        "neverUseEvaluationOutcomes": True,
        "predeclaredThresholds": list(map(float, thresholds)),
        "releaseGatePolicyVersion": me.GATE_POLICY_VERSION,
        "releaseGateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
    }
    grids = me._normalize_block_thresholds(thresholds, resolved_block_thresholds)
    prov_map = resolved_provenance_by_block or {}
    if not isinstance(prov_map, dict):
        raise ValueError("thresholdProvenanceByBlock must be a mapping")
    development_provenance = _block_threshold_provenance(
        "development", supplied_by_block=prov_map,
        default_provenance=default_provenance,
        context="A10b pipeline")
    _validate_threshold_provenance(
        development_provenance, block_name="development",
        block_start=me.PREDECLARED_BLOCKS["development"]["start"],
        context="A10b pipeline")
    if evidence_is_real or structural_pipeline:
        if list(map(float, development_provenance.get(
                "predeclaredThresholds") or [])) != list(
                    map(float, grids["development"])):
            raise ValueError(
                "A10b real evidence requires development threshold provenance "
                "predeclaredThresholds bound to the frozen strict grid")
        if development_provenance.get("releaseGatePolicyVersion") not in (
                None, me.GATE_POLICY_VERSION):
            raise ValueError(
                "A10b real evidence development threshold provenance "
                "releaseGatePolicyVersion disagrees with frozen policy")
    # Fit calibration artifact on earlier fold outcomes only.
    consumed_case_ids = list(
        (weights_artifact.get("fitLedger") or {}).get(
            "caseFoldMembership", {}).get("allCaseIds") or [])
    calibration_consumed_cases = [
        cohort_case_map[case_id] for case_id in consumed_case_ids
        if case_id in cohort_case_map]
    if len(calibration_consumed_cases) != len(consumed_case_ids):
        mee._fail(
            "fit_ledger_case_membership_mismatch",
            "calibration consumed cases disagree with validated earlier-fold cases")
    try:
        calibration_artifact = build_calibration_artifact(
            thresholds=thresholds, thresholds_by_block=grids,
            provenance=development_provenance, provenance_by_block=prov_map,
            block_starts={
                block: me.PREDECLARED_BLOCKS[block]["start"]
                for block in ("development", "confirmation", "untouchedHoldout")},
            earlier_outcome_ids=used_outcome_ids, fit_cutoff=fit_cutoff,
            target_date_min=fit_target_min, target_date_max=fit_target_max,
            earliest_eval_origin=earliest_eval_origin,
            earliest_eval_target=earliest_eval_target,
            evaluated_outcome_ids=evaluation_outcome_ids,
            component_ids=fit_component_ids,
            baseline_component_id=baseline_id,
            scoring_version=scoring_version, scoring_weights=scoring_weights,
            league_id=league_id, ensemble_kind=kind,
            evidence_kind=effective_evidence,
            package=package_dict, created_utc=created,
            activation_status="experimental_not_activated",
            activation_allowed=False,
            consumed_cases=calibration_consumed_cases,
            weight_fit_ledger=weights_artifact.get("fitLedger"),
            validation_mode=validation_mode,
            source_verifier=source_verifier)
    except mfl.FitLedgerError as error:
        mee._fail(error.code, error.message, **error.details)
    try:
        mfl.validate_fit_consumed_input_ledger(
            calibration_artifact["fitLedger"],
            expected_role="threshold_grid",
            expected_component_ids=fit_component_ids,
            earliest_eval_origin=earliest_eval_origin,
            earliest_eval_target=earliest_eval_target,
            evaluated_outcome_ids=evaluation_outcome_ids,
            require_authoritative=real_evidence,
            validation_mode=validation_mode,
            source_verifier=source_verifier,
            cases_or_cohort=cohort_case_map, package=package_dict,
            check_cohort_membership=True,
            context="A10b calibration artifact ledger")
        mfl.validate_fit_artifact_ledger(
            calibration_artifact, role="threshold_grid",
            cases_or_cohort=evaluation_cases,
            evaluated_outcome_ids=evaluation_outcome_ids,
            earliest_eval_origin=earliest_eval_origin,
            earliest_eval_target=earliest_eval_target,
            require_authoritative=real_evidence,
            validation_mode=validation_mode,
            source_verifier=source_verifier,
            component_ids=fit_component_ids,
            fit_manifest=calibration_artifact.get("fitManifest"),
            weight_fit_ledger_sha256=weights_artifact.get("fitLedgerSha256"),
            context="A10b calibration artifact binding")
    except mfl.FitLedgerError as error:
        mee._fail(error.code, error.message, **error.details)
    # D04c: bind the weekly Lock-In gate to the exact same fitted candidate as
    # the game-level gate.  The identity is derived from the fitted weight /
    # calibration artifacts and validated package component manifests; it is
    # never supplied as a caller label or copied from the weekly summary.
    resolved_candidate_id = (
        str(candidate_id).strip() if candidate_id not in (None, "") else
        str(package_dict.get("candidateId")).strip()
        if package_dict.get("candidateId") not in (None, "") else
        "part2-task8_distribution_ensemble")
    resolved_candidate_version = (
        str(candidate_version).strip() if candidate_version not in (None, "")
        else str(package_dict.get("candidateVersion")).strip()
        if package_dict.get("candidateVersion") not in (None, "") else
        str(me.ENSEMBLE_VERSION))
    derived_candidate_identity = mci.candidate_identity_from_a10b_artifacts(
        validated, weights_artifact, calibration_artifact,
        candidate_id=resolved_candidate_id,
        candidate_version=resolved_candidate_version,
        component_ids=fit_component_ids,
        baseline_component_id=baseline_id,
        ensemble_kind=kind,
        league_id=league_id,
        scoring_version=scoring_version,
        scoring_weights=scoring_weights,
        fit_information_cutoff=fit_cutoff,
        ensemble_version=me.ENSEMBLE_VERSION,
        pipeline_version=A10B_PIPELINE_VERSION,
        calibration_metadata_version=me.CALIBRATION_METADATA_VERSION)
    if expected_candidate_identity is not None:
        supplied_candidate_identity = mci.normalize_candidate_identity(
            expected_candidate_identity,
            label="supplied expected candidate identity")
        if mci.canonical_json(supplied_candidate_identity) != \
                mci.canonical_json(derived_candidate_identity):
            raise ValueError(
                "supplied expected candidate identity disagrees with the "
                "fitted weight/calibration/component artifacts")
        candidate_identity = supplied_candidate_identity
    else:
        candidate_identity = derived_candidate_identity
    # Weekly Lock-In canonical references (never raw package proof in real mode).
    weekly_events = weekly_lock_in_events
    if weekly_events is None:
        if package_dict.get("weeklyLockInReferences") is not None:
            weekly_events = package_dict.get("weeklyLockInReferences")
        elif isinstance(package_dict.get("weeklyLockInEvents"), dict) and (
                package_dict["weeklyLockInEvents"].get("manifestVersion")):
            weekly_events = package_dict.get("weeklyLockInEvents")
        else:
            weekly_events = package_dict.get(
                "weeklyLockInEvents",
                package_dict.get("savedLockInDecisions"))
    weekly_lock_in_result = evaluate_weekly_lock_in_events(
        weekly_events, evidence_kind=effective_evidence,
        validation_mode=validation_mode, source_verifier=source_verifier,
        base_dir=_package_resolution_base_dir(
            package_dict, input_source, base_dir=base_dir),
        expected_candidate_identity=candidate_identity)
    weekly_lock_in_result["required"] = True
    # Evaluate activation gate on exact aligned comparison cases.
    best_single = weights_artifact["finalFit"]["bestSingleComponentOnTraining"]
    activation = evaluate_candidate_a10b(
        development_cases, confirmation_cases, weights_artifact["weights"],
        component_ids=fit_component_ids,
        baseline_component_id=baseline_id, thresholds=thresholds,
        block_thresholds=resolved_block_thresholds,
        fallback_policy=fallback, evidence_kind=effective_evidence,
        untouched_holdout_cases=(holdout_cases if holdout_cases else None),
        best_single_fit_component=best_single,
        bootstrap_replicates=int(bootstrap_replicates),
        bootstrap_seed=int(bootstrap_seed),
        threshold_provenance_by_block=prov_map,
        recent_reference_component_id=recent_reference_id,
        weekly_lock_in_result=weekly_lock_in_result,
        split_manifest=package_dict.get("splitManifest"),
        confirmation_evidence_status=(
            "evaluated" if confirmation_cases else "pending_missing_cases"),
        holdout_evidence_status=(
            "evaluated" if holdout_cases else "pending_missing_cases"),
        validation_mode=validation_mode,
        source_verifier=source_verifier,
        expected_candidate_identity=candidate_identity)
    # Merge predeclared calibration metadata (thresholds/calibration summary)
    # with the fit-artifact evidence; no raw draws are stored.
    calibration_summary = me.calibration_metadata_payload(
        activation, thresholds=thresholds,
        threshold_provenance=development_provenance,
        threshold_provenance_by_block=prov_map,
        created_utc=created, evidence_kind=effective_evidence)
    calibration = dict(calibration_summary)
    calibration.update({
        key: copy.deepcopy(value)
        for key, value in calibration_artifact.items()
        if key not in ("thresholds",)
    })
    calibration["thresholds"] = calibration_artifact["thresholds"]
    calibration["rawPredictiveDrawsRetained"] = False
    sampler_report = build_sampler_report(
        validated, weights_artifact, component_ids=fit_component_ids,
        baseline_component_id=baseline_id, created_utc=created)
    compact_activation = {
        key: copy.deepcopy(activation.get(key))
        for key in (
            "evaluationVersion", "gatePolicyVersion", "gateCriteriaSha256",
            "evidenceKind", "diagnosticMode", "diagnosticOptionsUsed",
            "weights", "componentIds",
            "thresholds", "thresholdsByBlock", "bootstrapReplicates",
            "bootstrapSeed", "blockGateSummary", "splitManifest",
            "blockMembership",
            "thresholdProvenanceByBlock", "developmentGatePass",
            "confirmationGatePass", "untouchedHoldoutGatePass",
            "confirmationEvidenceStatus", "untouchedHoldoutEvidenceStatus",
            "weeklyLockInRequired", "weeklyLockInVerifiedProspective",
            "weeklyLockInPartial", "weeklyLockInFullEvidencePass",
            "savedWeeklyLockInGatePass", "activationAllowed",
            "candidateIdentitySha256",
            "weeklyCandidateIdentityMatched",
            "weeklyCandidateIdentityStatus",
            "weeklyCandidateIdentityEligibleForRelease",
            "activationStatus", "activationReason", "defaultModelUnchanged",
            "syntheticOnly", "notRealEvidence", "fixtureOnly",
            "contractFixtureOnly", "diagnosticOnly",
            "structuralValidationOnly", "authoritativeEligible",
            "realEvidenceBound", "evidenceDisposition", "blockerCodes",
            "markers",
            "realConfirmationPending", "untouchedHoldoutPending",
            "prospectiveValidationPending")
    }
    compact_activation["weeklyLockIn"] = \
        mci.strip_weekly_identity_annotations(
            activation.get("weeklyLockIn"))
    pipeline_disposition = copy.deepcopy(validated_disposition)
    pipeline_disposition.update({
        "evidenceKind": effective_evidence,
        "syntheticOnly": bool(
            validated.get("syntheticOnly") or not evidence_is_real),
        "notRealEvidence": bool(
            validated.get("notRealEvidence") or not evidence_is_real),
        "fixtureOnly": bool(validated.get("fixtureOnly")),
        "contractFixtureOnly": bool(
            validated.get("contractFixtureOnly") or structural_pipeline),
        "diagnosticOnly": bool(
            validated.get("diagnosticOnly") or not evidence_is_real),
        "structuralValidationOnly": bool(structural_pipeline),
        "authoritativeEligible": bool(
            evidence_is_real and validated.get("authoritativeEligible")),
        "realEvidenceBound": bool(
            evidence_is_real and validated.get("realEvidenceBound")),
        "activationAllowed": False,
        "defaultModelUnchanged": True,
    })
    pipeline_disposition = mek.disposition_summary(pipeline_disposition)
    package_provenance = copy.deepcopy(
        package_dict.get("provenance")) if isinstance(
            package_dict.get("provenance"), dict) else {}
    emitted_provenance = copy.deepcopy(
        weights_artifact.get("provenance") or {})
    emitted_provenance.update({
        "originalPackageProvenance": package_provenance,
        "evidenceKind": effective_evidence,
        "syntheticOnly": bool(pipeline_disposition["syntheticOnly"]),
        "diagnosticOnly": bool(pipeline_disposition["diagnosticOnly"]),
        "contractFixtureOnly": bool(
            pipeline_disposition["contractFixtureOnly"]),
        "structuralValidationOnly": bool(
            pipeline_disposition["structuralValidationOnly"]),
    })
    if pipeline_disposition["contractFixtureOnly"]:
        emitted_provenance["contractFixture"] = "ml-evidence-kind-1"
    metadata_payload = {
        "pipelineVersion": A10B_PIPELINE_VERSION,
        "ensembleVersion": me.ENSEMBLE_VERSION,
        "gatePolicyVersion": me.GATE_POLICY_VERSION,
        "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
        "correctedSplitManifestVersion": mr.CORRECTED_SPLIT_MANIFEST_VERSION,
        "correctedPredeclarationVersion": mr.CORRECTED_PREDECLARATION_VERSION,
        "splitManifest": copy.deepcopy(split_manifest_validation),
        "historicalDeclarations": mr.historical_predeclaration_reference(),
        "evidenceKind": effective_evidence,
        "declaredEvidenceKind": str(evidence),
        "validationMode": validation_mode,
        "syntheticOnly": bool(pipeline_disposition["syntheticOnly"]),
        "notRealEvidence": bool(pipeline_disposition["notRealEvidence"]),
        "fixtureOnly": bool(pipeline_disposition["fixtureOnly"]),
        "contractFixtureOnly": bool(
            pipeline_disposition["contractFixtureOnly"]),
        "diagnosticOnly": bool(pipeline_disposition["diagnosticOnly"]),
        "structuralValidationOnly": bool(
            pipeline_disposition["structuralValidationOnly"]),
        "authoritativeEligible": bool(
            pipeline_disposition["authoritativeEligible"]),
        "realEvidenceBound": bool(pipeline_disposition["realEvidenceBound"]),
        "sourceIdentityVerified": bool(
            validated.get("sourceIdentityVerified")),
        "evidenceDisposition": copy.deepcopy(pipeline_disposition),
        "provenance": emitted_provenance,
        "sourceVersions": copy.deepcopy(
            weights_artifact.get("sourceVersions") or {}),
        "backingManifest": copy.deepcopy(
            weights_artifact.get("backingManifest") or {}),
        "blockerCodes": list(pipeline_disposition["blockerCodes"]),
        "markers": list(pipeline_disposition["markers"]),
        "activationStatus": activation["activationStatus"],
        "activationAllowed": bool(
            activation["activationAllowed"] and evidence_is_real
            and not structural_pipeline),
        "defaultModelUnchanged": True,
        "identity": copy.deepcopy(validated.get("identity")),
        "source": copy.deepcopy(input_source),
        "validation": _compact_validation_for_metadata(validated),
        "preFitReport": prefit_report,
        "weights": weights_artifact,
        "calibration": calibration,
        "sampler": sampler_report,
        "gateReport": compact_activation,
        "weeklyLockIn": mci.strip_weekly_identity_annotations(
            weekly_lock_in_result),
        "candidateIdentity": mci.compact_candidate_identity_reference(
            candidate_identity),
        "rawPredictiveDrawsRetained": False,
    }
    safe_payload = _json_safe(metadata_payload)
    encoded = _canonical_json(safe_payload)
    for forbidden in ('"scoreDraws"', '"boxScoreDraws"', '"minutesDraws"'):
        if forbidden in encoded:
            raise ValueError(
                f"compact A10b metadata unexpectedly contains raw draw key {forbidden}")
    metadata_manifest = None
    if metadata_output is not None:
        metadata_manifest = me.save_ensemble_metadata(
            metadata_output, safe_payload,
            scoring_version=scoring_version,
            scoring_weights=scoring_weights,
            component_ids=fit_component_ids,
            training_cutoff=fit_cutoff, evidence_kind=effective_evidence,
            created_utc=created, source_verifier=source_verifier,
            validation_mode=validation_mode,
            expected_candidate_identity=candidate_identity)
    return {
        "pipelineVersion": A10B_PIPELINE_VERSION,
        "evidenceKind": effective_evidence,
        "declaredEvidenceKind": str(evidence),
        "validationMode": validation_mode,
        "syntheticOnly": bool(pipeline_disposition["syntheticOnly"]),
        "notRealEvidence": bool(pipeline_disposition["notRealEvidence"]),
        "fixtureOnly": bool(pipeline_disposition["fixtureOnly"]),
        "contractFixtureOnly": bool(
            pipeline_disposition["contractFixtureOnly"]),
        "diagnosticOnly": bool(pipeline_disposition["diagnosticOnly"]),
        "structuralValidationOnly": bool(
            pipeline_disposition["structuralValidationOnly"]),
        "authoritativeEligible": bool(
            pipeline_disposition["authoritativeEligible"]),
        "realEvidenceBound": bool(pipeline_disposition["realEvidenceBound"]),
        "activationAllowed": False,
        "evidenceDisposition": copy.deepcopy(pipeline_disposition),
        "provenance": copy.deepcopy(emitted_provenance),
        "blockerCodes": list(pipeline_disposition["blockerCodes"]),
        "markers": list(pipeline_disposition["markers"]),
        "identity": copy.deepcopy(validated.get("identity")),
        "validation": _compact_validation_for_metadata(validated),
        "source": copy.deepcopy(input_source),
        "cohortSummary": {
            **(me.summarize_cohort(cohort) if cohort.get("components") else {}),
            "preFitReport": copy.deepcopy(prefit_report),
            "fitComponentIds": list(fit_component_ids),
            "baselineComponentId": baseline_id,
        },
        "preFitReport": prefit_report,
        "weights": weights_artifact,
        "calibration": calibration,
        "sampler": sampler_report,
        "activation": activation,
        "gateReport": compact_activation,
        "weeklyLockIn": weekly_lock_in_result,
        "candidateIdentity": copy.deepcopy(candidate_identity),
        "candidateIdentitySha256": candidate_identity[
            mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
        "weeklyCandidateIdentityBinding": copy.deepcopy(
            activation.get("weeklyCandidateIdentityBinding")),
        "weeklyCandidateIdentityMatched": activation.get(
            "weeklyCandidateIdentityMatched"),
        "weeklyCandidateIdentityStatus": activation.get(
            "weeklyCandidateIdentityStatus"),
        "weeklyCandidateIdentityEligibleForRelease": activation.get(
            "weeklyCandidateIdentityEligibleForRelease"),
        "metadataPayload": safe_payload,
        "metadataManifest": metadata_manifest,
        "metadataOutput": (str(metadata_output)
                           if metadata_output is not None else None),
    }


def run_package_pipeline_from_manifest(manifest_or_path, **kwargs):
    """Resolve a package manifest and run the corrected A10b pipeline."""
    package, source = extract_package_input(
        manifest_or_path, base_dir=kwargs.get("base_dir"),
        ensemble_kind=kwargs.get("ensemble_kind"))
    result = run_package_pipeline(
        package, _preloaded_source=source,
        **{key: value for key, value in kwargs.items()
           if key != "base_dir"})
    result["source"] = copy.deepcopy(source)
    return result


def run_ensemble_variants(package, *, variants=("score_only", "rescoreable_box"),
                          **kwargs):
    """Validate and run score-only and rescoreable-box package variants.

    Both variants include the actual released baseline when its
    representation is valid.  Direct score-only arms are excluded from the
    rescoreable box variant.  A variant that cannot be validly represented is
    reported as rejected with the A10a error rather than silently repaired.
    """
    from . import ml_ensemble_evidence as mee
    package_dict, source = extract_package_input(
        package, base_dir=kwargs.get("base_dir"),
        ensemble_kind=kwargs.get("ensemble_kind"))
    results = {}
    for variant_name in variants:
        options = {key: value for key, value in kwargs.items()
                   if key not in ("ensemble_kind", "base_dir")}
        try:
            variant_package = build_variant_package(
                package_dict, variant_name,
                baseline_component_id=options.get("baseline_component_id"))
            variant_result = run_package_pipeline(
                variant_package, ensemble_kind=variant_name, **options)
            results[variant_name] = {
                "status": "completed",
                "excludedComponentIds": copy.deepcopy(
                    (variant_package.get("_a10bVariant") or {}).get(
                        "excludedComponentIds", [])),
                "result": variant_result,
            }
        except mee.EnsembleEvidenceError as error:
            results[variant_name] = {
                "status": "rejected",
                "error": error.to_dict(),
            }
        except ValueError as error:
            results[variant_name] = {
                "status": "rejected",
                "error": {"code": "invalid_variant", "message": str(error)},
            }
    return {
        "pipelineVersion": A10B_PIPELINE_VERSION,
        "source": source,
        "variants": results,
        "defaultModelUnchanged": True,
        "activationAllowed": False,
    }


__all__ = [
    "A10B_PIPELINE_VERSION", "A10B_MANIFEST_VERSION",
    "CALIBRATION_FIT_MODE", "is_manifest_mapping", "should_handle_package",
    "extract_package_input", "build_variant_package", "run_ensemble_variants",
    "build_prefit_report", "fit_weights_on_earlier_folds",
    "build_calibration_artifact", "evaluate_weekly_lock_in_events",
    "evaluate_block_a10b", "evaluate_candidate_a10b",
    "build_sampler_report", "run_package_pipeline",
    "run_package_pipeline_from_manifest",
]
